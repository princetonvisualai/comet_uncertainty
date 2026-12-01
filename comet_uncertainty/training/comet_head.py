"""Train and validate the CoMet head using cached Cambrian features and verifier-derived targets.

CoMet: Context and Multiplicity Decomposition for Multimodal Uncertainty Estimation

Copyright (c) 2026-present Sanghyuk Chun
SPDX-License-Identifier: MIT
"""

import logging
import os
import random
import time
from typing import Dict, List, Optional


import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from adamp import AdamP

from comet_uncertainty.artifacts import write_stage_manifest
from comet_uncertainty.cache.io import CachedTrainingData, load_cached_training_data
from comet_uncertainty.benchmarks.cached_eval import evaluate_cached_benchmark, load_cached_benchmark
from comet_uncertainty.modeling.heads import (
    CoMetHead,
    forward_predictions,
)
from comet_uncertainty.training.metrics import (
    RunningAverages,
    atomic_torch_save,
    auc,
    average_precision,
    best_threshold_accuracy,
    finite_or_none,
    safe_corr,
    safe_std,
    write_jsonl,
)
from comet_uncertainty.training.objective import (
    CoMetBatchTargets,
    compute_comet_loss,
    comet_targets_from_batch,
)

from comet_uncertainty.training.config import TrainConfig
from comet_uncertainty.modeling.targets import CoMetTargets, compute_comet_targets, log_target_summary


class CachedCoMetDataset(Dataset):
    def __init__(
        self,
        data: CachedTrainingData,
        targets: CoMetTargets,
        start: int,
        end: int,
    ):
        """Bind a contiguous split of cached rows to their precomputed uncertainty targets."""
        self.data = data
        self.targets = targets
        self.start = int(start)
        self.end = int(end)

    def __len__(self):
        """Return the size of this dataset split."""
        return max(0, self.end - self.start)

    def __getitem__(self, local_idx: int):
        """Map a split-local index to the cached features, targets, and correctness label for that row."""
        idx = self.start + int(local_idx)
        correct = int(self.data.corrects[idx])
        return {
            "row_idx": torch.tensor(idx, dtype=torch.long),
            "feat_xt": self.data.feats[idx],
            "feat_t": self.data.task_feats[idx],
            "z1": self.targets.z1[idx],
            "z2": self.targets.z2[idx],
            "u_task": self.targets.task_u[idx],
            "u_from_z": self.targets.u_from_z[idx],
            "incorrect": torch.tensor([1.0 - float(correct)], dtype=torch.float32),
        }


def run(cfg: TrainConfig, selected_filename: str = "pretrained.pt"):
    """Train on cached features and return the selected checkpoint path.

    Selection uses validation AUC on the cached split. If no epoch yields that metric, the final
    state is saved as the selected checkpoint.
    """
    _setup_logging()
    _set_seed(int(cfg.seed))
    device = _resolve_device(cfg.device)
    logging.info(
        "[setup] device=%s cache_path=%s beta=%.6f gamma=%.6f task_weight=%.6f multiplicity_weight=%.6f",
        device,
        cfg.cache_path,
        float(cfg.fixed_beta),
        float(cfg.fixed_gamma),
        float(cfg.task_uncertainty_weight),
        float(cfg.multiplicity_uncertainty_weight),
    )
    if cfg.dump_dir:
        os.makedirs(cfg.dump_dir, exist_ok=True)
    best_auc_path = os.path.join(cfg.dump_dir, selected_filename)
    last_path = os.path.join(cfg.dump_dir, "last.pt") if cfg.keep_last_checkpoint else ""
    metrics_path = os.path.join(cfg.dump_dir, "metrics.jsonl")

    expected = {
        "score_type": "verify",
        "model_name": cfg.model_name,
        "model_family": cfg.model_family,
        "target_model_name": cfg.model_name,
        "target_model_family": cfg.model_family,
        "prompt_feature_pooling": "mean_last_tail",
        "use_chat_template": True,
        "no_truncation": True,
        "verify_mode": "default",
        "verbalizers": "yes/no",
    }
    requested_rows = int(cfg.num_train_samples) + int(cfg.num_val_samples)
    data = load_cached_training_data(cfg.cache_path, max_rows=requested_rows, expected=expected)

    n_total = int(data.feats.size(0))
    n_train = min(int(cfg.num_train_samples), n_total)
    n_val = min(int(cfg.num_val_samples), max(0, n_total - n_train))
    if n_train <= 0 or n_val <= 0:
        raise ValueError(f"Need nonempty train and validation splits, got n_train={n_train} n_val={n_val}")
    logging.info("[split] n_total=%d n_train=%d n_val=%d", n_total, n_train, n_val)

    targets = compute_comet_targets(
        score_lists=data.score_lists,
        ll_t_lists=data.ll_t_lists,
        beta=float(cfg.fixed_beta),
        gamma=float(cfg.fixed_gamma),
    )
    log_target_summary(targets, n_train=n_train)
    logging.info(
        "[targets] train_candidate_sample_size=%d val_candidate_sample_size=full",
        int(cfg.train_target_candidate_sample_size),
    )

    train_ds = CachedCoMetDataset(data, targets, start=0, end=n_train)
    val_ds = CachedCoMetDataset(data, targets, start=n_train, end=n_train + n_val)
    train_loader = DataLoader(
        train_ds,
        batch_size=max(1, int(cfg.head_train_batch_size)),
        shuffle=True,
        pin_memory=(str(device).startswith("cuda")),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=max(1, int(cfg.head_val_batch_size)),
        shuffle=False,
        pin_memory=(str(device).startswith("cuda")),
    )

    input_dim = int(data.feats.size(-1))
    if input_dim % 4 != 0:
        raise ValueError(
            f"CoMetHead requires mean_last_tail four-slot features; got input_dim={input_dim}"
        )
    head = CoMetHead(
        input_dim=input_dim,
        hidden_dim=int(cfg.head_hidden),
        depth=int(cfg.head_depth),
        dropout=float(cfg.head_dropout),
        use_layernorm=bool(cfg.head_layernorm),
    ).to(device).float()
    logging.info("[head] instantiated %s input_dim=%d", type(head).__name__, input_dim)

    optimizer = AdamP(head.parameters(), lr=float(cfg.lr), weight_decay=float(cfg.wd))
    benchmark_eval = load_cached_benchmark(
        benchmark=cfg.benchmark_eval,
        input_jsonl=cfg.benchmark_eval_jsonl,
        feature_cache_path=cfg.benchmark_eval_feature_cache_path,
        max_samples=int(cfg.benchmark_eval_max_samples),
    )
    metrics_history: List[Dict] = []
    best_auc_state: Optional[Dict[str, torch.Tensor]] = None
    last_state: Optional[Dict[str, torch.Tensor]] = None
    best_auc = float("-inf")
    best_auc_epoch = -1

    for epoch in range(int(cfg.epochs)):
        epoch_idx = epoch + 1
        started = time.time()
        train_metrics = _run_one_epoch(
            cfg=cfg,
            head=head,
            loader=train_loader,
            data=data,
            device=device,
            optimizer=optimizer,
            train=True,
        )
        val_metrics = _run_one_epoch(
            cfg=cfg,
            head=head,
            loader=val_loader,
            data=data,
            device=device,
            optimizer=None,
            train=False,
        )
        row = {
            "epoch": int(epoch_idx),
            "elapsed_sec": float(time.time() - started),
            **train_metrics,
            **val_metrics,
            "n_train": int(n_train),
            "n_val": int(n_val),
        }
        benchmark_eval_metrics = None
        if (
            benchmark_eval is not None
            and int(cfg.benchmark_eval_every) > 0
            and epoch_idx % int(cfg.benchmark_eval_every) == 0
        ):
            benchmark_eval_metrics = evaluate_cached_benchmark(
                head=head,
                payload=benchmark_eval,
                device=device,
                task_uncertainty_weight=float(cfg.task_uncertainty_weight),
                multiplicity_uncertainty_weight=float(cfg.multiplicity_uncertainty_weight),
                batch_size=int(cfg.benchmark_eval_batch_size),
            )
            row.update(
                {
                    "benchmark_eval_name": benchmark_eval.benchmark,
                    "benchmark_eval_metrics": [benchmark_eval_metrics],
                    "benchmark_eval_n": int(benchmark_eval_metrics["n"]),
                    "benchmark_eval_accuracy": float(benchmark_eval_metrics["accuracy"]),
                    "benchmark_eval_auc_unc_incorrect": benchmark_eval_metrics["unc_auc_incorrect"],
                    "benchmark_eval_fpr95_unc_incorrect": benchmark_eval_metrics["unc_fpr95_incorrect"],
                    "benchmark_eval_best_acc_unc_incorrect": benchmark_eval_metrics["unc_best_acc_incorrect"],
                    "benchmark_eval_best_threshold_unc_incorrect": benchmark_eval_metrics["unc_best_threshold_incorrect"],
                    "benchmark_eval_auprc_unc_incorrect": benchmark_eval_metrics["unc_auprc_incorrect"],
                }
            )
        else:
            row.update(
                {
                    "benchmark_eval_name": None if benchmark_eval is None else benchmark_eval.benchmark,
                    "benchmark_eval_metrics": [],
                    "benchmark_eval_n": None,
                    "benchmark_eval_accuracy": None,
                    "benchmark_eval_auc_unc_incorrect": None,
                    "benchmark_eval_fpr95_unc_incorrect": None,
                    "benchmark_eval_best_acc_unc_incorrect": None,
                    "benchmark_eval_best_threshold_unc_incorrect": None,
                    "benchmark_eval_auprc_unc_incorrect": None,
                }
            )
        metrics_history.append(row)
        logging.info(
            "[epoch %03d] train_loss=%.6f val_loss=%.6f "
            "train_mse(z1,z2,u)=%.6f,%.6f,%.6f val_mse(z1,z2,u)=%.6f,%.6f,%.6f "
            "val_auc_unc_incorrect=%s val_corr(z1,z2,u)=%s,%s,%s "
            "benchmark=%s benchmark_acc=%s benchmark_AUC↑=%s benchmark_AP↑=%s benchmark_FPR↓=%s",
            epoch_idx,
            row["train_loss"],
            row["val_loss"],
            row["train_mse_z1"],
            row["train_mse_z2"],
            row["train_mse_u"],
            row["val_mse_z1"],
            row["val_mse_z2"],
            row["val_mse_u"],
            "n/a" if row["val_auc_unc_incorrect"] is None else f"{row['val_auc_unc_incorrect']:.4f}",
            "n/a" if row["val_corr_z1_pred_target"] is None else f"{row['val_corr_z1_pred_target']:.4f}",
            "n/a" if row["val_corr_z2_pred_target"] is None else f"{row['val_corr_z2_pred_target']:.4f}",
            "n/a" if row["val_corr_u_pred_target"] is None else f"{row['val_corr_u_pred_target']:.4f}",
            row["benchmark_eval_name"] or "none",
            _format_metric(row["benchmark_eval_accuracy"]),
            _format_metric(row["benchmark_eval_auc_unc_incorrect"]),
            _format_metric(row["benchmark_eval_auprc_unc_incorrect"]),
            _format_metric(row["benchmark_eval_fpr95_unc_incorrect"]),
        )

        current_state = _cpu_state_dict(head)
        last_state = current_state
        if cfg.keep_last_checkpoint:
            last_payload = _checkpoint_payload(
                cfg=cfg,
                state=current_state,
                input_dim=input_dim,
                selected_state_metric="last_epoch",
                selected_epoch=epoch_idx,
                best_val_auc_unc_incorrect=None if best_auc == float("-inf") else best_auc,
                best_auc_epoch=best_auc_epoch,
            )
            atomic_torch_save(last_payload, last_path)
        if row["val_auc_unc_incorrect"] is not None and float(row["val_auc_unc_incorrect"]) > best_auc:
            best_auc = float(row["val_auc_unc_incorrect"])
            best_auc_epoch = int(epoch_idx)
            best_auc_state = dict(current_state)
            best_auc_payload = _checkpoint_payload(
                cfg=cfg,
                state=best_auc_state,
                input_dim=input_dim,
                selected_state_metric="val_auc_unc_incorrect",
                selected_epoch=best_auc_epoch,
                best_val_auc_unc_incorrect=best_auc,
                best_auc_epoch=best_auc_epoch,
            )
            atomic_torch_save(best_auc_payload, best_auc_path)
            logging.info("[dump] updated best_auc checkpoint=%s epoch=%d auc=%.4f", best_auc_path, best_auc_epoch, best_auc)
        write_jsonl(metrics_path, metrics_history)

    if last_state is None:
        raise RuntimeError("Training ended without a checkpoint state.")
    if best_auc_state is None:
        best_auc_state = dict(last_state)
        best_auc_epoch = int(cfg.epochs)
        fallback_payload = _checkpoint_payload(
            cfg=cfg,
            state=best_auc_state,
            input_dim=input_dim,
            selected_state_metric="last_epoch_no_valid_auc",
            selected_epoch=best_auc_epoch,
            best_val_auc_unc_incorrect=None,
            best_auc_epoch=best_auc_epoch,
        )
        atomic_torch_save(fallback_payload, best_auc_path)
        logging.warning("[dump] validation AUC was unavailable; wrote last state as best_auc checkpoint=%s", best_auc_path)

    print(
        f"train_samples={n_train} val_samples={n_val} "
        f"avg_candidates={_avg_candidates(data.candidate_counts[: n_train + n_val]):.2f} "
        f"best_auc_path={best_auc_path} last_path={last_path}"
    )
    manifest_path = os.path.join(cfg.dump_dir, "stage_manifest.json")
    write_stage_manifest(
        manifest_path,
        stage="train",
        selected={
            "checkpoint": best_auc_path,
            "selection_metric": "val_auc_unc_incorrect",
            "selection_value": None if best_auc == float("-inf") else best_auc,
            "epoch": best_auc_epoch,
        },
        artifacts={
            "cache_path": cfg.cache_path,
            "dump_dir": cfg.dump_dir,
            "best_auc_path": best_auc_path,
            "last_path": last_path,
            "metrics_jsonl": metrics_path,
            "manifest": manifest_path,
        },
        extra={
            "n_train": int(n_train),
            "n_val": int(n_val),
            "avg_candidates": _avg_candidates(data.candidate_counts[: n_train + n_val]),
        },
    )
    return best_auc_path


def _run_one_epoch(
    cfg: TrainConfig,
    head: torch.nn.Module,
    loader: DataLoader,
    data: CachedTrainingData,
    device: str,
    optimizer,
    train: bool,
):
    """Compute losses and uncertainty metrics across a loader, updating the head during training."""
    if train:
        head.train()
        prefix = "train"
    else:
        head.eval()
        prefix = "val"

    avgs = RunningAverages()
    pred_z1: List[float] = []
    pred_z2: List[float] = []
    pred_u: List[float] = []
    pred_u_from_z: List[float] = []
    pred_u_task: List[float] = []
    tgt_z1: List[float] = []
    tgt_z2: List[float] = []
    tgt_u: List[float] = []
    tgt_u_from_z: List[float] = []
    tgt_u_task: List[float] = []
    unc_scores: List[float] = []
    unc_labels: List[int] = []

    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for batch in loader:
            feat_xt = batch["feat_xt"].to(device).float()
            feat_t = batch["feat_t"].to(device).float()
            if train:
                targets = _sample_batch_targets(
                    data=data,
                    row_indices=batch["row_idx"],
                    beta=float(cfg.fixed_beta),
                    gamma=float(cfg.fixed_gamma),
                    sample_size=int(cfg.train_target_candidate_sample_size),
                    device=device,
                )
            else:
                targets = comet_targets_from_batch(batch, device)
            incorrect_t = batch["incorrect"].to(device).float()

            pred = forward_predictions(
                head=head,
                feat_xt=feat_xt,
                feat_t=feat_t,
                task_uncertainty_weight=float(cfg.task_uncertainty_weight),
                multiplicity_uncertainty_weight=float(cfg.multiplicity_uncertainty_weight),
            )
            losses = compute_comet_loss(
                pred=pred,
                targets=targets,
                task_uncertainty_weight=float(cfg.task_uncertainty_weight),
                multiplicity_uncertainty_weight=float(cfg.multiplicity_uncertainty_weight),
            )
            loss = losses.total

            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            bs = int(feat_xt.size(0))
            avgs.update(
                bs,
                loss=float(loss.item()),
                loss_log_z1=float(losses.log_z1.item()),
                loss_delta=float(losses.delta.item()),
                loss_u=float(losses.u.item()),
                loss_u_task=float(losses.task_u.item()),
                loss_u_from_z=float(losses.u_from_z.item()),
                mse_z1=float(F.mse_loss(pred["z1"], targets.z1).item()),
                mse_z2=float(F.mse_loss(pred["z2"], targets.z2).item()),
                mse_u=float(F.mse_loss(pred["u"], losses.target_u).item()),
                mse_u_task=float(F.mse_loss(pred["u_t"], targets.task_u).item()),
                mse_u_from_z=float(F.mse_loss(pred["u_xt"], targets.u_from_z).item()),
            )

            if not train:
                _extend_float(pred_z1, pred["z1"])
                _extend_float(pred_z2, pred["z2"])
                _extend_float(pred_u, pred["u"])
                _extend_float(pred_u_from_z, pred["u_xt"])
                _extend_float(pred_u_task, pred["u_t"])
                _extend_float(tgt_z1, targets.z1)
                _extend_float(tgt_z2, targets.z2)
                _extend_float(tgt_u, losses.target_u)
                _extend_float(tgt_u_from_z, targets.u_from_z)
                _extend_float(tgt_u_task, targets.task_u)
                batch_unc = pred["u"].detach().cpu().reshape(-1).tolist()
                batch_labels = incorrect_t.detach().cpu().reshape(-1).tolist()
                unc_scores.extend(float(v) for v in batch_unc)
                unc_labels.extend(int(round(float(v))) for v in batch_labels)

    out = avgs.as_dict(prefix)
    if not train:
        labels = unc_labels
        out.update(
            {
                "val_auc_unc_incorrect": auc(unc_scores, labels),
                "val_auprc_unc_incorrect": average_precision(labels, unc_scores),
                "val_best_acc_unc_incorrect": None,
                "val_best_threshold_unc_incorrect": None,
                "val_pred_std_z1": safe_std(pred_z1),
                "val_pred_std_z2": safe_std(pred_z2),
                "val_pred_std_u": safe_std(pred_u),
                "val_pred_std_u_from_z": safe_std(pred_u_from_z),
                "val_pred_std_u_task": safe_std(pred_u_task),
                "val_corr_z1_pred_target": safe_corr(np.asarray(pred_z1), np.asarray(tgt_z1)),
                "val_corr_z2_pred_target": safe_corr(np.asarray(pred_z2), np.asarray(tgt_z2)),
                "val_corr_u_pred_target": safe_corr(np.asarray(pred_u), np.asarray(tgt_u)),
                "val_corr_u_from_z_pred_target": safe_corr(np.asarray(pred_u_from_z), np.asarray(tgt_u_from_z)),
                "val_corr_u_task_pred_target": safe_corr(np.asarray(pred_u_task), np.asarray(tgt_u_task)),
            }
        )
        best_acc, best_t = best_threshold_accuracy(labels, unc_scores)
        out["val_best_acc_unc_incorrect"] = finite_or_none(best_acc)
        out["val_best_threshold_unc_incorrect"] = finite_or_none(best_t)
        return out
    return out


def _sample_batch_targets(
    data: CachedTrainingData,
    row_indices: torch.Tensor,
    beta: float,
    gamma: float,
    sample_size: int,
    device: str,
) -> CoMetBatchTargets:
    """Recompute supervision from sampled candidate subsets for the specified cache rows."""
    sampled_scores: List[List[float]] = []
    sampled_priors: List[List[float]] = []
    for raw_idx in row_indices.detach().cpu().reshape(-1).tolist():
        idx = int(raw_idx)
        scores = data.score_lists[idx]
        priors = data.ll_t_lists[idx]
        if len(scores) != len(priors):
            raise ValueError(f"Cache row {idx} has mismatched score/prior lengths: {len(scores)} vs {len(priors)}")
        if int(sample_size) > 0 and len(scores) > int(sample_size):
            selected = random.sample(range(len(scores)), int(sample_size))
            sampled_scores.append([scores[j] for j in selected])
            sampled_priors.append([priors[j] for j in selected])
        else:
            sampled_scores.append(scores)
            sampled_priors.append(priors)

    targets = compute_comet_targets(
        score_lists=sampled_scores,
        ll_t_lists=sampled_priors,
        beta=float(beta),
        gamma=float(gamma),
    )
    return CoMetBatchTargets(
        z1=targets.z1.to(device).float(),
        z2=targets.z2.to(device).float(),
        task_u=targets.task_u.to(device).float(),
        u_from_z=targets.u_from_z.to(device).float(),
    )


def _extend_float(values: List[float], tensor: torch.Tensor):
    """Append detached tensor values to a list for epoch-level metrics."""
    values.extend(float(v) for v in tensor.detach().cpu().reshape(-1).tolist())


def _checkpoint_payload(
    cfg: TrainConfig,
    state: Dict[str, torch.Tensor],
    input_dim: int,
    selected_state_metric: str,
    selected_epoch: int,
    best_val_auc_unc_incorrect: Optional[float],
    best_auc_epoch: int,
) -> Dict:
    """Assemble head weights, architecture settings, and epoch-selection metadata for restoration."""
    return {
        "head": state,
        "head_type": "CoMetHead",
        "input_dim": int(input_dim),
        "head_hidden": int(cfg.head_hidden),
        "head_depth": int(cfg.head_depth),
        "head_dropout": float(cfg.head_dropout),
        "head_layernorm": bool(cfg.head_layernorm),
        "choice_free_prompt": True,
        "task_uncertainty_weight": float(cfg.task_uncertainty_weight),
        "multiplicity_uncertainty_weight": float(cfg.multiplicity_uncertainty_weight),
        "train_target_candidate_sample_size": int(cfg.train_target_candidate_sample_size),
        "selected_state_metric": str(selected_state_metric),
        "selected_epoch": int(selected_epoch),
        "best_auc_epoch": int(best_auc_epoch),
        "best_val_auc_unc_incorrect": None
        if best_val_auc_unc_incorrect is None
        else float(best_val_auc_unc_incorrect),
    }


def _avg_candidates(values: List[int]) -> float:
    """Compute the mean candidate count, returning zero for an empty collection."""
    if not values:
        return 0.0
    return float(sum(values) / float(len(values)))


def _format_metric(value) -> str:
    """Format a metric for display, including missing values."""
    return "n/a" if value is None else f"{float(value):.4f}"


def _cpu_state_dict(head: torch.nn.Module) -> Dict[str, torch.Tensor]:
    """Clone detached weights on CPU to preserve a snapshot of the current head."""
    return {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}


def _setup_logging():
    """Configure trainer logging for standalone or workflow execution."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def _set_seed(seed: int):
    """Seed the random generators used for head initialization and training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resolve_device(device: str) -> str:
    """Select the training device and bind CUDA to the local process rank when available."""
    requested = str(device)
    if requested.startswith("cuda") and not torch.cuda.is_available():
        logging.warning("[setup] CUDA requested but unavailable; falling back to CPU.")
        return "cpu"
    if requested == "cuda" and torch.cuda.is_available():
        local_rank = os.getenv("LOCAL_RANK") or os.getenv("SLURM_LOCALID")
        if local_rank is not None:
            visible = torch.cuda.device_count()
            if visible > 0:
                requested = f"cuda:{int(local_rank) % visible}"
    if requested.startswith("cuda"):
        try:
            torch.cuda.set_device(requested)
        except Exception:
            logging.exception("[setup] failed to bind CUDA device %s; continuing", requested)
    return requested
