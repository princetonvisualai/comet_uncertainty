"""Tune a pretrained uncertainty head to rank incorrect benchmark answers above correct ones.

CoMet: Context and Multiplicity Decomposition for Multimodal Uncertainty Estimation

Copyright (c) 2026-present Sanghyuk Chun
SPDX-License-Identifier: MIT
"""

import copy
import json
import logging
import os
import random
from typing import Dict, List, Sequence, Tuple

import numpy as np

from adamp import AdamP

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from comet_uncertainty.benchmarks.evaluate import evaluate_rows
from comet_uncertainty.benchmarks.features import ScoredFeatureRow, load_scored_feature_rows
from comet_uncertainty.benchmarks.scoring import ScoringConfig
from comet_uncertainty.modeling.checkpoint import load_comet_head_checkpoint
from comet_uncertainty.modeling.heads import forward_predictions
from comet_uncertainty.training.metrics import atomic_torch_save, save_adapted_pair


def run_from_stage_config(adapt_cfg, train_cfg=None):
    """Resolve the pretrained head and forward the configured benchmark splits and adaptation options."""
    head_ckpt = str(getattr(adapt_cfg, "head_ckpt", "") or "")
    if not head_ckpt:
        train_dump_dir = "" if train_cfg is None else str(getattr(train_cfg, "dump_dir", "") or "")
        if not train_dump_dir:
            raise ValueError("adapt.head_ckpt is empty and train.dump_dir is unavailable.")
        head_ckpt = os.path.join(train_dump_dir, "pretrained.pt")
    return run(
        benchmark=str(adapt_cfg.benchmark),
        input_jsonl=str(adapt_cfg.input_jsonl),
        feature_cache_path=str(adapt_cfg.feature_cache_path),
        head_ckpt=head_ckpt,
        output_ckpt=str(adapt_cfg.output_ckpt),
        dump_dir=str(adapt_cfg.dump_dir),
        save_metrics_json=str(adapt_cfg.save_metrics_json),
        save_val_jsonl=str(adapt_cfg.save_val_jsonl),
        device=str(adapt_cfg.device),
        seed=int(adapt_cfg.seed),
        val_fraction=float(adapt_cfg.val_fraction),
        batch_size=int(adapt_cfg.batch_size),
        epochs=int(adapt_cfg.epochs),
        lr=float(adapt_cfg.lr),
        weight_decay=float(adapt_cfg.weight_decay),
        tune_scope=str(adapt_cfg.tune_scope),
        rank_loss_weight=float(adapt_cfg.rank_loss_weight),
        rank_temperature=float(adapt_cfg.rank_temperature),
        feature_mode=str(adapt_cfg.feature_mode),
        max_samples=int(adapt_cfg.max_samples),
        val_benchmark=str(getattr(adapt_cfg, "val_benchmark", "")),
        val_input_jsonl=str(getattr(adapt_cfg, "val_input_jsonl", "")),
        val_feature_cache_path=str(getattr(adapt_cfg, "val_feature_cache_path", "")),
        val_max_samples=int(getattr(adapt_cfg, "val_max_samples", 0)),
        extra_benchmark=str(getattr(adapt_cfg, "extra_benchmark", "")),
        extra_input_jsonl=str(getattr(adapt_cfg, "extra_input_jsonl", "")),
        extra_feature_cache_path=str(getattr(adapt_cfg, "extra_feature_cache_path", "")),
        extra_max_samples=int(getattr(adapt_cfg, "extra_max_samples", 0)),
    )


def run(
    benchmark: str,
    input_jsonl: str,
    feature_cache_path: str,
    head_ckpt: str,
    output_ckpt: str,
    dump_dir: str,
    save_metrics_json: str,
    save_val_jsonl: str,
    device: str,
    seed: int,
    val_fraction: float,
    batch_size: int,
    epochs: int,
    lr: float,
    weight_decay: float,
    tune_scope: str,
    rank_loss_weight: float,
    rank_temperature: float,
    feature_mode: str,
    max_samples: int,
    val_benchmark: str = "",
    val_input_jsonl: str = "",
    val_feature_cache_path: str = "",
    val_max_samples: int = 0,
    extra_benchmark: str = "",
    extra_input_jsonl: str = "",
    extra_feature_cache_path: str = "",
    extra_max_samples: int = 0,
    write_checkpoint: bool = True,
    return_payload: bool = False,
):
    """Adapt on cached benchmark features, select by validation performance, and save the chosen head."""
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    device = _device_or_cpu(device)
    head, ckpt = load_comet_head_checkpoint(head_ckpt, device)
    _set_tune_scope(head, tune_scope)
    use_external_val = bool(val_input_jsonl or val_feature_cache_path)
    if bool(val_input_jsonl) != bool(val_feature_cache_path):
        raise ValueError("val_input_jsonl and val_feature_cache_path must be provided together.")
    val_benchmark_name = str(val_benchmark or benchmark)

    rows = load_scored_feature_rows(
        benchmark=benchmark,
        input_jsonl=input_jsonl,
        feature_cache_path=feature_cache_path,
        feature_mode=feature_mode,
        max_samples=max_samples,
        scoring=ScoringConfig(),
    )
    if extra_benchmark or extra_input_jsonl or extra_feature_cache_path:
        if not (extra_benchmark and extra_input_jsonl and extra_feature_cache_path):
            raise ValueError("extra_benchmark, extra_input_jsonl, and extra_feature_cache_path must be provided together.")
        extra_rows = load_scored_feature_rows(
            benchmark=extra_benchmark,
            input_jsonl=extra_input_jsonl,
            feature_cache_path=extra_feature_cache_path,
            feature_mode=feature_mode,
            max_samples=extra_max_samples,
            scoring=ScoringConfig(),
        )
        logging.info(
            "[adapt] loaded extra set benchmark=%s n=%d cache=%s",
            extra_benchmark,
            len(extra_rows),
            extra_feature_cache_path,
        )
        rows = rows + extra_rows
    if use_external_val:
        val_rows = load_scored_feature_rows(
            benchmark=val_benchmark_name,
            input_jsonl=val_input_jsonl,
            feature_cache_path=val_feature_cache_path,
            feature_mode=feature_mode,
            max_samples=val_max_samples,
            scoring=ScoringConfig(),
        )
        train_idx = list(range(len(rows)))
        logging.info(
            "[adapt] loaded external validation benchmark=%s n=%d cache=%s",
            val_benchmark_name,
            len(val_rows),
            val_feature_cache_path,
        )
    else:
        train_idx, val_idx = _stratified_train_val_split([row.incorrect for row in rows], val_fraction, seed)
        val_rows = [rows[i] for i in val_idx]
    logging.info(
        "[adapt] benchmark=%s n_total=%d n_train=%d n_val=%d external_val=%s feature_mode=%s",
        benchmark,
        len(rows),
        len(train_idx),
        len(val_rows),
        bool(use_external_val),
        feature_mode,
    )
    train_loader = DataLoader(_tensor_dataset(rows, train_idx), batch_size=max(1, int(batch_size)), shuffle=True)

    params = [p for p in head.parameters() if p.requires_grad]
    if not params:
        raise RuntimeError("No trainable parameters selected for adaptation.")
    opt = AdamP(params, lr=float(lr), weight_decay=float(weight_decay))

    best_state = copy.deepcopy(head.state_dict())
    best_auc = float("-inf")
    best_epoch = 0
    best_val_rows: List[Dict] = []
    best_val_metrics: Dict = {}
    metrics_history: List[Dict] = []
    weight = float(ckpt.get("task_uncertainty_weight", 1.0))
    multiplicity_weight = float(ckpt.get("multiplicity_uncertainty_weight", 1.0))

    for epoch in range(int(epochs)):
        head.train()
        train_loss = 0.0
        train_rank = 0.0
        train_n = 0
        for feat_xt, feat_t, incorrect in train_loader:
            feat_xt = feat_xt.to(device).float()
            feat_t = feat_t.to(device).float()
            incorrect = incorrect.to(device).float()
            pred = forward_predictions(
                head,
                feat_xt,
                feat_t,
                task_uncertainty_weight=weight,
                multiplicity_uncertainty_weight=multiplicity_weight,
            )
            rank_loss = pairwise_uncertainty_ranking_loss(pred["u"], incorrect, rank_temperature)
            loss = float(rank_loss_weight) * rank_loss
            opt.zero_grad()
            loss.backward()
            opt.step()
            bs = int(feat_xt.size(0))
            train_n += bs
            train_loss += float(loss.item()) * bs
            train_rank += float(rank_loss.item()) * bs

        train_loss /= max(1, train_n)
        train_rank /= max(1, train_n)
        row = {
            "epoch": int(epoch + 1),
            "train_loss": float(train_loss),
            "train_rank_loss": float(train_rank),
            "n_train": int(train_n),
            "n_val": int(len(val_rows)),
        }
        if val_rows:
            val_metrics, val_pred_rows = evaluate_rows(
                head=head,
                ckpt=ckpt,
                rows=val_rows,
                device=device,
                batch_size=max(int(batch_size), 128),
                collect_rows=True,
            )
            for key, value in val_metrics.items():
                row[f"val_{key}"] = value
            auc_value = val_metrics["auc_unc_incorrect"]
            if auc_value is not None and float(auc_value) > best_auc:
                best_auc = float(auc_value)
                best_state = copy.deepcopy(head.state_dict())
                best_epoch = int(epoch + 1)
                best_val_rows = val_pred_rows
                best_val_metrics = dict(val_metrics)
        else:
            best_state = copy.deepcopy(head.state_dict())
            best_epoch = int(epoch + 1)
            best_val_metrics = {}
        metrics_history.append(row)
        logging.info(
            "[adapt epoch %03d] train_loss=%.6f val_AUC↑=%s val_AP↑=%s val_FPR↓=%s",
            epoch + 1,
            train_loss,
            "n/a" if row.get("val_auc_unc_incorrect") is None else f"{row['val_auc_unc_incorrect']:.4f}",
            _format_metric(row.get("val_auprc_unc_incorrect")),
            _format_metric(row.get("val_fpr95_unc_incorrect")),
        )

    head.load_state_dict(best_state)
    out_ckpt = copy.deepcopy(ckpt)
    out_ckpt["head"] = {k: v.detach().cpu() for k, v in head.state_dict().items()}
    out_ckpt["adapted_from_head_ckpt"] = str(head_ckpt)
    out_ckpt["benchmark_adaptation"] = {
        "benchmark": str(benchmark),
        "input_jsonl": str(input_jsonl),
        "feature_cache_path": str(feature_cache_path),
        "val_benchmark": str(val_benchmark_name),
        "val_input_jsonl": str(val_input_jsonl),
        "val_feature_cache_path": str(val_feature_cache_path),
        "val_max_samples": int(val_max_samples),
        "external_val": bool(use_external_val),
        "extra_benchmark": str(extra_benchmark),
        "extra_input_jsonl": str(extra_input_jsonl),
        "extra_feature_cache_path": str(extra_feature_cache_path),
        "extra_max_samples": int(extra_max_samples),
        "feature_mode": str(feature_mode),
        "epochs": int(epochs),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "batch_size": int(batch_size),
        "tune_scope": str(tune_scope),
        "rank_loss_weight": float(rank_loss_weight),
        "rank_temperature": float(rank_temperature),
        "val_fraction": float(val_fraction),
        "best_epoch": int(best_epoch),
        "best_val_auc_unc_incorrect": None if best_auc == float("-inf") else float(best_auc),
        "best_val_auprc_unc_incorrect": best_val_metrics.get("auprc_unc_incorrect"),
        "best_val_fpr95_unc_incorrect": best_val_metrics.get("fpr95_unc_incorrect"),
        "best_val_metrics": best_val_metrics,
    }
    out_ckpt["benchmark_adaptation_metrics_history"] = metrics_history
    metrics_summary = {
        "benchmark": str(benchmark),
        "input_jsonl": str(input_jsonl),
        "feature_cache_path": str(feature_cache_path),
        "val_benchmark": str(val_benchmark_name),
        "val_input_jsonl": str(val_input_jsonl),
        "val_feature_cache_path": str(val_feature_cache_path),
        "val_max_samples": int(val_max_samples),
        "external_val": bool(use_external_val),
        "extra_benchmark": str(extra_benchmark),
        "extra_input_jsonl": str(extra_input_jsonl),
        "extra_feature_cache_path": str(extra_feature_cache_path),
        "extra_max_samples": int(extra_max_samples),
        "input_head_ckpt": str(head_ckpt),
        "output_ckpt": str(output_ckpt) if write_checkpoint else "",
        "best_epoch": int(best_epoch),
        "best_val_auc_unc_incorrect": None if best_auc == float("-inf") else float(best_auc),
        "best_val_auprc_unc_incorrect": best_val_metrics.get("auprc_unc_incorrect"),
        "best_val_fpr95_unc_incorrect": best_val_metrics.get("fpr95_unc_incorrect"),
        "best_val_metrics": best_val_metrics,
        "metrics_history": metrics_history,
    }
    if write_checkpoint:
        if return_payload:  # A sweep candidate, published as a pair only if selected.
            atomic_torch_save(out_ckpt, output_ckpt)
        else:
            save_adapted_pair(out_ckpt, head_ckpt, output_ckpt)
        logging.info(
            "[adapt selected] output_ckpt=%s selected_epoch=%03d selection_metric=val_AUC↑ "
            "best_val_AUC↑=%s best_val_AP↑=%s best_val_FPR↓=%s",
            output_ckpt,
            best_epoch,
            _format_metric(None if best_auc == float("-inf") else best_auc),
            _format_metric(best_val_metrics.get("auprc_unc_incorrect")),
            _format_metric(best_val_metrics.get("fpr95_unc_incorrect")),
        )
    else:
        logging.info(
            "[adapt selected] checkpoint_not_written selected_epoch=%03d selection_metric=val_AUC↑ "
            "best_val_AUC↑=%s best_val_AP↑=%s best_val_FPR↓=%s",
            best_epoch,
            _format_metric(None if best_auc == float("-inf") else best_auc),
            _format_metric(best_val_metrics.get("auprc_unc_incorrect")),
            _format_metric(best_val_metrics.get("fpr95_unc_incorrect")),
        )
    if dump_dir:
        os.makedirs(dump_dir, exist_ok=True)
        _write_jsonl(os.path.join(dump_dir, "adapt_metrics.jsonl"), metrics_history)
    if save_val_jsonl and best_val_rows:
        _write_jsonl(save_val_jsonl, best_val_rows)
    if save_metrics_json:
        _write_json(save_metrics_json, metrics_summary)
    if return_payload:
        return {
            "checkpoint": out_ckpt,
            "metrics": metrics_summary,
            "best_val_rows": best_val_rows,
            "metrics_history": metrics_history,
        }
    return output_ckpt


def pairwise_uncertainty_ranking_loss(
    uncertainty: torch.Tensor,
    incorrect: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    """Penalize correct answers ranked above incorrect ones, returning zero if the batch lacks pairs."""
    tau = float(max(float(temperature), 1e-6))
    u = uncertainty.reshape(-1)
    y = incorrect.reshape(-1) > 0.5
    pos = u[y]
    neg = u[~y]
    if pos.numel() == 0 or neg.numel() == 0:
        return u.sum() * 0.0
    diff = (pos.unsqueeze(1) - neg.unsqueeze(0)) / tau
    return F.softplus(-diff).mean()


def _set_tune_scope(head: torch.nn.Module, scope: str):
    """Set which head parameters receive gradients during benchmark adaptation."""
    if str(scope) == "all":
        for param in head.parameters():
            param.requires_grad_(True)
        return
    if str(scope) != "heads_only":
        raise ValueError(f"Unknown tune_scope={scope!r}")
    for param in head.parameters():
        param.requires_grad_(False)
    modules = [head.task_u_head, head.log_z1_head, head.delta_head, head.task_pool, head.z1_pool, head.delta_pool]
    for module in modules:
        for param in module.parameters():
            param.requires_grad_(True)


def _tensor_dataset(rows: List[ScoredFeatureRow], indices: List[int]) -> TensorDataset:
    """Stack paired prompt features and incorrectness labels into a training dataset."""
    feat_xt = torch.stack([rows[i].feat_xt for i in indices], dim=0).float()
    feat_t = torch.stack([rows[i].feat_t for i in indices], dim=0).float()
    incorrect = torch.tensor([rows[i].incorrect for i in indices], dtype=torch.float32).unsqueeze(-1)
    return TensorDataset(feat_xt, feat_t, incorrect)


def _stratified_train_val_split(labels: Sequence[int], val_fraction: float, seed: int) -> Tuple[List[int], List[int]]:
    """Split example indices by correctness label with a seeded shuffle."""
    n = len(labels)
    indices = list(range(n))
    if n < 2 or float(val_fraction) <= 0.0:
        return indices, []
    pos = [i for i, value in enumerate(labels) if int(value) == 1]
    neg = [i for i, value in enumerate(labels) if int(value) == 0]
    rng = random.Random(int(seed))
    rng.shuffle(pos)
    rng.shuffle(neg)
    n_val_pos = int(round(len(pos) * float(val_fraction)))
    n_val_neg = int(round(len(neg) * float(val_fraction)))
    n_val_pos = min(max(n_val_pos, 1), len(pos) - 1) if len(pos) > 1 else 0
    n_val_neg = min(max(n_val_neg, 1), len(neg) - 1) if len(neg) > 1 else 0
    val_idx = pos[:n_val_pos] + neg[:n_val_neg]
    train_idx = pos[n_val_pos:] + neg[n_val_neg:]
    if not val_idx or not train_idx:
        return indices, []
    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    return train_idx, val_idx


def _device_or_cpu(device: str) -> str:
    """Fall back to CPU when the requested CUDA device is unavailable."""
    requested = str(device)
    if requested.startswith("cuda") and not torch.cuda.is_available():
        return "cpu"
    return requested


def _format_metric(value) -> str:
    """Format a metric for display, including missing values."""
    return "n/a" if value is None else f"{float(value):.4f}"


def _write_jsonl(path: str, rows: List[Dict]):
    """Write one JSON object per line in the supplied row order."""
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _write_json(path: str, obj: Dict):
    """Serialize the supplied object as a JSON document."""
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, sort_keys=True)
