"""Compare pretrained heads across a training grid and publish the selected head.

CoMet: Context and Multiplicity Decomposition for Multimodal Uncertainty Estimation

Copyright (c) 2026-present Sanghyuk Chun
SPDX-License-Identifier: MIT
"""

import copy
import json
import logging
import os
from contextlib import nullcontext
from itertools import product
from tempfile import TemporaryDirectory
from typing import Any, Dict, List, Optional

from comet_uncertainty.artifacts import write_stage_manifest
from comet_uncertainty.benchmarks.evaluate import run as run_benchmark_eval
from comet_uncertainty.benchmarks.features import torch_load_cpu
from comet_uncertainty.config import as_bool
from comet_uncertainty.training.metrics import atomic_torch_save, is_better_trial
from comet_uncertainty.training.comet_head import run as run_training
from comet_uncertainty.training.config import train_config_from_stage


def run_from_stage_config(
    cfg,
    learning_rates=None,
    batch_sizes=None,
    task_uncertainty_weights=None,
    output_dir: str = "",
    results_jsonl: str = "",
    best_metrics_json: str = "",
    selection_metric: str = "",
    selection_mode: str = "",
) -> Dict:
    """Resolve the pretraining grid and benchmark selection metric."""
    sweep_cfg = getattr(cfg, "pretrain_sweep", None)
    output_dir = str(output_dir or _cfg_value(sweep_cfg, "output_dir", _default_output_dir(cfg)))
    results_jsonl = str(results_jsonl or _cfg_value(sweep_cfg, "results_jsonl", os.path.join(output_dir, "sweep_results.jsonl")))
    best_metrics_json = str(best_metrics_json or _cfg_value(sweep_cfg, "best_metrics_json", os.path.join(output_dir, "best_metrics.json")))
    selection_metric = str(selection_metric or _cfg_value(sweep_cfg, "selection_metric", "auc_unc_incorrect"))
    selection_mode = str(selection_mode or _cfg_value(sweep_cfg, "selection_mode", "max"))
    return run(
        cfg=cfg,
        learning_rates=_as_list(
            learning_rates if learning_rates is not None else _cfg_value(sweep_cfg, "learning_rates", [cfg.train.lr]),
            float,
        ),
        batch_sizes=_as_list(
            batch_sizes if batch_sizes is not None else _cfg_value(sweep_cfg, "batch_sizes", [cfg.train.head_train_batch_size]),
            int,
        ),
        task_uncertainty_weights=_as_list(
            task_uncertainty_weights
            if task_uncertainty_weights is not None
            else _cfg_value(sweep_cfg, "task_uncertainty_weights", [cfg.train.task_uncertainty_weight]),
            float,
        ),
        output_dir=output_dir,
        results_jsonl=results_jsonl,
        best_metrics_json=best_metrics_json,
        selection_metric=selection_metric,
        selection_mode=selection_mode,
    )


def run(
    cfg,
    learning_rates: List[float],
    batch_sizes: List[int],
    task_uncertainty_weights: List[float],
    output_dir: str,
    results_jsonl: str,
    best_metrics_json: str,
    selection_metric: str,
    selection_mode: str,
) -> Dict:
    """Train or reuse sweep trials, compare their benchmark scores, and write the selection summary."""
    if selection_mode not in {"max", "min"}:
        raise ValueError("pretrain_sweep.selection_mode must be 'max' or 'min'.")
    if not learning_rates:
        raise ValueError("pretrain_sweep.learning_rates must not be empty.")
    if not batch_sizes:
        raise ValueError("pretrain_sweep.batch_sizes must not be empty.")
    if not task_uncertainty_weights:
        raise ValueError("pretrain_sweep.task_uncertainty_weights must not be empty.")
    _validate_benchmark_eval(cfg)

    os.makedirs(output_dir, exist_ok=True)
    trials_dir = os.path.join(output_dir, "trials")
    keep_trials = as_bool(getattr(getattr(cfg, "pretrain_sweep", None), "keep_all_checkpoints", False))
    best = None
    best_payload = None
    selected_path = os.path.join(cfg.train.dump_dir, "pretrained.pt")

    records: List[Dict] = []
    total = len(learning_rates) * len(batch_sizes) * len(task_uncertainty_weights)
    grid = product(learning_rates, batch_sizes, task_uncertainty_weights)
    for trial_idx, (lr, batch_size, task_weight) in enumerate(grid, start=1):
        trial_name = _trial_name(lr=float(lr), batch_size=int(batch_size), task_weight=float(task_weight))
        candidate_dir = os.path.join(trials_dir, trial_name)
        # Temporary trials leave only their scores; retained trials also support reuse.
        workspace = nullcontext(candidate_dir) if keep_trials else TemporaryDirectory(dir=output_dir)
        with workspace as trial_dir:
            trial_cfg = copy.deepcopy(cfg)
            trial_cfg.train.lr = float(lr)
            trial_cfg.train.head_train_batch_size = int(batch_size)
            trial_cfg.train.task_uncertainty_weight = float(task_weight)
            trial_cfg.train.dump_dir = trial_dir
            benchmark_name = str(trial_cfg.train.benchmark_eval)
            benchmark_jsonl = str(trial_cfg.train.benchmark_eval_jsonl)
            benchmark_cache = str(trial_cfg.train.benchmark_eval_feature_cache_path)
            benchmark_max_samples = int(trial_cfg.train.benchmark_eval_max_samples)
            benchmark_batch_size = int(trial_cfg.train.benchmark_eval_batch_size)
            trial_cfg.train.benchmark_eval = ""

            logging.info(
                "[pretrain-sweep] trial=%d/%d name=%s lr=%s batch_size=%d task_weight=%.6f",
                trial_idx,
                total,
                trial_name,
                _float_tag(float(lr)),
                int(batch_size),
                float(task_weight),
            )
            train_cfg = train_config_from_stage(trial_cfg)
            head_ckpt = os.path.join(trial_dir, "best_auc.pt")
            benchmark_metrics_json = os.path.join(trial_dir, "benchmark_eval_metrics.json")

            reuse = os.path.exists(head_ckpt) and _training_complete(trial_dir, int(train_cfg.epochs))
            if train_cfg.keep_last_checkpoint and not os.path.exists(os.path.join(trial_dir, "last.pt")):
                reuse = False
            if reuse:
                logging.info("[pretrain-sweep] skip training for completed trial=%s checkpoint=%s", trial_name, head_ckpt)
            else:
                if os.path.exists(head_ckpt):
                    logging.info("[pretrain-sweep] found incomplete trial=%s; restarting training from epoch 1", trial_name)
                head_ckpt = run_training(train_cfg, selected_filename="best_auc.pt")

            benchmark_metrics = None
            if reuse and os.path.exists(benchmark_metrics_json):
                benchmark_metrics = _read_json(benchmark_metrics_json)
                if _metric_value(benchmark_metrics, selection_metric) is None:
                    logging.info("[pretrain-sweep] existing benchmark metrics for trial=%s lack %s; re-evaluating", trial_name, selection_metric)
                    benchmark_metrics = None
                else:
                    logging.info("[pretrain-sweep] skip benchmark eval for trial=%s metrics=%s", trial_name, benchmark_metrics_json)
            if benchmark_metrics is None:
                benchmark_metrics = run_benchmark_eval(
                    benchmark=benchmark_name,
                    input_jsonl=benchmark_jsonl,
                    feature_cache_path=benchmark_cache,
                    head_ckpt=str(head_ckpt),
                    save_jsonl="",
                    save_metrics_json=benchmark_metrics_json,
                    device=str(trial_cfg.train.device),
                    feature_mode="full",
                    max_samples=benchmark_max_samples,
                    batch_size=benchmark_batch_size,
                )
            metric_value = _metric_value(benchmark_metrics, selection_metric)
            record = {
                "trial": int(trial_idx),
                "trial_name": trial_name,
                "lr": float(lr),
                "head_train_batch_size": int(batch_size),
                "task_uncertainty_weight": float(task_weight),
                "train_dump_dir": trial_dir if keep_trials else "",
                "head_ckpt": str(head_ckpt) if keep_trials else "",
                "benchmark": benchmark_name,
                "benchmark_jsonl": benchmark_jsonl,
                "benchmark_feature_cache_path": benchmark_cache,
                "benchmark_metrics_json": benchmark_metrics_json if keep_trials else "",
                "selection_metric": selection_metric,
                "selection_value": metric_value,
                "benchmark_metrics": benchmark_metrics,
            }
            if not keep_trials:
                benchmark_metrics["head_ckpt"] = ""
            records.append(record)
            if is_better_trial(record, best, selection_mode):
                best = record
                best_payload = torch_load_cpu(head_ckpt)
            if train_cfg.keep_last_checkpoint and not keep_trials:
                os.makedirs(candidate_dir, exist_ok=True)
                os.replace(os.path.join(trial_dir, "last.pt"), os.path.join(candidate_dir, "last.pt"))
            _write_jsonl(results_jsonl, records)
            logging.info(
                "[pretrain-sweep] completed name=%s selected_checkpoint=%s %s=%s",
                trial_name,
                head_ckpt,
                selection_metric,
                _format_metric(metric_value),
            )

    if best is None:
        raise RuntimeError("No pretrain sweep trial produced a finite selection metric.")
    best["selected_epoch"] = best_payload.get("selected_epoch")
    atomic_torch_save(best_payload, selected_path)
    best["head_ckpt"] = best["head_ckpt"] or selected_path
    best["benchmark_metrics"]["head_ckpt"] = best["head_ckpt"]
    _write_jsonl(results_jsonl, records)
    summary = {
        "selection_metric": selection_metric,
        "selection_mode": selection_mode,
        "best_trial": best,
        "num_trials": len(records),
        "results_jsonl": results_jsonl,
        "trials": records,
    }
    _write_json(best_metrics_json, summary)
    manifest_path = os.path.join(output_dir, "stage_manifest.json")
    write_stage_manifest(
        manifest_path,
        stage="pretrain_sweep",
        selected={
            "trial_name": best.get("trial_name"),
            "lr": best.get("lr"),
            "head_train_batch_size": best.get("head_train_batch_size"),
            "task_uncertainty_weight": best.get("task_uncertainty_weight"),
            "selection_metric": selection_metric,
            "selection_value": best.get("selection_value"),
            "checkpoint": selected_path,
        },
        artifacts={
            "output_dir": output_dir,
            "results_jsonl": results_jsonl,
            "best_metrics_json": best_metrics_json,
            "manifest": manifest_path,
        },
        records=records,
    )
    logging.info(
        "[pretrain-sweep selected] trial=%s lr=%s batch_size=%d task_weight=%.6f %s=%s",
        best["trial_name"],
        _float_tag(float(best["lr"])),
        int(best["head_train_batch_size"]),
        float(best["task_uncertainty_weight"]),
        selection_metric,
        _format_metric(best["selection_value"]),
    )
    return summary


def _validate_benchmark_eval(cfg):
    """Check that the benchmark inputs needed for pretraining trial selection are configured."""
    if not str(getattr(cfg.train, "benchmark_eval", "") or "").strip():
        raise ValueError("train.benchmark_eval is required for pretrain hyperparameter selection.")
    if not str(getattr(cfg.train, "benchmark_eval_jsonl", "") or "").strip():
        raise ValueError("train.benchmark_eval_jsonl is required for pretrain hyperparameter selection.")
    if not str(getattr(cfg.train, "benchmark_eval_feature_cache_path", "") or "").strip():
        raise ValueError("train.benchmark_eval_feature_cache_path is required for pretrain hyperparameter selection.")


def _default_output_dir(cfg) -> str:
    """Derive the sweep directory next to the standalone training output directory."""
    train_dump_dir = str(cfg.train.dump_dir)
    return os.path.join(os.path.dirname(train_dump_dir), "pretrain_sweep")


def _cfg_value(cfg, key: str, default: Any) -> Any:
    """Read an optional sweep setting, using the default when it is absent."""
    if cfg is None:
        return default
    return getattr(cfg, key, default)


def _as_list(values: Any, cast):
    """Cast sweep values from a sequence or a comma-separated string."""
    if isinstance(values, str):
        parts = [part.strip() for part in values.split(",") if part.strip()]
        return [cast(part) for part in parts]
    if values is None:
        return []
    if isinstance(values, (int, float)):
        return [cast(values)]
    return [cast(value) for value in values]


def _metric_value(metrics: Dict, key: str) -> Optional[float]:
    """Read the named metric as a float, or return None if it is missing."""
    value = metrics.get(key)
    if value is None:
        return None
    return float(value)


def _training_complete(trial_dir: str, epochs: int) -> bool:
    """Check whether the trial's logged epochs reach the configured training length."""
    metrics_path = os.path.join(trial_dir, "metrics.jsonl")
    if not os.path.exists(metrics_path):
        return False
    last = None
    with open(metrics_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    last = json.loads(line)
                except json.JSONDecodeError:
                    return False
    if last is None:
        return False
    return int(last.get("epoch", 0)) >= int(epochs)


def _trial_name(lr: float, batch_size: int, task_weight: float) -> str:
    """Build a trial directory label from its training hyperparameters."""
    return f"lr{_float_tag(lr)}_bs{int(batch_size)}_tw{_float_tag(task_weight)}"


def _float_tag(value: float) -> str:
    """Format a numeric hyperparameter for inclusion in a trial name."""
    return f"{float(value):.0e}".replace("+", "")


def _format_metric(value) -> str:
    """Format a metric for display, including missing values."""
    return "n/a" if value is None else f"{float(value):.4f}"


def _read_json(path: str) -> Dict:
    """Read a JSON document from disk."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _write_json(path: str, obj: Dict):
    """Serialize the supplied object as a JSON document."""
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, sort_keys=True)


def _write_jsonl(path: str, rows: List[Dict]):
    """Write one JSON object per line in the supplied row order."""
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
