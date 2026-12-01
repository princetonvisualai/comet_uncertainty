"""Search adaptation hyperparameters and retain the checkpoint selected on validation data.

CoMet: Context and Multiplicity Decomposition for Multimodal Uncertainty Estimation

Copyright (c) 2026-present Sanghyuk Chun
SPDX-License-Identifier: MIT
"""

import json
import logging
import os
from typing import Any, Dict, List, Optional

from comet_uncertainty.artifacts import write_stage_manifest
from comet_uncertainty.config import as_bool
from comet_uncertainty.training.benchmark_adaptation import run as run_adaptation
from comet_uncertainty.training.metrics import is_better_trial, save_adapted_pair


def run_from_stage_config(sweep_cfg, adapt_cfg, train_cfg=None) -> str:
    """Translate the sweep grid, adaptation split settings, and checkpoint paths into one sweep."""
    head_ckpt = str(getattr(adapt_cfg, "head_ckpt", "") or "")
    if not head_ckpt:
        train_dump_dir = "" if train_cfg is None else str(getattr(train_cfg, "dump_dir", "") or "")
        if not train_dump_dir:
            raise ValueError("adapt.head_ckpt is empty and train.dump_dir is unavailable.")
        head_ckpt = os.path.join(train_dump_dir, "pretrained.pt")

    return run(
        adapt_cfg=adapt_cfg,
        head_ckpt=head_ckpt,
        output_dir=str(sweep_cfg.output_dir),
        final_output_ckpt=str(sweep_cfg.final_output_ckpt),
        final_metrics_json=str(getattr(sweep_cfg, "final_metrics_json", "")),
        results_jsonl=str(getattr(sweep_cfg, "results_jsonl", "")),
        batch_sizes=_as_list(getattr(sweep_cfg, "batch_sizes", []), int),
        learning_rates=_as_list(getattr(sweep_cfg, "learning_rates", []), float),
        epochs=int(sweep_cfg.epochs),
        selection_metric=str(getattr(sweep_cfg, "selection_metric", "best_val_auc_unc_incorrect")),
        selection_mode=str(getattr(sweep_cfg, "selection_mode", "max")),
        keep_all_checkpoints=as_bool(getattr(sweep_cfg, "keep_all_checkpoints", False)),
    )


def run(
    adapt_cfg,
    head_ckpt: str,
    output_dir: str,
    final_output_ckpt: str,
    final_metrics_json: str,
    results_jsonl: str,
    batch_sizes: List[int],
    learning_rates: List[float],
    epochs: int,
    selection_metric: str,
    selection_mode: str,
    keep_all_checkpoints: bool = False,
) -> str:
    """Adapt the input head across the configured grid and return the selected checkpoint path."""
    if not batch_sizes:
        raise ValueError("adapt_sweep.batch_sizes must not be empty.")
    if not learning_rates:
        raise ValueError("adapt_sweep.learning_rates must not be empty.")
    if selection_mode not in {"max", "min"}:
        raise ValueError("adapt_sweep.selection_mode must be 'max' or 'min'.")
    if not final_output_ckpt and not keep_all_checkpoints:
        raise ValueError("adapt_sweep.final_output_ckpt is required when keep_all_checkpoints is false.")

    os.makedirs(output_dir, exist_ok=True)
    trials_dir = os.path.join(output_dir, "trials")
    if keep_all_checkpoints:
        os.makedirs(trials_dir, exist_ok=True)
    results_path = results_jsonl or os.path.join(output_dir, "sweep_results.jsonl")

    records: List[Dict] = []
    best_so_far: Optional[Dict] = None
    best_checkpoint = None
    total = len(batch_sizes) * len(learning_rates)
    trial_idx = 0
    for batch_size in batch_sizes:
        for lr in learning_rates:
            trial_idx += 1
            trial_name = f"bs{int(batch_size)}_lr{_lr_tag(float(lr))}"
            if keep_all_checkpoints:
                trial_dir = os.path.join(trials_dir, trial_name)
                trial_ckpt = os.path.join(trial_dir, "adapted.pt")
                trial_metrics_json = os.path.join(trial_dir, "adapt_metrics.json")
                trial_val_jsonl = os.path.join(trial_dir, "adapt_val_predictions.jsonl")
                os.makedirs(trial_dir, exist_ok=True)
            else:
                trial_dir = ""
                trial_ckpt = ""
                trial_metrics_json = ""
                trial_val_jsonl = ""

            logging.info(
                "[adapt-sweep] trial=%d/%d name=%s batch_size=%d lr=%s epochs=%d",
                trial_idx,
                total,
                trial_name,
                int(batch_size),
                _lr_tag(float(lr)),
                int(epochs),
            )
            result = run_adaptation(
                benchmark=str(adapt_cfg.benchmark),
                input_jsonl=str(adapt_cfg.input_jsonl),
                feature_cache_path=str(adapt_cfg.feature_cache_path),
                head_ckpt=str(head_ckpt),
                output_ckpt=trial_ckpt,
                dump_dir=trial_dir,
                save_metrics_json=trial_metrics_json,
                save_val_jsonl=trial_val_jsonl,
                device=str(adapt_cfg.device),
                seed=int(adapt_cfg.seed),
                val_fraction=float(adapt_cfg.val_fraction),
                batch_size=int(batch_size),
                epochs=int(epochs),
                lr=float(lr),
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
                write_checkpoint=bool(keep_all_checkpoints),
                return_payload=True,
            )
            metrics = result["metrics"]
            metric_value = _metric_value(metrics, selection_metric)
            record = {
                "trial": int(trial_idx),
                "trial_name": trial_name,
                "batch_size": int(batch_size),
                "lr": float(lr),
                "epochs": int(epochs),
                "output_ckpt": trial_ckpt,
                "retained_ckpt": trial_ckpt if keep_all_checkpoints else "",
                "checkpoint_retained": bool(keep_all_checkpoints),
                "metrics_json": trial_metrics_json,
                "val_predictions_jsonl": trial_val_jsonl,
                "selection_metric": selection_metric,
                "selection_value": metric_value,
                "best_epoch": metrics.get("best_epoch"),
                "best_val_auc_unc_incorrect": metrics.get("best_val_auc_unc_incorrect"),
                "best_val_auprc_unc_incorrect": metrics.get("best_val_auprc_unc_incorrect"),
                "best_val_fpr95_unc_incorrect": metrics.get("best_val_fpr95_unc_incorrect"),
            }
            records.append(record)
            if is_better_trial(record, best_so_far, selection_mode):
                best_so_far = record
                best_checkpoint = result["checkpoint"]
            _write_jsonl(results_path, records)
            logging.info(
                "[adapt-sweep] completed name=%s selected_epoch=%s %s=%s",
                trial_name,
                record["best_epoch"],
                selection_metric,
                _format_metric(metric_value),
            )

    best = _select_best(records, selection_mode)
    if final_output_ckpt:
        if best_checkpoint is None:
            raise RuntimeError("Best adaptation checkpoint payload is unavailable.")
        save_adapted_pair(best_checkpoint, head_ckpt, final_output_ckpt)
        best["retained_ckpt"] = final_output_ckpt
        best["checkpoint_retained"] = True
    best_summary = {
        "selection_metric": selection_metric,
        "selection_mode": selection_mode,
        "keep_all_checkpoints": bool(keep_all_checkpoints),
        "best_trial": best,
        "num_trials": len(records),
        "results_jsonl": results_path,
        "final_output_ckpt": final_output_ckpt,
        "trials": records,
    }
    best_path = final_metrics_json or os.path.join(output_dir, "best_metrics.json")
    _write_json(best_path, best_summary)
    manifest_path = os.path.join(output_dir, "stage_manifest.json")
    write_stage_manifest(
        manifest_path,
        stage="adapt_sweep",
        selected={
            "trial_name": best.get("trial_name"),
            "batch_size": best.get("batch_size"),
            "lr": best.get("lr"),
            "selection_metric": selection_metric,
            "selection_value": best.get("selection_value"),
            "checkpoint": best.get("retained_ckpt") or best.get("output_ckpt"),
        },
        artifacts={
            "input_head_ckpt": str(head_ckpt),
            "output_dir": output_dir,
            "results_jsonl": results_path,
            "best_metrics_json": best_path,
            "final_output_ckpt": final_output_ckpt,
            "manifest": manifest_path,
        },
        records=records,
        extra={"keep_all_checkpoints": bool(keep_all_checkpoints)},
    )
    logging.info(
        "[adapt-sweep selected] trial=%s batch_size=%d lr=%s selected_epoch=%s %s=%s final_output_ckpt=%s",
        best["trial_name"],
        int(best["batch_size"]),
        _lr_tag(float(best["lr"])),
        best["best_epoch"],
        selection_metric,
        _format_metric(best["selection_value"]),
        final_output_ckpt,
    )
    return str(best.get("retained_ckpt") or final_output_ckpt or best["output_ckpt"])


def _as_list(values: Any, cast):
    """Cast sweep values from a sequence or a comma-separated string."""
    if isinstance(values, str):
        parts = [part.strip() for part in values.split(",") if part.strip()]
        return [cast(part) for part in parts]
    return [cast(value) for value in values]


def _select_best(records: List[Dict], mode: str) -> Dict:
    """Select the trial with the best available metric in the requested direction."""
    valid = [record for record in records if record["selection_value"] is not None]
    if not valid:
        raise RuntimeError("No adaptation sweep trial produced a finite selection metric.")
    reverse = mode == "max"
    return sorted(valid, key=lambda row: float(row["selection_value"]), reverse=reverse)[0]


def _metric_value(metrics: Dict, key: str) -> Optional[float]:
    """Read the named metric as a float, or return None if it is missing."""
    value = metrics.get(key)
    if value is None:
        return None
    return float(value)


def _lr_tag(value: float) -> str:
    """Format a learning rate in scientific notation for trial names."""
    return f"{float(value):.0e}"


def _format_metric(value) -> str:
    """Format a metric for display, including missing values."""
    return "n/a" if value is None else f"{float(value):.4f}"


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
