"""Measure uncertainty-based error detection on scored benchmark responses.

CoMet: Context and Multiplicity Decomposition for Multimodal Uncertainty Estimation

Copyright (c) 2026-present Sanghyuk Chun
SPDX-License-Identifier: MIT
"""

import json
import logging
import os
from typing import Dict, List, Optional

import torch

from comet_uncertainty.benchmarks.features import load_scored_feature_rows
from comet_uncertainty.benchmarks.scoring import ScoringConfig
from comet_uncertainty.modeling.checkpoint import load_comet_head_checkpoint
from comet_uncertainty.modeling.heads import forward_predictions
from comet_uncertainty.training.metrics import (
    average_precision,
    best_threshold_accuracy,
    finite_or_none,
    fpr95_auroc_for_scores,
    fpr95_auroc_for_uncertainty,
)


def run_from_stage_config(eval_cfg):
    """Evaluate the single benchmark specified by the stage settings."""
    return run(
        benchmark=str(eval_cfg.benchmark),
        input_jsonl=str(eval_cfg.input_jsonl),
        feature_cache_path=str(eval_cfg.feature_cache_path),
        head_ckpt=str(eval_cfg.head_ckpt),
        save_jsonl=str(eval_cfg.save_jsonl),
        save_metrics_json=str(eval_cfg.save_metrics_json),
        device=str(eval_cfg.device),
        feature_mode=str(getattr(eval_cfg, "feature_mode", "full")),
        max_samples=int(eval_cfg.max_samples),
        batch_size=int(getattr(eval_cfg, "batch_size", 256)),
    )


def run(
    benchmark: str,
    input_jsonl: str,
    feature_cache_path: str,
    head_ckpt: str,
    save_jsonl: str,
    save_metrics_json: str,
    device: str,
    feature_mode: str,
    max_samples: int,
    batch_size: int,
):
    """Load the head and cached benchmark rows, compute metrics, and write the requested outputs."""
    device = _device_or_cpu(device)
    head, ckpt = load_comet_head_checkpoint(head_ckpt, device)
    rows = load_scored_feature_rows(
        benchmark=benchmark,
        input_jsonl=input_jsonl,
        feature_cache_path=feature_cache_path,
        feature_mode=feature_mode,
        max_samples=max_samples,
        scoring=ScoringConfig(),
    )
    metrics, pred_rows = evaluate_rows(
        head=head,
        ckpt=ckpt,
        rows=rows,
        device=device,
        batch_size=batch_size,
        collect_rows=bool(save_jsonl),
    )
    metrics.update(
        {
            "benchmark": str(benchmark),
            "input_jsonl": str(input_jsonl),
            "feature_cache_path": str(feature_cache_path),
            "head_ckpt": str(head_ckpt),
            "feature_mode": str(feature_mode),
        }
    )
    if save_jsonl:
        _write_jsonl(save_jsonl, pred_rows)
    if save_metrics_json:
        _write_json(save_metrics_json, metrics)
    logging.info(
        "[eval] benchmark=%s n=%d acc=%.4f AUC↑=%s AP↑=%s FPR↓=%s%s",
        benchmark,
        metrics["n"],
        metrics["accuracy"],
        _format_metric(metrics["auc_unc_incorrect"]),
        _format_metric(metrics["auprc_unc_incorrect"]),
        _format_metric(metrics["fpr95_unc_incorrect"]),
        _format_unanswerable_metrics(metrics),
    )
    return metrics


def evaluate_rows(head, ckpt: Dict, rows, device: str, batch_size: int, collect_rows: bool):
    """Apply the head to scored feature rows in batches and return metrics and optional prediction records."""
    head.eval()
    uncertainties: List[float] = []
    corrects: List[int] = []
    unanswerable_labels: List[int] = []
    unanswerable_uncertainties: List[float] = []
    out_rows: List[Dict] = []
    step = max(1, int(batch_size))
    weight = float(ckpt.get("task_uncertainty_weight", 1.0))
    multiplicity_weight = float(ckpt.get("multiplicity_uncertainty_weight", 1.0))
    with torch.no_grad():
        for start in range(0, len(rows), step):
            batch = rows[start:start + step]
            feat_xt = torch.stack([row.feat_xt for row in batch], dim=0).to(device).float()
            feat_t = torch.stack([row.feat_t for row in batch], dim=0).to(device).float()
            pred = forward_predictions(
                head=head,
                feat_xt=feat_xt,
                feat_t=feat_t,
                task_uncertainty_weight=weight,
                multiplicity_uncertainty_weight=multiplicity_weight,
            )
            unc = pred["u"].detach().cpu().reshape(-1).tolist()
            uncertainties.extend(float(v) for v in unc)
            corrects.extend(int(row.correct) for row in batch)
            if collect_rows:
                u_t = pred["u_t"].detach().cpu().reshape(-1).tolist()
                u_xt = pred["u_xt"].detach().cpu().reshape(-1).tolist()
                for row, score, task_score, xt_score in zip(batch, unc, u_t, u_xt):
                    if row.answerable is not None:
                        unanswerable_labels.append(0 if bool(row.answerable) else 1)
                        unanswerable_uncertainties.append(float(score))
                    out_rows.append(
                        {
                            "id": row.row_id,
                            "answer": row.answer,
                            "correct": int(row.correct),
                            "incorrect": int(row.incorrect),
                            "answerable": row.answerable,
                            "uncertainty": float(score),
                            "u_t": float(task_score),
                            "u_xt": float(xt_score),
                        }
                    )
            else:
                for row, score in zip(batch, unc):
                    if row.answerable is not None:
                        unanswerable_labels.append(0 if bool(row.answerable) else 1)
                        unanswerable_uncertainties.append(float(score))
    incorrect = [1 - int(v) for v in corrects]
    fpr95, auroc = fpr95_auroc_for_uncertainty(corrects, uncertainties)
    best_acc, best_threshold = best_threshold_accuracy(incorrect, uncertainties)
    metrics = {
        "n": int(len(corrects)),
        "accuracy": float(sum(corrects) / max(1, len(corrects))),
        "auc_unc_incorrect": finite_or_none(auroc),
        "fpr95_unc_incorrect": finite_or_none(fpr95),
        "auprc_unc_incorrect": average_precision(incorrect, uncertainties),
        "best_acc_unc_incorrect": finite_or_none(best_acc),
        "best_threshold_unc_incorrect": finite_or_none(best_threshold),
    }
    if unanswerable_labels:
        unans_fpr95, unans_auroc = fpr95_auroc_for_scores(unanswerable_labels, unanswerable_uncertainties)
        metrics.update(
            {
                "answerability_n": int(len(unanswerable_labels)),
                "auc_unc_unanswerable": finite_or_none(unans_auroc),
                "fpr95_unc_unanswerable": finite_or_none(unans_fpr95),
                "auprc_unc_unanswerable": average_precision(unanswerable_labels, unanswerable_uncertainties),
            }
        )
    return metrics, out_rows


def _format_metric(value) -> str:
    """Format a metric for display, including missing values."""
    return "n/a" if value is None else f"{float(value):.4f}"


def _format_unanswerable_metrics(metrics: Dict) -> str:
    """Format the optional metrics for detecting unanswerable questions."""
    if metrics.get("auc_unc_unanswerable") is None:
        return ""
    return (
        " unanswerable_AUC↑=%s unanswerable_AP↑=%s unanswerable_FPR↓=%s"
        % (
            _format_metric(metrics.get("auc_unc_unanswerable")),
            _format_metric(metrics.get("auprc_unc_unanswerable")),
            _format_metric(metrics.get("fpr95_unc_unanswerable")),
        )
    )


def _device_or_cpu(device: str) -> str:
    """Fall back to CPU when the requested CUDA device is unavailable."""
    requested = str(device)
    if requested.startswith("cuda") and not torch.cuda.is_available():
        return "cpu"
    return requested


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
