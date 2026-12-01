"""Evaluate one checkpoint over an ordered benchmark suite and summarize its metrics.

CoMet: Context and Multiplicity Decomposition for Multimodal Uncertainty Estimation

Copyright (c) 2026-present Sanghyuk Chun
SPDX-License-Identifier: MIT
"""

import json
import logging
import os
from typing import Any, Dict, List

import torch

from comet_uncertainty.artifacts import write_stage_manifest
from comet_uncertainty.benchmarks.evaluate import evaluate_rows
from comet_uncertainty.benchmarks.features import load_scored_feature_rows
from comet_uncertainty.benchmarks.scoring import ScoringConfig
from comet_uncertainty.config import as_bool
from comet_uncertainty.modeling.checkpoint import load_comet_head_checkpoint


def run_from_stage_config(eval_suite_cfg):
    """Unpack the evaluation-suite settings and return per-benchmark results."""
    return run(
        head_ckpt=str(eval_suite_cfg.head_ckpt),
        output_dir=str(eval_suite_cfg.output_dir),
        benchmarks=list(eval_suite_cfg.benchmarks),
        summary_metrics_json=str(getattr(eval_suite_cfg, "summary_metrics_json", "")),
        save_predictions=as_bool(getattr(eval_suite_cfg, "save_predictions", True)),
        device=str(eval_suite_cfg.device),
        feature_mode=str(getattr(eval_suite_cfg, "feature_mode", "full")),
        batch_size=int(getattr(eval_suite_cfg, "batch_size", 256)),
        max_samples=int(getattr(eval_suite_cfg, "max_samples", 0)),
    )


def run(
    head_ckpt: str,
    output_dir: str,
    benchmarks: List[Any],
    summary_metrics_json: str,
    save_predictions: bool,
    device: str,
    feature_mode: str,
    batch_size: int,
    max_samples: int,
) -> List[Dict]:
    """Score cached features with one head, write each benchmark's results, and return the suite summary rows."""
    if not benchmarks:
        raise ValueError("eval_suite.benchmarks must contain at least one benchmark.")
    os.makedirs(output_dir, exist_ok=True)
    device = _device_or_cpu(device)
    head, ckpt = load_comet_head_checkpoint(head_ckpt, device)

    summary: List[Dict] = []
    for item in benchmarks:
        label = str(_get(item, "name", _get(item, "benchmark", "")))
        benchmark = str(_get(item, "benchmark", label))
        if not label or not benchmark:
            raise ValueError("Each eval_suite benchmark requires name and benchmark.")
        input_jsonl = str(_get(item, "input_jsonl", ""))
        feature_cache_path = str(_get(item, "feature_cache_path", ""))
        if not input_jsonl or not feature_cache_path:
            raise ValueError(f"eval_suite benchmark {label!r} is missing input_jsonl or feature_cache_path.")

        item_feature_mode = str(_get(item, "feature_mode", feature_mode))
        item_max_samples = int(_get(item, "max_samples", max_samples))
        item_batch_size = int(_get(item, "batch_size", batch_size))
        save_jsonl = str(_get(item, "save_jsonl", os.path.join(output_dir, f"{label}_predictions.jsonl")))
        save_metrics_json = str(_get(item, "save_metrics_json", os.path.join(output_dir, f"{label}_metrics.json")))

        rows = load_scored_feature_rows(
            benchmark=benchmark,
            input_jsonl=input_jsonl,
            feature_cache_path=feature_cache_path,
            feature_mode=item_feature_mode,
            max_samples=item_max_samples,
            scoring=ScoringConfig(),
        )
        metrics, pred_rows = evaluate_rows(
            head=head,
            ckpt=ckpt,
            rows=rows,
            device=device,
            batch_size=item_batch_size,
            collect_rows=bool(save_predictions),
        )
        metrics.update(
            {
                "name": label,
                "benchmark": benchmark,
                "input_jsonl": input_jsonl,
                "feature_cache_path": feature_cache_path,
                "head_ckpt": str(head_ckpt),
                "feature_mode": item_feature_mode,
                "save_jsonl": save_jsonl if save_predictions else "",
                "save_metrics_json": save_metrics_json,
            }
        )
        if save_predictions:
            _write_jsonl(save_jsonl, pred_rows)
        _write_json(save_metrics_json, metrics)
        summary.append(metrics)
        logging.info(
            "[eval-suite] name=%s benchmark=%s n=%d acc=%.4f AUC↑=%s AP↑=%s FPR↓=%s%s",
            label,
            benchmark,
            metrics["n"],
            metrics["accuracy"],
            _format_metric(metrics["auc_unc_incorrect"]),
            _format_metric(metrics["auprc_unc_incorrect"]),
            _format_metric(metrics["fpr95_unc_incorrect"]),
            _format_unanswerable_metrics(metrics),
        )

    summary_path = summary_metrics_json or os.path.join(output_dir, "summary_metrics.json")
    summary_txt_path = _summary_txt_path(summary_path)
    _write_json(summary_path, {"head_ckpt": str(head_ckpt), "benchmarks": summary})
    _write_text(summary_txt_path, _summary_text(summary))
    manifest_path = os.path.join(output_dir, "stage_manifest.json")
    write_stage_manifest(
        manifest_path,
        stage="eval_suite",
        selected={},
        artifacts={
            "head_ckpt": str(head_ckpt),
            "output_dir": output_dir,
            "summary_metrics_json": summary_path,
            "summary_metrics_txt": summary_txt_path,
            "manifest": manifest_path,
        },
        records=summary,
    )
    _log_summary(summary)
    return summary


def _get(node, key: str, default=None):
    """Read a configuration field, returning the supplied default when it is absent."""
    return getattr(node, key, default)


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


def _log_summary(rows: List[Dict]):
    """Log the suite's formatted benchmark metrics."""
    logging.info("[eval-suite-summary]")
    print(_summary_text(rows), end="")


def _summary_text(rows: List[Dict]) -> str:
    """Render the benchmark metrics as a plain-text summary."""
    lines = ["benchmark,n,acc,AUC↑,AP↑,FPR↓,unanswerable_AUC↑,unanswerable_AP↑,unanswerable_FPR↓"]
    for row in rows:
        lines.append(
            f'{row["name"]},{row["n"]},{row["accuracy"]:.4f},'
            f'{_format_metric(row.get("auc_unc_incorrect"))},{_format_metric(row.get("auprc_unc_incorrect"))},'
            f'{_format_metric(row.get("fpr95_unc_incorrect"))},{_format_metric(row.get("auc_unc_unanswerable"))},'
            f'{_format_metric(row.get("auprc_unc_unanswerable"))},{_format_metric(row.get("fpr95_unc_unanswerable"))}'
        )
    return "\n".join(lines) + "\n"


def _summary_txt_path(summary_json_path: str) -> str:
    """Derive the companion text summary path from the JSON output filename."""
    root, ext = os.path.splitext(summary_json_path)
    if ext:
        return root + ".txt"
    return summary_json_path + ".txt"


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


def _write_text(path: str, text: str):
    """Write a plain-text evaluation summary to disk."""
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
