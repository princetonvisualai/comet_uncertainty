"""Evaluate a head during training using benchmark features already in memory.

CoMet: Context and Multiplicity Decomposition for Multimodal Uncertainty Estimation

Copyright (c) 2026-present Sanghyuk Chun
SPDX-License-Identifier: MIT
"""

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional

import torch

from comet_uncertainty.benchmarks.features import load_scored_feature_rows
from comet_uncertainty.modeling.heads import forward_predictions
from comet_uncertainty.training.metrics import (
    auc,
    average_precision,
    best_threshold_accuracy,
    finite_or_none,
    fpr95_auroc_for_uncertainty,
)


@dataclass
class CachedBenchmark:
    benchmark: str
    input_jsonl: str
    feature_cache_path: str
    corrects: List[int]
    feat_xt: torch.Tensor
    feat_t: torch.Tensor


def load_cached_benchmark(
    benchmark: str,
    input_jsonl: str,
    feature_cache_path: str,
    max_samples: int = 0,
) -> Optional[CachedBenchmark]:
    """Stack scored benchmark features and correctness labels, or return None for a disabled benchmark."""
    benchmark = str(benchmark or "").strip().lower()
    if not benchmark:
        return None
    if not input_jsonl:
        raise ValueError("benchmark_eval_jsonl is required when benchmark_eval is set.")
    if not feature_cache_path:
        raise ValueError("benchmark_eval_feature_cache_path is required when benchmark_eval is set.")

    rows = load_scored_feature_rows(
        benchmark=benchmark,
        input_jsonl=input_jsonl,
        feature_cache_path=feature_cache_path,
        feature_mode="full",
        max_samples=max_samples,
    )
    corrects = [row.correct for row in rows]
    feat_xt = [row.feat_xt for row in rows]
    feat_t = [row.feat_t for row in rows]

    if len(corrects) == 0:
        raise RuntimeError(f"Benchmark eval cache produced zero scorable rows: {input_jsonl}")
    payload = CachedBenchmark(
        benchmark=benchmark,
        input_jsonl=str(input_jsonl),
        feature_cache_path=str(feature_cache_path),
        corrects=corrects,
        feat_xt=torch.stack(feat_xt, dim=0).float(),
        feat_t=torch.stack(feat_t, dim=0).float(),
    )
    logging.info(
        "[benchmark-eval] loaded benchmark=%s n=%d cache=%s",
        payload.benchmark,
        len(payload.corrects),
        payload.feature_cache_path,
    )
    return payload


def evaluate_cached_benchmark(
    head,
    payload: CachedBenchmark,
    device: str,
    task_uncertainty_weight: float,
    multiplicity_uncertainty_weight: float = 1.0,
    batch_size: int = 256,
) -> Dict[str, Optional[float]]:
    """Predict uncertainty in batches and measure how well it separates correct and incorrect answers."""
    was_training = head.training
    head.eval()
    uncertainties: List[float] = []
    step = max(1, int(batch_size))
    with torch.no_grad():
        for start in range(0, len(payload.corrects), step):
            end = min(start + step, len(payload.corrects))
            pred = forward_predictions(
                head=head,
                feat_xt=payload.feat_xt[start:end].to(device).float(),
                feat_t=payload.feat_t[start:end].to(device).float(),
                task_uncertainty_weight=float(task_uncertainty_weight),
                multiplicity_uncertainty_weight=float(multiplicity_uncertainty_weight),
            )
            uncertainties.extend(pred["u"].detach().cpu().reshape(-1).tolist())
    if was_training:
        head.train()

    corrects = [int(v) for v in payload.corrects]
    incorrect = [1 - int(v) for v in corrects]
    fpr95, auroc = fpr95_auroc_for_uncertainty(corrects, uncertainties)
    best_acc, best_threshold = best_threshold_accuracy(incorrect, uncertainties)
    return {
        "benchmark": payload.benchmark,
        "input_jsonl": payload.input_jsonl,
        "feature_cache_path": payload.feature_cache_path,
        "n": int(len(corrects)),
        "accuracy": float(sum(corrects) / max(1, len(corrects))),
        "unc_auc_incorrect": None if auroc is None else float(auroc),
        "unc_auc_incorrect_rank": auc(uncertainties, incorrect),
        "unc_fpr95_incorrect": None if fpr95 is None else float(fpr95),
        "unc_best_acc_incorrect": finite_or_none(best_acc),
        "unc_best_threshold_incorrect": finite_or_none(best_threshold),
        "unc_auprc_incorrect": average_precision(incorrect, uncertainties),
    }
