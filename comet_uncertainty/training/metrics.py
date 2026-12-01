"""Compute error-detection metrics and aggregate statistics across training batches.

CoMet: Context and Multiplicity Decomposition for Multimodal Uncertainty Estimation

Copyright (c) 2026-present Sanghyuk Chun
SPDX-License-Identifier: MIT
"""

import json
import math
import os
import shutil
import tempfile
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch


def atomic_torch_save(obj: Dict, path: str):
    """Write a PyTorch payload to a temporary file before replacing its destination."""
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def copy_checkpoint(source: str, target: str):
    """Atomically publish a byte-for-byte copy of a selected head."""
    if os.path.realpath(source) == os.path.realpath(target):
        return
    directory = os.path.dirname(target) or "."
    os.makedirs(directory, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as tmp:
        try:
            with open(source, "rb") as stream:
                shutil.copyfileobj(stream, tmp)
            tmp.flush()
            os.replace(tmp.name, target)
        finally:
            if os.path.exists(tmp.name):
                os.unlink(tmp.name)


def save_adapted_pair(payload: Dict, source: str, target: str):
    """Publish the adapted head alongside the exact pretrained weights used to initialize it."""
    parent = os.path.join(os.path.dirname(target), "pretrained.pt")
    if os.path.realpath(target) in {os.path.realpath(source), os.path.realpath(parent)}:
        raise ValueError("The adapted checkpoint needs a distinct path from its pretrained input and copy.")
    copy_checkpoint(source, parent)
    atomic_torch_save(dict(payload, adapted_from_head_ckpt=source, pretrained_checkpoint=parent), target)


def write_jsonl(path: str, rows: Iterable[Dict]):
    """Serialize the supplied rows as newline-delimited JSON."""
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def auc(scores: List[float], labels: List[int]) -> Optional[float]:
    """Compute rank-based ROC AUC, or return None when the labels cannot define it."""
    if len(scores) == 0 or len(scores) != len(labels):
        return None
    pos = [s for s, y in zip(scores, labels) if int(y) == 1]
    neg = [s for s, y in zip(scores, labels) if int(y) == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None

    sorted_pairs = sorted(zip(scores, labels), key=lambda x: float(x[0]))
    rank = 1
    sum_ranks_pos = 0.0
    for _, y in sorted_pairs:
        if int(y) == 1:
            sum_ranks_pos += rank
        rank += 1
    n_pos = len(pos)
    n_neg = len(neg)
    return float((sum_ranks_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def average_precision(labels: List[int], scores: List[float]) -> Optional[float]:
    """Average precision at positive-label ranks after sorting by descending score."""
    if len(labels) == 0 or len(labels) != len(scores):
        return None
    n_pos = sum(1 for y in labels if int(y) == 1)
    if n_pos == 0:
        return None
    order = sorted(range(len(scores)), key=lambda i: float(scores[i]), reverse=True)
    hit = 0
    total = 0.0
    for rank, idx in enumerate(order, start=1):
        if int(labels[idx]) == 1:
            hit += 1
            total += hit / float(rank)
    return float(total / float(n_pos))


def fpr95_auroc_for_scores(labels: List[int], scores: List[float]) -> Tuple[Optional[float], Optional[float]]:
    """Return FPR at 95 percent recall and ROC AUC with higher scores indicating positives."""
    if len(labels) == 0 or len(labels) != len(scores):
        return None, None
    y_true = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    positives = int(y_true.sum())
    negatives = int((1 - y_true).sum())
    if positives == 0 or negatives == 0:
        return None, None
    order = np.argsort(scores)[::-1]
    y = y_true[order]
    tps = np.cumsum(y)
    fps = np.cumsum(1 - y)
    tpr = np.concatenate([[0.0], tps / float(positives)])
    fpr = np.concatenate([[0.0], fps / float(negatives)])
    auroc = float(np.trapz(tpr, fpr))
    mask = tpr >= 0.95
    fpr95 = 1.0 if not np.any(mask) else float(np.min(fpr[mask]))
    return fpr95, auroc


def fpr95_auroc_for_uncertainty(corrects: List[int], uncertainties: List[float]) -> Tuple[Optional[float], Optional[float]]:
    """Measure correct-answer detection using negative uncertainty as the confidence score."""
    return fpr95_auroc_for_scores(corrects, [-float(value) for value in uncertainties])


def best_threshold_accuracy(labels: List[int], scores: List[float]) -> Tuple[float, float]:
    """Return the best accuracy and its threshold for predicting positives at or above the cutoff."""
    if len(labels) == 0 or len(labels) != len(scores):
        return float("nan"), float("nan")
    pairs = sorted(zip(scores, labels), key=lambda x: float(x[0]))
    thresholds = [-float("inf")]
    thresholds.extend(float(s) for s, _ in pairs)
    thresholds.append(float("inf"))

    best_acc = -1.0
    best_t = float("nan")
    for t in thresholds:
        correct = 0
        for s, y in zip(scores, labels):
            pred = 1 if float(s) >= t else 0
            if pred == int(y):
                correct += 1
        acc = correct / float(len(labels))
        if acc > best_acc:
            best_acc = acc
            best_t = t
    return float(best_acc), float(best_t)


def finite_or_none(value: Optional[float]) -> Optional[float]:
    """Convert a finite value to float and map missing or nonfinite values to None."""
    if value is None:
        return None
    value = float(value)
    if math.isnan(value) or math.isinf(value):
        return None
    return value


def safe_corr(a: np.ndarray, b: np.ndarray) -> Optional[float]:
    """Compute Pearson correlation when both arrays have matching lengths and nonnegligible variance."""
    if a.size == 0 or b.size == 0 or a.size != b.size:
        return None
    if float(np.std(a)) < 1e-12 or float(np.std(b)) < 1e-12:
        return None
    value = float(np.corrcoef(a, b)[0, 1])
    if math.isnan(value):
        return None
    return value


def safe_std(values: List[float]) -> float:
    """Compute population standard deviation, returning zero for an empty sequence."""
    if not values:
        return 0.0
    return float(np.std(np.asarray(values, dtype=np.float64)))


def is_better_trial(record: Dict, best: Optional[Dict], mode: str) -> bool:
    """Check whether the current selection value improves on the best trial."""
    if record.get("selection_value") is None:
        return False
    if best is None or best.get("selection_value") is None:
        return True
    current = float(record["selection_value"])
    previous = float(best["selection_value"])
    return current > previous if mode == "max" else current < previous


class RunningAverages:
    def __init__(self):
        """Initialize a shared sample count and per-metric weighted totals."""
        self.totals: Dict[str, float] = {}
        self.count = 0

    def update(self, size: int, **values: float):
        """Add batch means to the running totals weighted by the batch size."""
        size = int(size)
        self.count += size
        for key, value in values.items():
            self.totals[key] = self.totals.get(key, 0.0) + float(value) * size

    def mean(self, key: str) -> float:
        """Return the sample-weighted mean of a named metric."""
        if self.count <= 0:
            return 0.0
        return float(self.totals.get(key, 0.0) / float(self.count))

    def as_dict(self, prefix: str) -> Dict[str, float]:
        """Export all accumulated means with a prefix on each metric name."""
        return {f"{prefix}_{key}": self.mean(key) for key in sorted(self.totals)}
