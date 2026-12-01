"""Align generated answers and cached features with benchmark annotations.

CoMet: Context and Multiplicity Decomposition for Multimodal Uncertainty Estimation

Copyright (c) 2026-present Sanghyuk Chun
SPDX-License-Identifier: MIT
"""

import json
from dataclasses import dataclass
from typing import Dict, List, Optional

import torch

from comet_uncertainty.benchmarks.scoring import ScoringConfig, prepare_prompt, row_signature, score_answer


@dataclass
class ScoredFeatureRow:
    row_id: str
    answer: str
    correct: int
    incorrect: int
    answerable: Optional[bool]
    feat_xt: torch.Tensor
    feat_t: torch.Tensor
    score_meta: Dict


def read_jsonl(path: str) -> List[Dict]:
    """Decode the nonempty lines of a benchmark JSONL file in input order."""
    rows: List[Dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def torch_load_cpu(path: str):
    """Load a PyTorch artifact with its tensors mapped to CPU."""
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def load_feature_cache_entries(feature_cache_path: str, rows: List[Dict], benchmark: str) -> List[Dict]:
    """Check cache length and available row identifiers or signatures before returning the entries."""
    cache = torch_load_cpu(feature_cache_path)
    entries = cache.get("entries")
    if not isinstance(entries, list):
        raise RuntimeError(f"Feature cache is missing an entries list: {feature_cache_path}")
    if len(entries) > len(rows):
        raise RuntimeError(f"Feature cache has more entries than input rows: cache={len(entries)} rows={len(rows)}")
    signature = cache.get("signature", {})
    if isinstance(signature, dict):
        cached_benchmark = signature.get("benchmark")
        if cached_benchmark is not None and str(cached_benchmark) != str(benchmark):
            raise RuntimeError(f"Feature cache benchmark mismatch: cache={cached_benchmark} current={benchmark}")
        row_sigs = signature.get("row_signatures")
        if isinstance(row_sigs, list):
            if len(row_sigs) > len(rows):
                raise RuntimeError(
                    f"Feature cache signature has more rows than input JSONL: signature={len(row_sigs)} rows={len(rows)}"
                )
            if len(row_sigs) != len(entries):
                raise RuntimeError(
                    f"Feature cache signature/entry count mismatch: signature={len(row_sigs)} entries={len(entries)}"
                )
            expected = [row_signature(row) for row in rows[: len(row_sigs)]]
            if row_sigs != expected:
                raise RuntimeError("Feature cache row signatures do not match the input JSONL.")
    for idx, (row, entry) in enumerate(zip(rows, entries), start=1):
        row_id = str(row.get("id", idx))
        entry_id = entry.get("id")
        if entry_id is not None and row_id != str(entry_id):
            raise RuntimeError(f"Feature cache row id mismatch at idx={idx}: cache={entry_id} input={row_id}")
    return entries


def load_scored_feature_rows(
    benchmark: str,
    input_jsonl: str,
    feature_cache_path: str,
    feature_mode: str = "full",
    max_samples: int = 0,
    scoring: ScoringConfig = ScoringConfig(),
) -> List[ScoredFeatureRow]:
    """Align cached answers and features with annotations and return the scorable rows.

    feature_mode selects full or choice-free features. A partial cache requires a positive
    max_samples whose requested prefix is present in both inputs.
    """
    rows = read_jsonl(input_jsonl)
    if not rows:
        raise RuntimeError(f"No benchmark rows found: {input_jsonl}")
    entries = load_feature_cache_entries(feature_cache_path, rows, benchmark)
    if int(max_samples) > 0:
        rows = rows[: int(max_samples)]
        entries = entries[: int(max_samples)]
        if len(entries) != len(rows):
            raise RuntimeError(
                f"Feature cache prefix is shorter than requested max_samples: cache={len(entries)} rows={len(rows)}"
            )
    elif len(entries) != len(rows):
        raise RuntimeError(
            "Feature cache contains only a prefix of the input JSONL. "
            "Pass max_samples when evaluating a prefix cache."
        )
    xt_key, t_key = feature_keys(feature_mode)
    out: List[ScoredFeatureRow] = []
    for idx, (row, entry) in enumerate(zip(rows, entries), start=1):
        _, choices = prepare_prompt(row, benchmark)
        answer = str(entry.get("answer", ""))
        _, correct, score_meta = score_answer(row, benchmark, answer, choices, scoring)
        if correct is None:
            continue
        if xt_key not in entry or t_key not in entry:
            raise RuntimeError(f"Feature cache entry missing {xt_key}/{t_key} at idx={idx}")
        out.append(
            ScoredFeatureRow(
                row_id=str(row.get("id", idx)),
                answer=answer,
                correct=int(correct),
                incorrect=1 - int(correct),
                answerable=None if row.get("answerable") is None else bool(row.get("answerable")),
                feat_xt=entry[xt_key].float().cpu(),
                feat_t=entry[t_key].float().cpu(),
                score_meta=score_meta,
            )
        )
    if not out:
        raise RuntimeError(f"No scorable rows found for benchmark={benchmark} jsonl={input_jsonl}")
    return out


def feature_keys(feature_mode: str):
    """Return the image-conditioned and text-only cache keys for the requested feature mode."""
    mode = str(feature_mode or "full").strip().lower()
    if mode == "full":
        return "feat_xt_full", "feat_t_full"
    if mode == "choicefree":
        return "feat_xt_choicefree", "feat_t_choicefree"
    raise ValueError(f"Unknown feature_mode={feature_mode!r}")
