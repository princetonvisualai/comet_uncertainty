"""Load training-cache tensors and validate candidate rows and cache provenance.

CoMet: Context and Multiplicity Decomposition for Multimodal Uncertainty Estimation

Copyright (c) 2026-present Sanghyuk Chun
SPDX-License-Identifier: MIT
"""

import logging
import os
from dataclasses import dataclass
from typing import Dict, List, Sequence

import torch


@dataclass
class CachedTrainingData:
    feats: torch.Tensor
    task_feats: torch.Tensor
    score_lists: List[List[float]]
    ll_t_lists: List[List[float]]
    corrects: List[int]
    candidate_counts: List[int]
    source_proto_ids: List[int]
    sample_keys: List[str]
    metadata: Dict


def torch_load_cpu(path: str):
    """Load a PyTorch artifact with its tensors mapped to CPU."""
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def load_cached_training_data(path: str, max_rows: int, expected: Dict) -> CachedTrainingData:
    """Validate the cached columns and assemble up to the requested number of rows for training."""
    if not path:
        raise ValueError("--cache_path is required for the refactored trainer.")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Cache file not found: {path}")

    logging.info("[cache] loading cached feature/score rows from %s", path)
    payload = torch_load_cpu(path)
    if not isinstance(payload, dict):
        raise TypeError(f"Expected a dictionary cache payload, got {type(payload).__name__}")
    validate_cache_metadata(payload, expected)

    feats_list = payload.get("feats", [])
    task_feats_list = payload.get("task_feats", [])
    score_rows = payload.get("score_lists", [])
    ll_t_rows = payload.get("ll_t_lists", [])

    total = len(feats_list)
    if total <= 0:
        raise ValueError(f"Cache has no feature rows: {path}")
    if len(task_feats_list) != total:
        raise ValueError(
            "CoMetHead requires task-only features for every row; "
            f"got task_feats={len(task_feats_list)} feats={total}"
        )
    if len(score_rows) != total:
        raise ValueError(f"Cache score row count mismatch: scores={len(score_rows)} feats={total}")
    if len(ll_t_rows) != total:
        raise ValueError(f"Cache prior row count mismatch: ll_t_lists={len(ll_t_rows)} feats={total}")

    n = total if int(max_rows) <= 0 else min(total, int(max_rows))
    if n < total:
        logging.info("[cache] using first %d/%d rows requested by train/val split", n, total)

    feats = torch.stack([x.float() for x in feats_list[:n]], dim=0).float()
    task_feats = torch.stack([x.float() for x in task_feats_list[:n]], dim=0).float()
    if feats.shape != task_feats.shape:
        raise ValueError(f"Feature tensor shape mismatch: feats={tuple(feats.shape)} task_feats={tuple(task_feats.shape)}")

    score_lists = _float_rows(score_rows[:n], "score_lists")
    ll_t_lists = _float_rows(ll_t_rows[:n], "ll_t_lists")
    for idx, (scores, priors) in enumerate(zip(score_lists, ll_t_lists)):
        if len(scores) == 0:
            raise ValueError(f"Cache row {idx} has no candidate scores.")
        if len(scores) != len(priors):
            raise ValueError(
                f"Cache row {idx} has mismatched score/prior lengths: {len(scores)} vs {len(priors)}"
            )

    corrects = [int(v) for v in payload.get("corrects", [])[:n]]
    if len(corrects) != n:
        raise ValueError(f"Cache corrects length mismatch: corrects={len(corrects)} rows={n}")
    candidate_counts = [int(v) for v in payload.get("candidate_counts", [])[:n]]
    if len(candidate_counts) == 0:
        candidate_counts = [len(row) for row in score_lists]
    if len(candidate_counts) != n:
        raise ValueError(f"Cache candidate_counts length mismatch: candidate_counts={len(candidate_counts)} rows={n}")
    source_proto_ids = [int(v) for v in payload.get("source_proto_ids", [])[:n]]
    if len(source_proto_ids) == 0:
        source_proto_ids = [-1 for _ in range(n)]
    if len(source_proto_ids) != n:
        raise ValueError(f"Cache source_proto_ids length mismatch: source_proto_ids={len(source_proto_ids)} rows={n}")

    sample_keys = [str(v) for v in payload.get("sample_keys", [])[:n]]
    if len(sample_keys) not in {0, n}:
        raise ValueError(f"Cache sample_keys length mismatch: sample_keys={len(sample_keys)} rows={n}")

    metadata = dict(payload)
    for key in (
        "feats",
        "task_feats",
        "score_lists",
        "ll_t_lists",
        "sample_keys",
        "corrects",
        "candidate_counts",
        "source_proto_ids",
        "tonly_cache",
    ):
        metadata.pop(key, None)

    logging.info(
        "[cache] loaded rows=%d input_dim=%d avg_candidates=%.2f",
        n,
        int(feats.size(-1)),
        sum(candidate_counts) / max(1, len(candidate_counts)),
    )
    return CachedTrainingData(
        feats=feats,
        task_feats=task_feats,
        score_lists=score_lists,
        ll_t_lists=ll_t_lists,
        corrects=corrects,
        candidate_counts=candidate_counts,
        source_proto_ids=source_proto_ids,
        sample_keys=sample_keys,
        metadata=metadata,
    )


def validate_cache_metadata(payload: Dict, expected: Dict):
    """Compare available cache metadata with the requested model and collection settings."""
    checks = {
        "score_type": str(expected.get("score_type", "")),
        "feature_model_name": str(expected.get("model_name", "")),
        "feature_model_family": str(expected.get("model_family", "")),
        "target_model_name": str(expected.get("target_model_name", "")),
        "target_model_family": str(expected.get("target_model_family", "")),
        "prompt_feature_pooling": str(expected.get("prompt_feature_pooling", "")),
        "use_chat_template": bool(expected.get("use_chat_template", False)),
        "no_truncation": bool(expected.get("no_truncation", False)),
        "shard_strategy": str(expected.get("shard_strategy", "")),
        "train_cache_num_shards": str(expected.get("train_cache_num_shards", "")),
        "train_cache_shard_id": str(expected.get("train_cache_shard_id", "")),
    }
    aliases = {
        "feature_model_name": ("feature_model_name", "model_name"),
        "feature_model_family": ("feature_model_family", "model_family"),
    }
    mismatches = []
    for logical_key, requested in checks.items():
        if requested in {"", "auto"}:
            continue
        candidate_keys = aliases.get(logical_key, (logical_key,))
        if not any(key in payload for key in candidate_keys):
            continue
        cached = None
        for key in candidate_keys:
            if key in payload:
                cached = payload.get(key)
                break
        if isinstance(requested, bool):
            equal = bool(cached) == requested
        else:
            equal = str(cached) == str(requested)
        if not equal:
            mismatches.append(f"{logical_key}: cache={cached!r} requested={requested!r}")

    if str(expected.get("score_type", "")) == "verify":
        cached_verbalizers = payload.get("verbalizers")
        requested_verbalizers = expected.get("verbalizers")
        if cached_verbalizers is not None and requested_verbalizers is not None:
            if str(cached_verbalizers) != str(requested_verbalizers):
                mismatches.append(
                    f"verbalizers: cache={cached_verbalizers!r} requested={requested_verbalizers!r}"
                )
        cached_verify_mode = payload.get("verify_mode")
        requested_verify_mode = expected.get("verify_mode")
        if cached_verify_mode is not None and requested_verify_mode is not None:
            if str(cached_verify_mode) != str(requested_verify_mode):
                mismatches.append(
                    f"verify_mode: cache={cached_verify_mode!r} requested={requested_verify_mode!r}"
                )

    if mismatches:
        raise ValueError(
            "Existing cache was built for a different training configuration.\n"
            + "\n".join(mismatches)
        )


def _float_rows(rows: Sequence[Sequence[float]], name: str) -> List[List[float]]:
    """Convert each row of candidate values into a list of floats."""
    out: List[List[float]] = []
    for idx, row in enumerate(rows):
        try:
            out.append([float(v) for v in row])
        except TypeError as exc:
            raise ValueError(f"Malformed {name} row at index {idx}: {row!r}") from exc
    return out
