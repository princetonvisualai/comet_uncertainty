"""Validate and merge training-cache shards into a single cache.

CoMet: Context and Multiplicity Decomposition for Multimodal Uncertainty Estimation

Copyright (c) 2026-present Sanghyuk Chun
SPDX-License-Identifier: MIT
"""

import glob
import logging
import os
from typing import Dict, List, Sequence

from comet_uncertainty.cache.io import torch_load_cpu
from comet_uncertainty.training.metrics import atomic_torch_save


ROW_KEYS = (
    "feats",
    "task_feats",
    "score_lists",
    "ll_t_lists",
    "corrects",
    "candidate_counts",
    "source_proto_ids",
    "sample_keys",
)

IGNORED_METADATA_KEYS = set(ROW_KEYS) | {
    "train_cache_shard_id",
    "train_cache_shard_target_rows",
}


def main(
    input_paths,
    output_path: str,
    expected_rows: int = 0,
    truncate_to: int = 0,
    require_complete_shards: bool = True,
):
    """Expand input shard paths, merge their rows, and return the output filename."""
    paths = _expand_input_paths(input_paths)
    merge_train_cache_shards(
        input_paths=paths,
        output_path=output_path,
        expected_rows=int(expected_rows),
        truncate_to=int(truncate_to),
        require_complete_shards=bool(require_complete_shards),
    )
    return output_path


def merge_train_cache_shards(
    input_paths: Sequence[str],
    output_path: str,
    expected_rows: int = 0,
    truncate_to: int = 0,
    require_complete_shards: bool = True,
) -> Dict:
    """Merge compatible cache shards and return the payload saved to output_path.

    Duplicate sample keys raise an error. When requested, truncation is applied before the final
    row count is checked against expected_rows.
    """
    paths = [str(path) for path in input_paths if str(path)]
    if not paths:
        raise ValueError("No input cache shards were provided.")
    if not output_path:
        raise ValueError("output_path is required.")

    payloads = []
    for path in paths:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Cache shard not found: {path}")
        payload = torch_load_cpu(path)
        if not isinstance(payload, dict):
            raise TypeError(f"Expected dict cache shard at {path}, got {type(payload).__name__}")
        _validate_payload_rows(payload, path)
        payloads.append((path, payload))

    _validate_compatible_metadata(payloads)
    _validate_complete_shards(payloads, require_complete_shards=require_complete_shards)

    merged = {key: [] for key in ROW_KEYS}
    seen_keys: Dict[str, str] = {}
    duplicates: List[str] = []
    for path, payload in payloads:
        keys = [str(key) for key in payload["sample_keys"]]
        local_seen = set()
        for row_idx, key in enumerate(keys):
            if key in local_seen:
                duplicates.append(f"{key} duplicated within {path} row={row_idx}")
            local_seen.add(key)
            if key in seen_keys:
                duplicates.append(f"{key} duplicated across {seen_keys[key]} and {path}")
            else:
                seen_keys[key] = path
        for row_key in ROW_KEYS:
            merged[row_key].extend(payload[row_key])

    if duplicates:
        examples = "\n".join(duplicates[:10])
        raise RuntimeError(
            f"Duplicate sample_keys found while merging {len(paths)} shards. "
            "Refusing to silently drop rows.\n"
            + examples
        )

    total_rows = len(merged["sample_keys"])
    if int(truncate_to) > 0:
        if total_rows < int(truncate_to):
            raise RuntimeError(f"Cannot truncate merged cache to {truncate_to}; only {total_rows} rows are available.")
        for row_key in ROW_KEYS:
            merged[row_key] = merged[row_key][: int(truncate_to)]
        total_rows = int(truncate_to)

    if int(expected_rows) > 0 and total_rows != int(expected_rows):
        raise RuntimeError(f"Merged cache row count mismatch: got {total_rows}, expected {int(expected_rows)}.")

    output = dict(payloads[0][1])
    for row_key in ROW_KEYS:
        output[row_key] = merged[row_key]
    output["merged_from_shards"] = paths
    output["merged_num_rows"] = int(total_rows)
    output["train_cache_shard_id"] = -1
    output["train_cache_shard_target_rows"] = int(total_rows)

    atomic_torch_save(output, output_path)
    logging.info("[train-cache:merge] wrote rows=%d shards=%d path=%s", total_rows, len(paths), output_path)
    return output


def _expand_input_paths(input_paths) -> List[str]:
    """Resolve the supplied shard paths and glob patterns to input filenames."""
    if isinstance(input_paths, str):
        raw_parts = input_paths.replace(",", "\n").splitlines()
    else:
        raw_parts = list(input_paths)
    paths: List[str] = []
    for raw in raw_parts:
        part = str(raw).strip()
        if not part:
            continue
        if any(ch in part for ch in "*?["):
            paths.extend(sorted(glob.glob(part)))
        else:
            paths.append(part)
    return paths


def _validate_payload_rows(payload: Dict, path: str):
    """Check that a shard's required per-sample columns have consistent lengths."""
    lengths = {}
    for key in ROW_KEYS:
        value = payload.get(key)
        if not isinstance(value, list):
            raise RuntimeError(f"Cache shard {path} is missing list field {key!r}.")
        lengths[key] = len(value)
    expected = lengths["sample_keys"]
    bad = {key: value for key, value in lengths.items() if value != expected}
    if bad:
        raise RuntimeError(f"Cache shard {path} has mismatched row lengths: {bad}; sample_keys={expected}")
    if expected == 0:
        raise RuntimeError(f"Cache shard {path} has zero rows.")


def _validate_compatible_metadata(payloads):
    """Check that input shards agree on the settings needed to combine their rows."""
    _, first = payloads[0]
    reference = _metadata(first)
    for path, payload in payloads[1:]:
        current = _metadata(payload)
        if current != reference:
            raise RuntimeError(f"Cache shard metadata mismatch for {path}.")


def _validate_complete_shards(payloads, require_complete_shards: bool):
    """Check shard identifiers and, when requested, require a complete shard set."""
    if not require_complete_shards:
        return
    shard_counts = {payload.get("train_cache_num_shards") for _, payload in payloads}
    if len(shard_counts) != 1:
        raise RuntimeError(f"Cache shards disagree on train_cache_num_shards: {sorted(shard_counts)}")
    num_shards = int(next(iter(shard_counts)) or 1)
    if num_shards <= 1:
        return
    shard_ids = {int(payload.get("train_cache_shard_id", -1)) for _, payload in payloads}
    expected = set(range(num_shards))
    if shard_ids != expected:
        raise RuntimeError(f"Incomplete cache shard set: got shard_ids={sorted(shard_ids)}, expected={sorted(expected)}")


def _metadata(payload: Dict) -> Dict:
    """Extract shared metadata by omitting sample columns and shard-specific bookkeeping."""
    return {
        key: value
        for key, value in payload.items()
        if key not in IGNORED_METADATA_KEYS and not key.startswith("merged_")
    }
