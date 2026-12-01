"""Collect resumable Cambrian caches of prompt features, verifier scores, and answer priors.

CoMet: Context and Multiplicity Decomposition for Multimodal Uncertainty Estimation

Copyright (c) 2026-present Sanghyuk Chun
SPDX-License-Identifier: MIT
"""

import logging
import os
from dataclasses import dataclass
from typing import Dict, List

import torch

from comet_uncertainty.cache.cambrian import CambrianTriplets
from comet_uncertainty.cache.candidates import CandidateBank, normalize_key
from comet_uncertainty.cache.io import torch_load_cpu, validate_cache_metadata
from comet_uncertainty.cache.vlm import (
    build_prompt_pair,
    build_verify_prompt,
    dtype_from_name,
    extract_prompt_feat,
    infer_model_family,
    load_model_and_processor,
    resolve_device,
    sequence_logprob,
    verbalizer_logodds,
)
from comet_uncertainty.config import as_bool
from comet_uncertainty.progress import ProgressLogger
from comet_uncertainty.training.metrics import atomic_torch_save


@dataclass
class TrainCacheConfig:
    jsonl_path: str
    image_root: str
    pick_pair: str
    prototype_bank_jsonl: str
    assignment_jsonl: str
    prototype_jsonl: str
    output_dir: str
    cache_path: str
    model_name: str
    model_family: str
    dtype: str
    device: str
    local_files_only: bool
    num_train_samples: int
    num_val_samples: int
    max_scan_samples: int
    max_candidates: int
    min_candidates: int
    max_proto_positive_per_t: int
    cache_save_every: int
    resume_cache: bool
    seed: int
    log_every: int
    num_shards: int
    shard_id: int


class CollectedCache:
    def __init__(self):
        """Initialize the aligned columns and sample keys of an empty training cache."""
        self.feats: List[torch.Tensor] = []
        self.task_feats: List[torch.Tensor] = []
        self.score_lists: List[List[float]] = []
        self.ll_t_lists: List[List[float]] = []
        self.corrects: List[int] = []
        self.candidate_counts: List[int] = []
        self.source_proto_ids: List[int] = []
        self.sample_keys: List[str] = []

    def __len__(self):
        """Return the number of collected feature rows."""
        return len(self.feats)

    @classmethod
    def maybe_load(cls, cfg: TrainCacheConfig, expected: Dict) -> "CollectedCache":
        """Restore an existing compatible cache when resuming, or start with empty columns."""
        cache = cls()
        if not cfg.resume_cache or not cfg.cache_path or not os.path.exists(cfg.cache_path):
            return cache
        payload = torch_load_cpu(cfg.cache_path)
        if not isinstance(payload, dict):
            raise TypeError(f"Expected dict cache payload at {cfg.cache_path}, got {type(payload).__name__}")
        validate_cache_metadata(payload, expected)
        if payload.get("sample_key_version") != expected.get("sample_key_version"):
            raise RuntimeError(
                "Existing cache uses an incompatible sample_key_version. "
                "Rebuild the cache or set train_cache.resume_cache=false."
            )

        score_rows = payload.get("score_lists", [])
        cache.feats = [x.float().cpu() for x in payload.get("feats", [])]
        cache.task_feats = [x.float().cpu() for x in payload.get("task_feats", [])]
        cache.score_lists = [[float(v) for v in row] for row in score_rows]
        cache.ll_t_lists = [[float(v) for v in row] for row in payload.get("ll_t_lists", [])]
        cache.corrects = [int(v) for v in payload.get("corrects", [])]
        cache.candidate_counts = [int(v) for v in payload.get("candidate_counts", [])]
        cache.source_proto_ids = [int(v) for v in payload.get("source_proto_ids", [])]
        cache.sample_keys = [str(v) for v in payload.get("sample_keys", [])]
        cache.validate()
        logging.info("[train-cache] resumed rows=%d from %s", len(cache), cfg.cache_path)
        return cache

    def append(
        self,
        feat: torch.Tensor,
        task_feat: torch.Tensor,
        scores: List[float],
        priors: List[float],
        correct: int,
        candidate_count: int,
        source_proto_id: int,
        sample_key: str,
    ):
        """Add one sample's features, candidate scores, labels, and provenance to the cache."""
        if len(self.sample_keys) == 0 and len(self.feats) > 0:
            self.sample_keys = ["" for _ in self.feats]
        self.feats.append(feat.float().cpu())
        self.task_feats.append(task_feat.float().cpu())
        self.score_lists.append([float(v) for v in scores])
        self.ll_t_lists.append([float(v) for v in priors])
        self.corrects.append(int(correct))
        self.candidate_counts.append(int(candidate_count))
        self.source_proto_ids.append(int(source_proto_id))
        self.sample_keys.append(str(sample_key))

    def validate(self):
        """Check alignment of the cache's per-sample columns."""
        n = len(self.feats)
        lengths = {
            "task_feats": len(self.task_feats),
            "score_lists": len(self.score_lists),
            "ll_t_lists": len(self.ll_t_lists),
            "corrects": len(self.corrects),
            "candidate_counts": len(self.candidate_counts),
            "source_proto_ids": len(self.source_proto_ids),
        }
        bad = {name: value for name, value in lengths.items() if value != n}
        if bad:
            raise ValueError(f"Malformed train cache lengths for feats={n}: {bad}")
        if len(self.sample_keys) not in {0, n}:
            raise ValueError(f"Malformed sample_keys length: {len(self.sample_keys)} vs feats={n}")
        for idx, (scores, priors) in enumerate(zip(self.score_lists, self.ll_t_lists)):
            if len(scores) != len(priors):
                raise ValueError(f"Cache row {idx} has score/prior length mismatch.")


def run_from_stage_config(train_cache_cfg, task_prior_cfg):
    """Collect Cambrian features and candidate scores and return the shard cache path.

    The shard quota is based on the combined training and validation row target. A resumed
    collection validates the existing cache before adding samples.
    """
    cfg = _normalize_config(train_cache_cfg, task_prior_cfg)
    expected = _expected_metadata(cfg)
    global_target_rows = int(cfg.num_train_samples) + int(cfg.num_val_samples)
    if global_target_rows <= 0:
        raise ValueError("train_cache.num_train_samples + train_cache.num_val_samples must be positive.")
    if int(cfg.num_shards) <= 0:
        raise ValueError("train_cache.num_shards must be positive.")
    if int(cfg.shard_id) < 0 or int(cfg.shard_id) >= int(cfg.num_shards):
        raise ValueError(
            f"Invalid train_cache.shard_id={cfg.shard_id}; expected 0 <= shard_id < num_shards={cfg.num_shards}"
        )
    target_rows = _shard_quota(global_target_rows, int(cfg.num_shards), int(cfg.shard_id))
    if target_rows <= 0:
        raise ValueError(
            f"Shard {cfg.shard_id}/{cfg.num_shards} has zero target rows for global target={global_target_rows}."
        )

    os.makedirs(cfg.output_dir or os.path.dirname(cfg.cache_path) or ".", exist_ok=True)
    cache = CollectedCache.maybe_load(cfg, expected)
    if len(cache) >= target_rows:
        logging.info("[train-cache] cache already has requested rows=%d path=%s", len(cache), cfg.cache_path)
        return cfg.cache_path

    dataset = CambrianTriplets(
        jsonl_path=cfg.jsonl_path,
        image_root=cfg.image_root,
        pick_pair=cfg.pick_pair,
    )
    bank = CandidateBank(
        prototype_bank_jsonl=cfg.prototype_bank_jsonl,
        assignment_jsonl=cfg.assignment_jsonl,
        prototype_jsonl=cfg.prototype_jsonl,
        max_proto_positive_per_t=cfg.max_proto_positive_per_t,
        seed=cfg.seed,
    )
    device = resolve_device(cfg.device)
    model_family = infer_model_family(cfg.model_name, cfg.model_family)
    model, processor = load_model_and_processor(
        model_name=cfg.model_name,
        dtype=dtype_from_name(cfg.dtype),
        device=device,
        local_files_only=cfg.local_files_only,
    )

    progress_log = ProgressLogger(
        stage="train-cache",
        total_units=target_rows,
        unit_name="rows",
        enabled=cfg.log_every > 0,
    )
    progress_log.start(
        dataset_rows=len(dataset),
        prototypes=len(bank.prototype_bank_by_pid),
        assignment_keys=len(bank.pid_by_task),
        resumed=len(cache),
        shard_id=cfg.shard_id,
        num_shards=cfg.num_shards,
        global_target_rows=global_target_rows,
        shard_target_rows=target_rows,
    )

    seen_sample_keys = set(cache.sample_keys) if len(cache.sample_keys) == len(cache) else set()
    prior_cache: Dict[str, float] = {}
    stats = {
        "scanned": 0,
        "missing_task": 0,
        "too_few_candidates": 0,
        "invalid_score": 0,
        "resumed_skip": 0,
    }

    for sample in dataset.iter_limited(
        cfg.max_scan_samples,
        seed=cfg.seed,
        shuffle=True,
        shard_id=cfg.shard_id,
        num_shards=cfg.num_shards,
    ):
        if len(cache) >= target_rows:
            break
        stats["scanned"] += 1
        prototype_id, candidates = bank.get_candidates(sample.task, sample.answer, cfg.max_candidates)
        if prototype_id is None:
            stats["missing_task"] += 1
            continue
        if len(candidates) < cfg.min_candidates:
            stats["too_few_candidates"] += 1
            continue
        sample_key = bank.build_sample_key(
            sample_index=sample.index,
            image_path=sample.image_path,
            task=sample.task,
            answer=sample.answer,
            prototype_id=prototype_id,
            candidates=candidates,
        )
        if sample_key in seen_sample_keys:
            stats["resumed_skip"] += 1
            continue

        prompt_x, prompt_t = build_prompt_pair(
            processor=processor,
            model_family=model_family,
            task=sample.task,
            use_chat_template=True,
        )
        scores: List[float] = []
        priors: List[float] = []
        valid = True
        for candidate in candidates:
            answer = str(candidate["y"])
            verify_prompt = build_verify_prompt(
                processor=processor,
                model_family=model_family,
                task=sample.task,
                answer=answer,
                use_chat_template=True,
            )
            score = verbalizer_logodds(
                model=model,
                processor=processor,
                prompt=verify_prompt,
                image=sample.image,
                device=device,
                verbalizer_pairs=(("yes", "no"),),
                answer_prefix=" ",
                no_truncation=True,
            )
            prior_key = f"{normalize_key(sample.task)}\t{candidate['y_norm']}"
            if prior_key in prior_cache:
                prior = prior_cache[prior_key]
            else:
                prior = sequence_logprob(
                    model=model,
                    processor=processor,
                    prompt=prompt_t,
                    answer=answer,
                    image=None,
                    device=device,
                    answer_prefix=" ",
                    no_truncation=True,
                )
                if prior is not None:
                    prior_cache[prior_key] = float(prior)
            if score is None or prior is None:
                valid = False
                break
            scores.append(float(score))
            priors.append(float(prior))
        if not valid or len(scores) < cfg.min_candidates or len(scores) != len(priors):
            stats["invalid_score"] += 1
            continue

        feat = extract_prompt_feat(
            model=model,
            processor=processor,
            prompt=prompt_x,
            image=sample.image,
            device=device,
            no_truncation=True,
        )
        task_feat = extract_prompt_feat(
            model=model,
            processor=processor,
            prompt=prompt_t,
            image=None,
            device=device,
            no_truncation=True,
        )
        correct = int(scores[0] > max(scores[1:]))
        cache.append(
            feat=feat,
            task_feat=task_feat,
            scores=scores,
            priors=priors,
            correct=correct,
            candidate_count=len(candidates),
            source_proto_id=int(prototype_id),
            sample_key=sample_key,
        )
        seen_sample_keys.add(sample_key)

        if cfg.log_every > 0 and len(cache) % cfg.log_every == 0:
            progress_log.update(
                current_units=len(cache),
                scanned=stats["scanned"],
                missing_task=stats["missing_task"],
                too_few=stats["too_few_candidates"],
                invalid=stats["invalid_score"],
                resumed_skip=stats["resumed_skip"],
                prior_cache=len(prior_cache),
            )
        if cfg.cache_save_every > 0 and len(cache) % cfg.cache_save_every == 0:
            _save_cache(cache, cfg)

    if len(cache) == 0:
        raise RuntimeError("Train-cache collection produced no rows.")
    if len(cache) < target_rows:
        logging.warning("[train-cache] collected fewer rows than requested: kept=%d requested=%d", len(cache), target_rows)
    _save_cache(cache, cfg)
    progress_log.done(
        current_units=len(cache),
        scanned=stats["scanned"],
        missing_task=stats["missing_task"],
        too_few=stats["too_few_candidates"],
        invalid=stats["invalid_score"],
        resumed_skip=stats["resumed_skip"],
        output=cfg.cache_path,
    )
    return cfg.cache_path


def _save_cache(cache: CollectedCache, cfg: TrainCacheConfig):
    """Persist the collected rows together with the metadata needed for reuse and validation."""
    cache.validate()
    cache_dir = os.path.dirname(cfg.cache_path)
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
    payload = {
        **_expected_metadata(cfg),
        "version": 1,
        "feats": cache.feats,
        "task_feats": cache.task_feats,
        "score_lists": cache.score_lists,
        "ll_t_lists": cache.ll_t_lists,
        "corrects": cache.corrects,
        "candidate_counts": cache.candidate_counts,
        "source_proto_ids": cache.source_proto_ids,
        "sample_keys": cache.sample_keys,
        "prototype_bank_jsonl": cfg.prototype_bank_jsonl,
        "assignment_jsonl": cfg.assignment_jsonl,
        "prototype_jsonl": cfg.prototype_jsonl,
        "jsonl_path": cfg.jsonl_path,
        "image_root": cfg.image_root,
        "pick_pair": cfg.pick_pair,
        "max_candidates": int(cfg.max_candidates),
        "max_proto_positive_per_t": int(cfg.max_proto_positive_per_t),
        "train_cache_num_shards": int(cfg.num_shards),
        "train_cache_shard_id": int(cfg.shard_id),
        "train_cache_global_target_rows": int(cfg.num_train_samples) + int(cfg.num_val_samples),
        "train_cache_shard_target_rows": int(_shard_quota(int(cfg.num_train_samples) + int(cfg.num_val_samples), int(cfg.num_shards), int(cfg.shard_id))),
    }
    atomic_torch_save(payload, cfg.cache_path)


def _expected_metadata(cfg: TrainCacheConfig) -> Dict:
    """Describe the model, feature extraction, and shard settings expected in a resumed cache."""
    return {
        "score_type": "verify",
        "verify_mode": "default",
        "verbalizers": "yes/no",
        "model_name": str(cfg.model_name),
        "model_family": str(cfg.model_family),
        "feature_model_name": str(cfg.model_name),
        "feature_model_family": str(cfg.model_family),
        "target_model_name": str(cfg.model_name),
        "target_model_family": str(cfg.model_family),
        "prompt_feature_pooling": "mean_last_tail",
        "use_chat_template": True,
        "no_truncation": True,
        "answer_prefix": " ",
        "length_norm": False,
        "tonly_use_null_image": False,
        "prior_score_type": "text_answer_logprob",
        "sample_key_version": 2,
        "shard_strategy": "global_shuffle_stride",
        "train_cache_num_shards": int(cfg.num_shards),
        "train_cache_shard_id": int(cfg.shard_id),
    }


def _normalize_config(train_cache_cfg, task_prior_cfg) -> TrainCacheConfig:
    """Combine task-prior file locations and collection settings into a training-cache configuration."""
    output_dir = str(_get(train_cache_cfg, "output_dir", ""))
    num_shards = int(_get(train_cache_cfg, "num_shards", 1))
    shard_id = int(_get(train_cache_cfg, "shard_id", 0))
    cache_path = str(_get(train_cache_cfg, "cache_path", ""))
    if not cache_path:
        raise ValueError("train_cache.cache_path is required.")
    cache_path = _resolve_shard_cache_path(cache_path, num_shards=num_shards, shard_id=shard_id)
    if not output_dir:
        output_dir = os.path.dirname(cache_path) or "."

    task_output_dir = str(_get(task_prior_cfg, "output_dir", ""))
    prototype_bank_jsonl = str(_get(train_cache_cfg, "prototype_bank_jsonl", "")) or str(_get(task_prior_cfg, "prototype_bank_jsonl", ""))
    if not prototype_bank_jsonl:
        prototype_bank_jsonl = os.path.join(task_output_dir, "prototype_bank.jsonl")
    assignment_jsonl = str(_get(train_cache_cfg, "assignment_jsonl", "")) or os.path.join(task_output_dir, "task_to_prototype.jsonl")
    prototype_jsonl = str(_get(train_cache_cfg, "prototype_jsonl", "")) or os.path.join(task_output_dir, "tasks_prototypes.jsonl")

    return TrainCacheConfig(
        jsonl_path=str(_get(train_cache_cfg, "jsonl_path", "")) or str(_get(task_prior_cfg, "jsonl_path", "")),
        image_root=str(_get(train_cache_cfg, "image_root", "")),
        pick_pair=str(_get(train_cache_cfg, "pick_pair", "")) or str(_get(task_prior_cfg, "pick_pair", "last")),
        prototype_bank_jsonl=prototype_bank_jsonl,
        assignment_jsonl=assignment_jsonl,
        prototype_jsonl=prototype_jsonl,
        output_dir=output_dir,
        cache_path=cache_path,
        model_name=str(_get(train_cache_cfg, "model_name", "")),
        model_family=str(_get(train_cache_cfg, "model_family", "auto")),
        dtype=str(_get(train_cache_cfg, "dtype", "bf16")),
        device=str(_get(train_cache_cfg, "device", "cuda")),
        local_files_only=as_bool(_get(train_cache_cfg, "local_files_only", True)),
        num_train_samples=int(_get(train_cache_cfg, "num_train_samples", 0)),
        num_val_samples=int(_get(train_cache_cfg, "num_val_samples", 0)),
        max_scan_samples=int(_get(train_cache_cfg, "max_scan_samples", 0)),
        max_candidates=int(_get(train_cache_cfg, "max_candidates", 128)),
        min_candidates=int(_get(train_cache_cfg, "min_candidates", 2)),
        max_proto_positive_per_t=int(_get(train_cache_cfg, "max_proto_positive_per_t", 0)),
        cache_save_every=int(_get(train_cache_cfg, "cache_save_every", 25)),
        resume_cache=as_bool(_get(train_cache_cfg, "resume_cache", True)),
        seed=int(_get(train_cache_cfg, "seed", _get(task_prior_cfg, "seed", 0))),
        log_every=int(_get(train_cache_cfg, "log_every", 50)),
        num_shards=num_shards,
        shard_id=shard_id,
    )


def _resolve_shard_cache_path(cache_path: str, num_shards: int, shard_id: int) -> str:
    """Add shard coordinates to the cache filename for a multi-shard collection."""
    if int(num_shards) <= 1:
        return str(cache_path)
    if "{" in str(cache_path):
        return str(cache_path).format(shard_id=int(shard_id), num_shards=int(num_shards))
    root, ext = os.path.splitext(str(cache_path))
    suffix = ext or ".pt"
    return f"{root}.shard{int(shard_id):05d}-of-{int(num_shards):05d}{suffix}"


def _shard_quota(total_rows: int, num_shards: int, shard_id: int) -> int:
    """Allocate a shard's share of the global row target, including any remainder."""
    total_rows = int(total_rows)
    num_shards = max(1, int(num_shards))
    shard_id = int(shard_id)
    base = total_rows // num_shards
    remainder = total_rows % num_shards
    return base + (1 if shard_id < remainder else 0)


def _get(cfg, key: str, default=None):
    """Read a configuration field, returning the supplied default when it is absent."""
    if cfg is None:
        return default
    return getattr(cfg, key, default)
