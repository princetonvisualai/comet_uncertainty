"""Convert flat trainer files and experiment-stage settings to validated training parameters.

CoMet: Context and Multiplicity Decomposition for Multimodal Uncertainty Estimation

Copyright (c) 2026-present Sanghyuk Chun
SPDX-License-Identifier: MIT
"""

from dataclasses import MISSING, dataclass, fields
from pathlib import Path
from typing import Any, Dict, Optional


PACKAGE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PACKAGE_DIR / "configs" / "qwen3vl8b" / "cached_trainer.yaml"

from comet_uncertainty.config import parse_config


@dataclass
class TrainConfig:
    cache_path: str
    dump_dir: str
    model_name: str
    model_family: str
    head_hidden: int
    head_depth: int
    head_dropout: float
    head_layernorm: bool
    num_train_samples: int
    num_val_samples: int
    epochs: int
    lr: float
    wd: float
    fixed_beta: float
    fixed_gamma: float
    task_uncertainty_weight: float
    head_train_batch_size: int
    head_val_batch_size: int
    seed: int
    device: str
    benchmark_eval: str
    benchmark_eval_jsonl: str
    benchmark_eval_feature_cache_path: str
    benchmark_eval_every: int
    benchmark_eval_batch_size: int
    benchmark_eval_max_samples: int
    keep_last_checkpoint: bool = False
    train_target_candidate_sample_size: int = 16
    multiplicity_uncertainty_weight: float = 1.0


def load_train_config(
    config_path: Optional[str] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> TrainConfig:
    """Read a flat trainer YAML, apply overrides, and validate the resulting training configuration."""
    path = str(config_path or DEFAULT_CONFIG_PATH)
    clean_overrides = {str(k): v for k, v in (overrides or {}).items() if v is not None}
    raw = parse_config(path, strict_cast=False, **clean_overrides)
    return _flat_train_config(raw)


def _flat_train_config(raw) -> TrainConfig:
    """Extract dataclass fields from a flat config node and normalize their values."""
    values = {
        field.name: getattr(raw, field.name, field.default if field.default is not MISSING else None)
        for field in fields(TrainConfig)
    }
    cfg = TrainConfig(**values)
    cfg = _normalize(cfg)
    _validate(cfg)
    return cfg


def train_config_from_stage(stage_cfg) -> TrainConfig:
    """Build the trainer configuration from a flat config or the train and train-cache stages."""
    if not hasattr(stage_cfg, "train") and hasattr(stage_cfg, "cache_path"):
        return _flat_train_config(stage_cfg)
    tr = stage_cfg.train
    tc = stage_cfg.train_cache
    cfg = TrainConfig(
        cache_path=str(tc.cache_path),
        dump_dir=str(tr.dump_dir),
        keep_last_checkpoint=getattr(tr, "keep_last_checkpoint", False),
        model_name=str(tc.model_name),
        model_family=str(tc.model_family),
        head_hidden=int(tr.head_hidden),
        head_depth=int(tr.head_depth),
        head_dropout=float(tr.head_dropout),
        head_layernorm=_as_bool(tr.head_layernorm),
        num_train_samples=int(tc.num_train_samples),
        num_val_samples=int(tc.num_val_samples),
        epochs=int(tr.epochs),
        lr=float(tr.lr),
        wd=float(tr.wd),
        fixed_beta=float(tr.fixed_beta),
        fixed_gamma=float(tr.fixed_gamma),
        task_uncertainty_weight=float(tr.task_uncertainty_weight),
        multiplicity_uncertainty_weight=float(getattr(tr, "multiplicity_uncertainty_weight", 1.0)),
        head_train_batch_size=int(tr.head_train_batch_size),
        head_val_batch_size=int(tr.head_val_batch_size),
        seed=int(tr.seed),
        device=str(tr.device),
        benchmark_eval=str(tr.benchmark_eval),
        benchmark_eval_jsonl=str(tr.benchmark_eval_jsonl),
        benchmark_eval_feature_cache_path=str(tr.benchmark_eval_feature_cache_path),
        benchmark_eval_every=int(tr.benchmark_eval_every),
        benchmark_eval_batch_size=int(tr.benchmark_eval_batch_size),
        benchmark_eval_max_samples=int(tr.benchmark_eval_max_samples),
        train_target_candidate_sample_size=int(getattr(tr, "train_target_candidate_sample_size", 16)),
    )
    cfg = _normalize(cfg)
    _validate(cfg)
    return cfg


def _normalize(cfg: TrainConfig) -> TrainConfig:
    """Cast trainer fields to the types expected by the training loop."""
    cfg.cache_path = str(cfg.cache_path)
    cfg.dump_dir = str(cfg.dump_dir)
    cfg.keep_last_checkpoint = _as_bool(cfg.keep_last_checkpoint)
    cfg.model_name = str(cfg.model_name)
    cfg.model_family = str(cfg.model_family)
    cfg.head_hidden = int(cfg.head_hidden)
    cfg.head_depth = int(cfg.head_depth)
    cfg.head_dropout = float(cfg.head_dropout)
    cfg.head_layernorm = _as_bool(cfg.head_layernorm)
    cfg.num_train_samples = int(cfg.num_train_samples)
    cfg.num_val_samples = int(cfg.num_val_samples)
    cfg.epochs = int(cfg.epochs)
    cfg.lr = float(cfg.lr)
    cfg.wd = float(cfg.wd)
    cfg.fixed_beta = float(cfg.fixed_beta)
    cfg.fixed_gamma = float(cfg.fixed_gamma)
    cfg.task_uncertainty_weight = float(cfg.task_uncertainty_weight)
    cfg.multiplicity_uncertainty_weight = float(cfg.multiplicity_uncertainty_weight)
    cfg.head_train_batch_size = int(cfg.head_train_batch_size)
    cfg.head_val_batch_size = int(cfg.head_val_batch_size)
    cfg.seed = int(cfg.seed)
    cfg.device = str(cfg.device)
    cfg.benchmark_eval = str(cfg.benchmark_eval)
    cfg.benchmark_eval_jsonl = str(cfg.benchmark_eval_jsonl)
    cfg.benchmark_eval_feature_cache_path = str(cfg.benchmark_eval_feature_cache_path)
    cfg.benchmark_eval_every = int(cfg.benchmark_eval_every)
    cfg.benchmark_eval_batch_size = int(cfg.benchmark_eval_batch_size)
    cfg.benchmark_eval_max_samples = int(cfg.benchmark_eval_max_samples)
    cfg.train_target_candidate_sample_size = int(cfg.train_target_candidate_sample_size)
    return cfg


def _validate(cfg: TrainConfig):
    """Reject missing training inputs and inconsistent architecture or optimization settings."""
    if not cfg.cache_path:
        raise ValueError("cache_path is required.")
    if not cfg.dump_dir:
        raise ValueError("dump_dir is required.")
    if not cfg.model_name:
        raise ValueError("model_name is required.")
    if cfg.num_train_samples <= 0:
        raise ValueError("num_train_samples must be positive.")
    if cfg.num_val_samples <= 0:
        raise ValueError("num_val_samples must be positive.")
    if cfg.epochs <= 0:
        raise ValueError("epochs must be positive.")
    if cfg.head_hidden <= 0 or cfg.head_depth <= 0:
        raise ValueError("head_hidden and head_depth must be positive.")
    if cfg.head_train_batch_size <= 0 or cfg.head_val_batch_size <= 0:
        raise ValueError("head batch sizes must be positive.")
    if cfg.train_target_candidate_sample_size < 0:
        raise ValueError("train_target_candidate_sample_size must be non-negative.")
    if cfg.task_uncertainty_weight == 0.0 and cfg.multiplicity_uncertainty_weight == 0.0:
        raise ValueError("At least one uncertainty component weight must be nonzero.")
    if cfg.benchmark_eval and cfg.benchmark_eval_every <= 0:
        raise ValueError("benchmark_eval_every must be positive when benchmark_eval is set.")


def _as_bool(value: Any) -> bool:
    """Interpret a configuration value as a boolean."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "no", "n", "off", ""}:
        return False
    raise ValueError(f"Cannot parse boolean value: {value!r}")
