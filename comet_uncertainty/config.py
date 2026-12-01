"""Load YAML recipes and resolve model, dataset, and benchmark settings into stage inputs.

CoMet: Context and Multiplicity Decomposition for Multimodal Uncertainty Estimation

Copyright (c) 2026-present Sanghyuk Chun
SPDX-License-Identifier: MIT
"""

import logging
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Optional

import yaml


PACKAGE_DIR = Path(__file__).resolve().parent
REFACTOR_DIR = PACKAGE_DIR.parent
DEFAULT_STAGE_CONFIG_PATH = PACKAGE_DIR / "configs" / "experiments" / "qwen3vl2b_train_adapt_eval.yaml"


FIXED_FEATURES = {
    "prompt_feature_pooling": "mean_last_tail",
    "score_type": "verify",
    "verbalizers": "yes/no",
    "use_chat_template": True,
    "no_truncation": True,
}


class ConfigNode(SimpleNamespace):
    def to_dict(self) -> Dict[str, Any]:
        """Return the node's fields as a plain dictionary, recursively unpacking child nodes."""
        return {
            key: _to_plain(value)
            for key, value in vars(self).items()
        }


def parse_config(
    config_path: str,
    delimiter: str = "__",
    strict_cast: bool = False,
    **overrides,
) -> ConfigNode:
    """Load an experiment or standalone stage YAML as an attribute-accessible config.

    Imports are merged before overrides. Override names such as train__epochs address existing
    fields using the chosen delimiter. Storage paths are expanded before experiment recipes are
    converted to stage settings.
    """
    config_file = _resolve_config_path(config_path)
    raw = _load_yaml_with_imports(config_file, seen=[])
    if not isinstance(raw, dict):
        raise ValueError(f"Config root must be a mapping: {config_path}")
    if "model" in raw:
        raw["features"] = {**FIXED_FEATURES, **raw.get("features", {})}
    for key, value in overrides.items():
        _set_nested(raw, str(key).split(delimiter), value, strict_cast=strict_cast)
    for key, value in raw.get("features", {}).items():
        if key not in FIXED_FEATURES or value != FIXED_FEATURES[key]:
            raise ValueError(f"Unsupported CoMet feature setting: features.{key}={value!r}. "
                             f"Supported settings: {FIXED_FEATURES}")
    if "config" in raw and "base_root" in raw["config"]:
        roots = raw["config"]
        base = os.path.expanduser(roots["base_root"])
        cache = os.path.expanduser(roots.get("cache_root") or os.path.join(base, "benchmark_cache"))
        cache = _expand_storage_paths(cache, base, "")
        raw = _expand_storage_paths(raw, base, cache)
    raw = _normalize_experiment_config(raw)
    return _to_node(raw)


def _expand_storage_paths(value, base: str, cache: str):
    """Replace storage-root prefixes recursively in mappings, lists, and path strings."""
    if isinstance(value, dict):
        return {k: _expand_storage_paths(v, base, cache) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_storage_paths(v, base, cache) for v in value]
    if isinstance(value, str):
        for marker, root in (("${base_root}/", base), ("${cache_root}/", cache)):
            if value.startswith(marker):
                return os.path.join(root, value[len(marker):])
    return value


def load_stage_config(config_path: Optional[str] = None, **overrides):
    """Load the requested stage or experiment config, omitting overrides whose value is None."""
    clean = {str(k): v for k, v in overrides.items() if v is not None}
    return parse_config(str(config_path or DEFAULT_STAGE_CONFIG_PATH), strict_cast=False, **clean)


def as_bool(value: Any) -> bool:
    """Parse a configuration flag from a boolean, number, or recognized text value."""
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


def bool_text(value: Any) -> str:
    """Format a configuration flag as the string True or False."""
    return "True" if as_bool(value) else "False"


def setup_logging():
    """Configure the default timestamped INFO log format."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def _resolve_config_path(config_path: str) -> Path:
    """Locate a YAML file relative to the working directory or the installed package."""
    raw = Path(str(config_path)).expanduser()
    candidates = []
    if raw.is_absolute():
        candidates.append(raw)
    else:
        candidates.extend(
            [
                Path.cwd() / raw,
                REFACTOR_DIR / raw,
                PACKAGE_DIR / raw,
            ]
        )
        parts = raw.parts
        if parts and parts[0] == "refactoring":
            stripped = Path(*parts[1:])
            candidates.extend(
                [
                    REFACTOR_DIR / stripped,
                    PACKAGE_DIR.parent / stripped,
                ]
            )
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    tried = "\n".join(f"  - {candidate}" for candidate in candidates)
    raise FileNotFoundError(f"Config file not found: {config_path}\nTried:\n{tried}")


def _load_yaml_with_imports(path: Path, seen) -> Dict[str, Any]:
    """Merge relative YAML imports in order and expand standalone benchmark catalogs."""
    if path in seen:
        chain = " -> ".join(str(p) for p in [*seen, path])
        raise ValueError(f"Recursive config import detected: {chain}")
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Config root must be a mapping: {path}")

    merged: Dict[str, Any] = {}
    imports = raw.pop("imports", []) or []
    if isinstance(imports, (str, os.PathLike)):
        imports = [imports]
    for item in imports:
        import_path = Path(str(item)).expanduser()
        if not import_path.is_absolute():
            import_path = path.parent / import_path
        merged = _deep_merge(merged, _load_yaml_with_imports(import_path.resolve(), [*seen, path]))
    # Expand names in the declaring file so imports and CLI overrides still
    # receive the standalone stage's original list of benchmark records.
    suite = raw.get("eval_suite")
    if isinstance(suite, dict) and "benchmark_catalog" in suite:
        catalog_path = (path.parent / suite.pop("benchmark_catalog")).resolve()
        catalog = _load_yaml_with_imports(catalog_path, [*seen, path])
        suite["benchmarks"] = [_benchmark_item(catalog, key) for key in suite["benchmarks"]]
    return _deep_merge(merged, raw)


def _set_nested(root: Dict[str, Any], keys, value: Any, strict_cast: bool):
    """Replace an existing nested field, optionally casting the override to its original type."""
    cur = root
    for key in keys[:-1]:
        if key not in cur or not isinstance(cur[key], dict):
            raise KeyError(f"Unknown nested config key: {'__'.join(keys)}")
        cur = cur[key]
    leaf = keys[-1]
    if leaf not in cur:
        raise KeyError(f"Unknown config key: {'__'.join(keys)}")
    cur[leaf] = _cast_like(cur[leaf], value) if strict_cast else value


def _normalize_experiment_config(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Resolve an experiment recipe into the fields consumed by each stage."""
    if not _is_experiment_config(raw):
        return raw

    cfg = _copy(raw)
    paths = cfg.setdefault("paths", {})
    workflow = cfg.setdefault("workflow", {})
    stages = list(workflow.get("stages", []))
    output_root = str(paths.get("output_root", "") or "")
    if not output_root:
        raise ValueError("paths.output_root is required.")

    resolved = _resolved_paths(paths)
    cfg["task_prior"] = _resolve_task_prior(cfg, resolved)
    cfg["train_cache"] = _resolve_train_cache(cfg, resolved)
    cfg["benchmark_cache"] = _resolve_benchmark_cache(cfg)
    cfg["train"] = _resolve_train(cfg, resolved)
    cfg["adapt"] = _resolve_adapt(cfg, resolved)
    cfg["adapt_sweep"] = _resolve_adapt_sweep(cfg, resolved)
    if "pretrain_sweep" in cfg:
        cfg["pretrain_sweep"] = _resolve_pretrain_sweep(cfg, resolved)
    cfg["eval_suite"] = _resolve_eval_suite(cfg, resolved, stages)
    cfg["resolved"] = _build_resolved_plan(cfg, resolved, stages)
    return cfg


def _is_experiment_config(raw: Dict[str, Any]) -> bool:
    """Identify recipes that declare both an output root and a workflow stage list."""
    paths = raw.get("paths")
    workflow = raw.get("workflow")
    return isinstance(paths, dict) and "output_root" in paths and isinstance(workflow, dict) and "stages" in workflow


def _resolved_paths(paths: Dict[str, Any]) -> Dict[str, str]:
    """Derive the shared cache, checkpoint, adaptation, and evaluation paths for a run."""
    root = str(paths["output_root"])
    head_dir = _output_path(root, paths.get("head_dir", "checkpoints"))
    adapted_dir = _output_path(root, paths.get("adapted_dir", "checkpoints"))
    eval_dir = _output_path(root, paths.get("eval_dir", "eval"))
    train_cache_dir = str(paths.get("train_cache_dir", ""))
    task_prior_dir = str(paths.get("task_prior_dir", ""))
    return {
        "output_root": root,
        "task_prior_dir": task_prior_dir,
        "train_cache_dir": train_cache_dir,
        "train_cache": os.path.join(train_cache_dir, "train_cache.pt") if train_cache_dir else "",
        "head_dir": head_dir,
        "head_best": os.path.join(head_dir, "pretrained.pt"),
        "adapted_dir": adapted_dir,
        "adapted_head": os.path.join(adapted_dir, "adapted.pt"),
        "adapted_metrics": os.path.join(adapted_dir, "metrics.json"),
        "adapted_val_predictions": os.path.join(adapted_dir, "val_predictions.jsonl"),
        "adapted_candidates_dir": os.path.join(adapted_dir, "candidates"),
        "adapted_selection": os.path.join(adapted_dir, "selection.json"),
        "eval_dir": eval_dir,
        "eval_summary": os.path.join(eval_dir, "summary_metrics.json"),
        "pretrained_head": str(paths.get("pretrained_head", "") or ""),
    }


def _resolve_task_prior(cfg: Dict[str, Any], resolved: Dict[str, str]) -> Dict[str, Any]:
    """Combine task-prior overrides with Cambrian input and output defaults."""
    out = _copy(cfg.get("task_prior", {}))
    dataset = cfg.get("dataset", {})
    out.setdefault("output_dir", resolved["task_prior_dir"])
    out.setdefault("jsonl_path", dataset.get("cambrian_jsonl", ""))
    out.setdefault("pick_pair", dataset.get("pick_pair", "last"))
    out.setdefault("seed", cfg.get("seed", 0))
    out.setdefault("progress", True)
    return out


def _resolve_train_cache(cfg: Dict[str, Any], resolved: Dict[str, str]) -> Dict[str, Any]:
    """Fill training-cache paths, model settings, and dataset fields from the recipe."""
    out = _copy(cfg.get("train_cache", {}))
    dataset = cfg.get("dataset", {})
    model = cfg.get("model", {})
    out.setdefault("jsonl_path", dataset.get("cambrian_jsonl", ""))
    out.setdefault("image_root", dataset.get("image_root", ""))
    out.setdefault("pick_pair", dataset.get("pick_pair", "last"))
    out.setdefault("output_dir", resolved["train_cache_dir"])
    out.setdefault("cache_path", resolved["train_cache"])
    out.setdefault("model_name", model.get("name", ""))
    out.setdefault("model_family", model.get("family", "auto"))
    out.setdefault("dtype", model.get("dtype", "bf16"))
    out.setdefault("device", model.get("device", "cuda"))
    out.setdefault("local_files_only", model.get("local_files_only", True))
    out.setdefault("seed", cfg.get("seed", 0))
    return out


def _resolve_benchmark_cache(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Merge the selected benchmark entry with cache-builder overrides and model defaults."""
    out = _copy(cfg.get("benchmark_cache", {}))
    target = str(out.pop("target", "") or _default_benchmark_cache_target(cfg))
    if out.get("images_root") is None:
        out.pop("images_root", None)
    if target:
        out = _deep_merge(_benchmark(cfg, target), out)
    model = cfg.get("model", {})
    dataset = cfg.get("dataset", {})
    out.setdefault("images_root", dataset.get("image_root", ""))
    out.setdefault("model_name", model.get("name", ""))
    out.setdefault("model_family", model.get("family", "auto"))
    out.setdefault("dtype", model.get("dtype", "bf16"))
    out.setdefault("device", model.get("device", "cuda"))
    out.setdefault("local_files_only", model.get("local_files_only", True))
    return out


def _default_benchmark_cache_target(cfg: Dict[str, Any]) -> str:
    """Select a cache target from training, adaptation, or the evaluation suite in priority order."""
    train = cfg.get("train", {})
    target = str(train.get("benchmark_eval", "") or "")
    if target:
        return target
    adapt = cfg.get("adapt", {})
    target = str(adapt.get("train_benchmark", "") or "")
    if target:
        return target
    eval_suite = cfg.get("eval_suite", {})
    suite_name = str(eval_suite.get("suite", "main") or "main")
    suite = cfg.get("benchmark_suites", {}).get(suite_name, [])
    return str(suite[0]) if suite else ""


def _resolve_train(cfg: Dict[str, Any], resolved: Dict[str, str]) -> Dict[str, Any]:
    """Translate head architecture, batch sizes, and benchmark references into trainer fields."""
    out = _copy(cfg.get("train", {}))
    model = cfg.get("model", {})
    head = cfg.get("head", {})
    benchmark_key = str(out.get("benchmark_eval", "") or "")
    benchmark = _benchmark(cfg, benchmark_key) if benchmark_key else {}
    out["dump_dir"] = resolved["head_dir"]
    out["model_name"] = model.get("name", "")
    out["model_family"] = model.get("family", "auto")
    out["head_hidden"] = head.get("hidden", out.get("head_hidden", 768))
    out["head_depth"] = head.get("depth", out.get("head_depth", 1))
    out["head_dropout"] = head.get("dropout", out.get("head_dropout", 0.0))
    out["head_layernorm"] = head.get("layernorm", out.get("head_layernorm", False))
    out["head_train_batch_size"] = out.get("batch_size", out.get("head_train_batch_size", 64))
    out["head_val_batch_size"] = out.get("val_batch_size", out.get("head_val_batch_size", 128))
    out.setdefault("device", model.get("device", "cuda"))
    out["benchmark_eval"] = benchmark.get("benchmark", benchmark_key)
    out["benchmark_eval_jsonl"] = benchmark.get("input_jsonl", "")
    out["benchmark_eval_feature_cache_path"] = benchmark.get("feature_cache_path", "")
    return out


def _resolve_adapt(cfg: Dict[str, Any], resolved: Dict[str, str]) -> Dict[str, Any]:
    """Resolve adaptation splits and wire the input checkpoint and output artifacts."""
    out = _copy(cfg.get("adapt", {}))
    model = cfg.get("model", {})
    train_key = str(out.get("train_benchmark", "") or "")
    val_key = str(out.get("validation_benchmark", "") or "")
    train_benchmark = _benchmark(cfg, train_key) if train_key else {}
    val_benchmark = _benchmark(cfg, val_key) if val_key else {}
    extras = list(out.get("extra_train_benchmarks", []) or [])
    if len(extras) > 1:
        raise ValueError("adapt.extra_train_benchmarks currently supports at most one benchmark.")
    extra = _benchmark(cfg, str(extras[0])) if extras else {}

    out["benchmark"] = train_benchmark.get("benchmark", train_key)
    out["input_jsonl"] = train_benchmark.get("input_jsonl", "")
    out["feature_cache_path"] = train_benchmark.get("feature_cache_path", "")
    out["val_benchmark"] = val_benchmark.get("benchmark", val_key)
    out["val_input_jsonl"] = val_benchmark.get("input_jsonl", "")
    out["val_feature_cache_path"] = val_benchmark.get("feature_cache_path", "")
    out["extra_benchmark"] = extra.get("benchmark", str(extras[0]) if extras else "")
    out["extra_input_jsonl"] = extra.get("input_jsonl", "")
    out["extra_feature_cache_path"] = extra.get("feature_cache_path", "")
    out["head_ckpt"] = out.get("head_ckpt") or resolved["pretrained_head"] or resolved["head_best"]
    out["output_ckpt"] = resolved["adapted_head"]
    out["dump_dir"] = resolved["adapted_dir"]
    out["save_metrics_json"] = resolved["adapted_metrics"]
    out["save_val_jsonl"] = resolved["adapted_val_predictions"]
    out.setdefault("device", model.get("device", "cuda"))
    return out


def _resolve_adapt_sweep(cfg: Dict[str, Any], resolved: Dict[str, str]) -> Dict[str, Any]:
    """Set trial, selection, and final checkpoint paths for the adaptation grid."""
    out = _copy(cfg.get("adapt_sweep", {}))
    out["output_dir"] = resolved["adapted_candidates_dir"]
    out["final_output_ckpt"] = resolved["adapted_head"]
    out["final_metrics_json"] = resolved["adapted_selection"]
    out["results_jsonl"] = os.path.join(resolved["adapted_candidates_dir"], "sweep_results.jsonl")
    return out


def _resolve_pretrain_sweep(cfg: Dict[str, Any], resolved: Dict[str, str]) -> Dict[str, Any]:
    """Set trial and selection paths for a grid of head-training runs."""
    out = _copy(cfg.get("pretrain_sweep", {}))
    candidates_dir = os.path.join(resolved["head_dir"], "pretrain_candidates")
    out["output_dir"] = candidates_dir
    out["results_jsonl"] = os.path.join(candidates_dir, "sweep_results.jsonl")
    out["best_metrics_json"] = os.path.join(resolved["head_dir"], "pretrain_selection.json")
    return out


def _resolve_eval_suite(cfg: Dict[str, Any], resolved: Dict[str, str], stages) -> Dict[str, Any]:
    """Expand the named suite into ordered benchmark records and select the evaluation checkpoint."""
    out = _copy(cfg.get("eval_suite", {}))
    suite_name = str(out.get("suite", "main"))
    suite = cfg.get("benchmark_suites", {}).get(suite_name, [])
    if not suite:
        raise ValueError(f"Unknown or empty eval benchmark suite: {suite_name}")
    out["head_ckpt"] = _eval_head_path(resolved, stages)
    out["output_dir"] = resolved["eval_dir"]
    out["summary_metrics_json"] = resolved["eval_summary"]
    out["benchmarks"] = [_benchmark_item(cfg, key) for key in suite]
    out.setdefault("device", cfg.get("model", {}).get("device", "cuda"))
    return out


def _eval_head_path(resolved: Dict[str, str], stages) -> str:
    """Choose the adapted, pretrained, or trained head according to the configured workflow."""
    stage_set = set(str(stage) for stage in stages)
    if stage_set & {"adapt", "adapt_sweep"}:
        return resolved["adapted_head"]
    if resolved.get("pretrained_head"):
        return resolved["pretrained_head"]
    return resolved["head_best"]


def _benchmark(cfg: Dict[str, Any], key: str) -> Dict[str, Any]:
    """Look up a benchmark by its catalog key and return an independent copy."""
    benchmarks = cfg.get("benchmarks", {})
    if key not in benchmarks:
        raise ValueError(f"Unknown benchmark key: {key}")
    return _copy(benchmarks[key])


def _benchmark_item(cfg: Dict[str, Any], key: str) -> Dict[str, Any]:
    """Add the split name to a copy of its benchmark catalog record."""
    item = _benchmark(cfg, str(key))
    item["name"] = str(key)
    return item


def _build_resolved_plan(cfg: Dict[str, Any], resolved: Dict[str, str], stages) -> Dict[str, Any]:
    """Collect the paths used by the selected stages for the CLI plan."""
    stage_set = set(str(stage) for stage in stages)
    return {
        "workflow": list(stages),
        "train_cache": resolved["train_cache"] if {"train_cache", "train", "pretrain_sweep"} & stage_set else "",
        "train_head": resolved["head_best"] if {"train", "pretrain_sweep"} & stage_set else "",
        "adapt_input_head": cfg["adapt"]["head_ckpt"] if {"adapt", "adapt_sweep"} & stage_set else "",
        "adapted_head": resolved["adapted_head"] if {"adapt", "adapt_sweep"} & stage_set else "",
        "eval_head": cfg["eval_suite"]["head_ckpt"] if "eval_suite" in stage_set else "",
        "eval_dir": resolved["eval_dir"] if "eval_suite" in stage_set else "",
    }


def _output_path(root: str, value: Any) -> str:
    """Resolve an output path under the run root while preserving absolute paths."""
    text = str(value)
    if not text:
        return str(root)
    if os.path.isabs(text):
        return text
    return os.path.join(str(root), text)


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge nested mappings, replacing lists and scalar values from the override."""
    out = _copy(base)
    for key, value in override.items():
        if isinstance(out.get(key), dict) and isinstance(value, dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = _copy(value)
    return out


def _copy(value):
    """Copy nested configuration mappings and lists without sharing their mutable containers."""
    if isinstance(value, dict):
        return {k: _copy(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_copy(v) for v in value]
    return value


def _cast_like(reference: Any, value: Any) -> Any:
    """Convert an override to the reference field's type, with special handling for boolean flags."""
    if isinstance(reference, bool):
        return as_bool(value)
    if reference is None:
        return value
    return type(reference)(value)


def _to_node(value: Any):
    """Recursively convert mappings to attribute-accessible config nodes, including mappings in lists."""
    if isinstance(value, dict):
        return ConfigNode(**{str(k): _to_node(v) for k, v in value.items()})
    if isinstance(value, list):
        return [_to_node(v) for v in value]
    return value


def _to_plain(value: Any):
    """Convert nested config nodes and lists back to plain Python values."""
    if isinstance(value, ConfigNode):
        return value.to_dict()
    if isinstance(value, list):
        return [_to_plain(v) for v in value]
    return value
