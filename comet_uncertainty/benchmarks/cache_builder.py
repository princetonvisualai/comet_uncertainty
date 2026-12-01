"""Generate benchmark answers and cache their image-conditioned and text-only prompt features.

CoMet: Context and Multiplicity Decomposition for Multimodal Uncertainty Estimation

Copyright (c) 2026-present Sanghyuk Chun
SPDX-License-Identifier: MIT
"""

import logging
import os
from dataclasses import dataclass
from typing import Dict, List

import torch

from comet_uncertainty.benchmarks.features import read_jsonl, torch_load_cpu
from comet_uncertainty.benchmarks.images import load_benchmark_image
from comet_uncertainty.benchmarks.scoring import prepare_prompt, row_signature
from comet_uncertainty.cache.vlm import (
    dtype_from_name,
    extract_prompt_feat,
    generate_answer,
    infer_model_family,
    load_model_and_processor,
)
from comet_uncertainty.config import as_bool
from comet_uncertainty.progress import ProgressLogger


@dataclass
class BenchmarkCacheConfig:
    benchmark: str
    input_jsonl: str
    images_root: str
    feature_cache_path: str
    dataset_root: str
    model_name: str
    model_family: str
    dtype: str
    device: str
    local_files_only: bool
    max_samples: int
    max_length: int
    max_new_tokens: int
    use_chat_template: bool
    no_truncation: bool
    resume_cache: bool
    save_every: int
    log_every: int


def run_from_stage_config(cache_cfg):
    """Convert benchmark-cache settings into a cache build and return the resulting file path."""
    return run(_normalize_config(cache_cfg))


def run(cfg: BenchmarkCacheConfig) -> str:
    """Cache generated answers and prompt features in input order, resuming from a compatible prefix."""
    if not cfg.benchmark:
        raise ValueError("benchmark_cache.benchmark is required.")
    if not cfg.input_jsonl:
        raise ValueError("benchmark_cache.input_jsonl is required.")
    if not cfg.feature_cache_path:
        raise ValueError("benchmark_cache.feature_cache_path is required.")
    if not cfg.model_name:
        raise ValueError("benchmark_cache.model_name is required.")

    rows = read_jsonl(cfg.input_jsonl)
    if int(cfg.max_samples) > 0:
        rows = rows[: int(cfg.max_samples)]
    if not rows:
        raise RuntimeError(f"No benchmark rows found: {cfg.input_jsonl}")

    model_family = infer_model_family(cfg.model_name, cfg.model_family)
    signature = _signature(cfg, model_family, rows)
    entries = _load_resume_entries(cfg, signature, rows)
    if len(entries) >= len(rows):
        logging.info("[benchmark-cache] cache already complete rows=%d path=%s", len(entries), cfg.feature_cache_path)
        return cfg.feature_cache_path

    device = _device_or_cpu(cfg.device)
    model, processor = load_model_and_processor(
        cfg.model_name,
        dtype_from_name(cfg.dtype),
        device,
        local_files_only=cfg.local_files_only,
    )
    if getattr(getattr(model, "generation_config", None), "temperature", None) is not None:
        model.generation_config.temperature = None

    start = len(entries)
    progress_log = ProgressLogger(
        stage=f"benchmark-cache:{cfg.benchmark}",
        total_units=len(rows),
        unit_name="rows",
        enabled=int(cfg.log_every) > 0,
    )
    progress_log.start(resume_from=start, output=cfg.feature_cache_path)
    for idx in range(start, len(rows)):
        row = rows[idx]
        prompt_text, _ = prepare_prompt(row, cfg.benchmark)
        question_text = str(row.get("question") or row.get("prompt") or row.get("t") or "")
        image = load_benchmark_image(row, cfg.images_root, cfg.dataset_root)
        bundle = _extract_feature_bundle(
            model=model,
            processor=processor,
            model_family=model_family,
            question_text=question_text,
            prompt_text=prompt_text,
            image=image,
            device=device,
            use_chat_template=cfg.use_chat_template,
            no_truncation=cfg.no_truncation,
            max_length=cfg.max_length,
        )
        gen_prompt = _render_prompt(
            processor=processor,
            model_family=model_family,
            text=prompt_text,
            with_image=image is not None,
            use_chat_template=cfg.use_chat_template,
        )
        answer = generate_answer(
            model=model,
            processor=processor,
            prompt=gen_prompt,
            image=image,
            device=device,
            max_new_tokens=cfg.max_new_tokens,
            no_truncation=cfg.no_truncation,
            max_length=cfg.max_length,
        )
        entries.append(
            {
                "id": row.get("id", idx + 1),
                "answer": str(answer),
                "feat_xt_choicefree": bundle["feat_xt_choicefree"],
                "feat_t_choicefree": bundle["feat_t_choicefree"],
                "feat_xt_full": bundle["feat_xt_full"],
                "feat_t_full": bundle["feat_t_full"],
            }
        )
        row_num = idx + 1
        if int(cfg.log_every) > 0 and row_num % int(cfg.log_every) == 0:
            progress_log.update(current_units=row_num, cached=len(entries))
        if int(cfg.save_every) > 0 and row_num % int(cfg.save_every) == 0:
            _save_cache(cfg.feature_cache_path, signature, entries)

    _save_cache(cfg.feature_cache_path, signature, entries)
    progress_log.done(current_units=len(entries), output=cfg.feature_cache_path)
    return cfg.feature_cache_path


def _extract_feature_bundle(
    model,
    processor,
    model_family: str,
    question_text: str,
    prompt_text: str,
    image,
    device: str,
    use_chat_template: bool,
    no_truncation: bool,
    max_length: int,
) -> Dict[str, torch.Tensor]:
    """Extract full-prompt and choice-free features with and without the image."""
    prompt_choicefree_x = _render_prompt(processor, model_family, question_text, image is not None, use_chat_template)
    prompt_choicefree_t = _render_prompt(processor, model_family, question_text, False, use_chat_template)
    prompt_full_x = _render_prompt(processor, model_family, prompt_text, image is not None, use_chat_template)
    prompt_full_t = _render_prompt(processor, model_family, prompt_text, False, use_chat_template)

    feat_xt_choicefree = extract_prompt_feat(
        model=model,
        processor=processor,
        prompt=prompt_choicefree_x,
        image=image,
        device=device,
        no_truncation=no_truncation,
        max_length=max_length,
    ).float().cpu()
    feat_t_choicefree = extract_prompt_feat(
        model=model,
        processor=processor,
        prompt=prompt_choicefree_t,
        image=None,
        device=device,
        no_truncation=no_truncation,
        max_length=max_length,
    ).float().cpu()

    if prompt_full_x == prompt_choicefree_x:
        feat_xt_full = feat_xt_choicefree.clone()
    else:
        feat_xt_full = extract_prompt_feat(
            model=model,
            processor=processor,
            prompt=prompt_full_x,
            image=image,
            device=device,
            no_truncation=no_truncation,
            max_length=max_length,
        ).float().cpu()
    if prompt_full_t == prompt_choicefree_t:
        feat_t_full = feat_t_choicefree.clone()
    else:
        feat_t_full = extract_prompt_feat(
            model=model,
            processor=processor,
            prompt=prompt_full_t,
            image=None,
            device=device,
            no_truncation=no_truncation,
            max_length=max_length,
        ).float().cpu()

    return {
        "feat_xt_choicefree": feat_xt_choicefree,
        "feat_t_choicefree": feat_t_choicefree,
        "feat_xt_full": feat_xt_full,
        "feat_t_full": feat_t_full,
    }


def _render_prompt(processor, model_family: str, text: str, with_image: bool, use_chat_template: bool) -> str:
    """Render a benchmark prompt using the chat template or the model-family fallback."""
    if use_chat_template and hasattr(processor, "apply_chat_template"):
        if with_image:
            content = [{"type": "image"}, {"type": "text", "text": str(text)}]
        else:
            content = [{"type": "text", "text": str(text)}]
        return processor.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True)
    prompt_tmpl = _default_prompt_template(model_family, with_image)
    return prompt_tmpl.format(t=str(text))


def _default_prompt_template(model_family: str, with_image: bool) -> str:
    """Choose the fallback prompt format for the backbone family."""
    family = infer_model_family("", model_family)
    if family == "llava":
        return "USER: <image>\n{t}\nASSISTANT:" if with_image else "USER: {t}\nASSISTANT:"
    if family in {"qwen_vl", "internvl"}:
        return "{t}"
    return "Question: {t}\nAnswer:"


def _signature(cfg: BenchmarkCacheConfig, model_family: str, rows: List[Dict]) -> Dict:
    """Record the input rows and model settings used to check whether a cache can be resumed."""
    return {
        "version": 1,
        "benchmark": str(cfg.benchmark),
        "model_name": str(cfg.model_name),
        "model_family": str(model_family),
        "use_chat_template": bool(cfg.use_chat_template),
        "no_truncation": bool(cfg.no_truncation),
        "prompt_feature_pooling": "mean_last_tail",
        "max_length": int(cfg.max_length),
        "max_new_tokens": int(cfg.max_new_tokens),
        "generation": "greedy",
        "row_signatures": [row_signature(row) for row in rows],
    }


def _load_resume_entries(cfg: BenchmarkCacheConfig, signature: Dict, rows: List[Dict]) -> List[Dict]:
    """Recover reusable entries from an existing cache after checking its signature."""
    if not cfg.resume_cache or not os.path.exists(cfg.feature_cache_path):
        return []

    payload = torch_load_cpu(cfg.feature_cache_path)
    if not isinstance(payload, dict):
        raise TypeError(f"Expected dict benchmark cache at {cfg.feature_cache_path}, got {type(payload).__name__}")
    cached_signature = payload.get("signature")
    if cached_signature != signature:
        raise RuntimeError("Existing benchmark feature cache was built with different rows or settings.")
    entries = payload.get("entries")
    if not isinstance(entries, list):
        raise RuntimeError(f"Existing benchmark feature cache is missing entries: {cfg.feature_cache_path}")
    if len(entries) > len(rows):
        raise RuntimeError(f"Existing benchmark feature cache has too many entries: {len(entries)} > {len(rows)}")
    for idx, entry in enumerate(entries):
        expected_id = str(rows[idx].get("id", idx + 1))
        entry_id = entry.get("id")
        if entry_id is not None and str(entry_id) != expected_id:
            raise RuntimeError(f"Benchmark cache id mismatch at idx={idx + 1}: cache={entry_id} input={expected_id}")
    return list(entries)


def _save_cache(path: str, signature: Dict, entries: List[Dict]):
    """Atomically replace the benchmark cache with its signature and completed entries."""
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    tmp = f"{path}.tmp"
    torch.save({"signature": signature, "entries": entries}, tmp)
    os.replace(tmp, path)


def _device_or_cpu(device: str) -> str:
    """Fall back to CPU when the requested CUDA device is unavailable."""
    requested = str(device)
    if requested.startswith("cuda") and not torch.cuda.is_available():
        return "cpu"
    return requested


def _normalize_config(cache_cfg) -> BenchmarkCacheConfig:
    """Convert stage fields into the typed settings used by the benchmark cache builder."""
    return BenchmarkCacheConfig(
        benchmark=str(_get(cache_cfg, "benchmark", "")),
        input_jsonl=str(_get(cache_cfg, "input_jsonl", "")),
        images_root=str(_get(cache_cfg, "images_root", _get(cache_cfg, "image_root", ""))),
        feature_cache_path=str(_get(cache_cfg, "feature_cache_path", "")),
        dataset_root=str(_get(cache_cfg, "dataset_root", "")),
        model_name=str(_get(cache_cfg, "model_name", "")),
        model_family=str(_get(cache_cfg, "model_family", "auto")),
        dtype=str(_get(cache_cfg, "dtype", "bf16")),
        device=str(_get(cache_cfg, "device", "cuda")),
        local_files_only=as_bool(_get(cache_cfg, "local_files_only", True)),
        max_samples=int(_get(cache_cfg, "max_samples", 0)),
        max_length=int(_get(cache_cfg, "max_length", 256)),
        max_new_tokens=int(_get(cache_cfg, "max_new_tokens", 32)),
        use_chat_template=as_bool(_get(cache_cfg, "use_chat_template", True)),
        no_truncation=as_bool(_get(cache_cfg, "no_truncation", True)),
        resume_cache=as_bool(_get(cache_cfg, "resume_cache", True)),
        save_every=int(_get(cache_cfg, "save_every", 100)),
        log_every=int(_get(cache_cfg, "log_every", 100)),
    )


def _get(cfg, key: str, default=None):
    """Read a configuration field, returning the supplied default when it is absent."""
    if cfg is None:
        return default
    return getattr(cfg, key, default)
