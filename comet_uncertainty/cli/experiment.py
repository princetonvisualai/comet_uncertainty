"""Run CoMet workflows, individual stages, and cache merges from the command line.

CoMet: Context and Multiplicity Decomposition for Multimodal Uncertainty Estimation

Copyright (c) 2026-present Sanghyuk Chun
SPDX-License-Identifier: MIT
"""

import json
import logging
from typing import Optional

import fire

from comet_uncertainty.benchmarks.eval_suite import run_from_stage_config as run_eval_suite
from comet_uncertainty.benchmarks.cache_builder import run_from_stage_config as run_benchmark_cache
from comet_uncertainty.benchmarks.evaluate import run_from_stage_config as run_eval
from comet_uncertainty.cache.merge import main as merge_cache
from comet_uncertainty.cache.collect import run_from_stage_config as run_train_cache
from comet_uncertainty.config import load_stage_config, setup_logging
from comet_uncertainty.task_prior.builder import run as run_task_prior
from comet_uncertainty.training.adaptation_sweep import run_from_stage_config as run_adapt_sweep
from comet_uncertainty.training.benchmark_adaptation import run_from_stage_config as run_adapt
from comet_uncertainty.training.comet_head import run as run_training
from comet_uncertainty.training.config import train_config_from_stage
from comet_uncertainty.training.pretrain_sweep import run_from_stage_config as run_pretrain_sweep


def run(config_path: Optional[str] = None, **overrides):
    """Execute the experiment's stages in their configured order using one resolved configuration."""
    cfg = load_stage_config(config_path, **overrides)
    _log_plan(cfg)
    for stage in list(cfg.workflow.stages):
        _run_stage(str(stage), cfg)


def plan(config_path: Optional[str] = None, **overrides):
    """Print the resolved stage order and artifact paths as JSON.

    For a standalone configuration without a resolved workflow, print an empty JSON object.
    """
    cfg = load_stage_config(config_path, **overrides)
    _log_plan(cfg)
    resolved = getattr(cfg, "resolved", None)
    if resolved is None:
        print("{}")
        return
    plan_obj = {
        key: value
        for key, value in resolved.to_dict().items()
        if value not in ("", [], {})
    }
    print(json.dumps(plan_obj, ensure_ascii=False, indent=2, sort_keys=True))


def stage(name: str, config_path: Optional[str] = None, **overrides):
    """Run a named stage with config overrides."""
    name = name.replace("-", "_")
    cfg = load_stage_config(config_path, **overrides)
    _log_plan(cfg)
    _run_stage(name, cfg)


def main():
    """Expose the workflow, plan, stage, and cache-merge commands through Fire."""
    setup_logging()
    fire.Fire({"run": run, "plan": plan, "stage": stage, "merge-train-cache": merge_cache})


def _run_stage(stage: str, cfg):
    """Dispatch a resolved configuration to the requested stage implementation."""
    if stage == "task_prior":
        run_task_prior(cfg.task_prior)
        return
    if stage == "train_cache":
        run_train_cache(cfg.train_cache, cfg.task_prior)
        return
    if stage == "benchmark_cache":
        run_benchmark_cache(cfg.benchmark_cache)
        return
    if stage == "train":
        run_training(train_config_from_stage(cfg))
        return
    if stage == "pretrain_sweep":
        run_pretrain_sweep(cfg)
        return
    if stage == "adapt":
        run_adapt(cfg.adapt, cfg.train)
        return
    if stage == "adapt_sweep":
        run_adapt_sweep(cfg.adapt_sweep, cfg.adapt, cfg.train)
        return
    if stage == "eval" and hasattr(cfg, "eval"):
        run_eval(cfg.eval)
        return
    if stage in ("eval", "eval_suite"):
        run_eval_suite(cfg.eval_suite)
        return
    raise ValueError(f"Unknown workflow stage: {stage}")


def _log_plan(cfg):
    """Log the workflow order and nonempty artifact paths for an experiment."""
    resolved = getattr(cfg, "resolved", None)
    if resolved is None:
        return
    workflow = " -> ".join(str(stage) for stage in getattr(resolved, "workflow", []))

    logging.info("[plan] workflow=%s", workflow)
    for key in ("train_cache", "train_head", "adapt_input_head", "adapted_head", "eval_head", "eval_dir"):
        value = getattr(resolved, key, "")
        if value:
            logging.info("[plan] %s=%s", key, value)


if __name__ == "__main__":
    main()
