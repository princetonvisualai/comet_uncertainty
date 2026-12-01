"""Check storage resolution, fixed feature settings, and model-specific evaluation suites.

CoMet: Context and Multiplicity Decomposition for Multimodal Uncertainty Estimation

Copyright (c) 2026-present Sanghyuk Chun
SPDX-License-Identifier: MIT
"""

import unittest
from pathlib import Path

from comet_uncertainty.config import load_stage_config


EXPERIMENT = "configs/experiments/qwen3vl8b/train_adapt_eval.yaml"


class ExperimentConfigTest(unittest.TestCase):
    def test_paper_recipes_match_reproduction_settings(self):
        for model, batch, weight in (("qwen3vl2b", 32, 0.25), ("qwen3vl4b", 64, 1.0),
                                     ("internvl3_5_1b", 64, 1.0), ("qwen3vl8b", 32, 0.25)):
            with self.subTest(model=model):
                root = "configs/experiments/"
                recipe = f"{root}qwen3vl8b/paper.yaml" if model == "qwen3vl8b" else f"{root}{model}_paper.yaml"
                cfg = load_stage_config(recipe, config__base_root="/data")
                self.assertEqual(cfg.workflow.stages, ["train", "adapt_sweep", "eval_suite"])
                self.assertEqual(cfg.train.batch_size, batch)
                self.assertEqual(cfg.train.task_uncertainty_weight, weight)
                self.assertEqual(cfg.train.benchmark_eval, "")
                self.assertEqual(cfg.resolved.train_cache, f"/data/{model}/train_cache.pt")
                self.assertEqual(Path(cfg.adapt.feature_cache_path).parent, Path(f"/data/{model}/benchmark_cache"))
                self.assertEqual(cfg.adapt.input_jsonl, "/data/shared/benchmark_jsonl/mmmu_val.jsonl")
                self.assertEqual(cfg.dataset.cambrian_jsonl, "/data/shared/Cambrian737k_filtered_flatten_coco_gqa_nobbox.jsonl")

    def test_storage_roots_and_explicit_paths(self):
        """Check relative defaults, independent storage roots, and explicit per-benchmark path overrides."""
        default = load_stage_config(EXPERIMENT)
        self.assertEqual(Path(default.dataset.image_root), Path("Cambrian-10M"))
        self.assertEqual(Path(default.eval_suite.benchmarks[0].feature_cache_path).parent, Path("benchmark_cache"))

        cfg = load_stage_config(EXPERIMENT, config__base_root="/data", config__cache_root="/cache",
                                benchmarks__vqav2__feature_cache_path="custom.pt")
        self.assertEqual(cfg.train_cache.image_root, "/data/Cambrian-10M")
        self.assertEqual(Path(cfg.adapt.feature_cache_path).parent, Path("/cache"))
        self.assertEqual(cfg.eval_suite.benchmarks[0].feature_cache_path, "custom.pt")
        self.assertEqual(cfg.train.dump_dir, default.train.dump_dir)

    def test_sweep_evaluates_the_last_explicit_training_stage(self):
        """Select the pretrained winner unless the recipe explicitly adapts it before evaluation."""
        recipe = "configs/experiments/qwen3vl8b/pretrain_sweep_adapt_sweep_eval.yaml"
        cfg = load_stage_config(recipe)
        self.assertEqual(cfg.workflow.stages, ["pretrain_sweep", "adapt_sweep", "eval_suite"])
        self.assertEqual(cfg.adapt.head_ckpt, cfg.resolved.train_head)
        self.assertEqual(cfg.eval_suite.head_ckpt, cfg.adapt_sweep.final_output_ckpt)

        pretrain_only = load_stage_config(recipe, workflow__stages=["pretrain_sweep", "eval_suite"])
        self.assertEqual(pretrain_only.eval_suite.head_ckpt, pretrain_only.resolved.train_head)
        self.assertEqual(pretrain_only.resolved.adapted_head, "")

    def test_fixed_feature_override(self):
        """Check that supported pooling is accepted and a conflicting feature setting is rejected."""
        load_stage_config(EXPERIMENT, features__prompt_feature_pooling="mean_last_tail")
        with self.assertRaisesRegex(ValueError, "features.prompt_feature_pooling"):
            load_stage_config(EXPERIMENT, features__prompt_feature_pooling="last")

    def test_standalone_suite_membership_and_storage(self):
        """Verify model-specific MMMU validation membership and cache-root inheritance."""
        for model in ("qwen3vl2b", "qwen3vl4b", "qwen3vl8b", "internvl3_5_1b"):
            with self.subTest(model=model):
                cfg = load_stage_config(f"configs/{model}/stages.yaml", config__base_root="/data")
                items = cfg.eval_suite.benchmarks
                self.assertEqual("mmmu_val" in [item.name for item in items], model == "qwen3vl2b")
                for item in items:
                    self.assertEqual(Path(item.feature_cache_path).parent, Path("/data/benchmark_cache"))
