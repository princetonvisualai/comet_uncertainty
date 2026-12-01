"""Exercise the cached train, adapt, and evaluate workflow on small CPU tensors.

CoMet: Context and Multiplicity Decomposition for Multimodal Uncertainty Estimation

Copyright (c) 2026-present Sanghyuk Chun
SPDX-License-Identifier: MIT
"""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch
import yaml

from comet_uncertainty.config import PACKAGE_DIR


class CachedWorkflowTest(unittest.TestCase):
    def test_train_adapt_evaluate_on_cpu(self):
        """Run the CLI on synthetic caches and verify checkpoint creation and the final evaluation count."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            generator = torch.Generator().manual_seed(0)
            x = torch.randn(12, 8, generator=generator)
            t = torch.randn(12, 8, generator=generator)
            torch.save({
                "feats": x, "task_feats": t, "corrects": [0, 1] * 6,
                "score_lists": [[1.0, -1.0]] * 12, "ll_t_lists": [[0.0, 1.0]] * 12,
            }, root / "train_cache.pt")

            rows = [
                {"id": str(i), "question": "Which color?", "choices": ["red", "blue"], "answer_idx": i % 2}
                for i in range(12)
            ]
            (root / "bench.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
            entries = [
                {"id": row["id"], "answer": "A", "feat_xt_full": x[i], "feat_t_full": t[i]}
                for i, row in enumerate(rows)
            ]
            torch.save({"entries": entries}, root / "bench.pt")
            benchmark = {"input_jsonl": str(root / "bench.jsonl"), "feature_cache_path": str(root / "bench.pt")}
            config = {
                "imports": [str(PACKAGE_DIR / "configs/experiments/qwen3vl8b/train_adapt_eval.yaml")],
                "paths": {"output_root": str(root), "train_cache_dir": str(root)},
                "model": {"device": "cpu"}, "head": {"hidden": 8, "depth": 1},
                "train_cache": {"num_train_samples": 8, "num_val_samples": 4},
                "train": {"epochs": 1, "batch_size": 4},
                "adapt": {"epochs": 1, "batch_size": 4, "extra_train_benchmarks": []},
                "benchmarks": {"mmmu_val": benchmark, "mmmu_dev": benchmark},
                "benchmark_suites": {"main": ["mmmu_val"]},
            }
            config_path = root / "experiment.yaml"
            config_path.write_text(yaml.safe_dump(config))
            result = subprocess.run(
                [sys.executable, "-m", "comet_uncertainty.cli.experiment", "run", f"--config_path={config_path}"],
                capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            checkpoints = root / "checkpoints"
            self.assertEqual(sorted(p.name for p in checkpoints.rglob("*.pt")), ["adapted.pt", "pretrained.pt"])
            adapted = torch.load(checkpoints / "adapted.pt", map_location="cpu", weights_only=False)
            self.assertEqual(adapted["pretrained_checkpoint"], str(checkpoints / "pretrained.pt"))
            summary = json.loads((root / "eval/summary_metrics.json").read_text())
            self.assertEqual(summary["head_ckpt"], str(root / "checkpoints/adapted.pt"))
            self.assertEqual(summary["benchmarks"][0]["n"], len(rows))

            staged = root / "individual"
            command = [sys.executable, "-m", "comet_uncertainty.cli.experiment", "stage"]
            for stage in ("train", "adapt", "eval-suite"):
                result = subprocess.run(
                    [*command, stage, f"--config_path={config_path}", f"--paths__output_root={staged}",
                     "--train__keep_last_checkpoint=True"], capture_output=True, text=True,
                )
                self.assertEqual(result.returncode, 0, result.stderr)

            self.assertTrue((staged / "checkpoints/last.pt").is_file())
            for filename in ("pretrained.pt", "adapted.pt"):
                expected = torch.load(checkpoints / filename, map_location="cpu", weights_only=False)
                actual = torch.load(staged / "checkpoints" / filename, map_location="cpu", weights_only=False)
                self.assertEqual(actual["selected_epoch"], expected["selected_epoch"])
                for key, tensor in expected["head"].items():
                    self.assertTrue(torch.equal(actual["head"][key], tensor), key)
            staged_summary = json.loads((staged / "eval/summary_metrics.json").read_text())
            self.assertEqual(staged_summary["head_ckpt"], str(staged / "checkpoints/adapted.pt"))
            expected_rows = Path(summary["benchmarks"][0]["save_jsonl"]).read_text()
            actual_rows = Path(staged_summary["benchmarks"][0]["save_jsonl"]).read_text()
            self.assertEqual(expected_rows, actual_rows)
