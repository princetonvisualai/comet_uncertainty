import unittest
from unittest.mock import patch

from PIL import Image

from comet_uncertainty.benchmarks.images import load_benchmark_image, _load_parquet_dataset


class BenchmarkDatasetRootTest(unittest.TestCase):
    def test_configured_root_is_used(self):
        row = {"image_parquet": {"benchmark": "mmstar", "row_idx": 0}}
        with patch("comet_uncertainty.benchmarks.images._load_parquet_dataset", return_value=[{"image": Image.new("RGB", (1, 1))}]) as load:
            load_benchmark_image(row, dataset_root="/new")
        load.assert_called_once_with(row["image_parquet"], "/new")


    def test_missing_configured_root_raises(self):
        with self.assertRaisesRegex(ValueError, "benchmark_cache.dataset_root"):
            _load_parquet_dataset({"benchmark": "mmmu"})


if __name__ == "__main__":
    unittest.main()
