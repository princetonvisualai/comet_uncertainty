# Reproduce training from prepared caches

The [CoMet-caches dataset](https://huggingface.co/datasets/SanghyukChun/CoMet-caches) provides model-specific training and benchmark caches and the shared benchmark JSONL files. This guide runs training, the adaptation sweep, and evaluation for Qwen3-VL-8B. The Cambrian dataset and its original images are not needed: the required Cambrian features are already in the training cache. This workflow also does not require benchmark images or backbone weights.

The original 8B run used one NVIDIA L40 GPU, eight CPU cores, and 64 GiB host RAM. The download is large (the 8B training cache alone is about 26 GB); allow enough disk space. See [reproduction results](REPRODUCTION.md) for all four models.

## 1. Install and download

Follow the [installation instructions](../README.md#installation), then run the commands below from the repository checkout. This downloads only the 8B files and shared benchmark annotations into `data/comet-caches`:

```bash
python - <<'PY'
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="SanghyukChun/CoMet-caches",
    repo_type="dataset",
    local_dir="data/comet-caches",
    allow_patterns=["qwen3vl8b/*", "shared/benchmark_jsonl/*"],
)
PY
```

The resulting layout is:

```text
data/comet-caches/
├── qwen3vl8b/
│   ├── train_cache.pt
│   └── benchmark_cache/       # ten feature caches
└── shared/
    └── benchmark_jsonl/       # ten matching annotations
```

## 2. Train, adapt, and evaluate

Set the cache paths and preview the workflow, then run it:

```bash
DATA="$PWD/data/comet-caches"
CONFIG=comet_uncertainty/configs/experiments/qwen3vl8b/paper.yaml
ARGS=(--config_path="$CONFIG" --config__base_root="$DATA")
comet plan "${ARGS[@]}"
comet run "${ARGS[@]}"
```

The selected heads are saved under `outputs/comet_train/qwen3vl8b/paper/checkpoints/`; evaluation metrics are in `outputs/comet_train/qwen3vl8b/paper/eval/summary_metrics.json`.

For the other backbones, download the matching model folder instead of `qwen3vl8b/*`, keep `DATA` set to the download root, and select its paper recipe:

| Backbone | Recipe |
| --- | --- |
| Qwen3-VL-2B | [qwen3vl2b_paper.yaml](../comet_uncertainty/configs/experiments/qwen3vl2b_paper.yaml) |
| Qwen3-VL-4B | [qwen3vl4b_paper.yaml](../comet_uncertainty/configs/experiments/qwen3vl4b_paper.yaml) |
| InternVL3.5-1B | [internvl3_5_1b_paper.yaml](../comet_uncertainty/configs/experiments/internvl3_5_1b_paper.yaml) |

Each recipe sets the paper workflow, batch size, task weight, and a separate model-specific output directory. See the [reproduction results](REPRODUCTION.md) for the settings and metrics.
