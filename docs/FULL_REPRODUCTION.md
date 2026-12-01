# Full pipeline reproduction

To build all caches from source data before training, follow these steps from the checkout. The example uses Qwen3-VL-8B. Cache building uses CUDA and bf16 by default and downloads the backbone and CLIP on first use. From the checkout, set your data directory and define the workflow arguments:

```bash
DATA=/path/to/CoMet-caches
CONFIG=comet_uncertainty/configs/experiments/qwen3vl8b/paper.yaml
ARGS=(--config_path="$CONFIG" --config__base_root="$DATA" --dataset__image_root=/path/to/cambrian/images --paths__train_cache_dir=outputs/rebuilt/qwen3vl8b --config__cache_root=outputs/rebuilt/qwen3vl8b/benchmark_cache)
```

The published [CoMet-caches dataset](https://huggingface.co/datasets/SanghyukChun/CoMet-caches) contains the filtered Cambrian JSONL, task prior, and benchmark JSONL under `shared/`. The full workflow below rebuilds the task prior and caches and requires the Cambrian dataset, including the images referenced by the filtered JSONL, as well as the benchmark source images. The filtered Cambrian JSONL is included in `shared/`; obtain its source images separately from the [Cambrian737k dataset](https://huggingface.co/datasets/LanguageBind/Cambrian737k).

1. Download `shared/` from [CoMet-caches](https://huggingface.co/datasets/SanghyukChun/CoMet-caches) into `DATA`. The configuration reads the filtered Cambrian JSONL and benchmark JSONL files directly from `DATA/shared/`.
2. Obtain the source images separately and set `--dataset__image_root` above to the Cambrian image directory. Relative benchmark image paths also default to this directory; override with `--benchmark_cache__images_root=/path/to/benchmark/images` when needed. For parquet-backed images, install `python -m pip install -e '.[parquet]'` and provide `--benchmark_cache__dataset_root` for each split in step 5. The output overrides above write newly built caches under `outputs/rebuilt/` instead of replacing downloaded caches.
3. Build the task prior using [CLIP ViT-L/14 at 336px](https://huggingface.co/openai/clip-vit-large-patch14-336):

   ```bash
   comet stage task-prior "${ARGS[@]}" --task_prior__sim_local_files_only=False
   ```

4. Extract the training cache using the MLLM:

   ```bash
   comet stage train-cache "${ARGS[@]}" --model__local_files_only=False
   ```

5. Extract each benchmark cache, keeping the JSONL files in their original order:

   ```bash
   for split in mmmu_val mmmu_dev mmmu; do
     comet stage benchmark-cache "${ARGS[@]}" --benchmark_cache__target="$split" --benchmark_cache__dataset_root=/path/to/MMMU --model__local_files_only=False
   done
   comet stage benchmark-cache "${ARGS[@]}" --benchmark_cache__target=mmmu_pro --benchmark_cache__dataset_root=/path/to/MMMU_Pro --model__local_files_only=False
   comet stage benchmark-cache "${ARGS[@]}" --benchmark_cache__target=mmstar --benchmark_cache__dataset_root=/path/to/MMStar --model__local_files_only=False
   for split in vqav2_adapt_10k vqav2 vizwiz okvqa hallusionbench; do
     comet stage benchmark-cache "${ARGS[@]}" --benchmark_cache__target="$split" --model__local_files_only=False
   done
   ```

6. Train, adapt, and evaluate:

   ```bash
   comet plan "${ARGS[@]}"
   comet run "${ARGS[@]}"
   ```

Once model snapshots are cached locally, the download flags can be omitted. The [reproduction report](REPRODUCTION.md) gives the settings and benchmark results for all four models.

