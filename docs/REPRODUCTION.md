# Configuration Details for Reproduction

All four runs trained fresh CoMet heads on 199,000 cached Cambrian examples, selected the pretraining epoch on 1,000 held-out examples, then adapted on MMMU validation and the VQA v2 adaptation split. The adaptation sweep selected its checkpoint by MMMU dev AUROC. Each run used one NVIDIA L40 and eight CPU cores.

| Model | Host RAM | Training batch | Task weight | Selected adaptation batch / LR / epoch | Elapsed |
|---|---:|---:|---:|---|---|
| Qwen3-VL-2B | 32 GiB | 32 | 0.25 | 128 / 0.001 / 25 | 4 h 01 min |
| Qwen3-VL-4B | 32 GiB | 64 | 1.0 | 128 / 0.001 / 30 | 2 h 15 min |
| Qwen3-VL-8B | 64 GiB | 32 | 0.25 | 128 / 0.001 / 46 | 3 h 58 min |
| InternVL3.5-1B | 32 GiB | 64 | 1.0 | 256 / 0.0001 / 46 | 2 h 09 min |

## Evaluation by benchmark

### Qwen3-VL-2B

| Benchmark | Rows | AUROC | AP | FPR95 |
|---|---:|---:|---:|---:|
| vqav2 | 10000 | 0.8330 | 0.7649 | 0.6085 |
| vizwiz | 4319 | 0.7832 | 0.8487 | 0.7318 |
| VizWiz unanswerable | 4319 | 0.7882 | 0.5961 | 0.6408 |
| okvqa | 5046 | 0.7397 | 0.7382 | 0.7811 |
| hallusionbench | 1129 | 0.7147 | 0.7908 | 0.7786 |
| mmmu_val | 900 | 0.8738 | 0.9461 | 0.3868 |
| mmmu | 10500 | 0.8747 | 0.9564 | 0.3500 |
| mmmu_pro | 1730 | 0.8337 | 0.9529 | 0.4421 |
| mmstar | 1500 | 0.8187 | 0.8782 | 0.5228 |

### Qwen3-VL-4B

| Benchmark | Rows | AUROC | AP | FPR95 |
|---|---:|---:|---:|---:|
| vqav2 | 10000 | 0.8440 | 0.5239 | 0.6436 |
| vizwiz | 4319 | 0.7927 | 0.8126 | 0.6957 |
| VizWiz unanswerable | 4319 | 0.7666 | 0.5562 | 0.6408 |
| okvqa | 5046 | 0.7149 | 0.5571 | 0.8129 |
| hallusionbench | 1129 | 0.6435 | 0.5231 | 0.8813 |
| mmmu_val | 900 | 0.8493 | 0.8657 | 0.5178 |
| mmmu | 10500 | 0.7767 | 0.8189 | 0.6876 |
| mmmu_pro | 1730 | 0.7394 | 0.8511 | 0.7775 |
| mmstar | 1500 | 0.8296 | 0.8593 | 0.5006 |

### Qwen3-VL-8B

| Benchmark | Rows | AUROC | AP | FPR95 |
|---|---:|---:|---:|---:|
| vqav2 | 10000 | 0.8361 | 0.6644 | 0.6642 |
| vizwiz | 4319 | 0.8148 | 0.8646 | 0.6632 |
| VizWiz unanswerable | 4319 | 0.7970 | 0.6345 | 0.6892 |
| okvqa | 5046 | 0.7461 | 0.6560 | 0.7763 |
| hallusionbench | 1129 | 0.6048 | 0.5102 | 0.8414 |
| mmmu_val | 900 | 0.8416 | 0.8268 | 0.6644 |
| mmmu | 10500 | 0.7703 | 0.7825 | 0.7248 |
| mmmu_pro | 1730 | 0.7257 | 0.8105 | 0.7944 |
| mmstar | 1500 | 0.8530 | 0.8808 | 0.4442 |

### InternVL3.5-1B

| Benchmark | Rows | AUROC | AP | FPR95 |
|---|---:|---:|---:|---:|
| vqav2 | 10000 | 0.7733 | 0.5417 | 0.7087 |
| vizwiz | 4319 | 0.7524 | 0.8133 | 0.7585 |
| VizWiz unanswerable | 4319 | 0.8075 | 0.6405 | 0.6282 |
| okvqa | 5046 | 0.6772 | 0.5863 | 0.8444 |
| hallusionbench | 1129 | 0.6555 | 0.6581 | 0.9055 |
| mmmu_val | 900 | 0.6771 | 0.7350 | 0.8726 |
| mmmu | 10500 | 0.6302 | 0.7301 | 0.8801 |
| mmmu_pro | 1730 | 0.6098 | 0.7712 | 0.9309 |
| mmstar | 1500 | 0.7393 | 0.8151 | 0.7426 |
