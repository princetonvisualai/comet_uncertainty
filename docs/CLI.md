# Command-line interface

Installing the package exposes one executable, `comet`. Commands accept `--config_path=PATH` and nested configuration overrides such as `--train__epochs=10`; use `comet --help` or `comet <command> --help` for help. Experiment recipes resolve paths and workflow stages; `comet plan` previews them before execution.

| Command | Purpose | Example |
| --- | --- | --- |
| `comet plan` | Print resolved workflow and artifact paths. | `comet plan --config_path="$CONFIG" --config__base_root="$DATA"` |
| `comet run` | Execute the configured workflow in order. | `comet run --config_path="$CONFIG" --config__base_root="$DATA"` |
| `comet stage` | Run one named stage. | `comet stage train --config_path="$CONFIG" --config__base_root="$DATA"` |
| `comet merge-train-cache` | Validate and merge training-cache shards. | `comet merge-train-cache --input_paths='outputs/shards/*.pt' --output_path=outputs/train_cache.pt` |

The stage names are `task-prior` (build task prior), `train-cache` (extract training features), `benchmark-cache` (extract one benchmark's features), `train` (train a head), `pretrain-sweep` (compare pretraining settings), `adapt` (adapt one head), `adapt-sweep` (select an adaptation setting), `eval` (evaluate one benchmark when configured, otherwise the suite), and `eval-suite` (evaluate the configured suite). Hyphens and underscores are both accepted. For example:

```bash
comet stage benchmark-cache "${ARGS[@]}" --benchmark_cache__target=mmmu_val
comet stage adapt-sweep "${ARGS[@]}"
comet stage eval-suite "${ARGS[@]}"
```

The examples using `ARGS` assume it is defined as in the [cached reproduction guide](CACHED_REPRODUCTION.md). Stages depend on their configured input artifacts: run the preceding stages first or supply the matching prepared artifacts. For standalone stages and their defaults, see [stages.yaml](../comet_uncertainty/configs/qwen3vl8b/stages.yaml); for a complete pretraining sweep see [the sweep recipe](../comet_uncertainty/configs/experiments/qwen3vl8b/pretrain_sweep_adapt_sweep_eval.yaml).

