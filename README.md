# CoMet: Context and Multiplicity Decomposition for Multimodal Uncertainty Estimation

[![arXiv](https://img.shields.io/badge/arXiv-2606.32012-b31b1b.svg)](https://arxiv.org/abs/2606.32012)
[![github](https://img.shields.io/badge/Github-Code-black.svg)](https://github.com/princetonvisualai/comet_uncertainty)
[![model_hub](https://img.shields.io/badge/HuggingFace-Hub-blue.svg)](https://huggingface.co/collections/SanghyukChun/comet) [![project page](https://img.shields.io/badge/Project-Website-success.svg)](https://princetonvisualai.github.io/comet_uncertainty/)

Official Python implementation of CoMet (NeurIPS 2026) | [Paper](https://arxiv.org/abs/2606.32012) | [Huggingface models](https://huggingface.co/SanghyukChun/CoMet) | [Huggingface datasets](https://huggingface.co/datasets/SanghyukChun/CoMet-caches) | [Project Page](https://princetonvisualai.github.io/comet_uncertainty/)

[Sanghyuk Chun](https://sanghyukchun.github.io/home/), [William Yang](https://yang-william.github.io/), [Amaya Dharmasiri](https://theamaya.github.io/amayadharmasiri/), [Olga Russakovsky](https://www.cs.princeton.edu/~olgarus/)

## Installation

```bash
git clone https://github.com/princetonvisualai/comet_uncertainty.git
cd comet_uncertainty
python -m pip install -e .
```

This installs the `comet` CLI. See the [command-line interface guide](docs/CLI.md) section for available commands and usage.

Run `python -m unittest discover -s tests -v` to check the installation with synthetic data.

## Quick start

### 0. Download files

- (For inference) pre-trained CoMet heads: [SanghyukChun/CoMet](https://huggingface.co/SanghyukChun/CoMet)
- (For training) pre-extracted caches: [SanghyukChun/CoMet-caches](https://huggingface.co/datasets/SanghyukChun/CoMet-caches)

### 1. Run inference with a trained CoMet head

CoMet predicts uncertainty from features of an image and question extracted by an Multimodal Large Language Model (MLLM). CoMet is an uncertainty head, not a standalone answer generator. CoMet estimates two uncertainty values, task-specific uncertainty ($u_t$, How broad is the answer candidate space induced by the question t?) and multiplicity-specific uncertainty ($u_{x \mid t}$, How many of those answer candidates remain plausible
with x?)

This example uses [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) as backbone.

1. Prepare a local image and replace `IMAGE` and `QUESTION` below. The first run downloads the CoMet checkpoint from [Hugging Face](https://huggingface.co/SanghyukChun/CoMet) and the [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) backbone. The example assumes a CUDA GPU with enough memory for that model.
2. Save the following as `inference.py` in the checkout and run `python inference.py`.

```python
import torch
from PIL import Image
from huggingface_hub import hf_hub_download
from comet_uncertainty.cache.vlm import build_prompt_pair, extract_prompt_feat, load_model_and_processor
from comet_uncertainty.modeling.checkpoint import load_comet_head_checkpoint
from comet_uncertainty.modeling.heads import forward_predictions

HEAD = hf_hub_download(repo_id="SanghyukChun/CoMet", filename="qwen3vl8b/comet_head.pt")
IMAGE = "/path/to/image.jpg"
QUESTION = "What is in this image?"
DEVICE = "cuda"

model, processor = load_model_and_processor(
    "Qwen/Qwen3-VL-8B-Instruct", torch.bfloat16, DEVICE, local_files_only=False
)
head, checkpoint = load_comet_head_checkpoint(HEAD, DEVICE)
head.eval()
image = Image.open(IMAGE).convert("RGB")
prompt_xt, prompt_t = build_prompt_pair(processor, "qwen_vl", QUESTION)
feat_xt = extract_prompt_feat(model, processor, prompt_xt, image, DEVICE).unsqueeze(0).to(DEVICE).float()
feat_t = extract_prompt_feat(model, processor, prompt_t, None, DEVICE).unsqueeze(0).to(DEVICE).float()
with torch.no_grad():
    prediction = forward_predictions(
        head, feat_xt, feat_t,
        task_uncertainty_weight=float(checkpoint.get("task_uncertainty_weight", 1.0)),
        multiplicity_uncertainty_weight=float(checkpoint.get("multiplicity_uncertainty_weight", 1.0)),
    )
print("Total uncertainty:", prediction["u"].item())
print("Task uncertainty:", prediction["u_t"].item())
print("Multiplicity uncertainty:", prediction["u_xt"].item())
```

Use a checkpoint trained for the same backbone and the same prompt format. The [model repository](https://huggingface.co/SanghyukChun/CoMet/tree/main) also contains checkpoints for Qwen3-VL-2B, Qwen3-VL-4B, and InternVL3.5-1B. The result is an uncertainty score; use the MLLM separately if you also need an answer.

### 2. Reproduce training from prepared caches

CoMet can be trained using features extracted from a frozen MLLM. For training efficiency, we provide pre-extracted features in [CoMet-caches](https://huggingface.co/datasets/SanghyukChun/CoMet-caches). The [cached reproduction guide](docs/CACHED_REPRODUCTION.md) explains how to train and adapt only the CoMet head using these features and reproduce the results. The Cambrian dataset and benchmark datasets are not needed for this workflow because their features have already been extracted.

### 3. Full pipeline reproduction

The [full pipeline reproduction guide](docs/FULL_REPRODUCTION.md) explains how to reproduce the entire pipeline, including extracting the features used in Section 2. This requires the Cambrian dataset and source images, as well as the benchmark images.

## Repository layout

```text
.
├── comet_uncertainty/
│   ├── cli/          # Entry points for comet run, plan, and stage
│   ├── configs/      # YAML recipes for experiments, ablations, models, and datasets
│   ├── config.py     # Loads recipes and resolves CLI overrides and stage inputs
│   ├── task_prior/   # Clusters Cambrian prompts and builds prototype answer banks (Section 4.2)
│   ├── cache/        # Collects and merges training features and verifier scores (Section C.5)
│   ├── modeling/     # Defines the CoMet head and computes uncertainty targets (Section 4.3)
│   ├── training/     # Trains and adapts heads, runs sweeps, and selects checkpoints (Section C.5 and D.3)
│   └── benchmarks/   # Builds benchmark caches, scores answers, and reports metrics
├── tests/            # Configuration checks and a small end-to-end CPU run
└── pyproject.toml    # Package dependencies and the comet command
```

To trace the method, start with [target construction](comet_uncertainty/modeling/targets.py), then read the [head](comet_uncertainty/modeling/heads.py) and the [training loss](comet_uncertainty/training/objective.py). To change an experiment, start with its [YAML recipe](comet_uncertainty/configs/experiments/qwen3vl8b/train_adapt_eval.yaml).

## Citation

```
@inproceedings{chun2026comet,
    title={{CoMet}: Context and Multiplicity Decomposition for Multimodal Uncertainty Estimation},
    author={Chun, Sanghyuk and Yang, William and Dharmasiri, Amaya and Russakovsky, Olga},
    year={2026},
    booktitle={Neural Information Processing Systems (NeurIPS)},
}
```

## License

The CoMet code and experiment configurations are released under the [MIT License](LICENSE). Third-party models, model weights, and datasets are subject to their respective licenses.

## Acknowledgement

This repository was developed with the assistance of OpenAI Codex. The authors reviewed and validated the code.
