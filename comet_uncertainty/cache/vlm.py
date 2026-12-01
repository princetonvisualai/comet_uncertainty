"""Extract prompt features and score candidate text with frozen multimodal backbones.

CoMet: Context and Multiplicity Decomposition for Multimodal Uncertainty Estimation

Copyright (c) 2026-present Sanghyuk Chun
SPDX-License-Identifier: MIT
"""

import logging
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from PIL import Image


_REMOTE_CODE_KEYWORDS = (
    "internvl",
    "phi-3.5-vision",
    "phi-vision",
    "minicpm",
    "molmo",
)


def dtype_from_name(name: str) -> torch.dtype:
    """Map a configured precision name to a PyTorch floating-point dtype."""
    lowered = str(name or "fp32").strip().lower()
    if lowered == "bf16":
        return torch.bfloat16
    if lowered in {"fp16", "float16"}:
        return torch.float16
    return torch.float32


def resolve_device(device: str) -> str:
    """Use the requested inference device, falling back to CPU if CUDA is unavailable."""
    requested = str(device or "cpu")
    if requested.startswith("cuda") and not torch.cuda.is_available():
        return "cpu"
    return requested


def infer_model_family(model_name: str, requested_family: str) -> str:
    """Honor the requested family or infer a prompt family from the backbone name."""
    requested = str(requested_family or "auto").strip().lower()
    if requested and requested != "auto":
        return requested
    lowered = str(model_name).lower()
    if "llava" in lowered:
        return "llava"
    if "qwen" in lowered and "vl" in lowered:
        return "qwen_vl"
    if "internvl" in lowered:
        return "internvl"
    return "generic"


def load_model_and_processor(model_name: str, dtype: torch.dtype, device: str, local_files_only: bool = True):
    """Load a processor and compatible model for inference on the requested device."""
    from transformers import AutoProcessor

    device = resolve_device(device)
    if device == "cpu" and dtype != torch.float32:
        logging.warning("[train-cache] forcing model dtype to fp32 on CPU")
        dtype = torch.float32

    trust_remote_code = _needs_trust_remote_code(model_name)
    processor, trust_remote_code = _load_processor(
        AutoProcessor,
        model_name,
        trust_remote_code,
        local_files_only=local_files_only,
    )
    load_errors: List[str] = []
    for cls in _loader_candidates():
        try:
            model = cls.from_pretrained(
                model_name,
                torch_dtype=dtype,
                trust_remote_code=trust_remote_code,
                local_files_only=bool(local_files_only),
            )
            if device.startswith("cuda") and not hasattr(model, "hf_device_map"):
                model = model.to(device)
            model.eval()
            logging.info("[train-cache] loaded model=%s class=%s", model_name, cls.__name__)
            return model, processor
        except Exception as exc:
            load_errors.append(f"{cls.__name__}: {type(exc).__name__}: {exc}")
    raise RuntimeError(f"Failed to load model for {model_name}.\n" + "\n".join(load_errors))


def build_prompt_pair(processor, model_family: str, task: str, use_chat_template: bool = True) -> Tuple[str, str]:
    """Render the same task as an image-conditioned prompt and a text-only prompt."""
    if use_chat_template and hasattr(processor, "apply_chat_template"):
        return (
            _build_chat_prompt(processor, task, with_image=True),
            _build_chat_prompt(processor, task, with_image=False),
        )
    prompt_x, prompt_t = _default_prompt_templates(model_family)
    return prompt_x.format(t=task), prompt_t.format(t=task)


def build_verify_prompt(processor, model_family: str, task: str, answer: str, use_chat_template: bool = True) -> str:
    """Format a task and proposed answer for yes/no verification with the image."""
    if use_chat_template and hasattr(processor, "apply_chat_template"):
        text = f"Question: {task}\nProposed answer: {answer}\n"
        # text += "Is this answer correct? Answer Yes or No."
        # TODO check...
        text += "Only answer Yes if the image clearly supports the answer.\nIf the image is missing, unclear, or the answer is not visually confirmed, answer No. Answer Yes or No."
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
        return processor.apply_chat_template(messages, add_generation_prompt=True)
    template = _default_verify_template(model_family)
    return template.format(t=task, y=answer)


@torch.no_grad()
def sequence_logprob(
    model,
    processor,
    prompt: str,
    answer: str,
    image: Optional[Image.Image],
    device: str,
    answer_prefix: str = " ",
    no_truncation: bool = True,
    max_length: int = 0,
):
    """Sum next-token log probabilities over the answer continuation, or return None if no tokens are scored."""
    inputs_prompt = _encode(processor, prompt, image, no_truncation, max_length=max_length)
    prompt_len = int(inputs_prompt["input_ids"].shape[1])
    full_text = prompt + str(answer_prefix) + str(answer)
    inputs_full = _encode(processor, full_text, image, no_truncation, max_length=max_length)

    input_ids = inputs_full["input_ids"]
    if prompt_len >= int(input_ids.shape[1]):
        return None

    labels = input_ids.clone()
    labels[:, :prompt_len] = -100
    inputs_full["labels"] = labels
    inputs_full = _to_device(inputs_full, device)
    outputs = model(**inputs_full)
    logits = outputs.logits[:, :-1, :]
    labels = inputs_full["labels"][:, 1:]
    mask = labels != -100
    if int(mask.sum().item()) == 0:
        return None

    safe_labels = labels.clone()
    safe_labels[~mask] = 0
    token_logprobs = F.log_softmax(logits, dim=-1).gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
    return float((token_logprobs * mask).sum(dim=-1).item())


@torch.no_grad()
def verbalizer_logodds(
    model,
    processor,
    prompt: str,
    image: Optional[Image.Image],
    device: str,
    verbalizer_pairs: Sequence[Tuple[str, str]] = (("yes", "no"),),
    answer_prefix: str = " ",
    no_truncation: bool = True,
    max_length: int = 0,
):
    """Average positive-minus-negative sequence log probabilities over scorable verbalizer pairs."""
    values: List[float] = []
    for positive, negative in verbalizer_pairs:
        logp_pos = sequence_logprob(
            model=model,
            processor=processor,
            prompt=prompt,
            answer=positive,
            image=image,
            device=device,
            answer_prefix=answer_prefix,
            no_truncation=no_truncation,
            max_length=max_length,
        )
        logp_neg = sequence_logprob(
            model=model,
            processor=processor,
            prompt=prompt,
            answer=negative,
            image=image,
            device=device,
            answer_prefix=answer_prefix,
            no_truncation=no_truncation,
            max_length=max_length,
        )
        if logp_pos is not None and logp_neg is not None:
            values.append(float(logp_pos - logp_neg))
    if not values:
        return None
    return sum(values) / len(values)


@torch.no_grad()
def extract_prompt_feat(
    model,
    processor,
    prompt: str,
    image: Optional[Image.Image],
    device: str,
    no_truncation: bool = True,
    max_length: int = 0,
):
    """Pool the final prompt hidden states into a detached CPU feature vector."""
    inputs = _encode(processor, prompt, image, no_truncation, max_length=max_length)
    inputs = _to_device(inputs, device)
    outputs = model(**inputs, output_hidden_states=True, return_dict=True)
    if getattr(outputs, "hidden_states", None) is not None:
        hidden = outputs.hidden_states[-1]
    elif getattr(outputs, "decoder_hidden_states", None) is not None:
        hidden = outputs.decoder_hidden_states[-1]
    elif getattr(outputs, "last_hidden_state", None) is not None:
        hidden = outputs.last_hidden_state
    else:
        raise RuntimeError("Model outputs do not expose hidden states for prompt features.")

    attn = inputs.get("attention_mask")
    if attn is None:
        attn = torch.ones(hidden.shape[:2], dtype=torch.long, device=hidden.device)
    return _mean_last_tail(hidden.squeeze(0), attn.squeeze(0)).detach().cpu()


def _mean_last_tail(hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Concatenate the valid tokens' mean, final state, last-eight mean, and last-32 mean."""
    valid = attention_mask.to(dtype=torch.bool)
    valid_hidden = hidden[valid] if valid.numel() == hidden.size(0) else hidden
    if valid_hidden.numel() == 0:
        valid_hidden = hidden
    mean_feat = valid_hidden.mean(dim=0)
    last_feat = valid_hidden[-1]
    tail8_feat = valid_hidden[-min(8, valid_hidden.size(0)) :].mean(dim=0)
    tail32_feat = valid_hidden[-min(32, valid_hidden.size(0)) :].mean(dim=0)
    return torch.cat([mean_feat, last_feat, tail8_feat, tail32_feat], dim=0)


@torch.no_grad()
def generate_answer(
    model,
    processor,
    prompt: str,
    image: Optional[Image.Image],
    device: str,
    max_new_tokens: int = 32,
    no_truncation: bool = True,
    max_length: int = 0,
):
    """Generate a response and decode the answer tokens to text."""
    inputs = _encode(processor, prompt, image, no_truncation, max_length=max_length)
    inputs = _to_device(inputs, device)
    input_ids = inputs.get("input_ids")
    prompt_len = int(input_ids.shape[1]) if input_ids is not None else 0

    gen_kwargs = {
        "max_new_tokens": int(max_new_tokens),
        "do_sample": False,
        "num_beams": 1,
    }
    tokenizer = getattr(processor, "tokenizer", processor)
    if getattr(tokenizer, "pad_token_id", None) is not None:
        gen_kwargs["pad_token_id"] = tokenizer.pad_token_id
    if getattr(tokenizer, "eos_token_id", None) is not None:
        gen_kwargs["eos_token_id"] = tokenizer.eos_token_id

    gen_ids = model.generate(**inputs, **gen_kwargs)
    if gen_ids is None or len(gen_ids) == 0:
        return ""
    gen_ids = gen_ids[0]
    if prompt_len > 0 and int(gen_ids.shape[0]) > prompt_len:
        gen_ids = gen_ids[prompt_len:]
    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


def _encode(processor, text: str, image: Optional[Image.Image], no_truncation: bool, max_length: int = 0):
    """Encode prompt text and an optional image with the configured truncation policy."""
    kwargs = dict(text=text, images=image, return_tensors="pt", truncation=not bool(no_truncation))
    if not bool(no_truncation) and int(max_length or 0) > 0:
        kwargs["max_length"] = int(max_length)
    try:
        return processor(**kwargs)
    except ValueError as exc:
        if "Mismatch in `image` token count" in str(exc):
            kwargs["truncation"] = False
            return processor(**kwargs)
        raise


def _to_device(batch: Dict, device: str):
    """Move tensor values in the processor batch to the inference device in place."""
    for key, value in batch.items():
        if torch.is_tensor(value):
            batch[key] = value.to(device)
    return batch


def _build_chat_prompt(processor, task: str, with_image: bool) -> str:
    """Apply the processor's chat template to a user task with an optional image placeholder."""
    if with_image:
        content = [{"type": "image"}, {"type": "text", "text": task}]
    else:
        content = [{"type": "text", "text": task}]
    messages = [{"role": "user", "content": content}]
    return processor.apply_chat_template(messages, add_generation_prompt=True)


def _default_prompt_templates(model_family: str) -> Tuple[str, str]:
    """Return fallback image-conditioned and text-only templates for the model family."""
    if model_family == "llava":
        return "USER: <image>\n{t}\nASSISTANT:", "USER: {t}\nASSISTANT:"
    if model_family in {"qwen_vl", "internvl"}:
        return "{t}", "{t}"
    return "Question: {t}\nAnswer:", "Question: {t}\nAnswer:"


def _default_verify_template(model_family: str) -> str:
    """Return the model-family fallback for asking whether a proposed answer is correct."""
    if model_family == "llava":
        return (
            "USER: <image>\n"
            "Question: {t}\n"
            "Proposed answer: {y}\n"
            "Is this answer correct? Answer Yes or No.\n"
            "ASSISTANT:"
        )
    if model_family in {"qwen_vl", "internvl"}:
        return "Question: {t}\nProposed answer: {y}\nIs this answer correct? Answer Yes or No."
    return "Question: {t}\nProposed answer: {y}\nIs this answer correct? Answer Yes or No.\nAnswer:"


def _load_processor(auto_processor_cls, model_name: str, trust_remote_code: bool, local_files_only: bool):
    """Try the supported remote-code settings and return the processor and successful flag."""
    errors: List[str] = []
    trust_flags = [trust_remote_code]
    if not trust_remote_code:
        trust_flags.append(True)
    for trust_flag in trust_flags:
        try:
            return (
                auto_processor_cls.from_pretrained(
                    model_name,
                    trust_remote_code=trust_flag,
                    local_files_only=bool(local_files_only),
                ),
                trust_flag,
            )
        except Exception as exc:
            errors.append(f"trust_remote_code={trust_flag}: {type(exc).__name__}: {exc}")
    raise RuntimeError(f"Failed to load processor for {model_name}.\n" + "\n".join(errors))


def _loader_candidates() -> List[type]:
    """List available Transformers auto-model classes in the order attempted for loading."""
    import transformers

    names = [
        "AutoModelForVision2Seq",
        "AutoModelForImageTextToText",
        "AutoModelForCausalLM",
        "AutoModel",
    ]
    out: List[type] = []
    seen = set()
    for name in names:
        cls = getattr(transformers, name, None)
        if cls is not None and cls not in seen:
            out.append(cls)
            seen.add(cls)
    return out


def _needs_trust_remote_code(model_name: str) -> bool:
    """Check whether the model name matches a family loaded with custom model code."""
    lowered = str(model_name).lower()
    return any(keyword in lowered for keyword in _REMOTE_CODE_KEYWORDS)
