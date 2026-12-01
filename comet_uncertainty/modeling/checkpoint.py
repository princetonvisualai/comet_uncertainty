"""Restore a trained CoMet head from checkpoint weights and architecture metadata.

CoMet: Context and Multiplicity Decomposition for Multimodal Uncertainty Estimation

Copyright (c) 2026-present Sanghyuk Chun
SPDX-License-Identifier: MIT
"""

from typing import Dict, Tuple

import torch

from comet_uncertainty.modeling.heads import CoMetHead


def load_comet_head_checkpoint(path: str, device: str) -> Tuple[CoMetHead, Dict]:
    """Rebuild the head on the requested device and return it alongside the checkpoint payload."""
    ckpt = torch_load_cpu(path)
    head_type = str(ckpt.get("head_type", "")).lower()
    if head_type != "comethead":
        raise ValueError(f"Expected CoMetHead checkpoint, got head_type={ckpt.get('head_type')!r}")
    head = CoMetHead(
        input_dim=int(ckpt["input_dim"]),
        hidden_dim=int(ckpt["head_hidden"]),
        depth=int(ckpt.get("head_depth", 1)),
        dropout=float(ckpt.get("head_dropout", 0.0)),
        use_layernorm=bool(ckpt.get("head_layernorm", False)),
    ).to(device).float()
    head.load_state_dict(ckpt["head"])
    return head, ckpt


def torch_load_cpu(path: str):
    """Load a PyTorch artifact with its tensors mapped to CPU."""
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")
