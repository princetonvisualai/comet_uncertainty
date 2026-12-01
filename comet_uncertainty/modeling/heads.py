"""Predict context and multiplicity uncertainty from cached prompt features.

CoMet: Context and Multiplicity Decomposition for Multimodal Uncertainty Estimation

Copyright (c) 2026-present Sanghyuk Chun
SPDX-License-Identifier: MIT
"""

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def pick_transformer_nhead(hidden_dim: int) -> int:
    """Choose the first supported attention head count that divides the hidden width."""
    for nhead in (8, 6, 4, 3, 2, 1):
        if int(hidden_dim) % nhead == 0:
            return nhead
    return 1


class AttentionPool(nn.Module):
    def __init__(self, hidden_dim: int):
        """Construct the linear scorer used to weight tokens during pooling."""
        super().__init__()
        self.score = nn.Linear(hidden_dim, 1)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """Return a learned weighted sum of the token vectors for each example."""
        weights = torch.softmax(self.score(tokens).squeeze(-1), dim=1)
        return torch.sum(tokens * weights.unsqueeze(-1), dim=1)


def split_rich_feature_slots(feat: torch.Tensor, num_slots: int = 4) -> torch.Tensor:
    """Reshape a batch of concatenated prompt features into equally sized slots."""
    if feat.dim() != 2:
        raise ValueError(f"Expected [batch, dim] features, got shape={tuple(feat.shape)}")
    if feat.size(-1) % int(num_slots) != 0:
        raise ValueError(
            f"mean_last_tail features must be divisible into {int(num_slots)} slots; "
            f"got dim={feat.size(-1)}"
        )
    return torch.stack(torch.chunk(feat, int(num_slots), dim=-1), dim=1)


class CoMetHead(nn.Module):
    """Transformer head for cached `[mean, last, tail8, tail32]` prompt features."""

    def __init__(self, input_dim: int, hidden_dim: int, depth: int, dropout: float, use_layernorm: bool):
        """Build separate transformer encoders for task-only and image-conditioned feature slots."""
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_feature_slots = 4
        if self.input_dim % self.num_feature_slots != 0:
            raise ValueError(
                "CoMetHead requires input_dim divisible by "
                f"{self.num_feature_slots}, got {self.input_dim}"
            )

        self.slot_dim = self.input_dim // self.num_feature_slots
        depth = max(1, int(depth))
        dropout = float(max(0.0, dropout))
        self.slot_norm = nn.LayerNorm(self.slot_dim) if use_layernorm else nn.Identity()

        self.task_slot_proj = nn.Linear(self.slot_dim, hidden_dim)
        self.task_slot_embed = nn.Parameter(torch.zeros(1, self.num_feature_slots, hidden_dim))
        task_enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=pick_transformer_nhead(hidden_dim),
            dim_feedforward=4 * hidden_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.task_encoder = nn.TransformerEncoder(task_enc_layer, num_layers=depth)
        self.task_norm = nn.LayerNorm(hidden_dim)
        self.task_pool = AttentionPool(hidden_dim)
        self.task_u_head = nn.Linear(hidden_dim, 1)

        self.xt_slot_proj = nn.Linear(self.slot_dim, hidden_dim)
        self.t_slot_proj = nn.Linear(self.slot_dim, hidden_dim)
        self.diff_slot_proj = nn.Linear(self.slot_dim, hidden_dim)
        self.prod_slot_proj = nn.Linear(self.slot_dim, hidden_dim)
        self.content_role_embed = nn.Parameter(torch.zeros(1, 4, 1, hidden_dim))
        self.content_slot_embed = nn.Parameter(torch.zeros(1, 1, self.num_feature_slots, hidden_dim))
        content_enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=pick_transformer_nhead(hidden_dim),
            dim_feedforward=4 * hidden_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.content_encoder = nn.TransformerEncoder(content_enc_layer, num_layers=depth)
        self.content_norm = nn.LayerNorm(hidden_dim)
        self.z1_pool = AttentionPool(hidden_dim)
        self.delta_pool = AttentionPool(hidden_dim)
        self.log_z1_head = nn.Linear(hidden_dim, 1)
        self.delta_head = nn.Linear(hidden_dim, 1)

        nn.init.normal_(self.task_slot_embed, std=0.02)
        nn.init.normal_(self.content_role_embed, std=0.02)
        nn.init.normal_(self.content_slot_embed, std=0.02)

    def forward(self, feat_xt: torch.Tensor, feat_t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode paired feature batches and return two raw moment parameters per row plus task uncertainty."""
        if feat_xt.shape != feat_t.shape:
            raise ValueError(f"Feature shape mismatch: feat_xt={tuple(feat_xt.shape)} feat_t={tuple(feat_t.shape)}")

        xt_slots = self.slot_norm(split_rich_feature_slots(feat_xt, self.num_feature_slots))
        t_slots = self.slot_norm(split_rich_feature_slots(feat_t, self.num_feature_slots))

        task_tokens = self.task_slot_proj(t_slots) + self.task_slot_embed
        task_h = self.task_encoder(task_tokens)
        task_h = self.task_norm(task_h)
        task_u = self.task_u_head(self.task_pool(task_h))

        role_tokens = torch.stack(
            [
                self.xt_slot_proj(xt_slots),
                self.t_slot_proj(t_slots),
                self.diff_slot_proj(xt_slots - t_slots),
                self.prod_slot_proj(xt_slots * t_slots),
            ],
            dim=1,
        )
        role_tokens = role_tokens + self.content_role_embed + self.content_slot_embed
        content_tokens = role_tokens.flatten(1, 2)
        content_h = self.content_encoder(content_tokens)
        content_h = self.content_norm(content_h)
        raw_log_z1 = self.log_z1_head(self.z1_pool(content_h))
        raw_delta = self.delta_head(self.delta_pool(content_h))
        return torch.cat([raw_log_z1, raw_delta], dim=-1), task_u


def decode_log_z12_delta(raw_pred: torch.Tensor):
    """Decode two raw head outputs into constrained match moments.

    The first column gives log Z1 through negative softplus. The second gives a nonnegative gap,
    delta = log Z1 - log Z2. Return log Z1, delta, log Z2, Z1, and Z2 in that order.
    """
    log_z1 = -F.softplus(raw_pred[:, :1])
    delta = F.softplus(raw_pred[:, 1:])
    log_z2 = log_z1 - delta
    z1 = torch.exp(log_z1)
    z2 = torch.exp(log_z2)
    return log_z1, delta, log_z2, z1, z2


def forward_predictions(
    head: nn.Module,
    feat_xt: torch.Tensor,
    feat_t: torch.Tensor,
    task_uncertainty_weight: float,
    multiplicity_uncertainty_weight: float = 1.0,
) -> Dict[str, torch.Tensor]:
    """Predict the match moments and uncertainty components for paired feature batches.

    feat_xt contains image-conditioned features and feat_t contains the corresponding text-only
    features. The result includes u_t for task uncertainty, u_xt for multiplicity, and u for
    their weighted sum.
    """
    raw, u_t = head(feat_xt, feat_t)
    log_z1, delta, log_z2, z1, z2 = decode_log_z12_delta(raw)
    u_xt = log_z1 + delta
    return {
        "z1": z1,
        "z2": z2,
        "log_z1": log_z1,
        "log_z2": log_z2,
        "delta": delta,
        "u_xt": u_xt,
        "u_t": u_t,
        "u": combine_uncertainty_components(
            task_u=u_t,
            u_from_z=u_xt,
            task_uncertainty_weight=task_uncertainty_weight,
            multiplicity_uncertainty_weight=multiplicity_uncertainty_weight,
        ),
    }


def combine_uncertainty_components(
    task_u: torch.Tensor,
    u_from_z: torch.Tensor,
    task_uncertainty_weight: float,
    multiplicity_uncertainty_weight: float = 1.0,
) -> torch.Tensor:
    """Sum task and multiplicity uncertainties using their respective experiment weights."""
    return (
        float(task_uncertainty_weight) * task_u
        + float(multiplicity_uncertainty_weight) * u_from_z
    )
