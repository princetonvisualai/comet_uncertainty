"""Construct CoMet supervision from candidate verifier scores and text-only answer priors.

CoMet: Context and Multiplicity Decomposition for Multimodal Uncertainty Estimation

Copyright (c) 2026-present Sanghyuk Chun
SPDX-License-Identifier: MIT
"""

import logging
from dataclasses import dataclass
from typing import List, Sequence

import torch
import torch.nn.functional as F


@dataclass
class CoMetTargets:
    z1: torch.Tensor
    z2: torch.Tensor
    task_u: torch.Tensor
    u_from_z: torch.Tensor


def compute_comet_targets(
    score_lists: Sequence[Sequence[float]],
    ll_t_lists: Sequence[Sequence[float]],
    beta: float,
    gamma: float,
) -> CoMetTargets:
    """Compute Z1, Z2, task entropy, and multiplicity targets for aligned candidate rows.

    The moments average calibrated match probabilities and their squares uniformly over
    candidates. Task entropy uses the normalized text-only prior logits. Each output has shape
    (number of rows, 1).
    """
    if len(score_lists) != len(ll_t_lists):
        raise ValueError(
            f"CoMet target construction requires aligned score and prior rows; "
            f"got {len(score_lists)} vs {len(ll_t_lists)}"
        )

    z1_targets: List[float] = []
    z2_targets: List[float] = []
    task_u_targets: List[float] = []
    u_from_z_targets: List[float] = []

    for row_idx, (score_row, ll_t_row) in enumerate(zip(score_lists, ll_t_lists)):
        if len(score_row) == 0:
            raise ValueError(f"Empty candidate score row at index {row_idx}")
        if len(score_row) != len(ll_t_row):
            raise ValueError(
                f"CoMet target row {row_idx} has mismatched lengths: "
                f"scores={len(score_row)} ll_t={len(ll_t_row)}"
            )

        scores = torch.tensor(score_row, dtype=torch.float32)
        prior_logits = torch.tensor(ll_t_row, dtype=torch.float32)
        match_prob = torch.sigmoid(float(beta) * scores + float(gamma))

        z1 = torch.mean(match_prob)
        z2 = torch.mean(match_prob * match_prob)
        u_from_z = 2.0 * torch.log(z1.clamp_min(1e-8)) - torch.log(z2.clamp_min(1e-8))

        log_q = F.log_softmax(prior_logits, dim=0)
        task_u = -torch.logsumexp(2.0 * log_q, dim=0)

        z1_targets.append(float(z1.item()))
        z2_targets.append(float(z2.item()))
        task_u_targets.append(float(task_u.item()))
        u_from_z_targets.append(float(u_from_z.item()))

    return CoMetTargets(
        z1=torch.tensor(z1_targets, dtype=torch.float32).unsqueeze(-1),
        z2=torch.tensor(z2_targets, dtype=torch.float32).unsqueeze(-1),
        task_u=torch.tensor(task_u_targets, dtype=torch.float32).unsqueeze(-1),
        u_from_z=torch.tensor(u_from_z_targets, dtype=torch.float32).unsqueeze(-1),
    )


def log_target_summary(targets: CoMetTargets, n_train: int):
    """Log descriptive statistics for the target tensors in the training split."""
    train = slice(0, int(n_train))
    logging.info(
        "[targets] comet_additive=1 "
        "z1_unif(mean=%.6f std=%.6f min=%.6f max=%.6f) "
        "z2_unif(mean=%.6f std=%.6f min=%.6f max=%.6f) "
        "u_task(mean=%.6f std=%.6f min=%.6f max=%.6f) "
        "u_from_z(mean=%.6f std=%.6f min=%.6f max=%.6f)",
        *_stats(targets.z1[train]),
        *_stats(targets.z2[train]),
        *_stats(targets.task_u[train]),
        *_stats(targets.u_from_z[train]),
    )


def _stats(x: torch.Tensor):
    """Return mean, population standard deviation, minimum, and maximum over flattened targets."""
    flat = x.reshape(-1).float()
    return (
        float(flat.mean().item()),
        float(flat.std(unbiased=False).item()) if flat.numel() > 0 else 0.0,
        float(flat.min().item()) if flat.numel() > 0 else 0.0,
        float(flat.max().item()) if flat.numel() > 0 else 0.0,
    )
