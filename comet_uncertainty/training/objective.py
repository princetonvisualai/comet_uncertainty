"""Compute the regression objective for CoMet's moment and uncertainty predictions.

CoMet: Context and Multiplicity Decomposition for Multimodal Uncertainty Estimation

Copyright (c) 2026-present Sanghyuk Chun
SPDX-License-Identifier: MIT
"""

from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn.functional as F

from comet_uncertainty.modeling.heads import combine_uncertainty_components


@dataclass
class CoMetBatchTargets:
    z1: torch.Tensor
    z2: torch.Tensor
    task_u: torch.Tensor
    u_from_z: torch.Tensor


@dataclass
class CoMetLosses:
    total: torch.Tensor
    log_z1: torch.Tensor
    delta: torch.Tensor
    u: torch.Tensor
    task_u: torch.Tensor
    u_from_z: torch.Tensor
    target_u: torch.Tensor


def comet_targets_from_batch(batch: Dict[str, torch.Tensor], device: str) -> CoMetBatchTargets:
    """Move the four cached target tensors to the training device as floats."""
    return CoMetBatchTargets(
        z1=batch["z1"].to(device).float(),
        z2=batch["z2"].to(device).float(),
        task_u=batch["u_task"].to(device).float(),
        u_from_z=batch["u_from_z"].to(device).float(),
    )


def compute_comet_loss(
    pred: Dict[str, torch.Tensor],
    targets: CoMetBatchTargets,
    task_uncertainty_weight: float,
    multiplicity_uncertainty_weight: float = 1.0,
) -> CoMetLosses:
    """Return the optimization loss and its diagnostic components.

    The total includes absolute error on weighted uncertainty. A nonzero multiplicity weight
    also enables the log Z1 and log-moment-gap losses.
    """
    target_log_z1, target_delta = comet_target_parameterization(targets.z1, targets.z2)
    target_u = combine_comet_uncertainty_target(
        task_u=targets.task_u,
        u_from_z=targets.u_from_z,
        task_uncertainty_weight=task_uncertainty_weight,
        multiplicity_uncertainty_weight=multiplicity_uncertainty_weight,
    )
    loss_log_z1 = F.l1_loss(pred["log_z1"], target_log_z1)
    loss_delta = F.l1_loss(pred["delta"], target_delta)
    loss_u = F.l1_loss(pred["u"], target_u)
    loss_u_task = F.l1_loss(pred["u_t"], targets.task_u)
    loss_u_from_z = F.l1_loss(pred["u_xt"], targets.u_from_z)
    total = loss_u
    if float(multiplicity_uncertainty_weight) != 0.0:
        total = total + loss_log_z1 + loss_delta
    return CoMetLosses(
        total=total,
        log_z1=loss_log_z1,
        delta=loss_delta,
        u=loss_u,
        task_u=loss_u_task,
        u_from_z=loss_u_from_z,
        target_u=target_u,
    )


def combine_comet_uncertainty_target(
    task_u: torch.Tensor,
    u_from_z: torch.Tensor,
    task_uncertainty_weight: float,
    multiplicity_uncertainty_weight: float = 1.0,
) -> torch.Tensor:
    """Apply the prediction weights to the target task and multiplicity components."""
    return combine_uncertainty_components(
        task_u=task_u,
        u_from_z=u_from_z,
        task_uncertainty_weight=task_uncertainty_weight,
        multiplicity_uncertainty_weight=multiplicity_uncertainty_weight,
    )


def comet_target_parameterization(
    z1: torch.Tensor,
    z2: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert match moments to log Z1 and the log Z1 minus log Z2 gap used by the head."""
    log_z1 = torch.log(z1.clamp_min(1e-8))
    delta = log_z1 - torch.log(z2.clamp_min(1e-8))
    return log_z1, delta
