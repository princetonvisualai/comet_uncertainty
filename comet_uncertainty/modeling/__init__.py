"""Export the CoMet head, prediction helpers, and uncertainty target construction.

CoMet: Context and Multiplicity Decomposition for Multimodal Uncertainty Estimation

Copyright (c) 2026-present Sanghyuk Chun
SPDX-License-Identifier: MIT
"""

from .heads import CoMetHead, forward_predictions
from .targets import CoMetTargets, compute_comet_targets

__all__ = [
    "CoMetHead",
    "CoMetTargets",
    "compute_comet_targets",
    "forward_predictions",
]
