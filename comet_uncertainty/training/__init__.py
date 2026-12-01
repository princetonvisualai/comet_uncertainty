"""Expose the typed training configuration and flat-config loader.

CoMet: Context and Multiplicity Decomposition for Multimodal Uncertainty Estimation

Copyright (c) 2026-present Sanghyuk Chun
SPDX-License-Identifier: MIT
"""

from .config import TrainConfig, load_train_config

__all__ = ["TrainConfig", "load_train_config"]
