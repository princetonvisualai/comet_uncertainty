"""Build, validate, and merge caches of multimodal training features and verifier scores.

CoMet: Context and Multiplicity Decomposition for Multimodal Uncertainty Estimation

Copyright (c) 2026-present Sanghyuk Chun
SPDX-License-Identifier: MIT
"""

from .io import CachedTrainingData, load_cached_training_data

__all__ = ["CachedTrainingData", "load_cached_training_data"]
