"""Deterministic seeding helpers."""

from __future__ import annotations

import os
import random

import numpy as np


def set_global_seed(seed: int = 42, *, include_torch: bool = False) -> None:
    """Set deterministic seeds for Python, NumPy, and optionally PyTorch CPU."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    if include_torch:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
