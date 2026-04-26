"""Deterministic seeding helpers.

Used to make augmentation runs reproducible. We seed Python `random`, NumPy,
and (if available) torch. The torch import is optional so the bulk of the
codebase remains importable on machines without torch installed.
"""

from __future__ import annotations

import os
import random


def set_global_seed(seed: int) -> None:
    """Seed Python, NumPy, and torch (if installed) with *seed*."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def derive_episode_seed(base_seed: int, episode_index: int, prompt_id: int) -> int:
    """Stable per-(episode, prompt) seed.

    Keeps generations reproducible while ensuring each (episode, prompt) pair
    gets a distinct seed. The arithmetic stays in int64 range for typical
    dataset sizes.
    """
    return int(base_seed) * 1_000_003 + int(episode_index) * 1_000 + int(prompt_id)
