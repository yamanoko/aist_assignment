"""Public types and Protocol for inpainting.

Stage 3 calls :class:`Inpainter.inpaint` once per (frame, mask, prompt). We
hide the diffusion pipeline behind a Protocol so the pipeline tests can run
with a deterministic Fake (no torch, no diffusers, no model weights).
"""

from __future__ import annotations

from typing import Protocol

import numpy as np


class Inpainter(Protocol):
    def inpaint(
        self,
        frame_rgb: np.ndarray,
        mask: np.ndarray,
        prompt: str,
        negative_prompt: str,
        seed: int,
        *,
        num_inference_steps: int | None = None,
        guidance_scale: float | None = None,
        resolution: int | None = None,
    ) -> np.ndarray: ...

    def __enter__(self) -> Inpainter: ...

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None: ...
