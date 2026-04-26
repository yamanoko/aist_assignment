"""Mask post-processing helpers (kept tiny so they can run on CPU)."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_erosion


def erode_mask(mask: np.ndarray, erode_px: int) -> np.ndarray:
    """Shrink the mask inward by *erode_px* pixels.

    Stage 3 calls this just before passing the mask to the diffusion pipeline.
    The point is to make sure inpainting never paints *outside* the actual
    object boundary — even if SAM2 over-segments by a pixel or two, the eroded
    mask stays comfortably inside the object so the surrounding scene is
    untouched.

    A non-positive *erode_px* is a no-op. The returned array is always boolean.
    """
    bool_mask = mask.astype(bool, copy=False)
    if erode_px <= 0:
        return bool_mask
    return binary_erosion(bool_mask, iterations=erode_px).astype(bool)
