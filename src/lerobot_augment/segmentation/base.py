"""Public types and Protocols for segmentation.

We hide GroundingDINO and SAM2 behind two Protocols so Stage 2 can be tested
end-to-end with deterministic fakes. The contracts are deliberately tiny:

    BboxDetector.detect(frame_rgb, text) -> Bbox | None
    MaskTracker.track(frames, init_bbox) -> np.ndarray of shape (T, H, W), dtype bool

A Bbox is ``(x1, y1, x2, y2)`` in pixel coordinates of the frame, with the
top-left corner at the origin. Returning None from ``detect`` means "no
matching object on this frame at the requested confidence."
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

# (x1, y1, x2, y2) in pixel coordinates.
Bbox = tuple[float, float, float, float]


class BboxDetector(Protocol):
    def detect(
        self,
        frame_rgb: np.ndarray,
        text: str,
        *,
        box_thr: float = 0.30,
        text_thr: float = 0.25,
    ) -> Bbox | None: ...

    def __enter__(self) -> BboxDetector: ...

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None: ...


class MaskTracker(Protocol):
    def track(
        self, frames: list[np.ndarray] | tuple[np.ndarray, ...], init_bbox: Bbox
    ) -> np.ndarray: ...

    def __enter__(self) -> MaskTracker: ...

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None: ...
