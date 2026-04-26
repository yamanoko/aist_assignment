"""SAM2 video mask tracker.

We seed the segmenter with a single bbox on frame 0 (provided by GroundingDINO)
and let SAM2's video predictor propagate the mask across all frames.

Implementation notes:

* SAM2's video predictor expects frames materialized as image files in a
  directory. We dump the input frames into a temporary directory of PNGs,
  feed that directory to ``predictor.init_state``, then clean it up.
* The output mask is normalized to ``(T, H, W)`` boolean. Empty masks are
  preserved as ``False`` planes — the caller decides whether to skip the
  episode based on the empty-frame ratio.
* Heavy imports (``sam2``, ``torch``) live inside ``__enter__`` so this module
  can be imported without those dependencies.
"""

from __future__ import annotations

import gc
import logging
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image

from .base import Bbox

if TYPE_CHECKING:
    import torch


logger = logging.getLogger(__name__)


class SAM2VideoTracker:
    """Wrap ``sam2.build_sam2_video_predictor`` with a frame-list-friendly API."""

    def __init__(
        self,
        ckpt_path: Path,
        config_name: str,
        device: str | None = None,
    ) -> None:
        self.ckpt_path = Path(ckpt_path)
        self.config_name = config_name
        self._device = device
        self._predictor: Any | None = None
        self._torch: torch | None = None

    # ---- Lifecycle ---------------------------------------------------- #

    def __enter__(self) -> SAM2VideoTracker:
        if not self.ckpt_path.is_file():
            raise FileNotFoundError(
                f"SAM2 checkpoint not found at: {self.ckpt_path}. "
                "Run scripts/download_models.py to fetch it."
            )

        import torch
        from sam2.build_sam import build_sam2_video_predictor

        self._torch = torch
        if self._device is None:
            self._device = "cuda" if torch.cuda.is_available() else "cpu"

        logger.info(
            "loading_sam2",
            extra={
                "ckpt": str(self.ckpt_path),
                "config": self.config_name,
                "device": self._device,
            },
        )
        self._predictor = build_sam2_video_predictor(
            self.config_name, str(self.ckpt_path), device=self._device
        )
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self._predictor = None
        gc.collect()
        if self._torch is not None and self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()

    # ---- Tracking ----------------------------------------------------- #

    def track(self, frames: Sequence[np.ndarray], init_bbox: Bbox) -> np.ndarray:
        """Return ``(T, H, W)`` boolean masks for *frames* seeded by *init_bbox*."""
        if self._predictor is None or self._torch is None:
            raise RuntimeError("SAM2VideoTracker must be used as a context manager")
        if not frames:
            raise ValueError("frames must contain at least one frame")

        H, W = frames[0].shape[:2]
        T = len(frames)

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            for i, fr in enumerate(frames):
                Image.fromarray(fr).save(tmp / f"{i:06d}.jpg")

            state = self._predictor.init_state(video_path=str(tmp))

            x1, y1, x2, y2 = init_bbox
            box = np.array([x1, y1, x2, y2], dtype=np.float32)
            self._predictor.add_new_points_or_box(
                inference_state=state,
                frame_idx=0,
                obj_id=1,
                box=box,
            )

            masks = np.zeros((T, H, W), dtype=bool)
            with self._torch.inference_mode():
                for frame_idx, _obj_ids, mask_logits in self._predictor.propagate_in_video(state):
                    # mask_logits: (num_objs, 1, H, W) tensor of logits
                    m = (mask_logits[0, 0] > 0.0).cpu().numpy().astype(bool)
                    if m.shape != (H, W):
                        # Defensive resize; SAM2 typically returns already-correct shapes.
                        from PIL import Image as _Image

                        pil = _Image.fromarray(m.astype(np.uint8) * 255).resize(
                            (W, H), _Image.NEAREST
                        )
                        m = np.asarray(pil) > 127
                    if 0 <= frame_idx < T:
                        masks[frame_idx] = m

        return masks
