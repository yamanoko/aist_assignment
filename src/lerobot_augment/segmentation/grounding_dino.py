"""GroundingDINO text→bbox wrapper using HuggingFace ``transformers``.

We use ``IDEA-Research/grounding-dino-tiny`` by default (smallest variant; ~700MB
weights, fits comfortably in our 6GB VRAM budget alongside SAM2-tiny). The
class is a context manager so the caller can release model weights between
stages.

Heavy imports (``torch``, ``transformers``) are deferred to ``__enter__`` so
that the module can be imported on machines that don't have those installed,
keeping non-Stage-2 tests light.
"""

from __future__ import annotations

import gc
import logging
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image

from .base import Bbox

if TYPE_CHECKING:  # type-only imports, never executed at runtime
    import torch
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor


logger = logging.getLogger(__name__)


class GroundingDINOWrapper:
    """Thin wrapper around HF GroundingDINO with sensible defaults for our use case."""

    def __init__(self, model_id: str, device: str | None = None) -> None:
        self.model_id = model_id
        self._device = device
        self._processor: AutoProcessor | None = None
        self._model: AutoModelForZeroShotObjectDetection | None = None
        self._torch: torch | None = None

    # ---- Lifecycle ---------------------------------------------------- #

    def __enter__(self) -> GroundingDINOWrapper:
        import torch
        from transformers import (
            AutoModelForZeroShotObjectDetection,
            AutoProcessor,
        )

        self._torch = torch
        if self._device is None:
            self._device = "cuda" if torch.cuda.is_available() else "cpu"

        logger.info(
            "loading_grounding_dino", extra={"model_id": self.model_id, "device": self._device}
        )
        self._processor = AutoProcessor.from_pretrained(self.model_id)
        self._model = AutoModelForZeroShotObjectDetection.from_pretrained(self.model_id).to(
            self._device
        )
        self._model.eval()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self._processor = None
        self._model = None
        gc.collect()
        if self._torch is not None and self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()

    # ---- Inference ---------------------------------------------------- #

    def detect(
        self,
        frame_rgb: np.ndarray,
        text: str,
        *,
        box_thr: float = 0.30,
        text_thr: float = 0.25,
    ) -> Bbox | None:
        """Return the highest-scoring bbox for *text* in *frame_rgb*, or None."""
        if self._model is None or self._processor is None or self._torch is None:
            raise RuntimeError("GroundingDINOWrapper must be used as a context manager")

        # GroundingDINO expects the prompt to end with a period.
        if not text.endswith("."):
            text = text + "."

        image = Image.fromarray(frame_rgb)
        inputs = self._processor(images=image, text=text, return_tensors="pt").to(self._device)

        with self._torch.inference_mode():
            outputs = self._model(**inputs)

        # Convert to (x1, y1, x2, y2) in image pixel coordinates.
        target_sizes = self._torch.tensor([image.size[::-1]], device=self._device)
        results = self._processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            box_threshold=box_thr,
            text_threshold=text_thr,
            target_sizes=target_sizes,
        )
        if not results:
            return None
        result = results[0]
        boxes = result["boxes"]
        scores = result["scores"]
        if len(boxes) == 0:
            return None

        # Pick the highest-confidence box.
        best_idx = int(scores.argmax().item())
        x1, y1, x2, y2 = (float(v) for v in boxes[best_idx].tolist())
        return (x1, y1, x2, y2)
