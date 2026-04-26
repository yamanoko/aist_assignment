"""Reusable fake implementations of the model-backed Protocols.

These let unit tests exercise the pipeline end-to-end on machines with no
GPU, no diffusers, no llama-cpp-python, and no model weights.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from lerobot_augment.prompts.base import Prompt


class FakePromptGenerator:
    """Deterministic Prompts; no LLM involved."""

    def __init__(self, *, fixed_labels: Sequence[str] | None = None) -> None:
        self.calls: list[tuple[str, int, int]] = []
        self._fixed_labels = list(fixed_labels) if fixed_labels else None

    def generate(self, target_object: str, num: int, seed: int) -> list[Prompt]:
        self.calls.append((target_object, num, seed))
        prompts: list[Prompt] = []
        for i in range(num):
            label = self._fixed_labels[i] if self._fixed_labels else f"fake_variant_{i}"
            prompts.append(
                Prompt(
                    prompt_id=i,
                    label=label,
                    positive=f"a {label} replacing the {target_object}",
                    negative="deformed, blurry",
                    source_object=target_object,
                )
            )
        return prompts

    def __enter__(self) -> FakePromptGenerator:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        return None


class FakeBboxDetector:
    """Always returns the centered half-frame box."""

    def __init__(self, *, return_none: bool = False) -> None:
        self.return_none = return_none
        self.calls: list[tuple[tuple[int, int, int], str]] = []

    def detect(
        self, frame_rgb: np.ndarray, text: str, **_: object
    ) -> tuple[float, float, float, float] | None:
        self.calls.append((frame_rgb.shape, text))
        if self.return_none:
            return None
        h, w = frame_rgb.shape[:2]
        return (w * 0.25, h * 0.25, w * 0.75, h * 0.75)

    def __enter__(self) -> FakeBboxDetector:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        return None


class FakeMaskTracker:
    """Returns a (T, H, W) bool mask covering the centered half-frame area."""

    def track(
        self, frames: Sequence[np.ndarray], init_bbox: tuple[float, float, float, float]
    ) -> np.ndarray:
        T = len(frames)
        H, W = frames[0].shape[:2]
        x1, y1, x2, y2 = (int(v) for v in init_bbox)
        mask = np.zeros((T, H, W), dtype=bool)
        mask[:, y1:y2, x1:x2] = True
        return mask

    def __enter__(self) -> FakeMaskTracker:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        return None


class FakeInpainter:
    """Identity inpainter: returns the input frame unchanged inside the mask area.

    This is enough to drive the pipeline end-to-end without diffusers; we still
    validate that the output frame has the right dtype/shape and that masked
    regions get *something* written.
    """

    def inpaint(
        self,
        frame_rgb: np.ndarray,
        mask: np.ndarray,
        prompt: str,
        negative_prompt: str,
        seed: int,
        **_: object,
    ) -> np.ndarray:
        out = frame_rgb.copy()
        if mask.any():
            # Tint the masked area so tests can detect that something happened.
            out[mask] = (out[mask] * 0.5).astype(np.uint8)
        return out

    def __enter__(self) -> FakeInpainter:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        return None
