"""Stable Diffusion (SD1.5 / SD2) inpainting wrapper.

The same class drives both ``runwayml/stable-diffusion-inpainting`` (SD1.5,
default for the ``low`` VRAM profile) and ``stabilityai/stable-diffusion-2-
inpainting`` (used by ``mid`` / ``high``). The model id is read from
:class:`InpaintConfig.model_id`.

Memory-saving knobs are all driven from :class:`InpaintConfig`:

* attention slicing
* VAE slicing / tiling
* xformers memory-efficient attention (optional, requires the package)
* model CPU offload (essential for the 6GB ``low`` profile)

If a frame OOMs at runtime we degrade once — turn slicing + CPU offload on
hard, retry — and skip the frame on a second failure (returning the source
frame unchanged) so the pipeline doesn't crash mid-run.
"""

from __future__ import annotations

import gc
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image

if TYPE_CHECKING:
    import torch
    from diffusers import StableDiffusionInpaintPipeline


logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class _RuntimeKnobs:
    num_inference_steps: int
    guidance_scale: float
    resolution: int


class SDInpainter:
    """SD1.5 / SD2 inpainting pipeline with low-VRAM defaults."""

    def __init__(
        self,
        model_id: str,
        *,
        num_inference_steps: int = 30,
        guidance_scale: float = 7.5,
        resolution: int = 512,
        enable_attention_slicing: bool = True,
        enable_vae_slicing: bool = True,
        enable_vae_tiling: bool = False,
        enable_model_cpu_offload: bool = False,
        enable_xformers: bool = False,
        device: str | None = None,
    ) -> None:
        self.model_id = model_id
        self._device = device
        self._defaults = _RuntimeKnobs(num_inference_steps, guidance_scale, resolution)
        self._opts = {
            "attention_slicing": enable_attention_slicing,
            "vae_slicing": enable_vae_slicing,
            "vae_tiling": enable_vae_tiling,
            "cpu_offload": enable_model_cpu_offload,
            "xformers": enable_xformers,
        }
        self._pipe: StableDiffusionInpaintPipeline | None = None
        self._torch: torch | None = None

    # ---- Lifecycle ---------------------------------------------------- #

    def __enter__(self) -> SDInpainter:
        import torch
        from diffusers import StableDiffusionInpaintPipeline

        self._torch = torch
        if self._device is None:
            self._device = "cuda" if torch.cuda.is_available() else "cpu"

        dtype = torch.float16 if self._device == "cuda" else torch.float32
        logger.info(
            "loading_sd_inpainter",
            extra={"model_id": self.model_id, "device": self._device, "dtype": str(dtype)},
        )
        pipe = StableDiffusionInpaintPipeline.from_pretrained(self.model_id, torch_dtype=dtype)
        pipe.set_progress_bar_config(disable=True)
        self._apply_memory_knobs(pipe, force=False)
        self._pipe = pipe
        return self

    def _apply_memory_knobs(self, pipe: Any, *, force: bool) -> None:
        """Apply the configured memory savers; *force* overrides everything to ON.

        ``force=True`` is used by the OOM auto-degrade path.
        """
        opts = dict(self._opts)
        if force:
            opts["attention_slicing"] = True
            opts["vae_slicing"] = True
            opts["cpu_offload"] = True

        if opts["cpu_offload"]:
            try:
                pipe.enable_model_cpu_offload()
            except Exception:
                logger.warning("enable_model_cpu_offload_failed", exc_info=True)
                pipe.to(self._device)
        else:
            pipe.to(self._device)

        if opts["attention_slicing"]:
            try:
                pipe.enable_attention_slicing()
            except Exception:
                logger.warning("enable_attention_slicing_failed", exc_info=True)
        if opts["vae_slicing"]:
            try:
                pipe.enable_vae_slicing()
            except Exception:
                logger.warning("enable_vae_slicing_failed", exc_info=True)
        if opts["vae_tiling"]:
            try:
                pipe.enable_vae_tiling()
            except Exception:
                logger.warning("enable_vae_tiling_failed", exc_info=True)
        if opts["xformers"]:
            try:
                pipe.enable_xformers_memory_efficient_attention()
            except Exception:
                logger.info("xformers_unavailable", exc_info=True)

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self._pipe = None
        gc.collect()
        if self._torch is not None and self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()

    # ---- Inference ---------------------------------------------------- #

    def _run_pipe(
        self,
        image: Image.Image,
        mask: Image.Image,
        prompt: str,
        negative_prompt: str,
        seed: int,
        knobs: _RuntimeKnobs,
    ) -> Image.Image:
        assert self._pipe is not None and self._torch is not None
        gen_device = "cuda" if self._device == "cuda" else "cpu"
        generator = self._torch.Generator(device=gen_device).manual_seed(int(seed))
        result = self._pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            image=image,
            mask_image=mask,
            num_inference_steps=knobs.num_inference_steps,
            guidance_scale=knobs.guidance_scale,
            height=knobs.resolution,
            width=knobs.resolution,
            generator=generator,
        )
        return result.images[0]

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
    ) -> np.ndarray:
        if self._pipe is None or self._torch is None:
            raise RuntimeError("SDInpainter must be used as a context manager")

        knobs = _RuntimeKnobs(
            num_inference_steps=num_inference_steps or self._defaults.num_inference_steps,
            guidance_scale=guidance_scale or self._defaults.guidance_scale,
            resolution=resolution or self._defaults.resolution,
        )

        H, W = frame_rgb.shape[:2]
        image = Image.fromarray(frame_rgb).resize(
            (knobs.resolution, knobs.resolution), Image.BILINEAR
        )
        mask_uint8 = mask.astype(bool).astype(np.uint8) * 255
        mask_pil = Image.fromarray(mask_uint8).resize(
            (knobs.resolution, knobs.resolution), Image.NEAREST
        )

        try:
            edited = self._run_pipe(image, mask_pil, prompt, negative_prompt, seed, knobs)
        except (RuntimeError, MemoryError) as e:  # CUDA OOM surfaces as RuntimeError
            msg = str(e).lower()
            if "out of memory" not in msg and "alloc" not in msg:
                raise
            logger.warning("sd_oom_degrading_and_retrying", extra={"err": str(e)[:200]})
            self._torch.cuda.empty_cache()
            self._apply_memory_knobs(self._pipe, force=True)
            try:
                edited = self._run_pipe(image, mask_pil, prompt, negative_prompt, seed, knobs)
            except (RuntimeError, MemoryError):
                logger.warning("sd_oom_skipping_frame", exc_info=True)
                # Return the source frame unchanged so the video stays continuous.
                return frame_rgb.copy()

        # Resize back to source resolution.
        out_pil = edited.resize((W, H), Image.BILINEAR)
        out = np.asarray(out_pil)
        if out.dtype != np.uint8:
            out = out.astype(np.uint8)
        # Compose: keep original pixels outside the mask, take edited pixels inside.
        bool_mask = mask.astype(bool)
        if bool_mask.shape != (H, W):
            mask_for_compose = (
                np.asarray(
                    Image.fromarray(bool_mask.astype(np.uint8) * 255).resize((W, H), Image.NEAREST)
                )
                > 127
            )
        else:
            mask_for_compose = bool_mask
        composed = frame_rgb.copy()
        composed[mask_for_compose] = out[mask_for_compose]
        return composed
