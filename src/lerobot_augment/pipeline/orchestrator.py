"""Pipeline orchestrator.

Owns the lifecycle of heavy ML resources (LLM, segmentation models, diffusion
pipeline) so each stage can hold its model only while it needs it, and tracks
per-stage completion via ``work/state.json`` so re-runs can short-circuit.

Convention recap (see ``stage_*.py`` docstrings):
* The orchestrator is the only place that wraps a stage's resources in
  ``with`` blocks.
* Stage functions assume their injected detector/tracker/inpainter/generator
  is already entered — production wrappers will raise ``RuntimeError`` on the
  first call if not, so accidental misuse fails loudly.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

from ..config import AppConfig
from ..inpainting.base import Inpainter
from ..prompts.base import PromptGenerator
from ..segmentation.base import BboxDetector, MaskTracker
from . import state

logger = logging.getLogger(__name__)


class Orchestrator:
    def __init__(self, cfg: AppConfig, *, force: bool = False) -> None:
        self.cfg = cfg
        self.force = force

    # ----- Stage gating with state.json --------------------------------- #

    def _gate(self, stage_name: str, work: Callable[[], None]) -> None:
        """Run *work* if the stage isn't already done (or if --force was passed)."""
        st = state.load(self.cfg.work_dir)
        if not self.force and state.is_done(st, stage_name):
            logger.info("stage_skipped_already_done", extra={"stage": stage_name})
            return
        state.mark(self.cfg.work_dir, stage_name, state.StageStatus.RUNNING)
        try:
            work()
        except Exception:
            state.mark(self.cfg.work_dir, stage_name, state.StageStatus.FAILED)
            raise
        state.mark(self.cfg.work_dir, stage_name, state.StageStatus.DONE)

    # ----- Stage 1 ------------------------------------------------------- #

    def _make_prompt_generator(self) -> PromptGenerator:
        from ..prompts.qwen_llamacpp import QwenLlamaCppPromptGenerator

        return QwenLlamaCppPromptGenerator(
            gguf_path=self.cfg.models.qwen.gguf_path,
            n_ctx=self.cfg.models.qwen.n_ctx,
            n_gpu_layers=self.cfg.models.qwen.n_gpu_layers,
        )

    def run_prompts(self, generator: PromptGenerator | None = None) -> None:
        from . import stage_prompts

        def work() -> None:
            gen = generator if generator is not None else self._make_prompt_generator()
            with gen as g:
                stage_prompts.run(self.cfg, g, force=self.force)

        self._gate("prompts", work)

    # ----- Stage 2 ------------------------------------------------------- #

    def _make_bbox_detector(self) -> BboxDetector:
        from ..segmentation.grounding_dino import GroundingDINOWrapper

        return GroundingDINOWrapper(model_id=self.cfg.models.seg.grounding_dino_id)

    def _make_mask_tracker(self) -> MaskTracker:
        from ..segmentation.sam2_tracker import SAM2VideoTracker

        return SAM2VideoTracker(
            ckpt_path=self.cfg.models.seg.sam2_ckpt,
            config_name=self.cfg.models.seg.sam2_config,
        )

    def run_masks(
        self,
        detector: BboxDetector | None = None,
        tracker: MaskTracker | None = None,
    ) -> None:
        from . import stage_masks

        def work() -> None:
            det = detector if detector is not None else self._make_bbox_detector()
            trk = tracker if tracker is not None else self._make_mask_tracker()
            with det as d, trk as t:
                stage_masks.run(self.cfg, d, t, force=self.force)

        self._gate("masks", work)

    # ----- Stage 3 ------------------------------------------------------- #

    def _make_inpainter(self) -> Inpainter:
        from ..inpainting.sd2_inpaint import SDInpainter

        ic = self.cfg.inpaint
        return SDInpainter(
            model_id=ic.model_id,
            num_inference_steps=ic.num_inference_steps,
            guidance_scale=ic.guidance_scale,
            resolution=ic.resolution,
            enable_attention_slicing=ic.enable_attention_slicing,
            enable_vae_slicing=ic.enable_vae_slicing,
            enable_vae_tiling=ic.enable_vae_tiling,
            enable_model_cpu_offload=ic.enable_model_cpu_offload,
            enable_xformers=ic.enable_xformers,
        )

    def run_inpaint(self, inpainter: Inpainter | None = None) -> None:
        from . import stage_inpaint

        def work() -> None:
            ip = inpainter if inpainter is not None else self._make_inpainter()
            with ip as i:
                stage_inpaint.run(self.cfg, i, force=self.force)

        self._gate("inpaint", work)

    # ----- Stage 4 ------------------------------------------------------- #

    def run_assemble(self) -> None:
        from . import stage_assemble

        def work() -> None:
            stage_assemble.run(self.cfg)

        self._gate("assemble", work)

    # ----- All stages ---------------------------------------------------- #

    def run_all(
        self,
        *,
        generator: PromptGenerator | None = None,
        detector: BboxDetector | None = None,
        tracker: MaskTracker | None = None,
        inpainter: Inpainter | None = None,
    ) -> None:
        """Run Stage 1→4. Optional dependency-injected resources let tests pass Fakes."""
        self.run_prompts(generator=generator)
        self.run_masks(detector=detector, tracker=tracker)
        self.run_inpaint(inpainter=inpainter)
        self.run_assemble()
