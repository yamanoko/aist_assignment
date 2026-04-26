"""Stage 3: per-frame inpainting + mp4 re-encoding.

For every (episode, prompt, camera) triple where Stage 2 produced masks (i.e.
not in ``skipped.jsonl``):

  1. Decode the source video into frames.
  2. Load the per-frame masks produced by Stage 2.
   3. Erode each mask by ``inpaint.erode_px`` (so we never paint outside the
      object boundary even if SAM2 over-segmented by a pixel).
  4. For each frame, call :class:`Inpainter.inpaint` with a stable per-(episode,
     prompt) seed so re-runs are reproducible and frames inside one video share
     a generator state (helps with frame-to-frame consistency at the same
     prompt).
  5. Re-encode the edited frames as ``work/inpainted_videos/<ep>/<prompt>/<cam>.mp4``
     at the original fps.

The :class:`Inpainter` is injected and assumed to already be inside its
``with`` block — see :meth:`Orchestrator.run_inpaint`.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm.auto import tqdm

from ..config import AppConfig
from ..dataset.lerobot_v2 import LeRobotV2Reader
from ..dataset.video_io import read_all_frames, read_video_meta, write_video_frames
from ..inpainting.base import Inpainter
from ..inpainting.mask_ops import erode_mask
from ..prompts.base import Prompt
from ..utils.paths import ensure_dir
from ..utils.seed import derive_episode_seed
from . import stage_masks
from .stage_prompts import load_prompts

logger = logging.getLogger(__name__)

INPAINTED_SUBDIR = "inpainted_videos"
INPAINT_META_FILENAME = "_meta.json"


@dataclass(frozen=True, slots=True)
class InpaintJob:
    episode_index: int
    camera: str
    prompt_id: int


@dataclass(frozen=True, slots=True)
class InpaintJobResult:
    episode_index: int
    camera: str
    prompt_id: int
    status: str  # "ok" | "skipped"
    reason: str | None
    n_frames: int


# ----- Path helpers ------------------------------------------------------- #


def inpainted_root(cfg: AppConfig) -> Path:
    return cfg.work_dir / INPAINTED_SUBDIR


def video_destination(cfg: AppConfig, episode_index: int, prompt_id: int, camera: str) -> Path:
    return (
        inpainted_root(cfg)
        / f"episode_{episode_index:06d}"
        / f"prompt_{prompt_id:03d}"
        / f"{camera}.mp4"
    )


def meta_destination(cfg: AppConfig, episode_index: int, prompt_id: int, camera: str) -> Path:
    return video_destination(cfg, episode_index, prompt_id, camera).with_suffix(".json")


# ----- Mask loading ------------------------------------------------------ #


def _load_masks_for(cfg: AppConfig, episode_index: int, camera: str) -> np.ndarray | None:
    d = stage_masks.episode_camera_dir(cfg, episode_index, camera)
    pngs = sorted(d.glob("frame_*.png"))
    if not pngs:
        return None
    masks = []
    for p in pngs:
        arr = np.asarray(Image.open(p))
        masks.append(arr > 127)
    return np.stack(masks, axis=0)


# ----- Per-job processing ------------------------------------------------- #


def _process_job(
    cfg: AppConfig,
    reader: LeRobotV2Reader,
    inpainter: Inpainter,
    prompt: Prompt,
    job: InpaintJob,
) -> InpaintJobResult:
    video_path = reader.video_path(job.episode_index, job.camera)
    frames = read_all_frames(video_path)
    if not frames:
        return InpaintJobResult(
            job.episode_index, job.camera, job.prompt_id, "skipped", "no_frames", 0
        )

    masks = _load_masks_for(cfg, job.episode_index, job.camera)
    if masks is None:
        return InpaintJobResult(
            job.episode_index, job.camera, job.prompt_id, "skipped", "no_masks_found", len(frames)
        )
    if masks.shape[0] != len(frames):
        return InpaintJobResult(
            job.episode_index,
            job.camera,
            job.prompt_id,
            "skipped",
            f"mask_count_mismatch:{masks.shape[0]}!={len(frames)}",
            len(frames),
        )

    erode_px = cfg.inpaint.erode_px
    seed = derive_episode_seed(cfg.seed, job.episode_index, job.prompt_id)

    edited_frames: list[np.ndarray] = []
    frame_iter = tqdm(
        zip(frames, masks, strict=True),
        total=len(frames),
        desc=f"ep{job.episode_index:06d}/p{job.prompt_id:03d}/{job.camera}",
        unit="frame",
        leave=False,
    )
    for frame, raw_mask in frame_iter:
        eroded = erode_mask(raw_mask, erode_px)
        if not eroded.any():
            # Nothing to inpaint on this frame — keep the source pixels.
            edited_frames.append(frame)
            continue
        out = inpainter.inpaint(
            frame_rgb=frame,
            mask=eroded,
            prompt=prompt.positive,
            negative_prompt=prompt.negative,
            seed=seed,
            num_inference_steps=cfg.inpaint.num_inference_steps,
            guidance_scale=cfg.inpaint.guidance_scale,
            resolution=cfg.inpaint.resolution,
        )
        edited_frames.append(out)

    src_meta = read_video_meta(video_path)
    out_path = video_destination(cfg, job.episode_index, job.prompt_id, job.camera)
    ensure_dir(out_path.parent)
    write_video_frames(
        out_path,
        edited_frames,
        fps=src_meta.fps,
        macro_block_size=1,
    )
    meta_destination(cfg, job.episode_index, job.prompt_id, job.camera).write_text(
        json.dumps(
            {
                "episode_index": job.episode_index,
                "prompt_id": job.prompt_id,
                "camera": job.camera,
                "n_frames": len(edited_frames),
                "fps": src_meta.fps,
                "seed": seed,
                "prompt_label": prompt.label,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return InpaintJobResult(
        job.episode_index, job.camera, job.prompt_id, "ok", None, len(edited_frames)
    )


# ----- Public entry ------------------------------------------------------ #


def plan_jobs(reader: LeRobotV2Reader, cfg: AppConfig, prompts: list[Prompt]) -> list[InpaintJob]:
    """Build (episode x prompt x camera) jobs, excluding Stage 2 skips."""
    cameras = cfg.range.cameras or reader.cameras
    skipped = stage_masks.load_skipped(cfg)
    jobs: list[InpaintJob] = []
    eps = list(reader.episodes())
    if cfg.range.max_episodes is not None:
        eps = eps[: cfg.range.max_episodes]
    for ep in eps:
        for cam in cameras:
            if (ep.episode_index, cam) in skipped:
                continue
            for prompt in prompts:
                jobs.append(
                    InpaintJob(
                        episode_index=ep.episode_index, camera=cam, prompt_id=prompt.prompt_id
                    )
                )
    return jobs


def run(
    cfg: AppConfig,
    inpainter: Inpainter,
    *,
    prompts: list[Prompt] | None = None,
    force: bool = False,
) -> list[InpaintJobResult]:
    """Inpaint every planned (episode, prompt, camera). Caller owns the inpainter ``with``."""
    reader = LeRobotV2Reader(cfg.input_dataset_root)
    if prompts is None:
        prompts = load_prompts(cfg)
    by_id = {p.prompt_id: p for p in prompts}

    jobs = plan_jobs(reader, cfg, prompts)
    results: list[InpaintJobResult] = []

    for job in tqdm(jobs, desc="stage_inpaint jobs", unit="job"):
        out_path = video_destination(cfg, job.episode_index, job.prompt_id, job.camera)
        if out_path.is_file() and not force:
            results.append(
                InpaintJobResult(job.episode_index, job.camera, job.prompt_id, "ok", "cached", -1)
            )
            continue

        prompt = by_id.get(job.prompt_id)
        if prompt is None:
            results.append(
                InpaintJobResult(
                    job.episode_index,
                    job.camera,
                    job.prompt_id,
                    "skipped",
                    "prompt_id_not_in_prompts_json",
                    0,
                )
            )
            continue

        result = _process_job(cfg, reader, inpainter, prompt, job)
        results.append(result)
        if result.status == "skipped":
            logger.warning(
                "stage_inpaint_skipped",
                extra={
                    "episode": result.episode_index,
                    "camera": result.camera,
                    "prompt_id": result.prompt_id,
                    "reason": result.reason,
                },
            )
        else:
            logger.info(
                "stage_inpaint_done",
                extra={
                    "episode": result.episode_index,
                    "camera": result.camera,
                    "prompt_id": result.prompt_id,
                    "n_frames": result.n_frames,
                },
            )
    return results
