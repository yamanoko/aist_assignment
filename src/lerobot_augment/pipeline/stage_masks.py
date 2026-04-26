"""Stage 2: detect target object on frame 0, then track masks across all frames.

For every (episode, camera) pair under the input dataset:

  1. Decode the video into frames.
  2. Run :class:`BboxDetector` on frame 0 with the configured target text.
  3. Run :class:`MaskTracker` over all frames seeded by that bbox.
  4. Persist the per-frame binary masks under ``work/masks/<ep>/<cam>/`` as PNG.

Two failure modes lead to *skipping* the (episode, camera): bbox not detected,
or too high a fraction of empty masks. Skips are recorded to
``work/skipped.jsonl`` so Stage 3/4 can drop them downstream.

The detector and tracker are passed in by the orchestrator so this module can
be unit-tested with Fakes (no GPU, no model weights).
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from ..config import AppConfig
from ..dataset.lerobot_v2 import EpisodeMeta, LeRobotV2Reader
from ..dataset.video_io import read_all_frames
from ..segmentation.base import BboxDetector, MaskTracker
from ..utils.paths import ensure_dir

logger = logging.getLogger(__name__)

MASKS_SUBDIR = "masks"
SKIPPED_FILENAME = "skipped.jsonl"
MASK_META_FILENAME = "_meta.json"


@dataclass(frozen=True, slots=True)
class MaskJob:
    episode_index: int
    camera: str


@dataclass(frozen=True, slots=True)
class MaskJobResult:
    episode_index: int
    camera: str
    status: str  # "ok" | "skipped"
    reason: str | None
    n_frames: int
    n_empty: int


# ----- Path helpers ------------------------------------------------------- #


def masks_root(cfg: AppConfig) -> Path:
    return cfg.work_dir / MASKS_SUBDIR


def episode_camera_dir(cfg: AppConfig, episode_index: int, camera: str) -> Path:
    return masks_root(cfg) / f"episode_{episode_index:06d}" / camera


def mask_frame_path(cfg: AppConfig, episode_index: int, camera: str, frame_idx: int) -> Path:
    return episode_camera_dir(cfg, episode_index, camera) / f"frame_{frame_idx:06d}.png"


def skipped_path(cfg: AppConfig) -> Path:
    return cfg.work_dir / SKIPPED_FILENAME


# ----- Cache + skipped helpers ------------------------------------------- #


def _is_done(cfg: AppConfig, episode_index: int, camera: str) -> bool:
    meta = episode_camera_dir(cfg, episode_index, camera) / MASK_META_FILENAME
    if not meta.is_file():
        return False
    try:
        payload = json.loads(meta.read_text(encoding="utf-8"))
        return payload.get("status") == "ok"
    except (OSError, json.JSONDecodeError):
        return False


def _write_meta(cfg: AppConfig, result: MaskJobResult) -> None:
    out_dir = ensure_dir(episode_camera_dir(cfg, result.episode_index, result.camera))
    payload = {
        "episode_index": result.episode_index,
        "camera": result.camera,
        "status": result.status,
        "reason": result.reason,
        "n_frames": result.n_frames,
        "n_empty": result.n_empty,
    }
    (out_dir / MASK_META_FILENAME).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_skipped(cfg: AppConfig) -> set[tuple[int, str]]:
    """Return the set of (episode_index, camera) pairs already marked skipped."""
    path = skipped_path(cfg)
    if not path.is_file():
        return set()
    out: set[tuple[int, str]] = set()
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
                out.add((int(row["episode_index"]), str(row["camera"])))
            except (json.JSONDecodeError, KeyError, ValueError):
                continue
    return out


def _append_skipped(cfg: AppConfig, episode_index: int, camera: str, reason: str) -> None:
    path = skipped_path(cfg)
    ensure_dir(path.parent)
    row = {"episode_index": episode_index, "camera": camera, "reason": reason}
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False))
        fh.write("\n")


def _save_masks(cfg: AppConfig, episode_index: int, camera: str, masks: np.ndarray) -> None:
    out_dir = ensure_dir(episode_camera_dir(cfg, episode_index, camera))
    for i, m in enumerate(masks):
        path = out_dir / f"frame_{i:06d}.png"
        Image.fromarray((m.astype(np.uint8)) * 255).save(path)


# ----- Per-job processing ------------------------------------------------ #


def _process_job(
    cfg: AppConfig,
    reader: LeRobotV2Reader,
    detector: BboxDetector,
    tracker: MaskTracker,
    job: MaskJob,
) -> MaskJobResult:
    video_path = reader.video_path(job.episode_index, job.camera)
    frames = read_all_frames(video_path)
    if not frames:
        return MaskJobResult(job.episode_index, job.camera, "skipped", "no_frames", 0, 0)

    bbox = detector.detect(
        frames[0],
        cfg.target_object_text,
        box_thr=cfg.models.seg.box_thr,
        text_thr=cfg.models.seg.text_thr,
    )
    if bbox is None:
        return MaskJobResult(
            job.episode_index, job.camera, "skipped", "bbox_not_detected", len(frames), 0
        )

    masks = tracker.track(frames, bbox)
    if masks.shape[0] != len(frames):
        return MaskJobResult(
            job.episode_index, job.camera, "skipped", "mask_count_mismatch", len(frames), 0
        )

    n_empty = int(sum(1 for i in range(masks.shape[0]) if not masks[i].any()))
    empty_ratio = n_empty / max(masks.shape[0], 1)
    if empty_ratio > cfg.models.seg.empty_mask_skip_ratio:
        return MaskJobResult(
            job.episode_index,
            job.camera,
            "skipped",
            f"empty_mask_ratio:{empty_ratio:.2f}",
            len(frames),
            n_empty,
        )

    _save_masks(cfg, job.episode_index, job.camera, masks)
    return MaskJobResult(job.episode_index, job.camera, "ok", None, len(frames), n_empty)


# ----- Public entry ------------------------------------------------------ #


def plan_jobs(reader: LeRobotV2Reader, cfg: AppConfig) -> list[MaskJob]:
    """Build the list of (episode, camera) jobs respecting cfg.range filters."""
    cameras = cfg.range.cameras or reader.cameras
    if not cameras:
        raise RuntimeError(f"No cameras found in dataset {reader.root}")
    jobs: list[MaskJob] = []
    eps: Iterable[EpisodeMeta] = reader.episodes()
    for i, ep in enumerate(eps):
        if cfg.range.max_episodes is not None and i >= cfg.range.max_episodes:
            break
        for cam in cameras:
            jobs.append(MaskJob(episode_index=ep.episode_index, camera=cam))
    return jobs


def run(
    cfg: AppConfig,
    detector: BboxDetector,
    tracker: MaskTracker,
    *,
    force: bool = False,
) -> list[MaskJobResult]:
    """Process every (episode, camera) pair in the configured input dataset.

    The *detector* and *tracker* must already be inside their context
    (``__enter__`` called). The orchestrator is responsible for that — see
    :meth:`Orchestrator.run_masks`. Real wrappers will raise ``RuntimeError``
    on the first call if used without ``with``; Fakes are no-op context
    managers so tests may inject them either way (preferring ``with`` for
    consistency with the production code path).
    """
    reader = LeRobotV2Reader(cfg.input_dataset_root)
    jobs = plan_jobs(reader, cfg)

    already_skipped = load_skipped(cfg) if not force else set()

    results: list[MaskJobResult] = []
    for job in jobs:
        # Skip if already cached from a previous run.
        if not force and _is_done(cfg, job.episode_index, job.camera):
            results.append(MaskJobResult(job.episode_index, job.camera, "ok", "cached", -1, -1))
            continue
        if (job.episode_index, job.camera) in already_skipped:
            results.append(
                MaskJobResult(
                    job.episode_index,
                    job.camera,
                    "skipped",
                    "previously_skipped",
                    -1,
                    -1,
                )
            )
            continue

        result = _process_job(cfg, reader, detector, tracker, job)
        results.append(result)
        if result.status == "skipped":
            _append_skipped(cfg, result.episode_index, result.camera, result.reason or "unknown")
            logger.warning(
                "stage_masks_skipped",
                extra={
                    "episode": result.episode_index,
                    "camera": result.camera,
                    "reason": result.reason,
                },
            )
        else:
            _write_meta(cfg, result)
            logger.info(
                "stage_masks_done",
                extra={
                    "episode": result.episode_index,
                    "camera": result.camera,
                    "n_frames": result.n_frames,
                    "n_empty": result.n_empty,
                },
            )
    return results
