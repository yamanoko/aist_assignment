"""Stage 4: build the augmented LeRobot v2 dataset on disk.

Layout:

  1. Materialize ``cfg.output_dataset_root`` as a deep copy of the input dataset
     (data/, videos/, meta/) via :meth:`LeRobotV2Writer.init_from`.
  2. For every (episode, prompt, camera) triple that produced an inpainted mp4
     during Stage 3:
       * allocate a new ``episode_index`` (next available),
       * write the original parquet under that new index, with the
         ``episode_index`` / ``task_index`` columns remapped — robot trajectory
         (state, action, frame_index, timestamp) is byte-identical to the
         source episode (the whole point of GenAug-style augmentation),
       * copy the inpainted mp4 from ``work/inpainted_videos/...`` into the
         dataset's ``videos/chunk-XXX/observation.images.<cam>/`` slot,
       * record an entry in ``episodes.jsonl`` with the augmented task string.
  3. Call :meth:`LeRobotV2Writer.finalize` so ``info.json`` totals are
     recomputed from the in-memory state.

Stage 4 has no GPU dependencies — it's pure file I/O — so the orchestrator
calls it directly without a ``with`` block.
"""

from __future__ import annotations

import logging
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

from ..config import AppConfig
from ..dataset.lerobot_v2 import LeRobotV2Reader, LeRobotV2Writer
from ..dataset.parquet_io import read_episode_table, write_with_remapped_indices
from ..prompts.base import Prompt
from . import stage_inpaint, stage_masks
from .stage_prompts import load_prompts

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class AssembleSummary:
    n_source_episodes: int
    n_augmented_episodes: int
    n_videos_copied: int
    n_skipped: int


def _augmented_task_text(source_task: str, prompt: Prompt) -> str:
    """Compose the task string for an augmented episode.

    Heuristic: replace the first occurrence of the source object phrase in the
    original task with the prompt label (humanized). If it doesn't occur, just
    suffix ``" (augmented: <label>)"``.
    """
    humanized = prompt.label.replace("_", " ")
    if prompt.source_object and prompt.source_object in source_task:
        return source_task.replace(prompt.source_object, humanized, 1)
    return f"{source_task} (augmented: {humanized})"


def _expected_videos_for_episode(
    cfg: AppConfig, episode_index: int, prompt_id: int, cameras: list[str]
) -> dict[str, Path] | None:
    """Return camera→inpainted_mp4 map if all cameras have a video; else None."""
    out: dict[str, Path] = {}
    for cam in cameras:
        p = stage_inpaint.video_destination(cfg, episode_index, prompt_id, cam)
        if not p.is_file():
            return None
        out[cam] = p
    return out


def run(cfg: AppConfig, *, prompts: list[Prompt] | None = None) -> AssembleSummary:
    """Build the augmented dataset under ``cfg.output_dataset_root``."""
    src = LeRobotV2Reader(cfg.input_dataset_root)
    if prompts is None:
        prompts = load_prompts(cfg)

    cameras = cfg.range.cameras or src.cameras
    if not cameras:
        raise RuntimeError(f"No cameras found in dataset {src.root}")

    writer = LeRobotV2Writer(cfg.output_dataset_root)
    writer.init_from(src)
    n_source_episodes = len(list(src.episodes()))

    # Episodes that Stage 2 marked unusable for *any* camera in our scope are
    # not eligible to be augmented at all (the writer would otherwise reference
    # a missing inpainted mp4).
    skipped = stage_masks.load_skipped(cfg)

    n_augmented = 0
    n_videos = 0
    n_skipped = 0

    eps = list(src.episodes())
    if cfg.range.max_episodes is not None:
        eps = eps[: cfg.range.max_episodes]

    for source_ep in eps:
        # If any camera-in-scope is skipped, drop the episode for augmentation.
        camera_skipped_here = any((source_ep.episode_index, c) in skipped for c in cameras)
        if camera_skipped_here:
            n_skipped += 1
            continue

        for prompt in prompts:
            videos = _expected_videos_for_episode(
                cfg, source_ep.episode_index, prompt.prompt_id, cameras
            )
            if videos is None:
                # Stage 3 didn't (yet) produce all cameras for this (ep, prompt). Skip silently.
                logger.warning(
                    "stage_assemble_missing_video",
                    extra={
                        "source_episode": source_ep.episode_index,
                        "prompt_id": prompt.prompt_id,
                    },
                )
                continue

            new_ep_idx = writer.next_episode_index()

            # Augmented task text.
            source_task = source_ep.tasks[0] if source_ep.tasks else cfg.target_object_text
            new_task = _augmented_task_text(source_task, prompt)
            new_task_index = writer.add_or_get_task_index(new_task)

            # Parquet: state/action preserved, indices remapped.
            src_table = read_episode_table(src.parquet_path(source_ep.episode_index))
            dst_parquet = writer.parquet_destination(new_ep_idx)
            write_with_remapped_indices(
                src_table,
                dst_parquet,
                episode_index=new_ep_idx,
                task_index=new_task_index,
            )

            # Videos: copy the inpainted mp4 into each camera slot.
            for cam, src_video in videos.items():
                dst_video = writer.video_destination(new_ep_idx, cam)
                dst_video.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_video, dst_video)
                n_videos += 1

            writer.append_episode_record(
                episode_index=new_ep_idx,
                tasks=[new_task],
                length=source_ep.length,
            )
            n_augmented += 1
            logger.info(
                "stage_assemble_appended",
                extra={
                    "source_episode": source_ep.episode_index,
                    "new_episode": new_ep_idx,
                    "prompt_id": prompt.prompt_id,
                    "task": new_task,
                },
            )

    writer.finalize()
    summary = AssembleSummary(
        n_source_episodes=n_source_episodes,
        n_augmented_episodes=n_augmented,
        n_videos_copied=n_videos,
        n_skipped=n_skipped,
    )
    logger.info("stage_assemble_done", extra=asdict(summary))
    return summary
