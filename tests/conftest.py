"""Shared test fixtures.

The most important fixture here is :func:`synthetic_dataset`, which materializes
a complete (but tiny) LeRobot v2 dataset in a temporary directory: parquet
episodes, mp4 videos, and meta files. Tests can use it to exercise the full
dataset I/O surface without needing any real model or external download.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from lerobot_augment.dataset.video_io import write_video_frames
from lerobot_augment.utils.paths import chunk_dir, ensure_dir, episode_filename

# Synthesized dataset constants -------------------------------------------- #
# Kept tiny so the fixture builds in milliseconds.
SYNTH_FPS = 10
SYNTH_FRAMES_PER_EPISODE = 5
SYNTH_NUM_EPISODES = 2
SYNTH_HEIGHT = 64
SYNTH_WIDTH = 64
SYNTH_CHUNKS_SIZE = 1000
SYNTH_CAMERAS = ["observation.images.cam_high"]
SYNTH_TASKS = ["pick up the white paper cup"]
SYNTH_STATE_DIM = 4
SYNTH_ACTION_DIM = 4


@dataclass(frozen=True)
class SyntheticDataset:
    root: Path
    num_episodes: int
    frames_per_episode: int
    cameras: list[str]
    fps: int


def _make_episode_table(
    *, episode_index: int, task_index: int, n_frames: int, global_offset: int
) -> pa.Table:
    """One LeRobot-v2-shaped parquet table with deterministic dummy values."""
    rng = np.random.default_rng(seed=episode_index)
    state = rng.standard_normal((n_frames, SYNTH_STATE_DIM)).astype(np.float32)
    action = rng.standard_normal((n_frames, SYNTH_ACTION_DIM)).astype(np.float32)
    return pa.table(
        {
            "episode_index": pa.array([episode_index] * n_frames, type=pa.int64()),
            "frame_index": pa.array(list(range(n_frames)), type=pa.int64()),
            "timestamp": pa.array([i / SYNTH_FPS for i in range(n_frames)], type=pa.float32()),
            "task_index": pa.array([task_index] * n_frames, type=pa.int64()),
            "index": pa.array(
                list(range(global_offset, global_offset + n_frames)), type=pa.int64()
            ),
            "observation.state": pa.array(state.tolist(), type=pa.list_(pa.float32())),
            "action": pa.array(action.tolist(), type=pa.list_(pa.float32())),
            "next.done": pa.array([False] * (n_frames - 1) + [True], type=pa.bool_()),
        }
    )


def _make_episode_video_frames(*, episode_index: int, n_frames: int) -> list[np.ndarray]:
    """A solid-color RGB ramp so different episodes look visually distinct."""
    frames: list[np.ndarray] = []
    base = (episode_index * 37) % 255
    for i in range(n_frames):
        frame = np.full((SYNTH_HEIGHT, SYNTH_WIDTH, 3), base, dtype=np.uint8)
        # add a small varying patch so frames within an episode differ
        frame[: SYNTH_HEIGHT // 2, : SYNTH_WIDTH // 2, :] = (base + i * 5) % 255
        frames.append(frame)
    return frames


def _build_synthetic(root: Path) -> SyntheticDataset:
    meta = ensure_dir(root / "meta")
    data = ensure_dir(root / "data")
    videos = ensure_dir(root / "videos")

    # tasks.jsonl
    tasks_rows = [{"task_index": i, "task": t} for i, t in enumerate(SYNTH_TASKS)]
    with (meta / "tasks.jsonl").open("w", encoding="utf-8") as fh:
        for row in tasks_rows:
            fh.write(json.dumps(row) + "\n")

    # episodes.jsonl + parquet + videos
    episodes_rows = []
    global_index = 0
    for ep_idx in range(SYNTH_NUM_EPISODES):
        # parquet
        chunk = chunk_dir(ep_idx, SYNTH_CHUNKS_SIZE)
        parquet_path = data / chunk / episode_filename(ep_idx, "parquet")
        parquet_path.parent.mkdir(parents=True, exist_ok=True)
        table = _make_episode_table(
            episode_index=ep_idx,
            task_index=0,
            n_frames=SYNTH_FRAMES_PER_EPISODE,
            global_offset=global_index,
        )
        pq.write_table(table, parquet_path)
        global_index += SYNTH_FRAMES_PER_EPISODE

        # videos
        frames = _make_episode_video_frames(episode_index=ep_idx, n_frames=SYNTH_FRAMES_PER_EPISODE)
        for cam in SYNTH_CAMERAS:
            video_path = videos / chunk / cam / episode_filename(ep_idx, "mp4")
            write_video_frames(video_path, frames, fps=SYNTH_FPS, macro_block_size=1)

        episodes_rows.append(
            {"episode_index": ep_idx, "tasks": SYNTH_TASKS, "length": SYNTH_FRAMES_PER_EPISODE}
        )

    with (meta / "episodes.jsonl").open("w", encoding="utf-8") as fh:
        for row in episodes_rows:
            fh.write(json.dumps(row) + "\n")

    # info.json
    features = {
        "observation.state": {"dtype": "float32", "shape": [SYNTH_STATE_DIM]},
        "action": {"dtype": "float32", "shape": [SYNTH_ACTION_DIM]},
    }
    for cam in SYNTH_CAMERAS:
        features[cam] = {
            "dtype": "video",
            "shape": [SYNTH_HEIGHT, SYNTH_WIDTH, 3],
            "names": ["height", "width", "channel"],
            "video_info": {"video.fps": SYNTH_FPS, "video.codec": "libx264"},
        }
    info = {
        "codebase_version": "v2.0",
        "robot_type": "synthetic",
        "fps": SYNTH_FPS,
        "chunks_size": SYNTH_CHUNKS_SIZE,
        "total_episodes": SYNTH_NUM_EPISODES,
        "total_frames": SYNTH_NUM_EPISODES * SYNTH_FRAMES_PER_EPISODE,
        "total_videos": SYNTH_NUM_EPISODES * len(SYNTH_CAMERAS),
        "total_tasks": len(SYNTH_TASKS),
        "features": features,
    }
    with (meta / "info.json").open("w", encoding="utf-8") as fh:
        json.dump(info, fh, indent=2)
        fh.write("\n")

    return SyntheticDataset(
        root=root,
        num_episodes=SYNTH_NUM_EPISODES,
        frames_per_episode=SYNTH_FRAMES_PER_EPISODE,
        cameras=list(SYNTH_CAMERAS),
        fps=SYNTH_FPS,
    )


@pytest.fixture
def synthetic_dataset(tmp_path: Path) -> SyntheticDataset:
    """Build a tiny but complete LeRobot v2 dataset under ``tmp_path/input``."""
    return _build_synthetic(tmp_path / "input")
