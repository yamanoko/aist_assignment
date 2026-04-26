"""LeRobot v2 dataset reader and writer.

A LeRobot v2 dataset on disk has this layout::

    <root>/
      meta/
        info.json          # global metadata: fps, totals, features, ...
        episodes.jsonl     # one JSON object per episode
        tasks.jsonl        # one JSON object per task
        stats.json         # optional per-feature statistics (not touched here)
      data/
        chunk-NNN/
          episode_NNNNNN.parquet
      videos/
        chunk-NNN/
          observation.images.<camera>/
            episode_NNNNNN.mp4

We support two flows:

* :class:`LeRobotV2Reader` -- read-only access to an existing dataset on disk.
* :class:`LeRobotV2Writer` -- create a *new* dataset by deep-copying an input
  dataset and then appending augmented episodes to it. The original dataset
  is never mutated.

Both classes are intentionally string-key-tolerant: extra fields in the JSON
are preserved and re-emitted unchanged, because LeRobot v2 commonly carries
robot-specific metadata in ``info.json`` that we should not silently drop.
"""

from __future__ import annotations

import json
import logging
import shutil
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

from ..utils.paths import chunk_dir, ensure_dir, episode_filename

logger = logging.getLogger(__name__)

# --- LeRobot v2 layout constants ----------------------------------------- #

META_DIR = "meta"
DATA_DIR = "data"
VIDEOS_DIR = "videos"

INFO_FILE = "info.json"
EPISODES_FILE = "episodes.jsonl"
TASKS_FILE = "tasks.jsonl"
STATS_FILE = "stats.json"

DEFAULT_CHUNKS_SIZE = 1000
DEFAULT_CODEBASE_VERSION = "v2.0"


# --- Lightweight value objects ------------------------------------------- #


@dataclass(frozen=True, slots=True)
class EpisodeMeta:
    episode_index: int
    tasks: list[str]
    length: int


@dataclass(frozen=True, slots=True)
class TaskMeta:
    task_index: int
    task: str


# --- Helpers ------------------------------------------------------------- #


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            out.append(json.loads(line))
    return out


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False))
            fh.write("\n")


def _read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
        fh.write("\n")


def _camera_keys_from_features(features: dict[str, Any]) -> list[str]:
    """Pull the ``observation.images.<cam>`` feature names out of ``info.features``."""
    cams = []
    for name, spec in features.items():
        if not name.startswith("observation.images."):
            continue
        # Heuristic: any feature whose dtype is "video" or "image" qualifies as a camera.
        dtype = spec.get("dtype") if isinstance(spec, dict) else None
        if dtype in {"video", "image"}:
            cams.append(name)
    return cams


# --- Reader -------------------------------------------------------------- #


class LeRobotV2Reader:
    """Read-only view onto an existing LeRobot v2 dataset directory."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        if not self.root.is_dir():
            raise FileNotFoundError(f"Dataset root not found: {self.root}")

    # ---- Paths ----

    @property
    def meta_dir(self) -> Path:
        return self.root / META_DIR

    @property
    def data_dir(self) -> Path:
        return self.root / DATA_DIR

    @property
    def videos_dir(self) -> Path:
        return self.root / VIDEOS_DIR

    @property
    def info_path(self) -> Path:
        return self.meta_dir / INFO_FILE

    @property
    def episodes_path(self) -> Path:
        return self.meta_dir / EPISODES_FILE

    @property
    def tasks_path(self) -> Path:
        return self.meta_dir / TASKS_FILE

    # ---- Cached metadata ----

    @cached_property
    def info(self) -> dict[str, Any]:
        return _read_json(self.info_path)

    @cached_property
    def chunks_size(self) -> int:
        return int(self.info.get("chunks_size", DEFAULT_CHUNKS_SIZE))

    @cached_property
    def fps(self) -> int:
        return int(self.info.get("fps", 30))

    @cached_property
    def features(self) -> dict[str, Any]:
        return dict(self.info.get("features", {}))

    @cached_property
    def cameras(self) -> list[str]:
        return _camera_keys_from_features(self.features)

    @cached_property
    def episodes_list(self) -> list[EpisodeMeta]:
        out: list[EpisodeMeta] = []
        for row in _read_jsonl(self.episodes_path):
            out.append(
                EpisodeMeta(
                    episode_index=int(row["episode_index"]),
                    tasks=list(row.get("tasks", [])),
                    length=int(row["length"]),
                )
            )
        return out

    @cached_property
    def tasks_list(self) -> list[TaskMeta]:
        out: list[TaskMeta] = []
        for row in _read_jsonl(self.tasks_path):
            out.append(TaskMeta(task_index=int(row["task_index"]), task=str(row["task"])))
        return out

    @cached_property
    def task_to_index(self) -> dict[str, int]:
        return {t.task: t.task_index for t in self.tasks_list}

    # ---- Iterators ----

    def episodes(self) -> Iterator[EpisodeMeta]:
        yield from self.episodes_list

    # ---- File location helpers ----

    def parquet_path(self, episode_index: int) -> Path:
        return (
            self.data_dir
            / chunk_dir(episode_index, self.chunks_size)
            / episode_filename(episode_index, "parquet")
        )

    def video_path(self, episode_index: int, camera: str) -> Path:
        return (
            self.videos_dir
            / chunk_dir(episode_index, self.chunks_size)
            / camera
            / episode_filename(episode_index, "mp4")
        )


# --- Writer -------------------------------------------------------------- #


class LeRobotV2Writer:
    """Create a new LeRobot v2 dataset by copying an existing one and appending to it.

    Typical usage::

        writer = LeRobotV2Writer(out_root)
        writer.init_from(reader)
        for source_ep, prompt in plan:
            writer.append_augmented(...)
        writer.finalize()
    """

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self._info: dict[str, Any] | None = None
        self._episodes: list[dict[str, Any]] = []
        self._tasks: list[dict[str, Any]] = []
        self._task_to_index: dict[str, int] = {}
        self._chunks_size: int = DEFAULT_CHUNKS_SIZE
        self._cameras: list[str] = []

    # ---- Paths ----

    @property
    def meta_dir(self) -> Path:
        return self.root / META_DIR

    @property
    def data_dir(self) -> Path:
        return self.root / DATA_DIR

    @property
    def videos_dir(self) -> Path:
        return self.root / VIDEOS_DIR

    # ---- Initialization ----

    def init_from(self, src: LeRobotV2Reader) -> None:
        """Materialize *src* under ``self.root`` (full deep copy of meta + data + videos).

        Idempotent in the sense that we mkdir(parents=True, exist_ok=True), but
        existing contents at the destination will be overwritten in-place by
        ``shutil.copytree(... dirs_exist_ok=True)``. Caller is expected to point
        at a fresh output directory.
        """
        if self.root.resolve() == src.root.resolve():
            raise ValueError("Output dataset root must be different from input dataset root")

        ensure_dir(self.root)

        # Copy data + videos directories wholesale.
        if src.data_dir.exists():
            shutil.copytree(src.data_dir, self.data_dir, dirs_exist_ok=True)
        if src.videos_dir.exists():
            shutil.copytree(src.videos_dir, self.videos_dir, dirs_exist_ok=True)

        # Copy meta/, then load it into in-memory state for incremental updates.
        ensure_dir(self.meta_dir)
        for fname in (INFO_FILE, EPISODES_FILE, TASKS_FILE, STATS_FILE):
            src_file = src.meta_dir / fname
            if src_file.exists():
                shutil.copy2(src_file, self.meta_dir / fname)

        self._info = _read_json(self.meta_dir / INFO_FILE)
        self._chunks_size = int(self._info.get("chunks_size", DEFAULT_CHUNKS_SIZE))
        self._cameras = _camera_keys_from_features(self._info.get("features", {}))
        self._episodes = _read_jsonl(self.meta_dir / EPISODES_FILE)
        self._tasks = _read_jsonl(self.meta_dir / TASKS_FILE)
        self._task_to_index = {row["task"]: int(row["task_index"]) for row in self._tasks}

    # ---- Mutation primitives ----

    def next_episode_index(self) -> int:
        if not self._episodes:
            return 0
        return max(int(row["episode_index"]) for row in self._episodes) + 1

    def add_or_get_task_index(self, task: str) -> int:
        """Return the existing task_index for *task*, or allocate a new one."""
        if task in self._task_to_index:
            return self._task_to_index[task]
        new_idx = (max((int(r["task_index"]) for r in self._tasks), default=-1)) + 1
        self._tasks.append({"task_index": new_idx, "task": task})
        self._task_to_index[task] = new_idx
        return new_idx

    def append_episode_record(
        self,
        *,
        episode_index: int,
        tasks: list[str],
        length: int,
    ) -> None:
        """Add a row to ``episodes.jsonl`` (in memory; flushed by ``finalize``)."""
        for t in tasks:
            self.add_or_get_task_index(t)
        self._episodes.append({"episode_index": episode_index, "tasks": tasks, "length": length})

    def video_destination(self, episode_index: int, camera: str) -> Path:
        return (
            self.videos_dir
            / chunk_dir(episode_index, self._chunks_size)
            / camera
            / episode_filename(episode_index, "mp4")
        )

    def parquet_destination(self, episode_index: int) -> Path:
        return (
            self.data_dir
            / chunk_dir(episode_index, self._chunks_size)
            / episode_filename(episode_index, "parquet")
        )

    # ---- Finalization ----

    def finalize(self) -> None:
        """Recompute ``info.json`` totals from the in-memory state and flush meta files."""
        if self._info is None:
            raise RuntimeError("Writer has not been initialized; call init_from() first")

        total_frames = sum(int(e["length"]) for e in self._episodes)
        total_videos = len(self._episodes) * len(self._cameras)
        info = dict(self._info)
        info.setdefault("codebase_version", DEFAULT_CODEBASE_VERSION)
        info["total_episodes"] = len(self._episodes)
        info["total_frames"] = total_frames
        info["total_videos"] = total_videos
        info["total_tasks"] = len(self._tasks)
        info["chunks_size"] = self._chunks_size

        _write_json(self.meta_dir / INFO_FILE, info)
        _write_jsonl(self.meta_dir / EPISODES_FILE, self._episodes)
        _write_jsonl(self.meta_dir / TASKS_FILE, self._tasks)
