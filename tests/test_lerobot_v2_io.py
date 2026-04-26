"""Round-trip tests for LeRobot v2 reader / writer / parquet / video I/O.

These tests are intentionally heavy on assertions about *exact* data
preservation, because the whole tool's job is to leave robot trajectories
identical between original and augmented episodes. Anything that is supposed
to be preserved (state, action, frame_index, timestamp, length) is checked
byte-for-byte; only the columns we explicitly remap (episode_index,
task_index, index) are allowed to change.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa

from lerobot_augment.dataset.lerobot_v2 import LeRobotV2Reader, LeRobotV2Writer
from lerobot_augment.dataset.parquet_io import (
    EPISODE_INDEX_COL,
    GLOBAL_INDEX_COL,
    TASK_INDEX_COL,
    read_episode_table,
    write_with_remapped_indices,
)
from lerobot_augment.dataset.video_io import (
    read_all_frames,
    read_video_meta,
    write_video_frames,
)

from .conftest import (
    SYNTH_CAMERAS,
    SYNTH_FPS,
    SYNTH_FRAMES_PER_EPISODE,
    SYNTH_NUM_EPISODES,
    SyntheticDataset,
)

# -- Reader basics ---------------------------------------------------------- #


def test_reader_lists_episodes_cameras_tasks(synthetic_dataset: SyntheticDataset) -> None:
    r = LeRobotV2Reader(synthetic_dataset.root)
    eps = list(r.episodes())
    assert len(eps) == SYNTH_NUM_EPISODES
    assert [e.episode_index for e in eps] == list(range(SYNTH_NUM_EPISODES))
    assert all(e.length == SYNTH_FRAMES_PER_EPISODE for e in eps)
    assert r.cameras == SYNTH_CAMERAS
    assert r.fps == SYNTH_FPS
    assert len(r.tasks_list) == 1


def test_reader_path_helpers(synthetic_dataset: SyntheticDataset) -> None:
    r = LeRobotV2Reader(synthetic_dataset.root)
    p = r.parquet_path(0)
    v = r.video_path(0, SYNTH_CAMERAS[0])
    assert p.is_file()
    assert v.is_file()
    assert "chunk-000" in str(p)
    assert "episode_000000.parquet" in str(p)


# -- parquet_io: index remap preserves payload ----------------------------- #


def test_write_with_remapped_indices_preserves_payload(
    synthetic_dataset: SyntheticDataset, tmp_path: Path
) -> None:
    r = LeRobotV2Reader(synthetic_dataset.root)
    src_table = read_episode_table(r.parquet_path(0))

    dst = tmp_path / "remapped.parquet"
    written = write_with_remapped_indices(
        src_table,
        dst,
        episode_index=42,
        task_index=7,
        global_index_start=10_000,
    )

    # The four index-bearing columns are remapped to scalars/ranges:
    n = written.num_rows
    assert written.column(EPISODE_INDEX_COL).to_pylist() == [42] * n
    assert written.column(TASK_INDEX_COL).to_pylist() == [7] * n
    assert written.column(GLOBAL_INDEX_COL).to_pylist() == list(range(10_000, 10_000 + n))

    # All other columns must be byte-identical to the source.
    for col in src_table.column_names:
        if col in {EPISODE_INDEX_COL, TASK_INDEX_COL, GLOBAL_INDEX_COL}:
            continue
        assert written.column(col).equals(src_table.column(col)), f"column {col} drifted"


# -- video_io round trip --------------------------------------------------- #


def test_video_round_trip_preserves_count_size_fps(tmp_path: Path) -> None:
    frames = [np.full((64, 64, 3), i * 30 % 255, dtype=np.uint8) for i in range(8)]
    out = tmp_path / "vid.mp4"
    written = write_video_frames(out, frames, fps=10.0, macro_block_size=1)
    assert written == len(frames)

    meta = read_video_meta(out)
    assert meta.fps == 10.0
    assert meta.width == 64
    assert meta.height == 64

    decoded = read_all_frames(out)
    assert len(decoded) == len(frames)
    for orig, back in zip(frames, decoded, strict=True):
        assert back.shape == orig.shape
        assert back.dtype == np.uint8


# -- Writer init_from + finalize end-to-end -------------------------------- #


def test_writer_init_from_copies_everything(
    synthetic_dataset: SyntheticDataset, tmp_path: Path
) -> None:
    out_root = tmp_path / "out"
    src = LeRobotV2Reader(synthetic_dataset.root)
    w = LeRobotV2Writer(out_root)
    w.init_from(src)

    # Both data + videos copied.
    for ep in range(SYNTH_NUM_EPISODES):
        assert (out_root / "data" / "chunk-000" / f"episode_{ep:06d}.parquet").is_file()
        for cam in SYNTH_CAMERAS:
            assert (out_root / "videos" / "chunk-000" / cam / f"episode_{ep:06d}.mp4").is_file()

    # Meta copied.
    assert (out_root / "meta" / "info.json").is_file()
    assert (out_root / "meta" / "episodes.jsonl").is_file()
    assert (out_root / "meta" / "tasks.jsonl").is_file()


def test_writer_append_then_finalize(synthetic_dataset: SyntheticDataset, tmp_path: Path) -> None:
    """Simulate one augmented episode being appended to the copied dataset."""
    out_root = tmp_path / "out"
    src = LeRobotV2Reader(synthetic_dataset.root)
    w = LeRobotV2Writer(out_root)
    w.init_from(src)

    src_ep = next(iter(src.episodes()))
    new_ep_idx = w.next_episode_index()
    new_task = "pick up the kraft brown paper cup"

    # Write the augmented episode parquet (state/action preserved, indices remapped).
    src_table = read_episode_table(src.parquet_path(src_ep.episode_index))
    dst_parquet = w.parquet_destination(new_ep_idx)
    task_index = w.add_or_get_task_index(new_task)
    write_with_remapped_indices(
        src_table,
        dst_parquet,
        episode_index=new_ep_idx,
        task_index=task_index,
    )

    # Write the augmented video (here we just re-encode the source frames as a stand-in).
    for cam in SYNTH_CAMERAS:
        src_frames = read_all_frames(src.video_path(src_ep.episode_index, cam))
        dst_video = w.video_destination(new_ep_idx, cam)
        write_video_frames(dst_video, src_frames, fps=src.fps, macro_block_size=1)

    w.append_episode_record(episode_index=new_ep_idx, tasks=[new_task], length=src_ep.length)
    w.finalize()

    # ----- Verify final state via a fresh Reader ----- #
    r2 = LeRobotV2Reader(out_root)
    assert r2.info["total_episodes"] == SYNTH_NUM_EPISODES + 1
    assert r2.info["total_frames"] == (SYNTH_NUM_EPISODES + 1) * SYNTH_FRAMES_PER_EPISODE
    assert r2.info["total_videos"] == (SYNTH_NUM_EPISODES + 1) * len(SYNTH_CAMERAS)
    assert r2.info["total_tasks"] == 2
    assert any(e.episode_index == new_ep_idx for e in r2.episodes())
    assert new_task in r2.task_to_index


def test_appended_parquet_payload_matches_source(
    synthetic_dataset: SyntheticDataset, tmp_path: Path
) -> None:
    """AC-04: state/action/frame_index/timestamp identical between source and augmented."""
    src = LeRobotV2Reader(synthetic_dataset.root)
    out_root = tmp_path / "out"
    w = LeRobotV2Writer(out_root)
    w.init_from(src)

    src_ep = next(iter(src.episodes()))
    new_ep_idx = w.next_episode_index()
    src_table = read_episode_table(src.parquet_path(src_ep.episode_index))
    dst_parquet = w.parquet_destination(new_ep_idx)
    write_with_remapped_indices(src_table, dst_parquet, episode_index=new_ep_idx, task_index=0)

    aug_table = read_episode_table(dst_parquet)
    for col in [
        "frame_index",
        "timestamp",
        "observation.state",
        "action",
        "next.done",
    ]:
        assert aug_table.column(col).equals(src_table.column(col)), col


def test_writer_rejects_same_root(synthetic_dataset: SyntheticDataset) -> None:
    src = LeRobotV2Reader(synthetic_dataset.root)
    w = LeRobotV2Writer(synthetic_dataset.root)
    try:
        w.init_from(src)
    except ValueError:
        return
    raise AssertionError("Writer should refuse to write back into the input dataset root")


def test_writer_video_destination_layout(
    synthetic_dataset: SyntheticDataset, tmp_path: Path
) -> None:
    out_root = tmp_path / "out"
    w = LeRobotV2Writer(out_root)
    w.init_from(LeRobotV2Reader(synthetic_dataset.root))
    p = w.video_destination(2_500, SYNTH_CAMERAS[0])
    assert "chunk-002" in p.parts
    assert p.name == "episode_002500.mp4"
    assert SYNTH_CAMERAS[0] in p.parts


def test_table_schema_has_expected_columns(synthetic_dataset: SyntheticDataset) -> None:
    src = LeRobotV2Reader(synthetic_dataset.root)
    t = read_episode_table(src.parquet_path(0))
    assert isinstance(t, pa.Table)
    for col in [
        "episode_index",
        "frame_index",
        "timestamp",
        "task_index",
        "index",
        "observation.state",
        "action",
        "next.done",
    ]:
        assert col in t.column_names
