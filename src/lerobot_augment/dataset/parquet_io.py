"""Parquet I/O for LeRobot v2 episode files.

A LeRobot v2 episode parquet typically holds these columns (others may exist
depending on the robot, but these are standard):
  - episode_index : int64
  - frame_index   : int64
  - timestamp     : float32/float64
  - task_index    : int64
  - index         : int64        (global index across the whole dataset)
  - observation.* : various      (state vector, image references, ...)
  - action        : list<float>
  - next.done     : bool         (episode terminator flag)

When we materialize an *augmented* episode, we keep every column verbatim
except for the integer indices that identify which episode/task/global-row
each record belongs to. Those are remapped to the new episode's slot in the
output dataset. State, action, and timestamps are intentionally untouched —
the whole point of GenAug-style augmentation is to keep robot trajectories
identical and only vary the visuals.
"""

from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

EPISODE_INDEX_COL = "episode_index"
TASK_INDEX_COL = "task_index"
FRAME_INDEX_COL = "frame_index"
GLOBAL_INDEX_COL = "index"


def read_episode_table(path: Path) -> pa.Table:
    """Read an episode parquet into an Arrow table."""
    return pq.read_table(path)


def write_table(path: Path, table: pa.Table) -> None:
    """Write *table* as a parquet file (creating parent dirs)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)


def _replace_int_column(table: pa.Table, name: str, scalar_value: int) -> pa.Table:
    """Replace every value of column *name* with *scalar_value* (preserves dtype if possible)."""
    if name not in table.schema.names:
        return table  # column doesn't exist → nothing to do (safe no-op)
    n = table.num_rows
    src_type = table.schema.field(name).type
    new_arr = pa.array([scalar_value] * n, type=src_type)
    return table.set_column(table.schema.get_field_index(name), name, new_arr)


def write_with_remapped_indices(
    src_table: pa.Table,
    dst_path: Path,
    *,
    episode_index: int,
    task_index: int,
    global_index_start: int | None = None,
) -> pa.Table:
    """Write *src_table* to *dst_path*, replacing identifier columns.

    Mutated columns (only when present in the source schema):
      - ``episode_index`` -> *episode_index* (constant across the file)
      - ``task_index``    -> *task_index*    (constant across the file)
      - ``index``         -> a contiguous range starting at *global_index_start*,
                            if *global_index_start* is provided

    Everything else (frame_index, timestamp, observation.*, action, next.done,
    ...) is copied byte-for-byte. Returns the table that was written so callers
    can introspect it without re-reading from disk.
    """
    if episode_index < 0:
        raise ValueError(f"episode_index must be non-negative, got {episode_index}")
    if task_index < 0:
        raise ValueError(f"task_index must be non-negative, got {task_index}")

    table = src_table
    table = _replace_int_column(table, EPISODE_INDEX_COL, episode_index)
    table = _replace_int_column(table, TASK_INDEX_COL, task_index)

    if global_index_start is not None and GLOBAL_INDEX_COL in table.schema.names:
        n = table.num_rows
        src_type = table.schema.field(GLOBAL_INDEX_COL).type
        new_arr = pa.array(range(global_index_start, global_index_start + n), type=src_type)
        table = table.set_column(
            table.schema.get_field_index(GLOBAL_INDEX_COL), GLOBAL_INDEX_COL, new_arr
        )

    write_table(dst_path, table)
    return table


def episode_length(table: pa.Table) -> int:
    """Number of frames in an episode parquet."""
    return int(table.num_rows)


def column_names(path: Path) -> list[str]:
    """Just the column names from a parquet file (cheap; no row read)."""
    return list(pq.read_schema(path).names)
