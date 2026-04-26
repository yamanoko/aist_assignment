"""Inspect a LeRobot v2 dataset directory and print a structural summary.

Usage::

    python scripts/inspect_dataset.py --root path/to/dataset

This is the manual verification companion to AC-02 and AC-03: it surfaces
total_episodes / total_frames / total_videos, the camera list, and the
schema of the first episode's parquet, so a human can confirm the augmented
output matches expectations.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Make `src/` importable when running this script from a checkout without an install.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from lerobot_augment.dataset.lerobot_v2 import LeRobotV2Reader  # noqa: E402
from lerobot_augment.dataset.parquet_io import column_names, read_episode_table  # noqa: E402
from lerobot_augment.dataset.video_io import read_video_meta  # noqa: E402


def _summary(reader: LeRobotV2Reader) -> dict:
    info = reader.info
    eps = list(reader.episodes())

    out = {
        "root": str(reader.root),
        "codebase_version": info.get("codebase_version"),
        "fps": reader.fps,
        "chunks_size": reader.chunks_size,
        "total_episodes_in_info": info.get("total_episodes"),
        "total_frames_in_info": info.get("total_frames"),
        "total_videos_in_info": info.get("total_videos"),
        "total_tasks_in_info": info.get("total_tasks"),
        "episodes_jsonl_count": len(eps),
        "tasks_jsonl_count": len(reader.tasks_list),
        "cameras": reader.cameras,
        "first_episode": None,
        "first_video": None,
        "missing_files": [],
    }

    # Cross-check that every episodes.jsonl row has a parquet + videos on disk.
    missing: list[str] = []
    for e in eps:
        pp = reader.parquet_path(e.episode_index)
        if not pp.is_file():
            missing.append(str(pp))
        for cam in reader.cameras:
            vp = reader.video_path(e.episode_index, cam)
            if not vp.is_file():
                missing.append(str(vp))
    out["missing_files"] = missing

    if eps:
        first = eps[0]
        first_parquet = reader.parquet_path(first.episode_index)
        out["first_episode"] = {
            "episode_index": first.episode_index,
            "length": first.length,
            "tasks": first.tasks,
            "parquet_path": str(first_parquet),
            "parquet_columns": column_names(first_parquet),
            "parquet_rows": int(read_episode_table(first_parquet).num_rows),
        }
        if reader.cameras:
            cam = reader.cameras[0]
            video_path = reader.video_path(first.episode_index, cam)
            if video_path.is_file():
                meta = read_video_meta(video_path)
                out["first_video"] = {
                    "camera": cam,
                    "path": str(video_path),
                    "fps": meta.fps,
                    "width": meta.width,
                    "height": meta.height,
                    "nframes": meta.nframes,
                }

    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True, help="LeRobot v2 dataset root directory")
    p.add_argument(
        "--json",
        action="store_true",
        help="Print one JSON document instead of human-readable text",
    )
    args = p.parse_args(argv)

    reader = LeRobotV2Reader(args.root)
    summary = _summary(reader)

    if args.json:
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    print(f"Dataset root: {summary['root']}")
    print(f"  codebase_version : {summary['codebase_version']}")
    print(f"  fps              : {summary['fps']}")
    print(f"  chunks_size      : {summary['chunks_size']}")
    print(
        "  totals (info)    : "
        f"episodes={summary['total_episodes_in_info']} "
        f"frames={summary['total_frames_in_info']} "
        f"videos={summary['total_videos_in_info']} "
        f"tasks={summary['total_tasks_in_info']}"
    )
    print(
        "  totals (jsonl)   : "
        f"episodes={summary['episodes_jsonl_count']} "
        f"tasks={summary['tasks_jsonl_count']}"
    )
    print(f"  cameras          : {summary['cameras']}")
    if summary["first_episode"]:
        ep = summary["first_episode"]
        print(f"  first episode    : index={ep['episode_index']} length={ep['length']}")
        print(f"    parquet path   : {ep['parquet_path']}")
        print(f"    parquet rows   : {ep['parquet_rows']}")
        print(f"    parquet columns: {ep['parquet_columns']}")
    if summary["first_video"]:
        v = summary["first_video"]
        print(
            "  first video      : "
            f"{v['camera']} fps={v['fps']} size={v['width']}x{v['height']} nframes={v['nframes']}"
        )
    if summary["missing_files"]:
        print(f"  WARNING: {len(summary['missing_files'])} missing file(s):")
        for f in summary["missing_files"][:10]:
            print(f"    - {f}")
        if len(summary["missing_files"]) > 10:
            print(f"    ... and {len(summary['missing_files']) - 10} more")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
