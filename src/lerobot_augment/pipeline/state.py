"""Pipeline run state, persisted to ``work/state.json``.

This sits on *top* of each stage's own per-job caching (prompts.json,
mask _meta.json, inpainted mp4 existence). Per-job caches keep individual
work cheap to re-do; this top-level state.json gives the orchestrator a
single source of truth for "stage X already finished" so a re-run is fast
and observable from one file.

Schema::

    {
      "schema_version": 1,
      "stages": {
        "prompts":  {"status": "done", "ts": "2026-04-26T10:00:00+00:00"},
        "masks":    {"status": "done", "ts": "..."},
        "inpaint":  {"status": "running", "ts": "..."},
        "assemble": {"status": "pending"}
      }
    }
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

STATE_FILENAME = "state.json"
SCHEMA_VERSION = 1

STAGE_NAMES = ("prompts", "masks", "inpaint", "assemble")


class StageStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


def state_path(work_dir: Path) -> Path:
    return work_dir / STATE_FILENAME


def _empty_state() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "stages": {name: {"status": StageStatus.PENDING.value} for name in STAGE_NAMES},
    }


def load(work_dir: Path) -> dict[str, Any]:
    p = state_path(work_dir)
    if not p.is_file():
        return _empty_state()
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return _empty_state()
    if not isinstance(data, dict) or "stages" not in data:
        return _empty_state()
    # Fill in any missing stage entries (forward-compatible).
    base = _empty_state()
    base.update({k: v for k, v in data.items() if k != "stages"})
    base["stages"].update(data.get("stages", {}))
    return base


def save(work_dir: Path, state: dict[str, Any]) -> None:
    p = state_path(work_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(state, indent=2), encoding="utf-8")


def is_done(state: dict[str, Any], stage: str) -> bool:
    return state.get("stages", {}).get(stage, {}).get("status") == StageStatus.DONE.value


def mark(work_dir: Path, stage: str, status: StageStatus, **extra: Any) -> dict[str, Any]:
    state = load(work_dir)
    state["stages"][stage] = {
        "status": status.value,
        "ts": datetime.now(timezone.utc).isoformat(),
        **extra,
    }
    save(work_dir, state)
    return state
