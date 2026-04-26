"""Tests for state.json gating + Orchestrator wiring."""

from __future__ import annotations

import contextlib
from pathlib import Path

import yaml

from lerobot_augment.config import AppConfig
from lerobot_augment.pipeline import state
from lerobot_augment.pipeline.orchestrator import Orchestrator
from lerobot_augment.pipeline.state import StageStatus

from .conftest import SyntheticDataset
from .fakes import FakeBboxDetector, FakeInpainter, FakeMaskTracker, FakePromptGenerator


def _config_for(synthetic: SyntheticDataset, tmp_path: Path) -> AppConfig:
    cfg_path = tmp_path / "cfg.yaml"
    with cfg_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(
            {
                "input_dataset_root": str(synthetic.root),
                "output_dataset_root": str(tmp_path / "out"),
                "work_dir": str(tmp_path / "work"),
                "target_object_text": "white paper cup",
                "num_prompts": 1,
                "inpaint": {"erode_px": 0, "num_inference_steps": 5, "resolution": 64},
            },
            fh,
        )
    return AppConfig.from_yaml(cfg_path)


# --- state.py primitives -------------------------------------------------- #


def test_state_load_returns_empty_when_missing(tmp_path: Path) -> None:
    s = state.load(tmp_path / "work")
    assert s["schema_version"] == state.SCHEMA_VERSION
    for name in state.STAGE_NAMES:
        assert s["stages"][name]["status"] == StageStatus.PENDING.value


def test_state_mark_persists(tmp_path: Path) -> None:
    work = tmp_path / "work"
    state.mark(work, "prompts", StageStatus.RUNNING)
    state.mark(work, "prompts", StageStatus.DONE)
    s = state.load(work)
    assert state.is_done(s, "prompts")
    assert not state.is_done(s, "masks")


def test_state_load_handles_corrupt_file(tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    (work / "state.json").write_text("not json", encoding="utf-8")
    s = state.load(work)  # should fall back to empty, not raise
    assert s["schema_version"] == state.SCHEMA_VERSION


# --- Orchestrator gating -------------------------------------------------- #


def test_run_all_marks_all_stages_done(synthetic_dataset: SyntheticDataset, tmp_path: Path) -> None:
    cfg = _config_for(synthetic_dataset, tmp_path)
    orch = Orchestrator(cfg)
    orch.run_all(
        generator=FakePromptGenerator(),
        detector=FakeBboxDetector(),
        tracker=FakeMaskTracker(),
        inpainter=FakeInpainter(),
    )
    s = state.load(cfg.work_dir)
    for name in state.STAGE_NAMES:
        assert state.is_done(s, name), name


def test_done_stage_is_skipped_on_rerun(
    synthetic_dataset: SyntheticDataset, tmp_path: Path
) -> None:
    cfg = _config_for(synthetic_dataset, tmp_path)
    Orchestrator(cfg).run_all(
        generator=FakePromptGenerator(),
        detector=FakeBboxDetector(),
        tracker=FakeMaskTracker(),
        inpainter=FakeInpainter(),
    )
    # Re-run: every Fake should see zero work because state.json says all done.
    gen = FakePromptGenerator()
    det = FakeBboxDetector()
    trk = FakeMaskTracker()
    inp = FakeInpainter()
    Orchestrator(cfg).run_all(generator=gen, detector=det, tracker=trk, inpainter=inp)
    assert gen.calls == []
    assert det.calls == []


def test_force_reruns_done_stages(synthetic_dataset: SyntheticDataset, tmp_path: Path) -> None:
    cfg = _config_for(synthetic_dataset, tmp_path)
    Orchestrator(cfg).run_all(
        generator=FakePromptGenerator(),
        detector=FakeBboxDetector(),
        tracker=FakeMaskTracker(),
        inpainter=FakeInpainter(),
    )
    gen = FakePromptGenerator()
    det = FakeBboxDetector()
    Orchestrator(cfg, force=True).run_all(
        generator=gen, detector=det, tracker=FakeMaskTracker(), inpainter=FakeInpainter()
    )
    # With --force, the inner stage caches still skip per-job work, but
    # the LLM/detector are re-invoked (force is forwarded to stage_*.run).
    assert len(gen.calls) >= 1
    assert len(det.calls) >= 1


def test_failure_marks_stage_failed_and_propagates(
    synthetic_dataset: SyntheticDataset, tmp_path: Path
) -> None:
    cfg = _config_for(synthetic_dataset, tmp_path)

    class BoomGenerator(FakePromptGenerator):
        def generate(self, *_a, **_kw):  # type: ignore[override]
            raise RuntimeError("boom")

    orch = Orchestrator(cfg)
    with contextlib.suppress(RuntimeError):
        orch.run_prompts(generator=BoomGenerator())
    s = state.load(cfg.work_dir)
    assert s["stages"]["prompts"]["status"] == StageStatus.FAILED.value
    # Subsequent stages should still be pending.
    assert s["stages"]["masks"]["status"] == StageStatus.PENDING.value


# --- CLI sanity ---------------------------------------------------------- #


def test_cli_help_subcommands() -> None:
    """build_parser exposes all 5 subcommands."""
    from lerobot_augment.cli import build_parser

    parser = build_parser()
    actions = [a for a in parser._actions if hasattr(a, "choices") and a.choices]
    sub = actions[0]
    assert set(sub.choices.keys()) == {"prompts", "masks", "inpaint", "assemble", "run"}


def test_cli_main_returns_exit_code_for_bad_config(tmp_path: Path) -> None:
    """Missing config file → main() returns non-zero, doesn't raise."""
    from lerobot_augment.cli import main

    rc = main(["run", "--config", str(tmp_path / "missing.yaml")])
    assert rc != 0
