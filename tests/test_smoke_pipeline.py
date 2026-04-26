"""End-to-end smoke test for the whole augmentation pipeline (Fakes only).

This is the test the README points at for AC-08: ``pytest -m "not slow"``
must include a single test that walks Stages 1 → 4 on a synthetic LeRobot v2
dataset and verifies the output dataset is structurally valid. It runs in a
few seconds, requires no GPU, and exercises the production code paths
(``with`` blocks for resource lifecycle, state.json gating, file I/O).
"""

from __future__ import annotations

from pathlib import Path

import yaml

from lerobot_augment.config import AppConfig
from lerobot_augment.dataset.lerobot_v2 import LeRobotV2Reader
from lerobot_augment.pipeline import state
from lerobot_augment.pipeline.orchestrator import Orchestrator

from .conftest import (
    SYNTH_CAMERAS,
    SYNTH_FRAMES_PER_EPISODE,
    SYNTH_NUM_EPISODES,
    SYNTH_TASKS,
    SyntheticDataset,
)
from .fakes import FakeBboxDetector, FakeInpainter, FakeMaskTracker, FakePromptGenerator


def _config(synthetic: SyntheticDataset, tmp_path: Path, num_prompts: int = 2) -> AppConfig:
    cfg_path = tmp_path / "smoke.yaml"
    with cfg_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(
            {
                "input_dataset_root": str(synthetic.root),
                "output_dataset_root": str(tmp_path / "out"),
                "work_dir": str(tmp_path / "work"),
                "target_object_text": "white paper cup",
                "num_prompts": num_prompts,
                "inpaint": {"erode_px": 0, "num_inference_steps": 5, "resolution": 64},
            },
            fh,
        )
    return AppConfig.from_yaml(cfg_path)


def test_smoke_full_pipeline(synthetic_dataset: SyntheticDataset, tmp_path: Path) -> None:
    cfg = _config(synthetic_dataset, tmp_path, num_prompts=2)

    Orchestrator(cfg).run_all(
        generator=FakePromptGenerator(),
        detector=FakeBboxDetector(),
        tracker=FakeMaskTracker(),
        inpainter=FakeInpainter(),
    )

    # state.json must reflect that all stages finished.
    s = state.load(cfg.work_dir)
    for stage_name in state.STAGE_NAMES:
        assert state.is_done(s, stage_name), stage_name

    # Output dataset reads back as a valid LeRobot v2 dataset with the right totals.
    out = LeRobotV2Reader(cfg.output_dataset_root)
    expected_total = SYNTH_NUM_EPISODES * (1 + cfg.num_prompts)
    assert out.info["total_episodes"] == expected_total
    assert out.info["total_frames"] == expected_total * SYNTH_FRAMES_PER_EPISODE
    assert out.info["total_videos"] == expected_total * len(SYNTH_CAMERAS)

    # Every registered episode has its files on disk.
    for ep in out.episodes():
        assert out.parquet_path(ep.episode_index).is_file()
        for cam in out.cameras:
            assert out.video_path(ep.episode_index, cam).is_file()

    # Original task preserved + augmented tasks added.
    assert SYNTH_TASKS[0] in out.task_to_index
    assert len(out.tasks_list) >= 1 + cfg.num_prompts


def test_smoke_rerun_is_a_noop(synthetic_dataset: SyntheticDataset, tmp_path: Path) -> None:
    cfg = _config(synthetic_dataset, tmp_path)
    Orchestrator(cfg).run_all(
        generator=FakePromptGenerator(),
        detector=FakeBboxDetector(),
        tracker=FakeMaskTracker(),
        inpainter=FakeInpainter(),
    )

    # Re-running should not call any of the Fakes — state.json gates everything off.
    gen = FakePromptGenerator()
    det = FakeBboxDetector()
    trk = FakeMaskTracker()
    inp = FakeInpainter()
    Orchestrator(cfg).run_all(generator=gen, detector=det, tracker=trk, inpainter=inp)
    assert gen.calls == []
    assert det.calls == []
