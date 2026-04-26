"""Tests for pipeline/stage_masks.py with Fake detector + tracker."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from lerobot_augment.config import AppConfig
from lerobot_augment.pipeline import stage_masks
from lerobot_augment.pipeline.orchestrator import Orchestrator

from .conftest import SYNTH_CAMERAS, SYNTH_FRAMES_PER_EPISODE, SYNTH_NUM_EPISODES, SyntheticDataset
from .fakes import FakeBboxDetector, FakeMaskTracker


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
            },
            fh,
        )
    return AppConfig.from_yaml(cfg_path)


# --- Job planning --------------------------------------------------------- #


def test_plan_jobs_covers_episodes_and_cameras(
    synthetic_dataset: SyntheticDataset, tmp_path: Path
) -> None:
    from lerobot_augment.dataset.lerobot_v2 import LeRobotV2Reader

    cfg = _config_for(synthetic_dataset, tmp_path)
    jobs = stage_masks.plan_jobs(LeRobotV2Reader(synthetic_dataset.root), cfg)
    assert len(jobs) == SYNTH_NUM_EPISODES * len(SYNTH_CAMERAS)
    assert {(j.episode_index, j.camera) for j in jobs} == {
        (e, c) for e in range(SYNTH_NUM_EPISODES) for c in SYNTH_CAMERAS
    }


def test_plan_jobs_respects_max_episodes(
    synthetic_dataset: SyntheticDataset, tmp_path: Path
) -> None:
    from lerobot_augment.dataset.lerobot_v2 import LeRobotV2Reader

    cfg_path = tmp_path / "cfg.yaml"
    with cfg_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(
            {
                "input_dataset_root": str(synthetic_dataset.root),
                "output_dataset_root": str(tmp_path / "out"),
                "work_dir": str(tmp_path / "work"),
                "target_object_text": "white paper cup",
                "num_prompts": 1,
                "range": {"max_episodes": 1},
            },
            fh,
        )
    cfg = AppConfig.from_yaml(cfg_path)
    jobs = stage_masks.plan_jobs(LeRobotV2Reader(synthetic_dataset.root), cfg)
    assert len(jobs) == 1 * len(SYNTH_CAMERAS)


# --- Stage 2 happy path --------------------------------------------------- #


def test_run_writes_mask_pngs_and_meta(synthetic_dataset: SyntheticDataset, tmp_path: Path) -> None:
    cfg = _config_for(synthetic_dataset, tmp_path)
    detector = FakeBboxDetector()
    tracker = FakeMaskTracker()
    with detector as d, tracker as t:
        results = stage_masks.run(cfg, d, t)

    assert len(results) == SYNTH_NUM_EPISODES * len(SYNTH_CAMERAS)
    assert all(r.status == "ok" for r in results)

    # Per-job: PNGs + meta.json present.
    for ep in range(SYNTH_NUM_EPISODES):
        for cam in SYNTH_CAMERAS:
            d_dir = stage_masks.episode_camera_dir(cfg, ep, cam)
            assert (d_dir / "_meta.json").is_file()
            for f in range(SYNTH_FRAMES_PER_EPISODE):
                p = stage_masks.mask_frame_path(cfg, ep, cam, f)
                assert p.is_file()
                arr = np.asarray(Image.open(p))
                assert arr.shape == (64, 64)  # synthetic frame size
                assert arr.dtype == np.uint8
                assert arr.max() == 255  # FakeMaskTracker covers central area


def test_skipped_when_bbox_not_detected(
    synthetic_dataset: SyntheticDataset, tmp_path: Path
) -> None:
    cfg = _config_for(synthetic_dataset, tmp_path)
    detector = FakeBboxDetector(return_none=True)
    tracker = FakeMaskTracker()
    with detector as d, tracker as t:
        results = stage_masks.run(cfg, d, t)

    assert all(r.status == "skipped" and r.reason == "bbox_not_detected" for r in results)
    skipped = stage_masks.load_skipped(cfg)
    assert len(skipped) == SYNTH_NUM_EPISODES * len(SYNTH_CAMERAS)
    # No mask PNG should have been written.
    assert not any(stage_masks.masks_root(cfg).rglob("frame_*.png"))


def test_skipped_when_too_many_empty_masks(
    synthetic_dataset: SyntheticDataset, tmp_path: Path
) -> None:
    class AlmostEmptyTracker(FakeMaskTracker):
        def track(self, frames, init_bbox):  # type: ignore[override]
            T, H, W = len(frames), frames[0].shape[0], frames[0].shape[1]
            mask = np.zeros((T, H, W), dtype=bool)
            mask[0, 0:1, 0:1] = True  # only frame 0 has any mask
            return mask

    cfg = _config_for(synthetic_dataset, tmp_path)
    with FakeBboxDetector() as d, AlmostEmptyTracker() as t:
        results = stage_masks.run(cfg, d, t)

    assert all(r.status == "skipped" and r.reason.startswith("empty_mask_ratio") for r in results)


def test_cached_mask_skips_recompute(synthetic_dataset: SyntheticDataset, tmp_path: Path) -> None:
    cfg = _config_for(synthetic_dataset, tmp_path)
    det1, trk1 = FakeBboxDetector(), FakeMaskTracker()
    with det1 as d, trk1 as t:
        stage_masks.run(cfg, d, t)
    first_calls = len(det1.calls)
    assert first_calls > 0

    det2, trk2 = FakeBboxDetector(), FakeMaskTracker()
    with det2 as d, trk2 as t:
        results = stage_masks.run(cfg, d, t)
    # Cached -> detector not called again.
    assert det2.calls == []
    assert all(r.status == "ok" for r in results)
    assert any(r.reason == "cached" for r in results)


def test_force_recomputes(synthetic_dataset: SyntheticDataset, tmp_path: Path) -> None:
    cfg = _config_for(synthetic_dataset, tmp_path)
    with FakeBboxDetector() as d, FakeMaskTracker() as t:
        stage_masks.run(cfg, d, t)

    det2 = FakeBboxDetector()
    with det2 as d, FakeMaskTracker() as t:
        stage_masks.run(cfg, d, t, force=True)
    assert len(det2.calls) == SYNTH_NUM_EPISODES * len(SYNTH_CAMERAS)


def test_skipped_jsonl_loaded_back(synthetic_dataset: SyntheticDataset, tmp_path: Path) -> None:
    cfg = _config_for(synthetic_dataset, tmp_path)
    with FakeBboxDetector(return_none=True) as d, FakeMaskTracker() as t:
        stage_masks.run(cfg, d, t)
    loaded = stage_masks.load_skipped(cfg)
    assert (0, SYNTH_CAMERAS[0]) in loaded
    # File contents should be valid jsonl.
    with stage_masks.skipped_path(cfg).open(encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            assert {"episode_index", "camera", "reason"} <= row.keys()


# --- Orchestrator wiring (Fake injected, with ``with`` exercised) -------- #


def test_orchestrator_run_masks_with_injected_fakes(
    synthetic_dataset: SyntheticDataset, tmp_path: Path
) -> None:
    cfg = _config_for(synthetic_dataset, tmp_path)
    orch = Orchestrator(cfg)
    detector = FakeBboxDetector()
    tracker = FakeMaskTracker()
    orch.run_masks(detector=detector, tracker=tracker)
    # Frames detected on every job (Fake.detect was actually called).
    assert len(detector.calls) == SYNTH_NUM_EPISODES * len(SYNTH_CAMERAS)
    # PNGs exist
    assert any(stage_masks.masks_root(cfg).rglob("frame_*.png"))


def test_stage_masks_real_wrapper_without_with_raises(tmp_path: Path) -> None:
    """Defensive: production wrappers refuse to run if not entered."""
    pytest.importorskip("torch", reason="real wrapper requires torch")
    pytest.importorskip("transformers", reason="real wrapper requires transformers")
    from lerobot_augment.segmentation.grounding_dino import GroundingDINOWrapper

    w = GroundingDINOWrapper(model_id="IDEA-Research/grounding-dino-tiny")
    fr = np.zeros((32, 32, 3), dtype=np.uint8)
    with pytest.raises(RuntimeError):
        w.detect(fr, "anything")
