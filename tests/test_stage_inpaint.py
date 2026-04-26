"""Tests for pipeline/stage_inpaint.py with FakeInpainter (no diffusers required)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml

from lerobot_augment.config import AppConfig
from lerobot_augment.dataset.video_io import read_all_frames, read_video_meta
from lerobot_augment.inpainting.mask_ops import erode_mask
from lerobot_augment.pipeline import stage_inpaint, stage_masks, stage_prompts
from lerobot_augment.pipeline.orchestrator import Orchestrator

from .conftest import SYNTH_CAMERAS, SYNTH_FRAMES_PER_EPISODE, SYNTH_NUM_EPISODES, SyntheticDataset
from .fakes import FakeBboxDetector, FakeInpainter, FakeMaskTracker, FakePromptGenerator


def _config_for(synthetic: SyntheticDataset, tmp_path: Path, *, num_prompts: int = 2) -> AppConfig:
    cfg_path = tmp_path / "cfg.yaml"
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


def _prepare_prompts_and_masks(cfg: AppConfig, num_prompts: int = 2) -> None:
    """Run Stage 1 + Stage 2 with Fakes so Stage 3 has its inputs ready."""
    orch = Orchestrator(cfg)
    orch.run_prompts(generator=FakePromptGenerator())
    orch.run_masks(detector=FakeBboxDetector(), tracker=FakeMaskTracker())


# --- mask_ops ------------------------------------------------------------ #


def test_erode_mask_zero_is_noop() -> None:
    m = np.zeros((10, 10), dtype=bool)
    m[3:7, 3:7] = True
    out = erode_mask(m, 0)
    assert out.dtype == bool
    assert (out == m).all()


def test_erode_mask_shrinks_inward() -> None:
    m = np.zeros((10, 10), dtype=bool)
    m[3:7, 3:7] = True  # 4x4 block
    out = erode_mask(m, 1)
    assert out.dtype == bool
    assert out.sum() < m.sum()  # eroded
    # Center pixel should still be set; edge pixels should not.
    assert out[5, 5]
    assert not out[3, 3]


# --- Job planning -------------------------------------------------------- #


def test_plan_jobs_respects_skipped(synthetic_dataset: SyntheticDataset, tmp_path: Path) -> None:
    cfg = _config_for(synthetic_dataset, tmp_path)
    _prepare_prompts_and_masks(cfg)
    prompts = stage_prompts.load_prompts(cfg)

    # Mark episode 0 as skipped via Stage 2 helper.
    from lerobot_augment.dataset.lerobot_v2 import LeRobotV2Reader

    reader = LeRobotV2Reader(cfg.input_dataset_root)

    skipped_path = stage_masks.skipped_path(cfg)
    with skipped_path.open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps({"episode_index": 0, "camera": SYNTH_CAMERAS[0], "reason": "manual"}) + "\n"
        )

    jobs = stage_inpaint.plan_jobs(reader, cfg, prompts)
    # Episode 0 dropped -> only episode 1 x prompts x cameras remain.
    expected = 1 * len(SYNTH_CAMERAS) * len(prompts)
    assert len(jobs) == expected
    assert all(j.episode_index != 0 for j in jobs)


# --- Stage 3 happy path -------------------------------------------------- #


def test_run_writes_inpainted_videos(synthetic_dataset: SyntheticDataset, tmp_path: Path) -> None:
    cfg = _config_for(synthetic_dataset, tmp_path)
    _prepare_prompts_and_masks(cfg)
    inpainter = FakeInpainter()
    with inpainter as i:
        results = stage_inpaint.run(cfg, i)

    assert len(results) == SYNTH_NUM_EPISODES * len(SYNTH_CAMERAS) * cfg.num_prompts
    assert all(r.status == "ok" for r in results)
    for ep in range(SYNTH_NUM_EPISODES):
        for prompt_id in range(cfg.num_prompts):
            for cam in SYNTH_CAMERAS:
                p = stage_inpaint.video_destination(cfg, ep, prompt_id, cam)
                assert p.is_file()
                # Same frame count + same fps as the source video.
                src_meta = read_video_meta(
                    synthetic_dataset.root / "videos" / "chunk-000" / cam / f"episode_{ep:06d}.mp4"
                )
                out_meta = read_video_meta(p)
                assert out_meta.fps == src_meta.fps
                assert len(read_all_frames(p)) == SYNTH_FRAMES_PER_EPISODE


def test_seed_is_deterministic_per_episode_prompt(
    synthetic_dataset: SyntheticDataset, tmp_path: Path
) -> None:
    """Two runs with the same config must use the same seed for each (ep, prompt)."""

    class RecordingFakeInpainter(FakeInpainter):
        def __init__(self) -> None:
            self.seeds: list[tuple[int, int]] = []  # (call_index, seed)
            self.call_idx = 0

        def inpaint(self, frame_rgb, mask, prompt, negative_prompt, seed, **_):
            self.seeds.append((self.call_idx, seed))
            self.call_idx += 1
            return super().inpaint(frame_rgb, mask, prompt, negative_prompt, seed, **_)

    cfg = _config_for(synthetic_dataset, tmp_path)
    _prepare_prompts_and_masks(cfg)
    fake1 = RecordingFakeInpainter()
    with fake1 as i:
        stage_inpaint.run(cfg, i)
    seeds_run1 = fake1.seeds[:]

    # Wipe and re-run.
    out_root = stage_inpaint.inpainted_root(cfg)
    for p in out_root.rglob("*"):
        if p.is_file():
            p.unlink()

    fake2 = RecordingFakeInpainter()
    with fake2 as i:
        stage_inpaint.run(cfg, i)
    assert fake1.seeds == fake2.seeds == seeds_run1

    # Same seed for all frames within one (episode, prompt), distinct across (ep, prompt).
    seeds_per_frame = [s for _, s in seeds_run1]
    distinct = set(seeds_per_frame)
    assert len(distinct) == SYNTH_NUM_EPISODES * cfg.num_prompts


def test_cached_video_is_skipped(synthetic_dataset: SyntheticDataset, tmp_path: Path) -> None:
    cfg = _config_for(synthetic_dataset, tmp_path)
    _prepare_prompts_and_masks(cfg)
    fake1 = FakeInpainter()
    with fake1 as i:
        stage_inpaint.run(cfg, i)

    class CountingFakeInpainter(FakeInpainter):
        def __init__(self) -> None:
            self.n = 0

        def inpaint(self, *args, **kwargs):
            self.n += 1
            return super().inpaint(*args, **kwargs)

    fake2 = CountingFakeInpainter()
    with fake2 as i:
        results = stage_inpaint.run(cfg, i)
    assert fake2.n == 0
    assert any(r.reason == "cached" for r in results)


def test_force_recomputes(synthetic_dataset: SyntheticDataset, tmp_path: Path) -> None:
    cfg = _config_for(synthetic_dataset, tmp_path)
    _prepare_prompts_and_masks(cfg)

    class CountingFakeInpainter(FakeInpainter):
        def __init__(self) -> None:
            self.n = 0

        def inpaint(self, *args, **kwargs):
            self.n += 1
            return super().inpaint(*args, **kwargs)

    with CountingFakeInpainter() as i:
        stage_inpaint.run(cfg, i)

    fake2 = CountingFakeInpainter()
    with fake2 as i:
        stage_inpaint.run(cfg, i, force=True)
    expected_calls = (
        SYNTH_NUM_EPISODES * len(SYNTH_CAMERAS) * cfg.num_prompts * SYNTH_FRAMES_PER_EPISODE
    )
    assert fake2.n == expected_calls


def test_skipped_episode_is_dropped_from_inpaint(
    synthetic_dataset: SyntheticDataset, tmp_path: Path
) -> None:
    cfg = _config_for(synthetic_dataset, tmp_path)
    Orchestrator(cfg).run_prompts(generator=FakePromptGenerator())
    Orchestrator(cfg).run_masks(
        detector=FakeBboxDetector(return_none=True), tracker=FakeMaskTracker()
    )
    # Stage 2 marked everything as skipped → Stage 3 must do nothing.
    with FakeInpainter() as i:
        results = stage_inpaint.run(cfg, i)
    assert results == []
    assert not any(stage_inpaint.inpainted_root(cfg).rglob("*.mp4"))


def test_orchestrator_run_inpaint_with_injected_fake(
    synthetic_dataset: SyntheticDataset, tmp_path: Path
) -> None:
    cfg = _config_for(synthetic_dataset, tmp_path)
    _prepare_prompts_and_masks(cfg)
    orch = Orchestrator(cfg)
    fake = FakeInpainter()
    orch.run_inpaint(inpainter=fake)
    assert any(stage_inpaint.inpainted_root(cfg).rglob("*.mp4"))
