"""Tests for pipeline/stage_assemble.py and the full E2E with Fakes."""

from __future__ import annotations

from pathlib import Path

import yaml

from lerobot_augment.config import AppConfig
from lerobot_augment.dataset.lerobot_v2 import LeRobotV2Reader
from lerobot_augment.dataset.parquet_io import read_episode_table
from lerobot_augment.dataset.video_io import read_all_frames, read_video_meta
from lerobot_augment.pipeline import stage_assemble, stage_inpaint
from lerobot_augment.pipeline.orchestrator import Orchestrator
from lerobot_augment.pipeline.stage_assemble import _augmented_task_text
from lerobot_augment.prompts.base import Prompt

from .conftest import (
    SYNTH_CAMERAS,
    SYNTH_FRAMES_PER_EPISODE,
    SYNTH_NUM_EPISODES,
    SYNTH_TASKS,
    SyntheticDataset,
)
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


def _run_stages_1_to_3(cfg: AppConfig) -> None:
    orch = Orchestrator(cfg)
    orch.run_prompts(generator=FakePromptGenerator())
    orch.run_masks(detector=FakeBboxDetector(), tracker=FakeMaskTracker())
    orch.run_inpaint(inpainter=FakeInpainter())


# --- Helpers --------------------------------------------------------------- #


def test_augmented_task_text_substitutes_source_object() -> None:
    p = Prompt(
        prompt_id=0,
        label="kraft_brown_paper_cup",
        positive="...",
        negative="",
        source_object="white paper cup",
    )
    out = _augmented_task_text("pick up the white paper cup", p)
    assert out == "pick up the kraft brown paper cup"


def test_augmented_task_text_falls_back_when_no_match() -> None:
    p = Prompt(prompt_id=1, label="red_plastic", positive="...", negative="", source_object="cup")
    out = _augmented_task_text("perform the action", p)
    assert "augmented: red plastic" in out


# --- Stage 4 happy path ---------------------------------------------------- #


def test_assemble_creates_augmented_dataset(
    synthetic_dataset: SyntheticDataset, tmp_path: Path
) -> None:
    cfg = _config_for(synthetic_dataset, tmp_path, num_prompts=2)
    _run_stages_1_to_3(cfg)
    summary = stage_assemble.run(cfg)

    expected_aug = SYNTH_NUM_EPISODES * cfg.num_prompts
    assert summary.n_source_episodes == SYNTH_NUM_EPISODES
    assert summary.n_augmented_episodes == expected_aug
    assert summary.n_videos_copied == expected_aug * len(SYNTH_CAMERAS)
    assert summary.n_skipped == 0

    # Read back the output dataset and assert totals match (AC-02, AC-03).
    out_reader = LeRobotV2Reader(cfg.output_dataset_root)
    info = out_reader.info
    total_eps = SYNTH_NUM_EPISODES + expected_aug
    assert info["total_episodes"] == total_eps
    assert info["total_frames"] == total_eps * SYNTH_FRAMES_PER_EPISODE
    assert info["total_videos"] == total_eps * len(SYNTH_CAMERAS)
    assert info["total_tasks"] >= 1 + cfg.num_prompts  # original + at least one per prompt

    # Every episode in the augmented dataset must have its parquet + mp4(s) on disk.
    for ep in out_reader.episodes():
        assert out_reader.parquet_path(ep.episode_index).is_file()
        for cam in out_reader.cameras:
            assert out_reader.video_path(ep.episode_index, cam).is_file()


def test_augmented_parquet_payload_matches_source(
    synthetic_dataset: SyntheticDataset, tmp_path: Path
) -> None:
    """AC-04: state/action/frame_index/timestamp byte-identical to the source."""
    cfg = _config_for(synthetic_dataset, tmp_path, num_prompts=1)
    _run_stages_1_to_3(cfg)
    stage_assemble.run(cfg)

    src = LeRobotV2Reader(cfg.input_dataset_root)
    out = LeRobotV2Reader(cfg.output_dataset_root)

    # The augmented episodes start right after the source ones.
    aug_indices = [e.episode_index for e in out.episodes() if e.episode_index >= SYNTH_NUM_EPISODES]
    assert len(aug_indices) == SYNTH_NUM_EPISODES * cfg.num_prompts

    # Pair each augmented episode back to its (presumed) source.
    for src_ep in src.episodes():
        # With num_prompts=1, augmented index = SYNTH_NUM_EPISODES + src_ep.episode_index
        aug_idx = SYNTH_NUM_EPISODES + src_ep.episode_index
        src_table = read_episode_table(src.parquet_path(src_ep.episode_index))
        aug_table = read_episode_table(out.parquet_path(aug_idx))
        for col in ("frame_index", "timestamp", "observation.state", "action", "next.done"):
            assert aug_table.column(col).equals(src_table.column(col)), col


def test_augmented_video_metadata_matches_source(
    synthetic_dataset: SyntheticDataset, tmp_path: Path
) -> None:
    """AC-05: same fps and same frame count as the source video."""
    cfg = _config_for(synthetic_dataset, tmp_path, num_prompts=1)
    _run_stages_1_to_3(cfg)
    stage_assemble.run(cfg)

    src = LeRobotV2Reader(cfg.input_dataset_root)
    out = LeRobotV2Reader(cfg.output_dataset_root)
    cam = SYNTH_CAMERAS[0]

    for src_ep in src.episodes():
        aug_idx = SYNTH_NUM_EPISODES + src_ep.episode_index
        src_meta = read_video_meta(src.video_path(src_ep.episode_index, cam))
        aug_meta = read_video_meta(out.video_path(aug_idx, cam))
        assert aug_meta.fps == src_meta.fps
        assert aug_meta.width == src_meta.width
        assert aug_meta.height == src_meta.height
        # Frame count: imageio's nframes can be -1 for some containers; check by decode.
        assert len(read_all_frames(out.video_path(aug_idx, cam))) == SYNTH_FRAMES_PER_EPISODE


def test_augmented_task_appears_in_tasks_jsonl(
    synthetic_dataset: SyntheticDataset, tmp_path: Path
) -> None:
    cfg = _config_for(synthetic_dataset, tmp_path, num_prompts=2)
    _run_stages_1_to_3(cfg)
    stage_assemble.run(cfg)

    out = LeRobotV2Reader(cfg.output_dataset_root)
    # Original tasks preserved.
    assert SYNTH_TASKS[0] in out.task_to_index
    # Augmented tasks added.
    aug_task_strings = [t.task for t in out.tasks_list if t.task != SYNTH_TASKS[0]]
    assert len(aug_task_strings) >= cfg.num_prompts


def test_skipped_source_episode_not_augmented(
    synthetic_dataset: SyntheticDataset, tmp_path: Path
) -> None:
    """If Stage 2 marked an episode skipped, Stage 4 must not create augmented copies of it."""
    cfg = _config_for(synthetic_dataset, tmp_path, num_prompts=1)
    orch = Orchestrator(cfg)
    orch.run_prompts(generator=FakePromptGenerator())
    # First episode: bbox not found ⇒ Stage 2 skips it.
    # Use a custom detector returning None only for episode 0.
    call_counter = {"n": 0}

    class HalfFailingDetector(FakeBboxDetector):
        def detect(self, frame_rgb, text, **_):
            call_counter["n"] += 1
            # First episode is processed first → first call corresponds to ep 0 / cam 0.
            if call_counter["n"] == 1:
                return None
            return super().detect(frame_rgb, text, **_)

    orch.run_masks(detector=HalfFailingDetector(), tracker=FakeMaskTracker())
    orch.run_inpaint(inpainter=FakeInpainter())
    summary = stage_assemble.run(cfg)

    assert summary.n_skipped == 1
    # Only episode 1 should have been augmented (1 ep * 1 prompt).
    assert summary.n_augmented_episodes == 1

    out = LeRobotV2Reader(cfg.output_dataset_root)
    aug_indices = [e.episode_index for e in out.episodes() if e.episode_index >= SYNTH_NUM_EPISODES]
    assert len(aug_indices) == 1


def test_assemble_skips_when_inpainted_video_missing(
    synthetic_dataset: SyntheticDataset, tmp_path: Path
) -> None:
    cfg = _config_for(synthetic_dataset, tmp_path, num_prompts=1)
    _run_stages_1_to_3(cfg)
    # Manually delete one inpainted mp4 so the assembler sees an incomplete (ep, prompt).
    target_mp4 = stage_inpaint.video_destination(cfg, 0, 0, SYNTH_CAMERAS[0])
    target_mp4.unlink()

    summary = stage_assemble.run(cfg)
    # ep 0 dropped, ep 1 still augments → 1 augmented episode.
    assert summary.n_augmented_episodes == 1


def test_assemble_does_not_mutate_input(
    synthetic_dataset: SyntheticDataset, tmp_path: Path
) -> None:
    cfg = _config_for(synthetic_dataset, tmp_path)
    src = LeRobotV2Reader(cfg.input_dataset_root)
    info_before = dict(src.info)

    _run_stages_1_to_3(cfg)
    stage_assemble.run(cfg)

    src2 = LeRobotV2Reader(cfg.input_dataset_root)
    assert src2.info == info_before  # input dataset untouched
    assert len(list(src2.episodes())) == SYNTH_NUM_EPISODES


# --- Full E2E via Orchestrator -------------------------------------------- #


def test_orchestrator_run_all_via_fakes(
    synthetic_dataset: SyntheticDataset, tmp_path: Path
) -> None:
    """Full Stage 1→4 with all Fakes injected; verifies orchestration wiring."""
    cfg = _config_for(synthetic_dataset, tmp_path, num_prompts=2)
    orch = Orchestrator(cfg)
    orch.run_prompts(generator=FakePromptGenerator())
    orch.run_masks(detector=FakeBboxDetector(), tracker=FakeMaskTracker())
    orch.run_inpaint(inpainter=FakeInpainter())
    orch.run_assemble()

    out = LeRobotV2Reader(cfg.output_dataset_root)
    expected_total = SYNTH_NUM_EPISODES * (1 + cfg.num_prompts)
    assert out.info["total_episodes"] == expected_total
