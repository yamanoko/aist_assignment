"""Tests for prompts/base.py + pipeline/stage_prompts.py (Fake-injected)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from lerobot_augment.config import AppConfig
from lerobot_augment.pipeline import stage_prompts
from lerobot_augment.pipeline.orchestrator import Orchestrator
from lerobot_augment.prompts.base import Prompt, fallback_prompts
from lerobot_augment.prompts.qwen_llamacpp import (
    _extract_first_json_array,
    _parse_response,
    _strip_code_fences,
)

from .fakes import FakePromptGenerator


def _config(tmp_path: Path, *, num_prompts: int = 3, target: str = "white paper cup") -> AppConfig:
    cfg_path = tmp_path / "cfg.yaml"
    with cfg_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(
            {
                "input_dataset_root": str(tmp_path / "in"),
                "output_dataset_root": str(tmp_path / "out"),
                "work_dir": str(tmp_path / "work"),
                "target_object_text": target,
                "num_prompts": num_prompts,
            },
            fh,
        )
    return AppConfig.from_yaml(cfg_path)


# --- Prompt object round-trip --------------------------------------------- #


def test_prompt_dict_roundtrip() -> None:
    p = Prompt(prompt_id=2, label="foo", positive="pos", negative="neg", source_object="cup")
    assert Prompt.from_dict(p.to_dict()) == p


# --- Fallback templates --------------------------------------------------- #


def test_fallback_prompts_count_and_uniqueness() -> None:
    out = fallback_prompts("white paper cup", 5)
    assert len(out) == 5
    assert all(isinstance(p, Prompt) for p in out)
    assert all(p.prompt_id == i for i, p in enumerate(out))
    # First N labels (within template list size) should be unique.
    assert len({p.label for p in out}) == 5
    # Source object must be threaded through to every prompt.
    assert all(p.source_object == "white paper cup" for p in out)


def test_fallback_prompts_zero_count() -> None:
    assert fallback_prompts("anything", 0) == []


def test_fallback_prompts_wrap_when_exceeding_template_length() -> None:
    # Internal template list is only ~8 long; asking for more should wrap, not crash.
    out = fallback_prompts("cup", 20)
    assert len(out) == 20
    assert all(p.positive for p in out)


# --- LLM output parsing --------------------------------------------------- #


def test_strip_code_fences() -> None:
    assert _strip_code_fences("```json\n[1,2,3]\n```") == "[1,2,3]"
    assert _strip_code_fences("```\nfoo\n```") == "foo"
    assert _strip_code_fences("plain text") == "plain text"


def test_extract_first_json_array() -> None:
    assert _extract_first_json_array("noise [1,2,3] tail") == "[1,2,3]"
    assert _extract_first_json_array("[[1,2],[3,4]] trailing") == "[[1,2],[3,4]]"
    assert _extract_first_json_array("nothing here") is None


def test_parse_response_happy_path() -> None:
    raw = """```json
    [
      {"label": "kraft brown cup", "positive": "a kraft brown cup", "negative": "blurry"},
      {"label": "red plastic", "positive": "a red plastic cup", "negative": "blurry"}
    ]
    ```"""
    prompts = _parse_response(raw, "white paper cup", 2)
    assert prompts is not None
    assert [p.label for p in prompts] == ["kraft_brown_cup", "red_plastic"]
    assert all(p.source_object == "white paper cup" for p in prompts)


def test_parse_response_rejects_too_few_items() -> None:
    raw = '[{"label":"only","positive":"only one","negative":""}]'
    assert _parse_response(raw, "cup", 3) is None


def test_parse_response_rejects_missing_keys() -> None:
    raw = '[{"label":"x"},{"label":"y"}]'
    assert _parse_response(raw, "cup", 2) is None


def test_parse_response_rejects_invalid_json() -> None:
    assert _parse_response("not json", "cup", 1) is None
    assert _parse_response("", "cup", 1) is None


# --- stage_prompts.run ----------------------------------------------------- #


def test_stage_prompts_writes_file_and_returns_prompts(tmp_path: Path) -> None:
    cfg = _config(tmp_path, num_prompts=3)
    fake = FakePromptGenerator()
    with fake:
        prompts = stage_prompts.run(cfg, fake, force=False)
    assert len(prompts) == 3
    assert (cfg.work_dir / "prompts.json").is_file()
    on_disk = json.loads((cfg.work_dir / "prompts.json").read_text(encoding="utf-8"))
    assert len(on_disk) == 3
    assert on_disk[0]["source_object"] == "white paper cup"


def test_stage_prompts_uses_cache_when_present(tmp_path: Path) -> None:
    cfg = _config(tmp_path, num_prompts=3)
    fake = FakePromptGenerator()
    with fake:
        stage_prompts.run(cfg, fake)
    assert len(fake.calls) == 1
    # Second run with the same cache should not call the generator again.
    fake2 = FakePromptGenerator()
    with fake2:
        cached = stage_prompts.run(cfg, fake2)
    assert fake2.calls == []
    assert len(cached) == 3


def test_stage_prompts_force_regenerates(tmp_path: Path) -> None:
    cfg = _config(tmp_path, num_prompts=2)
    with FakePromptGenerator() as gen:
        stage_prompts.run(cfg, gen)
    fake2 = FakePromptGenerator()
    with fake2:
        stage_prompts.run(cfg, fake2, force=True)
    assert fake2.calls == [("white paper cup", 2, 42)]


def test_stage_prompts_count_mismatch_logs_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    class TruncatingFake(FakePromptGenerator):
        def generate(self, target_object: str, num: int, seed: int) -> list[Prompt]:
            return super().generate(target_object, max(num - 1, 0), seed)

    cfg = _config(tmp_path, num_prompts=4)
    with caplog.at_level("WARNING"), TruncatingFake() as gen:
        prompts = stage_prompts.run(cfg, gen)
    assert len(prompts) == 3
    assert any("count_mismatch" in r.message for r in caplog.records)


def test_load_prompts_round_trip(tmp_path: Path) -> None:
    cfg = _config(tmp_path, num_prompts=2)
    with FakePromptGenerator() as gen:
        written = stage_prompts.run(cfg, gen)
    loaded = stage_prompts.load_prompts(cfg)
    assert loaded == written


# --- Orchestrator wiring (Fake injected) ---------------------------------- #


def test_orchestrator_run_prompts_with_injected_fake(tmp_path: Path) -> None:
    cfg = _config(tmp_path, num_prompts=2)
    orch = Orchestrator(cfg)
    fake = FakePromptGenerator()
    orch.run_prompts(generator=fake)
    assert (cfg.work_dir / "prompts.json").is_file()
    assert len(fake.calls) == 1
