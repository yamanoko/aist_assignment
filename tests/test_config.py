"""Tests for AppConfig loading and VRAM profile defaults."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from lerobot_augment.config import AppConfig, VramProfile


def _write_yaml(path: Path, data: dict) -> None:
    with path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(data, fh)


def _minimal(tmp_path: Path, **overrides) -> Path:
    """Write a minimal config YAML and return its path."""
    base = {
        "input_dataset_root": str(tmp_path / "in"),
        "output_dataset_root": str(tmp_path / "out"),
        "work_dir": str(tmp_path / "work"),
    }
    base.update(overrides)
    cfg_path = tmp_path / "cfg.yaml"
    _write_yaml(cfg_path, base)
    return cfg_path


def test_low_profile_defaults_applied(tmp_path: Path) -> None:
    cfg = AppConfig.from_yaml(_minimal(tmp_path))
    assert cfg.vram_profile is VramProfile.LOW
    # CPU LLM by default in low profile
    assert cfg.models.qwen.n_gpu_layers == 0
    assert "qwen2.5-3b" in str(cfg.models.qwen.gguf_path).lower()
    # SAM2 tiny by default in low profile
    assert "tiny" in str(cfg.models.seg.sam2_ckpt).lower()
    # SD 1.5 inpainting + CPU offload in low profile
    assert cfg.inpaint.model_id == "stable-diffusion-v1-5/stable-diffusion-inpainting"
    assert cfg.inpaint.enable_model_cpu_offload is True
    assert cfg.inpaint.enable_attention_slicing is True


def test_mid_profile_defaults(tmp_path: Path) -> None:
    cfg = AppConfig.from_yaml(_minimal(tmp_path, vram_profile="mid"))
    assert cfg.vram_profile is VramProfile.MID
    assert cfg.models.qwen.n_gpu_layers == -1
    assert "qwen2.5-7b" in str(cfg.models.qwen.gguf_path).lower()
    assert "base_plus" in str(cfg.models.seg.sam2_ckpt).lower()
    assert cfg.inpaint.model_id == "stabilityai/stable-diffusion-2-inpainting"
    assert cfg.inpaint.enable_model_cpu_offload is False


def test_high_profile_defaults(tmp_path: Path) -> None:
    cfg = AppConfig.from_yaml(_minimal(tmp_path, vram_profile="high"))
    assert cfg.vram_profile is VramProfile.HIGH
    assert "large" in str(cfg.models.seg.sam2_ckpt).lower()
    assert cfg.inpaint.resolution == 768
    assert cfg.inpaint.enable_attention_slicing is False


def test_user_override_wins_over_profile_default(tmp_path: Path) -> None:
    cfg = AppConfig.from_yaml(
        _minimal(
            tmp_path,
            inpaint={"num_inference_steps": 7},
            models={"qwen": {"n_gpu_layers": 12}},
        )
    )
    # User override
    assert cfg.inpaint.num_inference_steps == 7
    assert cfg.models.qwen.n_gpu_layers == 12
    # Profile default still applies for non-overridden fields
    assert cfg.inpaint.model_id == "stable-diffusion-v1-5/stable-diffusion-inpainting"


def test_layered_yaml_files(tmp_path: Path) -> None:
    base = _minimal(tmp_path)
    override = tmp_path / "override.yaml"
    _write_yaml(override, {"vram_profile": "mid", "num_prompts": 3})
    cfg = AppConfig.from_yaml_files([base, override])
    assert cfg.vram_profile is VramProfile.MID
    assert cfg.num_prompts == 3


def test_paths_resolve_to_absolute(tmp_path: Path) -> None:
    cfg = AppConfig.from_yaml(_minimal(tmp_path))
    assert cfg.input_dataset_root.is_absolute()
    assert cfg.output_dataset_root.is_absolute()
    assert cfg.work_dir.is_absolute()
    assert cfg.models.qwen.gguf_path.is_absolute()


def test_env_var_expansion_in_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LRA_TEST_DATA", str(tmp_path / "envroot"))
    cfg_path = tmp_path / "cfg.yaml"
    _write_yaml(
        cfg_path,
        {
            "input_dataset_root": "${LRA_TEST_DATA}/in",
            "output_dataset_root": "${LRA_TEST_DATA}/out",
        },
    )
    cfg = AppConfig.from_yaml(cfg_path)
    assert cfg.input_dataset_root == (tmp_path / "envroot" / "in").resolve()


def test_required_fields_missing(tmp_path: Path) -> None:
    cfg_path = tmp_path / "cfg.yaml"
    _write_yaml(cfg_path, {"vram_profile": "low"})  # missing input/output roots
    with pytest.raises(ValidationError):
        AppConfig.from_yaml(cfg_path)


def test_unknown_field_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        AppConfig.from_yaml(_minimal(tmp_path, no_such_field="nope"))


def test_log_level_normalized_to_upper(tmp_path: Path) -> None:
    cfg = AppConfig.from_yaml(_minimal(tmp_path, log_level="debug"))
    assert cfg.log_level == "DEBUG"
