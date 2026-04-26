"""Application configuration (pydantic v2).

Single source of truth for all runtime settings. Values flow:

  YAML file(s) -> dict -> AppConfig.model_validate() -> resolved AppConfig

VRAM profile defaults (low/mid/high) are applied first; user overrides in
later YAML layers replace individual fields. All paths are normalized via
utils.paths.expand() so that:
  * environment variables (${VAR}, ${VAR:-default}) are expanded,
  * relative paths resolve against the repository root,
  * no machine-specific absolute paths leak into the codebase.
"""

from __future__ import annotations

from copy import deepcopy
from enum import Enum
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .utils.paths import expand


class VramProfile(str, Enum):
    LOW = "low"
    MID = "mid"
    HIGH = "high"


class QwenConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    gguf_path: Path
    n_ctx: int = 4096
    n_gpu_layers: int = -1  # -1: all on GPU; 0: pure CPU


class SegConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    grounding_dino_id: str = "IDEA-Research/grounding-dino-tiny"
    sam2_ckpt: Path
    sam2_config: str
    box_thr: float = 0.30
    text_thr: float = 0.25
    sam2_chunk_frames: int = 32
    empty_mask_skip_ratio: float = 0.5  # if >50% of frames have empty masks, skip episode


class InpaintConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model_id: str
    num_inference_steps: int = 30
    guidance_scale: float = 7.5
    erode_px: int = 3
    resolution: int = 512
    enable_attention_slicing: bool = True
    enable_vae_slicing: bool = True
    enable_vae_tiling: bool = False
    enable_model_cpu_offload: bool = False
    enable_xformers: bool = False


class ModelsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model_dir: Path = Path("models")
    qwen: QwenConfig
    seg: SegConfig


class StageRangeConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    max_episodes: int | None = None
    cameras: list[str] | None = None


# ----- Profile defaults ---------------------------------------------------- #


def _profile_defaults(profile: VramProfile) -> dict[str, Any]:
    """Defaults for `models` and `inpaint` for the given VRAM profile."""
    if profile is VramProfile.LOW:
        return {
            "models": {
                "model_dir": "models",
                "qwen": {
                    # Qwen2.5-3B Q4_K_M is a single-file GGUF (~2.1 GB).
                    "gguf_path": "models/llm/qwen2.5-3b-instruct-q4_k_m.gguf",
                    "n_ctx": 4096,
                    "n_gpu_layers": 0,  # CPU LLM keeps GPU free for SD/SAM2
                },
                "seg": {
                    "grounding_dino_id": "IDEA-Research/grounding-dino-tiny",
                    "sam2_ckpt": "models/sam2/sam2.1_hiera_tiny.pt",
                    "sam2_config": "configs/sam2.1/sam2.1_hiera_t.yaml",
                    "sam2_chunk_frames": 16,
                },
            },
            "inpaint": {
                # NOTE: the original "runwayml/stable-diffusion-inpainting" repo
                # was taken down by Runway in 2024. The community-maintained
                # canonical mirror lives under the stable-diffusion-v1-5 org.
                "model_id": "stable-diffusion-v1-5/stable-diffusion-inpainting",
                "num_inference_steps": 20,
                "guidance_scale": 7.5,
                "erode_px": 3,
                "resolution": 512,
                "enable_attention_slicing": True,
                "enable_vae_slicing": True,
                "enable_model_cpu_offload": True,
            },
        }
    if profile is VramProfile.MID:
        return {
            "models": {
                "model_dir": "models",
                "qwen": {
                    # Qwen2.5-7B Q4_K_M is split into 2 parts on HF; we point at
                    # part 1 — llama.cpp auto-discovers the rest in the same dir.
                    "gguf_path": "models/llm/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf",
                    "n_ctx": 4096,
                    "n_gpu_layers": -1,
                },
                "seg": {
                    "grounding_dino_id": "IDEA-Research/grounding-dino-tiny",
                    "sam2_ckpt": "models/sam2/sam2.1_hiera_base_plus.pt",
                    "sam2_config": "configs/sam2.1/sam2.1_hiera_b+.yaml",
                    "sam2_chunk_frames": 32,
                },
            },
            "inpaint": {
                "model_id": "stabilityai/stable-diffusion-2-inpainting",
                "num_inference_steps": 30,
                "guidance_scale": 7.5,
                "erode_px": 3,
                "resolution": 512,
                "enable_attention_slicing": True,
                "enable_vae_slicing": True,
            },
        }
    # HIGH
    return {
        "models": {
            "model_dir": "models",
            "qwen": {
                # Qwen2.5-7B Q5_K_M is also split into 2 parts (~5.4 GB total).
                "gguf_path": "models/llm/qwen2.5-7b-instruct-q5_k_m-00001-of-00002.gguf",
                "n_ctx": 8192,
                "n_gpu_layers": -1,
            },
            "seg": {
                "grounding_dino_id": "IDEA-Research/grounding-dino-tiny",
                "sam2_ckpt": "models/sam2/sam2.1_hiera_large.pt",
                "sam2_config": "configs/sam2.1/sam2.1_hiera_l.yaml",
                "sam2_chunk_frames": 64,
            },
        },
        "inpaint": {
            "model_id": "stabilityai/stable-diffusion-2-inpainting",
            "num_inference_steps": 30,
            "guidance_scale": 7.5,
            "erode_px": 3,
            "resolution": 768,
            "enable_attention_slicing": False,
            "enable_vae_slicing": False,
        },
    }


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge *override* into a deep copy of *base*."""
    out = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


# ----- AppConfig ----------------------------------------------------------- #


class AppConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    input_dataset_root: Path
    output_dataset_root: Path
    work_dir: Path = Path("work")

    target_object_text: str = "white paper cup"
    num_prompts: int = Field(default=5, ge=1, le=64)
    seed: int = 42

    vram_profile: VramProfile = VramProfile.LOW

    range: StageRangeConfig = StageRangeConfig()

    models: ModelsConfig
    inpaint: InpaintConfig

    log_level: str = "INFO"

    @field_validator("log_level")
    @classmethod
    def _upper_log_level(cls, v: str) -> str:
        return v.upper()

    @model_validator(mode="after")
    def _resolve_paths(self) -> AppConfig:
        # All path-like fields go through expand() so the same YAML works on
        # both Windows and Linux without machine-specific absolute paths.
        object.__setattr__(self, "input_dataset_root", expand(self.input_dataset_root))
        object.__setattr__(self, "output_dataset_root", expand(self.output_dataset_root))
        object.__setattr__(self, "work_dir", expand(self.work_dir))
        object.__setattr__(self.models, "model_dir", expand(self.models.model_dir))
        object.__setattr__(self.models.qwen, "gguf_path", expand(self.models.qwen.gguf_path))
        object.__setattr__(self.models.seg, "sam2_ckpt", expand(self.models.seg.sam2_ckpt))
        return self

    # ---- Loaders --------------------------------------------------------- #

    @classmethod
    def from_yaml_files(cls, paths: list[Path]) -> AppConfig:
        """Load and layer multiple YAML files (later overrides earlier).

        Profile defaults are injected based on the merged `vram_profile`
        before the final pydantic validation. Per-field user overrides win.
        """
        merged: dict[str, Any] = {}
        for path in paths:
            with path.open(encoding="utf-8") as fh:
                layer = yaml.safe_load(fh) or {}
            if not isinstance(layer, dict):
                raise ValueError(f"Top-level YAML in {path} must be a mapping, got {type(layer)}")
            merged = _deep_merge(merged, layer)

        profile_name = merged.get("vram_profile", "low")
        profile = VramProfile(profile_name)
        defaults = _profile_defaults(profile)
        with_defaults = _deep_merge(defaults, merged)
        return cls.model_validate(with_defaults)

    @classmethod
    def from_yaml(cls, path: Path) -> AppConfig:
        return cls.from_yaml_files([path])
