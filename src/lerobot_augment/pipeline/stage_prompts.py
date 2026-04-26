"""Stage 1: produce ``work/prompts.json``.

The generator is injected so this module stays trivially testable with a
fake — see :class:`tests.test_stage_prompts.FakePromptGenerator`. The on-disk
JSON layout is just a list of :class:`Prompt` dicts so a human can review and
edit it between Stage 1 and Stage 3 (see US-02).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from ..config import AppConfig
from ..prompts.base import Prompt, PromptGenerator
from ..utils.paths import ensure_dir

logger = logging.getLogger(__name__)

PROMPTS_FILENAME = "prompts.json"


def prompts_path(cfg: AppConfig) -> Path:
    return cfg.work_dir / PROMPTS_FILENAME


def load_prompts(cfg: AppConfig) -> list[Prompt]:
    """Read ``work/prompts.json`` back into Prompt objects."""
    path = prompts_path(cfg)
    with path.open(encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, list):
        raise ValueError(f"{path} must contain a JSON array")
    return [Prompt.from_dict(item) for item in data]


def save_prompts(cfg: AppConfig, prompts: list[Prompt]) -> Path:
    path = prompts_path(cfg)
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as fh:
        json.dump([p.to_dict() for p in prompts], fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    return path


def run(cfg: AppConfig, generator: PromptGenerator, *, force: bool = False) -> list[Prompt]:
    """Generate (or load cached) prompts and write them to ``work/prompts.json``.

    Parameters
    ----------
    generator:
        Any :class:`PromptGenerator`. Caller is responsible for entering the
        context manager (so we can leave generator lifecycle to the orchestrator).
    force:
        If True, regenerate even when ``work/prompts.json`` already exists.
    """
    path = prompts_path(cfg)
    if path.is_file() and not force:
        cached = load_prompts(cfg)
        logger.info(
            "stage_prompts_cached",
            extra={"path": str(path), "count": len(cached)},
        )
        return cached

    logger.info(
        "stage_prompts_generating",
        extra={
            "target": cfg.target_object_text,
            "num": cfg.num_prompts,
            "seed": cfg.seed,
        },
    )
    prompts = generator.generate(
        target_object=cfg.target_object_text,
        num=cfg.num_prompts,
        seed=cfg.seed,
    )
    if len(prompts) != cfg.num_prompts:
        logger.warning(
            "stage_prompts_count_mismatch",
            extra={"requested": cfg.num_prompts, "got": len(prompts)},
        )
    save_prompts(cfg, prompts)
    logger.info("stage_prompts_done", extra={"path": str(path), "count": len(prompts)})
    return prompts
