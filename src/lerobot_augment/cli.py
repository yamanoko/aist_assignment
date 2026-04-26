"""Command-line entry point.

Subcommands:
  prompts   - Stage 1: generate augmentation prompts via local LLM.
  masks     - Stage 2: detect target object and track masks across frames.
  inpaint   - Stage 3: inpaint each frame and re-encode videos.
  assemble  - Stage 4: copy original dataset and append augmented episodes.
  run       - Run all four stages in order.

Implementation note: the orchestrator and stage functions are imported
lazily inside each subcommand so that `--help` works without pulling in
heavy ML dependencies (torch, diffusers, etc).
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from . import __version__

logger = logging.getLogger(__name__)


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--config",
        action="append",
        required=True,
        type=Path,
        help="Path to a YAML config file. May be passed multiple times; later files override earlier ones.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Ignore cached intermediate artifacts and recompute this stage.",
    )
    parser.add_argument(
        "--log-level",
        default=None,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Override log level from config.",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lerobot-augment",
        description="GenAug/ROSIE-style visual augmentation for LeRobot v2 datasets.",
    )
    parser.add_argument("--version", action="version", version=f"lerobot-augment {__version__}")
    sub = parser.add_subparsers(dest="command", required=True, metavar="<command>")

    for name, help_text in (
        ("prompts", "Stage 1: generate augmentation prompts via local LLM."),
        ("masks", "Stage 2: detect target object and track masks across frames."),
        ("inpaint", "Stage 3: inpaint each frame and re-encode videos."),
        ("assemble", "Stage 4: copy original dataset and append augmented episodes."),
        ("run", "Run all four stages in order."),
    ):
        sp = sub.add_parser(name, help=help_text, description=help_text)
        _add_common(sp)
    return parser


def _load_config_and_logging(args: argparse.Namespace):
    # Lazy imports so --help stays cheap.
    from .config import AppConfig
    from .utils.logging import setup_logging

    cfg = AppConfig.from_yaml_files(list(args.config))
    log_level = args.log_level or cfg.log_level
    jsonl_path = cfg.work_dir / "run.jsonl"
    setup_logging(level=log_level, jsonl_path=jsonl_path)
    logger.info(
        "config_loaded",
        extra={
            "vram_profile": cfg.vram_profile.value,
            "input": str(cfg.input_dataset_root),
            "output": str(cfg.output_dataset_root),
            "work_dir": str(cfg.work_dir),
        },
    )
    return cfg


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        cfg = _load_config_and_logging(args)
    except FileNotFoundError as e:
        print(f"error: config file not found: {e}", file=sys.stderr)
        return 2
    except Exception as e:
        print(f"error: failed to load config: {e}", file=sys.stderr)
        return 2

    # Stage modules are imported lazily inside the orchestrator so that
    # subcommands like `prompts` don't pay the cost of importing diffusers.
    from .pipeline.orchestrator import Orchestrator

    orchestrator = Orchestrator(cfg, force=args.force)
    dispatch = {
        "prompts": orchestrator.run_prompts,
        "masks": orchestrator.run_masks,
        "inpaint": orchestrator.run_inpaint,
        "assemble": orchestrator.run_assemble,
        "run": orchestrator.run_all,
    }
    try:
        dispatch[args.command]()
    except KeyboardInterrupt:
        logger.warning("interrupted by user")
        return 130
    except Exception:
        logger.exception("stage failed")
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
