"""Fetch the model weights this project needs.

Usage::

    python scripts/download_models.py --profile low
    python scripts/download_models.py --profile low --check
    python scripts/download_models.py --profile mid --component qwen,sam2

Components are addressed by short name:

    qwen      - Qwen2.5-Instruct GGUF (llama-cpp)
    sam2      - SAM2.1 hiera checkpoint (.pt)
    grounding - GroundingDINO via HuggingFace transformers cache
    sd        - Stable Diffusion inpainting via HuggingFace diffusers cache

The downloader is profile-aware so a 6 GB-VRAM machine doesn't have to pull
the 7B Qwen weights it would never use. The --check mode only verifies
local presence (no downloads, no network beyond what HuggingFace might do
implicitly when materializing snapshot paths; pass HF_HUB_OFFLINE=1 to make
it strictly local).
"""

from __future__ import annotations

import argparse
import contextlib
import re
import sys
from collections.abc import Iterable
from pathlib import Path

# Make `src/` importable when running this script from a checkout without an install.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from lerobot_augment.config import VramProfile, _profile_defaults  # noqa: E402
from lerobot_augment.utils.paths import expand  # noqa: E402

ALL_COMPONENTS = ("qwen", "sam2", "grounding", "sd")


# ---- Per-profile asset descriptors ---------------------------------------- #


_QWEN_FILENAME_MULTIPART_RE = re.compile(r"^(?P<base>.+)-(?P<idx>\d{5})-of-(?P<total>\d{5})\.gguf$")


def _qwen_multipart_filenames(filename: str) -> list[str]:
    """If *filename* looks like ``...-NNNNN-of-MMMMM.gguf``, expand to all parts."""
    m = _QWEN_FILENAME_MULTIPART_RE.match(filename)
    if not m:
        return [filename]
    base = m.group("base")
    total = int(m.group("total"))
    return [f"{base}-{i:05d}-of-{total:05d}.gguf" for i in range(1, total + 1)]


def _profile_assets(profile: VramProfile) -> dict:
    """Concrete download targets for a given VRAM profile.

    We re-use AppConfig's profile defaults to stay consistent with what the
    pipeline actually loads at runtime.
    """
    defaults = _profile_defaults(profile)
    qwen_gguf_path = defaults["models"]["qwen"]["gguf_path"]
    sam2_ckpt_path = defaults["models"]["seg"]["sam2_ckpt"]
    grounding_id = defaults["models"]["seg"]["grounding_dino_id"]
    sd_id = defaults["inpaint"]["model_id"]

    # Map ckpt filenames to (HF repo, filename in that repo).
    sam2_filename = Path(sam2_ckpt_path).name
    sam2_hf_repo = {
        "sam2.1_hiera_tiny.pt": "facebook/sam2.1-hiera-tiny",
        "sam2.1_hiera_small.pt": "facebook/sam2.1-hiera-small",
        "sam2.1_hiera_base_plus.pt": "facebook/sam2.1-hiera-base-plus",
        "sam2.1_hiera_large.pt": "facebook/sam2.1-hiera-large",
    }.get(sam2_filename)

    qwen_filename = Path(qwen_gguf_path).name
    if "qwen2.5-3b" in qwen_filename.lower():
        qwen_repo = "Qwen/Qwen2.5-3B-Instruct-GGUF"
    else:
        qwen_repo = "Qwen/Qwen2.5-7B-Instruct-GGUF"

    # Some Qwen quants are split into multiple GGUF parts on HF; we must fetch
    # all parts but the pipeline only needs to be pointed at part 1
    # (llama.cpp auto-loads the rest from the same directory).
    qwen_filenames = _qwen_multipart_filenames(qwen_filename)
    qwen_dir = Path(qwen_gguf_path).parent

    return {
        "qwen": {
            "type": "hf_files",
            "repo": qwen_repo,
            "filenames": qwen_filenames,
            "dest_dir": qwen_dir,
            "dest_path": qwen_gguf_path,  # the entry-point file to verify in --check
        },
        "sam2": {
            "type": "hf_file",
            "repo": sam2_hf_repo,
            "filename": sam2_filename,
            "dest_path": sam2_ckpt_path,
        },
        "grounding": {
            "type": "hf_snapshot",
            "repo": grounding_id,
        },
        "sd": {
            "type": "hf_snapshot",
            "repo": sd_id,
        },
    }


# ---- Downloaders ---------------------------------------------------------- #


def _download_hf_file(repo: str, filename: str, dest_path: Path) -> Path:
    from huggingface_hub import hf_hub_download

    if dest_path.is_file():
        return dest_path
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"  downloading {repo}/{filename} -> {dest_path}")
    fetched = hf_hub_download(repo_id=repo, filename=filename, local_dir=dest_path.parent)
    fetched_path = Path(fetched)
    if fetched_path != dest_path:
        # In case the file lands at a different name, normalize.
        with contextlib.suppress(OSError):
            fetched_path.replace(dest_path)
    return dest_path


def _download_hf_files(repo: str, filenames: list[str], dest_dir: Path) -> list[Path]:
    """Download a list of files from *repo* into *dest_dir* keeping their names."""
    out: list[Path] = []
    dest_dir.mkdir(parents=True, exist_ok=True)
    for fname in filenames:
        target = dest_dir / fname
        out.append(_download_hf_file(repo, fname, target))
    return out


def _download_hf_snapshot(repo: str) -> Path:
    """Fetch a model repo into the HF cache. Returns the local snapshot dir."""
    from huggingface_hub import snapshot_download

    print(f"  downloading snapshot {repo}")
    return Path(snapshot_download(repo_id=repo))


# ---- Check ---------------------------------------------------------------- #


def _check_spec(spec: dict) -> tuple[bool, str]:
    kind = spec["type"]
    if kind == "hf_file":
        dest = expand(spec["dest_path"])
        if dest.is_file():
            return True, f"OK    {dest}"
        return False, f"MISS  {dest}"
    if kind == "hf_files":
        dest_dir = expand(spec["dest_dir"])
        missing = [f for f in spec["filenames"] if not (dest_dir / f).is_file()]
        if not missing:
            return True, f"OK    {dest_dir} ({len(spec['filenames'])} parts)"
        return False, f"MISS  {dest_dir}: missing {missing}"
    # hf_snapshot: try to resolve from the local cache without hitting the network.
    try:
        from huggingface_hub import snapshot_download

        path = snapshot_download(repo_id=spec["repo"], local_files_only=True)
        return True, f"OK    snapshot {spec['repo']} -> {path}"
    except Exception:
        return False, f"MISS  snapshot {spec['repo']} (run without --check to fetch)"


# ---- CLI ------------------------------------------------------------------ #


def _parse_components(value: str) -> list[str]:
    parts = [p.strip() for p in value.split(",") if p.strip()]
    bad = [p for p in parts if p not in ALL_COMPONENTS]
    if bad:
        raise argparse.ArgumentTypeError(f"unknown component(s): {bad}. valid: {ALL_COMPONENTS}")
    return parts


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile", choices=[v.value for v in VramProfile], default="low")
    p.add_argument(
        "--component",
        type=_parse_components,
        default=list(ALL_COMPONENTS),
        help=f"comma-separated subset of {ALL_COMPONENTS}",
    )
    p.add_argument("--check", action="store_true", help="verify presence only; no download")
    args = p.parse_args(argv)

    profile = VramProfile(args.profile)
    assets = _profile_assets(profile)

    targets: Iterable[str] = args.component
    print(f"profile: {profile.value}; components: {list(targets)}")

    if args.check:
        all_ok = True
        for name in targets:
            spec = assets[name]
            ok, msg = _check_spec(spec)
            print(f"  [{name:9}] {msg}")
            all_ok = all_ok and ok
        return 0 if all_ok else 1

    # Download mode.
    try:
        import huggingface_hub  # noqa: F401
    except ImportError:
        print(
            "error: huggingface_hub is not installed. "
            "Install ML extras first: pip install -e '.[ml]'",
            file=sys.stderr,
        )
        return 2

    for name in targets:
        spec = assets[name]
        print(f"[{name}]")
        if spec["type"] == "hf_file":
            dest = expand(spec["dest_path"])
            _download_hf_file(spec["repo"], spec["filename"], dest)
        elif spec["type"] == "hf_files":
            dest_dir = expand(spec["dest_dir"])
            _download_hf_files(spec["repo"], spec["filenames"], dest_dir)
        else:
            _download_hf_snapshot(spec["repo"])
    print("done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
