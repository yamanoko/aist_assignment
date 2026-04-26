"""Cross-platform path helpers.

All path manipulation in this project flows through this module so that:
  * we never embed absolute machine-specific paths,
  * environment variables in config strings are expanded portably,
  * relative paths resolve against the repository root, not CWD,
  * we have one place to enforce path-traversal safety.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path

# ${VAR:-default} is supported in addition to ${VAR}, mirroring shell semantics.
_ENV_VAR_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


@lru_cache(maxsize=1)
def repo_root() -> Path:
    """Return the repository root (the directory that contains pyproject.toml).

    Walks up from this file until pyproject.toml is found. Falls back to the
    current working directory if not found (e.g. when installed as a wheel).
    """
    here = Path(__file__).resolve()
    for parent in (here, *here.parents):
        if (parent / "pyproject.toml").is_file():
            return parent
    return Path.cwd().resolve()


def expand_env(value: str) -> str:
    """Expand ${VAR} and ${VAR:-default} in *value*.

    Unset variables without a default expand to empty string. Unset variables
    with a default expand to the default. This is portable across Win/Linux
    (os.path.expandvars only supports ${VAR}, not the :- default form).
    """

    def _sub(match: re.Match[str]) -> str:
        name, default = match.group(1), match.group(2)
        env_value = os.environ.get(name)
        if env_value is not None:
            return env_value
        return default if default is not None else ""

    return _ENV_VAR_RE.sub(_sub, value)


def expand(p: str | Path) -> Path:
    """Normalize a user-supplied path.

    Steps:
      1. Convert to string and expand environment variables (${VAR}, ${VAR:-x}).
      2. If the result is a relative path, resolve it against repo_root().
      3. Resolve to an absolute path (without requiring the path to exist).
    """
    raw = str(p)
    expanded = expand_env(raw)
    candidate = Path(expanded)
    if not candidate.is_absolute():
        candidate = repo_root() / candidate
    return candidate.resolve(strict=False)


def safe_under(child: Path, parents: Iterable[Path]) -> bool:
    """Return True if *child* lies under any of the *parents* (after resolve)."""
    child_resolved = child.resolve(strict=False)
    for parent in parents:
        try:
            child_resolved.relative_to(parent.resolve(strict=False))
            return True
        except ValueError:
            continue
    return False


def episode_filename(episode_index: int, ext: str) -> str:
    """LeRobot v2 naming: episode_NNNNNN.<ext> (zero-padded 6 digits)."""
    if episode_index < 0:
        raise ValueError(f"episode_index must be non-negative, got {episode_index}")
    return f"episode_{episode_index:06d}.{ext.lstrip('.')}"


def chunk_dir(episode_index: int, chunks_size: int) -> str:
    """LeRobot v2 chunk directory: chunk-NNN (zero-padded 3 digits)."""
    if chunks_size <= 0:
        raise ValueError(f"chunks_size must be positive, got {chunks_size}")
    if episode_index < 0:
        raise ValueError(f"episode_index must be non-negative, got {episode_index}")
    return f"chunk-{episode_index // chunks_size:03d}"


def ensure_dir(path: Path) -> Path:
    """Create *path* (and parents) if missing; return the path."""
    path.mkdir(parents=True, exist_ok=True)
    return path
