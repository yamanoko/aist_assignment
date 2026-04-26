"""Smoke tests for path utilities."""

from __future__ import annotations

from pathlib import Path

import pytest

from lerobot_augment.utils.paths import (
    chunk_dir,
    episode_filename,
    expand,
    expand_env,
    repo_root,
)


def test_repo_root_contains_pyproject() -> None:
    root = repo_root()
    assert (root / "pyproject.toml").is_file()


def test_episode_filename_padding() -> None:
    assert episode_filename(0, "parquet") == "episode_000000.parquet"
    assert episode_filename(123, "mp4") == "episode_000123.mp4"
    assert episode_filename(999_999, "mp4") == "episode_999999.mp4"


def test_episode_filename_strips_leading_dot() -> None:
    assert episode_filename(1, ".parquet") == "episode_000001.parquet"


def test_episode_filename_rejects_negative() -> None:
    with pytest.raises(ValueError):
        episode_filename(-1, "mp4")


def test_chunk_dir() -> None:
    assert chunk_dir(0, 1000) == "chunk-000"
    assert chunk_dir(999, 1000) == "chunk-000"
    assert chunk_dir(1000, 1000) == "chunk-001"
    assert chunk_dir(2_500, 1000) == "chunk-002"


def test_chunk_dir_rejects_invalid_size() -> None:
    with pytest.raises(ValueError):
        chunk_dir(0, 0)
    with pytest.raises(ValueError):
        chunk_dir(-1, 1000)


def test_expand_env_default_when_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LRA_TEST_VAR", raising=False)
    assert expand_env("${LRA_TEST_VAR:-fallback}") == "fallback"


def test_expand_env_uses_value_when_set(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LRA_TEST_VAR", "actual")
    assert expand_env("${LRA_TEST_VAR:-fallback}") == "actual"
    assert expand_env("${LRA_TEST_VAR}") == "actual"


def test_expand_env_unset_no_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LRA_NOPE", raising=False)
    assert expand_env("${LRA_NOPE}") == ""


def test_expand_relative_resolves_to_repo_root() -> None:
    result = expand("work")
    assert result == repo_root() / "work"
    assert result.is_absolute()


def test_expand_absolute_kept(tmp_path: Path) -> None:
    abs_path = tmp_path / "subdir"
    result = expand(abs_path)
    assert result.is_absolute()
    assert result == abs_path.resolve()


def test_expand_with_env_var(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("LRA_DATA_ROOT", str(tmp_path))
    result = expand("${LRA_DATA_ROOT}/aloha")
    assert result == (tmp_path / "aloha").resolve()
