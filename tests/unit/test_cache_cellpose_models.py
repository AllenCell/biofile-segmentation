"""Unit tests for scripts/cache_cellpose_models.py — built-in model pre-cache."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO / "scripts" / "cache_cellpose_models.py"

_spec = importlib.util.spec_from_file_location("cache_cellpose_models", SCRIPT_PATH)
assert _spec is not None and _spec.loader is not None
cache = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cache)


@pytest.fixture(autouse=True)
def _fixed_builtin_names(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin the built-in name list so tests don't depend on an installed cellpose."""
    monkeypatch.setattr(
        cache,
        "builtin_cellpose_model_names",
        lambda: ["cpsam_v2", "cpdino", "cpdino-vitb", "cpsam"],
    )


@pytest.mark.unit
def test_model_names_to_cache_defaults_to_all() -> None:
    """No subset requested → every built-in model name is returned."""
    assert cache.model_names_to_cache() == ["cpsam_v2", "cpdino", "cpdino-vitb", "cpsam"]


@pytest.mark.unit
def test_model_names_to_cache_filters_requested_subset() -> None:
    """A requested subset is returned in the requested order."""
    assert cache.model_names_to_cache(["cpdino", "cpsam"]) == ["cpdino", "cpsam"]


@pytest.mark.unit
def test_model_names_to_cache_unknown_name_raises() -> None:
    """An unknown model name fails loudly instead of silently caching nothing."""
    with pytest.raises(ValueError, match="not_a_model"):
        cache.model_names_to_cache(["not_a_model"])


@pytest.mark.unit
def test_resolve_cache_dir_prefers_cli_arg(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """--cache-dir wins over the environment variable."""
    monkeypatch.setenv("CELLPOSE_LOCAL_MODELS_PATH", str(tmp_path / "env"))

    assert cache.resolve_cache_dir(str(tmp_path / "cli")) == tmp_path / "cli"


@pytest.mark.unit
def test_resolve_cache_dir_uses_env_when_no_cli(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """With no --cache-dir, CELLPOSE_LOCAL_MODELS_PATH is used."""
    monkeypatch.setenv("CELLPOSE_LOCAL_MODELS_PATH", str(tmp_path / "env"))

    assert cache.resolve_cache_dir(None) == tmp_path / "env"


@pytest.mark.unit
def test_resolve_cache_dir_defaults_to_home_cellpose(monkeypatch: pytest.MonkeyPatch) -> None:
    """No --cache-dir and no env var → cellpose's default ~/.cellpose/models."""
    monkeypatch.delenv("CELLPOSE_LOCAL_MODELS_PATH", raising=False)

    assert cache.resolve_cache_dir(None) == Path.home() / ".cellpose" / "models"
