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


def _fake_cellpose(monkeypatch: pytest.MonkeyPatch, model_dir: Path, *, write: bool = True) -> list[str]:
    """Install a fake ``cellpose.models`` whose cache_model_path mimics cellpose 4's."""
    import sys
    import types

    downloaded: list[str] = []

    def cache_model_path(name: str) -> str:
        downloaded.append(name)
        target = model_dir / name
        if write:
            target.write_bytes(b"weights")
        return str(target)

    fake_models = types.ModuleType("cellpose.models")
    fake_models.MODEL_DIR = model_dir  # type: ignore[attr-defined]
    fake_models.cache_model_path = cache_model_path  # type: ignore[attr-defined]
    fake_cellpose = types.ModuleType("cellpose")
    fake_cellpose.models = fake_models  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "cellpose", fake_cellpose)
    monkeypatch.setitem(sys.modules, "cellpose.models", fake_models)
    return downloaded


@pytest.mark.unit
def test_cache_models_downloads_each_named_file_into_the_cache(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Each requested name is fetched by name; CellposeModel(model_type=...) loaded cpsam_v2 for all of them."""
    downloaded = _fake_cellpose(monkeypatch, tmp_path)

    paths = cache.cache_models(["cpsam", "cpsam_v2"], tmp_path)

    assert downloaded == ["cpsam", "cpsam_v2"]
    assert paths == [tmp_path / "cpsam", tmp_path / "cpsam_v2"]
    assert all(p.is_file() for p in paths)


@pytest.mark.unit
def test_cache_models_raises_when_cellpose_reads_another_model_dir(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """cellpose imported before CELLPOSE_LOCAL_MODELS_PATH was set downloads to ~/.cellpose/models."""
    _fake_cellpose(monkeypatch, tmp_path / "home_cellpose")

    with pytest.raises(RuntimeError, match="MODEL_DIR"):
        cache.cache_models(["cpsam"], tmp_path / "cache")


@pytest.mark.unit
def test_cache_models_raises_when_a_file_did_not_land(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The build must fail instead of shipping an empty cache and logging success."""
    _fake_cellpose(monkeypatch, tmp_path, write=False)

    with pytest.raises(RuntimeError, match="cpsam"):
        cache.cache_models(["cpsam"], tmp_path)


@pytest.mark.unit
def test_missing_models_reports_absent_and_empty_files(tmp_path: Path) -> None:
    (tmp_path / "cpsam").write_bytes(b"weights")
    (tmp_path / "cpsam_v2").write_bytes(b"")
    assert cache.missing_models(["cpsam", "cpsam_v2", "cpdino"], tmp_path) == ["cpsam_v2", "cpdino"]


@pytest.mark.unit
def test_main_points_cellpose_at_the_cache_before_listing_model_names(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Listing the built-in names imports cellpose.models, which reads the env var once."""
    monkeypatch.delenv("CELLPOSE_LOCAL_MODELS_PATH", raising=False)
    env_when_listed: list[str | None] = []

    def names() -> list[str]:
        import os

        env_when_listed.append(os.environ.get("CELLPOSE_LOCAL_MODELS_PATH"))
        return ["cpsam", "cpsam_v2"]

    cached: list[tuple[list[str], Path]] = []
    monkeypatch.setattr(cache, "builtin_cellpose_model_names", names)
    monkeypatch.setattr(cache, "cache_models", lambda n, d, **_: cached.append((n, d)))
    monkeypatch.setattr("sys.argv", ["cache_cellpose_models.py", "--cache-dir", str(tmp_path), "--models", "cpsam"])

    assert cache.main() == 0
    assert env_when_listed == [str(tmp_path)]
    assert cached == [(["cpsam"], tmp_path)]
