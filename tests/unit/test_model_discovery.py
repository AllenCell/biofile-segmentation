"""Unit tests for the Cellpose model discovery helper."""

from __future__ import annotations

from pathlib import Path

import pytest

from bfs2.classification.model_paths import _resolve_root, resolve_classification_model
from bfs2.ui.streamlit_app.model_discovery import (
    _resolve_models_root,
    discover_cellpose_variants,
    ensure_option_for_value,
    list_cellpose_models,
    list_cellpose_variant_options,
    list_classification_models,
)


@pytest.mark.unit
def test_list_cellpose_models_missing_dir_returns_builtin_only(tmp_path: Path) -> None:
    """Missing models directory yields only the built-in sentinel option."""
    options = list_cellpose_models("nuclei", str(tmp_path / "does_not_exist"))

    assert options == [("(built-in: nuclei)", "")]


@pytest.mark.unit
def test_list_cellpose_models_empty_role_dir_returns_builtin_only(tmp_path: Path) -> None:
    """Empty role directory yields only the built-in sentinel option."""
    (tmp_path / "nuclei").mkdir()

    options = list_cellpose_models("nuclei", str(tmp_path))

    assert options == [("(built-in: nuclei)", "")]


@pytest.mark.unit
def test_list_cellpose_models_lists_sorted_nuclei_models(tmp_path: Path) -> None:
    """Nuclei models are returned in case-insensitive sorted order with absolute paths."""
    nuc_dir = tmp_path / "nuclei"
    nuc_dir.mkdir()
    (nuc_dir / "zebra_model").mkdir()
    (nuc_dir / "alpha_model").mkdir()

    options = list_cellpose_models("nuclei", str(tmp_path))

    labels = [label for label, _ in options]
    assert labels == ["(built-in: nuclei)", "alpha_model", "zebra_model"]
    # Non-builtin entries carry absolute paths to the discovered folders.
    assert Path(options[1][1]) == (nuc_dir / "alpha_model").resolve()
    assert Path(options[2][1]) == (nuc_dir / "zebra_model").resolve()


@pytest.mark.unit
def test_list_cellpose_models_cell_role_isolated_from_nuclei(tmp_path: Path) -> None:
    """Cell and nuclei role directories are enumerated independently."""
    (tmp_path / "nuclei" / "nuc_model").mkdir(parents=True)
    (tmp_path / "cell" / "cell_model").mkdir(parents=True)

    nuc_options = list_cellpose_models("nuclei", str(tmp_path))
    cell_options = list_cellpose_models("cell", str(tmp_path))

    assert [label for label, _ in nuc_options] == ["(built-in: nuclei)", "nuc_model"]
    assert [label for label, _ in cell_options] == ["(built-in: cpsam)", "cell_model"]


@pytest.mark.unit
def test_list_cellpose_models_accepts_files_not_just_folders(tmp_path: Path) -> None:
    """Plain weight files are returned as valid model entries alongside directories."""
    cell_dir = tmp_path / "cell"
    cell_dir.mkdir()
    (cell_dir / "flat_model.pth").write_bytes(b"")

    options = list_cellpose_models("cell", str(tmp_path))

    labels = [label for label, _ in options]
    assert labels == ["(built-in: cpsam)", "flat_model.pth"]


@pytest.mark.unit
def test_list_cellpose_models_skips_hidden_entries(tmp_path: Path) -> None:
    """Dot-prefixed entries are excluded from the returned model list."""
    nuc_dir = tmp_path / "nuclei"
    nuc_dir.mkdir()
    (nuc_dir / ".ds_store").write_bytes(b"")
    (nuc_dir / "real_model").mkdir()

    options = list_cellpose_models("nuclei", str(tmp_path))

    assert [label for label, _ in options] == ["(built-in: nuclei)", "real_model"]


@pytest.mark.unit
def test_list_cellpose_models_resolves_relative_path_from_cwd(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Relative cellpose_model_dir is resolved against cwd to find bundled models."""
    (tmp_path / "models" / "cellpose" / "nuclei" / "bundled").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)

    options = list_cellpose_models("nuclei", "models/cellpose")

    assert [label for label, _ in options] == ["(built-in: nuclei)", "bundled"]


@pytest.mark.unit
def test_ensure_option_for_value_preserves_list_when_value_present() -> None:
    """Option list is returned unchanged when current value is already present."""
    options = [("(built-in: nuclei)", ""), ("model_a", "/abs/a")]

    assert ensure_option_for_value(options, "/abs/a") == options


@pytest.mark.unit
def test_ensure_option_for_value_appends_stale_value_as_custom() -> None:
    """Stale value not in options is appended as a 'custom:' entry."""
    options = [("(built-in: nuclei)", ""), ("model_a", "/abs/a")]
    legacy = "/mnt/old/model_from_previous_install"

    result = ensure_option_for_value(options, legacy)

    assert result[-1] == (f"custom: {legacy}", legacy)
    assert len(result) == len(options) + 1


@pytest.mark.unit
def test_ensure_option_for_value_ignores_empty_value() -> None:
    """Empty current value leaves the option list untouched."""
    options = [("(built-in: nuclei)", "")]

    assert ensure_option_for_value(options, "") == options


@pytest.mark.unit
def test_list_cellpose_models_absolute_path_ignores_cwd(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Absolute cellpose_model_dir resolves correctly regardless of cwd."""
    nuc_dir = tmp_path / "cellpose_root" / "nuclei" / "abs_model"
    nuc_dir.mkdir(parents=True)

    other = tmp_path / "elsewhere"
    other.mkdir()
    monkeypatch.chdir(other)
    options = list_cellpose_models("nuclei", str(tmp_path / "cellpose_root"))

    assert [label for label, _ in options] == ["(built-in: nuclei)", "abs_model"]


# ---------------------------------------------------------------------------
# Variant-grouped cellpose layout
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_discover_cellpose_variants_empty_when_missing(tmp_path: Path) -> None:
    """Non-existent directory returns an empty variant list."""
    assert discover_cellpose_variants(str(tmp_path / "nope")) == []


@pytest.mark.unit
def test_discover_cellpose_variants_ignores_flat_role_dirs(tmp_path: Path) -> None:
    """Top-level nuclei/cell directories are not treated as variants."""
    (tmp_path / "nuclei" / "m").mkdir(parents=True)
    (tmp_path / "nuclei" / "m" / "weights").write_bytes(b"x")
    (tmp_path / "cell" / "c").mkdir(parents=True)
    (tmp_path / "cell" / "c" / "weights").write_bytes(b"x")

    assert discover_cellpose_variants(str(tmp_path)) == []


@pytest.mark.unit
def test_discover_cellpose_variants_returns_sorted_names(tmp_path: Path) -> None:
    """Variant names are returned in case-insensitive alphabetical order."""
    for variant in ("ZSD_20x", "Nikon_40x"):
        role_dir = tmp_path / variant / "nuclei" / "m"
        role_dir.mkdir(parents=True)
        (role_dir / "weights").write_bytes(b"x")

    assert discover_cellpose_variants(str(tmp_path)) == ["Nikon_40x", "ZSD_20x"]


@pytest.mark.unit
def test_discover_cellpose_variants_skips_folders_without_role_children(tmp_path: Path) -> None:
    """Directories without nuclei/ or cell/ sub-folders are excluded from variants."""
    (tmp_path / "junk" / "readme.txt").parent.mkdir(parents=True)
    (tmp_path / "junk" / "readme.txt").write_bytes(b"hi")

    assert discover_cellpose_variants(str(tmp_path)) == []


@pytest.mark.unit
def test_list_cellpose_models_variant_scoped(tmp_path: Path) -> None:
    """Non-empty variant kwarg scopes model lookup to that variant sub-directory."""
    (tmp_path / "V1" / "nuclei" / "nuc_a").mkdir(parents=True)
    (tmp_path / "V1" / "nuclei" / "nuc_a" / "weights").write_bytes(b"x")
    (tmp_path / "V2" / "cell" / "cell_b").mkdir(parents=True)
    (tmp_path / "V2" / "cell" / "cell_b" / "weights").write_bytes(b"x")

    v1_nuc = list_cellpose_models("nuclei", str(tmp_path), variant="V1")
    v2_cell = list_cellpose_models("cell", str(tmp_path), variant="V2")

    assert [label for label, _ in v1_nuc] == ["(built-in: nuclei)", "nuc_a"]
    assert [label for label, _ in v2_cell] == ["(built-in: cpsam)", "cell_b"]


@pytest.mark.unit
def test_list_cellpose_variant_options_always_includes_flat_sentinel(tmp_path: Path) -> None:
    """Variant selector always starts with the flat-layout sentinel as the first entry."""
    (tmp_path / "VarA" / "nuclei" / "m").mkdir(parents=True)
    (tmp_path / "VarA" / "nuclei" / "m" / "weights").write_bytes(b"x")

    options = list_cellpose_variant_options(str(tmp_path))

    assert options[0] == ("(flat / no variant)", "")
    assert options[1] == ("VarA", "VarA")


# ---------------------------------------------------------------------------
# Classification model discovery + resolution
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_list_classification_models_missing_dir_returns_sentinel(tmp_path: Path) -> None:
    """Missing classification directory returns only the 'no bundled classifier' sentinel."""
    assert list_classification_models(str(tmp_path / "nope")) == [("(no bundled classifier)", "")]


@pytest.mark.unit
def test_list_classification_models_flat_pkl_and_nested_classifier(tmp_path: Path) -> None:
    """Top-level .pkl files and nested classifier.pkl folders are both discovered."""
    (tmp_path / "v1.pkl").write_bytes(b"p")
    (tmp_path / "fancy_v2").mkdir()
    (tmp_path / "fancy_v2" / "classifier.pkl").write_bytes(b"p")
    (tmp_path / "skip_me.txt").write_bytes(b"no")

    options = list_classification_models(str(tmp_path))

    assert [label for label, _ in options] == ["(no bundled classifier)", "fancy_v2", "v1"]


@pytest.mark.unit
def test_resolve_classification_model_bare_name(tmp_path: Path) -> None:
    """Bare name resolves to <dir>/<name>.pkl when that file exists."""
    (tmp_path / "cell_type_v1.pkl").write_bytes(b"p")

    resolved = resolve_classification_model("cell_type_v1", str(tmp_path))

    assert resolved == (tmp_path / "cell_type_v1.pkl").resolve()


@pytest.mark.unit
def test_resolve_classification_model_nested(tmp_path: Path) -> None:
    """Bare name resolves to <dir>/<name>/classifier.pkl for nested layout."""
    (tmp_path / "named" / "classifier.pkl").parent.mkdir()
    (tmp_path / "named" / "classifier.pkl").write_bytes(b"p")

    resolved = resolve_classification_model("named", str(tmp_path))

    assert resolved == (tmp_path / "named" / "classifier.pkl").resolve()


@pytest.mark.unit
def test_resolve_classification_model_passthrough_absolute(tmp_path: Path) -> None:
    """Absolute path is returned verbatim without requiring the file to exist."""
    absolute_path = tmp_path / "abs.pkl"
    resolved = resolve_classification_model(str(absolute_path), "/some/dir")

    assert resolved == absolute_path


@pytest.mark.unit
def test_resolve_classification_model_passthrough_relative_with_sep() -> None:
    """Relative path containing a separator is passed through without lookup."""
    resolved = resolve_classification_model("rel/nested.pkl", "/some/dir")

    assert resolved == Path("rel/nested.pkl")


@pytest.mark.unit
def test_resolve_classification_model_missing_raises(tmp_path: Path) -> None:
    """Unknown model name raises FileNotFoundError with the name in the message."""
    with pytest.raises(FileNotFoundError, match="ghost"):
        resolve_classification_model("ghost", str(tmp_path))


@pytest.mark.unit
def test_resolve_classification_model_empty_raises(tmp_path: Path) -> None:
    """Empty name raises FileNotFoundError describing the empty-name case."""
    with pytest.raises(FileNotFoundError, match="empty"):
        resolve_classification_model("", str(tmp_path))


# ---------------------------------------------------------------------------
# BFS2_MODELS_DIR environment override
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_bfs2_models_dir_rebases_relative_cellpose_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """BFS2_MODELS_DIR env var rebases a relative models/cellpose path to the mount root."""
    (tmp_path / "cellpose" / "nuclei" / "mounted_model").mkdir(parents=True)
    (tmp_path / "cellpose" / "nuclei" / "mounted_model" / "weights").write_bytes(b"x")
    monkeypatch.setenv("BFS2_MODELS_DIR", str(tmp_path))

    # Even though CWD has no models/, the env var rebases the relative default.
    options = list_cellpose_models("nuclei", "models/cellpose")

    labels = [label for label, _ in options]
    assert labels == ["(built-in: nuclei)", "mounted_model"]


@pytest.mark.unit
def test_bfs2_models_dir_rebases_classification_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """BFS2_MODELS_DIR rebases models/classification to resolve bundled classifiers."""
    (tmp_path / "classification" / "bundled_v1.pkl").parent.mkdir(parents=True)
    (tmp_path / "classification" / "bundled_v1.pkl").write_bytes(b"p")
    monkeypatch.setenv("BFS2_MODELS_DIR", str(tmp_path))

    resolved = resolve_classification_model("bundled_v1", "models/classification")

    assert resolved == (tmp_path / "classification" / "bundled_v1.pkl").resolve()


@pytest.mark.unit
def test_bfs2_models_dir_does_not_affect_absolute_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """BFS2_MODELS_DIR env var is ignored when cellpose_model_dir is already absolute."""
    (tmp_path / "local" / "nuclei" / "abs_model").mkdir(parents=True)
    (tmp_path / "local" / "nuclei" / "abs_model" / "weights").write_bytes(b"x")
    monkeypatch.setenv("BFS2_MODELS_DIR", "/unrelated/env/root")

    options = list_cellpose_models("nuclei", str(tmp_path / "local"))

    assert [label for label, _ in options] == ["(built-in: nuclei)", "abs_model"]


@pytest.mark.unit
def test_resolve_root_bfs2_models_dir_exact_models_prefix(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """BFS2_MODELS_DIR rebasing with raw == 'models/' returns env root directly."""
    monkeypatch.setenv("BFS2_MODELS_DIR", str(tmp_path))

    result = _resolve_root("models/")

    assert result == tmp_path


@pytest.mark.unit
def test_resolve_root_bfs2_models_dir_backslash_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """BFS2_MODELS_DIR rebasing works with backslash separators."""
    (tmp_path / "cellpose").mkdir()
    monkeypatch.setenv("BFS2_MODELS_DIR", str(tmp_path))

    result = _resolve_root("models\\cellpose")

    assert result == tmp_path / "cellpose"


@pytest.mark.unit
def test_resolve_models_root_normalizes_backslash_with_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Streamlit resolver rebases Windows-style models\\cellpose under BFS2_MODELS_DIR."""
    (tmp_path / "cellpose").mkdir()
    monkeypatch.setenv("BFS2_MODELS_DIR", str(tmp_path))

    result = _resolve_models_root("models\\cellpose")

    assert result == tmp_path / "cellpose"


@pytest.mark.unit
def test_list_classification_models_accepts_windows_bundled_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """list_classification_models discovers bundled .pkl when given a Windows-style path."""
    bundle = tmp_path / "classification"
    bundle.mkdir()
    (bundle / "healthy_v1.pkl").write_bytes(b"p")
    monkeypatch.setenv("BFS2_MODELS_DIR", str(tmp_path))

    options = list_classification_models("models\\classification")

    # First option is the "(no bundled classifier)" sentinel; the real entry is second.
    labels = [label for label, _ in options]
    assert labels == ["(no bundled classifier)", "healthy_v1"]
