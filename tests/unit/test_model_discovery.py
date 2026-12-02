"""Unit tests for the Cellpose model discovery helper."""

from __future__ import annotations

from pathlib import Path

import pytest

from bfs2.classification.model_paths import _resolve_root, resolve_classification_model
from bfs2.ui.streamlit_app.model_discovery import (
    _BUILTIN_MODEL_NAMES_FALLBACK,
    _resolve_models_root,
    add_builtin_model_options,
    build_classification_model_options,
    builtin_cellpose_model_names,
    classification_model_error,
    discover_cellpose_variants,
    ensure_option_for_value,
    list_cellpose_models,
    list_cellpose_variant_options,
    list_classification_models,
)


@pytest.fixture(autouse=True)
def _clear_model_discovery_caches() -> None:
    """Clear cached results between tests.

    The discovery helpers are wrapped in ``@st.cache_data``; without this
    fixture, two tests passing the same relative path (e.g.
    ``"models/segmentation_models"``) after a ``monkeypatch.chdir`` would
    return the first test's cached entries.
    """
    for fn in (
        discover_cellpose_variants,
        list_cellpose_models,
        list_cellpose_variant_options,
        list_classification_models,
    ):
        fn.clear()


@pytest.mark.unit
def test_list_cellpose_models_missing_dir_returns_builtin_only(tmp_path: Path) -> None:
    """Missing models directory yields only the built-in sentinel option."""
    options = list_cellpose_models("nuclei", str(tmp_path / "does_not_exist"))

    assert options == [("(built-in nuclei: cpsam)", "")]


@pytest.mark.unit
def test_list_cellpose_models_empty_role_dir_returns_builtin_only(tmp_path: Path) -> None:
    """Empty role directory yields only the built-in sentinel option."""
    (tmp_path / "nuclei").mkdir()

    options = list_cellpose_models("nuclei", str(tmp_path))

    assert options == [("(built-in nuclei: cpsam)", "")]


@pytest.mark.unit
def test_list_cellpose_models_lists_sorted_nuclei_models(tmp_path: Path) -> None:
    """Nuclei models are returned in case-insensitive sorted order, each with its weights-file path."""
    nuc_dir = tmp_path / "nuclei"
    nuc_dir.mkdir()
    (nuc_dir / "zebra_model").mkdir()
    (nuc_dir / "zebra_model" / "zebra_model").write_bytes(b"w")
    (nuc_dir / "alpha_model").mkdir()
    (nuc_dir / "alpha_model" / "alpha_model").write_bytes(b"w")

    options = list_cellpose_models("nuclei", str(tmp_path))

    labels = [label for label, _ in options]
    assert labels == [
        "(built-in nuclei: cpsam)",
        "nuclei: alpha_model",
        "nuclei: zebra_model",
    ]
    # Non-builtin entries carry absolute paths to the resolved weights file.
    assert Path(options[1][1]) == (nuc_dir / "alpha_model" / "alpha_model").resolve()
    assert Path(options[2][1]) == (nuc_dir / "zebra_model" / "zebra_model").resolve()


@pytest.mark.unit
def test_list_cellpose_models_cell_role_isolated_from_nuclei(tmp_path: Path) -> None:
    """Cell and nuclei role directories are enumerated independently with role-qualified labels."""
    (tmp_path / "nuclei" / "nuc_model").mkdir(parents=True)
    (tmp_path / "nuclei" / "nuc_model" / "nuc_model").write_bytes(b"w")
    (tmp_path / "cell" / "cell_model").mkdir(parents=True)
    (tmp_path / "cell" / "cell_model" / "cell_model").write_bytes(b"w")

    nuc_options = list_cellpose_models("nuclei", str(tmp_path))
    cell_options = list_cellpose_models("cell", str(tmp_path))

    assert [label for label, _ in nuc_options] == [
        "(built-in nuclei: cpsam)",
        "nuclei: nuc_model",
    ]
    assert [label for label, _ in cell_options] == [
        "(built-in cell: cpsam)",
        "cell: cell_model",
    ]


@pytest.mark.unit
def test_list_cellpose_models_accepts_files_not_just_folders(tmp_path: Path) -> None:
    """Plain weight files are returned as valid model entries alongside directories."""
    cell_dir = tmp_path / "cell"
    cell_dir.mkdir()
    (cell_dir / "flat_model.pth").write_bytes(b"")

    options = list_cellpose_models("cell", str(tmp_path))

    labels = [label for label, _ in options]
    assert labels == ["(built-in cell: cpsam)", "cell: flat_model.pth"]
    assert Path(options[1][1]) == (cell_dir / "flat_model.pth").resolve()


@pytest.mark.unit
def test_list_cellpose_models_stored_value_is_weights_file_not_folder(tmp_path: Path) -> None:
    """Folder-layout custom models record the nested weights-file path, not the wrapping folder."""
    nuc_dir = tmp_path / "nuclei" / "my_nuc_model"
    nuc_dir.mkdir(parents=True)
    weights = nuc_dir / "my_nuc_model"
    weights.write_bytes(b"w")

    options = list_cellpose_models("nuclei", str(tmp_path))

    assert options[1] == ("nuclei: my_nuc_model", str(weights.resolve()))


@pytest.mark.unit
def test_list_cellpose_models_prefers_weights_file_matching_folder_name(tmp_path: Path) -> None:
    """When a folder has multiple files, the one whose stem matches the folder name is chosen."""
    nuc_dir = tmp_path / "nuclei" / "model_v2"
    nuc_dir.mkdir(parents=True)
    (nuc_dir / "README.txt").write_bytes(b"notes")
    matching = nuc_dir / "model_v2"
    matching.write_bytes(b"w")

    options = list_cellpose_models("nuclei", str(tmp_path))

    assert options[1] == ("nuclei: model_v2", str(matching.resolve()))


@pytest.mark.unit
def test_list_cellpose_models_ignores_non_weight_sidecars_and_uses_allowlisted_suffix(
    tmp_path: Path,
) -> None:
    """Folder with non-stem-matching files prefers a file whose extension is in the allowlist."""
    cell_dir = tmp_path / "cell" / "release_v7"
    cell_dir.mkdir(parents=True)
    (cell_dir / "README.md").write_bytes(b"notes")
    (cell_dir / "config.json").write_bytes(b"{}")
    weights = cell_dir / "weights.safetensors"
    weights.write_bytes(b"w")

    options = list_cellpose_models("cell", str(tmp_path))

    assert options[1] == ("cell: weights.safetensors", str(weights.resolve()))


@pytest.mark.unit
def test_list_cellpose_models_only_sidecars_falls_back_to_folder_path(tmp_path: Path) -> None:
    """Folder containing only README/config is recorded as the folder path, never as a sidecar."""
    nuc_dir = tmp_path / "nuclei" / "no_weights_here"
    nuc_dir.mkdir(parents=True)
    (nuc_dir / "README.md").write_bytes(b"notes")
    (nuc_dir / "config.json").write_bytes(b"{}")

    options = list_cellpose_models("nuclei", str(tmp_path))

    assert options[1] == ("nuclei: no_weights_here", str(nuc_dir.resolve()))


@pytest.mark.unit
def test_list_cellpose_models_skips_hidden_entries(tmp_path: Path) -> None:
    """Dot-prefixed entries are excluded from the returned model list."""
    nuc_dir = tmp_path / "nuclei"
    nuc_dir.mkdir()
    (nuc_dir / ".ds_store").write_bytes(b"")
    (nuc_dir / "real_model").mkdir()
    (nuc_dir / "real_model" / "real_model").write_bytes(b"w")

    options = list_cellpose_models("nuclei", str(tmp_path))

    assert [label for label, _ in options] == [
        "(built-in nuclei: cpsam)",
        "nuclei: real_model",
    ]


@pytest.mark.unit
def test_list_cellpose_models_resolves_relative_path_from_cwd(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Relative cellpose_model_dir is resolved against cwd to find bundled models."""
    bundled_dir = tmp_path / "models" / "segmentation_models" / "nuclei" / "bundled"
    bundled_dir.mkdir(parents=True)
    (bundled_dir / "bundled").write_bytes(b"w")
    monkeypatch.chdir(tmp_path)

    options = list_cellpose_models("nuclei", "models/segmentation_models")

    assert [label for label, _ in options] == [
        "(built-in nuclei: cpsam)",
        "nuclei: bundled",
    ]


@pytest.mark.unit
def test_list_cellpose_models_matches_installer_layout_flat(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Default CSV path ('models/segmentation_models') discovers the layout the installer writes."""
    base = tmp_path / "models" / "segmentation_models"
    (base / "nuclei" / "cpsam_20250926_160202").mkdir(parents=True)
    (base / "nuclei" / "cpsam_20250926_160202" / "cpsam_20250926_160202").write_bytes(b"w")
    (base / "cell" / "cpsam_20250930_083829").mkdir(parents=True)
    (base / "cell" / "cpsam_20250930_083829" / "cpsam_20250930_083829").write_bytes(b"w")
    monkeypatch.chdir(tmp_path)

    nuc = list_cellpose_models("nuclei", "models/segmentation_models")
    cell = list_cellpose_models("cell", "models/segmentation_models")

    assert [label for label, _ in nuc] == [
        "(built-in nuclei: cpsam)",
        "nuclei: cpsam_20250926_160202",
    ]
    assert [label for label, _ in cell] == [
        "(built-in cell: cpsam)",
        "cell: cpsam_20250930_083829",
    ]


@pytest.mark.unit
def test_resolve_models_root_falls_back_to_legacy_cellpose_folder(tmp_path: Path) -> None:
    """A bundle still named ``cellpose/`` resolves when ``segmentation_models/`` is absent."""
    legacy = tmp_path / "cellpose"
    legacy.mkdir()

    resolved = _resolve_models_root(tmp_path / "segmentation_models")

    assert resolved == legacy


@pytest.mark.unit
def test_resolve_models_root_prefers_canonical_over_legacy(tmp_path: Path) -> None:
    """When both folders exist, the canonical ``segmentation_models/`` wins (no alias)."""
    canonical = tmp_path / "segmentation_models"
    canonical.mkdir()
    (tmp_path / "cellpose").mkdir()

    assert _resolve_models_root(canonical) == canonical


@pytest.mark.unit
def test_resolve_models_root_no_legacy_returns_canonical_path(tmp_path: Path) -> None:
    """With neither folder present, the configured canonical path is returned unchanged."""
    target = tmp_path / "segmentation_models"

    assert _resolve_models_root(target) == target


@pytest.mark.unit
def test_list_cellpose_models_discovers_legacy_cellpose_bundle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end: canonical config dir discovers a legacy ``cellpose/`` bundle via the alias."""
    legacy = tmp_path / "models" / "cellpose" / "nuclei" / "cpsam_20250926_160202"
    legacy.mkdir(parents=True)
    (legacy / "cpsam_20250926_160202").write_bytes(b"w")
    monkeypatch.chdir(tmp_path)

    options = list_cellpose_models("nuclei", "models/segmentation_models")

    assert [label for label, _ in options] == [
        "(built-in nuclei: cpsam)",
        "nuclei: cpsam_20250926_160202",
    ]


@pytest.mark.unit
def test_ensure_option_for_value_preserves_list_when_value_present() -> None:
    """Option list is returned unchanged when current value is already present."""
    options = [("(built-in nuclei: cpsam)", ""), ("nuclei: model_a", "/abs/a")]

    assert ensure_option_for_value(options, "/abs/a") == options


@pytest.mark.unit
def test_ensure_option_for_value_appends_stale_value_as_custom() -> None:
    """Stale value not in options is appended as a 'custom:' entry."""
    options = [("(built-in nuclei: cpsam)", ""), ("nuclei: model_a", "/abs/a")]
    legacy = "/mnt/old/model_from_previous_install"

    result = ensure_option_for_value(options, legacy)

    assert result[-1] == (f"custom: {legacy}", legacy)
    assert len(result) == len(options) + 1


@pytest.mark.unit
def test_ensure_option_for_value_ignores_empty_value() -> None:
    """Empty current value leaves the option list untouched."""
    options = [("(built-in nuclei: cpsam)", "")]

    assert ensure_option_for_value(options, "") == options


@pytest.mark.unit
def test_list_cellpose_models_absolute_path_ignores_cwd(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Absolute cellpose_model_dir resolves correctly regardless of cwd."""
    nuc_dir = tmp_path / "cellpose_root" / "nuclei" / "abs_model"
    nuc_dir.mkdir(parents=True)
    (nuc_dir / "abs_model").write_bytes(b"w")

    other = tmp_path / "elsewhere"
    other.mkdir()
    monkeypatch.chdir(other)
    options = list_cellpose_models("nuclei", str(tmp_path / "cellpose_root"))

    assert [label for label, _ in options] == [
        "(built-in nuclei: cpsam)",
        "nuclei: abs_model",
    ]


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

    assert [label for label, _ in v1_nuc] == [
        "(built-in nuclei: cpsam)",
        "nuclei: weights",
    ]
    assert [label for label, _ in v2_cell] == [
        "(built-in cell: cpsam)",
        "cell: weights",
    ]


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
def test_list_classification_models_finds_timestamped_pkls_in_a_classifiers_bundle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A bundle's classifiers/<project>/random_forest_classifier_<ts>.pkl files are all listed."""
    project = tmp_path / "classifiers" / "F_Lattice_AICS61"
    project.mkdir(parents=True)
    for stem in ("random_forest_classifier_20260614_073428", "random_forest_classifier_20260613_203240"):
        (project / f"{stem}.pkl").write_bytes(b"p")
    (project / "notes.txt").write_bytes(b"no")
    monkeypatch.setenv("BFS2_MODELS_DIR", str(tmp_path))

    options = list_classification_models("models/classification")

    assert options == [
        ("(no bundled classifier)", ""),
        (
            "F_Lattice_AICS61/random_forest_classifier_20260613_203240",
            str((project / "random_forest_classifier_20260613_203240.pkl").resolve()),
        ),
        (
            "F_Lattice_AICS61/random_forest_classifier_20260614_073428",
            str((project / "random_forest_classifier_20260614_073428.pkl").resolve()),
        ),
    ]


@pytest.mark.unit
def test_list_classification_models_lists_other_pkls_beside_classifier_pkl(tmp_path: Path) -> None:
    """A folder holding classifier.pkl still lists its other saved classifiers, once each."""
    (tmp_path / "proj").mkdir()
    (tmp_path / "proj" / "classifier.pkl").write_bytes(b"p")
    (tmp_path / "proj" / "random_forest_classifier_20260614_073428.pkl").write_bytes(b"p")

    labels = [label for label, _ in list_classification_models(str(tmp_path))]

    assert labels == [
        "(no bundled classifier)",
        "proj",
        "proj/random_forest_classifier_20260614_073428",
    ]


@pytest.mark.unit
def test_classification_folder_wins_over_the_classifiers_alias(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When both folders exist, the configured classification/ is the one discovered."""
    (tmp_path / "classification").mkdir()
    (tmp_path / "classification" / "canonical.pkl").write_bytes(b"p")
    (tmp_path / "classifiers").mkdir()
    (tmp_path / "classifiers" / "alias.pkl").write_bytes(b"p")
    monkeypatch.setenv("BFS2_MODELS_DIR", str(tmp_path))

    labels = [label for label, _ in list_classification_models("models/classification")]

    assert labels == ["(no bundled classifier)", "canonical"]


@pytest.mark.unit
def test_resolve_classification_model_bare_name_in_classifiers_alias(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The headless resolver looks in classifiers/ when classification/ is absent."""
    (tmp_path / "classifiers").mkdir()
    (tmp_path / "classifiers" / "cell_type_v1.pkl").write_bytes(b"p")
    monkeypatch.setenv("BFS2_MODELS_DIR", str(tmp_path))

    resolved = resolve_classification_model("cell_type_v1", "models\\classification")

    assert resolved == (tmp_path / "classifiers" / "cell_type_v1.pkl").resolve()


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
    """BFS2_MODELS_DIR env var rebases a relative models/segmentation_models path to the mount root."""
    (tmp_path / "segmentation_models" / "nuclei" / "mounted_model").mkdir(parents=True)
    (tmp_path / "segmentation_models" / "nuclei" / "mounted_model" / "weights").write_bytes(b"x")
    monkeypatch.setenv("BFS2_MODELS_DIR", str(tmp_path))

    # Even though CWD has no models/, the env var rebases the relative default.
    options = list_cellpose_models("nuclei", "models/segmentation_models")

    labels = [label for label, _ in options]
    assert labels == ["(built-in nuclei: cpsam)", "nuclei: weights"]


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

    assert [label for label, _ in options] == [
        "(built-in nuclei: cpsam)",
        "nuclei: weights",
    ]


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


# ---------------------------------------------------------------------------
# Caching behavior (PR #241)
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_list_cellpose_models_cache_hit_skips_filesystem(tmp_path: Path) -> None:
    """A second call with the same args returns cached results without re-scanning.

    Adding a new model after the first call is invisible to the second call
    (until the cache is cleared / TTL expires), proving the cache is engaged.
    """
    nuc_dir = tmp_path / "nuclei"
    nuc_dir.mkdir()
    (nuc_dir / "first_model").mkdir()
    (nuc_dir / "first_model" / "first_model").write_bytes(b"w")

    first = list_cellpose_models("nuclei", str(tmp_path))
    assert [label for label, _ in first] == [
        "(built-in nuclei: cpsam)",
        "nuclei: first_model",
    ]

    # Add a model post-cache; the cached call should NOT see it.
    (nuc_dir / "second_model").mkdir()
    (nuc_dir / "second_model" / "second_model").write_bytes(b"w")

    cached = list_cellpose_models("nuclei", str(tmp_path))
    assert cached == first  # cache hit — new model not discovered

    # After clearing, the next call picks up the new model.
    list_cellpose_models.clear()
    fresh = list_cellpose_models("nuclei", str(tmp_path))
    assert [label for label, _ in fresh] == [
        "(built-in nuclei: cpsam)",
        "nuclei: first_model",
        "nuclei: second_model",
    ]


@pytest.mark.unit
def test_list_cellpose_models_missing_dir_logs_info_not_warning(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Missing role-dir log is INFO, not WARNING — avoids repeating console noise.

    The UI already surfaces this state as a visible caption on the Segment page,
    so a recurring WARNING was redundant.
    """
    caplog.set_level("DEBUG", logger="bfs2.ui.streamlit_app.model_discovery")

    list_cellpose_models("nuclei", str(tmp_path / "does_not_exist"))

    matching = [r for r in caplog.records if "No bundled nuclei models discovered" in r.getMessage()]
    assert matching, "Expected an info-level log about missing role dir"
    assert all(r.levelname == "INFO" for r in matching), f"Expected INFO level, got {[r.levelname for r in matching]}"


@pytest.mark.unit
def test_discover_cellpose_variants_cache_hit(tmp_path: Path) -> None:
    """discover_cellpose_variants caches its result across calls."""
    (tmp_path / "variant_a" / "nuclei" / "m").mkdir(parents=True)
    (tmp_path / "variant_a" / "nuclei" / "m" / "weights").write_bytes(b"x")

    first = discover_cellpose_variants(str(tmp_path))
    assert first == ["variant_a"]

    # Add a second variant; cached call should not see it.
    (tmp_path / "variant_b" / "nuclei" / "m").mkdir(parents=True)
    (tmp_path / "variant_b" / "nuclei" / "m" / "weights").write_bytes(b"x")
    cached = discover_cellpose_variants(str(tmp_path))
    assert cached == first

    discover_cellpose_variants.clear()
    fresh = discover_cellpose_variants(str(tmp_path))
    assert fresh == ["variant_a", "variant_b"]


# ---------------------------------------------------------------------------
# Built-in cellpose model options
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_builtin_cellpose_model_names_uses_cellpose_when_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When cellpose imports, the helper returns its MODEL_NAMES verbatim."""
    import sys
    import types

    fake = types.ModuleType("cellpose.models")
    fake.MODEL_NAMES = ["model_x", "model_y"]
    monkeypatch.setitem(sys.modules, "cellpose", types.ModuleType("cellpose"))
    monkeypatch.setitem(sys.modules, "cellpose.models", fake)

    assert builtin_cellpose_model_names() == ["model_x", "model_y"]


@pytest.mark.unit
def test_builtin_cellpose_model_names_falls_back_when_import_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When cellpose is absent (CI), the pinned fallback list is returned."""
    import builtins
    import sys

    monkeypatch.delitem(sys.modules, "cellpose", raising=False)
    monkeypatch.delitem(sys.modules, "cellpose.models", raising=False)

    real_import = builtins.__import__

    def _block_cellpose(name: str, *args: object, **kwargs: object) -> object:
        if name == "cellpose.models" or name == "cellpose":
            raise ImportError("cellpose not installed")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_cellpose)

    assert builtin_cellpose_model_names() == list(_BUILTIN_MODEL_NAMES_FALLBACK)


@pytest.mark.unit
def test_builtin_model_names_fallback_matches_cellpose_4211() -> None:
    """Fallback list mirrors cellpose 4.2.1.1's MODEL_NAMES exactly."""
    assert _BUILTIN_MODEL_NAMES_FALLBACK == ("cpsam_v2", "cpdino", "cpdino-vitb", "cpsam")


@pytest.mark.unit
def test_add_builtin_model_options_inserts_after_sentinel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Built-in options land right after the "" sentinel, before bundled models."""
    monkeypatch.setattr(
        "bfs2.ui.streamlit_app.model_discovery.builtin_cellpose_model_names",
        lambda: ["cpsam", "cpdino"],
    )
    discovered = [("(built-in nuclei: cpsam)", ""), ("nuclei: my_model", "/abs/my_model")]

    result = add_builtin_model_options(discovered)

    assert result == [
        ("(built-in nuclei: cpsam)", ""),
        ("built-in: cpsam", "cpsam"),
        ("built-in: cpdino", "cpdino"),
        ("nuclei: my_model", "/abs/my_model"),
    ]


@pytest.mark.unit
def test_add_builtin_model_options_values_are_bare_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each built-in option stores the bare model name (so the orchestrator uses model_type=)."""
    monkeypatch.setattr(
        "bfs2.ui.streamlit_app.model_discovery.builtin_cellpose_model_names",
        lambda: ["cpdino-vitb"],
    )
    result = add_builtin_model_options([("(built-in cell: cpsam)", "")])

    assert ("built-in: cpdino-vitb", "cpdino-vitb") in result
    # The "" sentinel stays first so an empty CSV value keeps meaning the default.
    assert result[0] == ("(built-in cell: cpsam)", "")


@pytest.mark.unit
def test_add_builtin_model_options_keeps_builtin_value_out_of_custom_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A built-in name selected as the current value does not become a 'custom:' row."""
    monkeypatch.setattr(
        "bfs2.ui.streamlit_app.model_discovery.builtin_cellpose_model_names",
        lambda: ["cpdino"],
    )
    options = add_builtin_model_options([("(built-in nuclei: cpsam)", "")])

    result = ensure_option_for_value(options, "cpdino")

    assert result == options  # "cpdino" already present, no custom append


@pytest.mark.unit
def test_list_classification_models_cache_hit(tmp_path: Path) -> None:
    """list_classification_models caches its result across calls."""
    (tmp_path / "model_a.pkl").write_bytes(b"p")

    first = list_classification_models(str(tmp_path))
    assert [label for label, _ in first] == ["(no bundled classifier)", "model_a"]

    (tmp_path / "model_b.pkl").write_bytes(b"p")
    cached = list_classification_models(str(tmp_path))
    assert cached == first

    list_classification_models.clear()
    fresh = list_classification_models(str(tmp_path))
    assert [label for label, _ in fresh] == [
        "(no bundled classifier)",
        "model_a",
        "model_b",
    ]


@pytest.mark.unit
def test_build_classification_model_options_lists_local_and_bundled() -> None:
    """Local files keep their filename label; bundled entries get a '[bundled]' prefix."""
    local = [Path("project/models/rf.pkl"), Path("project/models/gb.joblib")]
    bundled = [("(no bundled classifier)", ""), ("mitotic", "/opt/models/mitotic/classifier.pkl")]

    result = build_classification_model_options(local, bundled)

    assert result == [
        ("rf.pkl", str(local[0])),
        ("gb.joblib", str(local[1])),
        ("[bundled] mitotic", "/opt/models/mitotic/classifier.pkl"),
    ]


@pytest.mark.unit
def test_build_classification_model_options_keeps_saved_csv_path() -> None:
    """A CSV path that is not discovered on disk survives as a custom entry."""
    stale = "/mnt/old_install/classifier.pkl"

    result = build_classification_model_options([], [], saved_value=stale)

    assert result == [(f"custom: {stale}", stale)]


@pytest.mark.unit
def test_build_classification_model_options_keeps_typed_session_path() -> None:
    """A path typed into the selector is an option, so it isn't reset to the CSV value."""
    saved = "/opt/models/old.pkl"
    typed = "/scratch/new_classifier.pkl"

    result = build_classification_model_options([], [], saved_value=saved, session_value=typed)

    assert [value for _, value in result] == [saved, typed]


@pytest.mark.unit
def test_build_classification_model_options_does_not_duplicate_discovered_value() -> None:
    """A saved/typed value already discovered on disk is not appended twice."""
    local = [Path("project/models/rf.pkl")]

    result = build_classification_model_options(
        local,
        [],
        saved_value=str(local[0]),
        session_value=str(local[0]),
    )

    assert result == [("rf.pkl", str(local[0]))]


@pytest.mark.unit
def test_build_classification_model_options_dedupes_bundled_matching_local() -> None:
    """A bundled path identical to a local file keeps the first (local) entry and its label."""
    shared = Path("/project/models/rf.pkl")

    result = build_classification_model_options([shared], [("rf", str(shared))])

    assert result == [("rf.pkl", str(shared))]


@pytest.mark.unit
def test_classification_model_error_none_path_reports_no_selection() -> None:
    """An unselected model is reported as such rather than as a missing file."""
    assert "No model selected" in (classification_model_error(None) or "")


@pytest.mark.unit
def test_classification_model_error_directory_is_rejected(tmp_path: Path) -> None:
    """A typed folder path is rejected with a folder-specific message."""
    error = classification_model_error(tmp_path)

    assert error is not None
    assert "is a folder" in error


@pytest.mark.unit
def test_classification_model_error_missing_file_is_rejected(tmp_path: Path) -> None:
    """A path that does not exist names the path in the error."""
    missing = tmp_path / "absent.pkl"

    error = classification_model_error(missing)

    assert error is not None
    assert str(missing) in error


@pytest.mark.unit
def test_classification_model_error_unsupported_suffix_is_rejected(tmp_path: Path) -> None:
    """An existing file with a non-model extension is rejected before loading."""
    other = tmp_path / "notes.txt"
    other.write_text("not a model")

    error = classification_model_error(other)

    assert error is not None
    assert "Unsupported model file" in error


@pytest.mark.unit
@pytest.mark.parametrize("suffix", [".pkl", ".joblib", ".PKL"])
def test_classification_model_error_accepts_supported_model_files(tmp_path: Path, suffix: str) -> None:
    """An existing .pkl/.joblib file (any case) passes validation."""
    model = tmp_path / f"classifier{suffix}"
    model.write_bytes(b"model")

    assert classification_model_error(model) is None
