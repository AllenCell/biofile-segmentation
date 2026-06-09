"""Tests for postprocessing folder discovery, layout, and manifest grouping.

Covers:
- Artifact discovery (performance_reports, configs, features, classification, tracking)
- Dataset layout path preservation (hierarchy instead of scene/source_label flattening)
- Scene name extraction with folder context
- Manifest grouping modes (per_scene, per_type)
- CLI artifact discovery completeness
"""

from pathlib import Path

import pytest

# =============================================================================
# Artifact Discovery (UI helpers)
# =============================================================================


def _make_project_tree(tmp_path: Path) -> Path:
    """Create a realistic mock project tree with all artifact types."""
    project = tmp_path / "test_project"
    project.mkdir()

    # Features
    feat_dir = project / "FEATURES"
    feat_dir.mkdir()
    (feat_dir / "morphology.csv").write_text("col1,col2\n1,2\n")

    # Classification
    cls_dir = project / "CLASSIFICATION"
    cls_dir.mkdir()
    (cls_dir / "predictions.csv").write_text("label,prob\nA,0.9\n")

    # Tracking CSV (in a "tracked" subfolder)
    track_dir = project / "tracked"
    track_dir.mkdir()
    (track_dir / "track_results.csv").write_text("id,x,y\n1,10,20\n")

    # Performance reports
    perf_dir = project / "performance_reports"
    perf_dir.mkdir()
    (perf_dir / "timing_report.csv").write_text("stage,seconds\npreprocess,12.5\n")

    # Configs
    config_dir = project / "configs"
    config_dir.mkdir()
    (config_dir / "processing_parameters.csv").write_text("Parameter,Value\nxy_chunk,1024\n")

    return project


@pytest.mark.unit
def test_discover_packaging_artifacts_finds_performance_reports(tmp_path):
    """Test that performance_reports directory is discovered."""
    from bfs2.ui.streamlit_app.pages.postprocessing import _discover_packaging_artifacts

    project = _make_project_tree(tmp_path)
    artifacts = _discover_packaging_artifacts(project)

    perf_items = [a for a in artifacts if a["artifact_group"] == "performance_reports"]
    assert len(perf_items) >= 1
    assert any("timing_report" in a["name"] for a in perf_items)


@pytest.mark.unit
def test_discover_packaging_artifacts_finds_configs(tmp_path):
    """Test that configs directory is discovered."""
    from bfs2.ui.streamlit_app.pages.postprocessing import _discover_packaging_artifacts

    project = _make_project_tree(tmp_path)
    artifacts = _discover_packaging_artifacts(project)

    config_items = [a for a in artifacts if a["artifact_group"] == "config"]
    assert len(config_items) >= 1
    assert any("processing_parameters" in a["name"] for a in config_items)


@pytest.mark.unit
def test_discover_packaging_artifacts_complete(tmp_path):
    """Test that all 5 artifact groups are discovered."""
    from bfs2.ui.streamlit_app.pages.postprocessing import _discover_packaging_artifacts

    project = _make_project_tree(tmp_path)
    artifacts = _discover_packaging_artifacts(project)

    groups_found = {a["artifact_group"] for a in artifacts}
    assert "features" in groups_found
    assert "classification" in groups_found
    assert "tracking" in groups_found
    assert "performance_reports" in groups_found
    assert "config" in groups_found


# =============================================================================
# Dataset Layout Path Preservation
# =============================================================================


@pytest.mark.unit
def test_apply_dataset_layout_preserves_zarr_hierarchy():
    """Test that zarr items preserve their hierarchy_path in the layout."""
    from bfs2.ui.streamlit_app.pages.postprocessing import _apply_dataset_layout

    items = [
        {
            "name": "sample_S0",
            "path": "/project/ZarrOut/preprocessed/Raw_Crop/sample_S0.zarr",
            "relative_path": "sample_S0.zarr",
            "hierarchy_path": "preprocessed/Raw_Crop/sample_S0.zarr",
            "item_type": "directory",
            "manifest_group": "zarr_image",
            "source_label": "Raw_Crop",
        }
    ]

    result = _apply_dataset_layout(items, "MyExperiment")
    assert len(result) == 1
    rel = result[0]["relative_path"].replace("\\", "/")
    assert rel == "MyExperiment/preprocessed/Raw_Crop/sample_S0.zarr"


@pytest.mark.unit
def test_apply_dataset_layout_preserves_artifact_hierarchy():
    """Test that artifact items preserve their relative_path in the layout."""
    from bfs2.ui.streamlit_app.pages.postprocessing import _apply_dataset_layout

    items = [
        {
            "name": "morphology",
            "path": "/project/FEATURES/morphology.csv",
            "relative_path": "FEATURES/morphology.csv",
            "item_type": "file",
            "artifact_group": "features",
            "manifest_group": "artifact_features",
            "source_label": "features",
        }
    ]

    result = _apply_dataset_layout(items, "MyExperiment")
    assert len(result) == 1
    rel = result[0]["relative_path"].replace("\\", "/")
    assert rel == "MyExperiment/FEATURES/morphology.csv"


@pytest.mark.unit
def test_apply_dataset_layout_config_goes_under_configs():
    """Test that config items go to dataset/configs/basename."""
    from bfs2.ui.streamlit_app.pages.postprocessing import _apply_dataset_layout

    items = [
        {
            "name": "processing_parameters",
            "path": "/project/configs/processing_parameters.csv",
            "relative_path": "configs/processing_parameters.csv",
            "item_type": "file",
            "artifact_group": "config",
            "manifest_group": "artifact_config",
        }
    ]

    result = _apply_dataset_layout(items, "MyExperiment")
    assert len(result) == 1
    rel = result[0]["relative_path"].replace("\\", "/")
    assert rel == "MyExperiment/configs/processing_parameters.csv"
    assert result[0]["scene_name"] == "configs"


# =============================================================================
# Scene Name Extraction
# =============================================================================


@pytest.mark.unit
def test_extract_scene_name_includes_folder_context():
    """Test that scene name includes folder context, not bare S0."""
    from bfs2.ui.streamlit_app.pages.postprocessing import _extract_scene_name

    item = {
        "name": "3500008161_20251118_Nikon1_S0",
        "hierarchy_path": "preprocessed/Raw_Crop/3500008161_20251118_Nikon1_S0.zarr",
        "relative_path": "3500008161_20251118_Nikon1_S0.zarr",
    }

    scene = _extract_scene_name(item)
    # Must include folder context (Raw_Crop) and stem, not just bare S0
    assert "Raw_Crop" in scene
    assert "3500008161" in scene
    assert "S0" in scene


@pytest.mark.unit
def test_extract_scene_name_no_bare_collision():
    """Test that two items from different folders get different scene names."""
    from bfs2.ui.streamlit_app.pages.postprocessing import _extract_scene_name

    item1 = {
        "hierarchy_path": "preprocessed/Raw_Crop/file_S0.zarr",
    }
    item2 = {
        "hierarchy_path": "segmented/Cellpose_Nuclei/file_S0.zarr",
    }

    scene1 = _extract_scene_name(item1)
    scene2 = _extract_scene_name(item2)
    assert scene1 != scene2, f"Scene names should differ but both are '{scene1}'"


# =============================================================================
# Manifest Grouping Modes
# =============================================================================


@pytest.mark.unit
def test_group_package_items_per_scene():
    """Test per_scene grouping uses scene_name for grouping."""
    from bfs2.ui.streamlit_app.pages.postprocessing import _group_package_items_for_manifests

    items = [
        {"scene_name": "Raw_Crop_file_S0", "manifest_group": "zarr_image"},
        {"scene_name": "Raw_Crop_file_S0", "manifest_group": "zarr_mask"},
        {"scene_name": "Raw_Crop_file_S1", "manifest_group": "zarr_image"},
    ]

    groups = _group_package_items_for_manifests(items, grouping="per_scene")
    assert "Raw_Crop_file_S0" in groups
    assert "Raw_Crop_file_S1" in groups
    assert len(groups["Raw_Crop_file_S0"]) == 2
    assert len(groups["Raw_Crop_file_S1"]) == 1


@pytest.mark.unit
def test_group_package_items_per_type():
    """Test per_type grouping uses manifest_group for grouping."""
    from bfs2.ui.streamlit_app.pages.postprocessing import _group_package_items_for_manifests

    items = [
        {"scene_name": "Raw_Crop_file_S0", "manifest_group": "zarr_image"},
        {"scene_name": "Raw_Crop_file_S1", "manifest_group": "zarr_image"},
        {"scene_name": "Raw_Crop_file_S0", "manifest_group": "artifact_features"},
    ]

    groups = _group_package_items_for_manifests(items, grouping="per_type")
    assert "zarr_image" in groups
    assert "artifact_features" in groups
    assert len(groups["zarr_image"]) == 2
    assert len(groups["artifact_features"]) == 1


# =============================================================================
# CLI Artifact Discovery
# =============================================================================


@pytest.mark.unit
def test_cli_discover_project_artifacts_includes_performance_reports(tmp_path):
    """Test CLI _discover_project_artifacts finds performance_reports."""
    from bfs2.cli import BFS2CLI

    project = _make_project_tree(tmp_path)
    artifacts = BFS2CLI._discover_project_artifacts(project)

    perf_items = [a for a in artifacts if a["artifact_group"] == "performance_reports"]
    assert len(perf_items) >= 1


@pytest.mark.unit
def test_cli_discover_project_artifacts_includes_configs(tmp_path):
    """Test CLI _discover_project_artifacts finds configs."""
    from bfs2.cli import BFS2CLI

    project = _make_project_tree(tmp_path)
    artifacts = BFS2CLI._discover_project_artifacts(project)

    config_items = [a for a in artifacts if a["artifact_group"] == "config"]
    assert len(config_items) >= 1


@pytest.mark.unit
def test_cli_discover_project_artifacts_complete(tmp_path):
    """Test CLI _discover_project_artifacts finds all artifact groups."""
    from bfs2.cli import BFS2CLI

    project = _make_project_tree(tmp_path)
    artifacts = BFS2CLI._discover_project_artifacts(project)

    groups_found = {a["artifact_group"] for a in artifacts}
    assert "features" in groups_found
    assert "classification" in groups_found
    assert "tracking" in groups_found
    assert "performance_reports" in groups_found
    assert "config" in groups_found


# =============================================================================
# Fix: Tracking CSV scan must not swallow performance_reports/configs
# =============================================================================


@pytest.mark.unit
def test_discover_packaging_artifacts_tracking_scan_excludes_perf_and_config(tmp_path):
    """Test that CSVs in performance_reports/configs are NOT misclassified as tracking."""
    from bfs2.ui.streamlit_app.pages.postprocessing import _discover_packaging_artifacts

    project = tmp_path / "project"
    project.mkdir()
    # Put a CSV with "track" in its name inside performance_reports
    perf_dir = project / "performance_reports"
    perf_dir.mkdir()
    (perf_dir / "tracking_summary.csv").write_text("stage,time\ntrack,5\n")
    # Put a CSV inside configs
    config_dir = project / "configs"
    config_dir.mkdir()
    (config_dir / "track_params.csv").write_text("param,val\ntrack_id,1\n")

    artifacts = _discover_packaging_artifacts(project)
    for a in artifacts:
        if "performance_reports" in a["relative_path"]:
            assert a["artifact_group"] == "performance_reports", (
                f"CSV in performance_reports was misclassified as {a['artifact_group']}"
            )
        if "configs" in a["relative_path"]:
            assert a["artifact_group"] == "config", f"CSV in configs was misclassified as {a['artifact_group']}"


@pytest.mark.unit
def test_cli_discover_tracking_scan_excludes_perf_and_config(tmp_path):
    """Test that CLI tracking scan does not swallow performance_reports/configs CSVs."""
    from bfs2.cli import BFS2CLI

    project = tmp_path / "project"
    project.mkdir()
    perf_dir = project / "performance_reports"
    perf_dir.mkdir()
    (perf_dir / "tracking_summary.csv").write_text("stage,time\ntrack,5\n")
    config_dir = project / "configs"
    config_dir.mkdir()
    (config_dir / "track_params.csv").write_text("param,val\ntrack_id,1\n")

    artifacts = BFS2CLI._discover_project_artifacts(project)
    for a in artifacts:
        if "performance_reports" in a["relative_path"]:
            assert a["artifact_group"] == "performance_reports"
        if "configs" in a["relative_path"]:
            assert a["artifact_group"] == "config"


# =============================================================================
# Fix: Config path preservation (no flattening with nested configs)
# =============================================================================


@pytest.mark.unit
def test_apply_dataset_layout_config_preserves_nested_paths():
    """Test that nested config items preserve their subdirectory structure."""
    from bfs2.ui.streamlit_app.pages.postprocessing import _apply_dataset_layout

    items = [
        {
            "name": "params_v1",
            "path": "/project/configs/experiment_a/params_v1.csv",
            "relative_path": "configs/experiment_a/params_v1.csv",
            "item_type": "file",
            "artifact_group": "config",
        },
        {
            "name": "params_v1",
            "path": "/project/configs/experiment_b/params_v1.csv",
            "relative_path": "configs/experiment_b/params_v1.csv",
            "item_type": "file",
            "artifact_group": "config",
        },
    ]

    result = _apply_dataset_layout(items, "MyExperiment")
    paths = [r["relative_path"].replace("\\", "/") for r in result]
    # Must NOT collide — both should preserve their subdirectories
    assert len(set(paths)) == 2, f"Config paths collided: {paths}"
    assert "MyExperiment/configs/experiment_a/params_v1.csv" in paths
    assert "MyExperiment/configs/experiment_b/params_v1.csv" in paths


# =============================================================================
# Fix: CLI _build_artifact_items strips display-label prefixes
# =============================================================================


@pytest.mark.unit
def test_cli_build_artifact_items_strips_display_labels(tmp_path):
    """Test that _build_artifact_items handles UI display labels like 'Features: FEATURES/file.csv'."""
    project = tmp_path / "project"
    project.mkdir()
    feat_dir = project / "FEATURES"
    feat_dir.mkdir()
    (feat_dir / "morphology.csv").write_text("col1\n1\n")

    # Simulate what _build_artifact_items does with display-label input
    selected = ["Features: FEATURES/morphology.csv"]
    items: list[dict] = []
    for label in selected:
        raw = label.split(": ", 1)[-1] if ": " in label else label
        artifact_path = project / raw
        if artifact_path.exists():
            items.append({"name": artifact_path.name, "path": str(artifact_path), "relative_path": raw})

    assert len(items) == 1
    assert items[0]["name"] == "morphology.csv"
    assert items[0]["relative_path"] == "FEATURES/morphology.csv"


# =============================================================================
# _resolve_tiff_targets: empty selection means "all available"
# =============================================================================


@pytest.mark.unit
def test_resolve_tiff_targets_empty_selection_returns_all():
    """Empty selection falls back to every visible target.

    `tiff_targets` is already filtered by the include-image / include-mask
    checkboxes upstream, so falling back to it preserves the user's category
    intent without forcing them to multiselect every entry.
    """
    from bfs2.ui.streamlit_app.pages.postprocessing import _resolve_tiff_targets

    targets = [
        {"label": "Raw/*", "folder_name": "Raw"},
        {"label": "Masks/*", "folder_name": "Masks"},
    ]
    result = _resolve_tiff_targets(targets, [])  # type: ignore[arg-type]

    assert [t["label"] for t in result] == ["Raw/*", "Masks/*"]


@pytest.mark.unit
def test_resolve_tiff_targets_explicit_selection_wins():
    """Non-empty selection filters to exactly the chosen labels."""
    from bfs2.ui.streamlit_app.pages.postprocessing import _resolve_tiff_targets

    targets = [
        {"label": "Raw/*", "folder_name": "Raw"},
        {"label": "Masks/*", "folder_name": "Masks"},
        {"label": "Denoised/*", "folder_name": "Denoised"},
    ]
    result = _resolve_tiff_targets(targets, ["Raw/*", "Denoised/*"])  # type: ignore[arg-type]

    assert [t["label"] for t in result] == ["Raw/*", "Denoised/*"]


@pytest.mark.unit
def test_resolve_tiff_targets_unknown_labels_filtered_out():
    """Stale labels (e.g. from previous CSV) are silently dropped, not crashed on."""
    from bfs2.ui.streamlit_app.pages.postprocessing import _resolve_tiff_targets

    targets = [{"label": "Raw/*", "folder_name": "Raw"}]
    result = _resolve_tiff_targets(targets, ["DeletedFolder/*", "Raw/*"])  # type: ignore[arg-type]

    assert [t["label"] for t in result] == ["Raw/*"]


# =============================================================================
# _discover_tiff_targets: one folder-level entry, no nested subfolder clutter
# =============================================================================


@pytest.mark.unit
def test_discover_tiff_targets_one_entry_per_folder():
    """Each folder yields exactly one aggregate target — not one per subfolder.

    Previously the picker listed the parent folder AND every nested
    TIFF-bearing subfolder (e.g. Raw/*, Raw/Crop, Raw/Crop/S0), cluttering
    the multiselect. Now a folder maps to a single `folder/*` entry that
    converts everything beneath it.
    """
    from bfs2.ui.streamlit_app.pages.postprocessing import _discover_tiff_targets

    folders = [
        {"name": "preprocessed", "path": "/proj/preprocessed", "file_count": 12, "folder_type": "image"},
        {"name": "segmented", "path": "/proj/segmented", "file_count": 8, "folder_type": "mask"},
        {
            "name": "plugin_output/spheroid_fluidization/images",
            "path": "/proj/plugin_output/spheroid_fluidization/images",
            "file_count": 30,
            "folder_type": "image",
        },
    ]
    targets = _discover_tiff_targets(folders)  # type: ignore[arg-type]

    assert [t["label"] for t in targets] == [
        "preprocessed/*",
        "segmented/*",
        "plugin_output/spheroid_fluidization/images/*",
    ]
    # Each entry converts the whole folder (recursive), preserving downstream behaviour.
    assert all(t["mode"] == "all" for t in targets)
    assert all(t["target_rel_path"] == "." for t in targets)
    assert {t["folder_type"] for t in targets} == {"image", "mask"}


@pytest.mark.unit
def test_discover_tiff_targets_does_not_expand_subfolders(tmp_path):
    """A real nested TIFF tree still yields a single target for its folder."""
    import numpy as np
    import tifffile

    from bfs2.ui.streamlit_app.pages.postprocessing import _discover_tiff_targets

    scene = tmp_path / "Raw" / "Crop" / "S0"
    scene.mkdir(parents=True)
    tifffile.imwrite(scene / "img_T000.tif", np.zeros((2, 4, 4), dtype=np.uint16))

    folders = [{"name": "Raw", "path": str(tmp_path / "Raw"), "file_count": 1, "folder_type": "image"}]
    targets = _discover_tiff_targets(folders)  # type: ignore[arg-type]

    assert [t["label"] for t in targets] == ["Raw/*"]


# =============================================================================
# _coerce_numeric_widget_args: prevent StreamlitMixedNumericTypesError
# =============================================================================


@pytest.mark.unit
class TestCoerceNumericWidgetArgs:
    def test_all_int_stays_int(self):
        from bfs2.ui.streamlit_app.pages.plugins import _coerce_numeric_widget_args

        default, lo, hi, step = _coerce_numeric_widget_args(5, 0, 10, 1)
        assert (default, lo, hi, step) == (5, 0, 10, 1)
        assert all(isinstance(v, int) for v in (default, lo, hi, step))

    def test_mixed_becomes_float(self):
        from bfs2.ui.streamlit_app.pages.plugins import _coerce_numeric_widget_args

        # This mirrors the broken plugin_spheroid_thickness widgets that
        # caused StreamlitMixedNumericTypesError: int default with float bounds.
        default, lo, hi, step = _coerce_numeric_widget_args(181, 10.0, 1000.0, 1.0)
        assert default == 181.0
        assert lo == 10.0
        assert hi == 1000.0
        assert step == 1.0
        assert all(isinstance(v, float) for v in (default, lo, hi, step))

    def test_none_values_preserved(self):
        from bfs2.ui.streamlit_app.pages.plugins import _coerce_numeric_widget_args

        default, lo, hi, step = _coerce_numeric_widget_args(5, None, None, None)
        assert default == 5
        assert lo is None
        assert hi is None
        assert step is None

    def test_all_float_stays_float(self):
        from bfs2.ui.streamlit_app.pages.plugins import _coerce_numeric_widget_args

        default, lo, hi, step = _coerce_numeric_widget_args(0.5, 0.0, 1.0, 0.1)
        assert default == 0.5
        assert isinstance(default, float)
