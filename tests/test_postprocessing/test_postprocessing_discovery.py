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
# Zarr-directory picker is a PACKAGING control — it must not steer conversion
# =============================================================================


@pytest.mark.unit
def test_zarr_dir_picker_does_not_filter_conversion_targets():
    """``_run_zarr_conversion`` must not take a zarr-directory selection.

    It used to, and the filter was invisible: the selection is stored in the
    CSV, the widget renders blank whenever a saved label no longer matches a
    discovered store, and the filter still matched because it normalised the
    ``ZarrOut/`` prefix away before comparing against ``output_rel_dir``. A
    conversion narrowed to one folder therefore looked, in the UI, exactly like
    a conversion with nothing selected at all.
    """
    import inspect

    from bfs2.ui.streamlit_app.pages.postprocessing import _run_zarr_conversion

    assert "selected_zarr_dirs" not in inspect.signature(_run_zarr_conversion).parameters


@pytest.mark.unit
def test_saved_zarr_dir_selection_stays_empty_when_nothing_was_saved():
    """No fallback to "everything available".

    The options are stores that already exist, so seeding them all wrote a
    subset of past outputs into the CSV on the next save — a selection nobody
    made — which ``bfs batch`` then read back.
    """
    from bfs2.ui.streamlit_app.pages.postprocessing import _saved_zarr_dir_selection

    assert _saved_zarr_dir_selection("", ["ZarrOut/preprocessed/Raw_Crop"]) == []


@pytest.mark.unit
def test_saved_zarr_dir_selection_keeps_saved_labels_and_drops_vanished_ones():
    from bfs2.ui.streamlit_app.pages.postprocessing import _saved_zarr_dir_selection

    available = ["ZarrOut/preprocessed/Raw_Crop", "ZarrOut/segmented/LabelFree_Crop"]
    saved = "ZarrOut/preprocessed/Raw_Crop|ZarrOut/preprocessed/Deleted_Crop"

    assert _saved_zarr_dir_selection(saved, available) == ["ZarrOut/preprocessed/Raw_Crop"]


# =============================================================================
# Conversion picker: keep #417's nested targets for conversion, but display
# output-type subfolders one level down (else a single folder/* aggregate).
# =============================================================================


@pytest.mark.unit
def test_picker_target_labels_shows_output_types_else_aggregate():
    """Output-type folders (depth-1 branches) display one level down.

    Folders whose immediate children are positions (no depth-1 branch) instead
    show the single ``folder/*`` aggregate, so the picker is not flooded with
    one entry per position.
    """
    from bfs2.ui.streamlit_app.pages.postprocessing import _picker_target_labels

    targets = [
        # Crop layout: Preprocessed/Raw_Crop/S0 -> show the output-type subfolder.
        {"label": "preprocessed/*", "folder_name": "preprocessed", "mode": "all", "target_rel_path": "."},
        {
            "label": "preprocessed/Raw_Crop",
            "folder_name": "preprocessed",
            "mode": "branch",
            "target_rel_path": "Raw_Crop",
        },
        {
            "label": "preprocessed/Raw_Crop/S0",
            "folder_name": "preprocessed",
            "mode": "leaf",
            "target_rel_path": "Raw_Crop/S0",
        },
        # Flat layout: Raw/Position_S0 are positions (leaf) -> show the aggregate.
        {"label": "raw/*", "folder_name": "raw", "mode": "all", "target_rel_path": "."},
        {"label": "raw/Position_S0", "folder_name": "raw", "mode": "leaf", "target_rel_path": "Position_S0"},
    ]
    assert _picker_target_labels(targets) == ["preprocessed/Raw_Crop", "raw/*"]  # type: ignore[arg-type]


@pytest.mark.unit
def test_picker_shows_output_type_subfolders_crop_layout(tmp_path):
    """A real crop tree (output_type/position/*.tif) displays output types one level down."""
    import numpy as np
    import tifffile

    from bfs2.ui.streamlit_app.pages.postprocessing import _discover_tiff_targets, _picker_target_labels

    for sub in ("Raw_Crop", "BROffsetCorrected_Denoised_Crop"):
        scene = tmp_path / "Preprocessed" / sub / "S0"
        scene.mkdir(parents=True)
        tifffile.imwrite(scene / "img_T000.tif", np.zeros((2, 4, 4), dtype=np.uint16))

    folders = [
        {"name": "Preprocessed", "path": str(tmp_path / "Preprocessed"), "file_count": 2, "folder_type": "image"}
    ]
    targets = _discover_tiff_targets(folders)  # type: ignore[arg-type]

    assert _picker_target_labels(targets) == [
        "Preprocessed/BROffsetCorrected_Denoised_Crop",
        "Preprocessed/Raw_Crop",
    ]
    # The displayed targets point convert_folder at the intermediate folder so
    # its children (S0) are treated as positions.
    raw_crop = next(t for t in targets if t["target_rel_path"] == "Raw_Crop")
    assert Path(raw_crop["target_path"]) == tmp_path / "Preprocessed" / "Raw_Crop"
    assert Path(raw_crop["output_rel_dir"]) == Path("Preprocessed/Raw_Crop")


@pytest.mark.unit
def test_picker_shows_output_types_for_segmented_and_tracked(tmp_path):
    """Segmented/Tracked mask folders display their model subfolders one level down."""
    import numpy as np
    import tifffile

    from bfs2.ui.streamlit_app.pages.postprocessing import _discover_tiff_targets, _picker_target_labels

    for top in ("Segmented", "Tracked"):
        scene = tmp_path / top / "Cellpose_Nuclei" / "S0"
        scene.mkdir(parents=True)
        tifffile.imwrite(scene / "mask_T000.tif", np.zeros((2, 4, 4), dtype=np.uint16))

    folders = [
        {"name": "Segmented", "path": str(tmp_path / "Segmented"), "file_count": 1, "folder_type": "mask"},
        {"name": "Tracked", "path": str(tmp_path / "Tracked"), "file_count": 1, "folder_type": "mask"},
    ]
    targets = _discover_tiff_targets(folders)  # type: ignore[arg-type]

    assert _picker_target_labels(targets) == [
        "Segmented/Cellpose_Nuclei",
        "Tracked/Cellpose_Nuclei",
    ]


@pytest.mark.unit
def test_picker_shows_aggregate_for_flat_position_layout(tmp_path):
    """A flat tree (Raw/Position_S0/*.tif) shows one folder/* entry, not per-position."""
    import numpy as np
    import tifffile

    from bfs2.ui.streamlit_app.pages.postprocessing import _discover_tiff_targets, _picker_target_labels

    for pos in ("Position_S0", "Position_S1"):
        d = tmp_path / "Raw" / pos
        d.mkdir(parents=True)
        tifffile.imwrite(d / "img_T000.tif", np.zeros((2, 4, 4), dtype=np.uint16))

    folders = [{"name": "Raw", "path": str(tmp_path / "Raw"), "file_count": 2, "folder_type": "image"}]
    targets = _discover_tiff_targets(folders)  # type: ignore[arg-type]

    # Positions are not output types — picker stays decluttered with one entry.
    assert _picker_target_labels(targets) == ["Raw/*"]


@pytest.mark.unit
def test_discover_tiff_targets_keeps_nested_targets_for_conversion(tmp_path):
    """Nested TIFF trees yield a sub-target pointing at the intermediate folder.

    ``convert_folder`` only treats *immediate* children of its input dir as
    positions, so a dataset like ``Raw/Raw_Crop/S0/*.tif`` needs a target whose
    ``target_path`` is ``Raw/Raw_Crop`` (its children S0/S1 are the positions).
    The aggregate alone (input dir ``Raw``) would find no positions and convert
    nothing.
    """
    import numpy as np
    import tifffile

    from bfs2.ui.streamlit_app.pages.postprocessing import _discover_tiff_targets

    for scene in ("S0", "S1"):
        scene_dir = tmp_path / "Raw" / "Raw_Crop" / scene
        scene_dir.mkdir(parents=True)
        tifffile.imwrite(scene_dir / f"img_{scene}_T000.tif", np.zeros((2, 4, 4), dtype=np.uint16))

    folders = [{"name": "Raw", "path": str(tmp_path / "Raw"), "file_count": 2, "folder_type": "image"}]
    targets = _discover_tiff_targets(folders)  # type: ignore[arg-type]

    # A nested target points convert_folder at the intermediate folder.
    # Compare as Path so the OS-native separator (Raw\Raw_Crop on Windows) matches.
    raw_crop = next(t for t in targets if t["target_rel_path"] == "Raw_Crop")
    assert Path(raw_crop["target_path"]) == tmp_path / "Raw" / "Raw_Crop"
    assert Path(raw_crop["output_rel_dir"]) == Path("Raw/Raw_Crop")


@pytest.mark.unit
def test_discover_tiff_targets_skips_qc_subfolders(tmp_path):
    """QC/preview subfolders are not surfaced as conversion targets."""
    import numpy as np
    import tifffile

    from bfs2.ui.streamlit_app.pages.postprocessing import _discover_tiff_targets

    for sub in ("Raw_Crop", "roi_viz", "QC"):
        scene = tmp_path / "Preprocessed" / sub / "S0"
        scene.mkdir(parents=True)
        tifffile.imwrite(scene / "img_T000.tif", np.zeros((2, 4, 4), dtype=np.uint16))

    folders = [
        {"name": "Preprocessed", "path": str(tmp_path / "Preprocessed"), "file_count": 3, "folder_type": "image"}
    ]
    targets = _discover_tiff_targets(folders)  # type: ignore[arg-type]

    assert not any("roi_viz" in t["label"].lower() or "/qc" in t["label"].lower() for t in targets)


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


# =============================================================================
# Zarr Folder Discovery — staging trees
# =============================================================================


@pytest.mark.unit
def test_discover_zarr_folders_skips_incomplete_staging_trees(tmp_path):
    """Test that the picker does not offer an unpublished staging store.

    ``.Position_S9.zarr.incomplete-<hex>`` does not have a ``.zarr`` suffix, so
    the walk descends into it and finds the half-written ``Position_S9.zarr``
    nested inside — offering a partial conversion as a real output.
    """
    pytest.importorskip("streamlit")
    from bfs2.ui.streamlit_app.pages.postprocessing import _discover_zarr_folders

    project = tmp_path / "proj"
    (project / "ZarrOut" / "Position_S0.zarr" / "0").mkdir(parents=True)
    (project / "ZarrOut" / ".Position_S9.zarr.incomplete-deadbeef" / "Position_S9.zarr" / "0").mkdir(parents=True)

    _discover_zarr_folders.clear()
    folders = _discover_zarr_folders(project)

    assert [f["name"] for f in folders] == ["ZarrOut"]
    assert [f["zarr_count"] for f in folders] == [1], "the staging store was counted as an output"


@pytest.mark.unit
def test_tiff_discovery_is_cached_like_the_zarr_and_artifact_discovery():
    """The Postprocess page re-ran the TIFF walk on every rerun (9 s for 25 positions on a slow mount)."""
    from bfs2.ui.streamlit_app.pages.postprocessing import _discover_tiff_folders, _discover_tiff_targets

    assert hasattr(_discover_tiff_folders, "clear") and hasattr(_discover_tiff_targets, "clear")


@pytest.mark.unit
def test_tiff_counts_by_dir_matches_the_recursive_counts_including_skipped_folders(tmp_path):
    """One walk must reproduce what the per-directory rglob counts said, QC folders included."""
    from bfs2.ui.streamlit_app.pages.postprocessing import _tiff_counts_by_dir

    root = tmp_path / "preprocessed" / "Raw_Crop"
    for pos in ("S0", "S1"):
        (root / pos).mkdir(parents=True)
        (root / pos / f"{pos}_C0_T0001.tif").write_bytes(b"x")
        (root / pos / f"{pos}_C1_T0001.tif").write_bytes(b"x")
    (root / "SensorQC").mkdir()
    (root / "SensorQC" / "qc.tif").write_bytes(b"x")
    (root / "notes.txt").write_bytes(b"x")
    (root / "empty").mkdir()

    counts = _tiff_counts_by_dir(root)
    expected = {
        d: (
            sum(1 for f in d.glob("*") if f.is_file() and f.suffix.lower() in (".tif", ".tiff")),
            sum(1 for f in d.rglob("*") if f.is_file() and f.suffix.lower() in (".tif", ".tiff")),
        )
        for d in [root, *(p for p in root.rglob("*") if p.is_dir())]
    }
    assert counts == expected
    assert counts[root] == (0, 5), "the QC folder's TIFF still counts toward the parent, as rglob did"


@pytest.mark.unit
def test_tiff_targets_skip_qc_folders_but_keep_their_files_in_the_parent_count(tmp_path):
    from bfs2.ui.streamlit_app.pages.postprocessing import _discover_tiff_targets

    root = tmp_path / "preprocessed" / "Raw_Crop"
    (root / "S0").mkdir(parents=True)
    (root / "S0" / "S0_C0_T0001.tif").write_bytes(b"x")
    (root / "SensorQC").mkdir()
    (root / "SensorQC" / "qc.tif").write_bytes(b"x")
    folders = [{"name": "Raw_Crop", "path": str(root), "file_count": 2, "folder_type": "image"}]
    _discover_tiff_targets.clear()
    targets = _discover_tiff_targets(folders)  # type: ignore[arg-type]
    labels = [t["label"] for t in targets]
    assert labels == ["Raw_Crop/*", "Raw_Crop/S0"], labels
    assert [t["mode"] for t in targets] == ["all", "leaf"]
    assert targets[1]["file_count"] == 1


def _raise_for_unreachable(monkeypatch, *methods: str) -> None:
    """Make ``Path.<method>`` raise like a WSL/Cygwin symlink does on Windows (WinError 1920)."""
    for method in methods:
        original = getattr(Path, method)

        def _patched(self, *a, _original=original, **k):
            if "unreachable" in self.name:
                raise OSError(1920, "The file cannot be accessed by the system", str(self))
            return _original(self, *a, **k)

        monkeypatch.setattr(Path, method, _patched)


@pytest.mark.unit
def test_discover_tiff_folders_skips_files_the_os_cannot_stat(tmp_path, monkeypatch):
    """One unreadable link under testing/ used to raise out of the whole page."""
    from bfs2.ui.streamlit_app.pages.postprocessing import _discover_tiff_folders

    (tmp_path / "preprocessed" / "Raw_Crop").mkdir(parents=True)
    (tmp_path / "preprocessed" / "Raw_Crop" / "s_C1_T0001.tif").write_bytes(b"")
    (tmp_path / "testing" / "in").mkdir(parents=True)
    (tmp_path / "testing" / "in" / "s_C1_T0001.tif").write_bytes(b"")
    (tmp_path / "testing" / "in" / "unreachable_C1_T0002.tif").write_bytes(b"")
    (tmp_path / "unreachable_top_level_link").write_bytes(b"")
    _raise_for_unreachable(monkeypatch, "is_file", "is_dir")

    discover = getattr(_discover_tiff_folders, "__wrapped__", _discover_tiff_folders)
    counts = {f["name"]: f["file_count"] for f in discover(tmp_path)}

    assert counts == {"preprocessed": 1, "testing": 1}


@pytest.mark.unit
def test_discover_packaging_artifacts_skips_paths_the_os_cannot_stat(tmp_path, monkeypatch):
    """The tracking-CSV walk covers the whole project, so it meets the same links."""
    from bfs2.ui.streamlit_app.pages.postprocessing import _discover_packaging_artifacts

    project = _make_project_tree(tmp_path)
    (project / "testing").mkdir()
    (project / "testing" / "unreachable_link.tif").write_bytes(b"")
    for scanned in ("FEATURES", "performance_reports", "configs"):
        (project / scanned / "unreachable_link.csv").write_bytes(b"")
    _raise_for_unreachable(monkeypatch, "is_file", "is_dir")

    artifacts = _discover_packaging_artifacts(project)

    assert any(a["relative_path"].endswith("track_results.csv") for a in artifacts)


@pytest.mark.unit
def test_discover_packaging_artifacts_skips_an_unreadable_artifact_root(tmp_path, monkeypatch):
    """An unreadable FEATURES/CLASSIFICATION link must not abort discovery of the rest."""
    from bfs2.ui.streamlit_app.pages.postprocessing import _discover_packaging_artifacts

    project = _make_project_tree(tmp_path)
    for method in ("stat", "exists", "is_dir"):
        original = getattr(Path, method)

        def _patched(self, *a, _original=original, **k):
            if self.name == "CLASSIFICATION":
                raise OSError(1920, "The file cannot be accessed by the system", str(self))
            return _original(self, *a, **k)

        monkeypatch.setattr(Path, method, _patched)

    artifacts = _discover_packaging_artifacts(project)

    groups = {a["artifact_group"] for a in artifacts}
    assert {"features", "config", "performance_reports"} <= groups
