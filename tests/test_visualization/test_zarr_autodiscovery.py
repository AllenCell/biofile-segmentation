"""Tests for OME-Zarr autodiscovery in visualize, classification, and zarr_loaders.

Validates that scan_image_directories, scan_mask_directories, and
discover_zarr_subdirs correctly find .zarr datasets in both flat and
container directory layouts.
"""

from __future__ import annotations

from pathlib import Path

import pytest


def _make_minimal_zarr(path: Path) -> Path:
    """Create a minimal .zarr directory that passes the `.suffix == '.zarr'` check.

    Only a directory with the correct suffix is needed — discovery functions
    check path structure, not zarr file contents.
    """
    path.mkdir(parents=True, exist_ok=True)
    return path


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def flat_layout(tmp_path: Path) -> Path:
    """Flat layout: ZarrOut/Raw/Position_S0.zarr, ZarrOut/tracked/Position_S0.zarr."""
    zarr_out = tmp_path / "ZarrOut"
    _make_minimal_zarr(zarr_out / "Raw" / "Position_S0.zarr")
    _make_minimal_zarr(zarr_out / "tracked" / "Position_S0.zarr")
    return tmp_path


@pytest.fixture
def container_layout(tmp_path: Path) -> Path:
    """Container layout: ZarrOut/preprocessed/Raw_Crop/Position_S0.zarr, etc."""
    zarr_out = tmp_path / "ZarrOut"
    _make_minimal_zarr(zarr_out / "preprocessed" / "Raw_Crop" / "Position_S0.zarr")
    _make_minimal_zarr(zarr_out / "preprocessed" / "LabelFree_Crop" / "Position_S0.zarr")
    _make_minimal_zarr(zarr_out / "segmented" / "Cellpose_Nuclei" / "Position_S0.zarr")
    _make_minimal_zarr(zarr_out / "tracked" / "Cellpose_Nuclei_tracked" / "Position_S0.zarr")
    return tmp_path


@pytest.fixture
def container_layout_generic_names(tmp_path: Path) -> Path:
    """Container layout where children have generic names (no mask keywords).

    This tests that classification falls back to the parent directory name
    (segmented/, tracked/) instead of misclassifying children as images.
    """
    zarr_out = tmp_path / "ZarrOut"
    _make_minimal_zarr(zarr_out / "preprocessed" / "BROffsetCorrected_AttenuationCorrected_Crop" / "Position_S0.zarr")
    _make_minimal_zarr(zarr_out / "segmented" / "Cellpose_Nuclei" / "Position_S0.zarr")
    _make_minimal_zarr(zarr_out / "tracked" / "Nuclei" / "Position_S0.zarr")
    return tmp_path


@pytest.fixture
def mixed_layout(tmp_path: Path) -> Path:
    """Mixed: some flat, some container."""
    zarr_out = tmp_path / "ZarrOut"
    _make_minimal_zarr(zarr_out / "Raw" / "Position_S0.zarr")
    _make_minimal_zarr(zarr_out / "preprocessed" / "Denoised" / "Position_S0.zarr")
    _make_minimal_zarr(zarr_out / "tracked" / "Nuclei_tracked" / "Position_S0.zarr")
    return tmp_path


# ---------------------------------------------------------------------------
# Tests: visualize.py scan functions
# ---------------------------------------------------------------------------


class TestVisualizeScanImageDirectories:
    @pytest.mark.unit
    def test_scan_image_directories_flat_layout_finds_image_dirs(self, flat_layout: Path):
        """Flat layout exposes ZarrOut/Raw as an OME-Zarr image directory."""
        from bfs2.ui.streamlit_app.pages.visualize import scan_image_directories

        results = scan_image_directories(flat_layout)
        zarr_results = [(n, p) for n, p in results if n.startswith("OME-Zarr")]
        assert len(zarr_results) == 1
        assert zarr_results[0] == ("OME-Zarr Raw", "ZarrOut/Raw")

    @pytest.mark.unit
    def test_scan_image_directories_container_layout_finds_image_dirs(self, container_layout: Path):
        """Container layout exposes preprocessed sub-dirs as OME-Zarr image directories."""
        from bfs2.ui.streamlit_app.pages.visualize import scan_image_directories

        results = scan_image_directories(container_layout)
        zarr_results = [(n, p) for n, p in results if n.startswith("OME-Zarr")]
        names = {n for n, _ in zarr_results}
        paths = {p for _, p in zarr_results}
        assert "OME-Zarr preprocessed/Raw_Crop" in names
        assert "OME-Zarr preprocessed/LabelFree_Crop" in names
        assert "ZarrOut/preprocessed/Raw_Crop" in paths
        assert "ZarrOut/preprocessed/LabelFree_Crop" in paths

    @pytest.mark.unit
    def test_scan_image_directories_container_layout_excludes_mask_children(self, container_layout: Path):
        """Container layout excludes mask/tracked children from image directories."""
        from bfs2.ui.streamlit_app.pages.visualize import scan_image_directories

        results = scan_image_directories(container_layout)
        zarr_names = {n for n, _ in results if n.startswith("OME-Zarr")}
        # segmented and tracked container children should NOT appear in image dirs
        assert not any("segmented" in n.lower() for n in zarr_names)
        assert not any("tracked" in n.lower() for n in zarr_names)

    @pytest.mark.unit
    def test_scan_image_directories_mixed_layout_finds_all_image_dirs(self, mixed_layout: Path):
        """Mixed layout returns both flat and container image directories."""
        from bfs2.ui.streamlit_app.pages.visualize import scan_image_directories

        results = scan_image_directories(mixed_layout)
        zarr_results = [(n, p) for n, p in results if n.startswith("OME-Zarr")]
        paths = {p for _, p in zarr_results}
        assert "ZarrOut/Raw" in paths
        assert "ZarrOut/preprocessed/Denoised" in paths

    @pytest.mark.unit
    def test_scan_image_directories_empty_zarr_out_returns_empty(self, tmp_path: Path):
        """Empty ZarrOut directory returns no results."""
        from bfs2.ui.streamlit_app.pages.visualize import scan_image_directories

        (tmp_path / "ZarrOut").mkdir()
        results = scan_image_directories(tmp_path)
        assert results == []


class TestVisualizeScanMaskDirectories:
    @pytest.mark.unit
    def test_scan_mask_directories_flat_layout_finds_mask_dirs(self, flat_layout: Path):
        """Flat layout exposes ZarrOut/tracked as an OME-Zarr mask directory."""
        from bfs2.ui.streamlit_app.pages.visualize import scan_mask_directories

        results = scan_mask_directories(flat_layout)
        zarr_results = [(n, p) for n, p in results if n.startswith("OME-Zarr")]
        assert len(zarr_results) == 1
        assert zarr_results[0] == ("OME-Zarr tracked", "ZarrOut/tracked")

    @pytest.mark.unit
    def test_scan_mask_directories_container_layout_finds_mask_dirs(self, container_layout: Path):
        """Container layout exposes segmented/tracked sub-dirs as OME-Zarr mask directories."""
        from bfs2.ui.streamlit_app.pages.visualize import scan_mask_directories

        results = scan_mask_directories(container_layout)
        zarr_results = [(n, p) for n, p in results if n.startswith("OME-Zarr")]
        names = {n for n, _ in zarr_results}
        paths = {p for _, p in zarr_results}
        assert "OME-Zarr segmented/Cellpose_Nuclei" in names
        assert "OME-Zarr tracked/Cellpose_Nuclei_tracked" in names
        assert "ZarrOut/segmented/Cellpose_Nuclei" in paths
        assert "ZarrOut/tracked/Cellpose_Nuclei_tracked" in paths

    @pytest.mark.unit
    def test_scan_mask_directories_mixed_layout_finds_mask_dirs(self, mixed_layout: Path):
        """Mixed layout returns tracked sub-dirs from container layout."""
        from bfs2.ui.streamlit_app.pages.visualize import scan_mask_directories

        results = scan_mask_directories(mixed_layout)
        zarr_results = [(n, p) for n, p in results if n.startswith("OME-Zarr")]
        paths = {p for _, p in zarr_results}
        assert "ZarrOut/tracked/Nuclei_tracked" in paths


# ---------------------------------------------------------------------------
# Tests: classification.py scan functions
# ---------------------------------------------------------------------------


class TestClassificationScanImageDirectories:
    @pytest.mark.unit
    def test_scan_image_directories_container_layout_finds_image_dirs(self, container_layout: Path):
        """Container layout exposes preprocessed sub-dirs as OME-Zarr image directories."""
        from bfs2.ui.streamlit_app.pages.classification import scan_image_directories

        results = scan_image_directories(container_layout)
        zarr_results = [(n, p) for n, p in results if n.startswith("OME-Zarr")]
        names = {n for n, _ in zarr_results}
        assert "OME-Zarr preprocessed/Raw_Crop" in names
        assert "OME-Zarr preprocessed/LabelFree_Crop" in names

    @pytest.mark.unit
    def test_scan_image_directories_flat_layout_finds_image_dirs(self, flat_layout: Path):
        """Flat layout exposes ZarrOut/Raw as an OME-Zarr image directory."""
        from bfs2.ui.streamlit_app.pages.classification import scan_image_directories

        results = scan_image_directories(flat_layout)
        zarr_results = [(n, p) for n, p in results if n.startswith("OME-Zarr")]
        assert ("OME-Zarr Raw", "ZarrOut/Raw") in zarr_results


class TestClassificationScanMaskDirectories:
    @pytest.mark.unit
    def test_scan_mask_directories_container_layout_finds_mask_dirs(self, container_layout: Path):
        """Container layout exposes segmented/tracked sub-dirs as OME-Zarr mask directories."""
        from bfs2.ui.streamlit_app.pages.classification import scan_mask_directories

        results = scan_mask_directories(container_layout)
        zarr_results = [(n, p) for n, p in results if n.startswith("OME-Zarr")]
        names = {n for n, _ in zarr_results}
        assert "OME-Zarr segmented/Cellpose_Nuclei" in names
        assert "OME-Zarr tracked/Cellpose_Nuclei_tracked" in names

    @pytest.mark.unit
    def test_scan_mask_directories_flat_layout_finds_mask_dirs(self, flat_layout: Path):
        """Flat layout exposes ZarrOut/tracked as an OME-Zarr mask directory."""
        from bfs2.ui.streamlit_app.pages.classification import scan_mask_directories

        results = scan_mask_directories(flat_layout)
        zarr_results = [(n, p) for n, p in results if n.startswith("OME-Zarr")]
        assert ("OME-Zarr tracked", "ZarrOut/tracked") in zarr_results


# ---------------------------------------------------------------------------
# Tests: zarr_loaders.py discover_zarr_subdirs
# ---------------------------------------------------------------------------


class TestDiscoverZarrSubdirs:
    @pytest.mark.unit
    def test_discover_zarr_subdirs_flat_layout_classifies_correctly(self, flat_layout: Path):
        """Flat layout classifies Raw as image dir and tracked as mask dir."""
        from bfs2.visualization.zarr_loaders import discover_zarr_subdirs

        result = discover_zarr_subdirs(str(flat_layout / "ZarrOut"))
        assert result["raw_dir"] != ""
        assert "Raw" in Path(result["raw_dir"]).name
        assert result["mask_dir"] != ""
        assert len(result["image_dirs"]) >= 1
        assert len(result["mask_dirs"]) >= 1

    @pytest.mark.unit
    def test_discover_zarr_subdirs_container_layout_classifies_correctly(self, container_layout: Path):
        """Container layout classifies preprocessed children as image dirs and tracked/segmented as mask dirs."""
        from bfs2.visualization.zarr_loaders import discover_zarr_subdirs

        result = discover_zarr_subdirs(str(container_layout / "ZarrOut"))
        image_names = [Path(d).name for d in result["image_dirs"]]
        mask_names = [Path(d).name for d in result["mask_dirs"]]
        assert "Raw_Crop" in image_names or "LabelFree_Crop" in image_names
        assert "Cellpose_Nuclei" in mask_names or "Cellpose_Nuclei_tracked" in mask_names
        assert result["raw_dir"] != ""
        assert result["mask_dir"] != ""

    @pytest.mark.unit
    def test_discover_zarr_subdirs_nonexistent_path_returns_empty(self):
        """Nonexistent path returns empty result dict without raising."""
        from bfs2.visualization.zarr_loaders import discover_zarr_subdirs

        result = discover_zarr_subdirs("/nonexistent/path")
        assert result["raw_dir"] == ""
        assert result["mask_dir"] == ""
        assert result["image_dirs"] == []
        assert result["mask_dirs"] == []

    @pytest.mark.unit
    def test_discover_zarr_subdirs_container_layout_uses_parent_name(self, container_layout_generic_names: Path):
        """Container layout classifies by parent dir name when child names lack mask keywords."""
        from bfs2.visualization.zarr_loaders import discover_zarr_subdirs

        result = discover_zarr_subdirs(str(container_layout_generic_names / "ZarrOut"))
        image_names = [Path(d).name for d in result["image_dirs"]]
        mask_names = [Path(d).name for d in result["mask_dirs"]]
        # BROffsetCorrected_AttenuationCorrected_Crop is under preprocessed/ → image
        assert "BROffsetCorrected_AttenuationCorrected_Crop" in image_names
        # Cellpose_Nuclei is under segmented/ → mask (parent-based classification)
        assert "Cellpose_Nuclei" in mask_names
        # Nuclei is under tracked/ → mask (parent-based classification)
        assert "Nuclei" in mask_names
        assert result["mask_dir"] != ""

    @pytest.mark.unit
    def test_discover_zarr_subdirs_mixed_layout_classifies_correctly(self, mixed_layout: Path):
        """Mixed layout classifies both flat and container datasets correctly."""
        from bfs2.visualization.zarr_loaders import discover_zarr_subdirs

        result = discover_zarr_subdirs(str(mixed_layout / "ZarrOut"))
        image_names = [Path(d).name for d in result["image_dirs"]]
        mask_names = [Path(d).name for d in result["mask_dirs"]]
        assert "Raw" in image_names
        assert "Denoised" in image_names
        assert "Nuclei_tracked" in mask_names


# ---------------------------------------------------------------------------
# Tests: has_zarr detection in visualize.py
# ---------------------------------------------------------------------------


class TestHasZarrDetection:
    @pytest.mark.unit
    def test_has_zarr_children_flat_layout_returns_true(self, flat_layout: Path):
        """_has_zarr_children returns True when directory directly contains .zarr subdirs."""
        from bfs2.ui.streamlit_app.pages.visualize import _has_zarr_children

        zarr_out = flat_layout / "ZarrOut"
        assert _has_zarr_children(zarr_out / "Raw")

    @pytest.mark.unit
    def test_has_zarr_children_container_layout_returns_correct_depth(self, container_layout: Path):
        """_has_zarr_children returns False for container dirs but True for their .zarr children."""
        from bfs2.ui.streamlit_app.pages.visualize import _has_zarr_children

        zarr_out = container_layout / "ZarrOut"
        # preprocessed/ itself does NOT have .zarr children directly
        assert not _has_zarr_children(zarr_out / "preprocessed")
        # But preprocessed/Raw_Crop/ does
        assert _has_zarr_children(zarr_out / "preprocessed" / "Raw_Crop")


# ---------------------------------------------------------------------------
# Tests: staging trees left by an unpublished conversion
# ---------------------------------------------------------------------------


class TestStagingTreesAreNotSources:
    """A conversion stages into ``.<name>.zarr.incomplete-<hex8>/<name>.zarr``.

    That directory's own name does not end in ``.zarr``, so it survives every
    ``*.zarr`` filter — but the store nested one level inside it does not, and the
    loaders descend exactly one level to support the container layout. A folder
    holding nothing but a staging tree (what a publish failure now deliberately
    leaves behind) was therefore offered as a real Zarr source, and its unwritten
    chunks read back as zeros.
    """

    @pytest.mark.unit
    def test_discover_positions_zarr_skips_incomplete_staging_trees(self, tmp_path: Path):
        """Test that an unpublished staging store is not listed as a position."""
        from bfs2.visualization.zarr_loaders import discover_positions_zarr

        raw = tmp_path / "ZarrOut" / "Raw"
        _make_minimal_zarr(raw / ".Position_S9.zarr.incomplete-deadbeef" / "Position_S9.zarr")

        assert discover_positions_zarr(str(raw)) == []

    @pytest.mark.unit
    def test_discover_positions_zarr_still_lists_published_stores(self, tmp_path: Path):
        """Test that a staging tree beside a real store hides only itself."""
        from bfs2.visualization.zarr_loaders import discover_positions_zarr

        raw = tmp_path / "ZarrOut" / "Raw"
        _make_minimal_zarr(raw / "Position_S0.zarr")
        _make_minimal_zarr(raw / ".Position_S9.zarr.incomplete-deadbeef" / "Position_S9.zarr")

        assert discover_positions_zarr(str(raw)) == ["Position_S0"]

    @pytest.mark.unit
    def test_detect_source_type_ignores_incomplete_staging_trees(self, tmp_path: Path):
        """Test that a TIF folder holding a staging tree is still detected as TIF."""
        from bfs2.visualization.zarr_loaders import detect_source_type

        tif_dir = tmp_path / "preprocessed" / "Raw"
        (tif_dir / "Position_S0").mkdir(parents=True)
        (tif_dir / "Position_S0" / "img_C0_T0.tif").touch()
        _make_minimal_zarr(tif_dir / ".Position_S9.zarr.incomplete-deadbeef" / "Position_S9.zarr")

        assert detect_source_type(str(tif_dir)) == "tif"

    @pytest.mark.unit
    def test_discover_zarr_subdirs_skips_incomplete_staging_trees(self, tmp_path: Path):
        """Test that a staging tree is not offered as an image or mask directory."""
        from bfs2.visualization.zarr_loaders import discover_zarr_subdirs

        zarr_out = tmp_path / "ZarrOut"
        _make_minimal_zarr(zarr_out / "Raw" / "Position_S0.zarr")
        _make_minimal_zarr(zarr_out / ".Position_S9.zarr.incomplete-deadbeef" / "Position_S9.zarr")
        _make_minimal_zarr(zarr_out / "tracked" / ".Position_S9.zarr.incomplete-c0ffee42" / "Position_S9.zarr")

        result = discover_zarr_subdirs(str(zarr_out))

        assert [Path(d).name for d in result["image_dirs"]] == ["Raw"]
        assert result["mask_dirs"] == [], "an unpublished staging store was offered as a mask directory"
