"""Shared pytest fixtures for BFS2 testing.

This module provides reusable fixtures for generating synthetic data,
managing temporary directories, and providing common test parameters.
"""

import gc
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import tifffile


@pytest.fixture(autouse=True)
def _seg_memfix_off():
    """Every test starts with no seg_memfix token in force (off = the unswitched segmentation path).

    ``memfix.configure`` keeps a run's ``seg_memfix`` for the whole process, so a test that runs the
    orchestrator with tokens would otherwise switch them on for every later test on the worker; and a
    developer's own ``BFS_SEG_MEMFIX`` must not change what the suite tests. Tests opt in per test.

    A private MonkeyPatch, not the ``monkeypatch`` fixture: an autouse request would set that fixture up
    before every other one, so it would be torn down last -- a test's ``monkeypatch.chdir`` into a
    temporary directory would then still be in force when that directory is removed, which Windows
    refuses (WinError 32).
    """
    from bfs2.segmentation import memfix

    with pytest.MonkeyPatch.context() as mp:
        mp.delenv(memfix.ENV, raising=False)
        mp.setattr(memfix, "_config", memfix._Config())
        yield


@pytest.fixture(autouse=True)
def _no_shared_trt_cache():
    """The Docker image sets BFS2_TRT_CACHE_DIR; tests of the default engine folders opt out of it.

    Private MonkeyPatch for the same teardown-order reason as ``_seg_memfix_off``.
    """
    from bfs2.utils.trt_cache import TRT_CACHE_DIR_ENV

    with pytest.MonkeyPatch.context() as mp:
        mp.delenv(TRT_CACHE_DIR_ENV, raising=False)
        yield


@pytest.fixture(autouse=True)
def _no_host_cgroup(tmp_path_factory):
    """RAM budgets read the test host's own cgroup limit, so a CI container would cap every faked
    ``psutil.virtual_memory`` value. Tests see no cgroup unless they build one (``test_host_ram_budget``).

    Private MonkeyPatch for the same teardown-order reason as ``_seg_memfix_off``.
    """
    from bfs2.utils import memory

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(memory, "CGROUP_ROOT", tmp_path_factory.getbasetemp() / "no_cgroup")
        yield


@pytest.fixture(autouse=True)
def _no_czi_relay(request):
    """Remote CZI paths reach libCZI unrelayed, as on Windows and macOS, unless a test is marked ``czi_relay``.

    Tests of the remote reader drive a fake libCZI that never touches TLS; on Linux the real path
    would start a relay process per test. ``tests/test_io_czi_http_relay.py`` tests the relay.

    Private MonkeyPatch for the same teardown-order reason as ``_seg_memfix_off``.
    """
    from bfs2.io import czi_http_relay

    with pytest.MonkeyPatch.context() as mp:
        if not request.node.get_closest_marker("czi_relay"):
            mp.setattr(czi_http_relay, "relay_needed", lambda: False)
        yield


@pytest.fixture(autouse=True)
def _restore_main_module():
    """Put back the real ``__main__`` after each test.

    Every Streamlit script run (AppTest included) installs a fake ``__main__`` whose ``__file__`` is
    its script, and never restores it. On Windows, multiprocessing *spawns* workers, which re-run the
    parent's ``__main__`` from that path: a later test on the same xdist worker that starts a process
    pool then re-executes an AppTest temp script (``NameError: name '__args' is not defined``) and
    fails with BrokenProcessPool. Linux forks, so it never showed there.
    """
    main = sys.modules.get("__main__")
    yield
    if main is not None:
        sys.modules["__main__"] = main


# --- Qt application lifetime ---------------------------------------------
# PyQt6 destroys a QApplication as soon as its last Python reference goes. The
# per-module ``qapp`` fixtures this replaces returned ``QApplication([])`` and
# dropped it at teardown, so every Qt test ran under a fresh application and
# ended with none -- while the windows it built (reference cycles through their
# signal connections) survived as garbage. The cyclic GC then destroyed those
# widgets at whatever allocation next triggered it: with no QApplication, under a
# later one, or on a worker thread (zarr's thread pool in the tests that follow).
# That is the intermittent SIGSEGV of issue #700; core dumps put it in
# ``QStatusBar::showMessage`` on a stale wrapper (PyQt6) and in shiboken's
# ``runDeletionInMainThread`` (PySide6). One application for the session, and
# every test's windows destroyed on the main thread before the next test, removes
# both halves.


@pytest.fixture(scope="session")
def _qt_application():
    """The session's single QApplication, held until the session ends."""
    # qtpy raises QtBindingsNotFoundError -- an ImportError but NOT a
    # ModuleNotFoundError, which is all pytest 9.1 catches by default.
    pytest.importorskip("qtpy.QtWidgets", reason="no Qt binding installed", exc_type=ImportError)
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from qtpy.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    # Every Qt test ends with a full gc.collect() (see _dispose_top_level_widgets).
    # Without this that walks every object the imports created -- napari, Qt and
    # bfs2 are millions -- and cost 3.4x the Qt modules' serial runtime (39 s ->
    # 135 s). Freezing moves what already exists into a permanent generation, so a
    # collection scans only what the test itself allocated. The windows a test
    # builds are created after this point and are still collected as before.
    gc.freeze()
    yield app


@pytest.fixture
def qapp(_qt_application):
    """The session QApplication; every top-level widget is destroyed afterwards."""
    yield _qt_application
    _dispose_top_level_widgets(_qt_application)


def _dispose_top_level_widgets(app) -> None:
    """Close and delete every top-level widget now, on the main thread.

    ``gc.collect()`` then frees the Python wrappers while the application is
    still alive, instead of leaving them for a later collection to find.
    """
    from qtpy.QtCore import QEvent

    widgets = app.topLevelWidgets()
    if not widgets:
        return
    for widget in widgets:
        # A wrapper whose C++ object is already gone -- deleted by the test, or by a
        # closeEvent that tears down synchronously -- raises RuntimeError. Skip it
        # rather than abandon every widget after it.
        try:
            widget.close()
            widget.deleteLater()
        except RuntimeError:
            continue
    del widgets, widget  # these references would keep the wrappers out of the collection
    app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    gc.collect()


# --- AllenCell mirror detection -------------------------------------------
# AllenCell/biofile-segmentation is a public mirror of this repo. The sync
# strips every NEVER_SYNC path (.claude/, the sync workflows, the URL
# rewriters) from the tree it pushes, but the tests under tests/ DO cross,
# so a test that reads one of those files passes here and fails there.
#
# The marker is deliberately a *sibling* never-synced file, not the file any
# individual test reads: deleting a subject on this repo must still fail its
# test, and only a genuine mirror checkout — where all of them are gone —
# should skip.
_MIRROR_MARKER = Path(__file__).resolve().parents[1] / ".github/workflows/sync-pr-to-allencell.yml"
IS_ALLENCELL_MIRROR = not _MIRROR_MARKER.exists()


def pytest_collection_modifyitems(config, items):
    """Skip personal_repo_only tests when running on the AllenCell mirror."""
    if not IS_ALLENCELL_MIRROR:
        return
    skip = pytest.mark.skip(reason="asserts on a NEVER_SYNC path that is stripped from the AllenCell mirror")
    for item in items:
        if "personal_repo_only" in item.keywords:
            item.add_marker(skip)


# ============================================================================
# Synthetic Data Fixtures
# ============================================================================


@pytest.fixture
def synthetic_3d_volume() -> np.ndarray:
    """Generate small synthetic 3D volume for testing.

    Creates a volume with a bright central blob to enable ROI detection.

    Returns
    -------
    np.ndarray
        3D array of shape (20, 100, 100), dtype uint16
    """
    np.random.seed(42)
    # Create background with low noise
    volume = np.random.randint(50, 150, (20, 100, 100), dtype=np.uint16)
    # Add bright central blob for ROI detection (centered at z=10, y=50, x=50)
    z_center, y_center, x_center = 10, 50, 50
    for z in range(5, 15):
        for y in range(30, 70):
            for x in range(30, 70):
                # Distance from center
                dist = ((z - z_center) ** 2 + (y - y_center) ** 2 + (x - x_center) ** 2) ** 0.5
                if dist < 25:
                    volume[z, y, x] = np.uint16(min(5000 + np.random.randint(0, 1000), 65535))
    return volume


@pytest.fixture
def synthetic_4d_volume() -> np.ndarray:
    """Generate small synthetic 4D volume (Z, C, Y, X) for testing.

    Creates a volume with a bright central blob to enable ROI detection.

    Returns
    -------
    np.ndarray
        4D array of shape (20, 2, 100, 100), dtype uint16
    """
    np.random.seed(42)
    # Create background with low noise
    volume = np.random.randint(50, 150, (20, 2, 100, 100), dtype=np.uint16)
    # Add bright central blob for ROI detection
    z_center, y_center, x_center = 10, 50, 50
    for z in range(5, 15):
        for y in range(30, 70):
            for x in range(30, 70):
                dist = ((z - z_center) ** 2 + (y - y_center) ** 2 + (x - x_center) ** 2) ** 0.5
                if dist < 25:
                    for c in range(2):
                        volume[z, c, y, x] = np.uint16(min(5000 + np.random.randint(0, 1000), 65535))
    return volume


@pytest.fixture
def synthetic_nuclei_mask() -> np.ndarray:
    """Generate synthetic labeled mask with 2 nuclei.

    Returns
    -------
    np.ndarray
        3D labeled mask with 2 spherical nuclei
    """
    mask = np.zeros((10, 100, 100), dtype=np.uint16)
    # Nucleus 1: centered at (5, 35, 35)
    mask[3:7, 25:45, 25:45] = 1
    # Nucleus 2: centered at (5, 65, 65)
    mask[3:7, 55:75, 55:75] = 2
    return mask


@pytest.fixture
def synthetic_time_series() -> np.ndarray:
    """Generate synthetic time series with 5 timepoints.

    Returns
    -------
    np.ndarray
        4D array of shape (5, 10, 100, 100) - (T, Z, Y, X)
    """
    np.random.seed(42)
    # Create time series with slight intensity variation
    series = []
    for t in range(5):
        frame = np.random.randint(800 + t * 20, 1000 + t * 20, (10, 100, 100), dtype=np.uint16)
        series.append(frame)
    return np.array(series, dtype=np.uint16)


@pytest.fixture
def synthetic_nuclei_series() -> tuple[np.ndarray, np.ndarray]:
    """Generate synthetic time series with moving nuclei.

    Returns
    -------
    tuple
        (images, masks) - both (T, Z, Y, X) with 3 timepoints
    """
    np.random.seed(42)

    # Create 3 timepoints
    images = []
    masks = []

    for t in range(3):
        # Image with gradient background
        img = np.zeros((10, 100, 100), dtype=np.uint16)
        img[:] = np.random.randint(50, 150, (10, 100, 100))

        # Mask with 2 moving nuclei
        mask = np.zeros((10, 100, 100), dtype=np.uint16)

        # Nucleus 1: moves from left to right
        x1 = 30 + t * 10
        y1 = 35
        mask[3:7, y1 - 10 : y1 + 10, x1 - 10 : x1 + 10] = 1
        img[3:7, y1 - 10 : y1 + 10, x1 - 10 : x1 + 10] += 500

        # Nucleus 2: stays relatively still
        x2 = 65
        y2 = 65
        mask[3:7, y2 - 10 : y2 + 10, x2 - 10 : x2 + 10] = 2
        img[3:7, y2 - 10 : y2 + 10, x2 - 10 : x2 + 10] += 500

        images.append(img)
        masks.append(mask)

    return np.array(images, dtype=np.uint16), np.array(masks, dtype=np.uint16)


# ============================================================================
# File System Fixtures
# ============================================================================


@pytest.fixture
def temp_output_dir():
    """Create temporary directory for test outputs.

    Yields
    ------
    Path
        Path to temporary directory (auto-cleaned after test)
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def temp_tiff_file(temp_output_dir, synthetic_3d_volume):
    """Create temporary TIFF file with synthetic data.

    Parameters
    ----------
    temp_output_dir : Path
        Temporary directory fixture
    synthetic_3d_volume : np.ndarray
        Synthetic volume fixture

    Returns
    -------
    Path
        Path to created TIFF file
    """
    tiff_path = temp_output_dir / "test_volume.tif"
    tifffile.imwrite(tiff_path, synthetic_3d_volume)
    return tiff_path


@pytest.fixture
def temp_tiff_series(temp_output_dir, synthetic_time_series):
    """Create temporary TIFF time series.

    Parameters
    ----------
    temp_output_dir : Path
        Temporary directory fixture
    synthetic_time_series : np.ndarray
        Synthetic time series fixture

    Returns
    -------
    list[Path]
        List of paths to created TIFF files
    """
    paths = []
    for t in range(len(synthetic_time_series)):
        tiff_path = temp_output_dir / f"test_T{t:03d}.tif"
        tifffile.imwrite(tiff_path, synthetic_time_series[t])
        paths.append(tiff_path)
    return paths


# ============================================================================
# Parameter Fixtures
# ============================================================================


@pytest.fixture
def sample_parameters() -> dict[str, Any]:
    """Provide default test parameters for BFS2 pipeline.

    Returns
    -------
    dict
        Dictionary of test parameters
    """
    return {
        # Tracking parameters
        "track_max_distance": 50.0,
        "track_z_scale": 3.125,
        "track_gap_frames": 2,
        "track_min_track_length": 3,
        # Segmentation parameters
        "seg_flow_threshold": 0.4,
        "seg_cellprob_threshold": 0.0,
        "seg_min_size": 200,
        "anisotropy_ratio": 3.125,
        # Crop parameters
        "crop_percentage": 115,
        "crop_xy_only": True,
        # Preprocessing parameters
        "denoise_enabled": False,
        "blackref_enabled": False,
        "zatt_enabled": False,
        # File paths
        "project_root": "project/",
        "nuclei_channel_index": 0,
        "cyto_channel_index": 1,
    }


@pytest.fixture
def minimal_parameters() -> dict[str, str]:
    """Provide minimal parameters for quick testing.

    Returns
    -------
    dict
        Minimal parameter dictionary
    """
    return {
        "Parameter": "Value",
        "project_root": "test_project",
        "crop_enabled": "False",
    }


# ============================================================================
# Mock Fixtures
# ============================================================================


@pytest.fixture
def mock_streamlit_session():
    """Mock Streamlit session state for testing.

    Returns
    -------
    dict
        Mock session state dictionary
    """
    return {
        "parameters": {},
        "selected_file": None,
        "processing_stage": "load_data",
    }


# ============================================================================
# Utility Functions
# ============================================================================


def assert_volume_properties(volume: np.ndarray, expected_shape: tuple, expected_dtype: np.dtype):
    """Assert volume has expected properties.

    Parameters
    ----------
    volume : np.ndarray
        Volume to check
    expected_shape : tuple
        Expected shape
    expected_dtype : np.dtype
        Expected data type
    """
    assert volume.shape == expected_shape, f"Expected shape {expected_shape}, got {volume.shape}"
    assert volume.dtype == expected_dtype, f"Expected dtype {expected_dtype}, got {volume.dtype}"


def assert_labels_valid(mask: np.ndarray):
    """Assert labeled mask has valid labels.

    Parameters
    ----------
    mask : np.ndarray
        Labeled mask to validate
    """
    assert mask.min() >= 0, "Mask has negative labels"
    assert np.all(mask == mask.astype(np.uint16)), "Mask has non-integer labels"

    # Check for sequential labels (no gaps)
    unique_labels = np.unique(mask[mask > 0])
    if len(unique_labels) > 0:
        assert unique_labels[0] > 0, "Labels should start at 1"


def assert_files_exist(file_paths: list):
    """Assert all files in list exist.

    Parameters
    ----------
    file_paths : list
        List of file paths to check
    """
    for path in file_paths:
        assert Path(path).exists(), f"File does not exist: {path}"


# Make utility functions available as fixtures
@pytest.fixture
def assert_volume():
    """Fixture providing volume assertion function."""
    return assert_volume_properties


@pytest.fixture
def assert_labels():
    """Fixture providing label validation function."""
    return assert_labels_valid


# ============================================================================
# GPU/CuPy Fixtures
# ============================================================================


@pytest.fixture
def gpu_available():
    """Check if GPU/CuPy is available.

    Returns
    -------
    bool
        True if CuPy can be imported and GPU is available
    """
    # bfs2.utils.xp already imports CuPy and runs a kernel to prove the CUDA
    # runtime works (issue #236); reuse its answer instead of re-probing.
    from bfs2.utils.xp import HAS_CUPY

    return HAS_CUPY


@pytest.fixture
def skip_if_no_gpu(gpu_available):
    """Skip test if GPU is not available.

    Usage in tests:
        def test_something(skip_if_no_gpu):
            # Test will be skipped if no GPU
            pass
    """
    if not gpu_available:
        pytest.skip("GPU/CuPy not available")


@pytest.fixture
def cp_measure_costes_at_scale(monkeypatch):
    """cp_measure's own Costes at an explicit intensity scale, on whichever API is installed.

    cp_measure 0.3 takes ``scale_max``, refuses a 0-1 float image without it,
    and searches in float64 whatever the image dtype. Earlier versions search
    in the image dtype and infer the scale from it (1 for a float image), so
    they are handed float64 copies with the inference pointed at the scale.
    """
    import inspect

    cpm = pytest.importorskip("cp_measure.core.measurecolocalization")

    def run(pixels_1, pixels_2, masks, scale):
        if "scale_max" in inspect.signature(cpm.get_correlation_costes).parameters:
            return cpm.get_correlation_costes(pixels_1, pixels_2, masks, scale_max=scale)
        monkeypatch.setattr(cpm, "infer_scale", lambda _data: scale)
        return cpm.get_correlation_costes(
            np.asarray(pixels_1, dtype=np.float64), np.asarray(pixels_2, dtype=np.float64), masks
        )

    return run
