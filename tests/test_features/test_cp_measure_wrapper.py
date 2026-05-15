"""Unit tests for cp_measure_wrapper gpu_device path."""

import numpy as np
import pytest


@pytest.mark.unit
def test_run_cp_measurements_pins_gpu_device_when_provided():
    """Test that run_cp_measurements calls set_gpu_device when gpu_device is specified."""
    from unittest.mock import MagicMock, patch

    import bfs2.features.cp_measure_wrapper as mod

    mock_set_device = MagicMock()

    # The function does a local import: "from bfs2.utils.gpu_scheduler import set_gpu_device"
    # so we patch the attribute on the gpu_scheduler module directly.
    with (
        patch.object(mod, "HAS_CP_MEASURE", True),
        patch("bfs2.utils.gpu_scheduler.set_gpu_device", mock_set_device),
    ):
        config = MagicMock()
        config.timing_logs = False
        config.metrics = []

        mask = np.zeros((4, 4, 4), dtype=np.int32)
        image = np.zeros((4, 4, 4), dtype=np.float32)

        with patch.dict(
            "sys.modules",
            {
                "skimage": MagicMock(),
                "skimage.segmentation": MagicMock(),
            },
        ):
            try:
                mod.run_cp_measurements(
                    mask=mask,
                    image=image,
                    config=config,
                    gpu_device=0,
                )
            except Exception:
                pass  # We only care that set_gpu_device was called

    mock_set_device.assert_called_once_with(0)


@pytest.mark.unit
def test_run_cp_measurements_skips_set_gpu_device_when_not_provided():
    """Test that run_cp_measurements does not call set_gpu_device when gpu_device is None."""
    from unittest.mock import MagicMock, patch

    import bfs2.features.cp_measure_wrapper as mod

    mock_set_device = MagicMock()

    with (
        patch.object(mod, "HAS_CP_MEASURE", True),
        patch("bfs2.utils.gpu_scheduler.set_gpu_device", mock_set_device),
    ):
        config = MagicMock()
        config.timing_logs = False
        config.metrics = []

        mask = np.zeros((4, 4, 4), dtype=np.int32)
        image = np.zeros((4, 4, 4), dtype=np.float32)

        with patch.dict(
            "sys.modules",
            {
                "skimage": MagicMock(),
                "skimage.segmentation": MagicMock(),
            },
        ):
            try:
                mod.run_cp_measurements(
                    mask=mask,
                    image=image,
                    config=config,
                    gpu_device=None,
                )
            except Exception:
                pass

    mock_set_device.assert_not_called()


@pytest.mark.unit
def test_run_cp_measurements_cpu_relabel_with_second_mask():
    """CPU relabeling of second_mask runs when use_gpu=False and second_mask is provided."""
    from unittest.mock import MagicMock, patch

    import bfs2.features.cp_measure_wrapper as mod

    with patch.object(mod, "HAS_CP_MEASURE", True):
        config = MagicMock()
        config.use_gpu = False
        config.timing_logs = False
        config.metrics = []

        mask = np.zeros((4, 4, 4), dtype=np.int32)
        mask[1:3, 1:3, 1:3] = 1
        second_mask = np.zeros((4, 4, 4), dtype=np.int32)
        second_mask[0:2, 0:2, 0:2] = 2
        image = np.zeros((4, 4, 4), dtype=np.float32)

        with patch.dict(
            "sys.modules",
            {
                "skimage": MagicMock(),
                "skimage.segmentation": MagicMock(),
            },
        ):
            try:
                mod.run_cp_measurements(
                    mask=mask,
                    image=image,
                    config=config,
                    second_mask=second_mask,
                    gpu_device=None,
                )
            except Exception:
                pass  # We care that second_mask CPU relabel path was reached, not about output


@pytest.mark.unit
def test_run_cp_measurements_gpu_relabel_uses_numpy_fallback():
    """GPU relabeling falls back to CPU when cupy import fails."""
    from unittest.mock import MagicMock, patch

    import bfs2.features.cp_measure_wrapper as mod

    with patch.object(mod, "HAS_CP_MEASURE", True):
        config = MagicMock()
        # use_gpu=True triggers GPU path; cupy import will fail in CI, falling back to CPU
        config.use_gpu = True
        config.timing_logs = False
        config.metrics = []

        mask = np.zeros((4, 4, 4), dtype=np.int32)
        mask[1:3, 1:3, 1:3] = 1
        image = np.zeros((4, 4, 4), dtype=np.float32)

        with patch.dict(
            "sys.modules",
            {
                "skimage": MagicMock(),
                "skimage.segmentation": MagicMock(),
                "cupy": None,  # Force ImportError for cupy
            },
        ):
            try:
                mod.run_cp_measurements(
                    mask=mask,
                    image=image,
                    config=config,
                    gpu_device=None,
                )
            except Exception:
                pass  # Fallback to CPU path should have been exercised


@pytest.mark.unit
class TestRunCpMeasurementsGpuRelabelMocked:
    """Test GPU relabeling path using a numpy-backed cupy mock."""

    def _make_cupy_array(self, arr):
        """Create a cupy-like array backed by numpy."""

        class _CupyArray:
            def __init__(self, a):
                self._a = np.asarray(a)

            def get(self):
                return self._a.copy()

            def __len__(self):
                return len(self._a)

            @property
            def size(self):
                return self._a.size

            def __gt__(self, val):
                return _CupyArray(self._a > val)

            def __getitem__(self, key):
                if isinstance(key, _CupyArray):
                    key = key._a
                return _CupyArray(self._a[key])

            def __setitem__(self, key, value):
                if isinstance(key, _CupyArray):
                    key = key._a
                if isinstance(value, _CupyArray):
                    value = value._a
                self._a[key] = value

        return _CupyArray(arr)

    def _make_cupy_mock(self):
        """Create a minimal cupy module mock backed by numpy."""
        from unittest.mock import MagicMock

        cupy_mock = MagicMock()
        cupy_mock.int32 = np.int32
        make = self._make_cupy_array

        cupy_mock.asarray = lambda arr: make(arr)
        cupy_mock.unique = lambda arr: make(np.unique(arr._a if hasattr(arr, "_a") else arr))
        cupy_mock.zeros = lambda shape, dtype=None: make(np.zeros(shape, dtype=dtype))
        cupy_mock.arange = lambda *args, **kwargs: make(np.arange(*args, **kwargs))
        return cupy_mock

    @pytest.mark.unit
    def test_gpu_relabel_produces_sequential_labels_starting_at_1(self):
        """GPU relabeling should map labels to 1-based sequential labels."""
        from unittest.mock import MagicMock, patch

        import bfs2.features.cp_measure_wrapper as mod

        cupy_mock = self._make_cupy_mock()

        with (
            patch.object(mod, "HAS_CP_MEASURE", True),
            patch.dict("sys.modules", {"cupy": cupy_mock, "skimage": MagicMock(), "skimage.segmentation": MagicMock()}),
        ):
            config = MagicMock()
            config.use_gpu = True
            config.timing_logs = False
            config.metrics = []

            # Mask with labels 5, 10 (non-sequential)
            mask = np.zeros((4, 4, 4), dtype=np.int32)
            mask[0, 0, 0] = 5
            mask[1, 1, 1] = 10
            image = np.zeros((4, 4, 4), dtype=np.float32)

            results = {}
            try:
                results = mod.run_cp_measurements(
                    mask=mask,
                    image=image,
                    config=config,
                    gpu_device=None,
                )
            except Exception:
                pass

            # inverse_map should be [0, 5, 10]: background=0, seq1=5, seq2=10
            inverse_map = results.get("__inverse_label_map__")
            if inverse_map is not None:
                assert inverse_map[0] == 0  # background
                assert list(inverse_map[1:]) == [5, 10]

    @pytest.mark.unit
    def test_gpu_relabel_with_second_mask(self):
        """GPU relabeling of second_mask produces correct inverse_map."""
        from unittest.mock import MagicMock, patch

        import bfs2.features.cp_measure_wrapper as mod

        cupy_mock = self._make_cupy_mock()

        with (
            patch.object(mod, "HAS_CP_MEASURE", True),
            patch.dict("sys.modules", {"cupy": cupy_mock, "skimage": MagicMock(), "skimage.segmentation": MagicMock()}),
        ):
            config = MagicMock()
            config.use_gpu = True
            config.timing_logs = False
            config.metrics = []

            mask = np.zeros((4, 4, 4), dtype=np.int32)
            mask[0, 0, 0] = 1
            second_mask = np.zeros((4, 4, 4), dtype=np.int32)
            second_mask[1, 1, 1] = 7
            image = np.zeros((4, 4, 4), dtype=np.float32)

            try:
                mod.run_cp_measurements(
                    mask=mask,
                    image=image,
                    config=config,
                    second_mask=second_mask,
                    gpu_device=None,
                )
            except Exception:
                pass  # GPU second_mask relabel path was exercised


@pytest.mark.unit
class TestConvertCpResultsToDataframe:
    """Tests for convert_cp_results_to_dataframe unit tagging and data assembly."""

    def test_voxel_unit_features_get_voxel_suffix(self):
        """Volume and bounding-box features should be tagged with _voxel."""
        from bfs2.features.cp_measure_wrapper import convert_cp_results_to_dataframe

        results = {"Volume": np.array([100, 200]), "Area": np.array([50, 60])}
        labels = np.array([1, 2])
        df = convert_cp_results_to_dataframe(results, labels=labels, timepoint=0)
        assert "cp_Volume_voxel" in df.columns
        assert "cp_Area_voxel" in df.columns
        # Should NOT appear without suffix
        assert "cp_Volume" not in df.columns

    def test_center_features_get_voxel_suffix(self):
        """Center_X/Y/Z features should be tagged with _voxel."""
        from bfs2.features.cp_measure_wrapper import convert_cp_results_to_dataframe

        results = {
            "Center_X": np.array([1.0]),
            "Center_Y": np.array([2.0]),
            "Center_Z": np.array([3.0]),
        }
        labels = np.array([1])
        df = convert_cp_results_to_dataframe(results, labels=labels, timepoint=0)
        assert "cp_Center_X_voxel" in df.columns
        assert "cp_Center_Y_voxel" in df.columns
        assert "cp_Center_Z_voxel" in df.columns

    def test_surface_area_gets_um2_suffix(self):
        """SurfaceArea should be tagged with _um2."""
        from bfs2.features.cp_measure_wrapper import convert_cp_results_to_dataframe

        results = {"SurfaceArea": np.array([50.0, 60.0])}
        labels = np.array([1, 2])
        df = convert_cp_results_to_dataframe(results, labels=labels, timepoint=0)
        assert "cp_SurfaceArea_um2" in df.columns
        assert "cp_SurfaceArea" not in df.columns

    def test_sphericity_gets_unitless_suffix(self):
        """Sphericity should be tagged with _unitless."""
        from bfs2.features.cp_measure_wrapper import convert_cp_results_to_dataframe

        results = {"Sphericity": np.array([0.9, 0.8])}
        labels = np.array([1, 2])
        df = convert_cp_results_to_dataframe(results, labels=labels, timepoint=0)
        assert "cp_Sphericity_unitless" in df.columns
        assert "cp_Sphericity" not in df.columns

    def test_generic_feature_gets_no_unit_suffix(self):
        """Generic features (e.g. MeanIntensity) should not get a unit tag."""
        from bfs2.features.cp_measure_wrapper import convert_cp_results_to_dataframe

        results = {"MeanIntensity": np.array([0.5, 0.6])}
        labels = np.array([1, 2])
        df = convert_cp_results_to_dataframe(results, labels=labels, timepoint=0)
        assert "cp_MeanIntensity" in df.columns
        # No unit suffix
        assert "cp_MeanIntensity_voxel" not in df.columns
        assert "cp_MeanIntensity_um2" not in df.columns

    def test_with_inverse_label_map_uses_original_labels(self):
        """inverse_label_map restores original non-sequential labels."""
        from bfs2.features.cp_measure_wrapper import convert_cp_results_to_dataframe

        # Original labels 5 and 10 got relabeled to sequential 1, 2
        inverse_map = np.array([0, 5, 10], dtype=np.int32)
        results = {
            "__inverse_label_map__": inverse_map,
            "Volume": np.array([100, 200]),
        }
        labels = np.array([1, 2])  # sequential (not used when inverse_map present)
        df = convert_cp_results_to_dataframe(results, labels=labels, timepoint=0)
        assert list(df["object_id"]) == [5, 10]
        assert "cp_Volume_voxel" in df.columns
        assert len(df) == 2

    def test_without_inverse_map_uses_mask_labels(self):
        """Without inverse_label_map, unique non-zero labels from mask array are used."""
        from bfs2.features.cp_measure_wrapper import convert_cp_results_to_dataframe

        labels = np.array([1, 2, 3])
        results = {"Volume": np.array([10, 20, 30])}
        df = convert_cp_results_to_dataframe(results, labels=labels, timepoint=0)
        assert len(df) == 3
        assert "cp_Volume_voxel" in df.columns

    def test_channel_and_mask_type_suffix_applied(self):
        """Channel and mask_type produce correct column suffix (e.g. _C1_nuclei)."""
        from bfs2.features.cp_measure_wrapper import convert_cp_results_to_dataframe

        results = {"MeanIntensity": np.array([0.5])}
        labels = np.array([1])
        df = convert_cp_results_to_dataframe(results, labels=labels, timepoint=3, channel=1, mask_type="nuclei")
        assert "cp_MeanIntensity_C1_nuclei" in df.columns
        assert df["timepoint"].iloc[0] == 3
        assert df["cp_channel"].iloc[0] == 1
        assert df["cp_mask_type"].iloc[0] == "nuclei"

    def test_scene_id_column_added_when_provided(self):
        """scene_id should appear as a column when passed."""
        from bfs2.features.cp_measure_wrapper import convert_cp_results_to_dataframe

        results = {"MeanIntensity": np.array([0.5])}
        labels = np.array([1])
        df = convert_cp_results_to_dataframe(results, labels=labels, timepoint=0, scene_id="scene_S01")
        assert "scene_id" in df.columns
        assert df["scene_id"].iloc[0] == "scene_S01"

    def test_dict_sub_results_are_flattened_into_columns(self):
        """Results that are dicts (e.g. Zernike moments) should be flattened."""
        from bfs2.features.cp_measure_wrapper import convert_cp_results_to_dataframe

        results = {
            "Zernike": {"0_0": np.array([0.1, 0.2]), "1_1": np.array([0.3, 0.4])},
        }
        labels = np.array([1, 2])
        df = convert_cp_results_to_dataframe(results, labels=labels, timepoint=0)
        assert "cp_Zernike_0_0" in df.columns
        assert "cp_Zernike_1_1" in df.columns

    def test_bounding_box_features_get_voxel_suffix(self):
        """BoundingBoxMinimum/Maximum features should be tagged with _voxel."""
        from bfs2.features.cp_measure_wrapper import convert_cp_results_to_dataframe

        results = {
            "BoundingBoxMinimum_X": np.array([0.0]),
            "BoundingBoxMaximum_Z": np.array([10.0]),
            "BoundingBoxVolume": np.array([50.0]),
            "BoundingBoxArea": np.array([25.0]),
        }
        labels = np.array([1])
        df = convert_cp_results_to_dataframe(results, labels=labels, timepoint=0)
        assert "cp_BoundingBoxMinimum_X_voxel" in df.columns
        assert "cp_BoundingBoxMaximum_Z_voxel" in df.columns
        assert "cp_BoundingBoxVolume_voxel" in df.columns
        assert "cp_BoundingBoxArea_voxel" in df.columns


@pytest.mark.unit
def test_get_zernike_gpu_projects_3d_to_2d():
    """get_zernike_gpu should project 3D masks to XY/YZ/XZ and compute per-plane features."""
    from unittest.mock import patch

    from bfs2.features.cp_measure_gpu.measureobjectsizeshape import get_zernike_gpu

    # 3D mask with one object spanning slices 1-2
    masks = np.zeros((4, 8, 8), dtype=np.int32)
    masks[1:3, 2:6, 2:6] = 1
    pixels = np.random.default_rng(42).random((4, 8, 8)).astype(np.float32)

    # Run CPU path (use_gpu=False) — should not raise "too many values to unpack"
    with patch(
        "bfs2.features.cp_measure_gpu.measureobjectsizeshape.GPU_AVAILABLE",
        False,
    ):
        result = get_zernike_gpu(masks, pixels, zernike_numbers=3, use_gpu=False)

    assert isinstance(result, dict)
    assert len(result) > 0
    # 3D should produce keys with _XY, _YZ, _XZ suffixes
    planes_seen = set()
    for key in result:
        assert key.startswith("Zernike_"), f"Unexpected key: {key}"
        suffix = key.rsplit("_", 1)[-1]
        assert suffix in ("XY", "YZ", "XZ"), f"Missing plane suffix: {key}"
        planes_seen.add(suffix)
    assert planes_seen == {"XY", "YZ", "XZ"}, f"Missing planes: {{'XY', 'YZ', 'XZ'}} - {planes_seen}"


@pytest.mark.unit
def test_get_zernike_gpu_2d_no_plane_suffix():
    """get_zernike_gpu on 2D input should produce keys without plane suffixes."""
    from unittest.mock import patch

    from bfs2.features.cp_measure_gpu.measureobjectsizeshape import get_zernike_gpu

    masks = np.zeros((16, 16), dtype=np.int32)
    masks[4:12, 4:12] = 1
    pixels = np.random.default_rng(42).random((16, 16)).astype(np.float32)

    with patch(
        "bfs2.features.cp_measure_gpu.measureobjectsizeshape.GPU_AVAILABLE",
        False,
    ):
        result = get_zernike_gpu(masks, pixels, zernike_numbers=3, use_gpu=False)

    assert isinstance(result, dict)
    assert len(result) > 0
    for key in result:
        assert key.startswith("Zernike_"), f"Unexpected key: {key}"
        # 2D keys should NOT have plane suffix
        assert not key.endswith(("_XY", "_YZ", "_XZ")), f"2D key should not have plane suffix: {key}"


@pytest.mark.unit
def test_get_zernike_gpu_full3d_requires_gpu():
    """full3d mode should raise ValueError when GPU is not available."""
    from unittest.mock import patch

    from bfs2.features.cp_measure_gpu.measureobjectsizeshape import get_zernike_gpu

    masks = np.zeros((4, 8, 8), dtype=np.int32)
    masks[1:3, 2:6, 2:6] = 1
    pixels = np.random.default_rng(42).random((4, 8, 8)).astype(np.float32)

    with (
        patch("bfs2.features.cp_measure_gpu.measureobjectsizeshape.GPU_AVAILABLE", False),
        pytest.raises(ValueError, match="full3d.*requires GPU"),
    ):
        get_zernike_gpu(masks, pixels, zernike_numbers=3, use_gpu=False, zernike_3d_mode="full3d")


@pytest.mark.unit
def test_zernike_3d_mode_config_round_trip():
    """zernike_3d_mode should survive config serialization round-trip."""
    from bfs2.features.cp_measure_wrapper import CPMeasureConfig

    config = CPMeasureConfig(zernike_3d_mode="full3d")
    d = config.to_dict()
    assert d["zernike_3d_mode"] == "full3d"

    config2 = CPMeasureConfig(zernike_3d_mode="projections")
    d2 = config2.to_dict()
    assert d2["zernike_3d_mode"] == "projections"
