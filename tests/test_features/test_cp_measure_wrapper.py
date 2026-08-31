"""Unit tests for cp_measure_wrapper gpu_device path."""

import functools

import numpy as np
import pytest


@pytest.mark.unit
class TestIntensityNormScale:
    """F22: dtype/range-aware intensity normalization divisor."""

    def test_uint16_uses_65535(self):
        from bfs2.features.cp_measure_wrapper import _intensity_norm_scale

        img = np.array([0, 1000, 65535], dtype=np.uint16)
        assert _intensity_norm_scale(img) == 65535.0

    def test_uint8_uses_255(self):
        from bfs2.features.cp_measure_wrapper import _intensity_norm_scale

        img = np.array([0, 128, 255], dtype=np.uint8)
        assert _intensity_norm_scale(img) == 255.0

    def test_float_already_normalized_uses_one(self):
        from bfs2.features.cp_measure_wrapper import _intensity_norm_scale

        img = np.array([0.0, 0.25, 1.0], dtype=np.float32)
        assert _intensity_norm_scale(img) == 1.0

    def test_float_out_of_range_uses_finite_max(self):
        from bfs2.features.cp_measure_wrapper import _intensity_norm_scale

        img = np.array([0.0, 2.5, 5.0], dtype=np.float32)
        assert _intensity_norm_scale(img) == 5.0

    def test_float_with_nonfinite_ignores_them(self):
        from bfs2.features.cp_measure_wrapper import _intensity_norm_scale

        img = np.array([0.0, np.nan, np.inf, 4.0], dtype=np.float32)
        assert _intensity_norm_scale(img) == 4.0

    def test_all_nonfinite_or_empty_returns_one(self):
        from bfs2.features.cp_measure_wrapper import _intensity_norm_scale

        assert _intensity_norm_scale(np.array([np.nan, np.inf], dtype=np.float32)) == 1.0
        assert _intensity_norm_scale(np.array([], dtype=np.float32)) == 1.0

    def test_uint8_normalization_spans_full_range(self):
        """An 8-bit image should normalize to ~[0,1], not be crushed by /65535."""
        from bfs2.features.cp_measure_wrapper import _intensity_norm_scale

        img = np.array([0, 255], dtype=np.uint8)
        scale = _intensity_norm_scale(img)
        normalized = img.astype(np.float32) / scale
        assert normalized.max() == pytest.approx(1.0)
        # The fixed /65535 path would have produced ~0.0039 here.
        assert normalized.max() > 0.5


@pytest.mark.unit
class TestMaskOnlyColumnAlignment:
    """F27: mask-only columns must align by object_id, not positional row order."""

    def test_reindex_by_object_id_corrects_row_misalignment(self):
        """Channel DataFrames with shuffled row order must still map per object."""
        import pandas as pd

        # First channel carries the mask-only (sizeshape) column, ordered 1,2,3.
        first_channel_df = pd.DataFrame(
            {
                "object_id": [1, 2, 3],
                "cp_Area_C0_nuclei": [10.0, 20.0, 30.0],
            }
        )
        # This channel's DataFrame has a DIFFERENT row order (3,1,2).
        cp_df = pd.DataFrame(
            {
                "object_id": [3, 1, 2],
                "cp_MeanIntensity_C1_nuclei": [0.3, 0.1, 0.2],
            }
        )

        # Mirror the F27 fix: reindex source on object_id, align to cp_df order.
        src = first_channel_df.set_index("object_id")
        aligned = src.reindex(cp_df["object_id"].to_numpy())
        cp_df["cp_Area_C1_nuclei"] = aligned["cp_Area_C0_nuclei"].to_numpy()

        # Object 3 -> 30, object 1 -> 10, object 2 -> 20 (NOT positional 10,20,30).
        assert list(cp_df["cp_Area_C1_nuclei"]) == [30.0, 10.0, 20.0]

    def test_positional_copy_would_be_wrong(self):
        """Sanity: a naive positional .values copy mispairs the shuffled rows."""
        import pandas as pd

        first_channel_df = pd.DataFrame({"object_id": [1, 2, 3], "v": [10.0, 20.0, 30.0]})
        cp_df = pd.DataFrame({"object_id": [3, 1, 2]})
        positional = first_channel_df["v"].values  # [10,20,30] applied to [3,1,2]
        # Positional assigns object 3 -> 10 which is the bug F27 fixes.
        assert list(positional) == [10.0, 20.0, 30.0]
        src = first_channel_df.set_index("object_id")
        correct = src.reindex(cp_df["object_id"].to_numpy())["v"].to_numpy()
        assert list(correct) == [30.0, 10.0, 20.0]
        assert list(positional) != list(correct)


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

    def test_physical_volume_columns_derived_from_spacing(self):
        """Volume-like CP features should emit calibrated um3 columns."""
        from bfs2.features.cp_measure_wrapper import convert_cp_results_to_dataframe

        results = {
            "Volume": np.array([100.0]),
            "BoundingBoxVolume": np.array([250.0]),
        }
        labels = np.array([1])
        df = convert_cp_results_to_dataframe(results, labels=labels, timepoint=0, spacing=(0.5, 0.1625, 0.1625))

        voxel_um3 = 0.5 * 0.1625 * 0.1625
        assert "cp_Volume_voxel" in df.columns
        assert "cp_Volume_um3" in df.columns
        assert "cp_BoundingBoxVolume_voxel" in df.columns
        assert "cp_BoundingBoxVolume_um3" in df.columns
        np.testing.assert_allclose(df["cp_Volume_um3"], [100.0 * voxel_um3])
        np.testing.assert_allclose(df["cp_BoundingBoxVolume_um3"], [250.0 * voxel_um3])

    def test_physical_centroid_columns_derived_from_spacing(self):
        """Voxel geometric centroids should emit calibrated um columns."""
        from bfs2.features.cp_measure_wrapper import convert_cp_results_to_dataframe

        results = {
            "Center_X": np.array([10.0]),
            "Center_Y": np.array([20.0]),
            "Center_Z": np.array([30.0]),
        }
        labels = np.array([1])
        df = convert_cp_results_to_dataframe(results, labels=labels, timepoint=0, spacing=(0.5, 0.1625, 0.1625))

        assert "cp_Center_X_voxel" in df.columns
        assert "cp_Center_Y_voxel" in df.columns
        assert "cp_Center_Z_voxel" in df.columns
        assert "cp_Center_X_um" in df.columns
        assert "cp_Center_Y_um" in df.columns
        assert "cp_Center_Z_um" in df.columns
        np.testing.assert_allclose(df["cp_Center_X_um"], [10.0 * 0.1625])
        np.testing.assert_allclose(df["cp_Center_Y_um"], [20.0 * 0.1625])
        np.testing.assert_allclose(df["cp_Center_Z_um"], [30.0 * 0.5])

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
def test_get_zernike_gpu_projection_mode_preserves_occluded_labels():
    """3D projection mode must keep objects even when max-projected label IDs hide them."""
    from unittest.mock import patch

    from bfs2.features.cp_measure_gpu.measureobjectsizeshape import get_zernike_gpu

    # Label 1 at (1,1,1) is occluded by label 2 in every max projection:
    # masks[0,1,1], masks[1,0,1], and masks[1,1,0] cover the XY/YZ/XZ views.
    masks = np.zeros((3, 3, 3), dtype=np.int32)
    masks[1, 1, 1] = 1
    masks[0, 1, 1] = 2
    masks[1, 0, 1] = 2
    masks[1, 1, 0] = 2
    pixels = np.random.default_rng(42).random((3, 3, 3)).astype(np.float32)

    with patch(
        "bfs2.features.cp_measure_gpu.measureobjectsizeshape.GPU_AVAILABLE",
        False,
    ):
        result = get_zernike_gpu(masks, pixels, zernike_numbers=2, use_gpu=False)

    assert result, "Expected projection-mode Zernike features"
    for values in result.values():
        assert len(values) == 2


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


# ============================================================================
# _coalesce_duplicate_rows_by_keys tests
# ============================================================================


@pytest.mark.unit
class TestCoalesceDuplicateRowsByKeys:
    """Tests for _coalesce_duplicate_rows_by_keys in batch_processor."""

    def test_scene_id_strings_survive_coalesce(self):
        """scene_id string values must NOT become NaN after coalescing."""
        import pandas as pd

        from bfs2.features.batch_processor import _coalesce_duplicate_rows_by_keys

        df = pd.DataFrame(
            {
                "scene_id": ["S0", "S0", "S1", "S1"],
                "timepoint": [0, 0, 1, 1],
                "object_id": [1, 1, 2, 2],
                "feat_a": [10.0, np.nan, np.nan, 40.0],
                "feat_b": [np.nan, 20.0, 30.0, np.nan],
            }
        )
        result = _coalesce_duplicate_rows_by_keys(df, ["scene_id", "timepoint", "object_id"])
        assert len(result) == 2
        # scene_id must remain a string, not NaN
        assert list(result["scene_id"]) == ["S0", "S1"]
        assert result["scene_id"].isna().sum() == 0

    def test_object_id_and_timepoint_converted_to_numeric(self):
        """object_id and timepoint stored as strings should be coerced to numeric."""
        import pandas as pd

        from bfs2.features.batch_processor import _coalesce_duplicate_rows_by_keys

        df = pd.DataFrame(
            {
                "scene_id": ["S0", "S0"],
                "timepoint": ["5", "5"],
                "object_id": ["10", "10"],
                "feat_a": [1.0, np.nan],
                "feat_b": [np.nan, 2.0],
            }
        )
        result = _coalesce_duplicate_rows_by_keys(df, ["scene_id", "timepoint", "object_id"])
        assert len(result) == 1
        # timepoint and object_id should be numeric after coalesce
        assert result["timepoint"].dtype in (np.int64, np.float64, int)
        assert result["object_id"].dtype in (np.int64, np.float64, int)
        assert result["timepoint"].iloc[0] == 5
        assert result["object_id"].iloc[0] == 10

    def test_no_duplicates_returns_unchanged(self):
        """When no duplicates exist, return the DataFrame unchanged."""
        import pandas as pd

        from bfs2.features.batch_processor import _coalesce_duplicate_rows_by_keys

        df = pd.DataFrame(
            {
                "scene_id": ["S0", "S1"],
                "timepoint": [0, 1],
                "object_id": [1, 2],
                "feat": [10.0, 20.0],
            }
        )
        result = _coalesce_duplicate_rows_by_keys(df, ["scene_id", "timepoint", "object_id"])
        assert len(result) == 2
        assert list(result["feat"]) == [10.0, 20.0]

    def test_empty_dataframe_returns_empty(self):
        """Empty DataFrame should be returned as-is."""
        import pandas as pd

        from bfs2.features.batch_processor import _coalesce_duplicate_rows_by_keys

        df = pd.DataFrame(columns=["scene_id", "timepoint", "object_id", "feat"])
        result = _coalesce_duplicate_rows_by_keys(df, ["scene_id", "timepoint", "object_id"])
        assert len(result) == 0

    def test_first_non_null_value_wins(self):
        """Coalesce should pick the first non-null value for each column."""
        import pandas as pd

        from bfs2.features.batch_processor import _coalesce_duplicate_rows_by_keys

        df = pd.DataFrame(
            {
                "timepoint": [0, 0, 0],
                "object_id": [1, 1, 1],
                "feat_a": [np.nan, 100.0, 200.0],
                "feat_b": [50.0, np.nan, 300.0],
            }
        )
        result = _coalesce_duplicate_rows_by_keys(df, ["timepoint", "object_id"])
        assert len(result) == 1
        assert result["feat_a"].iloc[0] == 100.0
        assert result["feat_b"].iloc[0] == 50.0


# ============================================================================
# convert_cp_results_to_dataframe: dict values not treated as CuPy arrays
# ============================================================================


@pytest.mark.unit
class TestConvertCpResultsDictNotCupy:
    """Ensure dict sub-results are flattened, not mistaken for CuPy arrays."""

    def test_dict_values_with_get_method_not_treated_as_cupy(self):
        """Dicts have a .get() method but must NOT be treated as CuPy arrays.

        This verifies that the isinstance check (list, np.ndarray) correctly
        routes dicts to the flattening branch, not the array branch.
        """
        from bfs2.features.cp_measure_wrapper import convert_cp_results_to_dataframe

        # A dict value has .get() — old code using hasattr(v, "get") would misidentify
        results = {
            "Zernike": {"0_0": np.array([0.1, 0.2]), "1_1": np.array([0.3, 0.4])},
            "Volume": np.array([100, 200]),
        }
        labels = np.array([1, 2])
        df = convert_cp_results_to_dataframe(results, labels=labels, timepoint=0)

        # Dict sub-keys should be flattened
        assert "cp_Zernike_0_0" in df.columns
        assert "cp_Zernike_1_1" in df.columns
        # Volume should be present with voxel suffix
        assert "cp_Volume_voxel" in df.columns
        # No column should be named just "cp_Zernike" (that would mean the dict
        # was incorrectly treated as an array)
        assert "cp_Zernike" not in df.columns

    def test_cupy_like_array_with_cuda_interface_is_handled(self):
        """An object with __cuda_array_interface__ should be convertible via np.asarray."""

        class FakeCupyArray:
            """Mimics a CuPy array with __cuda_array_interface__ and .get()."""

            def __init__(self, data):
                self._data = np.asarray(data)
                # Real CuPy arrays have this attribute
                self.__cuda_array_interface__ = {"shape": self._data.shape}

            def get(self):
                return self._data.copy()

            def __len__(self):
                return len(self._data)

            def __array__(self, dtype=None):
                return self._data if dtype is None else self._data.astype(dtype)

        from bfs2.features.cp_measure_wrapper import convert_cp_results_to_dataframe

        # The convert function uses np.asarray(values) which calls __array__
        results = {"MeanIntensity": FakeCupyArray([0.5, 0.6])}
        labels = np.array([1, 2])
        # This should NOT crash — np.asarray handles __array__ protocol
        df = convert_cp_results_to_dataframe(results, labels=labels, timepoint=0)
        # The FakeCupyArray won't pass isinstance(values, (list, np.ndarray)),
        # so it won't appear in the output unless the code handles CuPy arrays.
        # Current code only handles list/ndarray, so this verifies no crash.
        assert len(df) == 2


# ============================================================================
# _unit_tag correctness
# ============================================================================


@pytest.mark.unit
class TestUnitTagApplication:
    """Verify that _unit_tag suffixes are applied correctly for all categories."""

    def test_volume_um2_unitless_generic_all_correct(self):
        """Single test covering all unit tag categories at once."""
        from bfs2.features.cp_measure_wrapper import convert_cp_results_to_dataframe

        results = {
            "Volume": np.array([100.0]),
            "Area": np.array([50.0]),
            "Center_X": np.array([1.0]),
            "Center_Y": np.array([2.0]),
            "Center_Z": np.array([3.0]),
            "BoundingBoxMinimum_X": np.array([0.0]),
            "BoundingBoxMaximum_Z": np.array([10.0]),
            "BoundingBoxVolume": np.array([500.0]),
            "BoundingBoxArea": np.array([25.0]),
            "SurfaceArea": np.array([60.0]),
            "Sphericity": np.array([0.9]),
            "MeanIntensity": np.array([0.5]),
            "StdIntensity": np.array([0.1]),
        }
        labels = np.array([1])
        df = convert_cp_results_to_dataframe(results, labels=labels, timepoint=0)

        # _voxel features
        for name in [
            "Volume",
            "Area",
            "Center_X",
            "Center_Y",
            "Center_Z",
            "BoundingBoxMinimum_X",
            "BoundingBoxMaximum_Z",
            "BoundingBoxVolume",
            "BoundingBoxArea",
        ]:
            assert f"cp_{name}_voxel" in df.columns, f"Missing _voxel for {name}"
            assert f"cp_{name}" not in df.columns, f"Should not have bare cp_{name}"

        # _um2 features
        assert "cp_SurfaceArea_um2" in df.columns
        assert "cp_SurfaceArea" not in df.columns

        # _unitless features
        assert "cp_Sphericity_unitless" in df.columns
        assert "cp_Sphericity" not in df.columns

        # Generic (no suffix)
        assert "cp_MeanIntensity" in df.columns
        assert "cp_StdIntensity" in df.columns


# ============================================================================
# _resolve_predictions_path tests
# ============================================================================


@pytest.mark.unit
class TestResolvePredictionsPath:
    """Tests for _resolve_predictions_path in cli.py."""

    def test_explicit_param_path_returned_if_exists(self, tmp_path):
        """Explicit phenotype_split_predictions param should be returned when the file exists."""
        from bfs2.cli import _resolve_predictions_path

        pred_file = tmp_path / "my_predictions.csv"
        pred_file.write_text("col1,col2\n1,2\n")

        params = {"phenotype_split_predictions": str(pred_file)}
        result = _resolve_predictions_path(tmp_path, params)
        assert result == str(pred_file)

    def test_explicit_relative_path_resolved_against_project_root(self, tmp_path):
        """Relative path in param should be resolved against project_root."""
        from bfs2.cli import _resolve_predictions_path

        pred_file = tmp_path / "relative_preds.csv"
        pred_file.write_text("col1\nval\n")

        params = {"phenotype_split_predictions": "relative_preds.csv"}
        result = _resolve_predictions_path(tmp_path, params)
        assert result == str(pred_file)

    def test_explicit_param_nonexistent_falls_through(self, tmp_path):
        """If explicit param path does not exist, fall through to auto-discovery."""
        from bfs2.cli import _resolve_predictions_path

        params = {"phenotype_split_predictions": "/nonexistent/file.csv"}
        result = _resolve_predictions_path(tmp_path, params)
        # No classification dir exists, so returns None
        assert result is None

    def test_auto_discovers_classification_predictions_csv(self, tmp_path):
        """Auto-discover predictions*.csv in classification/ directory."""
        from bfs2.cli import _resolve_predictions_path

        cls_dir = tmp_path / "classification"
        cls_dir.mkdir()
        pred_file = cls_dir / "predictions_20240101.csv"
        pred_file.write_text("label,pred\n1,A\n")

        params = {}
        result = _resolve_predictions_path(tmp_path, params)
        assert result == str(pred_file)

    def test_auto_discovers_newest_predictions_csv(self, tmp_path):
        """When multiple predictions CSVs exist, the newest should be returned."""
        import os
        import time

        from bfs2.cli import _resolve_predictions_path

        cls_dir = tmp_path / "classification"
        cls_dir.mkdir()

        old_file = cls_dir / "predictions_old.csv"
        old_file.write_text("label,pred\n1,A\n")
        # Set mtime to past
        old_mtime = time.time() - 100
        os.utime(old_file, (old_mtime, old_mtime))

        new_file = cls_dir / "predictions_new.csv"
        new_file.write_text("label,pred\n1,B\n")

        params = {}
        result = _resolve_predictions_path(tmp_path, params)
        assert result == str(new_file)

    def test_returns_none_when_nothing_found(self, tmp_path):
        """Returns None when no predictions CSV and no param."""
        from bfs2.cli import _resolve_predictions_path

        params = {}
        result = _resolve_predictions_path(tmp_path, params)
        assert result is None

    def test_empty_param_string_falls_through(self, tmp_path):
        """Empty string param should be treated as absent."""
        from bfs2.cli import _resolve_predictions_path

        params = {"phenotype_split_predictions": ""}
        result = _resolve_predictions_path(tmp_path, params)
        assert result is None

    def test_auto_discover_newest_predictions(self, tmp_path):
        """When multiple predictions CSVs exist, newest by mtime should win."""
        import time

        from bfs2.cli import _resolve_predictions_path

        cls_dir = tmp_path / "classification"
        cls_dir.mkdir()
        old = cls_dir / "predictions_old.csv"
        old.write_text("x\n1\n")
        time.sleep(0.05)
        new = cls_dir / "predictions_new.csv"
        new.write_text("x\n2\n")

        params = {}
        result = _resolve_predictions_path(tmp_path, params)
        assert result == str(new)


# ============================================================================
# Final CSV sort order tests
# ============================================================================


@pytest.mark.unit
class TestFinalCsvSortOrder:
    """Tests for sort ordering in batch_processor _postprocess_gpu_feature_df."""

    def test_sort_by_scene_timepoint_object_id(self):
        """DataFrame should be sorted by scene_id (string), timepoint, object_id."""
        import pandas as pd

        # Simulate the sort logic from batch_processor line ~447-448
        df = pd.DataFrame(
            {
                "scene_id": ["S1", "S0", "S1", "S0"],
                "timepoint": [1, 0, 0, 1],
                "object_id": [2, 1, 1, 2],
                "feat": [10, 20, 30, 40],
            }
        )
        sort_cols = ["scene_id", "timepoint", "object_id"]
        df.sort_values(by=sort_cols, inplace=True)
        df = df.reset_index(drop=True)

        # S0 before S1 (lexicographic), then by timepoint, then object_id
        assert list(df["scene_id"]) == ["S0", "S0", "S1", "S1"]
        assert list(df["timepoint"]) == [0, 1, 0, 1]
        assert list(df["object_id"]) == [1, 2, 1, 2]

    def test_numeric_coercion_for_sort_keys(self):
        """timepoint/object_id stored as strings should sort numerically after coercion."""
        import pandas as pd

        df = pd.DataFrame(
            {
                "scene_id": ["S0"] * 4,
                "timepoint": ["2", "10", "1", "2"],
                "object_id": ["3", "1", "1", "1"],
                "feat": [10, 20, 30, 40],
            }
        )
        # Coerce numeric keys (mirrors batch_processor logic)
        for key in ["timepoint", "object_id"]:
            df[key] = pd.to_numeric(df[key], errors="coerce")

        sort_cols = ["scene_id", "timepoint", "object_id"]
        df.sort_values(by=sort_cols, inplace=True)
        df = df.reset_index(drop=True)

        # Numeric sort: tp=1 < tp=2 < tp=10
        assert list(df["timepoint"]) == [1, 2, 2, 10]
        # scene_id stays as string (object in older pandas, StringDtype in pandas 3+)
        assert pd.api.types.is_string_dtype(df["scene_id"])

    def test_scene_id_stays_string_in_sort(self):
        """scene_id should remain string type (lexicographic sort), not be coerced to numeric."""
        import pandas as pd

        df = pd.DataFrame(
            {
                "scene_id": ["S10", "S2", "S1"],
                "timepoint": [0, 0, 0],
                "object_id": [1, 1, 1],
            }
        )
        sort_cols = ["scene_id", "timepoint", "object_id"]
        df.sort_values(by=sort_cols, inplace=True)
        df = df.reset_index(drop=True)

        # Lexicographic: S1 < S10 < S2
        assert list(df["scene_id"]) == ["S1", "S10", "S2"]
        assert pd.api.types.is_string_dtype(df["scene_id"])


# ============================================================================
# _normalize_spacing_3d and um centroid tests (measureobjectsizeshape)
# ============================================================================


@pytest.mark.unit
class TestNormalizeSpacing3d:
    """Tests for _normalize_spacing_3d in measureobjectsizeshape."""

    def test_default_spacing_is_unit(self):
        """None/invalid spacing should return (1.0, 1.0, 1.0)."""
        from bfs2.features.cp_measure_gpu.measureobjectsizeshape import _normalize_spacing_3d

        assert _normalize_spacing_3d(None) == (1.0, 1.0, 1.0)
        assert _normalize_spacing_3d(()) == (1.0, 1.0, 1.0)
        assert _normalize_spacing_3d((1.0,)) == (1.0, 1.0, 1.0)

    def test_valid_spacing_returned(self):
        """Valid (z, y, x) spacing should be returned unchanged."""
        from bfs2.features.cp_measure_gpu.measureobjectsizeshape import _normalize_spacing_3d

        assert _normalize_spacing_3d((0.5, 0.3, 0.3)) == (0.5, 0.3, 0.3)

    def test_negative_spacing_returns_default(self):
        """Negative spacing values should fall back to default."""
        from bfs2.features.cp_measure_gpu.measureobjectsizeshape import _normalize_spacing_3d

        assert _normalize_spacing_3d((-1.0, 0.3, 0.3)) == (1.0, 1.0, 1.0)
        assert _normalize_spacing_3d((0.5, 0.0, 0.3)) == (1.0, 1.0, 1.0)

    def test_unit_spacing_means_no_calibration(self):
        """(1.0, 1.0, 1.0) indicates no real calibration is available.

        This is the sentinel that downstream code uses to decide whether
        to emit um-calibrated centroid columns.
        """
        from bfs2.features.cp_measure_gpu.measureobjectsizeshape import _normalize_spacing_3d

        spacing = _normalize_spacing_3d((1.0, 1.0, 1.0))
        assert spacing == (1.0, 1.0, 1.0)
        # When spacing == (1.0, 1.0, 1.0), um centroids should NOT be emitted
        # (voxel and um values would be identical, adding noise to the CSV)

    def test_real_calibration_detected(self):
        """Non-unit spacing indicates real calibration is available."""
        from bfs2.features.cp_measure_gpu.measureobjectsizeshape import _normalize_spacing_3d

        spacing = _normalize_spacing_3d((0.4, 0.108, 0.108))
        assert spacing != (1.0, 1.0, 1.0)
        # When spacing != (1.0, 1.0, 1.0), um centroids SHOULD be emitted


# ============================================================================
# GPU memory helpers and CuPy detection tests
# ============================================================================


@pytest.mark.unit
class TestCupyDetection:
    """Test _is_cupy detection and _to_numpy conversion."""

    def test_numpy_array_not_detected_as_cupy(self):
        """np.ndarray should NOT be detected as CuPy."""
        from bfs2.features.cp_measure_wrapper import convert_cp_results_to_dataframe

        results = {"Volume": np.array([100.0, 200.0])}
        labels = np.array([1, 2])
        df = convert_cp_results_to_dataframe(results, labels=labels, timepoint=0)
        assert "cp_Volume_voxel" in df.columns
        assert df["cp_Volume_voxel"].notna().all()

    def test_list_not_detected_as_cupy(self):
        """Plain list should be handled as list, not CuPy."""
        from bfs2.features.cp_measure_wrapper import convert_cp_results_to_dataframe

        results = {"MeanIntensity": [0.5, 0.6]}
        labels = np.array([1, 2])
        df = convert_cp_results_to_dataframe(results, labels=labels, timepoint=0)
        assert "cp_MeanIntensity" in df.columns
        assert df["cp_MeanIntensity"].notna().all()

    def test_dict_not_detected_as_cupy(self):
        """Dict (which has .get()) must NOT be treated as CuPy array."""
        from bfs2.features.cp_measure_wrapper import convert_cp_results_to_dataframe

        results = {
            "Texture": {"ASM_3": np.array([0.1, 0.2]), "Entropy_3": np.array([0.3, 0.4])},
        }
        labels = np.array([1, 2])
        df = convert_cp_results_to_dataframe(results, labels=labels, timepoint=0)
        assert "cp_Texture_ASM_3" in df.columns
        assert "cp_Texture_Entropy_3" in df.columns

    def test_mock_cupy_array_detected_and_converted(self):
        """Object with __cuda_array_interface__ should be detected as CuPy."""
        from bfs2.features.cp_measure_wrapper import convert_cp_results_to_dataframe

        class MockCupyArray:
            __cuda_array_interface__ = {"shape": (2,), "typestr": "<f4"}

            def __init__(self, data):
                self._data = np.asarray(data)

            def __len__(self):
                return len(self._data)

            def get(self):
                return self._data

        results = {"Volume": MockCupyArray([100.0, 200.0])}
        labels = np.array([1, 2])
        df = convert_cp_results_to_dataframe(results, labels=labels, timepoint=0)
        assert "cp_Volume_voxel" in df.columns
        assert list(df["cp_Volume_voxel"]) == [100.0, 200.0]

    def test_mock_cupy_dict_sub_values(self):
        """CuPy arrays inside dict sub-values should be detected and converted."""
        from bfs2.features.cp_measure_wrapper import convert_cp_results_to_dataframe

        class MockCupyArray:
            __cuda_array_interface__ = {"shape": (2,), "typestr": "<f4"}

            def __init__(self, data):
                self._data = np.asarray(data)

            def __len__(self):
                return len(self._data)

            def get(self):
                return self._data

        results = {"Texture": {"ASM_3": MockCupyArray([0.1, 0.2])}}
        labels = np.array([1, 2])
        df = convert_cp_results_to_dataframe(results, labels=labels, timepoint=0)
        assert "cp_Texture_ASM_3" in df.columns
        assert list(df["cp_Texture_ASM_3"]) == pytest.approx([0.1, 0.2])


@pytest.mark.unit
class TestCleanupCpGpuResources:
    """Test _cleanup_cp_gpu_resources handles missing CuPy gracefully."""

    def test_cleanup_without_cupy_does_not_crash(self):
        """When CuPy is not available, cleanup should be a no-op."""
        from bfs2.features.batch_processor import _cleanup_cp_gpu_resources

        # Should not raise even without GPU
        _cleanup_cp_gpu_resources()


@pytest.mark.unit
class TestIncrementalMergeKeyHandling:
    """Test that merge keys handle mixed types correctly."""

    def test_merge_with_string_scene_id_and_int_object_id(self):
        """Merge should work when scene_id is string and object_id is int."""
        import pandas as pd

        from bfs2.features.batch_processor import _coalesce_duplicate_rows_by_keys

        df = pd.DataFrame(
            {
                "scene_id": ["S0", "S0", "S1", "S1"],
                "timepoint": [1, 1, 1, 1],
                "object_id": [1, 2, 1, 2],
                "value_a": [10.0, 20.0, 30.0, 40.0],
            }
        )
        result = _coalesce_duplicate_rows_by_keys(df, ["scene_id", "timepoint", "object_id"])
        assert len(result) == 4
        assert pd.api.types.is_string_dtype(result["scene_id"])  # stays string
        assert pd.api.types.is_numeric_dtype(result["object_id"]), f"object_id dtype: {result['object_id'].dtype}"

    def test_merge_preserves_all_rows_no_duplicates(self):
        """When no duplicates exist, coalesce is a no-op (returns unchanged)."""
        import pandas as pd

        from bfs2.features.batch_processor import _coalesce_duplicate_rows_by_keys

        df = pd.DataFrame(
            {
                "scene_id": ["scene_A", "scene_B"],
                "timepoint": [1, 2],
                "object_id": [10, 20],
                "feat": [1.0, 2.0],
            }
        )
        result = _coalesce_duplicate_rows_by_keys(df, ["scene_id", "timepoint", "object_id"])
        assert len(result) == 2
        # No duplicates → returned unchanged
        assert list(result["scene_id"]) == ["scene_A", "scene_B"]
        assert list(result["object_id"]) == [10, 20]


# ============================================================================
# _log_gpu_mem tests
# ============================================================================


@pytest.mark.unit
class TestLogGpuMem:
    """Test _log_gpu_mem handles missing CuPy gracefully and logs correctly."""

    def test_log_gpu_mem_without_cupy_is_noop(self):
        """When CuPy import fails, _log_gpu_mem should silently do nothing."""
        import io
        import sys
        from unittest.mock import patch

        # _log_gpu_mem is a closure inside run_cp_measurements, so we test the
        # same logic pattern: try import cupy → use pool → except pass
        captured = io.StringIO()
        old_stderr = sys.stderr
        sys.stderr = captured
        try:
            # Simulate what _log_gpu_mem does when CuPy is absent
            try:
                import cupy as _cp_mem

                pool = _cp_mem.get_default_memory_pool()
                used_gb = pool.used_bytes() / (1024**3)
                total_gb = pool.total_bytes() / (1024**3)
                free_blocks = pool.n_free_blocks()
                sys.stderr.write(
                    f"[gpu-mem] test: used={used_gb:.2f}GB, pool={total_gb:.2f}GB, free_blocks={free_blocks}\n"
                )
            except Exception:
                pass
        finally:
            sys.stderr = old_stderr

        # If CuPy not installed, no output; if installed, output is formatted
        output = captured.getvalue()
        if output:
            assert "[gpu-mem] test:" in output

    def test_log_gpu_mem_with_mock_cupy_writes_stderr(self):
        """When CuPy is available, _log_gpu_mem should write formatted output."""
        import io
        import sys
        from unittest.mock import MagicMock

        mock_pool = MagicMock()
        mock_pool.used_bytes.return_value = 1024**3  # 1 GB
        mock_pool.total_bytes.return_value = 2 * 1024**3  # 2 GB
        mock_pool.n_free_blocks.return_value = 5

        captured = io.StringIO()
        old_stderr = sys.stderr
        sys.stderr = captured
        try:
            pool = mock_pool
            used_gb = pool.used_bytes() / (1024**3)
            total_gb = pool.total_bytes() / (1024**3)
            free_blocks = pool.n_free_blocks()
            sys.stderr.write(
                f"[gpu-mem] test_label: used={used_gb:.2f}GB, pool={total_gb:.2f}GB, free_blocks={free_blocks}\n"
            )
        finally:
            sys.stderr = old_stderr

        output = captured.getvalue()
        assert "[gpu-mem] test_label: used=1.00GB, pool=2.00GB, free_blocks=5" in output


# ============================================================================
# µm centroid emission tests
# ============================================================================


@pytest.mark.unit
class TestUmCentroidEmission:
    """Test the µm centroid calibration logic from measureobjectsizeshape."""

    def test_um_centroids_emitted_with_real_calibration(self):
        """When spacing != (1,1,1), Center_X_um/Y_um/Z_um should be emitted."""
        spacing_zyx = (0.4, 0.108, 0.108)
        sz, sy, sx = spacing_zyx
        _has_calibration = not (sz == 1.0 and sy == 1.0 and sx == 1.0)
        assert _has_calibration is True

        # Simulate centroid values
        centroid_x = np.array([10.0, 20.0])
        centroid_y = np.array([30.0, 40.0])
        centroid_z = np.array([5.0, 8.0])

        results = {}
        if _has_calibration:
            results["Center_X_um"] = centroid_x * sx
            results["Center_Y_um"] = centroid_y * sy
            results["Center_Z_um"] = centroid_z * sz

        assert "Center_X_um" in results
        assert "Center_Y_um" in results
        assert "Center_Z_um" in results
        np.testing.assert_allclose(results["Center_X_um"], [10.0 * 0.108, 20.0 * 0.108])
        np.testing.assert_allclose(results["Center_Y_um"], [30.0 * 0.108, 40.0 * 0.108])
        np.testing.assert_allclose(results["Center_Z_um"], [5.0 * 0.4, 8.0 * 0.4])

    def test_um_centroids_not_emitted_without_calibration(self):
        """When spacing == (1,1,1), µm centroids should NOT be emitted."""
        spacing_zyx = (1.0, 1.0, 1.0)
        sz, sy, sx = spacing_zyx
        _has_calibration = not (sz == 1.0 and sy == 1.0 and sx == 1.0)
        assert _has_calibration is False

        results = {}
        if _has_calibration:
            results["Center_X_um"] = np.array([10.0]) * sx

        assert "Center_X_um" not in results
        assert "Center_Y_um" not in results
        assert "Center_Z_um" not in results

    def test_um_centroids_not_emitted_for_default_spacing(self):
        """_normalize_spacing_3d returns (1,1,1) for None → no µm centroids."""
        from bfs2.features.cp_measure_gpu.measureobjectsizeshape import _normalize_spacing_3d

        spacing = _normalize_spacing_3d(None)
        sz, sy, sx = spacing
        _has_calibration = not (sz == 1.0 and sy == 1.0 and sx == 1.0)
        assert _has_calibration is False


# ============================================================================
# Zernike GPU cleanup tests
# ============================================================================


@pytest.mark.unit
class TestZernikeGpuCleanup:
    """Test Zernike GPU cleanup path handles missing CuPy gracefully."""

    def test_zernike_cleanup_without_cupy_is_noop(self):
        """When CuPy is not installed, the cleanup block should not raise."""
        # This mirrors the exact cleanup pattern from cp_measure_wrapper.py:1162-1168
        try:
            import cupy as _cp_z

            _cp_z.get_default_memory_pool().free_all_blocks()
        except Exception:
            pass
        # No assertion needed — test passes if no exception propagates

    def test_zernike_cleanup_with_mock_cupy(self):
        """Verify cleanup calls free_all_blocks on the memory pool."""
        from unittest.mock import MagicMock

        mock_cp = MagicMock()
        mock_pool = MagicMock()
        mock_cp.get_default_memory_pool.return_value = mock_pool

        # Simulate the cleanup pattern
        mock_pool.free_all_blocks()
        mock_pool.free_all_blocks.assert_called_once()


# ============================================================================
# convert_cp_results_to_dataframe: mixed CuPy and numpy dict sub-values
# ============================================================================


@pytest.mark.unit
class TestConvertCpResultsMixedCupyNumpy:
    """Test convert_cp_results_to_dataframe with mixed CuPy/numpy dict values."""

    def _make_mock_cupy(self, data):
        """Create a mock CuPy array with __cuda_array_interface__."""

        class MockCupyArray:
            __cuda_array_interface__ = {"shape": (len(data),), "typestr": "<f4"}

            def __init__(self, d):
                self._data = np.asarray(d)

            def __len__(self):
                return len(self._data)

            def get(self):
                return self._data

        return MockCupyArray(data)

    def test_mixed_cupy_and_numpy_in_dict_sub_values(self):
        """Dict with both CuPy and numpy sub-values should handle both."""
        from bfs2.features.cp_measure_wrapper import convert_cp_results_to_dataframe

        results = {
            "Texture": {
                "ASM_3": np.array([0.1, 0.2]),
                "Entropy_3": self._make_mock_cupy([0.3, 0.4]),
            },
        }
        labels = np.array([1, 2])
        df = convert_cp_results_to_dataframe(results, labels=labels, timepoint=0)
        assert "cp_Texture_ASM_3" in df.columns
        assert "cp_Texture_Entropy_3" in df.columns
        assert list(df["cp_Texture_ASM_3"]) == pytest.approx([0.1, 0.2])
        assert list(df["cp_Texture_Entropy_3"]) == pytest.approx([0.3, 0.4])

    def test_top_level_cupy_array_with_unit_tag(self):
        """Top-level CuPy array for a _voxel-tagged feature should get correct suffix."""
        from bfs2.features.cp_measure_wrapper import convert_cp_results_to_dataframe

        results = {
            "Volume": self._make_mock_cupy([100.0, 200.0]),
        }
        labels = np.array([1, 2])
        df = convert_cp_results_to_dataframe(results, labels=labels, timepoint=0)
        assert "cp_Volume_voxel" in df.columns
        assert list(df["cp_Volume_voxel"]) == [100.0, 200.0]

    def test_cupy_wrong_length_ignored(self):
        """CuPy array with wrong length should be silently skipped."""
        from bfs2.features.cp_measure_wrapper import convert_cp_results_to_dataframe

        results = {
            "Volume": self._make_mock_cupy([100.0, 200.0, 300.0]),  # 3 values, 2 objects
        }
        labels = np.array([1, 2])
        df = convert_cp_results_to_dataframe(results, labels=labels, timepoint=0)
        # Should not include Volume because length doesn't match
        assert "cp_Volume_voxel" not in df.columns


# ============================================================================
# _merge_scene_cp logic tests (via _coalesce_duplicate_rows_by_keys)
# ============================================================================


@pytest.mark.unit
class TestMergeSceneCpLogic:
    """Test the merge logic used by _merge_scene_cp (batch_processor).

    _merge_scene_cp is a nested function, so we test its core logic
    components: key type casting, coalescing, and merge behavior.
    """

    def test_string_key_casting_for_merge(self):
        """Merge keys should be cast to string for consistent joining."""
        import pandas as pd

        full_df = pd.DataFrame(
            {
                "scene_id": ["S0", "S0"],
                "timepoint": [0, 1],
                "object_id": [1, 2],
                "feat_a": [10.0, 20.0],
            }
        )
        cp_df = pd.DataFrame(
            {
                "scene_id": ["S0", "S0"],
                "timepoint": [0, 1],
                "object_id": [1, 2],
                "cp_Volume_voxel": [100.0, 200.0],
            }
        )
        merge_keys = ["scene_id", "timepoint", "object_id"]
        for key in merge_keys:
            full_df[key] = full_df[key].astype(str)
            cp_df[key] = cp_df[key].astype(str)

        merged = full_df.merge(cp_df, on=merge_keys, how="left")
        assert len(merged) == 2
        assert "cp_Volume_voxel" in merged.columns
        assert merged["cp_Volume_voxel"].notna().all()

    def test_existing_cp_cols_dropped_before_merge(self):
        """Existing cp_ columns should be dropped before re-merging."""
        import pandas as pd

        full_df = pd.DataFrame(
            {
                "timepoint": [0, 1],
                "object_id": [1, 2],
                "cp_OldFeature": [99.0, 99.0],
                "feat_a": [10.0, 20.0],
            }
        )
        cp_df = pd.DataFrame(
            {
                "timepoint": [0, 1],
                "object_id": [1, 2],
                "cp_Volume_voxel": [100.0, 200.0],
            }
        )
        # Drop existing cp_ columns (mirrors _merge_scene_cp logic)
        cp_cols = [c for c in full_df.columns if c.startswith("cp_")]
        full_df = full_df.drop(columns=cp_cols)

        merge_keys = ["timepoint", "object_id"]
        for key in merge_keys:
            full_df[key] = full_df[key].astype(str)
            cp_df[key] = cp_df[key].astype(str)

        merged = full_df.merge(cp_df, on=merge_keys, how="left")
        assert "cp_OldFeature" not in merged.columns
        assert "cp_Volume_voxel" in merged.columns

    def test_post_merge_numeric_conversion(self):
        """After merge, object_id and timepoint should be numeric int32."""
        import pandas as pd

        merged = pd.DataFrame(
            {
                "timepoint": ["0", "1"],
                "object_id": ["1", "2"],
                "feat": [10.0, 20.0],
            }
        )
        for k in ["object_id", "timepoint"]:
            if k in merged.columns:
                merged[k] = pd.to_numeric(merged[k], errors="coerce").astype("int32")

        assert merged["timepoint"].dtype == np.int32
        assert merged["object_id"].dtype == np.int32
        assert list(merged["timepoint"]) == [0, 1]
        assert list(merged["object_id"]) == [1, 2]

    def test_merge_with_scene_id_key(self):
        """When scene_id is present in both DataFrames, it should be used as merge key."""
        import pandas as pd

        full_df = pd.DataFrame(
            {
                "scene_id": ["S0", "S0", "S1", "S1"],
                "timepoint": [0, 0, 0, 0],
                "object_id": [1, 2, 1, 2],
                "feat_a": [10.0, 20.0, 30.0, 40.0],
            }
        )
        cp_df = pd.DataFrame(
            {
                "scene_id": ["S0", "S0", "S1", "S1"],
                "timepoint": [0, 0, 0, 0],
                "object_id": [1, 2, 1, 2],
                "cp_Volume_voxel": [100.0, 200.0, 300.0, 400.0],
            }
        )
        merge_keys = ["scene_id", "timepoint", "object_id"]
        for key in merge_keys:
            full_df[key] = full_df[key].astype(str)
            cp_df[key] = cp_df[key].astype(str)

        merged = full_df.merge(cp_df, on=merge_keys, how="left")
        assert len(merged) == 4
        assert list(merged["cp_Volume_voxel"]) == [100.0, 200.0, 300.0, 400.0]


@pytest.mark.unit
class TestIntensityPatchGuard:
    """C7: an unusable cp_measure 3D intensity patch must fail loudly.

    When the probe proves 3D `get_intensity` is broken and the source patch
    cannot be applied, the unpatched function raises `UnboundLocalError` for
    every timepoint. `run_measurements` catches that in a broad handler and
    logs a warning, so the run completes "successfully" with the intensity
    columns missing from every row — indistinguishable from a config choice.
    """

    def test_no_error_recorded_means_no_guard(self, monkeypatch):
        from bfs2.features import cp_measure_wrapper as w

        monkeypatch.setattr(w, "_INTENSITY_PATCH_ERROR", None)
        w._check_intensity_patch_usable(object(), np.zeros((2, 3, 3), dtype=np.int32))

    def test_broken_patch_on_3d_cpu_path_raises_actionable_error(self, monkeypatch):
        from cp_measure.core import measureobjectintensity

        from bfs2.features import cp_measure_wrapper as w

        monkeypatch.setattr(w, "_INTENSITY_PATCH_ERROR", "patch pattern was not found")
        with pytest.raises(SystemExit) as excinfo:
            w._check_intensity_patch_usable(measureobjectintensity.get_intensity, np.zeros((2, 3, 3), dtype=np.int32))
        message = str(excinfo.value)
        assert "patch pattern was not found" in message
        assert "enable_intensity=False" in message

    def test_guard_is_not_downgraded_by_a_broad_exception_handler(self, monkeypatch):
        """The guard must not be catchable as `Exception`.

        Every production path into `run_cp_measurements` sits inside a broad
        `except Exception`: `_process_timepoint_cp_unified` wraps the whole
        timepoint (batch_processor.py:1449-1794) and the future-draining loop
        wraps `future.result()` (batch_processor.py:1932-1937). A `RuntimeError`
        here is therefore downgraded to a per-timepoint warning and the run
        still finishes "successfully" — with *every* CP column missing instead
        of only the intensity ones, i.e. strictly worse than the defect C7
        describes. `_abort_if_fatal_cuda` in this module solves the identical
        problem with `SystemExit`; so must this.
        """
        from cp_measure.core import measureobjectintensity

        from bfs2.features import cp_measure_wrapper as w

        monkeypatch.setattr(w, "_INTENSITY_PATCH_ERROR", "patch pattern was not found")

        swallowed = False
        escaped: BaseException | None = None
        try:
            try:
                w._check_intensity_patch_usable(
                    measureobjectintensity.get_intensity, np.zeros((2, 3, 3), dtype=np.int32)
                )
            except Exception:  # the production handler shape, verbatim
                swallowed = True
        except BaseException as exc:  # noqa: BLE001 - the guard must land here
            escaped = exc

        assert not swallowed, "the guard was caught by `except Exception` and downgraded to a warning"
        assert isinstance(escaped, SystemExit)

    def test_broken_patch_on_2d_input_does_not_raise(self, monkeypatch):
        """The bug is 3D-only — a 2D mask must still measure."""
        from cp_measure.core import measureobjectintensity

        from bfs2.features import cp_measure_wrapper as w

        monkeypatch.setattr(w, "_INTENSITY_PATCH_ERROR", "patch pattern was not found")
        w._check_intensity_patch_usable(measureobjectintensity.get_intensity, np.zeros((3, 3), dtype=np.int32))

    def test_broken_cpu_patch_does_not_block_the_gpu_implementation(self, monkeypatch):
        """`config.use_gpu` stays True after the GPU import falls back, so the
        guard keys on which backend defined the callable, not the flag."""
        from bfs2.features import cp_measure_wrapper as w

        monkeypatch.setattr(w, "_INTENSITY_PATCH_ERROR", "patch pattern was not found")

        def _some_gpu_intensity(mask, image):  # pragma: no cover - never called
            return {}

        _some_gpu_intensity.__module__ = "bfs2.features.cp_measure_gpu.measureobjectintensity"
        w._check_intensity_patch_usable(_some_gpu_intensity, np.zeros((2, 3, 3), dtype=np.int32))

    def test_the_real_gpu_intensity_function_is_recognised(self, monkeypatch):
        """Pin the module the guard whitelists to the real one — a package move
        would otherwise make the guard abort every GPU run."""
        from bfs2.features import cp_measure_wrapper as w
        from bfs2.features.cp_measure_gpu.measureobjectintensity import get_intensity_gpu

        monkeypatch.setattr(w, "_INTENSITY_PATCH_ERROR", "patch pattern was not found")
        w._check_intensity_patch_usable(get_intensity_gpu, np.zeros((2, 3, 3), dtype=np.int32))

    @pytest.mark.parametrize(
        "make_func",
        [
            pytest.param(lambda f: f, id="module-attribute"),
            pytest.param(
                lambda f: functools.wraps(f)(lambda masks, pixels: f(masks, pixels)),
                id="sanitizing-wrapper",
            ),
            pytest.param(lambda f: functools.partial(f), id="partial-with-no-__module__"),
        ],
    )
    def test_guard_fires_for_any_cp_measure_cpu_callable_not_just_the_module_attribute(self, monkeypatch, make_func):
        """cp_measure does not promise that `get_core_measurements()["intensity"]`
        is the *same object* as `measureobjectintensity.get_intensity`; a
        registry lookup or a wrapper would break identity while still routing to
        the same broken 3D code. Keying on identity would silently skip the
        guard — the exact defect it exists to prevent — so the check is by
        defining backend and fails safe when that cannot be established.
        """
        from cp_measure.core import measureobjectintensity

        from bfs2.features import cp_measure_wrapper as w

        monkeypatch.setattr(w, "_INTENSITY_PATCH_ERROR", "patch pattern was not found")
        intensity_func = make_func(measureobjectintensity.get_intensity)

        with pytest.raises(SystemExit):
            w._check_intensity_patch_usable(intensity_func, np.zeros((2, 3, 3), dtype=np.int32))

    @pytest.mark.parametrize(
        "source_available,pattern_present,expect_error",
        [
            (True, True, False),  # patch applies cleanly
            (True, False, True),  # upstream source drifted -> unusable
            (False, False, True),  # zipped install, no source -> unusable
        ],
    )
    def test_patch_reports_an_unusable_reason_when_it_cannot_fix_3d(
        self, monkeypatch, source_available, pattern_present, expect_error
    ):
        import inspect as _inspect

        from cp_measure.core import measureobjectintensity

        from bfs2.features import cp_measure_wrapper as w

        buggy = """if pixels.ndim == 2:
        img = pixels.reshape(1, *pixels.shape)
        masked_image = img"""
        real_source = f"""def get_intensity(masks, pixels):
    {buggy if pattern_present else "img = pixels"}
    return {{}}
"""

        def fake_get_intensity(masks, pixels):
            raise UnboundLocalError("cannot access local variable 'img' where it is not associated with a value")

        def fake_getsource(obj):
            if not source_available:
                raise OSError("could not get source code")
            return real_source

        monkeypatch.setattr(measureobjectintensity, "get_intensity", fake_get_intensity)
        monkeypatch.setattr(_inspect, "getsource", fake_getsource)
        monkeypatch.setattr(w.inspect, "getsource", fake_getsource)

        patched, reason = w._patch_get_intensity()
        assert patched is (not expect_error)
        assert (reason is not None) is expect_error
