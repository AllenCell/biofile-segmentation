"""
Tests for measurement_pipeline.py - per-timepoint feature extraction helpers.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest

from bfs2.features.measurement_pipeline import _io_mask_and_first_channel, _relabel_sequential_view


@pytest.mark.unit
class TestRelabelSequentialView:
    """Tests for _relabel_sequential_view helper."""

    def test_empty_mask_returns_zeros(self):
        """Test that an all-zero mask is returned unchanged as int32."""
        mask = np.zeros((4, 4, 4), dtype=np.int32)
        new_mask, labels = _relabel_sequential_view(mask)
        assert np.all(new_mask == 0)
        assert labels.size == 0

    def test_sequential_labels_preserved(self):
        """Test that labels 1..N are already valid after relabeling."""
        mask = np.array([[[1, 1, 2], [2, 3, 3], [0, 0, 0]]], dtype=np.int32)
        new_mask, labels = _relabel_sequential_view(mask)
        # Background stays 0
        assert new_mask[0, 2, 0] == 0
        # All non-zero values must be positive integers
        assert np.all(new_mask[mask != 0] > 0)
        assert labels.size == 3  # 3 unique labels

    def test_non_sequential_labels_become_sequential(self):
        """Test that arbitrary label IDs (e.g. track IDs) become 1..N."""
        mask = np.zeros((3, 3, 3), dtype=np.int64)
        mask[0, 0, 0] = 100
        mask[1, 1, 1] = 200
        mask[2, 2, 2] = 50
        new_mask, labels = _relabel_sequential_view(mask)
        # Should have sequential labels 1, 2, 3
        unique_vals = sorted(np.unique(new_mask[new_mask != 0]).tolist())
        assert unique_vals == [1, 2, 3]
        # Original labels should be sorted
        assert sorted(labels.tolist()) == [50, 100, 200]

    def test_background_always_zero(self):
        """Test that background pixels (0) remain 0 after relabeling."""
        mask = np.array([[[0, 5], [5, 0]]], dtype=np.int32)
        new_mask, _ = _relabel_sequential_view(mask)
        assert new_mask[0, 0, 0] == 0
        assert new_mask[0, 1, 1] == 0

    def test_output_dtype_is_int32(self):
        """Test that output mask is always int32."""
        mask = np.array([[[1, 2, 0]]], dtype=np.int64)
        new_mask, _ = _relabel_sequential_view(mask)
        assert new_mask.dtype == np.int32

    def test_single_label_maps_to_one(self):
        """Test that a mask with one unique label maps it to 1."""
        mask = np.ones((2, 2, 2), dtype=np.int32) * 999
        mask[0, 0, 0] = 0
        new_mask, labels = _relabel_sequential_view(mask)
        assert set(np.unique(new_mask).tolist()) == {0, 1}
        assert labels[0] == 999


@pytest.mark.unit
class TestIoMaskAndFirstChannel:
    """Tests for _io_mask_and_first_channel parallel I/O helper."""

    def test_returns_mask_and_image(self):
        """Test that it returns the mask and first channel from mock readers."""
        expected_mask = np.zeros((5, 10, 10), dtype=np.int32)
        expected_img = np.ones((5, 10, 10), dtype=np.float32)

        mask_reader = MagicMock()
        mask_reader.get.return_value = expected_mask

        raw_reader = MagicMock()
        raw_reader.get_channel.return_value = expected_img

        msk, img0 = _io_mask_and_first_channel(t=0, raw_reader=raw_reader, first_ch=2, mask_reader=mask_reader)

        assert np.array_equal(msk, expected_mask)
        assert np.array_equal(img0, expected_img)
        mask_reader.get.assert_called_once_with(0)
        raw_reader.get_channel.assert_called_once_with(0, 2)

    def test_passes_timepoint_to_readers(self):
        """Test that timepoint t is forwarded to both readers."""
        mask_reader = MagicMock()
        mask_reader.get.return_value = np.zeros((2, 2, 2), dtype=np.int32)
        raw_reader = MagicMock()
        raw_reader.get_channel.return_value = np.zeros((2, 2, 2), dtype=np.float32)

        _io_mask_and_first_channel(t=7, raw_reader=raw_reader, first_ch=0, mask_reader=mask_reader)

        mask_reader.get.assert_called_once_with(7)
        raw_reader.get_channel.assert_called_once_with(7, 0)


@pytest.mark.unit
class TestProcessTimepointGpuDevice:
    """Tests for process_timepoint gpu_device pinning (lines 318-321) and gpu_metrics branch (line 376)."""

    def _build_readers(self):
        """Build mock raw and mask readers."""
        mask = np.zeros((4, 8, 8), dtype=np.int32)
        mask[2, 4, 4] = 1  # one label
        img = np.ones((4, 8, 8), dtype=np.float32)

        mask_reader = MagicMock()
        mask_reader.get.return_value = mask

        raw_reader = MagicMock()
        raw_reader.get_channel.return_value = img
        return raw_reader, mask_reader

    def test_gpu_device_pin_called_when_gpu_and_device_set(self):
        """Test that set_gpu_device is called when gpu=True and gpu_device is provided (lines 318-321)."""
        from unittest.mock import patch

        from bfs2.features.measurement_pipeline import process_timepoint

        raw_reader, mask_reader = self._build_readers()

        with (
            patch("bfs2.features.measurement_pipeline.RawReader", return_value=raw_reader),
            patch("bfs2.features.measurement_pipeline.MaskReader", return_value=mask_reader),
            patch("bfs2.utils.gpu_scheduler.set_gpu_device") as mock_set_device,
            patch("bfs2.features.measurement_pipeline._init_cupy"),
            patch("bfs2.features.measurement_pipeline.gpu_label_reductions", return_value={}),
        ):
            process_timepoint(
                t=0,
                raw_args=("/fake/raw", "T{t:03d}.tif", "none", 0.0, 100.0),
                mask_args=("/fake/masks", "mask_T{t:03d}.tif"),
                channels=[0],
                gpu_metrics=["voxels"],
                gpu=True,
                channel_threads=1,
                gpu_sema=None,
                free_gpu_between_tp=False,
                gpu_device=2,
            )
        mock_set_device.assert_called_once_with(2)

    def test_gpu_device_not_called_when_gpu_false(self):
        """Test that set_gpu_device is not called when gpu=False (lines 318-321 not entered)."""
        from unittest.mock import patch

        from bfs2.features.measurement_pipeline import process_timepoint

        raw_reader, mask_reader = self._build_readers()

        with (
            patch("bfs2.features.measurement_pipeline.RawReader", return_value=raw_reader),
            patch("bfs2.features.measurement_pipeline.MaskReader", return_value=mask_reader),
            patch("bfs2.utils.gpu_scheduler.set_gpu_device") as mock_set_device,
            patch("bfs2.features.measurement_pipeline._init_cupy"),
            patch("bfs2.features.measurement_pipeline.gpu_label_reductions", return_value={}),
        ):
            process_timepoint(
                t=0,
                raw_args=("/fake/raw", "T{t:03d}.tif", "none", 0.0, 100.0),
                mask_args=("/fake/masks", "mask_T{t:03d}.tif"),
                channels=[0],
                gpu_metrics=["voxels"],
                gpu=False,
                channel_threads=1,
                gpu_sema=None,
                free_gpu_between_tp=False,
                gpu_device=2,
            )
        mock_set_device.assert_not_called()

    def test_gpu_metrics_branch_entered_when_gpu_true(self):
        """Test that gpu_label_reductions is called when gpu=True and gpu_metrics set (line 376)."""
        from unittest.mock import patch

        from bfs2.features.measurement_pipeline import process_timepoint

        raw_reader, mask_reader = self._build_readers()

        with (
            patch("bfs2.features.measurement_pipeline.RawReader", return_value=raw_reader),
            patch("bfs2.features.measurement_pipeline.MaskReader", return_value=mask_reader),
            patch("bfs2.utils.gpu_scheduler.set_gpu_device"),
            patch("bfs2.features.measurement_pipeline._init_cupy"),
            patch("bfs2.features.measurement_pipeline.gpu_label_reductions", return_value={}) as mock_gpu,
        ):
            process_timepoint(
                t=0,
                raw_args=("/fake/raw", "T{t:03d}.tif", "none", 0.0, 100.0),
                mask_args=("/fake/masks", "mask_T{t:03d}.tif"),
                channels=[0],
                gpu_metrics=["voxels", "int_mean"],
                gpu=True,
                channel_threads=1,
                gpu_sema=None,
                free_gpu_between_tp=False,
                gpu_device=None,
            )
        mock_gpu.assert_called()


@pytest.mark.unit
class TestInitCupyPool:
    """Tests for _init_cupy memory-pool binding.

    Installing a private pool via set_allocator desyncs cp.get_default_memory_pool()
    from the active allocator, so the CP phase's free_all_blocks() cleanups free the
    wrong pool and leak VRAM (per-timepoint OOM on large volumes). _init_cupy must
    bind to the default pool and must NOT call set_allocator.
    """

    def test_init_cupy_binds_default_pool_without_set_allocator(self):
        import sys
        from unittest.mock import patch

        import bfs2.features.measurement_pipeline as mp

        default_pool = MagicMock(name="default_memory_pool")
        default_pinned = MagicMock(name="default_pinned_memory_pool")
        fake_cupy = MagicMock(name="cupy")
        fake_cupy.get_default_memory_pool.return_value = default_pool
        fake_cupy.get_default_pinned_memory_pool.return_value = default_pinned

        saved = (mp._cupy_initialized, mp._CUPY_AVAILABLE, mp._CP_MEM, mp._CP_PIN)
        try:
            mp._cupy_initialized = False
            with patch.dict(sys.modules, {"cupy": fake_cupy}):
                mp._init_cupy()

            assert mp._CUPY_AVAILABLE is True
            assert mp._CP_MEM is default_pool
            assert mp._CP_PIN is default_pinned
            fake_cupy.cuda.set_allocator.assert_not_called()
            fake_cupy.cuda.set_pinned_memory_allocator.assert_not_called()
        finally:
            mp._cupy_initialized, mp._CUPY_AVAILABLE, mp._CP_MEM, mp._CP_PIN = saved
