"""Tests for Nellie organelle segmentation wrapper."""

import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import tifffile


def _make_nellie_mocks():
    """Create mock nellie modules so tests work without nellie installed."""
    mock_fileinfo_cls = MagicMock()
    mock_iminfo_cls = MagicMock()
    mock_filter_cls = MagicMock()
    mock_label_cls = MagicMock()
    mock_network_cls = MagicMock()

    # FileInfo instance mock - must have find_metadata/load_metadata
    mock_fileinfo_inst = MagicMock()
    mock_fileinfo_cls.return_value = mock_fileinfo_inst

    # Create fake nellie module hierarchy
    nellie = ModuleType("nellie")
    nellie_im_info = ModuleType("nellie.im_info")
    nellie_im_info_verifier = ModuleType("nellie.im_info.verifier")
    nellie_segmentation = ModuleType("nellie.segmentation")
    nellie_seg_filtering = ModuleType("nellie.segmentation.filtering")
    nellie_seg_labelling = ModuleType("nellie.segmentation.labelling")
    nellie_seg_networking = ModuleType("nellie.segmentation.networking")

    nellie_im_info_verifier.FileInfo = mock_fileinfo_cls
    nellie_im_info_verifier.ImInfo = mock_iminfo_cls
    nellie_seg_filtering.Filter = mock_filter_cls
    nellie_seg_labelling.Label = mock_label_cls
    nellie_seg_networking.Network = mock_network_cls

    modules = {
        "nellie": nellie,
        "nellie.im_info": nellie_im_info,
        "nellie.im_info.verifier": nellie_im_info_verifier,
        "nellie.segmentation": nellie_segmentation,
        "nellie.segmentation.filtering": nellie_seg_filtering,
        "nellie.segmentation.labelling": nellie_seg_labelling,
        "nellie.segmentation.networking": nellie_seg_networking,
    }

    return modules, mock_fileinfo_cls, mock_iminfo_cls, mock_filter_cls, mock_label_cls, mock_network_cls


def _setup_label_and_network(mock_label_cls, mock_network_cls, shape=(5, 10, 10)):
    """Configure mock Label and Network with memmap arrays."""
    label_inst = MagicMock()
    label_inst.instance_label_memmap = np.zeros(shape, dtype=np.int32)
    mock_label_cls.return_value = label_inst

    net_inst = MagicMock()
    net_inst.skel_relabelled_memmap = np.zeros(shape, dtype=np.uint32)
    mock_network_cls.return_value = net_inst

    return label_inst, net_inst


@pytest.mark.unit
class TestRunNellieSegmentation:
    """Tests for run_nellie_segmentation function."""

    def test_run_nellie_segmentation_returns_both_label_paths(self, tmp_path):
        """Test that run_nellie_segmentation returns both organelle and branch paths."""
        modules, mock_fileinfo, mock_iminfo, mock_filter, mock_label, mock_network = _make_nellie_mocks()
        _setup_label_and_network(mock_label, mock_network)

        input_tiff = tmp_path / "input.tif"
        input_tiff.touch()

        with patch.dict(sys.modules, modules):
            from bfs2.segmentation.nellie_wrapper import run_nellie_segmentation

            result = run_nellie_segmentation(input_tiff, output_dir=tmp_path)

        assert "organelle" in result
        assert "branch" in result
        assert "selected" in result
        assert result["selected"] == result["organelle"]

    def test_run_nellie_segmentation_label_level_branch_selects_branch(self, tmp_path):
        """Test that run_nellie_segmentation with label_level='branch' sets selected to branch path."""
        modules, mock_fileinfo, mock_iminfo, mock_filter, mock_label, mock_network = _make_nellie_mocks()
        _setup_label_and_network(mock_label, mock_network)

        input_tiff = tmp_path / "input.tif"
        input_tiff.touch()

        with patch.dict(sys.modules, modules):
            from bfs2.segmentation.nellie_wrapper import run_nellie_segmentation

            result = run_nellie_segmentation(input_tiff, output_dir=tmp_path, label_level="branch")

        assert result["selected"] == result["branch"]

    def test_run_nellie_segmentation_calls_pipeline_steps(self, tmp_path):
        """Test that run_nellie_segmentation calls all Nellie pipeline steps in correct order."""
        modules, mock_fileinfo, mock_iminfo, mock_filter, mock_label, mock_network = _make_nellie_mocks()
        label_inst, net_inst = _setup_label_and_network(mock_label, mock_network)

        input_tiff = tmp_path / "input.tif"
        input_tiff.touch()

        with patch.dict(sys.modules, modules):
            from bfs2.segmentation.nellie_wrapper import run_nellie_segmentation

            run_nellie_segmentation(input_tiff, output_dir=tmp_path)

        # FileInfo created with path and output_dir
        mock_fileinfo.assert_called_once()
        assert mock_fileinfo.call_args.args[0] == str(input_tiff)
        assert Path(mock_fileinfo.call_args.kwargs["output_dir"]).name.startswith("bfs2_nellie_")
        assert mock_fileinfo.call_args.kwargs["output_naming"] == "stable"
        fileinfo_inst = mock_fileinfo.return_value
        fileinfo_inst.find_metadata.assert_called_once()
        fileinfo_inst.load_metadata.assert_called_once()

        # ImInfo created with FileInfo instance
        mock_iminfo.assert_called_once_with(fileinfo_inst)

        # Pipeline steps called
        mock_filter.return_value.run.assert_called_once()
        label_inst.run.assert_called_once()
        net_inst.run.assert_called_once()

    def test_run_nellie_segmentation_creates_output_files(self, tmp_path):
        """Test that run_nellie_segmentation creates output TIFF files."""
        modules, mock_fileinfo, mock_iminfo, mock_filter, mock_label, mock_network = _make_nellie_mocks()
        _setup_label_and_network(mock_label, mock_network)

        input_tiff = tmp_path / "input.tif"
        input_tiff.touch()

        with patch.dict(sys.modules, modules):
            from bfs2.segmentation.nellie_wrapper import run_nellie_segmentation

            result = run_nellie_segmentation(input_tiff, output_dir=tmp_path)

        assert result["organelle"].exists()
        assert result["branch"].exists()

    def test_run_nellie_segmentation_passes_tuning_parameters(self, tmp_path):
        """Test that Nellie tuning parameters are forwarded to Filter, Label, and Network."""
        modules, mock_fileinfo, mock_iminfo, mock_filter, mock_label, mock_network = _make_nellie_mocks()
        _setup_label_and_network(mock_label, mock_network)

        input_tiff = tmp_path / "input.tif"
        input_tiff.touch()

        with patch.dict(sys.modules, modules):
            from bfs2.segmentation.nellie_wrapper import run_nellie_segmentation

            run_nellie_segmentation(
                input_tiff,
                output_dir=tmp_path,
                device="cpu",
                low_memory=True,
                max_chunk_voxels=123456,
                filter_remove_edges=True,
                filter_min_radius_um=0.4,
                filter_max_radius_um=1.8,
                filter_alpha_sq=0.7,
                filter_beta_sq=0.9,
                filter_frob_thresh=0.12,
                filter_frob_thresh_division=3.0,
                filter_max_threshold_samples=654321,
                label_threshold=0.33,
                label_otsu_thresh_intensity=True,
                label_chunk_z=7,
                label_flush_interval=2,
                label_min_radius_um=0.5,
                label_threshold_sampling_pixels=765432,
                label_histogram_nbins=128,
                network_min_radius_um=0.35,
                network_max_radius_um=1.7,
            )

        mock_filter.assert_called_once_with(
            mock_iminfo.return_value,
            remove_edges=True,
            min_radius_um=0.4,
            max_radius_um=1.8,
            alpha_sq=0.7,
            beta_sq=0.9,
            frob_thresh=0.12,
            frob_thresh_division=3.0,
            device="cpu",
            low_memory=True,
            max_chunk_voxels=123456,
            max_threshold_samples=654321,
        )
        mock_label.assert_called_once_with(
            mock_iminfo.return_value,
            threshold=0.33,
            otsu_thresh_intensity=True,
            chunk_z=7,
            flush_interval=2,
            min_radius_um=0.5,
            threshold_sampling_pixels=765432,
            histogram_nbins=128,
            device="cpu",
            low_memory=True,
            max_chunk_voxels=123456,
        )
        mock_network.assert_called_once_with(
            mock_iminfo.return_value,
            min_radius_um=0.35,
            max_radius_um=1.7,
            device="cpu",
            low_memory=True,
            max_chunk_voxels=123456,
        )

    def test_run_nellie_segmentation_defaults_output_dir_to_input_parent(self, tmp_path):
        """Test that run_nellie_segmentation defaults output to input file's parent directory."""
        modules, mock_fileinfo, mock_iminfo, mock_filter, mock_label, mock_network = _make_nellie_mocks()
        _setup_label_and_network(mock_label, mock_network)

        subdir = tmp_path / "subdir"
        subdir.mkdir()
        input_tiff = subdir / "input.tif"
        input_tiff.touch()

        with patch.dict(sys.modules, modules):
            from bfs2.segmentation.nellie_wrapper import run_nellie_segmentation

            result = run_nellie_segmentation(input_tiff)

        assert result["organelle"].parent == subdir

    def test_run_nellie_segmentation_retries_with_staged_ome_on_axes_error(self, tmp_path):
        """Test Nellie retry path when the original TIFF is rejected for invalid axes."""
        modules, mock_fileinfo, mock_iminfo, mock_filter, mock_label, mock_network = _make_nellie_mocks()
        _setup_label_and_network(mock_label, mock_network)

        input_tiff = tmp_path / "input.tif"
        tifffile.imwrite(str(input_tiff), np.zeros((5, 10, 10), dtype=np.uint16), metadata={"axes": "ZYX"})

        failing_fileinfo_inst = MagicMock()
        failing_fileinfo_inst.find_metadata.side_effect = ValueError("Cannot save file with invalid axes or dimensions")
        succeeding_fileinfo_inst = MagicMock()
        mock_fileinfo.side_effect = [failing_fileinfo_inst, succeeding_fileinfo_inst]

        with patch.dict(sys.modules, modules), patch.object(Path, "unlink", autospec=True) as mock_unlink:
            from bfs2.segmentation.nellie_wrapper import run_nellie_segmentation

            result = run_nellie_segmentation(
                input_tiff,
                output_dir=tmp_path,
                voxel_xy_um=0.5416666667,
                voxel_z_um=2.0,
            )

        assert result["organelle"].exists()
        assert mock_fileinfo.call_count == 2
        first_path = mock_fileinfo.call_args_list[0].args[0]
        second_path = mock_fileinfo.call_args_list[1].args[0]
        assert first_path.endswith("input.tif")
        assert second_path.endswith("__nellie_input.ome.tif")
        mock_unlink.assert_called_once()
        with tifffile.TiffFile(second_path) as tif:
            ome = tif.ome_metadata
        assert "PhysicalSizeX=\"0.5416666667\"" in ome
        assert "PhysicalSizeY=\"0.5416666667\"" in ome
        assert "PhysicalSizeZ=\"2.0\"" in ome
