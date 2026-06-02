"""Tests for Fixes F1 & F2 — voxel-size hard-fail in metadata_extractor &
tiff_folder.

User directive: removing silent defaults (0.16 µm XY / 0.5 µm Z) so a TIFF
folder without explicit or embedded pixel-size metadata cannot proceed to
segmentation/tracking with corrupted anisotropy.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import tifffile


def _write_plain_tiff_no_metadata(path: Path) -> None:
    """Write a TIFF that intentionally lacks OME-XML and ImageJ tags."""
    rng = np.random.default_rng(0)
    vol = rng.integers(0, 1000, size=(3, 4, 4), dtype=np.uint16)
    tifffile.imwrite(str(path), vol)


def _write_ome_tiff_with_voxel_sizes(path: Path, xy: float, z: float) -> None:
    """Write a TIFF that embeds PhysicalSizeX/Y/Z via the ome-metadata writer."""
    rng = np.random.default_rng(0)
    vol = rng.integers(0, 1000, size=(3, 4, 4), dtype=np.uint16)
    tifffile.imwrite(
        str(path),
        vol,
        ome=True,
        metadata={
            "PhysicalSizeX": xy,
            "PhysicalSizeY": xy,
            "PhysicalSizeZ": z,
            "PhysicalSizeXUnit": "µm",
            "PhysicalSizeYUnit": "µm",
            "PhysicalSizeZUnit": "µm",
        },
    )


@pytest.mark.unit
def test_tiff_folder_metadata_raises_when_no_voxel_sizes(tmp_path):
    """No OME-XML, no override → ValueError with actionable text."""
    from bfs2.io.tiff_folder import TiffFolderLayout, tiff_folder_to_image_metadata

    _write_plain_tiff_no_metadata(tmp_path / "sample_T0001.tif")
    _write_plain_tiff_no_metadata(tmp_path / "sample_T0002.tif")

    # No overrides on the layout → must fail.
    layout = TiffFolderLayout(regex=r"^sample_T(?P<T>\d+)\.tiff?$")
    with pytest.raises(ValueError, match="Voxel sampling could not be determined"):
        tiff_folder_to_image_metadata(tmp_path, layout)


@pytest.mark.unit
def test_tiff_folder_metadata_uses_explicit_overrides(tmp_path):
    """Layout overrides bypass the autodetect step and succeed even on bare TIFFs."""
    from bfs2.io.tiff_folder import TiffFolderLayout, tiff_folder_to_image_metadata

    _write_plain_tiff_no_metadata(tmp_path / "sample_T0001.tif")

    layout = TiffFolderLayout(
        regex=r"^sample_T(?P<T>\d+)\.tiff?$",
        voxel_xy_um=0.108,
        voxel_z_um=0.270,
    )
    meta = tiff_folder_to_image_metadata(tmp_path, layout)
    assert meta.voxel_size_x_um == pytest.approx(0.108)
    assert meta.voxel_size_z_um == pytest.approx(0.270)


@pytest.mark.unit
def test_tiff_folder_metadata_reads_ome_xml(tmp_path):
    """When TIFFs embed PhysicalSizeX/Z, autodetect resolves without overrides."""
    from bfs2.io.tiff_folder import TiffFolderLayout, tiff_folder_to_image_metadata

    _write_ome_tiff_with_voxel_sizes(tmp_path / "sample_T0001.tif", xy=0.16, z=0.5)
    _write_ome_tiff_with_voxel_sizes(tmp_path / "sample_T0002.tif", xy=0.16, z=0.5)

    layout = TiffFolderLayout(regex=r"^sample_T(?P<T>\d+)\.tiff?$")
    meta = tiff_folder_to_image_metadata(tmp_path, layout)
    assert meta.voxel_size_x_um == pytest.approx(0.16)
    assert meta.voxel_size_z_um == pytest.approx(0.5)


@pytest.mark.unit
def test_metadata_extractor_raises_on_tiff_folder_without_sampling(tmp_path):
    """Top-level extract_metadata() must propagate the F1 hard-fail.

    The previous fallback returned an ImageMetadata stub with default
    (0.16, 0.5) voxel sizes; that fallback is gone.
    """
    from bfs2.io.metadata_extractor import extract_metadata

    _write_plain_tiff_no_metadata(tmp_path / "sample_T0001.tif")

    with pytest.raises(ValueError, match="voxel sampling"):
        extract_metadata(str(tmp_path))
