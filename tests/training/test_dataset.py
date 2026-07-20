"""Unit tests for training source-pair collection."""

from __future__ import annotations

import numpy as np
import pytest
import tifffile

from bfs2.training.dataset import collect_pairs, load_pair_volumes, load_volume


def _write_volume(path, shape=(5, 8, 8), value=1):
    arr = np.full(shape, value, dtype=np.uint16)
    tifffile.imwrite(str(path), arr)
    return arr


@pytest.mark.unit
def test_collect_pairs_nuclei_matches_image_and_mask(tmp_path):
    """Test that nuclei pairs match image to mask by stem."""
    _write_volume(tmp_path / "sample_a.tif")
    _write_volume(tmp_path / "sample_a_masks.tif")

    pairs = collect_pairs([tmp_path], compartment="nuclei")

    assert len(pairs) == 1
    assert pairs[0].stem == "sample_a"
    assert pairs[0].image_paths == [tmp_path / "sample_a.tif"]
    assert pairs[0].mask_path == tmp_path / "sample_a_masks.tif"


@pytest.mark.unit
def test_collect_pairs_skips_mask_without_image(tmp_path):
    """Test that masks lacking a matching image are skipped."""
    _write_volume(tmp_path / "orphan_masks.tif")

    pairs = collect_pairs([tmp_path], compartment="nuclei")

    assert pairs == []


@pytest.mark.unit
def test_collect_pairs_pools_multiple_dirs(tmp_path):
    """Test that pairs are pooled across multiple dataset directories."""
    d1 = tmp_path / "proj1"
    d2 = tmp_path / "proj2"
    d1.mkdir()
    d2.mkdir()
    for d, name in ((d1, "a"), (d2, "b")):
        _write_volume(d / f"{name}.tif")
        _write_volume(d / f"{name}_masks.tif")

    pairs = collect_pairs([d1, d2], compartment="nuclei")

    assert {p.stem for p in pairs} == {"a", "b"}


@pytest.mark.unit
def test_collect_pairs_cell_requires_both_channels(tmp_path):
    """Test that cell compartment needs both nuclei and cell images."""
    _write_volume(tmp_path / "c1_nuclei.tif")
    _write_volume(tmp_path / "c1_masks.tif")
    # cell channel missing -> skipped
    pairs = collect_pairs([tmp_path], compartment="cell")
    assert pairs == []

    _write_volume(tmp_path / "c1_cell.tif")
    pairs = collect_pairs([tmp_path], compartment="cell")
    assert len(pairs) == 1
    assert len(pairs[0].image_paths) == 2


@pytest.mark.unit
def test_collect_pairs_empty_dirs_raises(tmp_path):
    """Test that an empty dataset_dirs list raises a clear error."""
    with pytest.raises(ValueError, match="dataset_dirs is empty"):
        collect_pairs([], compartment="nuclei")


@pytest.mark.unit
def test_collect_pairs_invalid_compartment_raises(tmp_path):
    """Test that an unknown compartment raises."""
    with pytest.raises(ValueError, match="compartment must be"):
        collect_pairs([tmp_path], compartment="bogus")


@pytest.mark.unit
def test_load_volume_rejects_non_3d(tmp_path):
    """Test that a 2D volume is rejected with a descriptive error."""
    tifffile.imwrite(str(tmp_path / "flat.tif"), np.zeros((8, 8), dtype=np.uint16))
    with pytest.raises(ValueError, match="Expected a 3D volume"):
        load_volume(tmp_path / "flat.tif")


@pytest.mark.unit
def test_load_pair_volumes_cell_composites_two_channels(tmp_path):
    """Test that cell compartment loads a (Z, 2, Y, X) composite."""
    _write_volume(tmp_path / "x_nuclei.tif", value=2)
    _write_volume(tmp_path / "x_cell.tif", value=3)
    _write_volume(tmp_path / "x_masks.tif", value=1)

    pairs = collect_pairs([tmp_path], compartment="cell")
    image, mask = load_pair_volumes(pairs[0], compartment="cell")

    assert image.shape == (5, 2, 8, 8)
    assert mask.shape == (5, 8, 8)
