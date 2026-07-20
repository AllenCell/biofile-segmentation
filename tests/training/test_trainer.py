"""Unit tests for training staging and split logic (no cellpose/GPU)."""

from __future__ import annotations

import numpy as np
import pytest
import tifffile

from bfs2.training.dataset import SourcePair
from bfs2.training.trainer import _split_pairs, prepare_staging
from bfs2.types import TrainingRequest


def _make_pair(i):
    return SourcePair(stem=f"s{i}", mask_path=None, image_paths=[], dataset_dir=None)


@pytest.mark.unit
def test_split_pairs_holds_out_test_fraction():
    """Test that a test fraction is held out when multiple volumes exist."""
    pairs = [_make_pair(i) for i in range(10)]
    train, test = _split_pairs(pairs, test_split=0.2, seed=0)
    assert len(test) == 2
    assert len(train) == 8


@pytest.mark.unit
def test_split_pairs_single_volume_keeps_all_for_train():
    """Test that a single source volume is never fully held out."""
    train, test = _split_pairs([_make_pair(0)], test_split=0.5, seed=0)
    assert len(train) == 1
    assert test == []


@pytest.mark.unit
def test_split_pairs_empty():
    """Test that empty input yields empty splits."""
    assert _split_pairs([], 0.2, 0) == ([], [])


def _write_volume(path, value=1):
    arr = np.zeros((5, 16, 16), dtype=np.uint16)
    if value:
        arr[1:4, 2:8, 2:8] = value
        arr[1:4, 10:14, 10:14] = value + 1
    tifffile.imwrite(str(path), arr)


@pytest.mark.unit
def test_prepare_staging_creates_train_and_test_dirs(tmp_path):
    """Test end-to-end staging from multi-project dirs into train/test slices."""
    data = tmp_path / "data"
    data.mkdir()
    for i in range(4):
        # image: nonzero so slices have signal; mask: two labels
        tifffile.imwrite(str(data / f"v{i}.tif"), np.random.randint(0, 255, (5, 16, 16), dtype=np.uint16))
        _write_volume(data / f"v{i}_masks.tif")

    request = TrainingRequest(
        dataset_dirs=[data],
        output_dir=tmp_path / "out",
        compartment="nuclei",
        planes=("YX",),
        test_split=0.25,
        seed=0,
    )
    staging = prepare_staging(request, tmp_path / "out")

    assert staging.n_source_volumes == 4
    assert staging.n_test_volumes == 1
    assert staging.n_train_volumes == 3
    assert staging.n_train_slices > 0
    assert staging.n_test_slices > 0
    assert staging.train_dir.is_dir()
    assert staging.test_dir.is_dir()
    assert staging.train_dir != staging.test_dir


@pytest.mark.unit
def test_prepare_staging_respects_object_range_filter(tmp_path):
    """Test that min/max objects-per-slice from the request flow into staging."""
    data = tmp_path / "data"
    data.mkdir()
    # One volume whose YX slices have 1, 5 and 10 objects respectively.
    img = np.random.randint(0, 255, (3, 64, 64), dtype=np.uint16)
    mask = np.zeros((3, 64, 64), dtype=np.uint16)
    for zi, count in enumerate((1, 5, 10)):
        for j in range(count):
            r, c = divmod(j, 8)
            mask[zi, r * 8 : r * 8 + 4, c * 8 : c * 8 + 4] = j + 1
    tifffile.imwrite(str(data / "v0.tif"), img, photometric="minisblack")
    tifffile.imwrite(str(data / "v0_masks.tif"), mask, photometric="minisblack")

    request = TrainingRequest(
        dataset_dirs=[data],
        output_dir=tmp_path / "out",
        compartment="nuclei",
        planes=("YX",),
        min_objects_per_slice=4,
        max_objects_per_slice=6,
        test_split=0.0,
    )
    staging = prepare_staging(request, tmp_path / "out")
    assert staging.n_train_slices == 1  # only the 5-object slice is in range


@pytest.mark.unit
def test_prepare_staging_applies_class_skip_rule_from_project(tmp_path):
    """Test that staging discovers predictions.csv and applies a class skip rule."""
    import pandas as pd

    project = tmp_path / "proj"
    data = project / "data"
    data.mkdir(parents=True)
    cls_dir = project / "classification"
    cls_dir.mkdir()

    # 3 YX slices with 1, 5, 10 objects (labels reused per slice).
    img = np.random.randint(0, 255, (3, 64, 64), dtype=np.uint16)
    mask = np.zeros((3, 64, 64), dtype=np.uint16)
    for zi, count in enumerate((1, 5, 10)):
        for j in range(count):
            r, c = divmod(j, 8)
            mask[zi, r * 8 : r * 8 + 4, c * 8 : c * 8 + 4] = j + 1
    tifffile.imwrite(str(data / "T0000.tif"), img, photometric="minisblack")
    tifffile.imwrite(str(data / "T0000_masks.tif"), mask, photometric="minisblack")

    # All objects classified apoptosis at timepoint 0.
    pd.DataFrame(
        {"object_id": list(range(1, 11)), "timepoint": [0] * 10, "predicted_class": ["apoptosis"] * 10}
    ).to_csv(cls_dir / "predictions.csv", index=False)

    request = TrainingRequest(
        dataset_dirs=[data],
        output_dir=tmp_path / "out",
        compartment="nuclei",
        planes=("YX",),
        min_objects_per_slice=1,
        test_split=0.0,
        skip_class_rules=["apoptosis>3"],
    )
    staging = prepare_staging(request, tmp_path / "out")
    # Slices with 5 and 10 apoptotic objects are dropped; only the 1-object slice stays.
    assert staging.n_train_slices == 1


@pytest.mark.unit
def test_prepare_staging_writes_training_set_record(tmp_path):
    """Test that staging writes training_set.csv matching the staged slice count."""
    data = tmp_path / "data"
    data.mkdir()
    for i in range(3):
        tifffile.imwrite(str(data / f"v{i}.tif"), np.random.randint(0, 255, (5, 32, 32), dtype=np.uint16))
        mask = np.zeros((5, 32, 32), dtype=np.uint16)
        mask[1:4, 2:10, 2:10] = 1
        mask[1:4, 14:22, 14:22] = 2
        tifffile.imwrite(str(data / f"v{i}_masks.tif"), mask)

    request = TrainingRequest(
        dataset_dirs=[data],
        output_dir=tmp_path / "out",
        compartment="nuclei",
        planes=("YX",),
        total_slices=4,
        test_split=0.0,
    )
    staging = prepare_staging(request, tmp_path / "out")

    assert staging.training_set_csv is not None and staging.training_set_csv.exists()
    import pandas as pd

    df = pd.read_csv(staging.training_set_csv)
    assert len(df) == staging.n_train_slices == 4


@pytest.mark.unit
def test_prepare_staging_no_pairs_raises(tmp_path):
    """Test that staging with no discoverable pairs raises a clear error."""
    empty = tmp_path / "empty"
    empty.mkdir()
    request = TrainingRequest(dataset_dirs=[empty], output_dir=tmp_path / "out")
    with pytest.raises(ValueError, match="No \\(image, mask\\) pairs found"):
        prepare_staging(request, tmp_path / "out")
