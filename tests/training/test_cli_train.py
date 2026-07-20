"""Tests for the `bfs train` CLI command (dry-run, no cellpose/GPU)."""

from __future__ import annotations

import numpy as np
import pytest
import tifffile

from bfs2.cli import BFS2CLI


def _make_dataset(d, n=2):
    d.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        tifffile.imwrite(str(d / f"v{i}.tif"), np.random.randint(0, 255, (5, 16, 16), dtype=np.uint16))
        mask = np.zeros((5, 16, 16), dtype=np.uint16)
        mask[1:4, 2:8, 2:8] = 1
        mask[1:4, 10:14, 10:14] = 2
        tifffile.imwrite(str(d / f"v{i}_masks.tif"), mask)


@pytest.mark.unit
def test_cli_train_dry_run_returns_success(tmp_path):
    """Test that `bfs train` (dry run) parses args and returns exit code 0."""
    d1 = tmp_path / "p1"
    d2 = tmp_path / "p2"
    _make_dataset(d1)
    _make_dataset(d2)

    rc = BFS2CLI().train(
        dataset_dirs=f"{d1},{d2}",
        output_dir=str(tmp_path / "out"),
        compartment="nuclei",
        planes="YX",
        dry_run=True,
    )
    assert rc == 0


@pytest.mark.unit
def test_cli_train_requires_dataset_dirs(tmp_path):
    """Test that an empty dataset_dirs exits with an error."""
    with pytest.raises(SystemExit):
        BFS2CLI().train(dataset_dirs="", output_dir=str(tmp_path / "out"))


@pytest.mark.unit
def test_cli_train_parses_class_rules(tmp_path):
    """Test that --skip-class/--boost-class comma strings drive class filtering."""
    import pandas as pd

    project = tmp_path / "proj"
    data = project / "data"
    data.mkdir(parents=True)
    cls_dir = project / "classification"
    cls_dir.mkdir()

    img = np.random.randint(0, 255, (3, 64, 64), dtype=np.uint16)
    mask = np.zeros((3, 64, 64), dtype=np.uint16)
    for zi, count in enumerate((1, 5, 10)):
        for j in range(count):
            r, c = divmod(j, 8)
            mask[zi, r * 8 : r * 8 + 4, c * 8 : c * 8 + 4] = j + 1
    tifffile.imwrite(str(data / "T0000.tif"), img, photometric="minisblack")
    tifffile.imwrite(str(data / "T0000_masks.tif"), mask, photometric="minisblack")
    pd.DataFrame(
        {"object_id": list(range(1, 11)), "timepoint": [0] * 10, "predicted_class": ["apoptosis"] * 10}
    ).to_csv(cls_dir / "predictions.csv", index=False)

    rc = BFS2CLI().train(
        dataset_dirs=str(data),
        output_dir=str(tmp_path / "out"),
        compartment="nuclei",
        planes="YX",
        min_objects_per_slice=1,
        skip_class="apoptosis>3",
        test_split=0.0,
        dry_run=True,
    )
    assert rc == 0
