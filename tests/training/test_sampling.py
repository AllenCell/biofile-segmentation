"""Unit tests for global slice sampling and the training-set record CSV."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bfs2.training.sampling import (
    SliceMeta,
    _stable_slice_seed,
    enumerate_candidates,
    materialize_slices,
    parse_class_fraction_rule,
    select_slices,
    write_training_set_csv,
)


def _labeled_volume(shape=(5, 32, 32)):
    img = np.random.randint(0, 255, shape, dtype=np.uint16)
    mask = np.zeros(shape, dtype=np.uint16)
    mask[1:4, 2:10, 2:10] = 1
    mask[1:4, 14:22, 14:22] = 2
    return img, mask


@pytest.mark.unit
def test_parse_class_fraction_rule_valid():
    """Test that a 'class OP n:frac' spec parses into a rule + fraction."""
    rule, frac = parse_class_fraction_rule("metaphase>=1:0.3")
    assert rule.class_name == "metaphase"
    assert rule.op == ">="
    assert rule.threshold == 1
    assert frac == pytest.approx(0.3)


@pytest.mark.unit
@pytest.mark.parametrize("spec", ["metaphase>=1", "metaphase>=1:abc", "metaphase>=1:1.5"])
def test_parse_class_fraction_rule_invalid(spec):
    """Test that malformed class-fraction specs raise."""
    with pytest.raises(ValueError):
        parse_class_fraction_rule(spec)


@pytest.mark.unit
def test_enumerate_candidates_records_metadata():
    """Test that enumeration yields per-slice metadata across planes."""
    img, mask = _labeled_volume((5, 32, 32))
    metas = enumerate_candidates(
        iter([("v0", img, mask, None)]),
        planes=("YX", "YZ", "XZ"),
        min_objects_per_slice=1,
    )
    assert metas
    planes = {m.plane for m in metas}
    assert planes == {"YX", "YZ", "XZ"}
    yx = [m for m in metas if m.plane == "YX"]
    assert len(yx) == 3  # z=1..3 contain objects; empty z-planes are filtered out
    assert all(m.z_dim == 5 for m in metas)
    assert all(m.volume == "v0" for m in metas)


@pytest.mark.unit
def test_select_slices_respects_total_budget():
    """Test that the global budget caps the number of selected slices."""
    metas = [
        SliceMeta(volume="v", plane="YX", slice_index=i, n_objects=3, height=32, width=32, z_dim=5) for i in range(50)
    ]
    selected = select_slices(metas, total_slices=10, seed=0)
    assert len(selected) == 10


@pytest.mark.unit
def test_select_slices_plane_fractions():
    """Test that plane-composition fractions steer the selection mix."""
    metas = []
    for plane in ("YX", "YZ", "XZ"):
        for i in range(100):
            metas.append(SliceMeta(volume="v", plane=plane, slice_index=i, n_objects=3, height=8, width=8, z_dim=5))
    selected = select_slices(metas, total_slices=100, frac_xy=0.5, frac_yz=0.25, frac_xz=0.25, seed=1)
    counts = {p: sum(1 for m in selected if m.plane == p) for p in ("YX", "YZ", "XZ")}
    assert len(selected) == 100
    assert counts["YX"] == 50
    assert counts["YZ"] == 25
    assert counts["XZ"] == 25


@pytest.mark.unit
def test_select_slices_class_fraction_target():
    """Test that a class-fraction target raises representation of that class."""
    metas = []
    # 10 metaphase-containing slices, 90 without.
    for i in range(10):
        metas.append(
            SliceMeta(
                volume="v",
                plane="YX",
                slice_index=i,
                n_objects=3,
                height=8,
                width=8,
                z_dim=5,
                class_counts={"metaphase": 2},
            )
        )
    for i in range(10, 100):
        metas.append(
            SliceMeta(
                volume="v",
                plane="YX",
                slice_index=i,
                n_objects=3,
                height=8,
                width=8,
                z_dim=5,
                class_counts={"interphase": 3},
            )
        )
    rule, frac = parse_class_fraction_rule("metaphase>=1:0.3")
    selected = select_slices(metas, total_slices=20, class_fraction_rules=[(rule, frac)], seed=2)
    n_meta = sum(1 for m in selected if m.class_counts.get("metaphase", 0) >= 1)
    # Target is 30% of 20 = 6; all 10 available, so at least 6 should be present.
    assert n_meta >= 6


@pytest.mark.unit
def test_select_slices_deterministic():
    """Test that selection is reproducible for a fixed seed."""
    metas = [
        SliceMeta(volume="v", plane="YX", slice_index=i, n_objects=3, height=8, width=8, z_dim=5) for i in range(50)
    ]
    a = select_slices(metas, total_slices=10, seed=7)
    b = select_slices(metas, total_slices=10, seed=7)
    assert [m.slice_index for m in a] == [m.slice_index for m in b]


@pytest.mark.unit
def test_materialize_slices_writes_selected(tmp_path):
    """Test that only selected slices are written to disk."""
    img, mask = _labeled_volume((5, 32, 32))
    metas = enumerate_candidates(iter([("v0", img, mask, None)]), planes=("YX",), min_objects_per_slice=1)
    selected = select_slices(metas, total_slices=2, seed=0)
    n = materialize_slices(iter([("v0", img, mask, None)]), selected, tmp_path)
    assert n == 2
    assert len(list(tmp_path.glob("v0_YX_*_masks.tif"))) == 2


@pytest.mark.unit
def test_write_training_set_csv_schema(tmp_path):
    """Test that the record CSV has the expected single-source-of-truth columns."""
    metas = [
        SliceMeta(
            volume="v",
            plane="YX",
            slice_index=0,
            n_objects=4,
            height=32,
            width=32,
            z_dim=5,
            class_counts={"metaphase": 1},
        ),
    ]
    path = write_training_set_csv(metas, tmp_path / "training_set.csv", split="train")
    df = pd.read_csv(path)
    for col in (
        "split",
        "volume",
        "plane",
        "slice_index",
        "n_objects",
        "height",
        "width",
        "z_dim",
        "priority",
        "class_metaphase",
    ):
        assert col in df.columns
    assert df.loc[0, "split"] == "train"
    assert df.loc[0, "class_metaphase"] == 1


@pytest.mark.unit
def test_stable_slice_seed_is_process_stable():
    """Test that the crop seed is deterministic (not Python's salted hash)."""
    import subprocess
    import sys

    expr = "from bfs2.training.sampling import _stable_slice_seed; print(_stable_slice_seed('volA', 'YX', 7, 0))"
    a = subprocess.check_output([sys.executable, "-c", expr], text=True).strip()
    b = subprocess.check_output([sys.executable, "-c", expr], text=True).strip()
    assert a == b
    # In-process determinism + sensitivity to inputs.
    assert _stable_slice_seed("volA", "YX", 7, 0) == int(a)
    assert _stable_slice_seed("volA", "YX", 7, 0) != _stable_slice_seed("volA", "YX", 8, 0)


@pytest.mark.unit
def test_materialize_slices_crops_reproducibly(tmp_path):
    """Test that materializing the same selection twice yields identical crops."""
    import tifffile

    img, mask = _labeled_volume((5, 64, 64))
    metas = enumerate_candidates(iter([("v0", img, mask, None)]), planes=("YX",), min_objects_per_slice=1)
    selected = select_slices(metas, total_slices=2, seed=0)
    a, b = tmp_path / "a", tmp_path / "b"
    materialize_slices(iter([("v0", img, mask, None)]), selected, a, crop_size=16, seed=3)
    materialize_slices(iter([("v0", img, mask, None)]), selected, b, crop_size=16, seed=3)
    for fa in sorted(a.glob("*.tif")):
        fb = b / fa.name
        assert np.array_equal(tifffile.imread(str(fa)), tifffile.imread(str(fb)))
