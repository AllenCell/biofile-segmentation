"""Tests for per-compartment structure-mask metrics (N06, N13)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import tifffile

from bfs2.features.structure_features import (
    _find_compartment_mask,
    measure_structure_for_scene,
)

pytestmark = pytest.mark.unit


def _write(path, arr):
    path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(str(path), np.asarray(arr))
    return path


# --------------------------------------------------------------------------
# N06 — never substitute another timepoint's compartment mask
# --------------------------------------------------------------------------


def test_find_compartment_mask_matching_timepoint_returns_that_file(tmp_path):
    """Test that the mask whose _T token equals tp is chosen."""
    _write(tmp_path / "s_T0_cp_masks.tif", np.zeros((1, 1, 1), np.uint16))
    _write(tmp_path / "s_T1_cp_masks.tif", np.zeros((1, 1, 1), np.uint16))

    assert _find_compartment_mask(tmp_path, "*_cp_masks*.tif", 1).name == "s_T1_cp_masks.tif"
    assert _find_compartment_mask(tmp_path, "*_cp_masks*.tif", 0).name == "s_T0_cp_masks.tif"


def test_find_compartment_mask_missing_timepoint_returns_none(tmp_path, caplog):
    """Test that an absent timepoint yields None instead of another frame's mask."""
    _write(tmp_path / "s_T0_cp_masks.tif", np.zeros((1, 1, 1), np.uint16))
    _write(tmp_path / "s_T1_cp_masks.tif", np.zeros((1, 1, 1), np.uint16))

    with caplog.at_level("WARNING"):
        assert _find_compartment_mask(tmp_path, "*_cp_masks*.tif", 5) is None
    assert "timepoint 5" in caplog.text


def test_find_compartment_mask_single_untimed_mask_is_timepoint_invariant(tmp_path):
    """Test that one mask with no _T token still serves every timepoint."""
    _write(tmp_path / "s_cp_masks.tif", np.zeros((1, 1, 1), np.uint16))

    for tp in (0, 3, 99):
        assert _find_compartment_mask(tmp_path, "*_cp_masks*.tif", tp).name == "s_cp_masks.tif"


def test_find_compartment_mask_multiple_untimed_masks_returns_none(tmp_path):
    """Test that an ambiguous set of untimed masks is not resolved arbitrarily."""
    _write(tmp_path / "a_cp_masks.tif", np.zeros((1, 1, 1), np.uint16))
    _write(tmp_path / "b_cp_masks.tif", np.zeros((1, 1, 1), np.uint16))

    assert _find_compartment_mask(tmp_path, "*_cp_masks*.tif", 0) is None


def test_find_compartment_mask_empty_dir_returns_none(tmp_path):
    """Test that a directory with no masks yields None."""
    assert _find_compartment_mask(tmp_path, "*_cp_masks*.tif", 0) is None


def test_measure_structure_skips_timepoint_without_its_compartment_mask(tmp_path):
    """Test that T1 structure is not measured against the T0 compartment mask.

    The T0 nucleus sits at x<4 and the T1 structure sits at x>=4. Falling back
    to the T0 mask reports the T1 structure as zero overlap for a nucleus that
    does not exist at T1 — a plausible, wrong row. The fix drops the row.
    """
    struct_dir = tmp_path / "struct"
    comp_dir = tmp_path / "comp"
    raw_dir = tmp_path / "raw"

    comp_t0 = np.zeros((2, 4, 8), np.uint16)
    comp_t0[:, :, :4] = 1
    _write(comp_dir / "s_T0_cp_masks.tif", comp_t0)

    struct = np.zeros((2, 4, 8), np.uint16)
    struct[:, :, 4:] = 1
    _write(struct_dir / "s_C1_T0_megaseg_masks.tif", struct)
    _write(struct_dir / "s_C1_T1_megaseg_masks.tif", struct)
    _write(raw_dir / "s_C1_T0.tif", np.ones((2, 4, 8), np.uint16))
    _write(raw_dir / "s_C1_T1.tif", np.ones((2, 4, 8), np.uint16))

    df = measure_structure_for_scene(
        "S0",
        struct_dir,
        {"nuc": comp_dir},
        {"nuc": "*_cp_masks*.tif"},
        raw_dir,
    ).compartments

    assert set(df["timepoint"]) == {0}, "T1 must not borrow the T0 compartment mask"


# --------------------------------------------------------------------------
# N13 — sparse instance-vs-compartment ownership
# --------------------------------------------------------------------------


def _instance_ownership(tmp_path, comp, struct_inst, *, n_expected_cols=None):
    struct_dir = tmp_path / "struct"
    comp_dir = tmp_path / "comp"
    raw_dir = tmp_path / "raw"
    _write(comp_dir / "s_T0_cp_masks.tif", comp)
    _write(struct_dir / "s_C1_T0_nellie_masks.tif", struct_inst)
    _write(raw_dir / "s_C1_T0.tif", np.ones(comp.shape, np.uint16))
    df = measure_structure_for_scene(
        "S0",
        struct_dir,
        {"nuc": comp_dir},
        {"nuc": "*_cp_masks*.tif"},
        raw_dir,
        measure_intensity=False,
    ).compartments
    col = "struct_nellie_C1_n_objects_nuc"
    return dict(zip(df["object_id"], df[col], strict=True))


def test_instance_assigned_to_majority_overlap_compartment(tmp_path):
    """Test that a straddling instance is owned by the compartment it overlaps most."""
    comp = np.zeros((1, 2, 10), np.uint16)
    comp[:, :, :5] = 1
    comp[:, :, 5:] = 2

    struct_inst = np.zeros((1, 2, 10), np.uint16)
    # instance 1: 1 voxel in object 1, 3 voxels in object 2 -> owned by 2
    struct_inst[0, 0, 4] = 1
    struct_inst[0, 0, 5:8] = 1
    # instance 2: entirely inside object 1
    struct_inst[0, 1, 0:2] = 2

    owners = _instance_ownership(tmp_path, comp, struct_inst)
    assert owners == {1: 1, 2: 1}


def test_instance_ownership_ties_break_to_lowest_compartment_label(tmp_path):
    """Test that an exactly-tied instance goes to the lower compartment id."""
    comp = np.zeros((1, 2, 10), np.uint16)
    comp[:, :, :5] = 3
    comp[:, :, 5:] = 7

    struct_inst = np.zeros((1, 2, 10), np.uint16)
    struct_inst[0, 0, 3:5] = 1  # 2 voxels in object 3
    struct_inst[0, 0, 5:7] = 1  # 2 voxels in object 7

    owners = _instance_ownership(tmp_path, comp, struct_inst)
    assert owners == {3: 1, 7: 0}


def test_instance_touching_no_compartment_is_unowned(tmp_path):
    """Test that an instance sitting entirely in background is counted nowhere."""
    comp = np.zeros((1, 2, 10), np.uint16)
    comp[:, 0, :3] = 1

    struct_inst = np.zeros((1, 2, 10), np.uint16)
    struct_inst[0, 1, 6:9] = 1  # background only
    struct_inst[0, 0, 0:2] = 2  # inside object 1

    owners = _instance_ownership(tmp_path, comp, struct_inst)
    assert owners == {1: 1}


def test_many_instances_and_compartments_do_not_allocate_dense_matrix(tmp_path):
    """Test ownership over many disjoint instances/compartments (sparse path).

    A dense (n_inst x n_comp) int64 contingency would be allocated here; the
    sparse tally must produce the same one-instance-per-object answer.
    """
    n = 200
    comp = np.zeros((1, 1, n), np.uint16)
    struct_inst = np.zeros((1, 1, n), np.uint16)
    for i in range(n):
        comp[0, 0, i] = i + 1
        struct_inst[0, 0, i] = i + 1

    owners = _instance_ownership(tmp_path, comp, struct_inst)
    assert owners == {i + 1: 1 for i in range(n)}


def test_instance_volume_stats_use_full_instance_volume(tmp_path):
    """Test that per-object volume stats are keyed to the winning instance."""
    comp = np.zeros((1, 2, 10), np.uint16)
    comp[:, :, :5] = 1

    struct_inst = np.zeros((1, 2, 10), np.uint16)
    struct_inst[0, 0, 0:4] = 1  # 4 voxels
    struct_inst[0, 1, 0:2] = 2  # 2 voxels

    struct_dir = tmp_path / "struct"
    comp_dir = tmp_path / "comp"
    raw_dir = tmp_path / "raw"
    _write(comp_dir / "s_T0_cp_masks.tif", comp)
    _write(struct_dir / "s_C1_T0_nellie_masks.tif", struct_inst)
    _write(raw_dir / "s_C1_T0.tif", np.ones(comp.shape, np.uint16))

    df = measure_structure_for_scene(
        "S0",
        struct_dir,
        {"nuc": comp_dir},
        {"nuc": "*_cp_masks*.tif"},
        raw_dir,
        voxel_xy_um=1.0,
        voxel_z_um=1.0,
        measure_intensity=False,
    ).compartments
    row = df[df["object_id"] == 1].iloc[0]
    assert row["struct_nellie_C1_n_objects_nuc"] == 2
    assert row["struct_nellie_C1_obj_vol_mean_um3_nuc"] == pytest.approx(3.0)
    assert row["struct_nellie_C1_obj_vol_median_um3_nuc"] == pytest.approx(3.0)


def test_no_structure_masks_returns_empty_frame(tmp_path):
    """Test that a scene with no structure masks yields an empty frame."""
    out = measure_structure_for_scene("S0", tmp_path / "nope", {}, {}, tmp_path).compartments
    assert isinstance(out, pd.DataFrame)
    assert out.empty


def _structure_scene(tmp_path, n_tps, id_offset=0):
    rng = np.random.default_rng(1)
    for d in ("nuc", "raw"):
        (tmp_path / d).mkdir(exist_ok=True)
    for t in range(n_tps):
        comp = np.zeros((8, 96, 96), dtype=np.int64)
        for k in range(12):
            y, x = rng.integers(0, 88, 2)
            comp[1:7, y : y + 8, x : x + 8] = id_offset + 1 + k
        _write(tmp_path / "nuc" / f"S0_T{t:04d}_cp_masks.tif", comp.astype(np.uint64))
        struct = (rng.random(comp.shape) < 0.2).astype(np.uint8)
        _write(tmp_path / "nuc" / f"S0_C1_T{t:04d}_megaseg_masks.tif", struct)
        _write(tmp_path / "raw" / f"S0_C1_T{t:04d}.tif", rng.integers(0, 4000, comp.shape).astype(np.uint16))


def _measure(tmp_path, **kwargs):
    return measure_structure_for_scene(
        "S0",
        tmp_path / "nuc",
        {"nuclei": tmp_path / "nuc"},
        {"nuclei": "*_cp_masks*.tif"},
        tmp_path / "raw",
        voxel_xy_um=0.2,
        voxel_z_um=0.5,
        **kwargs,
    ).compartments


@pytest.mark.unit
def test_compartment_cache_holds_one_timepoint_not_the_whole_scene(tmp_path):
    """Test that peak memory does not grow with the number of timepoints in the scene."""
    import tracemalloc

    peaks = {}
    for n_tps in (2, 8):
        scene = tmp_path / f"tps{n_tps}"
        scene.mkdir()
        _structure_scene(scene, n_tps)
        # Instances off: their per-object tables are output and grow with the timepoints by design.
        _measure(scene, measure_instances=False)  # warm up: first-call imports and caches are not under test
        tracemalloc.start()
        df = _measure(scene, measure_instances=False)
        peaks[n_tps] = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        assert sorted(df["timepoint"].unique().tolist()) == list(range(n_tps))
    assert peaks[8] < 1.3 * peaks[2], f"peak grew {peaks[8] / peaks[2]:.1f}x from 2 to 8 timepoints"


@pytest.mark.unit
def test_track_ids_near_2_40_do_not_size_the_bincounts(tmp_path):
    """Test that bincounts are sized by the object count: ids near 2**40 measure like small ids."""
    small = tmp_path / "small"
    big = tmp_path / "big"
    for scene, offset in ((small, 0), (big, 2**40)):
        scene.mkdir()
        _structure_scene(scene, 2, id_offset=offset)
    a, b = _measure(small), _measure(big)
    assert (b["object_id"] - 2**40).tolist() == a["object_id"].tolist()
    pd.testing.assert_frame_equal(a.drop(columns="object_id"), b.drop(columns="object_id"))
