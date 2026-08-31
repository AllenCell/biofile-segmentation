"""Unit tests for the figure-building scripts.

These scripts turn eval output into the manuscript figures, and every bug found
in them so far produced a *plausible-looking* plot rather than an error: raw
curves silently absent, a stale CSV read as current, two conditions compared on
different stacks. The logic below is therefore tested directly, separately from
the drawing.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, _ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pc = _load("plot_eval_comparison")
pd_ = _load("plot_depth_diagnostics")


# --------------------------------------------------------------------------- #
# plot_eval_comparison
# --------------------------------------------------------------------------- #


@pytest.mark.unit
def test_read_ap_keeps_only_volume_rows_and_sorts(tmp_path):
    """Test that slice-mode rows are excluded and thresholds come back ordered.

    Training writes a slice-mode eval_metrics.csv into every model directory;
    mixing those into a 3D figure would silently plot a different measurement.
    """
    p = tmp_path / "eval_metrics.csv"
    p.write_text("mode,iou_threshold,average_precision\nvolume,0.75,0.5\nslice,0.5,0.99\nvolume,0.5,0.8\n")
    xs, ys = pc.read_ap(p)
    assert xs == [0.5, 0.75]
    assert ys == [0.8, 0.5]


@pytest.mark.unit
def test_read_binned_returns_counts_and_skips_unparseable_rows(tmp_path):
    """Test that n is carried through and blank values do not become zeros."""
    p = tmp_path / "accuracy_vs_cnr.csv"
    p.write_text("bin_center,n,accuracy,mean_iou\n1.0,50,0.9,0.7\n2.0,30,,0.6\n3.0,40,0.8,0.5\n")
    xs, ys, ns = pc.read_binned(p, "accuracy")
    assert xs == [1.0, 3.0], "the row with a blank accuracy must be dropped, not read as 0"
    assert ys == [0.9, 0.8]
    assert ns == [50, 40]


@pytest.mark.unit
def test_discover_maps_condition_and_model_directories(tmp_path):
    """Test that (condition, model) pairs are found from the directory layout."""
    for cond in ("raw", "preprocessed"):
        for model in ("cpsam", "cpdino"):
            (tmp_path / cond / f"model_{model}").mkdir(parents=True)
    (tmp_path / "raw" / "not_a_model").mkdir()

    found = pc.discover(tmp_path)
    assert set(found) == {("raw", "cpsam"), ("raw", "cpdino"), ("preprocessed", "cpsam"), ("preprocessed", "cpdino")}


@pytest.mark.unit
@pytest.mark.parametrize(
    ("z_um_value", "expected"),
    [("42.5", "um"), ("", "slices")],
)
def test_zcentroid_unit_follows_the_data(tmp_path, z_um_value, expected):
    """Test that the depth axis unit is read from the data, never assumed.

    per_object_eval leaves z_centroid_um empty when the voxel size could not be
    resolved and the binning falls back to slice index. Labelling those slice
    numbers as micrometres put points past 200 um on a 152.5 um stack.
    """
    (tmp_path / "volumetric_object_eval.csv").write_text(
        f"volume,gt_label,best_iou,matched,z_centroid,z_centroid_um\nv,1,0.8,True,85,{z_um_value}\n"
    )
    assert pc.zcentroid_unit(tmp_path) == expected


@pytest.mark.unit
def test_score_and_iou_axes_are_fixed_ranges():
    """Test the fixed axis ranges that make panels comparable to each other."""
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    ax.plot([0.6, 0.9], [0.82, 0.86])  # data that would autoscale to a narrow band
    pc._score_axis(ax)
    pc._iou_axis(ax)

    assert ax.get_ylim() == (0.0, 1.0)
    assert ax.get_xlim() == (0.5, 1.0)
    assert [round(t, 2) for t in ax.get_yticks()] == [round(i / 10, 2) for i in range(11)]
    plt.close(fig)


@pytest.mark.unit
def test_legend_groups_conditions_and_keeps_raw_dashed():
    """Test that raw entries render dashed and line up with their preprocessed pair."""
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    for model in ("cpdino", "cpsam"):
        for cond in ("preprocessed", "raw"):
            ax.plot([0, 1], [0, 1], color="C0", linestyle=pc._STYLE[cond], label=f"{model} ({cond})")
    pc._ordered_legend(ax)

    legend = ax.get_legend()
    labels = [t.get_text() for t in legend.get_texts()]
    styles = [h.get_linestyle() for h in legend.legend_handles]
    assert labels == ["cpdino (preprocessed)", "cpsam (preprocessed)", "cpdino (raw)", "cpsam (raw)"]
    assert styles == ["-", "-", "--", "--"], "raw handles must be dashed, matching the curves"
    plt.close(fig)


# --------------------------------------------------------------------------- #
# plot_depth_diagnostics
# --------------------------------------------------------------------------- #


@pytest.mark.unit
def test_parse_arm_splits_windows_paths_on_the_pipe(tmp_path):
    """Test that a drive letter's colon does not split the spec.

    Partitioning on ":" made the eval root "F", so no masks were found and the
    run drew empty figures instead of failing.
    """
    ev, pr = tmp_path / "eval", tmp_path / "project"
    ev.mkdir()
    pr.mkdir()

    assert pd_.parse_arm(f"high={ev}|{pr}") == ("high", str(ev), str(pr))
    if os.name == "posix":
        # On Windows tmp_path is "C:\\..." and the ':' form is precisely what the
        # pipe separator exists to replace, so it cannot parse there.
        assert pd_.parse_arm(f"high={ev}:{pr}") == ("high", str(ev), str(pr)), "POSIX ':' still works"


@pytest.mark.unit
def test_parse_arm_rejects_a_root_that_is_not_a_directory(tmp_path):
    """Test that a mis-split or mistyped root fails loudly."""
    with pytest.raises(SystemExit, match="eval root"):
        pd_.parse_arm(f"high=F|{tmp_path}")


@pytest.mark.unit
def test_shared_stacks_is_the_intersection_across_conditions_and_models(tmp_path):
    """Test that only stacks present everywhere are used.

    An in-progress run finishes different numbers of stacks per condition. Taking
    each condition's own first N compared raw on one set of positions against
    preprocessed on another, and broke per-object pairing between them.
    """
    for cond, stems in (("raw", ("a", "b", "c")), ("preprocessed", ("a", "b"))):
        for model in ("cpsam", "cpdino"):
            d = tmp_path / cond / f"model_{model}" / "eval_masks"
            d.mkdir(parents=True)
            for s in stems:
                (d / f"{s}_C0_T0001_cp_masks.tif").touch()

    assert pd_.shared_stacks(tmp_path, ["cpsam", "cpdino"], max_stacks=0) == ["a", "b"]
    assert pd_.shared_stacks(tmp_path, ["cpsam", "cpdino"], max_stacks=1) == ["a"]


@pytest.mark.unit
def test_normalise_per_stack_divides_by_that_stacks_own_shallow_cells():
    """Test the per-position normalisation.

    Raw and preprocessed intensities live on different scales and brightness
    varies between positions, so absolute curves cannot be compared. Each object
    is divided by the median of its OWN stack's shallow cells.
    """
    rows = [
        {"stack": "A", "z_um": 5.0, "v": 100.0},
        {"stack": "A", "z_um": 50.0, "v": 50.0},
        {"stack": "B", "z_um": 5.0, "v": 10.0},  # a much dimmer position
        {"stack": "B", "z_um": 50.0, "v": 5.0},
    ]
    pd_.normalise_per_stack(rows, "v", "rel", z_ref_um=15.0)

    assert [r["rel"] for r in rows] == [1.0, 0.5, 1.0, 0.5], "both positions must normalise to their own reference"


@pytest.mark.unit
def test_normalise_per_stack_drops_objects_with_no_shallow_reference():
    """Test that a stack with no shallow cells yields None, not a bogus scale."""
    rows = [{"stack": "A", "z_um": 80.0, "v": 42.0}]
    pd_.normalise_per_stack(rows, "v", "rel", z_ref_um=15.0)

    assert rows[0]["rel"] is None


@pytest.mark.unit
def test_binned_drops_sparse_bins():
    """Test the min_n gate that keeps n=1 bins out of the curves.

    Bins of one or two objects produced the dips at high CNR that looked like a
    real effect and were not.
    """
    rows = [{"z_um": 1.0, "v": 0.9} for _ in range(40)]
    rows += [{"z_um": 90.0, "v": 0.1} for _ in range(3)]

    xs, ys, ns = pd_.binned(rows, "v", n_bins=2, min_n=30)
    assert len(xs) == 1, "the 3-object bin must be dropped"
    assert ns == [40]
    assert ys == [0.9]


@pytest.mark.unit
def test_object_loss_is_paired_on_the_same_ground_truth_cells():
    """Test that detection loss compares both conditions on identical objects.

    Differencing two independent detection rates would let a bin's raw and
    preprocessed populations diverge; pairing on (stack, gt_label) cannot.
    """
    # 10 shallow objects both find; 10 deep ones only preprocessed finds.
    raw = [{"stack": "A", "gt_label": i, "z_um": 5.0, "pred_volume": 100} for i in range(40)]
    pre = [{"stack": "A", "gt_label": i, "z_um": 5.0, "pred_volume": 100} for i in range(40)]
    raw += [{"stack": "A", "gt_label": 100 + i, "z_um": 90.0, "pred_volume": None} for i in range(40)]
    pre += [{"stack": "A", "gt_label": 100 + i, "z_um": 90.0, "pred_volume": 100} for i in range(40)]

    _, ys, ns = pd_.object_loss_by_depth(raw, pre, n_bins=2, min_n=30)
    assert ys[0] == 0.0, "shallow: raw finds everything preprocessed does"
    assert ys[-1] == 100.0, "deep: raw finds none of them"
    assert ns == [40, 40]


@pytest.mark.unit
def test_object_loss_ignores_cells_preprocessed_itself_missed():
    """Test that the denominator is preprocessed-detected objects only.

    A cell neither condition found says nothing about raw, and counting it would
    dilute the measured loss.
    """
    raw = [{"stack": "A", "gt_label": i, "z_um": 5.0, "pred_volume": None} for i in range(40)]
    pre = [{"stack": "A", "gt_label": i, "z_um": 5.0, "pred_volume": None} for i in range(40)]

    xs, ys, ns = pd_.object_loss_by_depth(raw, pre, n_bins=1, min_n=1)
    assert xs == [] and ys == [] and ns == [], "no preprocessed detections means no loss to report"


@pytest.mark.unit
def test_object_stats_matches_by_iou_and_subtracts_the_camera_offset():
    """Test per-object volume, depth, intensity and the raw pedestal subtraction.

    The offset does not attenuate with depth, so leaving it in flattened the raw
    intensity curve and made raw look like it preserved signal better than the
    corrected data.
    """
    np = pytest.importorskip("numpy")

    gt = np.zeros((4, 6, 6), dtype=np.int32)
    gt[1:3, 1:4, 1:4] = 1  # 18 voxels, z-centroid 1.5
    pred = np.zeros_like(gt)
    pred[1:3, 1:4, 1:4] = 7  # perfect overlap under a different label
    image = np.full(gt.shape, 350.0, dtype=np.float32)

    rows = pd_.object_stats(gt, pred, image, voxel_z_um=0.5, stack="S0", offset=100.0)
    assert len(rows) == 1
    r = rows[0]
    assert r["gt_volume"] == 18
    assert r["pred_volume"] == 18, "a perfectly overlapping prediction must count as matched"
    assert r["z_um"] == pytest.approx(0.75)
    assert r["intensity"] == pytest.approx(250.0), "the camera offset must be removed"


@pytest.mark.unit
def test_object_stats_leaves_pred_volume_none_when_iou_is_below_half():
    """Test that a barely-overlapping prediction is not treated as a match."""
    np = pytest.importorskip("numpy")

    gt = np.zeros((2, 8, 8), dtype=np.int32)
    gt[0, 0:6, 0:6] = 1  # 36 voxels
    pred = np.zeros_like(gt)
    pred[0, 5:8, 5:8] = 2  # overlaps in a single voxel

    rows = pd_.object_stats(gt, pred, np.ones(gt.shape, dtype=np.float32), voxel_z_um=1.0)
    assert rows[0]["pred_volume"] is None


@pytest.mark.unit
def test_collect_parallel_and_serial_agree(tmp_path, monkeypatch):
    """Test that parallel collection returns exactly what the serial path returns.

    Reading the volumes is the whole cost of these figures, so stacks are read
    in worker processes; the split must not change a single row.
    """
    np = pytest.importorskip("numpy")
    tifffile = pytest.importorskip("tifffile")

    project = tmp_path / "proj"
    evroot = tmp_path / "ev"
    stems = ["s0", "s1", "s2"]
    for i, stem in enumerate(stems):
        gt = np.zeros((4, 8, 8), dtype=np.int32)
        gt[1:3, 1:4, 1:4] = 1
        img = np.full(gt.shape, 200.0 + i, dtype=np.float32)
        for sub in (pd_._GT_DIR, pd_._CONDITION_DIR["raw"]):
            (project / sub / stem).mkdir(parents=True)
        tifffile.imwrite(project / pd_._GT_DIR / stem / f"{stem}_C0_T0001_cp_masks.tif", gt)
        tifffile.imwrite(project / pd_._CONDITION_DIR["raw"] / stem / f"{stem}_C0_T0001.tif", img)
        d = evroot / "raw" / "model_cpsam" / "eval_masks"
        d.mkdir(parents=True, exist_ok=True)
        tifffile.imwrite(d / f"{stem}_C0_T0001_cp_masks.tif", gt)

    kw = {"voxel_z_um": 0.5, "offset": 100.0}
    serial = pd_.collect(evroot, project, ["cpsam"], "raw", stems, jobs=1, **kw)
    parallel = pd_.collect(evroot, project, ["cpsam"], "raw", stems, jobs=3, **kw)

    def key(rows):
        return sorted((r["stack"], r["gt_label"], r["z_um"], r["intensity"]) for r in rows)

    assert len(serial) == 3
    assert key(parallel) == key(serial)


@pytest.mark.unit
def test_read_objects_skips_rows_without_cnr_or_depth(tmp_path):
    """Test that objects lacking intrinsic CNR or a depth are dropped, not zeroed."""
    (tmp_path / "volumetric_object_eval.csv").write_text(
        "volume,gt_label,best_iou,matched,z_centroid,z_centroid_um,cnr,intrinsic_cnr\n"
        "v,1,0.8,True,10,20.0,3.0,2.5\n"
        "v,2,0.4,False,10,,3.0,2.5\n"          # no depth
        "v,3,0.9,True,10,30.0,3.0,\n"          # no intrinsic CNR
    )
    rows = pc.read_objects(tmp_path)
    assert rows == [(2.5, 20.0, 0.8, True)]


@pytest.mark.unit
def test_cnr_curve_averages_matched_flags_and_drops_sparse_bins():
    """Test that accuracy is the mean of the matched flags, and thin bins are dropped.

    Accuracy is a RATE: it must be averaged over objects. Sparse bins are the
    ones that produced the spurious wiggles at high CNR.
    """
    rows = [(1.2, 10.0, 0.8, True) for _ in range(30)]
    rows += [(1.2, 10.0, 0.1, False) for _ in range(10)]
    rows += [(9.9, 10.0, 0.9, True) for _ in range(3)]          # too few to report

    xs, ys, ns = pc.cnr_curve(rows, "accuracy", bin_width=0.5, min_n=30)
    assert xs == [1.25]
    assert ys == [30 / 40]
    assert ns == [40]


@pytest.mark.unit
def test_cnr_curve_bins_are_fixed_width_so_arms_share_an_axis():
    """Test that bin centres come from the width alone, not from each arm's range.

    Range-derived bins put the two laser powers on different x positions, which
    is what made the combined figure impossible to read across arms.
    """
    rows = [(0.1, 5.0, 0.5, True)] * 30 + [(4.9, 5.0, 0.5, True)] * 30
    xs, _, _ = pc.cnr_curve(rows, "accuracy", bin_width=0.5, min_n=30)
    assert xs == [0.25, 4.75]


@pytest.mark.unit
def test_cnr_curve_bins_negative_values_downward():
    """Test floor rather than truncation for objects dimmer than their background.

    int() truncates toward zero, so a CNR of -0.3 would land in the 0.0-0.5 bin
    with the positive values instead of below it.
    """
    rows = [(-0.3, 5.0, 0.4, False)] * 30 + [(0.3, 5.0, 0.9, True)] * 30
    xs, ys, _ = pc.cnr_curve(rows, "accuracy", bin_width=0.5, min_n=30)
    assert xs == [-0.25, 0.25]
    assert ys == [0.0, 1.0]


@pytest.mark.unit
def test_read_binned_skips_rows_with_a_missing_column(tmp_path):
    """Test that a truncated row is skipped rather than raising.

    csv leaves absent columns as None, and float(None) raises TypeError, not
    ValueError -- so a single short row aborted the whole figure.
    """
    p = tmp_path / "accuracy_vs_cnr.csv"
    p.write_text("bin_center,n,accuracy,mean_iou\n1.0,50,0.9,0.7\n2.0\n3.0,40,0.8,0.5\n")
    xs, ys, ns = pc.read_binned(p, "accuracy")
    assert xs == [1.0, 3.0]
    assert ns == [50, 40]


@pytest.mark.unit
def test_estimate_background_reads_the_pedestal_from_non_object_voxels():
    """Test that the pedestal is measured, not assumed.

    Raw frames here sit on 103 counts while the deepest objects carry only ~7
    counts of signal above it, so a hardcoded 100 leaves a floor worth ~43% of
    the remaining signal -- and the floor does not attenuate, so it props the raw
    curve up at exactly the depths the figure is about.
    """
    np = pytest.importorskip("numpy")

    gt = np.zeros((6, 20, 20), dtype=np.int32)
    gt[2:4, 5:10, 5:10] = 1
    image = np.full(gt.shape, 103.0, dtype=np.float32)
    image[gt > 0] = 900.0

    assert pd_.estimate_background(gt, image) == pytest.approx(103.0)


@pytest.mark.unit
def test_estimate_background_is_zero_for_a_background_subtracted_image():
    """Test that a preprocessed frame contributes no offset, via the same code path."""
    np = pytest.importorskip("numpy")

    gt = np.zeros((6, 20, 20), dtype=np.int32)
    gt[2:4, 5:10, 5:10] = 1
    image = np.zeros(gt.shape, dtype=np.float32)
    image[gt > 0] = 9784.0

    assert pd_.estimate_background(gt, image) == pytest.approx(0.0)


# --------------------------------------------------------------------------- #
# plot_radial_attenuation
# --------------------------------------------------------------------------- #

pr = _load("plot_radial_attenuation")


@pytest.mark.unit
def test_cluster_acini_separates_two_spheroids_in_one_field():
    """Test that centroids chain into acini and distinct spheroids stay apart.

    Radius measured from the centroid of ALL objects is only meaningful with one
    spheroid per field. These fields hold two, so that centroid sits between them
    and the radial measurement is meaningless.
    """
    ys = [0, 30, 60, 0, 30] + [1000, 1030, 1060]
    xs = [0, 0, 0, 30, 30] + [0, 0, 30]

    groups = pr.cluster_acini(ys, xs, link_px=120.0)

    assert len(groups) == 2
    assert sorted(len(g) for g in groups) == [3, 5]


@pytest.mark.unit
def test_cluster_acini_chains_through_intermediate_cells():
    """Test single linkage: cells far apart still join if a chain connects them."""
    ys = [0, 100, 200, 300]
    xs = [0, 0, 0, 0]

    assert len(pr.cluster_acini(ys, xs, link_px=120.0)) == 1
    assert len(pr.cluster_acini(ys, xs, link_px=50.0)) == 4


@pytest.mark.unit
def test_normalise_within_acinus_uses_each_acinus_own_inner_cells():
    """Test that acini of different brightness are made comparable.

    Absolute intensities cannot be pooled across acini, which differ in
    brightness and in how deep they sit.
    """
    rows = [
        {"acinus": "A", "r_frac": 0.05, "z_um": 30.0, "intensity": 100.0},
        {"acinus": "A", "r_frac": 0.90, "z_um": 30.0, "intensity": 50.0},
        {"acinus": "B", "r_frac": 0.05, "z_um": 30.0, "intensity": 10.0},  # much dimmer acinus
        {"acinus": "B", "r_frac": 0.90, "z_um": 30.0, "intensity": 5.0},
    ]

    out = pr.normalise_within_acinus(rows, bands=[20.0, 50.0], n_r_bins=5)

    assert sorted(r["rel"] for r in out) == [0.5, 0.5, 1.0, 1.0]


@pytest.mark.unit
def test_normalise_within_acinus_drops_a_band_with_no_inner_reference():
    """Test that an acinus with no cells near the lumen axis is dropped, not scaled arbitrarily."""
    rows = [{"acinus": "A", "r_frac": 0.8, "z_um": 30.0, "intensity": 42.0}]

    assert pr.normalise_within_acinus(rows, bands=[20.0, 50.0], n_r_bins=5) == []


@pytest.mark.unit
def test_radial_curve_drops_sparse_bins():
    """Test the min_n gate, so a two-object rim bin is not drawn as a datapoint."""
    rows = [{"r_frac": 0.1, "rel": 1.0, "band": 0} for _ in range(40)]
    rows += [{"r_frac": 0.9, "rel": 0.5, "band": 0} for _ in range(3)]

    xs, ys, ns = pr.radial_curve(rows, n_r_bins=5, min_n=30)

    assert xs == [0.1]
    assert ns == [40]


# --------------------------------------------------------------------------- #
# plot_intensity_histograms
# --------------------------------------------------------------------------- #

ph = _load("plot_intensity_histograms")


@pytest.mark.unit
def test_slab_values_summarises_each_cell_by_its_membrane_not_its_interior():
    """Test that a cell's value comes from its bright rim, not its signal-free inside.

    CAAX labels the membrane, so most voxels inside a cell mask carry no signal.
    Averaging over the mask returns cytoplasm; a high percentile returns the
    membrane, which is the quantity of interest.
    """
    np = pytest.importorskip("numpy")

    gt = np.zeros((200, 10, 10), dtype=np.int32)
    image = np.zeros(gt.shape, dtype=np.float32)
    # shallow cell: interior 0, rim 500
    gt[10:14, 2:8, 2:8] = 1
    image[10:14, 2:8, 2:8] = 0.0
    image[10:14, 2, 2:8] = 500.0
    # deep cell (~95 um): same shape, rim 50
    gt[186:190, 2:8, 2:8] = 2
    image[186:190, 2:8, 2:8] = 0.0
    image[186:190, 2, 2:8] = 50.0

    out = ph.slab_values(gt, image, voxel_z_um=0.5, bands=[0.0, 40.0, 80.0, 120.0], stride=3, percentile=99.0)

    assert set(out) == {0, 2}, "each cell is binned by its own mean depth"
    # slab -> (labels, values); labels travel alongside so a class trellis can
    # partition the objects without re-reading the volume.
    assert float(out[0][1][0]) > 100.0, "the shallow cell must report its membrane, not its empty interior"
    assert float(out[2][1][0]) < 100.0
    assert out[0][0].tolist() == [1] and out[2][0].tolist() == [2]


@pytest.mark.unit
def test_slab_values_bins_each_cell_by_its_own_mean_depth():
    """Test that binning uses the object's depth, so one cell cannot span two slabs."""
    np = pytest.importorskip("numpy")

    gt = np.zeros((200, 6, 6), dtype=np.int32)
    gt[100:104, 1:5, 1:5] = 1          # ~50 um -> middle slab only
    image = np.full(gt.shape, 300.0, dtype=np.float32)

    out = ph.slab_values(gt, image, voxel_z_um=0.5, bands=[0.0, 40.0, 80.0, 120.0], stride=3)

    assert list(out) == [1]


@pytest.mark.unit
def test_normalise_by_bottom_slab_makes_stacks_of_different_brightness_comparable():
    """Test per-stack normalisation to its OWN bottom slab.

    Stacks differ severalfold in brightness; pooling counts directly would
    describe that spread rather than the depth dependence.
    """
    np = pytest.importorskip("numpy")

    bright = {0: (np.array([1, 2]), np.array([100.0, 100.0])), 1: (np.array([3]), np.array([50.0]))}
    dim = {0: (np.array([1, 2]), np.array([10.0, 10.0])), 1: (np.array([3]), np.array([5.0]))}

    pooled, refs = ph.normalise_by_bottom_slab([bright, dim])

    assert sorted(pooled[0]) == [1.0, 1.0, 1.0, 1.0]
    assert sorted(pooled[1]) == [0.5, 0.5]
    assert sorted(refs) == [10.0, 100.0]


@pytest.mark.unit
def test_normalise_by_bottom_slab_drops_a_stack_with_no_bottom_slab():
    """Test that a stack lacking a reference is dropped, not scaled arbitrarily."""
    np = pytest.importorskip("numpy")

    pooled, refs = ph.normalise_by_bottom_slab([{1: (np.array([9]), np.array([42.0]))}])

    assert pooled == {} and refs == []


@pytest.mark.unit
def test_slab_stats_reports_signal_free_cells_apart_from_the_signal():
    """Test that cells with no signal are counted, not averaged in.

    A cell whose percentile is still zero recorded no membrane anywhere; it is a
    cell lost to attenuation, and averaging it in would understate the signal of
    the cells that survived.
    """
    np = pytest.importorskip("numpy")

    vals = np.concatenate([np.zeros(300), np.full(700, 2.0)])
    edges = np.linspace(0, 4, 41)

    st = ph.slab_stats(vals, edges)

    assert st["zero_frac"] == pytest.approx(0.3)
    assert st["mean"] == pytest.approx(2.0), "signal-free cells must not drag the mean"
    assert st["median"] == pytest.approx(2.0)
    assert st["mode"] == pytest.approx(2.05, abs=0.1)
    assert st["n"] == 1000, "n still counts every cell in the slab"


@pytest.mark.unit
def test_slab_stats_returns_nan_when_no_cell_in_the_slab_has_signal():
    """Test that a slab with no measurable signal reports NaN rather than a fabricated value."""
    np = pytest.importorskip("numpy")

    st = ph.slab_stats(np.zeros(500), np.linspace(0, 4, 41))

    assert st["zero_frac"] == 1.0
    assert st["mean"] != st["mean"]  # NaN


@pytest.mark.unit
@pytest.mark.parametrize(
    ("stem", "expected"),
    [("3500008161_20251118_Nikon1_3.15_40.6_S12", "12"), ("plate_S0", "0"), ("no_scene_token", "")],
)
def test_scene_number_extracts_the_join_key_for_class_labels(stem, expected):
    """Test the scene token that joins class predictions to these measurements.

    Predictions are keyed by scene number plus a scene-LOCAL object id, so
    without the scene the ids collide across positions.
    """
    assert ph.scene_number(stem) == expected


@pytest.mark.unit
def test_filter_by_class_keeps_only_the_requested_class():
    """Test class stratification.

    An H2B nucleus doubles its DNA through S phase, so pooling cell-cycle phases
    compares a depth effect against a cell-cycle effect. Objects with no label
    are excluded rather than silently counted as the requested class.
    """
    np = pytest.importorskip("numpy")

    slabs = {0: (np.array([1, 2, 3]), np.array([10.0, 20.0, 30.0]))}
    lut = {("7", 1): "interphase", ("7", 2): "mitotic"}  # object 3 unlabelled

    out = ph.filter_by_class(slabs, "plate_S7", lut, "interphase")

    assert out[0][0].tolist() == [1]
    assert out[0][1].tolist() == [10.0]
    assert ph.filter_by_class(slabs, "plate_S7", lut, "mitotic")[0][1].tolist() == [20.0]
    assert ph.filter_by_class(slabs, "plate_S7", lut, "telophase") == {}, "no matches means no panel, not all cells"


@pytest.mark.unit
def test_filter_by_class_will_not_match_across_scenes():
    """Test that scene-local object ids cannot leak between positions."""
    np = pytest.importorskip("numpy")

    slabs = {0: (np.array([1]), np.array([10.0]))}
    lut = {("7", 1): "interphase"}

    assert ph.filter_by_class(slabs, "plate_S8", lut, "interphase") == {}


# --------------------------------------------------------------------------- #
# classifier_ablation
# --------------------------------------------------------------------------- #

ca = _load("classifier_ablation")


@pytest.mark.unit
def test_per_class_metrics_reports_recall_and_fn_rate_per_class():
    """Test the metric that matters for a rare class.

    A missed mitotic figure is the failure of interest, and it is invisible in
    overall accuracy when interphase dominates.
    """
    y_true = ["interphase"] * 8 + ["mitotic"] * 4
    y_pred = ["interphase"] * 8 + ["interphase", "mitotic", "mitotic", "interphase"]

    m = ca.per_class_metrics(y_true, y_pred, ["interphase", "mitotic"])

    assert m["mitotic"]["support"] == 4
    assert m["mitotic"]["recall"] == pytest.approx(0.5)
    assert m["mitotic"]["fn_rate"] == pytest.approx(0.5)
    assert m["interphase"]["recall"] == pytest.approx(1.0)
    assert m["interphase"]["precision"] == pytest.approx(8 / 10)


@pytest.mark.unit
def test_per_class_metrics_returns_none_for_a_class_with_no_support():
    """Test that an absent class yields None, not a fabricated zero."""
    m = ca.per_class_metrics(["a", "a"], ["a", "a"], ["a", "b"])

    assert m["b"]["support"] == 0
    assert m["b"]["recall"] is None and m["b"]["fn_rate"] is None


@pytest.mark.unit
def test_balanced_accuracy_is_not_carried_by_the_dominant_class():
    """Test that a classifier which never predicts the rare class is penalised.

    Plain accuracy here is 95%; balanced accuracy is 50%, which is the honest
    description of a model that never finds a mitotic cell.
    """
    y_true = ["interphase"] * 95 + ["mitotic"] * 5
    y_pred = ["interphase"] * 100

    assert ca.balanced_accuracy(y_true, y_pred, ["interphase", "mitotic"]) == pytest.approx(0.5)


@pytest.mark.unit
def test_split_by_stack_keeps_every_object_of_a_stack_on_one_side():
    """Test that the split is by stack, never by object.

    Cells in one acinus are spatially correlated and share illumination history,
    so an object-level split puts neighbours on both sides and inflates every
    variant equally -- concealing the difference being measured.
    """
    stacks = ["S0"] * 10 + ["S1"] * 10 + ["S2"] * 10 + ["S3"] * 10

    train, test = ca.split_by_stack(stacks, test_fraction=0.25, seed=0)

    assert set(train).isdisjoint(test)
    assert sorted(train + test) == ["S0", "S1", "S2", "S3"]
    assert len(test) == 1
    assert ca.split_by_stack(stacks, 0.25, seed=0) == (train, test), "split must be deterministic"


@pytest.mark.unit
@pytest.mark.parametrize(("z", "expected"), [(0.0, 0), (39.9, 0), (40.0, 1), (119.0, 2), (200.0, None)])
def test_depth_slab_assignment(z, expected):
    """Test slab edges are half-open, so no object lands in two slabs."""
    assert ca.depth_slab(z, [0.0, 40.0, 80.0, 120.0]) == expected


@pytest.mark.unit
def test_mcnemar_uses_only_the_discordant_pairs():
    """Test the paired comparison of two models on the SAME objects.

    Cases where both models agree carry no information about which is better;
    only the discordant pairs do. An unpaired test discards that structure and
    loses power exactly where a rare class needs it.
    """
    y_true = ["a"] * 10
    # Both right on 6. A alone right on 4, B alone right on 0.
    pred_a = ["a"] * 10
    pred_b = ["a"] * 6 + ["b"] * 4

    out = ca.mcnemar(y_true, pred_a, pred_b)

    assert out["b"] == 4 and out["c"] == 0
    assert out["p_value"] == pytest.approx(2 * (1 / 2**4))


@pytest.mark.unit
def test_mcnemar_returns_one_when_the_models_never_disagree():
    """Test that identical predictions give no evidence of a difference."""
    out = ca.mcnemar(["a", "b"], ["a", "b"], ["a", "b"])

    assert out["b"] == 0 and out["c"] == 0 and out["p_value"] == 1.0


@pytest.mark.unit
def test_wilson_ci_stays_inside_the_unit_interval_at_the_boundary():
    """Test the interval for a rare class estimated from few objects.

    The normal approximation runs outside [0, 1] at perfect recall and reports a
    zero-width interval, which is exactly wrong when n is small.
    """
    lo, hi = ca.wilson_ci(5, 5)

    assert 0.0 <= lo < 1.0 and hi == pytest.approx(1.0)
    assert lo < 0.9, "5/5 must not be reported as near-certain"
    assert ca.wilson_ci(0, 0) == (None, None)


@pytest.mark.unit
def test_macro_f1_penalises_a_class_the_model_never_predicts():
    """Test that ignoring the rare class costs half the score, not nothing.

    Precision is undefined for a class that is never predicted. Skipping such a
    class would hand a free pass to exactly the failure macro F1 exists to
    catch, so it scores 0 and drags the mean down.
    """
    y_true = ["interphase"] * 95 + ["mitotic"] * 5
    y_pred = ["interphase"] * 100

    # interphase F1 = 2*1*0.95/1.95 = 0.974; mitotic F1 = 0. Mean = 0.487.
    assert ca.macro_f1(y_true, y_pred, ["interphase", "mitotic"]) == pytest.approx(0.487, abs=0.01)


@pytest.mark.unit
def test_macro_f1_skips_a_class_the_test_split_never_contained():
    """Test that an absent class is not counted as a failure of the model."""
    assert ca.macro_f1(["a", "a"], ["a", "a"], ["a", "b"]) == pytest.approx(1.0)


@pytest.mark.unit
def test_confusion_counts_every_true_predicted_pair():
    """Test the confusion counts behind the per-condition matrices."""
    cm = ca.confusion(["a", "a", "b"], ["a", "b", "b"], ["a", "b"])

    assert cm[("a", "a")] == 1 and cm[("a", "b")] == 1 and cm[("b", "b")] == 1


class _FakeTrainer:
    def __init__(self, names, importances=None):
        self.feature_names = list(names)
        self.feature_importances = importances


class _FakeBC:
    def __init__(self, names, importances=None):
        self.trainer = _FakeTrainer(names, importances)


@pytest.mark.unit
def test_assert_matched_feature_sets_accepts_identical_sets():
    """Test that the locked parameter passes when it is actually locked."""
    feats = ["area", "int_mean", "texture_1"]
    loaded = {"raw": _FakeBC(feats), "denoise": _FakeBC(feats)}

    assert ca.assert_matched_feature_sets(loaded) == feats


@pytest.mark.unit
def test_assert_matched_feature_sets_rejects_a_different_feature_count():
    """Test the check that keeps the ablation about input quality.

    A model fitted on more features scores differently for that reason as much
    as for the input it was trained on.
    """
    loaded = {"raw": _FakeBC(["area", "int_mean"]), "denoise": _FakeBC(["area", "int_mean", "texture_1"])}

    with pytest.raises(SystemExit, match="feature sets differ"):
        ca.assert_matched_feature_sets(loaded)


@pytest.mark.unit
def test_assert_matched_feature_sets_rejects_same_count_different_features():
    """Test that a matching COUNT is not accepted as a matching set."""
    loaded = {"raw": _FakeBC(["area", "int_mean"]), "denoise": _FakeBC(["area", "texture_1"])}

    with pytest.raises(SystemExit, match="feature sets differ"):
        ca.assert_matched_feature_sets(loaded)


@pytest.mark.unit
def test_assert_matched_feature_sets_rejects_a_model_with_no_recorded_features():
    """Test that an unverifiable model fails loudly rather than silently passing."""
    loaded = {"raw": _FakeBC([]), "denoise": _FakeBC(["area"])}

    with pytest.raises(SystemExit, match="cannot be verified"):
        ca.assert_matched_feature_sets(loaded)


@pytest.mark.unit
def test_parse_class_groups_maps_members_to_their_group():
    """Test pooling of the rare mitotic phases.

    Each phase is well under 1% of objects, so per-phase recall in the deepest
    slab rests on single digits even in a 300-stack dataset.
    """
    mapping = ca.parse_class_groups("mitotic=prophase,prometaphase,metaphase,anaphase,telophase;dead=apoptotic")

    assert mapping["metaphase"] == "mitotic"
    assert mapping["apoptotic"] == "dead"
    assert "interphase" not in mapping, "an ungrouped class must stay itself"


@pytest.mark.unit
def test_apply_class_groups_leaves_ungrouped_labels_untouched():
    """Test that pooling never silently relabels a class it was not told about."""
    mapping = ca.parse_class_groups("mitotic=prophase,metaphase")

    out = ca.apply_class_groups(["Prophase", "interphase", "METAPHASE", "apoptotic"], mapping)

    assert out == ["mitotic", "interphase", "mitotic", "apoptotic"]


@pytest.mark.unit
def test_parse_class_groups_ignores_malformed_entries():
    """Test that a stray separator does not create an empty class."""
    mapping = ca.parse_class_groups("mitotic=prophase;;=;broken")

    assert mapping == {"prophase": "mitotic"}


@pytest.mark.unit
def test_read_objects_can_bin_on_local_cnr(tmp_path):
    """Test that the CNR column is selectable.

    Global CNR measures every object against one whole-volume background, but
    the haze that background represents comes from fluorescence beyond the focal
    plane, so it varies with depth. local_cnr measures against the planes the
    object occupies instead.
    """
    (tmp_path / "volumetric_object_eval.csv").write_text(
        "volume,gt_label,best_iou,matched,z_centroid,z_centroid_um,cnr,intrinsic_cnr,local_cnr\n"
        "v,1,0.8,True,10,20.0,9.0,4.0,7.0\n"
    )
    assert pc.read_objects(tmp_path)[0][0] == 4.0, "defaults to intrinsic_cnr"
    assert pc.read_objects(tmp_path, "local_cnr")[0][0] == 7.0
    assert pc.read_objects(tmp_path, "cnr")[0][0] == 9.0


@pytest.mark.unit
def test_read_objects_skips_rows_missing_the_requested_cnr(tmp_path):
    """Test that an older table without local_cnr yields nothing rather than raising."""
    (tmp_path / "volumetric_object_eval.csv").write_text(
        "volume,gt_label,best_iou,matched,z_centroid,z_centroid_um,cnr,intrinsic_cnr\n"
        "v,1,0.8,True,10,20.0,9.0,4.0\n"
    )
    assert pc.read_objects(tmp_path, "local_cnr") == []
