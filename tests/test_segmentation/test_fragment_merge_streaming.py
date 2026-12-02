"""The fragment merge streamed over z-slabs gives the same masks and audit as one slab, whatever the slab size.

The merge reads voxels only to measure per-label statistics (volume, exposed faces, shared faces per touching
pair, bounding boxes), summed slab by slab with one halo plane. Those must equal a whole-volume scan, and every
rule, the volume filter and further rounds must then be unaffected by the slab size; an out-of-core volume and a
memory map go through the same path, and a GPU slab that runs out of memory is retried smaller.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy import ndimage

from bfs2.segmentation import fragment_merge as fm
from bfs2.segmentation import ooc, ooc_input

pytestmark = pytest.mark.unit


def _budget(masks, planes: int) -> int:
    return planes * masks.shape[1] * masks.shape[2] * fm._bytes_per_voxel("stats", np.dtype(masks.dtype).itemsize)


def _merge(masks, planes: int | None = None, **kw):
    budget = None if planes is None else _budget(masks, planes)
    return fm.merge_oversegmented_nuclei(masks, use_gpu=False, gpu_budget_bytes=budget, host_budget_bytes=budget, **kw)


def _same(a, b) -> bool:
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def _reference_stats(masks):
    """Volume, exposed faces, shared faces and boxes from one whole-volume scan (the pre-streaming semantics:
    a face on the volume edge is exposed)."""
    m = masks.astype(np.int64)
    n = int(m.max()) + 1
    volume = np.bincount(m.ravel(), minlength=n)
    padded = np.pad(m, 1)
    centre = padded[1:-1, 1:-1, 1:-1]
    surface = np.zeros(n, np.int64)
    keys = []
    for axis in range(3):
        for step in (-1, 1):
            neighbour = np.roll(padded, -step, axis=axis)[1:-1, 1:-1, 1:-1]
            exposed = (centre > 0) & (centre != neighbour)
            surface += np.bincount(centre[exposed], minlength=n)
            both = exposed & (neighbour > 0)
            a, b = centre[both], neighbour[both]
            keys.append(np.minimum(a, b) * n + np.maximum(a, b))
    unique, counts = np.unique(np.concatenate(keys), return_counts=True)
    pairs = {(int(k // n), int(k % n)): int(c) // 2 for k, c in zip(unique, counts, strict=True)}
    return volume, surface, pairs, ndimage.find_objects(m)


def _assert_stats_equal_reference(masks, planes: int) -> None:
    stats, plan = fm._measure(masks, False, None, _budget(masks, planes))
    assert plan.planes == min(planes, masks.shape[0])
    volume, surface, pairs, boxes = _reference_stats(masks)
    assert np.array_equal(stats.volume, volume)
    assert np.array_equal(stats.surface, surface)
    got = dict(zip(zip(stats.pair_a.tolist(), stats.pair_b.tolist(), strict=True), stats.pair_n.tolist(), strict=True))
    assert got == pairs and list(got) == sorted(got)
    for label in np.flatnonzero(volume)[1:]:
        box = boxes[label - 1]
        assert stats.bbox_lo[label].tolist() == [s.start for s in box]
        assert stats.bbox_hi[label].tolist() == [s.stop for s in box]


def _random_boxes(seed: int, shape, dtype, n: int, ids=None):
    rng = np.random.default_rng(seed)
    masks = np.zeros(shape, dtype)
    ids = list(range(1, n + 1)) if ids is None else ids
    for label in ids:
        z, y, x = (int(rng.integers(0, s)) for s in shape)
        dz, dy, dx = (int(v) for v in rng.integers(1, 6, 3))
        masks[z : z + dz, y : y + dy, x : x + dx] = label  # boxes overlap, touch, or hit the border
    return masks


@pytest.mark.parametrize(
    "seed,shape,dtype,ids",
    [
        (0, (9, 13, 11), np.uint16, None),
        (1, (7, 1, 12), np.uint16, None),  # a one-voxel axis: both of its faces are exposed
        (2, (1, 10, 9), np.int32, None),
        (3, (8, 9, 1), np.uint32, None),
        (4, (11, 12, 10), np.uint32, [70_000 + 9973 * k for k in range(30)]),  # sparse ids past uint16
        (5, (6, 8, 7), np.uint16, [65_535, 1, 40_000, 2]),
    ],
)
def test_statistics_equal_a_whole_volume_scan_for_every_slab_size(seed, shape, dtype, ids):
    masks = _random_boxes(seed, shape, dtype, 25, ids)
    for planes in range(1, shape[0] + 1):
        _assert_stats_equal_reference(masks, planes)


def test_a_label_filling_the_volume_exposes_every_outer_face():
    masks = np.full((5, 4, 3), 7, np.uint16)
    for planes in (1, 2, 5):
        stats, _ = fm._measure(masks, False, None, _budget(masks, planes))
        assert stats.surface[7] == 2 * (5 * 4 + 5 * 3 + 4 * 3) and stats.volume[7] == 60
        assert stats.pair_n.size == 0


def _sphere(shape, centre, radius):
    z, y, x = np.indices(shape)
    return (z - centre[0]) ** 2 + (y - centre[1]) ** 2 + (x - centre[2]) ** 2 <= radius**2


def _rule_a():
    masks = np.zeros((24, 60, 60), np.uint16)
    sphere = _sphere(masks.shape, (12, 30, 30), 10)
    masks[sphere] = 1
    masks[sphere & (np.arange(60)[None, :, None] >= 38)] = 2
    return masks, {}, "rule_a_merges"


def _rule_b():
    masks = np.zeros((48, 80, 80), np.uint16)
    sphere = _sphere(masks.shape, (24, 40, 40), 20)
    y = np.arange(80)[None, :, None]
    masks[sphere & (y < 40)] = 1
    masks[sphere & (y >= 40)] = 2
    return masks, {}, "rule_b_merges"


def _rule_c():
    shape = (60, 120, 80)
    z, y, x = np.indices(shape)
    masks = np.zeros(shape, np.uint16)
    disc = ((y - 20) ** 2 + (x - 40) ** 2 <= 16**2) & (z >= 26) & (z < 35)
    masks[disc & (z < 29)] = 1
    masks[disc & (z >= 29) & (z < 32)] = 2
    masks[disc & (z >= 32)] = 3
    for label, centre in enumerate([(30, 60, 40), (30, 80, 40), (30, 100, 40)], start=4):
        masks[_sphere(shape, centre, 12)] = label
    return masks, {}, "rule_c_merges"


def _rule_d():
    masks = np.zeros((10, 20, 20), np.uint16)
    masks[2:8, 2:10, 2:18] = 1
    masks[2:8, 10:18, 2:18] = 2
    return masks, {"union_volume_max": 10**9}, "rule_d_merges"


def _rule_e():
    masks = np.zeros((14, 60, 60), np.uint16)
    for label, (y, x) in enumerate([(2, 2), (2, 20), (2, 38), (20, 2), (20, 20)], start=10):
        masks[3:11, y : y + 10, x : x + 10] = label
    masks[3:7, 40:46, 4:12] = 1
    masks[3:7, 46:52, 11:12] = 2
    masks[3:7, 52:58, 11:12] = 3
    return masks, {"union_volume_max": 10**9}, "rule_e_merges"


def _filter():
    masks = np.zeros((6, 12, 12), np.uint32)
    masks[2:5, 2:6, 2:6] = 70_000  # nucleus
    masks[2:5, 6:7, 2:6] = 2  # small, attached to the nucleus: spared
    masks[2:5, 9:11, 9:11] = 3  # small, free-floating: removed
    return masks, {"min_volume_abs": 20, "contact_fraction_min": 2.0, "cross_contact_min": 1e9}, "labels_filtered"


def _rounds():
    masks, kw, _ = _rule_e()
    masks[3:7, 40:46, 20:28] = 4  # a sliver on the reassembled cluster's far side
    return masks, {**kw, "max_rounds": 3, "min_volume_rel": 0.05}, "rule_e_merges"


@pytest.mark.parametrize("case", [_rule_a, _rule_b, _rule_c, _rule_d, _rule_e, _filter, _rounds])
def test_every_slab_size_gives_the_one_slab_masks_and_audit(case):
    masks, kw, counter = case()
    ref, ref_audit = _merge(masks, masks.shape[0], **kw)
    assert ref_audit.as_dict()[counter] >= 1, "the case must exercise its rule"
    assert ref.dtype == masks.dtype and not np.array_equal(ref, masks)
    for planes in range(1, masks.shape[0] + 1):
        out, audit = _merge(masks, planes, **kw)
        assert _same(out, ref), planes
        assert audit.as_dict() == ref_audit.as_dict(), planes


def test_volume_filter_spares_attached_pieces_and_keeps_the_dtype():
    masks, kw, _ = _filter()
    out, audit = _merge(masks, **kw)
    assert out.dtype == np.uint32
    assert {int(v) for v in np.unique(out) if v} == {70_000, 2}
    assert [row["a"] for row in audit.pairs if row["rule"] == "filtered"] == [3]
    assert audit.labels_in == 3 and audit.labels_out == 2


def test_unchanged_masks_come_back_as_the_input_object():
    masks = np.zeros((6, 12, 12), np.uint16)
    masks[1:5, 1:5, 1:5] = 1
    out, audit = _merge(masks)
    assert out is masks and audit.labels_in == audit.labels_out == 1


def test_merged_statistics_equal_a_scan_of_the_merged_mask():
    """A second round works on statistics derived from the first round's LUT; they must be those of the mask."""
    masks = _random_boxes(11, (10, 14, 12), np.uint16, 30)
    stats, _ = fm._measure(masks, False, None, None)
    rng = np.random.default_rng(0)
    lut = np.arange(stats.volume.size, dtype=np.int64)
    lut[1:] = rng.integers(1, 8, stats.volume.size - 1)  # merge into 7 labels
    lut[[3, 9]] = 0  # and drop two (as the filter would, untouched or not)
    merged = lut[masks].astype(masks.dtype)
    derived = fm._relabel_stats(stats, lut)
    volume, surface, pairs, boxes = _reference_stats(merged)
    present = np.flatnonzero(volume)[1:]
    assert np.array_equal(derived.volume[present], volume[present])
    assert np.array_equal(derived.surface[present], surface[present])
    got = dict(
        zip(zip(derived.pair_a.tolist(), derived.pair_b.tolist(), strict=True), derived.pair_n.tolist(), strict=True)
    )
    assert got == pairs
    for label in present:
        assert derived.bbox_lo[label].tolist() == [s.start for s in boxes[label - 1]]
        assert derived.bbox_hi[label].tolist() == [s.stop for s in boxes[label - 1]]


def test_a_memory_map_is_read_in_slabs_and_left_untouched(tmp_path):
    masks, kw, _ = _rule_d()
    mm = np.lib.format.open_memmap(tmp_path / "m.npy", mode="w+", dtype=masks.dtype, shape=masks.shape)
    mm[:] = masks
    mm.flush()
    ro = np.load(tmp_path / "m.npy", mmap_mode="r")
    ref, ref_audit = _merge(masks, **kw)
    out, audit = _merge(ro, 2, **kw)
    assert _same(out, ref) and audit.as_dict() == ref_audit.as_dict()
    assert _same(ro, masks)


def _ooc_masks_with_a_fragment():
    """A split sphere and its neighbours at Cellpose resolution, upsampled 2x into a box inside the volume."""
    ds = np.zeros((14, 32, 40), np.uint16)
    sphere = _sphere(ds.shape, (7, 16, 12), 6)
    ds[sphere] = 5
    ds[sphere & (np.arange(32)[None, :, None] >= 20)] = 9
    ds[_sphere(ds.shape, (7, 16, 30), 6)] = 3
    full = (30, 70, 84)
    box = (1, 15, 2, 34, 1, 41)
    present = ooc._present_labels(ds, box, ooc_input.downsampled_shape(full, 2), budget=4096)
    return ooc.OocMasks(ds, full_shape=full, factor=2, box=box, present=present)


def test_ooc_slab_equals_the_volume_slice():
    m = _ooc_masks_with_a_fragment()
    whole = np.asarray(m)
    for z0, z1 in [(0, 1), (0, 30), (1, 4), (2, 3), (5, 17), (28, 30)]:
        assert _same(m.slab(z0, z1), whole[z0:z1])


def test_an_out_of_core_volume_merges_as_its_in_ram_copy_and_becomes_a_label_map():
    m = _ooc_masks_with_a_fragment()
    ref, ref_audit = _merge(np.asarray(m))
    assert ref_audit.rule_a_merges == 1
    for planes in (1, 3, 30):
        out, audit = _merge(m, planes)
        assert isinstance(out, ooc.OocMasks) and out.labels is m.labels and out.lut is not None
        assert _same(np.asarray(out), ref) and audit.as_dict() == ref_audit.as_dict()
    # ooc.run writes the label map into the Cellpose-resolution nuclei, which the harmonisation reads
    labels = m.labels.copy()
    ooc._relabel_in_place(labels, out.lut, budget=64)
    box = m.box
    present = ooc._present_labels(labels, box, ooc_input.downsampled_shape(m.full_shape, 2), budget=4096)
    again = ooc.OocMasks(labels, full_shape=m.full_shape, factor=2, box=box, present=present)
    assert _same(np.asarray(again), ref)


def test_relabeled_composes_with_an_existing_label_map():
    m = _ooc_masks_with_a_fragment()
    mapped = ooc.OocMasks(
        m.labels, full_shape=m.full_shape, factor=2, box=m.box, present=m.present,
        lut=(np.arange(10) * 2).astype(np.uint16),
    )  # fmt: skip
    lut = np.arange(19, dtype=np.uint16)
    lut[18] = 10  # 9 -> 18 -> 10
    assert _same(np.asarray(mapped.relabeled(lut)), lut[np.asarray(mapped)])


class _FakeOOM(Exception):
    pass


@pytest.fixture
def fake_gpu(monkeypatch):
    """The GPU branch of the slab loop, run on NumPy, with an injectable device OOM."""
    monkeypatch.setattr(fm, "_resolve_backend", lambda use_gpu: (np, True) if use_gpu else (np, False))
    monkeypatch.setattr(fm, "_is_gpu_oom", lambda exc: isinstance(exc, _FakeOOM))
    real = fm._slab_stats
    state = {"fail_above": None, "fail_next": 0, "calls": []}

    def slab_stats(xp, block, halo, z0, first, last):
        planes = block.shape[0] - halo
        state["calls"].append(planes)
        if state["fail_next"] > 0:
            state["fail_next"] -= 1
            raise _FakeOOM
        if state["fail_above"] is not None and planes > state["fail_above"]:
            raise _FakeOOM
        return real(xp, block, halo, z0, first, last)

    monkeypatch.setattr(fm, "_slab_stats", slab_stats)
    return state


def test_a_gpu_slab_that_runs_out_of_memory_is_retried_at_half_the_planes(fake_gpu):
    masks, kw, _ = _rule_e()
    ref, ref_audit = _merge(masks, **kw)
    fake_gpu["calls"].clear()
    fake_gpu["fail_above"] = 3
    budget = _budget(masks, masks.shape[0])
    stats, plan = fm._measure(masks, True, budget, budget)
    assert plan.halvings == 2 and plan.planes == 3 and not plan.cpu_fallback  # 14 -> 7 -> 3
    assert fake_gpu["calls"][:3] == [14, 7, 3]
    out, audit = fm.merge_oversegmented_nuclei(masks, use_gpu=True, gpu_budget_bytes=budget, **kw)
    assert _same(out, ref) and audit.as_dict() == ref_audit.as_dict()


def test_an_out_of_memory_at_one_plane_runs_the_rest_on_numpy(fake_gpu, caplog):
    masks, kw, _ = _rule_d()
    ref, ref_audit = _merge(masks, **kw)
    fake_gpu["calls"].clear()
    fake_gpu["fail_next"] = 4  # 10 -> 5 -> 2 -> 1 planes, and the one-plane slab fails too
    budget = _budget(masks, masks.shape[0])
    with caplog.at_level("WARNING", logger=fm.__name__):
        out, audit = fm.merge_oversegmented_nuclei(masks, use_gpu=True, gpu_budget_bytes=budget, **kw)
    assert fake_gpu["calls"][:5] == [10, 5, 2, 1, 10]  # then the whole volume in one host slab
    assert "NumPy for the rest" in caplog.text
    assert _same(out, ref) and audit.as_dict() == ref_audit.as_dict()


def test_an_error_that_is_not_an_oom_is_raised(fake_gpu, monkeypatch):
    monkeypatch.setattr(fm, "_slab_stats", lambda *a: (_ for _ in ()).throw(ValueError("broken")))
    with pytest.raises(ValueError, match="broken"):
        fm.merge_oversegmented_nuclei(np.ones((3, 4, 4), np.uint16), use_gpu=True, gpu_budget_bytes=1 << 20)


def test_the_merge_logs_its_slab_plan(caplog):
    masks, kw, _ = _rule_d()
    with caplog.at_level("INFO", logger=fm.__name__):
        _merge(masks, 3, **kw)
    assert "statistics 4 slabs of <= 3 planes on CPU" in caplog.text and "relabel" in caplog.text


def test_slab_planes_fit_the_budget():
    assert fm.slab_planes(100, 16, 1600 * 7 + 5) == 7
    assert fm.slab_planes(100, 16, 1) == 1


@pytest.mark.parametrize(
    "params,merge,hot",
    [
        ({"seg_merge_fragments": "true"}, True, False),
        ({"seg_reject_hot_specks": "true"}, False, True),
        ({"seg_merge_fragments": "false"}, False, False),
    ],
)
def test_ooc_runs_the_fragment_merge_and_refuses_only_hot_speck_rejection(params, merge, hot):
    from bfs2.segmentation import orchestrator as orch

    stretch = ooc.Stretch(enable=True, method="percentile", norm3d=True, percentile=(1.0, 90.0))
    comp = ooc.Compartment(
        method="3d_flows", flow_threshold=0.0, cellprob_threshold=0.0, flow3D_smooth=2.0, min_size=15,
        normalize=True, niter=0, stretch=stretch,
    )  # fmt: skip
    settings = {
        "downsample": 2, "anisotropy": 1.0, "batch_size": 8, "roi_enable": False, "roi_method": "robust",
        "roi_percentile": 95.0, "roi_padding": (1, 1, 1), "roi_top_z_include_margin": 2, "gpu_roi_detection": True,
        "multi_roi_enable": False, "relabel_mode": "cell_by_nuclei", "boundary_mode": "none", "keep_unmatched": False,
        "ensure_sequential": True, "filter_cyto_by_nuclei": False, "enable_filtering": False, "enable_merged": False,
        "fix_fragments_before": False, "fix_fragments_after": False, "save_preprocess_crops": False,
        "save_preprocess_seg_crops": False,
    }  # fmt: skip
    cfg = orch._ooc_config(
        params, nuclei=comp, run_nuclei=True, cell=None, merge_fragments=True, model_cache=None, gpu_device=None,
        **settings,
    )  # fmt: skip
    assert (cfg.merge_fragments, cfg.reject_hot_specks) == (merge, hot)
    if hot:
        with pytest.raises(ooc.OocNotSupported, match="hot-speck rejection"):
            ooc.check_supported(cfg)
    else:
        ooc.check_supported(cfg)
