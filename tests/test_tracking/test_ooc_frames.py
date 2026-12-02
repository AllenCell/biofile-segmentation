"""Out-of-core tracking (``track_ooc``) gives what the in-RAM tracker gives, from z-slabs and object tables.

Every check compares against the real in-RAM function on the same files: the frame read, the nuclei
extraction, the frame-pair overlaps and footprint correlations, the border-daughter test, the
tracked-mask and CTC files (byte for byte), and a whole tracking run.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

tifffile = pytest.importorskip("tifffile")

from bfs2.tracking import iou_matching, mitosis_detection  # noqa: E402
from bfs2.tracking import ooc_frames as oc  # noqa: E402
from bfs2.tracking.frame_stream import SparsePlanes, label_props, read_frame, write_tiff  # noqa: E402
from bfs2.tracking.nucleus_tracker import extract_nuclei_from_sparse, sparse_background  # noqa: E402

ONE_PLANE = 1.0  # bytes: forces one-plane slabs


def _blobs(shape, n, dtype, ids, rng):
    mask = np.zeros(shape, dtype)
    grid = np.indices(shape)
    for i in rng.choice(ids, size=n, replace=False):
        c, r = rng.uniform(0, shape), rng.uniform(1.5, 6, len(shape))
        mask[sum(((g - ci) / ri) ** 2 for g, ci, ri in zip(grid, c, r, strict=True)) <= 1] = i
    return mask


def _write(path, a):
    tifffile.imwrite(path, a, compression="zstd", photometric="minisblack")
    return str(path)


def _nucleus_key(n):
    return (n.label_id, n.centroid, n.area, n.touches_border, n.intensity_mean, n.intensity_std, n.z_range, n.planar)


CASES = [
    ((14, 40, 50), np.uint16, 3000, np.uint16),
    ((9, 33, 47), np.uint32, 90000, np.uint16),  # ids past 65,535
    ((11, 30, 30), np.int32, 500, np.uint8),
    ((40, 50), np.uint16, 400, np.uint16),  # a single plane
]


@pytest.mark.unit
@pytest.mark.parametrize(("shape", "dtype", "top", "idtype"), CASES)
@pytest.mark.parametrize("sequential", [None, True])
def test_scan_frame_gives_the_in_ram_frame_read_nuclei_overlaps_and_footprints(
    tmp_path, shape, dtype, top, idtype, sequential
):
    rng = np.random.default_rng(len(shape) * 100 + top)
    masks = [_blobs(shape, 25, dtype, np.arange(1, top + 1), rng) for _ in range(2)]
    images = [rng.integers(0, np.iinfo(idtype).max, shape).astype(idtype) for _ in range(2)]
    mp = [_write(tmp_path / f"m{t}.tif", m) for t, m in enumerate(masks)]
    ip = [_write(tmp_path / f"i{t}.tif", m) for t, m in enumerate(images)]

    a = read_frame(mp[0], ip[0])
    b = read_frame(mp[1], ip[1], a.sparse.idx)
    background = sparse_background(
        b.sparse.idx, b.values, b.image_size, b.image_dtype, b.image_hist, b.image, b.values_hist
    )
    nuclei = extract_nuclei_from_sparse(b.sparse, 1, values=b.values, background=background, border=b.border)

    sa = oc.scan_frame(mp[0], ip[0], ram_bytes=ONE_PLANE, workers=3, _sequential=sequential)
    sb = oc.scan_frame(mp[1], ip[1], sa.tables, ram_bytes=ONE_PLANE, workers=3, _sequential=sequential)
    got = oc.nuclei_from_scan(sb, 1, background=oc.background_level(sb))

    assert [_nucleus_key(n) for n in got] == [_nucleus_key(n) for n in nuclei]
    assert [n.intensity_background for n in got] == [n.intensity_background for n in nuclei]
    assert np.array_equal(sb.tables.areas(), b.sparse.areas())
    assert sb.tables.max() == b.sparse.max() and sb.tables.dtype == b.sparse.dtype
    inter = iou_matching.compute_intersection_counts_sparse_cpu(a.sparse, b.sparse)
    assert inter is not None and all(np.array_equal(x, y) for x, y in zip(inter, sb.overlaps, strict=True))
    r = mitosis_detection.footprint_correlations_from_values(a.sparse, a.values, b.at_prev)
    assert r and oc.footprint_correlations(sb) == r
    lateral = mitosis_detection.LateralBorderVoxels(b.sparse)
    assert all((lateral.voxels(n.label_id) is not None) == sb.tables.has_lateral(n.label_id) for n in nuclei)
    labels, first = np.unique(b.sparse.labels, return_index=True)
    assert np.array_equal(sb.tables.first_voxel[labels], b.sparse.idx[first])
    assert oc.label_props_from_scan(oc.scan_frame(mp[1], keep_dtype=True)) == label_props(
        read_frame(mp[1], keep_dtype=True).sparse
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    "ram", [ONE_PLANE, 4 * 30 * 30 * 60, 4 * 30 * 30 * 60 * 3]
)  # 1-row bands, bands, 3-plane slabs
def test_scan_frame_slabs_do_not_change_the_result(tmp_path, ram):
    rng = np.random.default_rng(7)
    mp = _write(tmp_path / "m.tif", _blobs((20, 30, 30), 30, np.uint16, np.arange(1, 999), rng))
    ip = _write(tmp_path / "i.tif", rng.integers(0, 999, (20, 30, 30)).astype(np.uint16))
    source = oc.VolumeSource(mp)
    chunks = oc.scan_chunks([source], ram, 4)
    assert sum((z1 - z0) * (y1 - y0) for z0, z1, y0, y1 in chunks) == 20 * 30
    whole, slabs = oc.scan_frame(mp, ip), oc.scan_frame(mp, ip, ram_bytes=ram, workers=4)
    assert all(np.array_equal(whole.sums[k], slabs.sums[k]) for k in whole.sums)
    assert np.array_equal(whole.tables.bbox_yx, slabs.tables.bbox_yx) and whole.border == slabs.border


@pytest.mark.unit
def test_sums_past_2_53_are_taken_voxel_by_voxel(tmp_path, monkeypatch):
    rng = np.random.default_rng(3)
    mp = _write(tmp_path / "m.tif", _blobs((8, 20, 20), 6, np.uint16, np.arange(1, 50), rng))
    ip = _write(tmp_path / "i.tif", rng.integers(0, 60000, (8, 20, 20)).astype(np.uint16))
    calls = []
    original = oc.scan_frame

    def spy(*args, **kwargs):
        calls.append(kwargs.get("_sequential"))
        return original(*args, **kwargs)

    monkeypatch.setattr(oc, "scan_frame", spy)
    monkeypatch.setattr(oc, "EXACT_FLOAT64_INT", 1000)
    out = oc.scan_frame(mp, ip)
    assert calls == [None, True] and out.has_image


@pytest.mark.unit
@pytest.mark.parametrize(
    ("block", "message"),
    [(np.array([[[0, -2], [1, 1]]] * 2, np.int32), "negative"), (np.array([[[0, 1.5], [1, 1]]] * 2), "whole")],
)
def test_scan_frame_refuses_labels_no_label_dtype_holds(tmp_path, block, message):
    path = _write(tmp_path / "m.tif", block)
    with pytest.raises(ValueError, match=message):
        oc.scan_frame(path)


@pytest.mark.unit
def test_scan_frame_refuses_images_whose_background_it_cannot_stream(tmp_path):
    mp = _write(tmp_path / "m.tif", np.ones((3, 4, 4), np.uint16))
    ip = _write(tmp_path / "i.tif", np.ones((3, 4, 4), np.float32))
    with pytest.raises(NotImplementedError, match="8- and 16-bit"):
        oc.scan_frame(mp, ip)


@pytest.mark.unit
def test_an_image_of_another_shape_costs_the_frame_its_image(tmp_path, caplog):
    mp = _write(tmp_path / "m.tif", np.ones((3, 4, 4), np.uint16))
    ip = _write(tmp_path / "i.tif", np.ones((3, 4, 5), np.uint16))
    assert not oc.scan_frame(mp, ip).has_image
    assert "no appearance term" in caplog.text


@pytest.mark.unit
def test_label_percentiles_from_hist_are_foreground_percentiles(tmp_path):
    from bfs2.tracking.bead_filter import foreground_percentiles

    rng = np.random.default_rng(5)
    mp = _write(tmp_path / "m.tif", _blobs((10, 30, 30), 12, np.uint16, np.arange(1, 99), rng))
    ip = _write(tmp_path / "i.tif", rng.integers(0, 4000, (10, 30, 30)).astype(np.uint16))
    fr = read_frame(mp, ip)
    scan = oc.scan_frame(mp, ip, ram_bytes=ONE_PLANE, want_percentiles=True)
    assert oc.label_percentiles_from_hist(scan) == foreground_percentiles(fr.sparse.labels, fr.values)
    assert oc.label_percentiles_from_hist(oc.scan_frame(mp, ip)) == {}


@pytest.mark.unit
@pytest.mark.parametrize("shape", [(12, 30, 40), (30, 40), (6, 9, 3)])
def test_streamed_planes_write_the_bytes_sparse_planes_write(tmp_path, shape):
    rng = np.random.default_rng(11)
    mask = _blobs(shape, 8, np.uint16, np.arange(1, 40), rng)
    path = _write(tmp_path / "m.tif", mask)
    lut = np.arange(int(mask.max()) + 1, dtype=np.uint32) * 3
    tables = oc.scan_frame(path, ram_bytes=ONE_PLANE).tables
    for compression in ("zstd", None):
        write_tiff(tmp_path / "a.tif", SparsePlanes(read_frame(path).sparse, lut), compression=compression)
        write_tiff(tmp_path / "b.tif", oc.StreamedPlanes(tables, lut), compression=compression)
        assert (tmp_path / "a.tif").read_bytes() == (tmp_path / "b.tif").read_bytes()
    streamed, sparse = oc.StreamedPlanes(tables, lut), SparsePlanes(read_frame(path).sparse, lut)
    assert streamed.max() == sparse.max() and np.array_equal(streamed.labels(), sparse.labels())


@pytest.mark.unit
def test_tiff_writer_streams_an_out_of_core_frame_to_its_file(tmp_path):
    from bfs2.utils.tiff_writer import imwrite

    rng = np.random.default_rng(2)
    path = _write(tmp_path / "m.tif", _blobs((7, 25, 25), 5, np.uint16, np.arange(1, 9), rng))
    tables = oc.scan_frame(path).tables
    lut = np.arange(tables.max() + 1, dtype=np.uint16)
    imwrite(tmp_path / "a.tif", SparsePlanes(read_frame(path).sparse, lut))
    imwrite(tmp_path / "b.tif", oc.StreamedPlanes(tables, lut))
    assert (tmp_path / "a.tif").read_bytes() == (tmp_path / "b.tif").read_bytes()


@pytest.mark.unit
def test_ctc_export_from_files_writes_what_the_foreground_export_writes(tmp_path):
    from types import SimpleNamespace

    from bfs2.tracking.ctc_export import write_ctc_results

    rng = np.random.default_rng(4)
    paths = [_write(tmp_path / f"m{t}.tif", _blobs((6, 20, 20), 4, np.uint16, np.arange(1, 6), rng)) for t in range(2)]
    tracks: dict = {}
    for t, p in enumerate(paths):
        for k, lab in enumerate(np.unique(read_frame(p).sparse.labels).tolist()):
            tracks.setdefault(k + 1, []).append(SimpleNamespace(timepoint=t, label_id=int(lab), parent_id=None))
    write_ctc_results(tracks, lambda t: read_frame(paths[t]).sparse, 2, tmp_path / "a")
    write_ctc_results(tracks, lambda t: oc.VolumeSource(paths[t]), 2, tmp_path / "b")
    for name in ("mask000.tif", "mask001.tif", "res_track.txt"):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()


@pytest.mark.unit
def test_volume_source_reads_boxes_through_its_lut_and_patches(tmp_path):
    from bfs2.tracking.file_utils import read_tiff_volume

    rng = np.random.default_rng(6)
    mask = _blobs((9, 41, 37), 20, np.uint16, np.arange(1, 60), rng)
    path = tmp_path / "m.tif"
    tifffile.imwrite(path, mask, compression="zstd", photometric="minisblack", rowsperstrip=4)
    source = oc.VolumeSource(path)
    assert np.array_equal(source.read(0, 9), read_tiff_volume(path))
    lut = (np.arange(60, dtype=np.uint32) * 7) % 23
    patch = np.full((2, 3, 4), 70000, np.uint32)
    corrected = source.corrected(lut, [((1, 3, 2, 5, 0, 4), patch)], np.uint32)
    expect = lut[mask]
    expect[1:3, 2:5, 0:4] = 70000
    assert np.array_equal(corrected.read(0, 9), expect) and corrected.read(0, 9).dtype == np.uint32
    for z0, z1, y0, y1, x0, x1 in rng.integers(0, 9, (20, 6)) * [1, 1, 4, 4, 4, 4]:
        z0, z1, y0, y1, x0, x1 = (
            min(z0, z1),
            max(z0, z1) + 1,
            min(y0, y1),
            max(y0, y1) + 1,
            min(x0, x1),
            max(x0, x1) + 1,
        )
        box = np.s_[z0:z1, y0:y1, x0:x1]
        assert np.array_equal(source.read_box(z0, z1, y0, y1, x0, x1), mask[box])
        assert np.array_equal(corrected.read_box(z0, z1, y0, y1, x0, x1), expect[box])


def _series(tmp_path, n_frames=6, shape=(16, 48, 48)):
    """A small field of moving nuclei, one of which divides, with intensity images."""
    rng = np.random.default_rng(0)
    centres = rng.uniform([3, 6, 6], [13, 42, 42], (14, 3))
    file_list, images = [], {}
    grid = np.indices(shape)
    for t in range(n_frames):
        mask = np.zeros(shape, np.uint16)
        image = rng.integers(90, 110, shape).astype(np.uint16)
        pts = centres + t * np.array([0.0, 0.8, 0.5])
        if t >= 3:  # nucleus 0 divides
            pts = np.vstack([pts[1:], pts[0] + [0, 3, 0], pts[0] - [0, 3, 0]])
        for k, c in enumerate(pts):
            r = 2.2 if t >= 3 and k >= len(pts) - 2 else 3.0
            inside = sum(((g - ci) / (r * s)) ** 2 for g, ci, s in zip(grid, c, (0.7, 1, 1), strict=True)) <= 1
            mask[inside & (mask == 0)] = (k * 7 + t * 3) % 97 + 1
            image[inside] += 400
        path = tmp_path / "in" / f"plate_S0_C0_T{t:04d}_cp_masks.tif"
        path.parent.mkdir(exist_ok=True)
        _write(path, mask)
        images[str(path)] = _write(tmp_path / "in" / f"image_T{t:04d}.tif", image)
        file_list.append((str(path), t))
    return file_list, images


def _run(tmp_path, file_list, images, name, targets=None, **extra):
    from bfs2.tracking.orchestrator import process_position_group

    params = {
        "intensity_images": images,
        "appearance_weight": 0.03,
        "z_scale": 1.0,
        "voxel_xy_um": 1.0,
        "voxel_z_um": 1.0,
        "search_radius": 8.0,
        **extra,
    }
    out = tmp_path / name
    result = process_position_group(("S0", "C0"), file_list, out, params, gpu_device=None, bead_targets=targets)
    assert result["files_processed"] == len(file_list)
    return out


@pytest.mark.unit
def test_out_of_core_tracking_writes_what_in_ram_tracking_writes(tmp_path):
    file_list, images = _series(tmp_path)
    a = _run(tmp_path, file_list, images, "ram")
    b = _run(tmp_path, file_list, images, "ooc", track_ooc=True, track_ooc_ram_gb=1e-4)
    files_a = sorted(p.relative_to(a) for p in a.rglob("*") if p.is_file())
    files_b = sorted(p.relative_to(b) for p in b.rglob("*") if p.is_file())
    assert files_a == files_b and any(str(f).endswith("_tracked.tif") for f in files_a)
    for f in files_a:
        if f.name == "tracking_data.json":
            ja, jb = (json.loads((root / f).read_text()) for root in (a, b))
            assert ja.get("tracks") == jb.get("tracks")
        elif f.suffix in (".tif", ".csv", ".txt"):
            assert (a / f).read_bytes() == (b / f).read_bytes(), f
    tracks = json.loads(next(a.rglob("tracking_data.json")).read_text())["tracks"]
    assert any(e.get("parent_id") is not None for entries in tracks.values() for e in entries)


@pytest.mark.unit
def test_border_daughter_refusal_from_tables_matches_the_voxel_one(tmp_path):
    from bfs2.tracking.nucleus_tracker import Nucleus, NucleusTracker

    rng = np.random.default_rng(9)
    masks = [_blobs((6, 30, 30), 12, np.uint16, np.arange(1, 40), rng) for _ in range(2)]
    paths = [_write(tmp_path / f"m{t}.tif", m) for t, m in enumerate(masks)]
    ram, ooc = NucleusTracker(search_radius=10.0), NucleusTracker(search_radius=10.0)
    sa = oc.scan_frame(paths[0])
    sb = oc.scan_frame(paths[1], prev=sa.tables)
    for t, (p, s) in enumerate(zip(paths, (sa, sb), strict=True)):
        ram.timepoint_masks[t] = read_frame(p).sparse
        ooc.timepoint_masks[t] = s.tables
    ooc._pair_overlaps[(0, 1)] = sb.overlaps
    refute_ram, refute_ooc = ram._division_refuter(0, 1, [], set()), ooc._division_refuter(0, 1, [], set())
    border = sb.border
    parents = [Nucleus(int(lab), None, 0, (0.0, 0.0, 0.0), 1) for lab in np.unique(masks[0][masks[0] > 0])]
    daughters = []
    for lab in np.unique(masks[1][masks[1] > 0]):
        d = Nucleus(int(lab), None, 1, (0.0, 0.0, 0.0), 1)
        d.touches_border = int(lab) in border
        daughters.append(d)
    verdicts = [(refute_ram(p, d, d), refute_ooc(p, d, d)) for p in parents for d in daughters]
    assert any(r for r, _ in verdicts) and any(not r for r, _ in verdicts)
    assert all(r == o for r, o in verdicts)


@pytest.mark.unit
def test_out_of_core_search_radius_estimate_is_the_in_ram_one(tmp_path):
    from bfs2.tracking.file_utils import estimate_search_radius

    file_list, _ = _series(tmp_path, n_frames=3)
    paths = [p for p, _ in file_list]
    assert estimate_search_radius(paths, out_of_core=True) == estimate_search_radius(paths)


@pytest.mark.unit
def test_streamed_relabel_writes_the_in_memory_bytes(tmp_path):
    from bfs2.tracking.orchestrator import _relabel_one_tracked_mask

    rng = np.random.default_rng(1)
    mask = _blobs((5, 20, 20), 6, np.uint16, np.arange(1, 9), rng)
    for name in ("a", "b"):
        _write(tmp_path / f"{name}_T0001_tracked.tif", mask)
    remap = {int(np.unique(mask)[1]): 77}
    _relabel_one_tracked_mask(tmp_path / "a_T0001_tracked.tif", remap, None, 0)
    _relabel_one_tracked_mask(tmp_path / "b_T0001_tracked.tif", remap, None, 0, stream_to_file=True)
    assert (tmp_path / "a_T0001_tracked.tif").read_bytes() == (tmp_path / "b_T0001_tracked.tif").read_bytes()


@pytest.mark.unit
def test_track_ooc_reaches_the_request_from_the_csv_params(tmp_path):
    from bfs2.adapters.params_adapter import params_to_tracking_request, tracking_tuning_params_from_csv

    params = {"track_ooc": "True", "track_ooc_ram_gb": "2.5"}
    request = params_to_tracking_request(params, masks_dir=tmp_path / "m", output_dir=tmp_path / "o")
    assert request.ooc is True and request.ooc_ram_gb == 2.5
    assert tracking_tuning_params_from_csv(params)["ooc"] is True
    assert params_to_tracking_request({}, masks_dir=tmp_path / "m", output_dir=tmp_path / "o").ooc is False


def _ball(shape, c, r):
    grid = np.indices(shape)
    return sum(((g - ci) / ri) ** 2 for g, ci, ri in zip(grid, c, r, strict=True)) <= 1


def _correction_scene(offset=0, shape=(24, 80, 80)):
    """Two frames with one case of each correction: a bead, a fragment, a shard, a speck, a split nucleus, a merge."""
    prev, curr = np.zeros(shape, np.uint32), np.zeros(shape, np.uint32)
    x, y = np.indices(shape)[2], np.indices(shape)[1]
    a, b = _ball(shape, (12, 20, 20), (8, 12, 12)), _ball(shape, (12, 20, 58), (8, 12, 12))
    c, d = _ball(shape, (12, 58, 14), (7, 10, 10)), _ball(shape, (12, 58, 32), (7, 10, 10))
    e = _ball(shape, (12, 60, 62), (7, 10, 10))
    for label, region in ((1, a), (2, b), (3, c), (4, d), (10, e)):
        prev[region] = label
    curr[a & (x < 21)] = 1  # survivor
    curr[a & (x >= 21) & (x < 25)] = 5  # shard
    shrunk = _ball(shape, (12, 20, 56), (7, 10, 10))
    curr[shrunk] = 2
    curr[_ball(shape, (12, 20, 67), (2, 2.5, 2.5)) & b & ~shrunk] = 6  # speck
    curr[c | d] = 9  # merged
    curr[e] = 10
    curr[e & (y >= 64)] = 13  # a nucleus cut in two
    curr[_ball(shape, (12, 60, 73), (3, 3, 3)) & ~e] = 7  # fragment
    curr[_ball(shape, (3, 74, 4), (2, 2, 2))] = 8  # bead
    for m in (prev, curr):
        m[m > 0] += offset
    dtype = np.uint16 if max(prev.max(), curr.max()) <= 65535 else np.uint32
    return prev.astype(dtype), curr.astype(dtype)


@pytest.mark.unit
@pytest.mark.parametrize("offset", [0, 65535 - 13])  # ids at the top of uint16
def test_corrective_passes_on_lazy_frames_give_the_dense_result(tmp_path, offset):
    from bfs2.segmentation.tracker_merge_correction import merge_fragment_labels
    from bfs2.tracking.bead_filter import BeadRemover
    from bfs2.tracking.fragment_rejoin import FragmentRejoiner
    from bfs2.tracking.merge_split import MergeSplitter

    frames = _correction_scene(offset)
    paths = []
    for t, m in enumerate(frames):
        path = tmp_path / f"m{t}.tif"
        tifffile.imwrite(path, m, compression="zstd", photometric="minisblack", rowsperstrip=8)
        paths.append(path)
    o = offset
    volumes = {0: {int(v): float((frames[0] == v).sum()) for v in np.unique(frames[0]) if v}}
    median = float(np.median(list(volumes[0].values())))

    def run(lazy):
        bead = BeadRemover({1: {8 + o}})
        rejoin = FragmentRejoiner(
            {1: {1 + o}},
            previous_volumes=volumes,
            voxel_volume_um3=1.0,
            median_volume_um3=median,
            unions={1: [[10 + o, 13 + o]]},
        )
        split = MergeSplitter({1: {9 + o: [3 + o, 4 + o]}}, min_piece_voxels=50)
        out = []
        for t, path in enumerate(paths):
            mask = oc.LazyLabels(oc.scan_frame(path, ram_bytes=ONE_PLANE)) if lazy else frames[t].copy()
            index: dict = {}
            mask = bead.apply(mask, t, index=index)
            if t == 1:
                mask, merged, _ = merge_fragment_labels(mask, {7 + o}, union_max_voxels=10**6, xp=np)
                assert merged == 1
            mask = split.apply(rejoin.apply(mask, t, index=index), t)
            out.append(mask.view().read(0, mask.view3[0]) if lazy else mask)
        assert bead.removed == 1 and split.splits == 1
        assert (rejoin.merged, rejoin.absorbed, rejoin.split_rejoined) == (1, 1, 1)
        return out

    dense, lazy = run(False), run(True)
    for a, b in zip(dense, lazy, strict=True):
        assert a.dtype == b.dtype and np.array_equal(a, b)


@pytest.mark.unit
def test_a_lazy_split_widens_the_frame_for_new_ids_as_the_dense_one_does(tmp_path):
    from bfs2.tracking.merge_split import split_label_by_seeds

    prev, curr = _correction_scene()
    paths = [_write(tmp_path / f"m{t}.tif", m) for t, m in enumerate((prev, curr))]
    lazy = [oc.LazyLabels(oc.scan_frame(p)) for p in paths]
    dense_out, dense_ids = split_label_by_seeds(curr, 9, prev, [3, 4], next_id=65535)
    lazy_out, lazy_ids = split_label_by_seeds(lazy[1], 9, lazy[0], [3, 4], next_id=65535)
    assert dense_ids == lazy_ids == [65535, 65536] and dense_out.dtype == np.uint32
    assert np.array_equal(dense_out, lazy_out.view().read(0, 24)) and lazy_out.view().read(0, 24).dtype == np.uint32


@pytest.mark.unit
def test_lazy_frames_refuse_to_become_dense_and_to_rewrite_beyond_a_box(tmp_path):
    path = _write(tmp_path / "m.tif", _correction_scene()[1])
    frame = oc.LazyLabels(oc.scan_frame(path))
    with pytest.raises(TypeError):
        np.asarray(frame)
    box = np.s_[10:14, 15:25, 10:22]  # cuts label 1
    with pytest.raises(ValueError, match="outside the box"):
        frame.write_box(box, np.zeros_like(frame[box]))


@pytest.mark.unit
def test_out_of_core_two_pass_tracking_writes_what_in_ram_tracking_writes(tmp_path):
    """The corrective passes inside a tracking run: the same tracks, masks and statistics."""
    frames = _correction_scene()
    file_list, images = [], {}
    rng = np.random.default_rng(0)
    for t, m in enumerate((frames[0], frames[1], frames[1])):
        path = tmp_path / "in" / f"plate_S0_C0_T{t:04d}_cp_masks.tif"
        path.parent.mkdir(exist_ok=True)
        _write(path, m)
        images[str(path)] = _write(
            tmp_path / "in" / f"image_T{t:04d}.tif", (rng.integers(90, 110, m.shape) + 300 * (m > 0)).astype(np.uint16)
        )
        file_list.append((str(path), t))
    volumes = {0: {int(v): float((frames[0] == v).sum()) for v in np.unique(frames[0]) if v}}
    extra = {
        "_rejoin_previous_volumes": volumes,
        "_voxel_volume_um3": 1.0,
        "_rejoin_median_volume_um3": float(np.median(list(volumes[0].values()))),
        "_rejoin_unions": {1: [[10, 13]], 2: [[10, 13]]},
        "_merge_split_min_piece_voxels": 50,
        "track_fragment_union_max_um3": 1e6,
    }
    targets = {
        "bead_targets": {1: {8}, 2: {8}},
        "fragment_targets": {1: {7}},
        "rejoin_targets": {1: {1}},
        "split_targets": {1: {9: [3, 4]}},
    }
    from bfs2.tracking.orchestrator import process_position_group

    roots = []
    for name, ooc in (("ram", False), ("ooc", True)):
        params = {
            "intensity_images": images,
            "appearance_weight": 0.03,
            "z_scale": 1.0,
            "voxel_xy_um": 1.0,
            "voxel_z_um": 1.0,
            "search_radius": 8.0,
            **extra,
            "track_ooc": ooc,
            "track_ooc_ram_gb": 1e-4,
        }
        result = process_position_group(("S0", "C0"), file_list, tmp_path / name, params, gpu_device=None, **targets)
        assert result["files_processed"] == 3
        roots.append(tmp_path / name)
    a, b = roots
    files = sorted(p.relative_to(a) for p in a.rglob("*") if p.is_file())
    assert files == sorted(p.relative_to(b) for p in b.rglob("*") if p.is_file())
    for f in files:
        if f.name == "tracking_data.json":
            assert json.loads((a / f).read_text())["tracks"] == json.loads((b / f).read_text())["tracks"]
        elif f.suffix in (".tif", ".csv"):
            assert (a / f).read_bytes() == (b / f).read_bytes(), f


@pytest.mark.unit
def test_frames_of_another_shape_get_an_empty_overlap_table(tmp_path, caplog):
    a = oc.scan_frame(_write(tmp_path / "a.tif", np.ones((3, 4, 4), np.uint16)))
    b = oc.scan_frame(_write(tmp_path / "b.tif", np.ones((3, 4, 5), np.uint16)), prev=a.tables)
    assert "no voxel overlap" in caplog.text and all(x.size == 0 for x in b.overlaps)


@pytest.mark.unit
def test_decode_rows_reads_on_after_a_short_read(tmp_path, monkeypatch):
    import io

    from bfs2.tracking import file_utils

    mask = np.arange(4 * 20 * 6, dtype=np.uint16).reshape(4, 20, 6)
    path = tmp_path / "m.tif"
    tifffile.imwrite(path, mask, compression="zstd", photometric="minisblack", rowsperstrip=4)
    stack = file_utils.strip_stack(path)
    real_open = open

    class Short(io.FileIO):
        def readinto(self, b):  # at most 7 bytes a call
            return super().readinto(memoryview(b)[:7])

        def read(self, n=-1):
            return super().read(7 if n < 0 else min(n, 7))

    monkeypatch.setattr(
        "builtins.open",
        lambda p, mode="r", buffering=-1, **k: (
            Short(p) if mode == "rb" and buffering == 0 else real_open(p, mode, buffering, **k)
        ),
    )
    assert np.array_equal(file_utils.decode_rows(stack, 1, 3, 5, 13), mask[1:3, 5:13])


@pytest.mark.unit
def test_planes_larger_than_a_block_are_encoded_by_rows_into_the_same_bytes(tmp_path, monkeypatch):
    from bfs2.tracking import file_utils
    from bfs2.tracking.frame_stream import RelabelledStack, RowRelabelledStack

    rng = np.random.default_rng(12)
    mask = np.zeros((3, 100, 2100), np.uint16)  # 31 rows a strip at uint32, so a plane is several groups
    mask[:, :, :60] = _blobs((3, 100, 60), 10, np.uint16, np.arange(1, 30), rng)
    mask[:, 40:, 2000:2060] = _blobs((3, 60, 60), 6, np.uint16, np.arange(1, 30), rng)
    mask[1] = 0  # an empty plane
    path = _write(tmp_path / "m.tif", mask)
    lut = np.arange(30, dtype=np.uint32) * 5
    write_tiff(tmp_path / "a.tif", SparsePlanes(read_frame(path).sparse, lut), compression="zstd")
    monkeypatch.setattr(file_utils, "STREAM_GROUP_BYTES", 2100 * 4 * 40)  # groups of 31 rows: planes are cut
    streamed = oc.StreamedPlanes(oc.scan_frame(path).tables, lut)
    whole_planes = []
    monkeypatch.setattr(
        streamed, "block", lambda a, b: whole_planes.append((a, b)) or oc.StreamedPlanes.block(streamed, a, b)
    )
    write_tiff(tmp_path / "b.tif", streamed, compression="zstd")
    assert not whole_planes  # written a group of rows at a time
    stack = file_utils.strip_stack(path)
    write_tiff(tmp_path / "c.tif", RowRelabelledStack(stack, lambda b: lut[b], np.uint32), compression="zstd")
    write_tiff(tmp_path / "d.tif", RelabelledStack(stack, lambda b: lut[b], np.uint32), compression="zstd")
    a = (tmp_path / "a.tif").read_bytes()
    assert all((tmp_path / f"{n}.tif").read_bytes() == a for n in "bcd")


@pytest.mark.unit
def test_ctc_export_reads_a_file_that_is_not_a_strip_stack_once(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from bfs2.tracking import file_utils
    from bfs2.tracking.ctc_export import write_ctc_results

    mask = np.zeros((3, 100, 2100), np.uint16)
    mask[:, 10:30, 5:40] = 1
    path = tmp_path / "m.tif"
    tifffile.imwrite(path, mask, compression="zstd", photometric="minisblack", tile=(32, 32))  # tiled: read whole
    tracks = {1: [SimpleNamespace(timepoint=0, label_id=1, parent_id=None)]}
    write_ctc_results(tracks, lambda t: read_frame(path).sparse, 1, tmp_path / "a")
    reads = []
    real = file_utils.read_tiff_volume
    monkeypatch.setattr(file_utils, "read_tiff_volume", lambda *a, **k: reads.append(a) or real(*a, **k))
    monkeypatch.setattr(file_utils, "STREAM_GROUP_BYTES", 2100 * 2 * 40)  # planes cut into row groups
    write_ctc_results(tracks, lambda t: oc.VolumeSource(path), 1, tmp_path / "b")
    assert len(reads) == 1
    assert (tmp_path / "a" / "mask000.tif").read_bytes() == (tmp_path / "b" / "mask000.tif").read_bytes()


@pytest.mark.unit
def test_uncompressed_planes_larger_than_a_block_are_written_by_rows_into_the_same_bytes(tmp_path, monkeypatch):
    from bfs2.tracking import file_utils

    rng = np.random.default_rng(13)
    mask = np.zeros((3, 100, 2100), np.uint16)
    mask[:, :, :60] = _blobs((3, 100, 60), 10, np.uint16, np.arange(1, 30), rng)
    mask[1] = 0
    path = _write(tmp_path / "m.tif", mask)
    lut = np.arange(30, dtype=np.uint32) * 5
    tifffile.imwrite(tmp_path / "a.tif", lut[mask])
    monkeypatch.setattr(file_utils, "STREAM_GROUP_BYTES", 2100 * 4 * 40)  # a plane is three groups of rows
    streamed = oc.StreamedPlanes(oc.scan_frame(path).tables, lut)
    whole_planes = []
    monkeypatch.setattr(
        streamed, "block", lambda a, b: whole_planes.append((a, b)) or oc.StreamedPlanes.block(streamed, a, b)
    )
    write_tiff(tmp_path / "b.tif", streamed, compression=None)
    assert not whole_planes  # written a group of rows at a time
    assert (tmp_path / "b.tif").read_bytes() == (tmp_path / "a.tif").read_bytes()


@pytest.mark.unit
@pytest.mark.parametrize(
    "raw, gib, warns",
    [(4, 4.0, False), ("0.5", 0.5, False), ("", 8.0, False), ("lots", 8.0, True), ("nan", 8.0, True), (-1, 8.0, True)],
)
def test_ooc_ram_budget_takes_the_default_for_a_value_that_is_not_a_positive_number(raw, gib, warns, caplog):
    from bfs2.tracking import orchestrator

    assert orchestrator.OOC_DEFAULT_RAM_GB == 8.0
    with caplog.at_level("WARNING"):
        assert orchestrator._ooc_ram_bytes({"track_ooc_ram_gb": raw}) == gib * 2**30
    assert ("track_ooc_ram_gb" in caplog.text) == warns


@pytest.mark.unit
def test_out_of_core_search_radius_estimate_scans_within_the_track_ooc_budget(tmp_path, monkeypatch):
    from bfs2.tracking import orchestrator

    file_list, _ = _series(tmp_path, n_frames=3)
    paths = [p for p, _ in file_list]
    budgets = []
    real = oc.scan_frame
    monkeypatch.setattr(oc, "scan_frame", lambda *a, **k: budgets.append(k.get("ram_bytes")) or real(*a, **k))
    ooc = {"track_ooc": True, "track_ooc_ram_gb": 0.25}
    r_params = orchestrator._resolve_search_radius("auto", paths, {"z_scale": 1.0, **ooc})
    r_split = orchestrator._resolve_search_radius("auto", paths, None, ooc_params=ooc)
    assert r_params == r_split == orchestrator._resolve_search_radius("auto", paths, None)
    assert budgets and all(b == 0.25 * 2**30 for b in budgets)


@pytest.mark.unit
@pytest.mark.parametrize("track_ooc", [False, True])
def test_a_not_implemented_frame_fails_the_run_only_out_of_core(tmp_path, monkeypatch, track_ooc):
    from bfs2.tracking.nucleus_tracker import NucleusTracker
    from bfs2.tracking.orchestrator import process_position_group

    file_list, images = _series(tmp_path, n_frames=3)
    real = NucleusTracker.track_timepoint

    def track_timepoint(self, timepoint, *a, **k):
        if timepoint == 1:
            raise NotImplementedError("not here")
        return real(self, timepoint, *a, **k)

    monkeypatch.setattr(NucleusTracker, "track_timepoint", track_timepoint)
    params = {"z_scale": 1.0, "voxel_xy_um": 1.0, "voxel_z_um": 1.0, "search_radius": 8.0, "track_ooc": track_ooc}
    if track_ooc:
        with pytest.raises(NotImplementedError, match="not here"):
            process_position_group(("S0", "C0"), file_list, tmp_path / "out", params, gpu_device=None)
    else:  # in RAM a frame that raises costs that frame, as before out-of-core tracking existed
        result = process_position_group(("S0", "C0"), file_list, tmp_path / "out", params, gpu_device=None)
        assert result["failed_timepoints"] == [1]
