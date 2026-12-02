"""Streamed (z-slab) label reductions must equal the whole-volume functions exactly.

``process_timepoint`` now reads and reduces a timepoint one z-slab at a time. These tests
compare the streamed engine with the functions it replaces on whole volumes:

* CPU path: ``_cpu_label_reductions_canonical`` (scipy.ndimage) -- bit for bit, any data.
* GPU path: the real ``gpu_label_reductions`` source, run on NumPy through a CuPy-shaped
  shim -- bit for bit with one slab, and with any slab size for integer-valued images
  (every sum is then an exact integer). On a GPU the whole-volume sums are
  order-nondeterministic float64 atomics already; the GPU script checks the device.
"""

from __future__ import annotations

import types

import numpy as np
import pytest

from bfs2.features.gpu_features import _cpu_label_reductions_canonical
from bfs2.features.image_readers import ArrayZSlabSource
from bfs2.features.measurement_pipeline import _relabel_sequential_view
from bfs2.features.slab_reductions import (
    GPU_STYLE_METRICS,
    LabelRegistry,
    SlabLabels,
    plan_zslabs,
    reduce_labels_streamed,
)

METRICS = list(GPU_STYLE_METRICS)


def _blobs(shape, n, *, seed, dtype, id_offset=0, id_stride=1):
    """Random ellipsoids; later ones overwrite earlier ones, so objects touch and nest."""
    rng = np.random.default_rng(seed)
    lab = np.zeros(shape, dtype=dtype)
    zs, ys, xs = shape
    for k in range(n):
        rz, ry, rx = (int(r) for r in rng.integers(1, 5, 3))
        cz, cy, cx = int(rng.integers(0, zs)), int(rng.integers(0, ys)), int(rng.integers(0, xs))
        zz, yy, xx = np.ogrid[:zs, :ys, :xs]
        ball = ((zz - cz) / rz) ** 2 + ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 1.0
        lab[ball] = id_offset + 1 + k * id_stride
    return lab


def _tiles(shape, cell, *, seed, dtype, fill=0.85):
    """Tiled boxes with random gaps and carved voxels: many labels (> 65,535) quickly."""
    rng = np.random.default_rng(seed)
    nz, ny, nx = (s // c for s, c in zip(shape, cell, strict=True))
    ids = np.arange(1, nz * ny * nx + 1, dtype=np.int64)
    ids = np.where(rng.random(ids.size) < fill, ids, 0).reshape(nz, ny, nx)
    lab = np.zeros(shape, dtype=dtype)
    block = ids.repeat(cell[0], 0).repeat(cell[1], 1).repeat(cell[2], 2)
    lab[: block.shape[0], : block.shape[1], : block.shape[2]] = block.astype(dtype)
    lab[rng.random(shape) < 0.05] = 0
    return lab


def _bitwise_equal(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a.view(np.uint8), b.view(np.uint8))


def _assert_same(got, want):
    assert list(got) == list(want), "keys or key order differ"
    bad = [k for k in want if not _bitwise_equal(got[k], want[k])]
    assert not bad, f"not bit-identical: {bad}"


def _cpu_reference(lab, img):
    seq, labels = _relabel_sequential_view(lab)
    red = _cpu_label_reductions_canonical(seq, img, np.arange(1, len(labels) + 1), METRICS)
    return labels, {f"gpu_{k}": v for k, v in red.items()}


class _HostArray(np.ndarray):
    """A NumPy array with CuPy's ``.get()``, so ``gpu_label_reductions`` runs on the host."""

    def get(self):
        return np.asarray(self)


def _numpy_cupy_shim():
    def wrap(fn):
        def call(*args, **kwargs):
            out = fn(*args, **kwargs)
            if isinstance(out, tuple):
                return tuple(np.asarray(o).view(_HostArray) for o in out)
            return np.asarray(out).view(_HostArray)

        return call

    shim = types.SimpleNamespace(
        asarray=wrap(np.asarray),
        max=wrap(np.max),
        bincount=wrap(np.bincount),
        full=wrap(np.full),
        nonzero=wrap(np.nonzero),
        arange=wrap(np.arange),
        where=wrap(np.where),
        zeros_like=wrap(np.zeros_like),
        sqrt=np.sqrt,
        minimum=np.minimum,
        maximum=np.maximum,
        inf=np.inf,
        float32=np.float32,
        int32=np.int32,
        int64=np.int64,
    )
    return shim


@pytest.fixture
def gpu_reference(monkeypatch):
    """The real ``gpu_label_reductions`` source with NumPy in place of CuPy."""
    import bfs2.features.gpu_measurements as gm

    monkeypatch.setattr(gm, "cp", _numpy_cupy_shim(), raising=False)
    monkeypatch.setattr(gm, "_CUPY_AVAILABLE", True)

    def run(lab, img):
        seq, labels = _relabel_sequential_view(lab)
        return labels, gm.gpu_label_reductions(seq, img, labels, METRICS)

    return run


def _volumes():
    rng = np.random.default_rng(11)
    shape = (24, 40, 44)
    lab16 = _blobs(shape, 160, seed=3, dtype=np.uint16)
    lab32 = _blobs(shape, 160, seed=4, dtype=np.uint32, id_offset=2**31 + 5, id_stride=977)
    tiles = _tiles((40, 300, 300), (2, 3, 3), seed=5, dtype=np.uint32)  # > 65,535 labels
    integer = rng.integers(0, 60000, shape).astype(np.float32)
    real = (rng.random(shape) * 1000).astype(np.float32)
    with_nan = real.copy()
    with_nan[rng.random(shape) < 0.02] = np.nan
    return {
        "uint16 labels, integer image": (lab16, integer),
        "uint32 labels >= 2**31, integer image": (lab32, integer),
        "uint16 labels, real image": (lab16, real),
        "uint16 labels, image with NaN": (lab16, with_nan),
        ">65535 uint32 labels": (tiles, rng.integers(0, 4000, tiles.shape).astype(np.float32)),
    }


VOLUMES = _volumes()


def _slab_sizes(lab):
    plane = lab.shape[1] * lab.shape[2]
    return [lab.size, plane, 3 * plane + 7, 5 * plane]


@pytest.mark.unit
@pytest.mark.parametrize("name", list(VOLUMES))
def test_cpu_streamed_reductions_match_scipy_bit_for_bit(name):
    """Test that every CPU metric equals the whole-volume scipy reduction for any slab size."""
    lab, img = VOLUMES[name]
    labels, want = _cpu_reference(lab, img)
    if name.startswith(">65535"):
        assert labels.size > 65535
    for slab_voxels in _slab_sizes(lab):
        got_labels, (got,) = reduce_labels_streamed(
            ArrayZSlabSource(lab), [ArrayZSlabSource(img)], METRICS, backend="cpu", slab_voxels=slab_voxels
        )
        assert np.array_equal(got_labels, labels.astype(np.int64))
        _assert_same(got, want)


@pytest.mark.unit
@pytest.mark.parametrize("name", list(VOLUMES))
def test_gpu_style_streamed_reductions_match_gpu_label_reductions(name, gpu_reference):
    """Test that the GPU-path arithmetic equals ``gpu_label_reductions`` on the whole volume.

    One slab is bit-identical for any image; more slabs are bit-identical for integer-valued
    images, whose float64 sums are exact. A real-valued image's sums may differ in the last
    float64 bit between slab sizes -- as they already do between two GPU runs (atomics).
    """
    lab, img = VOLUMES[name]
    labels, want = gpu_reference(lab, img)
    integer_valued = bool(np.all(np.isfinite(img)) and np.array_equal(img, np.round(img)))
    sizes = _slab_sizes(lab) if integer_valued else [lab.size]
    for slab_voxels in sizes:
        got_labels, (got,) = reduce_labels_streamed(
            ArrayZSlabSource(lab), [ArrayZSlabSource(img)], METRICS, backend="gpu", xp=np, slab_voxels=slab_voxels
        )
        assert np.array_equal(got_labels, labels.astype(np.int64))
        _assert_same(got, want)


@pytest.mark.unit
def test_several_channels_share_one_label_pass():
    """Test that each channel gets its own results, equal to reducing that channel alone."""
    lab, img = VOLUMES["uint16 labels, integer image"]
    other = np.flip(img, axis=0).copy()
    plane = lab.shape[1] * lab.shape[2]
    _, both = reduce_labels_streamed(
        ArrayZSlabSource(lab),
        [ArrayZSlabSource(img), ArrayZSlabSource(other)],
        METRICS,
        backend="cpu",
        slab_voxels=plane,
    )
    for image, got in zip((img, other), both, strict=True):
        _assert_same(got, _cpu_reference(lab, image)[1])


@pytest.mark.unit
def test_empty_mask_returns_no_labels():
    """Test that a mask with no objects yields an empty label list and empty columns."""
    lab = np.zeros((4, 8, 8), dtype=np.uint16)
    img = np.ones(lab.shape, dtype=np.float32)
    for backend in ("cpu", "gpu"):
        labels, (got,) = reduce_labels_streamed(
            ArrayZSlabSource(lab), [ArrayZSlabSource(img)], METRICS, backend=backend, xp=np, slab_voxels=64
        )
        assert labels.size == 0
        assert all(v.size == 0 for v in got.values())


@pytest.mark.unit
def test_order_statistics_are_refused():
    """Test that a median (which needs every voxel of a label at once) is rejected."""
    lab = np.ones((2, 4, 4), dtype=np.uint16)
    with pytest.raises(ValueError, match="int_median"):
        reduce_labels_streamed(
            ArrayZSlabSource(lab), [ArrayZSlabSource(lab.astype(np.float32))], ["int_median"], backend="cpu"
        )


@pytest.mark.unit
def test_image_shape_must_match_the_mask():
    """Test that a channel whose shape differs from the mask is an error, not a silent crop."""
    lab = np.ones((2, 4, 4), dtype=np.uint16)
    img = np.ones((2, 4, 5), dtype=np.float32)
    with pytest.raises(ValueError, match="does not match mask shape"):
        reduce_labels_streamed(ArrayZSlabSource(lab), [ArrayZSlabSource(img)], ["voxels"], backend="cpu")


@pytest.mark.unit
def test_plan_zslabs_covers_every_plane_once():
    """Test that slabs tile the planes in order, at least one plane each."""
    assert plan_zslabs(10, 100, 350) == [(0, 3), (3, 6), (6, 9), (9, 10)]
    assert plan_zslabs(3, 100, 10) == [(0, 1), (1, 2), (2, 3)]  # a plane larger than the target
    assert plan_zslabs(0, 100, 1000) == []


@pytest.mark.unit
def test_label_registry_assigns_ids_on_first_sight_and_sorts_at_the_end():
    """Test that ids persist across slabs and finish() lists labels ascending."""
    reg = LabelRegistry()
    assert reg.register(np.array([7, 2**40])).tolist() == [0, 1]
    assert reg.register(np.array([3, 7, 9])).tolist() == [2, 0, 3]
    labels, gids = reg.finish()
    assert labels.tolist() == [3, 7, 9, 2**40]
    assert gids.tolist() == [2, 0, 3, 1]


@pytest.mark.unit
def test_slab_labels_runs_reproduce_nonzero_and_relabel():
    """Test that run-derived ids and coordinates equal np.nonzero and the sequential relabel."""
    lab = _blobs((6, 9, 11), 25, seed=8, dtype=np.int32)
    lab[0, 0, :] = 5  # a run that touches the end of a row ...
    lab[0, 1, :] = 5  # ... and continues on the next row: runs must break at row starts
    lab[2, 3, 4] = -3  # negative labels are labels too
    reg = LabelRegistry()
    sl = SlabLabels(lab, reg)
    seq, labels = _relabel_sequential_view(lab)
    assert np.array_equal(sl.local, seq.ravel())
    z, y, x = np.nonzero(lab)
    assert np.array_equal(sl.fg_coord("z", 10), z + 10)
    assert np.array_equal(sl.fg_coord("y"), y)
    assert np.array_equal(sl.fg_coord("x"), x)
    gid_to_label = np.empty(reg.size, dtype=np.int64)
    sorted_labels, gids = reg.finish()
    gid_to_label[gids] = sorted_labels
    assert np.array_equal(gid_to_label[sl.fg_gid], lab[z, y, x])
    assert np.array_equal(sl.local_counts(), np.bincount(seq.ravel())[1:])
    assert sl.n_fg == z.size and sl.n_local == labels.size
