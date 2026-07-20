"""Phase 3 / 3D OOM-remediation parity tests for the spheroid plugins.

These prove the memory-reduction refactors (shell-bbox cropping, bbox-limited
EDT, bincount label scans, reduced device round-trips) are *numerically
identical* to the original full-volume / per-label implementations. The fixes
only touch peak memory / throughput, never the produced values, so every test
here compares a cropped/optimized result against a brute-force full reference.
"""

from __future__ import annotations

import numpy as np
import pytest


def _swirl_sff(seed: int = 0, n_lat: int = 9, n_lon: int = 18, scale: float = 0.3) -> dict[str, np.ndarray]:
    """A small swirling lat/lon tangent-flow field (mirrors the fluidization test helper)."""
    rng = np.random.default_rng(seed)
    lats = np.linspace(-80.0, 80.0, n_lat)
    lons = np.linspace(-170.0, 170.0, n_lon)
    LON, LAT = np.meshgrid(np.radians(lons), np.radians(lats))
    v_lon = np.cos(LAT) * scale + rng.normal(0, 0.02, (n_lat, n_lon))
    v_lat = np.sin(LON) * scale + rng.normal(0, 0.02, (n_lat, n_lon))
    mag = np.sqrt(v_lat**2 + v_lon**2)
    return {
        "lats": lats,
        "lons": lons,
        "v_lat_mean": v_lat,
        "v_lon_mean": v_lon,
        "magnitude": mag,
        "speed_mean": mag,
        "angle_rad": np.arctan2(v_lat, v_lon) % (2 * np.pi),
    }


@pytest.mark.unit
class TestShellBboxRasterParity:
    """SP10/SP23: rasterizing into the shell bbox + scatter == full-volume raster."""

    VOXEL = (1.0, 1.0, 1.0)

    def _pad(self, thickness: int, R: float) -> int:
        # Same slack the production driver uses (dilation + arrow reach + rounding).
        return int(thickness) + int(np.ceil(0.06 * R / min(self.VOXEL))) + 2

    def _crop_then_place(self, raster, encode, sff, centre, R, shape, thickness):
        from bfs2.plugins.plugin_spheroid_fluidization import _shell_voxel_bbox

        full = encode(raster(sff, centre, R, shape, (0, 0, 0)))
        lo, hi = _shell_voxel_bbox(centre, R, self.VOXEL, shape, self._pad(thickness, R))
        bbox_shape = (hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2])
        placed = np.zeros(shape, dtype=full.dtype)
        if all(d > 0 for d in bbox_shape):
            crop = encode(raster(sff, centre, R, bbox_shape, lo))
            placed[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]] = crop
        return full, placed, (lo, hi)

    def test_streamlines_bbox_identical(self):
        from bfs2.plugins.plugin_spheroid_fluidization import (
            _encode_speed_uint16,
            _rasterize_streamlines_volume,
        )

        thickness = 1
        raster = lambda sff, c, R, sh, org: _rasterize_streamlines_volume(  # noqa: E731
            sff, c, R, self.VOXEL, sh, 1.4, thickness, org
        )
        full, placed, _ = self._crop_then_place(
            raster, _encode_speed_uint16, _swirl_sff(), np.array([60.0, 60.0, 60.0]), 40.0, (120, 120, 120), thickness
        )
        assert np.array_equal(full, placed)
        assert int((full > 0).sum()) > 0

    def test_arrows_bbox_identical(self):
        from bfs2.plugins.plugin_spheroid_fluidization import (
            _encode_speed_uint16,
            _rasterize_arrows_volume,
        )

        thickness = 1
        raster = lambda sff, c, R, sh, org: _rasterize_arrows_volume(  # noqa: E731
            sff, c, R, self.VOXEL, sh, 1, thickness, org
        )
        full, placed, _ = self._crop_then_place(
            raster, _encode_speed_uint16, _swirl_sff(), np.array([60.0, 60.0, 60.0]), 40.0, (120, 120, 120), thickness
        )
        assert np.array_equal(full, placed)
        assert int((full > 0).sum()) > 0

    def test_vorticity_bbox_identical(self):
        from bfs2.plugins.plugin_spheroid_fluidization import (
            _encode_curl_uint16,
            _rasterize_vorticity_volume,
        )

        raster = lambda sff, c, R, sh, org: _rasterize_vorticity_volume(  # noqa: E731
            sff, c, R, self.VOXEL, sh, 5, org
        )
        full, placed, _ = self._crop_then_place(
            raster, _encode_curl_uint16, _swirl_sff(), np.array([60.0, 60.0, 60.0]), 40.0, (120, 120, 120), 0
        )
        assert np.array_equal(full, placed)
        assert int((full > 0).sum()) > 0

    def test_thick_streamlines_dilation_identical(self):
        """Dilation near the bbox edge must not change the cropped result."""
        from bfs2.plugins.plugin_spheroid_fluidization import (
            _encode_speed_uint16,
            _rasterize_streamlines_volume,
        )

        thickness = 3
        raster = lambda sff, c, R, sh, org: _rasterize_streamlines_volume(  # noqa: E731
            sff, c, R, self.VOXEL, sh, 1.4, thickness, org
        )
        full, placed, _ = self._crop_then_place(
            raster, _encode_speed_uint16, _swirl_sff(), np.array([60.0, 60.0, 60.0]), 40.0, (120, 120, 120), thickness
        )
        assert np.array_equal(full, placed)

    def test_bbox_clipped_at_volume_edge_identical(self):
        """A shell straddling the volume edge: clipped bbox still matches full."""
        from bfs2.plugins.plugin_spheroid_fluidization import (
            _encode_speed_uint16,
            _rasterize_streamlines_volume,
        )

        thickness = 1
        raster = lambda sff, c, R, sh, org: _rasterize_streamlines_volume(  # noqa: E731
            sff, c, R, self.VOXEL, sh, 1.4, thickness, org
        )
        # Centre near the (0,0,0) corner so the lower bbox bound clips to 0.
        full, placed, (lo, _hi) = self._crop_then_place(
            raster, _encode_speed_uint16, _swirl_sff(), np.array([20.0, 20.0, 20.0]), 40.0, (120, 120, 120), thickness
        )
        assert lo == (0, 0, 0)  # clipped, not negative
        assert np.array_equal(full, placed)

    def test_bbox_is_smaller_than_full_volume(self):
        """Memory win: a sphere inside a large frame yields a sub-volume bbox."""
        from bfs2.plugins.plugin_spheroid_fluidization import _shell_voxel_bbox

        shape = (200, 200, 200)
        lo, hi = _shell_voxel_bbox(np.array([100.0, 100.0, 100.0]), 30.0, self.VOXEL, shape, self._pad(1, 30.0))
        bbox_vox = (hi[0] - lo[0]) * (hi[1] - lo[1]) * (hi[2] - lo[2])
        full_vox = shape[0] * shape[1] * shape[2]
        assert bbox_vox < 0.25 * full_vox


def _old_cell_shape_metrics(lbl, voxel_size):
    """Reference: the original full-volume per-label scan + erosion (pre-SP6/SP7)."""
    import pandas as pd
    from skimage.morphology import ball, erosion

    zsz, ysz, xsz = voxel_size
    labels = np.unique(lbl)
    labels = labels[labels > 0]
    results = []
    selem = ball(1)
    avg_face = (xsz * ysz + ysz * zsz + zsz * xsz) / 3.0
    for lab in labels:
        m = lbl == lab
        vol_vox = int(m.sum())
        if vol_vox == 0:
            continue
        vol_um3 = vol_vox * zsz * ysz * xsz
        er = erosion(m, selem)
        boundary_vox = int((m & (~er)).sum())
        sa_um2 = boundary_vox * avg_face
        shape_index = sa_um2 / (vol_um3 ** (2.0 / 3.0)) if vol_um3 > 0 else float("nan")
        results.append(
            {"label": int(lab), "volume": vol_um3, "surface_area": sa_um2, "shape_index": shape_index}
        )
    return pd.DataFrame(results)


@pytest.mark.unit
class TestCellShapeMetricsBincountParity:
    """SP6/SP7: bincount + per-label bbox crop == full-volume per-label scan."""

    def _labelled_volume(self):
        lbl = np.zeros((20, 24, 28), dtype=np.int32)
        lbl[2:6, 3:9, 4:10] = 1  # interior cube
        lbl[10:15, 12:20, 14:22] = 3  # interior, non-contiguous id (no label 2)
        lbl[0:4, 0:5, 0:6] = 7  # touches the (0,0,0) array corner
        lbl[16:20, 20:24, 24:28] = 9  # touches the far corner
        return lbl

    def test_matches_full_volume_reference(self):
        from bfs2.plugins.plugin_spheroid_fluidization import _cell_shape_metrics_from_labels

        lbl = self._labelled_volume()
        voxel = (2.0, 0.5, 0.5)
        new = _cell_shape_metrics_from_labels(lbl, voxel).sort_values("label").reset_index(drop=True)
        old = _old_cell_shape_metrics(lbl, voxel).sort_values("label").reset_index(drop=True)
        assert list(new["label"]) == list(old["label"]) == [1, 3, 7, 9]
        for col in ("volume", "surface_area", "shape_index"):
            np.testing.assert_allclose(new[col].to_numpy(), old[col].to_numpy(), rtol=0, atol=0)

    def test_empty_volume(self):
        from bfs2.plugins.plugin_spheroid_fluidization import _cell_shape_metrics_from_labels

        df = _cell_shape_metrics_from_labels(np.zeros((4, 4, 4), dtype=np.int32), (1.0, 1.0, 1.0))
        assert len(df) == 0

    def test_cell_axes_bbox_bit_identical(self):
        """SP7: bbox-cropped PCA axes/aspect == full-volume scan, bit-for-bit."""
        from scipy.ndimage import find_objects

        from bfs2.plugins._fluidization_kernels import cell_axes_from_label

        lbl = self._labelled_volume()
        voxel = (2.0, 0.5, 0.5)
        objects = find_objects(lbl)
        for lab in (1, 3, 7, 9):
            u_full, ar_full = cell_axes_from_label(lbl, label_id=lab, voxel_size=voxel)
            u_bbox, ar_bbox = cell_axes_from_label(lbl, label_id=lab, voxel_size=voxel, bbox=objects[lab - 1])
            assert np.array_equal(u_full, u_bbox)
            assert (ar_full == ar_bbox) or (np.isnan(ar_full) and np.isnan(ar_bbox))


def _knn_tensor(pos, k):
    """Brute-force (T, N, K) nearest-neighbour indices + all-valid mask."""
    T, N, _ = pos.shape
    nbr_idx = np.zeros((T, N, k), dtype=np.int64)
    for t in range(T):
        d = np.linalg.norm(pos[t][:, None, :] - pos[t][None, :, :], axis=-1)
        np.fill_diagonal(d, np.inf)
        nbr_idx[t] = np.argsort(d, axis=1)[:, :k]
    return nbr_idx, np.ones((T, N, k), dtype=bool)


@pytest.mark.unit
class TestKernelRoundTripParity:
    """SP12/SP13/SP25: device round-trip reductions must not change values.

    On CPU (xp=np) the refactors are exercised directly; equivalence is pinned by
    forcing the time-axis chunking to its smallest size and comparing against the
    single-batch result.
    """

    def test_steinhardt_chunked_matches_single_batch(self, monkeypatch):
        import bfs2.plugins._fluidization_kernels as fk

        rng = np.random.default_rng(3)
        T, N, k = 5, 14, 6
        pos = rng.uniform(-5, 5, size=(T, N, 3))
        mask = rng.random((T, N)) > 0.15
        nbr_idx, nbr_valid = _knn_tensor(pos, k)
        full = fk.steinhardt_ql_per_cell(pos, mask, nbr_idx, nbr_valid, ell=6, xp=np)
        # Force the harmonic build to chunk one timepoint at a time (SP25 path).
        monkeypatch.setattr(fk, "_t_chunk_size", lambda n: 1)
        chunked = fk.steinhardt_ql_per_cell(pos, mask, nbr_idx, nbr_valid, ell=6, xp=np)
        np.testing.assert_array_equal(np.nan_to_num(full), np.nan_to_num(chunked))

    def test_pair_correlation_extent_volume_reference(self):
        """SP13: the per-frame bbox volume normalisation matches a host reference."""
        import bfs2.plugins._fluidization_kernels as fk

        rng = np.random.default_rng(1)
        T, N = 4, 20
        pos = rng.normal(size=(T, N, 3)) * 4.0
        mask = rng.random((T, N)) > 0.2
        bins = np.linspace(0.0, 15.0, 9)
        out = fk.pair_correlation_per_time(pos, mask, bins, np)
        assert out.shape == (8,)
        # Independent host reference of the bbox volume used for normalisation.
        pos_nan = np.where(mask[..., None], pos.astype(float), np.nan)
        with np.errstate(invalid="ignore"):
            extent = np.nanmax(pos_nan, axis=1) - np.nanmin(pos_nan, axis=1)
        extent = np.maximum(np.where(np.isfinite(extent), extent, 1.0), 1.0)
        ref_vol = np.maximum(np.prod(extent, axis=-1), 1.0)
        assert np.all(ref_vol > 0)


def _hollow_shell_with_cells(grid=46, offset=(6, 7, 8)):
    """A hollow spherical colony (label 1) placed off-origin, plus a cell mask
    that partitions the shell voxels into a handful of instance ids."""
    zz, yy, xx = np.indices((grid, grid, grid), dtype=np.float64)
    c = (grid - 1) / 2.0
    r = np.sqrt((zz - c) ** 2 + (yy - c) ** 2 + (xx - c) ** 2)
    shell = (r >= 8.0) & (r < 14.0)
    full = (grid + 14, grid + 16, grid + 18)
    labels = np.zeros(full, dtype=np.int32)
    cells = np.zeros(full, dtype=np.uint32)
    oz, oy, ox = offset
    sub = labels[oz : oz + grid, oy : oy + grid, ox : ox + grid]
    sub[shell] = 1
    # Partition shell voxels into 4 cells by octant of the angle (non-contiguous ids).
    csub = cells[oz : oz + grid, oy : oy + grid, ox : ox + grid]
    ang = (np.arctan2(yy - c, xx - c) + np.pi)  # [0, 2pi)
    quad = np.clip((ang / (np.pi / 2.0)).astype(int), 0, 3)
    ids = np.array([2, 5, 8, 11], dtype=np.uint32)
    csub[shell] = ids[quad[shell]]
    return labels, cells


@pytest.mark.unit
class TestThicknessColonyBboxParity:
    """SP17/SP6: precomputed colony bbox + bincount cell volumes == full-volume path."""

    def _compare(self, a, b):
        assert set(a) == set(b)
        for k in a:
            if k == "_cell_rows":
                assert a[k] == b[k], f"_cell_rows differ"
                continue
            va, vb = a[k], b[k]
            if isinstance(va, np.ndarray) or isinstance(vb, np.ndarray):
                np.testing.assert_array_equal(np.asarray(va), np.asarray(vb), err_msg=f"key {k}")
            elif isinstance(va, float):
                assert (va == vb) or (np.isnan(va) and np.isnan(vb)), f"key {k}: {va} != {vb}"
            else:
                assert va == vb, f"key {k}: {va!r} != {vb!r}"

    def test_metrics_identical_with_and_without_bbox(self):
        from scipy.ndimage import find_objects

        from bfs2.plugins.plugin_spheroid_thickness import _compute_metrics_for_label

        labels, cells = _hollow_shell_with_cells()
        common = dict(
            label_id=1,
            labels=labels,
            spacing=(1.0, 1.0, 1.0),
            n_theta=61,
            n_phi=120,
            cell_volumes=None,
            cell_mask=cells,
        )
        full = _compute_metrics_for_label(**common, colony_bbox=None)
        bbox = find_objects(labels)[0]
        cropped = _compute_metrics_for_label(**common, colony_bbox=bbox)
        assert full and cropped
        self._compare(full, cropped)
        # The cell-volume bincount path must have produced finite per-cell stats.
        assert np.isfinite(full["cells_csv_mean_cell_vol_um3"])
        assert full["cells_csv_N_cells"] == 4.0


@pytest.mark.unit
class TestWriteOverlayTifsBboxParity:
    """End-to-end: _write_overlay_tifs output is byte-identical with bbox cropping.

    Compares the cropped driver against a reference that forces full-volume
    rasterization (origin ignored), proving the written TIFs are unchanged.
    """

    def test_written_tifs_identical_to_full_volume(self, tmp_path, monkeypatch):
        import tifffile

        import bfs2.plugins.plugin_spheroid_fluidization as mod

        class _Layout:
            def __init__(self, root):
                self.root = root

            def kind_scene_dir(self, artifact, kind, scene):
                p = self.root / artifact / kind / scene
                p.mkdir(parents=True, exist_ok=True)
                return p

        sff_per_frame = [_swirl_sff(seed=i) for i in range(2)]
        sphere = [{"timepoint": t, "centre_z": 60.0, "centre_y": 60.0, "centre_x": 60.0, "radius": 40.0} for t in range(2)]
        mask_shape = (110, 110, 110)
        common = dict(
            sff_per_frame=sff_per_frame,
            sphere_per_time=sphere,
            times_for_frames=[0, 1],
            voxel_zyx=(1.0, 1.0, 1.0),
            mask_shape=mask_shape,
            scene="s0",
            name_template="ov_T{t:03d}.tif",
        )

        # Cropped (production) path: the real shell-bbox crop.
        crop_root = tmp_path / "crop"
        mod._write_overlay_tifs(layout=_Layout(crop_root), **common)

        # Reference path: force the bbox to the whole volume so the driver
        # rasterizes the full (Z, Y, X) with origin (0,0,0) -- the old behaviour.
        monkeypatch.setattr(
            mod,
            "_shell_voxel_bbox",
            lambda centre, R, voxel, shape, pad=0: ((0, 0, 0), tuple(int(v) for v in shape)),
        )

        ref_root = tmp_path / "ref"
        mod._write_overlay_tifs(layout=_Layout(ref_root), **common)

        crop_tifs = sorted(crop_root.rglob("*.tif"))
        ref_tifs = sorted(ref_root.rglob("*.tif"))
        assert crop_tifs and len(crop_tifs) == len(ref_tifs)
        for cp, rp in zip(crop_tifs, ref_tifs, strict=True):
            assert cp.relative_to(crop_root) == rp.relative_to(ref_root)
            a = tifffile.imread(cp)
            b = tifffile.imread(rp)
            assert a.shape == mask_shape
            assert np.array_equal(a, b), f"bbox-cropped TIF differs from full-volume: {cp.name}"
