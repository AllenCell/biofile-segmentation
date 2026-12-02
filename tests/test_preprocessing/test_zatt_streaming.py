"""Z-attenuation on a lazily read stack writes exactly what it writes from a whole-volume read.

A file too large for the host-RAM budget is read as a TiffZStack, which decodes only
the planes a computation indexes. Every statistic is computed per plane, per chunk,
or from exact counts, so the outputs, CSVs and diagnostic dump must not change by a
bit. The end-to-end test also caps each lazy read at a few planes, which catches any
computation that still pulls the whole volume through a single index.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest
import tifffile

from bfs2.io.tiff_zstack import TiffZStack
from bfs2.preprocessing import z_attenuation as za

MAX_PLANES_PER_READ = 5


def _series(root: Path, n_t: int = 3, shape=(23, 61, 47), seed: int = 0) -> Path:
    """A lattice-like series: tilted decaying band, nuclei, compact debris and saturated beads."""
    rng = np.random.default_rng(seed)
    in_dir = root / "in"
    in_dir.mkdir(parents=True)
    z, y, x = shape
    zz, yy, xx = np.meshgrid(np.arange(z), np.arange(y), np.arange(x), indexing="ij")
    for t in range(n_t):
        vol = rng.normal(40, 6, size=shape)
        vol += 400 * np.exp(-0.04 * (zz + 0.6 * xx)) * np.exp(-0.05 * t) * ((yy > 8) & (yy < y - 8))
        for _ in range(40):
            cz, cy, cx = rng.integers(2, z - 2), rng.integers(6, y - 6), rng.integers(6, x - 6)
            vol[cz - 1 : cz + 2, cy - 4 : cy + 4, cx - 4 : cx + 4] += 600 * np.exp(-0.03 * cz)
        for _ in range(12):
            cz, cy, cx = rng.integers(0, z), rng.integers(2, y - 2), rng.integers(2, x - 2)
            vol[cz, cy - 1 : cy + 1, cx - 1 : cx + 1] = 65535 if rng.random() < 0.3 else 3000
        vol = np.clip(vol, 0, 65535).astype(np.uint16)
        tifffile.imwrite(in_dir / f"vol_C1_T{t:04d}.tif", vol, compression="zstd", metadata={"axes": "ZYX"})
    return in_dir


def _digest(path: Path) -> str:
    if path.suffix == ".npz":
        h = hashlib.sha256()
        with np.load(path, allow_pickle=False) as npz:
            for key in sorted(npz.files):
                h.update(key.encode())
                h.update(np.ascontiguousarray(npz[key]).tobytes())
        return h.hexdigest()
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run(in_dir: Path, out_dir: Path, modality: str, prepass_fast: bool, async_write: bool) -> dict[str, str]:
    za._run_z_normalization(
        params_dict={"channel_count": "1", "ch0_name": "C1", "voxel_xy_um": "0.145", "voxel_z_um": "0.145"},
        input_dir=str(in_dir),
        output_dir=str(out_dir),
        pattern="*_T*.tif",
        use_gpu=False,
        apply_gain=True,
        write_images=True,
        z_model="exp",
        time_model="auto",
        time_window=3,
        max_gain=10.0,
        boost_only_z=True,
        boost_only_t="auto",
        target_percentile=60.0,
        time_fit_auto="max",
        nuclei_zrange_auto=True,
        nuclei_hi_frac=0.4,
        workers=1,
        save_plots=True,
        plots_pdf_name=str(out_dir / "qc.pdf"),
        save_fits=True,
        time_params_csv=str(out_dir / "time_model_params.csv"),
        time_series_csv=str(out_dir / "time_model_series.csv"),
        save_z_fits=True,
        z_fits_csv=str(out_dir / "z_fit_params.csv"),
        csv_name=str(out_dir / "z_time_gains.csv"),
        async_write=async_write,
        prepass_fast=prepass_fast,
        dataset_modality=modality,
        lattice_n_t_bins=16,
        z_apply_chunk=MAX_PLANES_PER_READ,
        z_chunk=4,
    )
    return {
        p.relative_to(out_dir).as_posix(): _digest(p)
        for p in sorted(out_dir.rglob("*"))
        if p.is_file() and p.suffix in (".tif", ".csv", ".npz")
    }


@pytest.mark.unit
@pytest.mark.parametrize("modality", ["epifluorescence", "lattice_lightsheet"])
@pytest.mark.parametrize(("prepass_fast", "async_write"), [(False, False), (True, True)])
def test_lazy_read_run_writes_what_the_whole_read_run_writes(
    tmp_path, monkeypatch, modality, prepass_fast, async_write
):
    """Test that streaming every file (reads capped at a few planes) changes no output, CSV or diagnostic."""
    pytest.importorskip("matplotlib")
    pytest.importorskip("scipy")
    in_dir = _series(tmp_path)
    # Both runs take the chunked writer, so their bytes compare (the whole-volume
    # writer lays the TIFF out differently and is never used for a lazy stack).
    monkeypatch.setattr(za, "_FULL_APPLY_BYTE_BUDGET", 0)

    monkeypatch.setattr(za, "_ZATT_STREAM", "never")
    ref = _run(in_dir, tmp_path / "ram", modality, prepass_fast, async_write)

    reads: list[int] = []
    real_read_planes = TiffZStack.read_planes

    def capped(self, planes):
        planes = list(planes)
        assert len(planes) <= MAX_PLANES_PER_READ, f"read of {len(planes)} planes at once"
        reads.append(len(planes))
        return real_read_planes(self, planes)

    def whole(self, *args, **kwargs):
        raise AssertionError("np.asarray of a lazily read stack")

    monkeypatch.setattr(TiffZStack, "read_planes", capped)
    monkeypatch.setattr(TiffZStack, "__array__", whole, raising=False)
    monkeypatch.setattr(za, "_ZATT_STREAM", "always")
    monkeypatch.setattr(za, "_ZATT_STREAM_SLAB_PLANES", 4)
    got = _run(in_dir, tmp_path / "lazy", modality, prepass_fast, async_write)

    assert reads, "nothing was read lazily"
    assert set(got) == set(ref) and len(ref) >= 6
    assert {k: v for k, v in got.items() if ref[k] != v} == {}


def _stack(tmp_path: Path, vol: np.ndarray, name: str = "v.tif") -> TiffZStack:
    path = tmp_path / name
    tifffile.imwrite(path, vol, compression="zstd", metadata={"axes": "ZYX"})
    return TiffZStack(path)


@pytest.mark.unit
@pytest.mark.parametrize("stride", [1, 2, 3])
def test_streamed_oblique_fit_matches_the_whole_volume_fit(tmp_path, monkeypatch, stride):
    """Test that compute_oblique_z_gain gives the same info and target from slabs as from the array."""
    rng = np.random.default_rng(stride)
    monkeypatch.setattr(za, "_ZATT_STREAM_SLAB_PLANES", 3)
    for trial in range(4):
        shape = (int(rng.integers(9, 30)), int(rng.integers(20, 50)), int(rng.integers(20, 50)))
        zz, _, xx = np.meshgrid(*(np.arange(n) for n in shape), indexing="ij")
        vol = rng.normal(60, 9, size=shape) + 900 * np.exp(-0.05 * (zz + 0.7 * xx))
        vol = np.clip(vol, 0, 65535).astype(np.uint16)
        kwargs = {
            "q_bg": 10.0,
            "q_hi": 99.5,
            "max_gain": 10.0,
            "use_gpu": False,
            "m_x": float(rng.uniform(-1.8, 1.8)),
            "m_y": float(rng.uniform(-0.5, 0.5)),
            "n_t_bins": int(rng.choice([8, 16, 64])),
            "xy_stride": stride,
        }
        ref_info, ref_target = za.compute_oblique_z_gain(vol, **kwargs)
        with _stack(tmp_path, vol, f"v{trial}.tif") as stack:
            got_info, got_target = za.compute_oblique_z_gain(stack, **kwargs)
        assert np.float64(got_target).tobytes() == np.float64(ref_target).tobytes()
        assert set(got_info) == set(ref_info)
        for key, value in ref_info.items():
            np.testing.assert_array_equal(np.asarray(got_info[key]), np.asarray(value), err_msg=f"{trial} {key}")


@pytest.mark.unit
def test_sparse_bead_halos_match_the_dense_bead_mask(tmp_path):
    """Test that the lazy MIP path excludes the same bead halos (touching beads, beads on the border)."""
    pytest.importorskip("scipy")
    rng = np.random.default_rng(5)
    vol = rng.normal(80, 10, size=(19, 57, 43)).clip(0, 60000).astype(np.uint16)
    for cz, cy, cx in [(0, 0, 0), (5, 20, 20), (5, 20, 22), (6, 21, 21), (18, 56, 42), (10, 3, 40), (12, 30, 10)]:
        vol[cz, cy, cx] = 65535
    vol[9:11, 40:43, 5:8] = 65535  # one larger saturated blob
    args = (10.0, 2.0, 60, 2, 16, False, 1, 4)
    ref = za._debris_suppressed_mips(vol, *args, voxel_xy_um=0.145, voxel_z_um=0.3)
    with _stack(tmp_path, vol) as stack:
        got = za._debris_suppressed_mips(stack, *args, voxel_xy_um=0.145, voxel_z_um=0.3)
    np.testing.assert_array_equal(got[0], ref[0])
    np.testing.assert_array_equal(got[1], ref[1])
    assert got[2] == ref[2]


@pytest.mark.unit
def test_sparse_bead_halos_match_the_dense_bead_mask_with_many_specks(tmp_path):
    """Test the grouped per-bead box scan on hundreds of specks, many of them sharing z ranges."""
    pytest.importorskip("scipy")
    rng = np.random.default_rng(11)
    vol = rng.normal(80, 10, size=(23, 71, 67)).clip(0, 60000).astype(np.uint16)
    for cz, cy, cx in zip(rng.integers(0, 23, 400), rng.integers(0, 71, 400), rng.integers(0, 67, 400), strict=True):
        vol[cz, cy, cx] = 65535
    args = (10.0, 2.0, 60, 2, 20, False, 1, 4)
    ref = za._debris_suppressed_mips(vol, *args, voxel_xy_um=0.145, voxel_z_um=0.3)
    with _stack(tmp_path, vol) as stack:
        got = za._debris_suppressed_mips(stack, *args, voxel_xy_um=0.145, voxel_z_um=0.3)
    np.testing.assert_array_equal(got[0], ref[0])
    np.testing.assert_array_equal(got[1], ref[1])
    assert got[2] == ref[2]


@pytest.mark.unit
def test_saturation_threshold_reads_only_the_dtype(tmp_path, monkeypatch):
    """Test that asking a lazy stack for its saturation level does not decode the volume."""
    monkeypatch.setattr(TiffZStack, "__array__", lambda *a, **k: (_ for _ in ()).throw(AssertionError), raising=False)
    with _stack(tmp_path, np.zeros((4, 8, 8), dtype=np.uint16)) as stack:
        assert za.saturation_threshold(stack) == za.saturation_threshold(np.zeros(1, dtype=np.uint16))


@pytest.mark.unit
def test_file_plan_streams_only_a_file_over_the_whole_budget(tmp_path, monkeypatch):
    """Test that a file is read whole (reserving its working set) unless it exceeds the whole budget."""
    vol = np.zeros((6, 10, 10), dtype=np.uint16)
    path = tmp_path / "v.tif"
    tifffile.imwrite(path, vol, compression="zstd")
    need = vol.size * za._ZATT_INRAM_BYTES_PER_VOXEL

    class _Budget:
        total = need

    monkeypatch.setattr(za, "HOST_RAM", _Budget())
    assert za._zatt_file_plan(path) == (need, False)
    _Budget.total = need - 1
    assert za._zatt_file_plan(path) == (max(1, (need - 1) // za._ZATT_SLAB_SHARE), True)
    monkeypatch.setattr(za, "_ZATT_STREAM", "never")
    assert za._zatt_file_plan(path)[1] is False


@pytest.mark.unit
def test_apply_chunk_is_kept_unless_it_cannot_fit_the_budget(monkeypatch):
    """Test that the configured chunk (the TIFF write unit) survives wherever it fits the budget."""
    monkeypatch.setattr(za, "host_ram_budget_bytes", lambda: 64 * 1000 * 6)
    assert za._apply_chunk_planes(64, 1000, 6.0) == 64
    monkeypatch.setattr(za, "host_ram_budget_bytes", lambda: 64 * 1000 * 6 - 1)
    monkeypatch.setattr(za, "_ZATT_STREAM_SLAB_PLANES", 7)
    assert za._apply_chunk_planes(64, 1000, 6.0) == 7
