"""The segmentation input path holds less host memory and still produces the same arrays.

- seg_memfix input: resize_volume slices the input directly (the old edge padding was never sampled)
  and returns a copy; run_segmentation keeps only the input's shape, so the full-resolution volume is
  freed before Cellpose;
- seg_memfix read: _load_volume_3d reads TIFFs with read_tiff_volume, giving what
  BioImage(reader=bioio_tifffile) gave.

Without the tokens both run the code they replace, unchanged.
"""

from __future__ import annotations

import gc
import math
import sys
import weakref
from types import SimpleNamespace

import numpy as np
import pytest
import tifffile

import bfs2.segmentation.orchestrator as orch


def _same(a, b) -> bool:
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def _resize_volume_before(volume, factor):
    """resize_volume as it was: edge-pad every axis to a multiple of factor, then slice."""
    if factor == 1:
        return volume
    if volume.shape[0] == 1:
        pad_y = math.ceil(volume.shape[1] / factor) * factor - volume.shape[1]
        pad_x = math.ceil(volume.shape[2] / factor) * factor - volume.shape[2]
        v = np.pad(volume, ((0, 0), (0, pad_y), (0, pad_x)), mode="edge") if pad_y or pad_x else volume
        return v[:, ::factor, ::factor]
    pads = [math.ceil(n / factor) * factor - n for n in volume.shape]
    v = np.pad(volume, [(0, p) for p in pads], mode="edge") if any(pads) else volume
    return v[::factor, ::factor, ::factor]


@pytest.mark.unit
@pytest.mark.parametrize("memfix", ["", "input"])
@pytest.mark.parametrize("factor", [1, 2, 3, 4])
@pytest.mark.parametrize("dtype", [np.uint16, np.uint8, np.float32])
def test_resize_volume_equals_the_padded_slicing_it_replaces(monkeypatch, memfix, factor, dtype):
    monkeypatch.setenv("BFS_SEG_MEMFIX", memfix)
    rng = np.random.default_rng(factor)
    for shape in [(1, 7, 9), (1, 8, 8), (5, 7, 9), (6, 8, 10), (7, 13, 4), (2, 1, 3), (9, 9, 9)]:
        volume = (rng.random(shape) * 1000).astype(dtype)
        got = orch.resize_volume(volume, factor)
        assert _same(got, _resize_volume_before(volume, factor)), (shape, factor)
        if factor > 1 and memfix:
            assert got.flags.c_contiguous and not np.shares_memory(got, volume)


@pytest.mark.unit
def test_resize_volume_without_input_token_returns_the_old_view(monkeypatch):
    """seg_memfix input off: an evenly divisible volume comes back as a view of the input, as before."""
    volume = np.arange(4 * 6 * 8, dtype=np.uint16).reshape(4, 6, 8)
    assert np.shares_memory(orch.resize_volume(volume, 2), volume)
    monkeypatch.setenv("BFS_SEG_MEMFIX", "input")
    assert not np.shares_memory(orch.resize_volume(volume, 2), volume)


@pytest.mark.unit
@pytest.mark.parametrize("memfix", ["", "input"])
def test_resize_volume_of_a_non_contiguous_view_equals_the_old_result(monkeypatch, memfix):
    monkeypatch.setenv("BFS_SEG_MEMFIX", memfix)
    base = np.arange(9 * 11 * 13, dtype=np.uint16).reshape(9, 11, 13)
    view = base[1:, ::-1, 2:]
    assert _same(orch.resize_volume(view, 2), _resize_volume_before(view, 2))


# --- _load_volume_3d: read_tiff_volume vs the BioImage path it replaces --------------------------


def _load_before(path):
    """_load_volume_3d's TIFF branch as it was."""
    import bioio_tifffile
    from bioio import BioImage

    volume = np.squeeze(BioImage(str(path), reader=bioio_tifffile.Reader).data)
    return volume[np.newaxis] if volume.ndim == 2 else volume


def _volume(shape, dtype, seed=0):
    rng = np.random.default_rng(seed)
    if np.dtype(dtype).kind == "f":
        return rng.standard_normal(shape).astype(dtype)
    return rng.integers(0, np.iinfo(dtype).max, shape, endpoint=True).astype(dtype)


_LAYOUTS = {
    "zstd-p1-strips": ((6, 37, 41), np.uint16, {"compression": "zstd", "rowsperstrip": 5}),
    "zstd-p2": ((5, 33, 20), np.uint16, {"compression": "zstd", "predictor": True, "rowsperstrip": 7}),
    "uncompressed": ((4, 16, 18), np.uint16, {}),
    "deflate-uint8": ((3, 20, 21), np.uint8, {"compression": "zlib", "rowsperstrip": 3}),
    "lzw-float32": ((4, 12, 15), np.float32, {"compression": "lzw"}),
    "float32-fp-predictor": ((4, 12, 16), np.float32, {"compression": "zlib", "predictor": 3}),
    "bigtiff-zstd": ((3, 17, 19), np.uint16, {"compression": "zstd", "bigtiff": True}),
    "shaped-json-zyx": ((2, 9, 8), np.uint16, {"metadata": {"axes": "ZYX"}}),
    "imagej-zyx": ((5, 10, 12), np.uint16, {"imagej": True, "metadata": {"axes": "ZYX"}}),
    "tiled": ((3, 32, 48), np.uint16, {"tile": (16, 16), "compression": "zstd"}),
    "single-plane": ((1, 14, 15), np.uint16, {}),
    "two-planes": ((2, 5, 6), np.uint16, {"compression": "zstd"}),
    "planar-2d": ((14, 15), np.uint16, {}),
}


@pytest.mark.unit
@pytest.mark.parametrize("memfix", ["", "read"])
@pytest.mark.parametrize("name", sorted(_LAYOUTS))
def test_load_volume_3d_tiff_equals_the_bioimage_path(tmp_path, monkeypatch, name, memfix):
    pytest.importorskip("bioio_tifffile")
    monkeypatch.setenv("BFS_SEG_MEMFIX", memfix)
    shape, dtype, kwargs = _LAYOUTS[name]
    path = tmp_path / f"img_{name}_S0_C1_T0001.tif"
    tifffile.imwrite(str(path), _volume(shape, dtype), photometric="minisblack", **kwargs)
    assert _same(orch._load_volume_3d(path), _load_before(path))


@pytest.mark.unit
@pytest.mark.parametrize("memfix", ["", "read"])
def test_load_volume_3d_ome_tiff_equals_the_bioimage_path(tmp_path, monkeypatch, memfix):
    pytest.importorskip("bioio_tifffile")
    monkeypatch.setenv("BFS_SEG_MEMFIX", memfix)
    path = tmp_path / "img_S0_C1_T0001.ome.tif"
    tifffile.imwrite(str(path), _volume((4, 11, 13), np.uint16), ome=True, metadata={"axes": "ZYX"})
    assert _same(orch._load_volume_3d(path), _load_before(path))


@pytest.mark.unit
def test_load_volume_3d_reads_strip_stacks_in_parallel_not_through_bioio(tmp_path, monkeypatch):
    """seg_memfix read: the fast path runs for the denoised inputs' layout (zstd, predictor 1), and bioio
    is not touched."""
    from bfs2.tracking import file_utils

    monkeypatch.setenv("BFS_SEG_MEMFIX", "read")

    path = tmp_path / "img_S0_C1_T0001.tif"
    volume = _volume((6, 40, 30), np.uint16)
    tifffile.imwrite(str(path), volume, compression="zstd", rowsperstrip=8, photometric="minisblack")
    assert file_utils.strip_stack(path) is not None

    def _no_bioimage(*_a, **_k):
        raise AssertionError("BioImage must not be used for a TIFF")

    monkeypatch.setattr(orch, "BioImage", _no_bioimage)
    assert _same(orch._load_volume_3d(path), volume)


# --- run_segmentation frees the full-resolution input before Cellpose ---------------------------


def _drive_run_segmentation(monkeypatch, tmp_path, params, shape):
    """Run run_segmentation (nuclei only, CPU, Cellpose stubbed) and report the input's liveness at eval."""
    fake_models = SimpleNamespace(CellposeModel=None)
    # The stretch imports cellpose.transforms but, given the ROI values, never calls it.
    monkeypatch.setitem(sys.modules, "cellpose", SimpleNamespace(models=fake_models, transforms=SimpleNamespace()))
    monkeypatch.setitem(sys.modules, "cellpose.models", fake_models)
    monkeypatch.setattr(orch, "read_volume_shape", lambda *a, **k: None)
    monkeypatch.setattr(orch, "set_gpu_device", lambda *a, **k: None)
    monkeypatch.setattr(orch, "make_torch_device", lambda *a, **k: None)
    monkeypatch.setattr(orch, "ensure_expandable_segments", lambda: None, raising=False)  # keep os.environ

    seen: dict = {}

    def _load(_path):
        rng = np.random.default_rng(0)
        volume = rng.integers(100, 200, shape).astype(np.uint16)
        z, y, x = (s // 2 for s in shape)
        volume[z - 3 : z + 3, y - 12 : y + 12, x - 12 : x + 12] = 3000  # one bright colony for ROI detection
        seen["input"] = weakref.ref(volume)
        return volume

    def _eval(model, volume, **kwargs):
        assert volume.dtype == np.float32, "the percentile stretch must have run"
        gc.collect()
        seen["input_alive_at_eval"] = seen["input"]() is not None
        seen["return_flows"] = kwargs.get("return_flows")
        masks = np.zeros(volume.shape, np.uint16)
        masks[tuple(slice(s // 3, s // 3 + 2) for s in volume.shape)] = 1
        return masks, None, None

    monkeypatch.setattr(orch, "_load_volume_3d", _load)
    monkeypatch.setattr(orch, "eval_3d_flows", _eval)
    override = tmp_path / "img_S0_C1_T0001.tif"
    override.write_bytes(b"stub")  # existence check only; _load_volume_3d is stubbed
    base = {
        "seg_run_nuclei": "True",
        "seg_run_cyto": "False",
        "seg_nuclei_method": "3d_flows",
        "seg_use_gpu": "False",
        "seg_anisotropy_override": "True",
        "seg_anisotropy_override_value": "1.0",
        "seg_roi_viz_every_n": "0",
        "seg_gpu_roi": "False",
    }
    nuclei, _, _, _ = orch.run_segmentation(
        raw_path=str(override),
        project_root=str(tmp_path),
        params={**base, **params},
        nuclei_input_override=str(override),
        output_dir_override=str(tmp_path),
        nuclei_cp_model=object(),
    )
    return nuclei, seen


@pytest.mark.unit
@pytest.mark.parametrize(
    "params",
    [
        {"seg_downsample": "2", "seg_roi_enable": "False"},
        {"seg_downsample": "2", "seg_roi_enable": "True"},
        {"seg_downsample": "1", "seg_roi_enable": "True"},
    ],
    ids=["ds2", "ds2-roi", "ds1-roi"],
)
def test_run_segmentation_frees_the_input_before_cellpose(monkeypatch, tmp_path, params):
    shape = (21, 64, 63)
    nuclei, seen = _drive_run_segmentation(monkeypatch, tmp_path, {**params, "seg_memfix": "input"}, shape)
    assert seen["input_alive_at_eval"] is False, "the full-resolution input is still referenced during Cellpose"
    assert seen["return_flows"] is False
    assert nuclei.shape == shape and nuclei.any()


@pytest.mark.unit
def test_run_segmentation_without_input_token_keeps_the_input_as_before(monkeypatch, tmp_path):
    """seg_memfix input off: the full-resolution input stays referenced through Cellpose, as it did."""
    shape = (21, 64, 63)
    nuclei, seen = _drive_run_segmentation(
        monkeypatch, tmp_path, {"seg_downsample": "2", "seg_roi_enable": "True"}, shape
    )
    assert seen["input_alive_at_eval"] is True
    assert nuclei.shape == shape and nuclei.any()


# --- seg_memfix pct: the stretch percentiles -------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize("memfix", ["", "pct"])
@pytest.mark.parametrize("dtype", [np.uint16, np.float32])
def test_stretch_percentiles_equal_np_percentile_with_or_without_pct(monkeypatch, memfix, dtype):
    from bfs2.segmentation import percentile_stretch
    from bfs2.utils import order_stats

    monkeypatch.setenv("BFS_SEG_MEMFIX", memfix)
    streamed: list[int] = []
    real = order_stats.exact_percentiles
    for module in (orch, percentile_stretch):
        monkeypatch.setattr(module, "exact_percentiles", lambda *a, **k: streamed.append(1) or real(*a, **k))
    rng = np.random.default_rng(3)
    volume = (rng.random((5, 30, 40)) * 4000).astype(dtype)
    mask = rng.random((30, 40)) > 0.6
    tissue = volume[:, mask]
    assert orch._stretch_percentiles(volume, 1.0, 99.5, mask) == (
        float(np.percentile(tissue, 1.0)),
        float(np.percentile(tissue, 99.5)),
    )
    assert orch._stretch_percentiles(volume, 0.5, 90.0) == (
        float(np.percentile(volume, 0.5)),
        float(np.percentile(volume, 90.0)),
    )
    assert percentile_stretch._percentile_values(volume, 2.0, 98.0) == (
        float(np.percentile(volume, 2.0)),
        float(np.percentile(volume, 98.0)),
    )
    assert len(streamed) == (3 if memfix else 0)
