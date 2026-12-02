"""Crop pre-calculation reads reference stacks in z-slabs when they do not fit, with the same coordinates.

The headless crop paths (pre-calculation and extraction-time auto-crop) read the
reference timepoint through ``_read_crop_volumes``: whole when crop detection on
it fits the host-RAM budget, otherwise as ZSlabSources over the open reader. The
coordinates must not depend on which.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("scipy")
pytest.importorskip("skimage")

from bfs2.io.zslab_source import ZSlabSource  # noqa: E402
from bfs2.preprocessing import crop, orchestrator  # noqa: E402
from bfs2.preprocessing import raw_extraction as rx  # noqa: E402
from bfs2.segmentation import roi_streaming as rs  # noqa: E402


def _stack(seed: int, shape=(25, 64, 58)) -> np.ndarray:
    rng = np.random.default_rng(seed)
    zz, yy, xx = np.meshgrid(*(np.arange(n) for n in shape), indexing="ij")
    vol = rng.normal(300, 20, size=shape)
    vol += 1800 * ((((zz - 12) / 7.0) ** 2 + ((yy - 30) / 18) ** 2 + ((xx - 27) / 15) ** 2) < 1)
    return np.clip(vol, 0, 65535).astype(np.uint16)


class _Reader:
    """Stands in for RemoteND2Reader: one scene, channels 0-1 readable, channel 2 broken."""

    data = {0: _stack(0), 1: _stack(1)}
    opened = 0
    largest_read = 0
    num_scenes, num_channels, num_timepoints = 1, 2, 1

    def __init__(self, path, **_kwargs) -> None:
        self.num_z, self.height, self.width = self.data[0].shape
        self.dtype = self.data[0].dtype

    def __enter__(self):
        type(self).opened += 1
        return self

    def __exit__(self, *exc) -> bool:
        type(self).opened -= 1
        return False

    def read_zstack(self, t=0, c=0, s=0, max_workers=None, crop=None):
        assert type(self).opened > 0, "read after the reader was closed"
        if c not in self.data:
            raise OSError(f"channel {c} is unreadable")
        vol = self.data[c]
        z0, z1, y0, y1, x0, x1 = crop if crop is not None else (0, vol.shape[0], 0, vol.shape[1], 0, vol.shape[2])
        type(self).largest_read = max(type(self).largest_read, z1 - z0)
        return vol[z0:z1, y0:y1, x0:x1].copy()

    def read_zstack_multichannel(self, t, channels, s=0, max_workers=None, crop=None):
        return {c: self.read_zstack(t, c, s, crop=crop) for c in channels}


@pytest.mark.unit
@pytest.mark.parametrize("mode", ["never", "always"])
def test_crop_volumes_are_read_whole_or_as_sources_and_skip_a_broken_channel(monkeypatch, mode):
    """Test _read_crop_volumes: arrays or sources by the budget decision, the same voxels, bad extras skipped."""
    import contextlib

    monkeypatch.setattr(crop, "_CROP_STREAM", mode)
    with contextlib.ExitStack() as readers:
        ref, extras, loaded = rx._read_crop_volumes(
            readers,
            open_reader=lambda: _Reader("x.nd2"),
            open_bioimage=None,
            t=0,
            roi_channel=0,
            extra_channels=[2, 1],
            scene=0,
        )
        assert loaded == [1] and len(extras) == 1
        assert isinstance(ref, ZSlabSource) is (mode == "always")
        got = ref.read(0, ref.shape[0]) if isinstance(ref, ZSlabSource) else ref
        np.testing.assert_array_equal(got, _Reader.data[0])
    assert _Reader.opened == 0


@pytest.mark.unit
def test_bioimage_crop_volumes_stream_through_their_dask_arrays(monkeypatch):
    """Test the BioImage branch: a source over get_image_dask_data, opened through the caller's ExitStack."""
    import contextlib

    da = pytest.importorskip("dask.array")

    class _Bio:
        def get_image_dask_data(self, order, C=0, T=0):
            return da.from_array(_Reader.data[C], chunks=(4, -1, -1))

    monkeypatch.setattr(crop, "_CROP_STREAM", "always")
    with contextlib.ExitStack() as readers:
        ref, extras, loaded = rx._read_crop_volumes(
            readers,
            open_reader=None,
            open_bioimage=lambda stack: _Bio(),
            t=0,
            roi_channel=1,
            extra_channels=[],
            scene=0,
        )
    assert isinstance(ref, ZSlabSource) and extras == [] and loaded == []
    np.testing.assert_array_equal(ref.read(3, 9), _Reader.data[1][3:9])
    with pytest.raises(ValueError, match="needs a reader or a BioImage"):
        rx._read_crop_volumes(
            contextlib.ExitStack(), open_reader=None, open_bioimage=None, t=0, roi_channel=0, extra_channels=[], scene=0
        )


@pytest.mark.unit
@pytest.mark.parametrize("dtype", [np.float32, np.uint32, np.int16])
def test_crop_volumes_of_a_dtype_the_counts_cannot_hold_are_read_whole(monkeypatch, dtype):
    """Test that a non 8/16-bit unsigned stack is read whole even above the budget: the streamed path counts values."""
    import contextlib

    da = pytest.importorskip("dask.array")
    vol = _Reader.data[0].astype(dtype)

    class _Bio:
        def get_image_dask_data(self, order, C=0, T=0):
            return da.from_array(vol, chunks=(4, -1, -1))

    class _TypedReader(_Reader):
        data = {0: vol}

    monkeypatch.setattr(crop, "_CROP_STREAM", "always")
    with contextlib.ExitStack() as readers:
        for kw in (
            {"open_reader": None, "open_bioimage": lambda stack: _Bio()},
            {"open_reader": lambda: _TypedReader("x.nd2"), "open_bioimage": None},
        ):
            ref, _, _ = rx._read_crop_volumes(readers, t=0, roi_channel=0, extra_channels=[], scene=0, **kw)
            assert isinstance(ref, np.ndarray) and ref.dtype == dtype
            np.testing.assert_array_equal(ref, vol)


@pytest.mark.unit
def test_precalculated_crop_coordinates_do_not_depend_on_streaming(tmp_path, monkeypatch):
    """Test _precalculate_crop_coords with the reference stacks read whole and in 4-plane slabs."""
    monkeypatch.setattr(rx, "RemoteND2Reader", _Reader)
    monkeypatch.setattr(rs, "_ROI_SLAB_PLANES", 4)
    params = {
        "crop_use_gpu": "false",
        "crop_apply_br": "false",
        "crop_z_detect_channels": "0,1,2",
        "crop_min_roi_y": "20",
        "crop_min_roi_x": "20",
    }
    coords = {}
    for mode in ("never", "always"):
        monkeypatch.setattr(crop, "_CROP_STREAM", mode)
        _Reader.largest_read = 0
        df = pd.DataFrame({"path": [str(tmp_path / "a.nd2")], "scene_index": [0]})
        out = orchestrator._precalculate_crop_coords(df, "path", params, tmp_path / "files.csv")
        coords[mode] = out.loc[
            0, ["crop_z_min", "crop_z_max", "crop_y_min", "crop_y_max", "crop_x_min", "crop_x_max"]
        ].tolist()
        if mode == "always":
            assert _Reader.largest_read <= 4, "a streamed stack was read whole"
    assert coords["always"] == coords["never"]
    assert all(v is not None for v in coords["never"])


@pytest.mark.unit
def test_extraction_auto_crop_does_not_depend_on_streaming(tmp_path, monkeypatch):
    """Test extract_scenes_to_tiff computing its own crop: same coordinates and the same cropped stacks."""
    monkeypatch.setattr(rx, "RemoteND2Reader", _Reader)
    monkeypatch.setattr(rx, "get_cached_metadata", lambda path: None)
    monkeypatch.setattr(rs, "_ROI_SLAB_PLANES", 4)
    raw = tmp_path / "acq.nd2"
    raw.write_bytes(b"")
    results = {}
    for mode in ("never", "always"):
        monkeypatch.setattr(crop, "_CROP_STREAM", mode)
        params = {
            "crop_enabled": "True",
            "crop_use_gpu": "false",
            "crop_apply_br": "false",
            "crop_z_detect_channels": "0,1",
            "crop_min_roi_y": "20",
            "crop_min_roi_x": "20",
            "raw_skip_if_exists": "False",
            "max_workers": "1",
        }
        rx.extract_scenes_to_tiff(raw, tmp_path / mode, params)
        crop_keys = ("crop_z_min", "crop_z_max", "crop_y_min", "crop_y_max", "crop_x_min", "crop_x_max")
        files = {p.name: p.read_bytes() for p in sorted((tmp_path / mode).rglob("*.tif"))}
        results[mode] = ([params.get(k) for k in crop_keys], files)
    assert results["always"][0] == results["never"][0] and None not in results["never"][0]
    assert results["always"][1] == results["never"][1] and len(results["never"][1]) == 2


@pytest.mark.unit
def test_extraction_auto_crop_pairs_extra_channels_with_the_volumes_that_loaded(tmp_path, monkeypatch):
    """Test that a failed extra Z channel does not shift which channel's BR the later volumes get."""
    monkeypatch.setattr(rx, "RemoteND2Reader", _Reader)
    monkeypatch.setattr(rx, "get_cached_metadata", lambda path: None)
    seen = {}

    def fake_br_subtract_and_crop(roi, extras, roi_ch, extra_channels, *args, **kwargs):
        seen["channels"], seen["n_volumes"] = list(extra_channels), len(extras)
        raise RuntimeError("stop after the crop inputs are known")

    monkeypatch.setattr(crop, "br_subtract_and_crop", fake_br_subtract_and_crop)
    raw = tmp_path / "acq.nd2"
    raw.write_bytes(b"")
    params = {
        "crop_enabled": "True",
        "crop_z_detect_channels": "0,2,1",
        "raw_skip_if_exists": "False",
        "max_workers": "1",
    }
    with pytest.raises(ValueError, match="stop after the crop inputs are known"):
        rx.extract_scenes_to_tiff(raw, tmp_path / "out", params)
    assert seen == {"channels": [1], "n_volumes": 1}  # channel 2 is unreadable and was skipped


@pytest.mark.unit
def test_extraction_auto_crop_failure_raises_instead_of_writing_full_frame(tmp_path, monkeypatch):
    """Test that a failed crop detection stops extraction rather than writing uncropped stacks into Raw_Crop."""
    monkeypatch.setattr(rx, "RemoteND2Reader", _Reader)
    monkeypatch.setattr(rx, "get_cached_metadata", lambda path: None)

    def gpu_unavailable(*args, **kwargs):
        raise RuntimeError("cudaErrorNoDevice: no CUDA-capable device is detected")

    monkeypatch.setattr(crop, "br_subtract_and_crop", gpu_unavailable)
    raw = tmp_path / "acq.nd2"
    raw.write_bytes(b"")
    params = {"crop_enabled": "True", "raw_skip_if_exists": "False", "max_workers": "1"}
    with pytest.raises(ValueError, match="cudaErrorNoDevice.*crop_use_gpu=False"):
        rx.extract_scenes_to_tiff(raw, tmp_path / "out", params)
    assert not list((tmp_path / "out").rglob("*.tif"))


@pytest.mark.unit
@pytest.mark.parametrize(
    ("row_br", "params_br", "expected"),
    [
        ("row_br.nd2", "global_br.nd2", "row_br.nd2"),  # the file list's row wins, as in preprocessing
        ("", "global_br.nd2", "global_br.nd2"),  # an empty row means the run's global setting
        ("row_br.nd2", "", "row_br.nd2"),
    ],
    ids=["row_over_params", "blank_row", "no_params"],
)
def test_extraction_auto_crop_takes_the_file_lists_br_path_before_the_runs(
    tmp_path, monkeypatch, row_br, params_br, expected
):
    """Test the auto-crop detects its box with the black reference the file list assigns to the file."""
    monkeypatch.setattr(rx, "RemoteND2Reader", _Reader)
    monkeypatch.setattr(rx, "get_cached_metadata", lambda path: None)
    seen = {}

    def fake_br_subtract_and_crop(roi, extras, roi_ch, extra_channels, br_path, *args, **kwargs):
        seen["br_path"] = br_path
        raise RuntimeError("stop after the crop inputs are known")

    monkeypatch.setattr(crop, "br_subtract_and_crop", fake_br_subtract_and_crop)
    raw = tmp_path / "acq.nd2"
    raw.write_bytes(b"")
    file_list = tmp_path / "files.csv"
    row = str(tmp_path / row_br) if row_br else ""
    pd.DataFrame({"path": [str(raw)], "scene_index": [0], "br_path": [row]}).to_csv(file_list, index=False)
    params = {
        "crop_enabled": "True",
        "file_list_csv": str(file_list),
        "br_path": str(tmp_path / params_br) if params_br else "",
        "raw_skip_if_exists": "False",
        "max_workers": "1",
    }
    with pytest.raises(ValueError, match="stop after the crop inputs are known"):
        rx.extract_scenes_to_tiff(raw, tmp_path / "out", params)
    assert seen == {"br_path": str(tmp_path / expected)}


class _TwoSceneReader(_Reader):
    num_scenes = 2


@pytest.mark.unit
@pytest.mark.parametrize(
    ("columns", "scene", "expected"),
    [
        # Scene 1's own row, not the file's first row (scene 0's).
        ({"scene_index": [0, 1], "br_path": ["ref_a.nd2", "ref_b.nd2"]}, "1", "ref_b.nd2"),
        # Scene 1's row assigns none, or there is no row for scene 1: the run's setting, not scene 0's.
        ({"scene_index": [0, 1], "br_path": ["ref_a.nd2", ""]}, "1", "global_br.nd2"),
        ({"scene_index": [0], "br_path": ["ref_a.nd2"]}, "1", "global_br.nd2"),
        # Among numbered rows a blank scene index is scene 0, as for the crop coordinates.
        ({"scene_index": [None, 1], "br_path": ["ref_a.nd2", "ref_b.nd2"]}, "0", "ref_a.nd2"),
        # ... but a word is not blank: an "all" row next to numbered ones is not scene 0's.
        ({"scene": ["all", 0, 1], "br_path": ["ref_all.nd2", "ref_a.nd2", "ref_b.nd2"]}, "0", "ref_a.nd2"),
        # Rows that name no scene number (a legacy per-file list) apply to every scene of the file.
        ({"br_path": ["ref_a.nd2"]}, "1", "ref_a.nd2"),
        ({"scene": ["all"], "br_path": ["ref_a.nd2"]}, "1", "ref_a.nd2"),
    ],
    ids=[
        "scene_row",
        "blank_scene_row",
        "no_scene_row",
        "blank_index_is_scene_0",
        "word_is_not_scene_0",
        "per_file_row",
        "all_scenes_row",
    ],
)
def test_extraction_auto_crop_takes_the_br_path_of_the_scene_it_crops(tmp_path, monkeypatch, columns, scene, expected):
    """Test the auto-crop of a scene detects its box with that scene's black reference, else the run's."""
    monkeypatch.setattr(rx, "RemoteND2Reader", _TwoSceneReader)
    monkeypatch.setattr(rx, "get_cached_metadata", lambda path: None)
    seen = {}

    def fake_br_subtract_and_crop(roi, extras, roi_ch, extra_channels, br_path, *args, **kwargs):
        seen["br_path"] = br_path
        raise RuntimeError("stop after the crop inputs are known")

    monkeypatch.setattr(crop, "br_subtract_and_crop", fake_br_subtract_and_crop)
    raw = tmp_path / "acq.nd2"
    raw.write_bytes(b"")
    file_list = tmp_path / "files.csv"
    rows = {**columns, "br_path": [str(tmp_path / name) if name else "" for name in columns["br_path"]]}
    pd.DataFrame({"path": [str(raw)] * len(rows["br_path"]), **rows}).to_csv(file_list, index=False)
    params = {
        "crop_enabled": "True",
        "file_list_csv": str(file_list),
        "br_path": str(tmp_path / "global_br.nd2"),
        "raw_skip_if_exists": "False",
        "max_workers": "1",
    }
    with pytest.raises(ValueError, match="stop after the crop inputs are known"):
        rx.extract_scenes_to_tiff(raw, tmp_path / "out", params, scenes=scene)
    assert seen == {"br_path": str(tmp_path / expected)}
