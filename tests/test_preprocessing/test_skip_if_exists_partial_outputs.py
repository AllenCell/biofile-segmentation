"""Skip-if-exists redoes an output that a failed write left behind, in every preprocessing stage.

A write that dies part way (an exception mid-stack, a killed process, a classic
TIFF passing 4 GiB) leaves a file that exists and opens: its IFD chain stops at
the last complete page and tifffile reads the first page as a single 2-D image.
Every stage used to take that for a finished output and skip it, so the partial
stack went downstream. Each test here writes such a file where a stage looks
for its output, reruns the stage with skip-if-exists on, and checks the output
is the full stack again.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import tifffile


def _vol(seed: int, shape=(9, 20, 16)) -> np.ndarray:
    return np.random.default_rng(seed).integers(100, 4000, size=shape).astype(np.uint16)


def _interrupted_write(path: Path, vol: np.ndarray, planes_written: int = 4) -> None:
    """Write ``vol`` to ``path`` the way a dying writer leaves it: only the first planes, chain cut."""

    def planes():
        for z in range(vol.shape[0]):
            if z == planes_written:
                raise RuntimeError("write died")
            yield vol[z]

    path.parent.mkdir(parents=True, exist_ok=True)
    with pytest.raises(RuntimeError), tifffile.TiffWriter(path) as tw:
        tw.write(planes(), shape=vol.shape, dtype=vol.dtype, compression="zstd")
    assert tifffile.imread(path).ndim == 2  # it opens, as one 2-D page


def _assert_full(path: Path, expected: np.ndarray) -> None:
    np.testing.assert_array_equal(tifffile.imread(path), expected)


class _Reader:
    """Stands in for RemoteND2Reader: one scene of a (C, Z, Y, X) acquisition."""

    data = np.stack([_vol(1), _vol(2)])
    num_scenes, num_channels, num_timepoints = 1, 2, 1

    def __init__(self, *_a, **_k) -> None:
        self.num_z, self.height, self.width = self.data.shape[1:]
        self.dtype = self.data.dtype

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> bool:
        return False

    def read_zstack(self, t=0, c=0, s=0, max_workers=None, crop=None, **_k):
        return self.data[c].copy()

    def read_zstack_multichannel(self, t, channels, s=0, max_workers=None, crop=None, **_k):
        return {c: self.data[c].copy() for c in channels}


@pytest.mark.unit
def test_extraction_reextracts_a_partial_stack(tmp_path, monkeypatch):
    """Test extract_scenes_to_tiff: the early-exit gate and the per-file check both reject a partial output."""
    from bfs2.preprocessing import raw_extraction as rx

    monkeypatch.setattr(rx, "RemoteND2Reader", _Reader)
    monkeypatch.setattr(rx, "get_cached_metadata", lambda path: None)
    raw = tmp_path / "acq.nd2"
    raw.write_bytes(b"")
    out = tmp_path / "Raw"
    params = {"channels_to_process": "0,1", "raw_skip_if_exists": "True", "max_workers": "1"}
    rx.extract_scenes_to_tiff(raw, out, params)
    c1 = out / "acq_S0" / "acq_S0_C1_T0001.tif"
    _assert_full(c1, _Reader.data[1])

    _interrupted_write(c1, _Reader.data[1])
    rx.extract_scenes_to_tiff(raw, out, params)
    _assert_full(c1, _Reader.data[1])
    _assert_full(out / "acq_S0" / "acq_S0_C0_T0001.tif", _Reader.data[0])


@pytest.mark.unit
def test_extraction_named_scene_without_a_channel_list_reextracts_a_partial_stack(tmp_path, monkeypatch):
    """Test the early-exit gate for a named scene with no channel list: a partial TIFF is not a finished scene."""
    from bfs2.preprocessing import raw_extraction as rx

    monkeypatch.setattr(rx, "RemoteND2Reader", _Reader)
    monkeypatch.setattr(rx, "get_cached_metadata", lambda path: None)
    raw = tmp_path / "acq.nd2"
    raw.write_bytes(b"")
    out = tmp_path / "Raw"
    params = {"raw_skip_if_exists": "True", "max_workers": "1"}
    rx.extract_scenes_to_tiff(raw, out, params, scenes="0")
    c1 = out / "acq_S0" / "acq_S0_C1_T0001.tif"
    _assert_full(c1, _Reader.data[1])

    _interrupted_write(c1, _Reader.data[1])
    rx.extract_scenes_to_tiff(raw, out, params, scenes="0")
    _assert_full(c1, _Reader.data[1])


@pytest.mark.unit
@pytest.mark.parametrize("multi", [False, True])
def test_extraction_per_file_check_rewrites_a_partial_stack(tmp_path, monkeypatch, multi):
    """Test the per-timepoint extraction tasks directly (single- and multi-channel)."""
    from bfs2.preprocessing import raw_extraction as rx

    monkeypatch.setattr(rx, "RemoteND2Reader", _Reader)
    out = tmp_path / "Raw"
    target = out / "acq_S0" / "acq_S0_C1_T0001.tif"
    _interrupted_write(target, _Reader.data[1])
    common = {
        "raw_path_str": str(tmp_path / "acq.nd2"),
        "raw_path_stem": "acq",
        "output_dir": out,
        "scene_idx": 0,
        "tp": 0,
        "num_scenes": 1,
        "crop_enabled": False,
        "crop_params": {},
        "apply_offset": None,
        "br_image": None,
        "skip_if_exists": True,
    }
    if multi:
        rx._extract_multi_channel_timepoint(channels=[0, 1], **common)
    else:
        rx._extract_single_channel_timepoint(ch=1, **common)
    _assert_full(target, _Reader.data[1])


@pytest.mark.unit
def test_orchestrator_scene_gate_does_not_skip_over_a_partial_stack(tmp_path):
    """Test _scene_preprocessing_complete (behind every _evaluate_scene_skip) with and without a channel list."""
    from bfs2.preprocessing.orchestrator import _scene_preprocessing_complete

    scene = tmp_path / "acq_S0"
    scene.mkdir()
    tifffile.imwrite(scene / "acq_S0_C0_T0001.tif", _vol(3))
    assert _scene_preprocessing_complete(scene, {0}, 1)[0]
    _interrupted_write(scene / "acq_S0_C1_T0001.tif", _vol(4))
    for channels in (None, {0, 1}):
        complete, reason = _scene_preprocessing_complete(scene, channels, 1)
        assert not complete and "acq_S0_C1_T0001.tif" in reason


@pytest.mark.unit
def test_black_reference_and_offset_stages_redo_a_partial_output(tmp_path):
    """Test BR subtraction, the offset stage and the fixed-offset pass, gates and per-file checks."""
    pytest.importorskip("cv2")
    from bfs2.preprocessing import black_reference as br

    in_dir = tmp_path / "Raw" / "acq_S0"
    in_dir.mkdir(parents=True)
    raw = _vol(5)
    raw_file = in_dir / "acq_S0_C0_T0001.tif"
    tifffile.imwrite(raw_file, raw)
    expected = raw - np.uint16(100)

    out = tmp_path / "out_offset"
    br.run_pixel_offset_subtraction(tmp_path / "Raw", out, offset_value=100, workers=1, skip_if_exists=True)
    target = out / "acq_S0" / raw_file.name
    _assert_full(target, expected)
    _interrupted_write(target, expected)
    br.run_pixel_offset_subtraction(tmp_path / "Raw", out, offset_value=100, workers=1, skip_if_exists=True)
    _assert_full(target, expected)

    fixed = tmp_path / "out_fixed"
    _interrupted_write(fixed / raw_file.name, expected)
    br.apply_fixed_offset_to_tiffs(str(in_dir), str(fixed), 100, skip_if_exists=True)
    _assert_full(fixed / raw_file.name, expected)

    br_out = tmp_path / "out_br"
    _interrupted_write(br_out / raw_file.name, expected)
    status, _ = br.process_single_file(raw_file, br_out, in_dir, {"C0": np.full(raw.shape[1:], 100, np.uint16)}, True)
    assert status == "success"
    _assert_full(br_out / raw_file.name, expected)


@pytest.mark.unit
def test_z_attenuation_rewrites_a_partial_output(tmp_path):
    """Test _run_z_normalization: its all-outputs gate and per-file write check."""
    pytest.importorskip("scipy")
    from bfs2.preprocessing import z_attenuation as za

    in_dir = tmp_path / "in"
    in_dir.mkdir()
    for t in range(3):
        tifffile.imwrite(in_dir / f"vol_C1_T{t:04d}.tif", _vol(10 + t), compression="zstd")

    def run(out_dir: Path) -> None:
        za._run_z_normalization(
            params_dict={"channel_count": "1", "ch0_name": "C1"},
            input_dir=str(in_dir),
            output_dir=str(out_dir),
            pattern="*_T*.tif",
            use_gpu=False,
            apply_gain=True,
            write_images=True,
            workers=1,
            save_plots=False,
            skip_if_exists=True,
            csv_name=str(out_dir / "z_time_gains.csv"),
        )

    out = tmp_path / "out"
    run(out)
    target = out / "vol_C1_T0001.tif"
    reference = tifffile.imread(target)
    assert reference.shape == (9, 20, 16)
    _interrupted_write(target, reference)
    run(out)
    _assert_full(target, reference)


@pytest.mark.unit
def test_denoise_skip_checks_do_not_count_a_partial_output(tmp_path):
    """Test enumerate_existing_denoise_outputs(verify=True) and check_denoise_output_exists."""
    from bfs2.preprocessing.denoise import check_denoise_output_exists, enumerate_existing_denoise_outputs

    tifffile.imwrite(tmp_path / "acq_S0_C0_T0001.tif", _vol(20))
    _interrupted_write(tmp_path / "acq_S0_C0_T0002.tif", _vol(21))
    assert enumerate_existing_denoise_outputs(tmp_path, [0]) == {(0, 1), (0, 2)}  # names only
    assert enumerate_existing_denoise_outputs(tmp_path, [0], verify=True) == {(0, 1)}
    assert not check_denoise_output_exists(tmp_path, "0", (1, 2))
    assert check_denoise_output_exists(tmp_path, "0", (1, 1))


@pytest.mark.unit
def test_nuclei_channel_merge_rewrites_a_partial_merged_stack(tmp_path):
    """Test merge_nuclei_channels with overwrite off over a partial merged file."""
    from bfs2.preprocessing.channel_merger import merge_nuclei_channels

    a, b = _vol(30), _vol(31)
    tifffile.imwrite(tmp_path / "acq_S0_C0_T0001.tif", a)
    tifffile.imwrite(tmp_path / "acq_S0_C1_T0001.tif", b)
    (merged,) = merge_nuclei_channels(tmp_path, 0, 1, 5, method="max")
    expected = tifffile.imread(merged)
    _interrupted_write(merged, expected)
    merge_nuclei_channels(tmp_path, 0, 1, 5, method="max")
    _assert_full(merged, expected)
