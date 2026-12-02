"""TIFF-folder staging writes BigTIFF once a staged volume can pass 4 GiB.

tifffile writes classic TIFF (32-bit offsets) unless asked for BigTIFF, and
``imwrite`` only switches on its own for uncompressed data. Every staging write
is zstd, so a staged stack whose file crossed 4 GiB raised ``struct.error``
part-way and left the truncated file behind (which a rerun then skipped as
already staged). Files below the limit must keep their classic layout byte for
byte. Skip-if-exists now checks an existing staged file against the source before
trusting it, so such a partial file is staged again.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import tifffile

CROP = {
    "crop_enabled": "true",
    "crop_z_min": "1",
    "crop_z_max": "7",
    "crop_y_min": "2",
    "crop_y_max": "10",
    "crop_x_min": "1",
    "crop_x_max": "9",
}


def _split_z(root: Path) -> tuple[dict, dict[str, np.ndarray]]:
    rng = np.random.default_rng(1)
    planes = [rng.integers(0, 4000, size=(12, 10), dtype=np.uint16) for _ in range(5)]
    root.mkdir()
    for z, plane in enumerate(planes):
        tifffile.imwrite(root / f"S0_T0001_C0_Z{z:03d}.tif", plane)
    return {}, {"C0_T0001": np.stack(planes)}


def _hyperstack(root: Path) -> tuple[dict, dict[str, np.ndarray]]:
    rng = np.random.default_rng(2)
    data = rng.integers(0, 4000, size=(2, 5, 2, 12, 10), dtype=np.uint16)  # TZCYX
    root.mkdir()
    tifffile.imwrite(root / "stack.tif", data, imagej=True, metadata={"axes": "TZCYX"})
    expected = {f"C{c}_T{t + 1:04d}": data[t, :, c] for t in range(2) for c in range(2)}
    return {"tiff_scene_layout": "single_scene"}, expected


def _in_file_channels(root: Path) -> tuple[dict, dict[str, np.ndarray]]:
    rng = np.random.default_rng(3)
    root.mkdir()
    expected = {}
    for i in range(2):
        vol = rng.integers(0, 4000, size=(2, 5, 12, 10), dtype=np.uint16)  # CZYX
        tifffile.imwrite(
            root / f"stitched_TP{100 + i}_stitched.ome.tif",
            vol,
            photometric="minisblack",
            metadata={"axes": "CZYX"},
            ome=True,
        )
        expected.update({f"C{c}_T{100 + i:04d}": vol[c] for c in range(2)})
    return {"tiff_scene_layout": "single_scene"}, expected


def _single_file(root: Path, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    root.mkdir()
    vol = rng.integers(0, 4000, size=(8, 12, 10), dtype=np.uint16)
    tifffile.imwrite(root / "S0_T0001_C0.tif", vol)
    return {"C0_T0001": vol}


def _ome_single_file(root: Path) -> tuple[dict, dict[str, np.ndarray]]:
    return {"voxel_xy_um": "0.5", "voxel_z_um": "1.0"}, _single_file(root, 4)


def _cropped_single_file(root: Path) -> tuple[dict, dict[str, np.ndarray]]:
    expected = _single_file(root, 5)
    return dict(CROP), {k: v[1:7, 2:10, 1:9] for k, v in expected.items()}


LAYOUTS = {
    "split_z": _split_z,
    "hyperstack": _hyperstack,
    "in_file_channels": _in_file_channels,
    "ome_single_file": _ome_single_file,
    "cropped_single_file": _cropped_single_file,
}


def _stage(tmp_path: Path, layout: str) -> tuple[list[Path], dict[str, np.ndarray]]:
    from bfs2.preprocessing.raw_extraction import stage_tiff_folder_to_canonical

    params, expected = LAYOUTS[layout](tmp_path / "acq")
    out = tmp_path / "staged"
    stage_tiff_folder_to_canonical(raw_path=str(tmp_path / "acq"), output_dir=out, params=params)
    staged = sorted(out.rglob("*.tif"))
    assert len(staged) == len(expected), [p.name for p in staged]
    return staged, expected


def _assert_pixels(staged: list[Path], expected: dict[str, np.ndarray]) -> None:
    for path in staged:
        key = next(k for k in expected if path.name.endswith(f"_{k}.tif"))
        np.testing.assert_array_equal(tifffile.imread(path), expected[key])


@pytest.mark.unit
def test_needs_bigtiff_switches_above_tifffiles_own_classic_limit():
    """Test that BigTIFF is chosen exactly above 4 GiB - 32 MiB, like tifffile.imwrite."""
    from bfs2.utils.tiff_writer import BIGTIFF_ABOVE_BYTES, needs_bigtiff

    assert BIGTIFF_ABOVE_BYTES == 2**32 - 2**25
    assert not needs_bigtiff(0)
    assert not needs_bigtiff(BIGTIFF_ABOVE_BYTES)
    assert needs_bigtiff(BIGTIFF_ABOVE_BYTES + 1)
    assert needs_bigtiff(2**40)


@pytest.mark.unit
@pytest.mark.parametrize("layout", sorted(LAYOUTS))
def test_staging_writes_bigtiff_for_a_volume_above_the_limit(tmp_path, monkeypatch, layout):
    """Test that every staging writer honours the BigTIFF limit (lowered here to 0 bytes)."""
    import bfs2.utils.tiff_writer as tiff_writer

    monkeypatch.setattr(tiff_writer, "BIGTIFF_ABOVE_BYTES", 0, raising=False)
    staged, expected = _stage(tmp_path, layout)
    for path in staged:
        with tifffile.TiffFile(path) as tif:
            assert tif.is_bigtiff, path.name
    _assert_pixels(staged, expected)


@pytest.mark.unit
@pytest.mark.parametrize("layout", sorted(LAYOUTS))
def test_staging_keeps_classic_tiff_below_the_limit(tmp_path, layout):
    """Test that a staged volume under the limit is still written as classic TIFF."""
    staged, expected = _stage(tmp_path, layout)
    for path in staged:
        with tifffile.TiffFile(path) as tif:
            assert not tif.is_bigtiff, path.name
    _assert_pixels(staged, expected)


@pytest.mark.slow
def test_staging_a_split_z_stack_past_4_gib_reads_back(tmp_path):
    """Test that a real >4 GiB incompressible stack stages (it raised struct.error before)."""
    from bfs2.preprocessing.raw_extraction import stage_tiff_folder_to_canonical

    n_z, y, x = 560, 2048, 2048  # 4.375 GiB of uint16
    bank = np.random.default_rng(0).integers(0, 65535, size=(4, y, x), dtype=np.uint16)
    src = tmp_path / "acq"
    src.mkdir()
    for z in range(n_z):
        plane = bank[z % 4].copy()
        plane[0, 0] = z
        tifffile.imwrite(src / f"S0_T0001_C0_Z{z:04d}.tif", plane)

    out = tmp_path / "staged"
    stage_tiff_folder_to_canonical(raw_path=str(src), output_dir=out, params={})

    (staged,) = sorted(out.rglob("*.tif"))
    assert staged.stat().st_size > 2**32
    with tifffile.TiffFile(staged) as tif:
        assert tif.is_bigtiff
        assert tif.series[0].shape == (n_z, y, x)
        for z in (0, 1, 300, n_z - 1):
            expected = bank[z % 4].copy()
            expected[0, 0] = z
            np.testing.assert_array_equal(tif.pages[z].asarray(), expected)


def _plain_single_file(root: Path) -> tuple[dict, dict[str, np.ndarray]]:
    return {}, _single_file(root, 6)  # no crop, no OME: staged as a hardlink/copy of the source


def _make_partial(path: Path, keep: float) -> None:
    """Replace ``path`` with its first ``keep`` fraction of bytes, as a write that died leaves it.

    A new file, not a truncation in place: a hardlinked staged file shares its
    inode with the source, which must stay intact.
    """
    data = path.read_bytes()
    path.unlink()
    path.write_bytes(data[: int(len(data) * keep)])


@pytest.mark.unit
@pytest.mark.parametrize("layout", sorted([*LAYOUTS, "plain_single_file"]))
def test_skip_if_exists_restages_a_partial_file_and_keeps_complete_ones(tmp_path, caplog, layout):
    """Test a rerun: a complete staged file is left alone, a partial one is staged again with a warning."""
    from bfs2.preprocessing.raw_extraction import stage_tiff_folder_to_canonical

    make = _plain_single_file if layout == "plain_single_file" else LAYOUTS[layout]
    params, expected = make(tmp_path / "acq")
    out = tmp_path / "staged"
    stage_tiff_folder_to_canonical(raw_path=str(tmp_path / "acq"), output_dir=out, params=params)
    staged = sorted(out.rglob("*.tif"))
    assert len(staged) == len(expected)
    mtimes = {p: p.stat().st_mtime_ns for p in staged}

    stage_tiff_folder_to_canonical(raw_path=str(tmp_path / "acq"), output_dir=out, params=params)
    assert {p: p.stat().st_mtime_ns for p in staged} == mtimes, "a complete staged file was rewritten"

    broken = staged[-1]
    _make_partial(broken, 0.6)
    with caplog.at_level("WARNING"):
        stage_tiff_folder_to_canonical(raw_path=str(tmp_path / "acq"), output_dir=out, params=params)
    _assert_pixels(sorted(out.rglob("*.tif")), expected)
    assert any(broken.name in rec.getMessage() for rec in caplog.records if rec.levelname == "WARNING")
    assert {p: p.stat().st_mtime_ns for p in staged if p != broken} == {p: t for p, t in mtimes.items() if p != broken}
    if layout == "plain_single_file":  # the source behind the hardlink is untouched
        np.testing.assert_array_equal(tifffile.imread(tmp_path / "acq" / "S0_T0001_C0.tif"), expected["C0_T0001"])


@pytest.mark.unit
def test_incomplete_tiff_reason_names_what_is_wrong(tmp_path):
    """Test the check on a complete stack, an interrupted streamed write, a truncation and a wrong shape."""
    from bfs2.utils.tiff_writer import incomplete_tiff_reason, verified_existing_output

    vol = np.random.default_rng(7).integers(0, 4000, size=(9, 16, 12), dtype=np.uint16)
    good = tmp_path / "good.tif"
    tifffile.imwrite(good, vol, compression="zstd")
    assert incomplete_tiff_reason(good) is None and incomplete_tiff_reason(good, vol.shape) is None
    assert "where (8, 16, 12) was expected" in incomplete_tiff_reason(good, (8, 16, 12))

    interrupted = tmp_path / "interrupted.tif"

    def planes():
        for z in range(vol.shape[0]):
            if z == 4:
                raise RuntimeError("write died")
            yield vol[z]

    with pytest.raises(RuntimeError), tifffile.TiffWriter(interrupted) as tw:
        tw.write(planes(), shape=vol.shape, dtype=vol.dtype, compression="zstd")
    assert tifffile.imread(interrupted).shape == (16, 12)  # opens "fine", as one 2-D page
    assert "pages but its stack is built from 1" in incomplete_tiff_reason(interrupted)

    cut = tmp_path / "cut.tif"
    cut.write_bytes(good.read_bytes()[:-50])
    assert incomplete_tiff_reason(cut) is not None
    garbage = tmp_path / "garbage.tif"
    garbage.write_bytes(b"not a tiff")
    assert "does not open cleanly" in incomplete_tiff_reason(garbage)

    assert verified_existing_output(good, vol.shape) and good.exists()
    assert not verified_existing_output(interrupted, vol.shape) and not interrupted.exists()
    assert not verified_existing_output(tmp_path / "missing.tif")
