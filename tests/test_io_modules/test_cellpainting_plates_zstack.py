"""Cell Painting plate loader: z-stacks stored as one TIFF per plane per channel (S-BIAD2254 layout)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bfs2.io import cellpainting_plates as cpp

tifffile = pytest.importorskip("tifffile")

pytestmark = pytest.mark.unit

_CHANNELS = ("DNA", "ER")
_N_Z = 3


def _plane_name(channel: str, z: int) -> str:
    return f"Well-B02-z{z}-{channel}.ome.tiff"


def _write_planes(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for c, ch in enumerate(_CHANNELS):
        for z in range(_N_Z):
            tifffile.imwrite(folder / _plane_name(ch, z), np.full((4, 5), 100 * c + z, np.uint16))


def _write_load_data(path: Path, folder: Path, z_order: list[int] | None = None) -> None:
    order = z_order or list(range(_N_Z))
    row: dict[str, object] = {
        "Metadata_Source": "sbiad2254",
        "Metadata_Batch": "HCT116_L1",
        "Metadata_Plate": "PB000137",
        "Metadata_Well": "B02",
        "Metadata_Site": 1,
    }
    for ch in _CHANNELS:
        row[f"FileName_Orig{ch}"] = cpp.PLANE_SEPARATOR.join(_plane_name(ch, z) for z in order)
        row[f"PathName_Orig{ch}"] = str(folder)
    pd.DataFrame([row]).to_csv(path, index=False)


def test_read_load_data_csv_lists_planes_in_z_order_and_verifies_each_file(tmp_path):
    _write_planes(tmp_path / "img")
    csv = tmp_path / "load_data.csv"
    _write_load_data(csv, tmp_path / "img")

    sites = cpp.read_load_data_csv(csv, channels=list(_CHANNELS))

    planes = sites.plane_paths(0, "ER")
    assert [Path(p).name for p in planes] == [_plane_name("ER", z) for z in range(_N_Z)]
    (tmp_path / "img" / _plane_name("ER", 2)).unlink()
    with pytest.raises(FileNotFoundError, match="missing"):
        cpp.read_load_data_csv(csv, channels=list(_CHANNELS))


def test_load_site_image_stacks_planes_as_c_z_y_x(tmp_path):
    _write_planes(tmp_path / "img")
    csv = tmp_path / "load_data.csv"
    _write_load_data(csv, tmp_path / "img", z_order=[2, 0, 1])  # the cell's order is the z order

    sites = cpp.read_load_data_csv(csv, channels=list(_CHANNELS))
    image = cpp.load_site_image(sites, 0)

    assert image.shape == (2, _N_Z, 4, 5)
    assert image[0, :, 0, 0].tolist() == [2, 0, 1]
    assert image[1, :, 0, 0].tolist() == [102, 100, 101]


def test_load_site_image_single_plane_is_still_one_z(tmp_path):
    folder = tmp_path / "img"
    folder.mkdir()
    for ch in _CHANNELS:
        tifffile.imwrite(folder / f"{ch}.tif", np.zeros((4, 5), np.uint16))
    table = pd.DataFrame({c: [str(folder / f"{c}.tif")] for c in _CHANNELS}).astype("string")
    sites = cpp.PlateSites(table, list(_CHANNELS))

    assert cpp.load_site_image(sites, 0).shape == (2, 1, 4, 5)


def test_load_site_image_planes_of_different_shape_raise(tmp_path):
    folder = tmp_path / "img"
    folder.mkdir()
    tifffile.imwrite(folder / "a.tif", np.zeros((4, 5), np.uint16))
    tifffile.imwrite(folder / "b.tif", np.zeros((4, 6), np.uint16))
    table = pd.DataFrame({"DNA": [f"{folder / 'a.tif'}{cpp.PLANE_SEPARATOR}{folder / 'b.tif'}"]}).astype("string")

    with pytest.raises(ValueError, match="differ in shape"):
        cpp.load_site_image(cpp.PlateSites(table, ["DNA"]), 0)


def test_write_plate_scenes_writes_one_z_stack_tiff_per_channel(tmp_path):
    _write_planes(tmp_path / "img")
    csv = tmp_path / "load_data.csv"
    _write_load_data(csv, tmp_path / "img")
    sites = cpp.read_load_data_csv(csv, channels=list(_CHANNELS))

    sites_csv = cpp.write_plate_scenes(sites, tmp_path / "Raw", link=True)

    scene = tmp_path / "Raw" / "PB000137_B02_site1_S0"
    for c in range(len(_CHANNELS)):
        stack = tifffile.imread(scene / f"PB000137_B02_site1_S0_C{c}_T0001.tif")
        assert stack.shape == (_N_Z, 4, 5)
        assert stack[:, 0, 0].tolist() == [100 * c + z for z in range(_N_Z)]
    table = pd.read_csv(sites_csv, dtype=str)
    assert table.at[0, "scene_id"] == "PB000137_B02_site1_S0"
    assert table.at[0, "channel_names"] == "DNA,ER"


def test_write_plate_scenes_rerun_replaces_an_existing_z_stack_tiff(tmp_path):
    _write_planes(tmp_path / "img")
    csv = tmp_path / "load_data.csv"
    _write_load_data(csv, tmp_path / "img")
    sites = cpp.read_load_data_csv(csv, channels=list(_CHANNELS))
    stale = tmp_path / "Raw" / "PB000137_B02_site1_S0" / "PB000137_B02_site1_S0_C0_T0001.tif"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"stale")

    cpp.write_plate_scenes(sites, tmp_path / "Raw", link=True)

    assert tifffile.imread(stale).shape == (_N_Z, 4, 5)
