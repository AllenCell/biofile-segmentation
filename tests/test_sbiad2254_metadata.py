"""scripts/build_sbiad2254_metadata.py: BioStudies file list -> wells table and LoadData-style site table."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

pytestmark = pytest.mark.unit

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "build_sbiad2254_metadata.py"
_spec = importlib.util.spec_from_file_location("build_sbiad2254_metadata", _SCRIPT)
assert _spec is not None and _spec.loader is not None
build = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(build)

_DIR = "PB000137_spher-colo52_HCT116_L1"


def _entry(well: str, z: int, channel: str, *, cmpd="PD0325901", target="MEK", conc="3") -> dict:
    attrs = {
        "barcode": "PB000137",
        "well_id": well,
        "z_plane": str(z),
        "channel": channel,
        "cmpdname": cmpd,
        "solvent": "dmso",
        "cmpd_conc_um": conc,
        "target": target,
        "pathway": "MAPK",
        "pubchemID": "9826528",
        "inkey": "SUDAHWBOROXANE-SECBINFHSA-N",
        "cell_line": "HCT116",
        "selleckchem_id": "S1036",
    }
    return {
        "path": f"spher-colo52/{_DIR}/Well-{well}-z{z}-{channel}.ome.tiff",
        "size": 1000 + z,
        "attributes": [{"name": k, "value": v} for k, v in attrs.items()],
        "type": "file",
    }


def _listing(wells=(("B02", "PD0325901", "MEK", "3"), ("B03", "dmso", "control", "0.1")), n_z=2) -> list[dict]:
    out = [
        _entry(w, z, ch, cmpd=c, target=t, conc=conc)
        for w, c, t, conc in wells
        for z in range(n_z)
        for ch in build.CHANNEL_NAMES
    ]
    out.append({"path": "results/PB000137/featICF_cells.parquet", "size": 5, "attributes": [], "type": "file"})
    return out


def test_parse_image_entries_keeps_only_plate_images():
    images = build.parse_image_entries(_listing())

    assert len(images) == 2 * 2 * 5
    assert set(images["layout"]) == {"HCT116_L1"}
    assert set(images["channel"]) == set(build.CHANNEL_NAMES)


def test_parse_image_entries_filename_disagreeing_with_annotation_raises():
    entries = _listing()
    entries[0]["attributes"][2]["value"] = "7"  # z_plane says 7, the filename says z0
    with pytest.raises(ValueError, match="disagrees"):
        build.parse_image_entries(entries)


def test_parse_image_entries_unknown_channel_raises():
    with pytest.raises(ValueError, match="unknown channel"):
        build.parse_image_entries([_entry("B02", 0, "DAPI")])


def test_build_wells_one_row_per_well_with_control_flag_and_clean_names():
    olaparib = '"Olaparib (AZD2281, Ku-0059436)"'
    entries = _listing(wells=(("B02", olaparib, "PARP", "3"), ("B03", "dmso", "control", "0.1")))
    wells = build.build_wells(build.parse_image_entries(entries))

    assert wells["Metadata_Plate"].tolist() == ["PB000137", "PB000137"]
    assert wells["Metadata_Well"].tolist() == ["B02", "B03"]
    assert wells["Metadata_cmpdname"].tolist() == ["Olaparib (AZD2281, Ku-0059436)", "dmso"]  # quotes stripped
    assert wells["Metadata_cmpd_conc_um"].tolist() == [3.0, 0.1]
    assert wells["Metadata_is_control"].tolist() == [False, True]
    assert wells["Metadata_cell_line"].tolist() == ["HCT116", "HCT116"]


def test_build_wells_conflicting_annotation_within_a_well_raises():
    entries = _listing()
    entries[3] = _entry("B02", 1, "MITO", target="PARP")  # same well, another target
    with pytest.raises(ValueError, match="different annotations"):
        build.build_wells(build.parse_image_entries(entries))


def test_build_sites_lists_planes_in_numeric_z_order_per_channel(tmp_path):
    images = build.parse_image_entries(_listing(n_z=11))  # z10 sorts before z2 as text
    sites = build.build_sites(images, tmp_path)

    row = sites.iloc[0]
    assert row["Metadata_Source"] == "sbiad2254"
    assert row["Metadata_Site"] == "1"
    assert row["FileName_OrigDNA"].split("|") == [f"Well-B02-z{z}-HOECHST.ome.tiff" for z in range(11)]
    assert row["PathName_OrigMito"] == str(tmp_path / "spher-colo52" / _DIR)
    assert list(sites.columns[5::2]) == [f"FileName_Orig{c}" for c in build.BFS_CHANNEL_ORDER]


def test_build_sites_rejects_a_missing_plane_unless_incomplete_is_allowed(tmp_path):
    entries = [e for e in _listing() if "Well-B03-z1-SYTO" not in e["path"]]
    images = build.parse_image_entries(entries)

    with pytest.raises(ValueError, match="do not hold the same z planes"):
        build.build_sites(images, tmp_path)
    assert len(build.build_sites(images, tmp_path, strict=False)) == 2


def test_main_writes_both_tables_and_the_site_table_loads_through_bfs(tmp_path):
    np = pytest.importorskip("numpy")
    tifffile = pytest.importorskip("tifffile")

    from bfs2.io.cellpainting_plates import load_site_image, read_load_data_csv
    from bfs2.io.plate_metadata import read_perturbation_annotations

    root = tmp_path / "mirror"
    (root / "spher-colo52" / _DIR).mkdir(parents=True)
    for e in _listing():
        if e["path"].endswith(".ome.tiff"):
            tifffile.imwrite(root / e["path"], np.zeros((4, 5), np.uint16))
    listing = tmp_path / "FileList.json"
    listing.write_text(json.dumps(_listing()), encoding="utf-8")
    wells_out, sites_out = tmp_path / "wells.parquet", tmp_path / "sites.csv"

    rc = build.main(
        [
            "--image-root",
            str(root),
            "--listing",
            str(listing),
            "--wells-out",
            str(wells_out),
            "--sites-out",
            str(sites_out),
        ]
    )

    assert rc == 0
    assert len(pd.read_parquet(wells_out)) == 2
    annotations = read_perturbation_annotations(wells_out)
    assert {"Metadata_cmpdname", "Metadata_is_control"} <= set(annotations.columns)
    sites = read_load_data_csv(sites_out)  # every plane file is verified to exist
    assert sites.channels == list(build.BFS_CHANNEL_ORDER)
    assert load_site_image(sites, 0).shape == (5, 2, 4, 5)


def test_main_unknown_plate_exits(tmp_path):
    listing = tmp_path / "FileList.json"
    listing.write_text(json.dumps(_listing()), encoding="utf-8")
    with pytest.raises(SystemExit, match="PB999999"):
        build.main(["--listing", str(listing), "--plates", "PB999999", "--wells-out", str(tmp_path / "w.parquet")])
