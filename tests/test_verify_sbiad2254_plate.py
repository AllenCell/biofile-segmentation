"""scripts/verify_sbiad2254_plate.py: a partially mirrored plate still yields a report."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
tifffile = pytest.importorskip("tifffile")

pytestmark = pytest.mark.unit

_SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(_SCRIPTS))
_spec = importlib.util.spec_from_file_location("verify_sbiad2254_plate", _SCRIPTS / "verify_sbiad2254_plate.py")
assert _spec is not None and _spec.loader is not None
verify = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = verify
_spec.loader.exec_module(verify)

import build_sbiad2254_metadata as build  # noqa: E402

_DIR = "PB000137_spher-colo52_HCT116_L1"
_WELLS = ("B02", "B03")


def _entry(well: str, z: int, channel: str) -> dict:
    attrs = {
        "barcode": "PB000137",
        "well_id": well,
        "z_plane": str(z),
        "channel": channel,
        "cmpdname": "dmso",
        "solvent": "dmso",
        "cmpd_conc_um": "0.1",
        "target": "control",
        "pathway": "none",
        "pubchemID": "1",
        "inkey": "K",
        "cell_line": "HCT116",
        "selleckchem_id": "S0",
    }
    return {
        "path": f"spher-colo52/{_DIR}/Well-{well}-z{z}-{channel}.ome.tiff",
        "size": 0,
        "attributes": [{"name": k, "value": v} for k, v in attrs.items()],
        "type": "file",
    }


@pytest.fixture(autouse=True)
def _tiny_images(monkeypatch):
    monkeypatch.setattr(verify, "EXPECTED_YX", (4, 5))


def _mirror(tmp_path: Path) -> tuple[Path, Path]:
    root = tmp_path / "mirror"
    (root / "spher-colo52" / _DIR).mkdir(parents=True)
    entries = [_entry(w, z, ch) for w in _WELLS for z in range(2) for ch in build.CHANNEL_NAMES]
    for e in entries:
        image = np.zeros((4, 5), np.uint16)
        tifffile.imwrite(root / e["path"], image)
        e["size"] = (root / e["path"]).stat().st_size
    (root / "listings").mkdir()
    (root / "listings" / "spher_colo52-FileList.json").write_text(json.dumps(entries), encoding="utf-8")
    (root / "listings" / "spher_colo52-Annotations.json").write_text("[]", encoding="utf-8")
    sites_csv = tmp_path / "sites.csv"
    rc = build.main(
        [
            "--image-root",
            str(root),
            "--wells-out",
            str(tmp_path / "wells.parquet"),
            "--sites-out",
            str(sites_csv),
        ]
    )
    assert rc == 0
    return root, sites_csv


def test_verify_plate_complete_mirror_is_ok(tmp_path):
    root, sites_csv = _mirror(tmp_path)

    report = verify.verify_plate(root, "PB000137", sites_csv, workers=2, sample_sites=2)

    assert report["ok"] is True
    assert report["sampled_site_shapes"] == {"(5, 2, 4, 5)": 2}


def test_verify_plate_with_a_missing_plane_reports_it_instead_of_raising(tmp_path):
    root, sites_csv = _mirror(tmp_path)
    (root / "spher-colo52" / _DIR / "Well-B02-z1-SYTO.ome.tiff").unlink()

    report = verify.verify_plate(root, "PB000137", sites_csv, workers=2, sample_sites=2)

    assert report["ok"] is False
    assert report["missing_or_wrong_size"] == 1
    assert report["site_table_missing_files"] == 1
    assert report["sampled_site_shapes"]["error: FileNotFoundError"] == 1


def test_verify_plate_sampled_site_load_failure_makes_the_report_not_ok(tmp_path, monkeypatch):
    root, sites_csv = _mirror(tmp_path)

    def unreadable(sites, index):
        raise ValueError("planes differ in shape")

    monkeypatch.setattr("bfs2.io.cellpainting_plates.load_site_image", unreadable)

    report = verify.verify_plate(root, "PB000137", sites_csv, workers=2, sample_sites=2)

    assert report["missing_or_wrong_size"] == 0 and report["image_problems"] == 0
    assert report["sampled_site_shapes"] == {"error: ValueError": 2}
    assert report["ok"] is False


def test_open_image_rejects_a_tiff_with_a_second_series_that_imread_would_not_show(tmp_path):
    path = tmp_path / "two_pages.tif"
    plane = np.zeros((4, 5), np.uint16)
    with tifffile.TiffWriter(path) as writer:
        writer.write(plane, contiguous=False)
        writer.write(plane, contiguous=False)
    assert tifffile.imread(path).shape == (4, 5)  # the premise: imread alone sees nothing wrong

    _, problem = verify.open_image(path)

    assert problem is not None and "x2" in problem
