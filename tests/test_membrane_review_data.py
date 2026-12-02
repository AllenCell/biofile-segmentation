"""Portable membrane-point storage and anisotropic coordinate regression tests."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from bfs2.visualization import membrane_review_data as module


@pytest.fixture
def case():
    return {
        "case_id": "MB01",
        "stack": "F3-H-S00",
        "depth_band": "shallow",
        "cell_depth_um": 25,
        "local_raw_cnr": 4,
        "selection": "test",
        "shape": [100, 50, 60],
        "spacing_um": [0.5, 0.16, 0.16],
        "origin_voxel": [20, 100, 200],
        "anchor_voxel": [10, 20, 30],
        "direction_zyx": [0, 1, 0],
    }


def test_physical_coordinates_and_signed_distance(case):
    d = module.point_fields([10, 25, 33], case)
    assert d["z_voxel"] == 30
    assert d["y_voxel"] == 125
    assert d["x_voxel"] == 233
    assert d["z_um"] == 15
    assert d["y_um"] == 20
    assert d["along_guide_um"] == pytest.approx(0.8)
    assert d["off_guide_um"] == pytest.approx(0.48)
    assert module.point_fields([10, 15, 30], case)["along_guide_um"] == pytest.approx(-0.8)


def test_raw_restored_independent_and_notes_roundtrip(tmp_path, case):
    path = tmp_path / "review.csv"
    table = module.ReviewTable(path, [case])
    table.record(0, "raw", "no_visible_boundary", notes='A, B\n"uncertain"')
    table.record(0, "restored", "located", [10, 25, 33], confidence="high", exposed=True)
    loaded = module.ReviewTable(path, [case])
    assert loaded.rows[0]["raw_status"] == "no_visible_boundary"
    assert loaded.rows[0]["raw_z_voxel"] == ""
    assert loaded.rows[0]["restored_model_outline_seen"] == "yes"
    assert loaded.rows[0]["notes"] == 'A, B\n"uncertain"'
    np.testing.assert_allclose(loaded.local_point(0, "restored"), [10, 25, 33])
    loaded.record(0, "restored", "ambiguous", [10, 25, 33])
    assert loaded.rows[0]["restored_model_outline_seen"] == "yes"
    assert path.with_suffix(".csv.before-review.bak").exists()


def test_outside_crop_and_located_without_point_are_rejected(tmp_path, case):
    table = module.ReviewTable(tmp_path / "review.csv", [case])
    for p in [[-1, 2, 3], [100, 2, 3], [1, np.nan, 3]]:
        with pytest.raises(ValueError):
            table.record(0, "raw", "located", p)
    with pytest.raises(ValueError, match="requires"):
        table.record(0, "raw", "located")
    assert table.rows[0]["raw_status"] == "unreviewed"


def test_external_edit_is_not_silently_overwritten(tmp_path, case):
    path = tmp_path / "review.csv"
    table = module.ReviewTable(path, [case])
    changed = path.read_text().replace("unreviewed", "ambiguous")
    path.write_text(changed)
    with pytest.raises(RuntimeError, match="outside"):
        table.save()
    assert path.read_text() == changed


def test_wrong_csv_case_identity_is_rejected(tmp_path, case):
    path = tmp_path / "review.csv"
    module.ReviewTable(path, [case])
    with pytest.raises(ValueError, match="IDs/order"):
        module.ReviewTable(path, [case | {"case_id": "different"}])


def test_duplicate_case_ids_are_rejected_before_csv_creation(tmp_path, case):
    path = tmp_path / "duplicate.csv"
    with pytest.raises(ValueError, match="Duplicate case IDs"):
        module.ReviewTable(path, [case, case])
    assert not path.exists()


def test_shared_boundary_has_one_point_and_preserves_exposure(tmp_path, case):
    path = tmp_path / "shared.csv"
    table = module.ReviewTable(path, [case], shared=True)
    assert table.conditions == ("shared",)
    table.record(0, "shared", "located", [10, 25, 33], confidence="high", exposed=True)
    loaded = module.ReviewTable(path, [case], shared=True)
    np.testing.assert_allclose(loaded.local_point(0, "shared"), [10, 25, 33])
    assert loaded.rows[0]["shared_confidence"] == "high"
    assert not any(k.startswith(("raw_", "restored_")) for k in loaded.rows[0])
    loaded.record(0, "shared", "located", [10, 26, 33])
    assert loaded.rows[0]["shared_model_outline_seen"] == "yes"
    with pytest.raises(ValueError, match="columns"):
        module.ReviewTable(path, [case])
    with pytest.raises(ValueError, match="Unknown"):
        loaded.record(0, "raw", "located", [10, 25, 33])
