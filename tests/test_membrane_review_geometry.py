"""Shared perimeter navigation, physical geometry and native-pixel sampling."""

import numpy as np
import pytest

from bfs2.visualization import membrane_review_data as storage
from bfs2.visualization import membrane_review_geometry as geometry


def case_and_mask():
    yy, xx = np.mgrid[:100, :100]
    m = np.zeros((3, 100, 100), dtype=np.uint16)
    m[1] = ((yy - 50) ** 2 + (xx - 50) ** 2 < 20**2).astype(np.uint16)
    c = {
        "case_id": "test",
        "gt_label": 1,
        "anchor_voxel": [1, 50, 70],
        "spacing_um": [0.5, 0.1625, 0.1625],
        "shape": list(m.shape),
        "origin_voxel": [10, 100, 200],
        "stack": "test",
        "depth_band": "shallow",
        "cell_depth_um": 5,
        "local_raw_cnr": 1,
        "selection": "all",
    }
    return c, m


def test_perimeter_all_angles_and_plane_repair():
    c, m = case_and_mask()
    c["anchor_voxel"][0] = 0
    rays = geometry.perimeter_cases(c, m)
    assert len(rays) == 24
    assert [r["angle_deg"] for r in rays] == list(range(0, 360, 15))
    assert all(r["centre_voxel"][0] == 1 for r in rays)
    assert all(r["reference_ray_exits"] == 1 for r in rays)
    assert all(r["plane_change_reason"] != "unchanged" for r in rays)
    assert geometry.nearest_guide([1, 50, 70], rays) == 0
    assert geometry.nearest_guide([1, 70, 50], rays) == 6


def test_shared_perimeter_points_keep_other_guides_and_roundtrip(tmp_path):
    c, m = case_and_mask()
    rays = geometry.perimeter_cases(c, m)
    table = storage.ReviewTable(tmp_path / "test.csv", rays, shared=True)
    table.record(0, "shared", "located", [1, 50.25, 69.75], notes="neighbor is wrong")
    table.record(6, "shared", "located", [1, 70.125, 50])
    table.record(1, "shared", "no_visible_boundary", notes="broad")
    reopened = storage.ReviewTable(tmp_path / "test.csv", rays, shared=True)
    np.testing.assert_allclose(reopened.local_point(0, "shared"), [1, 50.25, 69.75])
    assert reopened.rows[0]["notes"] == "neighbor is wrong"
    assert reopened.rows[1]["shared_status"] == "no_visible_boundary"
    assert reopened.rows[6]["shared_status"] == "located"
    with pytest.raises(ValueError, match="outside"):
        reopened.record(2, "shared", "located", [1, -1, 50])


def test_membrane_cnr_uses_native_pixels_and_is_invariant_to_intensity_units():
    rng = np.random.default_rng(41)
    a = rng.normal(100, 5, (3, 80, 80))
    a[:, :, 39:42] += 40
    r = geometry.membrane_line_cnr(a, [1, 40, 40], [0, 0, 1], [0.5, 0.1625, 0.1625])
    b = geometry.membrane_line_cnr(a * 4 + 1000, [1, 40, 40], [0, 0, 1], [0.5, 0.1625, 0.1625])
    assert r["status"] == "measured"
    assert 5 < r["membrane_line_cnr"] < 12
    assert r["signal_pixels"] == 27
    assert r["membrane_line_cnr"] == pytest.approx(b["membrane_line_cnr"])
    assert geometry.membrane_line_cnr(a, [1, 2, 2], [0, 0, 1], [0.5, 0.1625, 0.1625])["status"] == "crop_edge"
    flat = geometry.membrane_line_cnr(np.ones_like(a), [1, 40, 40], [0, 0, 1], [0.5, 0.1625, 0.1625])
    assert "zero_noise" in flat["status"] and np.isnan(flat["membrane_line_cnr"])


def test_napari_prechange_events_do_not_save_old_point():
    from types import SimpleNamespace

    from bfs2.visualization import membrane_review as viewer

    controller = object.__new__(viewer.MembraneReviewer)
    controller.busy = False
    # No points/table attached: pre-events must return before touching either.
    for action in ["changing", "adding", "removing"]:
        controller.point_changed(SimpleNamespace(action=action))
