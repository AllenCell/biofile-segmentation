"""Exercise the packaged reviewer through validation, Fire and a real Qt viewer."""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from bfs2.visualization.membrane_review_data import ReviewTable, load_manifest
from bfs2.visualization.membrane_review_launch import (
    MembraneReviewRequest,
    launch_review,
    validate_review,
)


@pytest.fixture
def package(tmp_path):
    source = Path(__file__).resolve().parents[1] / "examples/membrane_review"
    dest = tmp_path / "review"
    shutil.copytree(source, dest)
    return dest


def test_validate_creates_csv_and_detects_corrupt_crop(package):
    csv = package / "new.csv"
    result = validate_review(MembraneReviewRequest(package / "manifest.json", csv))
    assert result.cases == 48 and result.annotations_file == csv
    crop = package / "crops/synthetic_cell.npz"
    crop.write_bytes(crop.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="checksum"):
        validate_review(MembraneReviewRequest(package / "manifest.json", csv))


def test_load_manifest_reads_utf8_whatever_the_locale(package, monkeypatch):
    original = Path.read_text

    def strict(self, encoding=None, errors=None):
        assert encoding == "utf-8", f"read_text({self.name}) fell back to the locale encoding"
        return original(self, encoding=encoding, errors=errors)

    monkeypatch.setattr(Path, "read_text", strict)
    assert load_manifest(package / "manifest.json")["annotation_mode"] == "shared"


def test_validate_rejects_a_perimeter_review_that_is_not_shared(package):
    manifest = package / "manifest.json"
    data = json.loads(manifest.read_text(encoding="utf-8"))
    data["annotation_mode"] = "per_condition"
    manifest.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="annotation_mode: shared"):
        validate_review(MembraneReviewRequest(manifest, package / "new.csv"))
    assert not (package / "new.csv").exists()


def test_fire_routes_real_console_command(package, monkeypatch):
    fire = pytest.importorskip("fire")
    from bfs2.cli_entry import BFS2Console

    # This tests Fire's public console surface, not a direct base-method call.
    result = fire.Fire(BFS2Console(), command=["review-membranes", str(package / "manifest.json"), "--validate"])
    assert result == 0


def test_a_point_slightly_off_the_guide_plane_still_gets_a_cnr_measure(package):
    napari = pytest.importorskip("napari")
    from qtpy.QtWidgets import QApplication

    from bfs2.visualization.membrane_review import MembraneReviewer

    viewer = napari.Viewer(show=False)
    c = MembraneReviewer(viewer, package / "manifest.json", package / "ANNOTATE_PERIMETERS.csv")
    try:
        point = np.array(c.case["anchor_voxel"], dtype=float)
        point[0] += 0.05  # point_changed accepts anything within 0.1 voxel of the guide plane
        c.points.data = np.array([point])
        assert "This edge: raw membrane CNR" in c.feedback.text()
        assert "invalid" not in c.feedback.text().lower() and "error" not in c.feedback.text().lower()
    finally:
        viewer.close()
        QApplication.processEvents()


@pytest.mark.gui
def test_real_viewer_navigation_and_shared_points(package, monkeypatch):
    napari = pytest.importorskip("napari")
    from qtpy.QtCore import Qt
    from qtpy.QtTest import QTest
    from qtpy.QtWidgets import QApplication

    from bfs2.visualization.membrane_review import MembraneReviewer

    viewer = napari.Viewer(show=False)
    c = MembraneReviewer(viewer, package / "manifest.json", package / "ANNOTATE_PERIMETERS.csv")
    try:
        assert c.index == 0 and not c.outlines
        for i in [0, 6, 12, 18]:
            c.points.data = np.array([c.cases[i]["anchor_voxel"]])
            assert c.index == i
        c.toggle_image()
        assert c.table.rows[18]["shared_status"] == "located"
        c.toggle_outlines()
        c.toggle_model()
        c.toggle_selected()
        c.cycle_plane()
        c.target_plane()
        c.notes.setPlainText("real GUI note")
        c.confidence.setCurrentText("high")
        c.set_verdict("ambiguous")
        c.set_verdict("no_visible_boundary")
        c.clear_point()
        c.move_cell(1)
        assert c.index == 24
        c.move_cell(-1)
        assert c.index == 0
        for i in [0, 6, 12]:
            assert c.table.local_point(i, "shared") is not None
        viewer.show()
        QApplication.processEvents()
        canvas = viewer.window._qt_viewer.canvas.native
        canvas.setFocus()
        QTest.keyClick(canvas, Qt.Key_N)
        QApplication.processEvents()
        assert c.index == 1
        QTest.keyClick(canvas, Qt.Key_N, Qt.ShiftModifier)
        QApplication.processEvents()
        assert c.index == 0
        QTest.keyClick(canvas, Qt.Key_N, Qt.AltModifier)
        QApplication.processEvents()
        assert c.index == 24
        before = c.selected_only
        QTest.keyClick(canvas, Qt.Key_F5)
        QApplication.processEvents()
        assert c.selected_only != before
        c.points.data = np.array([c.case["anchor_voxel"]])
        c.toggle_image()
        assert c.table.rows[24]["shared_status"] == "located"
        c.show_case(18)
        assert c.notes.toPlainText() == "real GUI note"
        m = load_manifest(package / "manifest.json")
        reread = ReviewTable(package / "ANNOTATE_PERIMETERS.csv", m["cases"], shared=True)
        assert reread.rows[18]["notes"] == "real GUI note"
    finally:
        viewer.close()
        QApplication.processEvents()


@pytest.mark.gui
def test_launch_uses_same_package_and_returns_after_event_loop(package, monkeypatch):
    napari = pytest.importorskip("napari")

    def run():
        viewer = napari.current_viewer()
        assert viewer is not None and len(viewer.layers) > 0
        viewer.close()

    monkeypatch.setattr(napari, "run", run)
    result = launch_review(MembraneReviewRequest(package / "manifest.json"))
    assert result.cases == 48
