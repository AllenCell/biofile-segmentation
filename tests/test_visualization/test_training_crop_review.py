"""Tests for bfs2.visualization.training_crop_review: edit session, review log, and a napari smoke test."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import tifffile

from bfs2.training.crop_ops import TRIM_STEPS
from bfs2.visualization import training_crop_review as tcr

VOXEL = (2.0, 0.26, 0.26)


def _scene():
    shape = (7, 40, 60)
    zz, yy, xx = np.indices(shape)
    lab = np.zeros(shape, np.uint16)
    img = np.full(shape, 50.0, np.float32)
    for k, (cy, cx) in enumerate(((20, 18), (20, 36)), start=1):
        blob = ((zz - 3) / 3.0) ** 2 + ((yy - cy) / 9.0) ** 2 + ((xx - cx) / 9.0) ** 2
        lab[(blob <= 1) & (lab == 0)] = k
        img += 1000 * np.exp(-blob * 2)
    return img.astype(np.uint16), lab


@pytest.mark.unit
def test_key_map_avoids_napari_default_keys():
    plain = {k.upper() for k in tcr.KEY_MAP if "-" not in k}
    assert not plain & tcr.NAPARI_DEFAULT_KEYS
    assert set(tcr.KEY_MAP.values()) >= {"grow", "shrink", "trim", "split", "merge_key", "new_nucleus", "step_back"}


@pytest.mark.unit
def test_grow_then_step_back_restores_and_never_takes_neighbour():
    img, lab = _scene()
    session = tcr.CropEditSession(img, VOXEL)
    grown = session.grow(lab, 1)
    assert grown.labels is not None and ((grown.labels == 1).sum() > (lab == 1).sum())
    assert ((grown.labels == 2) == (lab == 2)).all()
    undone = session.step_back(grown.labels, 1)
    np.testing.assert_array_equal(undone.labels, lab)
    assert session.ops == ["grow 1", "undo 1"]
    assert session.step_back(lab, 1).labels is None


@pytest.mark.unit
def test_missing_label_reports_and_changes_nothing():
    img, lab = _scene()
    session = tcr.CropEditSession(img, VOXEL)
    for outcome in (session.grow(lab, 9), session.shrink(lab, 0), session.trim(lab, 9), session.mark_bad(lab, 9)):
        assert outcome.labels is None and "not in this crop" in outcome.message


@pytest.mark.unit
def test_trim_steps_rise_then_continue_as_shrink():
    img, lab = _scene()
    session = tcr.CropEditSession(img, VOXEL)
    current = lab
    for _ in TRIM_STEPS:
        current = session.trim(current, 1).labels
    assert session.trim_run[1]["step"] == len(TRIM_STEPS) - 1
    after = session.trim(current, 1)
    assert session.ops[-1] == "shrink 1" and 1 not in session.trim_run
    assert (after.labels == 1).sum() < (current == 1).sum()


@pytest.mark.unit
def test_trim_step_back_lowers_the_running_step():
    img, lab = _scene()
    session = tcr.CropEditSession(img, VOXEL)
    once = session.trim(lab, 1).labels
    session.step_back(once, 1)
    assert 1 not in session.trim_run


@pytest.mark.unit
def test_split_merge_and_mark_bad_round_trip():
    img, lab = _scene()
    joined = np.where(lab == 2, 1, lab).astype(np.uint16)
    session = tcr.CropEditSession(img, VOXEL)
    split = session.split(joined, 1)
    assert split.labels is not None and set(np.unique(split.labels)) == {0, 1, 2}
    first = session.merge_key(split.labels, 1)
    assert first.labels is None and session.merge_first == 1
    merged = session.merge_key(split.labels, 2)
    np.testing.assert_array_equal(merged.labels, joined)
    assert merged.select == 1
    assert session.merge(joined, 1, 1).labels is None
    session.mark_bad(joined, 1)
    assert session.bad == {1}


@pytest.mark.unit
def test_split_with_seed_points_uses_them():
    img, lab = _scene()
    joined = np.where(lab == 2, 1, lab).astype(np.uint16)
    session = tcr.CropEditSession(img, VOXEL)
    outcome = session.split(joined, 1, np.array([[3, 20, 18], [3, 20, 36], [0, 0, 0]]))
    assert outcome.labels is not None and outcome.labels[3, 20, 36] == 2 and outcome.labels[3, 20, 18] == 1


@pytest.mark.unit
def test_new_nucleus_and_grow_z_shrink_messages():
    img, lab = _scene()
    session = tcr.CropEditSession(img, VOXEL)
    without_2 = np.where(lab == 2, 0, lab).astype(np.uint16)
    assert session.new_nucleus(without_2, None).labels is None
    assert session.new_nucleus(without_2, (3, 20, 18)).labels is None  # already label 1
    assert session.new_nucleus(without_2, (30, 0, 0)).labels is None  # outside
    new = session.new_nucleus(without_2, (3, 20, 36))
    assert new.labels is not None and new.select == 2 and (new.labels == 2).any()
    grown = session.grow(new.labels, 2)
    assert "new" in grown.message  # no division by an empty first mask
    zgrown = session.grow_z(lab, 1, 0)
    assert zgrown.labels is not None or "nothing to add" in zgrown.message
    tiny = np.zeros((1, 5, 5), np.uint16)
    tiny[0, 2, 2] = 1
    assert tcr.CropEditSession(tiny, VOXEL).shrink(tiny, 1).labels is None


@pytest.mark.unit
def test_review_log_append_last_verdict_and_first_unjudged(tmp_path):
    review_csv = tmp_path / "review.csv"
    review = tcr.load_review(review_csv)
    assert list(review.columns) == tcr.REVIEW_COLUMNS
    review = tcr.append_verdict(review, {"stem": "a", "verdict": "reject", "comment": "x"}, review_csv)
    review = tcr.append_verdict(review, {"stem": "a", "verdict": "accept", "comment": "ok"}, review_csv)
    reread = tcr.load_review(review_csv)
    assert tcr.last_verdict(reread, "a") == ("accept", "ok")
    assert tcr.last_verdict(reread, "b") == ("", "")
    assert tcr.first_unjudged(["a", "b", "c"], reread) == 1
    assert tcr.first_unjudged(["a"], reread) == 0


@pytest.mark.unit
def test_save_draft_writes_edits_and_drops_file_when_undone(tmp_path):
    orig = np.zeros((2, 4, 4), np.uint16)
    path = tcr.edited_path(tmp_path, "s")
    edited = orig.copy()
    edited[0, 1, 1] = 3
    tcr.save_draft(edited, orig, path)
    np.testing.assert_array_equal(tifffile.imread(path), edited)
    tcr.save_draft(orig, orig, path)
    assert not path.exists()


def _candidates(tmp_path):
    img, lab = _scene()
    tifffile.imwrite(tmp_path / "c1.tif", img)
    tifffile.imwrite(tmp_path / "c1_masks.tif", lab)
    tifffile.imwrite(tmp_path / "c1_masks_removed.tif", np.zeros_like(lab))
    tifffile.imwrite(tmp_path / "c1_c1.tif", img)
    tifffile.imwrite(tmp_path / "c2.tif", img)
    tifffile.imwrite(tmp_path / "c2_masks.tif", lab)
    pd.DataFrame(
        {
            "candidate": [1, 2],
            "stem": ["c1", "c2"],
            "t": [5, 6],
            "n_objects": [2, 2],
            "n_division_objects": [0, 1],
            "whole_frame": [True, False],
            "split_labels": ["", ""],
            "spur_voxels_removed": [0, 0],
            "voxel_z_um": [2.0, 2.0],
            "voxel_xy_um": [0.26, 0.26],
        }
    ).to_csv(tmp_path / "candidates.csv", index=False)


@pytest.mark.gui
def test_launch_crop_review_offscreen_edit_autosaves_and_verdict_logs(tmp_path, monkeypatch):
    pytest.importorskip("napari")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    _candidates(tmp_path)
    window = tcr.launch_crop_review(tmp_path, VOXEL, run=False)
    try:
        viewer = window.viewer
        assert "masks" in viewer.layers and "split seeds" in viewer.layers
        viewer.layers["masks"].selected_label = 1
        window.actions["grow"]()
        assert (tmp_path / "c1_masks_edited.tif").exists()
        window.actions["accept"]()
        review = pd.read_csv(tmp_path / "review.csv", keep_default_na=False)
        assert list(review.verdict) == ["accept"] and review.edited[0] == "yes" and review.ops[0] == "grow 1"
        assert window.state["i"] == 1
        window.actions["previous"]()
        assert window.state["i"] == 0
    finally:
        window.timer.stop()
        window.viewer.close()
