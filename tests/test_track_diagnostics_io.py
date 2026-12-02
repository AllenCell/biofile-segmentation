"""Unit tests for the impure lineage-QC glue (bfs2.analytics.track_diagnostics_io)."""

from __future__ import annotations

import csv
import os
from pathlib import Path

import numpy as np
import pytest
import tifffile

from bfs2.analytics.track_diagnostics import TrackingConfigSnapshot
from bfs2.analytics.track_diagnostics_io import (
    _scene_tracked_dir,
    classifier_provenance,
    load_link_diagnostics_dump,
    load_tracking_config_snapshot,
    make_true_iou_fn,
    reproducibility_stamp,
)


def _write_params_csv(project_root: Path, rows: list[tuple[str, str]]) -> Path:
    """Write a minimal ``configs/processing_parameters.csv`` with given params."""
    cfg_dir = project_root / "configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    path = cfg_dir / "processing_parameters.csv"
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["Parameter", "Value", "Stage", "Description"])
        for name, value in rows:
            writer.writerow([name, value, "tracking", ""])
    return path


def _write_tracked_tif(tracked_dir: Path, timepoint: int, array: np.ndarray) -> Path:
    """Write a ``*_tracked.tif`` track-id mask for ``timepoint`` under ``tracked_dir``."""
    tracked_dir.mkdir(parents=True, exist_ok=True)
    path = tracked_dir / f"sample_S0_T{timepoint:03d}_tracked.tif"
    tifffile.imwrite(path, array.astype(np.uint16))
    return path


# --------------------------------------------------------------------------- #
# load_tracking_config_snapshot                                               #
# --------------------------------------------------------------------------- #
@pytest.mark.unit
def test_load_tracking_config_snapshot_explicit_radius_overrides_defaults(tmp_path):
    """Explicit µm radius -> source 'config'; real ``track_*`` CSV keys override defaults."""
    _write_params_csv(
        tmp_path,
        [
            # Real processing_parameters.csv parameter names (track_-prefixed; the
            # reconstruction reads the µm radius since the centroids are µm).
            ("track_search_radius_um", "30"),
            ("track_search_radius", "auto"),  # pixel radius is ignored in favor of _um
            ("track_dist_weight_in_cost", "0.1"),
            ("track_size_weight", "0.3"),
            ("track_motion_weight", "0.2"),
            ("track_min_overlap_fraction", "0.07"),
            ("track_max_jump_factor", "2.0"),
            ("track_max_z_step", "8"),
            ("frame_interval_min", "10"),
        ],
    )
    snap = load_tracking_config_snapshot(tmp_path)
    assert snap.search_radius == 30.0
    assert snap.search_radius_source == "config"
    assert snap.dist_weight == 0.1
    assert snap.size_weight == 0.3
    assert snap.motion_weight == 0.2
    assert snap.min_overlap_fraction == 0.07
    assert snap.max_jump_factor == 2.0
    assert snap.max_z_step == 8.0
    assert snap.frame_interval_min == 10.0
    # Not exposed in the CSV -> snapshot defaults stand; z_scale stays 1.0
    # because the analytics centroids are isotropic µm.
    assert snap.z_scale == 1.0
    assert snap.cost_threshold == 1.0
    assert snap.mitosis_cost_threshold == 0.7


@pytest.mark.unit
def test_load_tracking_config_snapshot_auto_radius_falls_back_when_no_masks(tmp_path):
    """Test that a blank µm radius with no masks yields source 'auto' + the fallback."""
    _write_params_csv(tmp_path, [("track_search_radius", "auto")])
    snap = load_tracking_config_snapshot(tmp_path)
    assert snap.search_radius_source == "auto"
    assert snap.search_radius == 20.0  # _DEFAULT_SEARCH_RADIUS fallback


@pytest.mark.unit
def test_resolve_auto_radius_converts_pixels_to_um(tmp_path, monkeypatch):
    """Auto fallback converts the PIXEL estimate to µm via voxel_xy_um."""
    import bfs2.tracking.file_utils as file_utils
    from bfs2.analytics.track_diagnostics_io import _resolve_auto_radius

    monkeypatch.setattr(file_utils, "find_mask_files", lambda _d: ["m0.tif"])
    monkeypatch.setattr(file_utils, "estimate_search_radius", lambda *a, **k: 10.0)

    # 10 px * 0.65 µm/px = 6.5 µm.
    radius = _resolve_auto_radius(tmp_path, {"voxel_xy_um": "0.65"})
    assert radius == pytest.approx(6.5)


@pytest.mark.unit
def test_resolve_auto_radius_unscaled_without_voxel_size(tmp_path, monkeypatch):
    """Without voxel_xy_um the pixel estimate is returned unscaled."""
    import bfs2.tracking.file_utils as file_utils
    from bfs2.analytics.track_diagnostics_io import _resolve_auto_radius

    monkeypatch.setattr(file_utils, "find_mask_files", lambda _d: ["m0.tif"])
    monkeypatch.setattr(file_utils, "estimate_search_radius", lambda *a, **k: 12.0)

    radius = _resolve_auto_radius(tmp_path, {})
    assert radius == pytest.approx(12.0)


@pytest.mark.unit
def test_load_tracking_config_snapshot_missing_csv_uses_defaults(tmp_path):
    """Test that an absent processing_parameters.csv yields the auto-resolved defaults."""
    snap = load_tracking_config_snapshot(tmp_path)
    # Blank/missing radius is treated like "auto".
    assert snap.search_radius_source == "auto"
    assert snap.search_radius == 20.0
    assert snap.dist_weight == 0.03
    assert snap.frame_interval_min == 5.0


# --------------------------------------------------------------------------- #
# make_true_iou_fn                                                            #
# --------------------------------------------------------------------------- #
@pytest.mark.unit
def test_make_true_iou_fn_computes_voxel_iou_across_pair(tmp_path):
    """Test that the factory returns the true voxel IoU of a track across t and t-1."""
    tracked = tmp_path / "tracked" / "sample_S0"
    # Track id 7: t0 occupies columns 0-3, t1 occupies columns 2-5 -> overlap 2 cols.
    prev = np.zeros((1, 4, 6), dtype=np.uint16)
    prev[0, :, 0:4] = 7
    curr = np.zeros((1, 4, 6), dtype=np.uint16)
    curr[0, :, 2:6] = 7
    _write_tracked_tif(tracked, 0, prev)
    _write_tracked_tif(tracked, 1, curr)

    iou_fn = make_true_iou_fn(tmp_path, "S0")
    # intersection = 4 rows * 2 cols = 8; union = 4 * 6 = 24 -> 8/24 = 1/3.
    assert iou_fn(7, 1) == pytest.approx(1.0 / 3.0)


@pytest.mark.unit
def test_make_true_iou_fn_returns_none_when_no_masks(tmp_path):
    """Test that the factory returns None for every key when no tracked masks exist."""
    iou_fn = make_true_iou_fn(tmp_path, "S0")
    assert iou_fn(1, 1) is None


@pytest.mark.unit
def test_make_true_iou_fn_returns_none_for_missing_previous_frame(tmp_path):
    """Test that a timepoint whose t-1 frame is absent yields None (proxy fallback)."""
    tracked = tmp_path / "tracked" / "sample_S0"
    mask = np.zeros((1, 4, 4), dtype=np.uint16)
    mask[0, :, :] = 3
    _write_tracked_tif(tracked, 5, mask)  # only t=5, no t=4
    iou_fn = make_true_iou_fn(tmp_path, "S0")
    assert iou_fn(3, 5) is None


@pytest.mark.unit
def test_make_true_iou_fn_returns_none_for_track_absent_in_both_frames(tmp_path):
    """Test that a track id present in neither frame yields None (empty union)."""
    tracked = tmp_path / "tracked" / "sample_S0"
    _write_tracked_tif(tracked, 0, np.zeros((1, 4, 4), dtype=np.uint16))
    _write_tracked_tif(tracked, 1, np.zeros((1, 4, 4), dtype=np.uint16))
    iou_fn = make_true_iou_fn(tmp_path, "S0")
    assert iou_fn(99, 1) is None


@pytest.mark.unit
def test_make_true_iou_fn_keeps_track_ids_above_65535(tmp_path):
    """Test that a uint32 tracked mask keeps ids > 65535 instead of wrapping them.

    The masks were read through ``load_single_mask``, which narrows to uint16, so
    a run with more than 65535 tracks had id 70000 read back as 4464 and the true
    IoU compared the wrong instances (or none at all).
    """
    tracked = tmp_path / "tracked" / "sample_S0"
    tracked.mkdir(parents=True)
    prev = np.zeros((1, 4, 6), dtype=np.uint32)
    prev[0, :, 0:4] = 70_000
    curr = np.zeros((1, 4, 6), dtype=np.uint32)
    curr[0, :, 2:6] = 70_000
    tifffile.imwrite(tracked / "sample_S0_T000_tracked.tif", prev, photometric="minisblack")
    tifffile.imwrite(tracked / "sample_S0_T001_tracked.tif", curr, photometric="minisblack")

    iou_fn = make_true_iou_fn(tmp_path, "S0")

    # Same geometry as the uint16 pair above: intersection 8, union 24.
    assert iou_fn(70_000, 1) == pytest.approx(1.0 / 3.0)


@pytest.mark.unit
def test_make_true_iou_fn_returns_none_for_an_unreadable_mask(tmp_path):
    """Test that a corrupt tracked TIF degrades to the proxy IoU instead of raising."""
    tracked = tmp_path / "tracked" / "sample_S0"
    _write_tracked_tif(tracked, 0, np.ones((1, 4, 4), dtype=np.uint16))
    (tracked / "sample_S0_T001_tracked.tif").write_bytes(b"not a tiff")

    iou_fn = make_true_iou_fn(tmp_path, "S0")

    assert iou_fn(1, 1) is None


def _write_run(folder: Path, mtime: int, frames: list[np.ndarray]) -> None:
    """A tracking run folder: a LUT for scene ``x_S0`` stamped ``mtime`` and one tracked mask per frame."""
    folder.mkdir(parents=True)
    lut = folder / "object_id_to_track_id.csv"
    lut.write_text("scene_id,timepoint,object_id,track_id,parent_id\nx_S0,0,1,7,\n", encoding="utf-8")
    os.utime(lut, (mtime, mtime))
    for t, frame in enumerate(frames):
        _write_tracked_tif(folder, t, frame)


def _shifted_pair() -> list[np.ndarray]:
    """Track 7 over two frames, shifted by two columns: IoU 8/24."""
    prev = np.zeros((1, 4, 6), dtype=np.uint16)
    prev[0, :, 0:4] = 7
    curr = np.zeros((1, 4, 6), dtype=np.uint16)
    curr[0, :, 2:6] = 7
    return [prev, curr]


@pytest.mark.unit
def test_true_iou_reads_the_masks_of_the_joined_tracking_run(tmp_path):
    """Follow-up 5: the masks come from the run whose LUT the store joins, not the fullest folder.

    The older run holds more frames, so the old "most masks" rule picked it, and its track 7
    is not the joined run's track 7.
    """
    still = np.zeros((1, 4, 6), dtype=np.uint16)
    still[0, :, 0:4] = 7
    old = tmp_path / "tracked" / "a_tracked" / "x_S0"
    new = tmp_path / "tracked" / "b_tracked" / "x_S0"
    _write_run(old, 1_000_000, [*_shifted_pair(), still])
    _write_run(new, 2_000_000, [still, still])

    assert _scene_tracked_dir(tmp_path, "S0") == new
    assert make_true_iou_fn(tmp_path, "S0")(7, 1) == pytest.approx(1.0)


@pytest.mark.unit
def test_true_iou_never_reads_another_runs_masks(tmp_path, caplog):
    """The joined run wrote no tracked masks: no masks (the proxy IoU), and the reason is logged."""
    _write_run(tmp_path / "tracked" / "a_tracked" / "x_S0", 1_000_000, _shifted_pair())
    _write_run(tmp_path / "tracked" / "b_tracked" / "x_S0", 2_000_000, [])

    with caplog.at_level("WARNING", logger="bfs2.analytics.track_diagnostics_io"):
        assert _scene_tracked_dir(tmp_path, "S0") is None
    assert "b_tracked" in caplog.text
    assert make_true_iou_fn(tmp_path, "S0")(7, 1) is None


@pytest.mark.unit
def test_true_iou_never_reads_another_scenes_masks(tmp_path):
    """A scene with no masks of its own does not borrow the fullest folder of another scene."""
    _write_tracked_tif(tmp_path / "tracked" / "sample_S1", 0, np.ones((1, 4, 4), dtype=np.uint16))
    _write_tracked_tif(tmp_path / "tracked" / "sample_S1", 1, np.ones((1, 4, 4), dtype=np.uint16))

    assert _scene_tracked_dir(tmp_path, "S0") is None
    assert _scene_tracked_dir(tmp_path, "S1") == tmp_path / "tracked" / "sample_S1"


@pytest.mark.unit
def test_true_iou_without_a_scene_needs_a_single_joined_run(tmp_path, caplog):
    """With no scene, one joined run answers; with several, a track id is ambiguous and none does."""
    _write_run(tmp_path / "tracked" / "a_tracked" / "x_S0", 1_000_000, _shifted_pair())
    assert _scene_tracked_dir(tmp_path, None) == tmp_path / "tracked" / "a_tracked" / "x_S0"

    other = tmp_path / "tracked" / "a_tracked" / "x_S1"
    _write_run(other, 1_000_000, _shifted_pair())
    (other / "object_id_to_track_id.csv").write_text(
        "scene_id,timepoint,object_id,track_id,parent_id\nx_S1,0,1,7,\n", encoding="utf-8"
    )
    with caplog.at_level("WARNING", logger="bfs2.analytics.track_diagnostics_io"):
        assert _scene_tracked_dir(tmp_path, None) is None
    assert "2 scenes" in caplog.text


# --------------------------------------------------------------------------- #
# load_link_diagnostics_dump                                                  #
# --------------------------------------------------------------------------- #
@pytest.mark.unit
def test_load_link_diagnostics_dump_absent_returns_none(tmp_path):
    """Test that no parquet (no tracked dir) yields None so reconstruction stands alone."""
    assert load_link_diagnostics_dump(tmp_path) is None


@pytest.mark.unit
def test_load_link_diagnostics_dump_present_keys_by_track_and_timepoint(tmp_path):
    """Test that a present parquet is keyed (track_id, timepoint) -> row dict."""
    pd = pytest.importorskip("pandas")
    scene_dir = tmp_path / "tracked" / "sample_S0"
    scene_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "track_id": [1, 1, 2],
            "timepoint": [0, 1, 0],
            "iou": [0.9, 0.8, 0.5],
        }
    ).to_parquet(scene_dir / "track_link_diagnostics.parquet")

    dump = load_link_diagnostics_dump(tmp_path, "S0")
    assert dump is not None
    assert set(dump.keys()) == {(1, 0), (1, 1), (2, 0)}
    assert dump[(1, 1)]["iou"] == pytest.approx(0.8)


# --------------------------------------------------------------------------- #
# classifier_provenance                                                       #
# --------------------------------------------------------------------------- #
class _FakeSource:
    def __init__(self, name):
        self.name = name


class _FakeSources:
    def __init__(self, predictions_name, extra_names, project_root=""):
        self.predictions_name = predictions_name
        self.extra_predictions = tuple(_FakeSource(n) for n in extra_names)
        self.project_root = project_root


class _FakeStore:
    def __init__(self, sources):
        self.sources = sources


@pytest.mark.unit
def test_classifier_provenance_with_predictions_and_extras(tmp_path):
    """Test that primary run + extras + resolved path are returned (F39/F40)."""
    # A real prediction CSV so list_prediction_sources can resolve the path.
    run_dir = tmp_path / "classifier_predictions" / "rf_20260101"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "predictions.csv").write_text("object_id,timepoint,predicted_class\n1,0,mitotic\n", encoding="utf-8")
    name = "classifier_predictions/rf_20260101"

    store = _FakeStore(_FakeSources(name, ["comparison_run"], project_root=tmp_path.as_posix()))
    prov = classifier_provenance(store)
    assert prov["predictions_name"] == name
    assert prov["extra_predictions"] == ["comparison_run"]
    assert prov["predictions_path"] is not None
    assert prov["predictions_path"].endswith("rf_20260101")


@pytest.mark.unit
def test_classifier_provenance_without_predictions_is_all_none(tmp_path):
    """Test that a store with no primary prediction run yields None/empty (noclf path)."""
    store = _FakeStore(_FakeSources(None, [], project_root=tmp_path.as_posix()))
    prov = classifier_provenance(store)
    assert prov == {"predictions_name": None, "predictions_path": None, "extra_predictions": []}


@pytest.mark.unit
def test_classifier_provenance_missing_sources_degrades_gracefully():
    """Test that a store lacking ``sources`` returns an all-None block, not a crash."""

    class _Bare:
        pass

    prov = classifier_provenance(_Bare())
    assert prov == {"predictions_name": None, "predictions_path": None, "extra_predictions": []}


# --------------------------------------------------------------------------- #
# reproducibility_stamp                                                       #
# --------------------------------------------------------------------------- #
@pytest.mark.unit
def test_reproducibility_stamp_shape_and_config_hash_determinism(tmp_path):
    """Test that the stamp carries git/config_hash/version and the hash is deterministic."""
    cfg = TrackingConfigSnapshot(search_radius=25.0)
    stamp = reproducibility_stamp(tmp_path, cfg)
    assert set(stamp.keys()) == {"git", "config_hash", "bfs2_version"}
    assert set(stamp["git"].keys()) == {"commit", "branch", "dirty"}
    # hash_dict returns a 16-char hex digest, stable for the same params.
    assert isinstance(stamp["config_hash"], str)
    assert len(stamp["config_hash"]) == 16
    assert reproducibility_stamp(tmp_path, cfg)["config_hash"] == stamp["config_hash"]
    # A different param yields a different hash.
    other = reproducibility_stamp(tmp_path, TrackingConfigSnapshot(search_radius=99.0))
    assert other["config_hash"] != stamp["config_hash"]


@pytest.mark.unit
def test_reproducibility_stamp_git_none_outside_repo(tmp_path, monkeypatch):
    """Test that git=None degrades gracefully when not in a git checkout."""
    monkeypatch.setattr(
        "bfs2.analytics.track_diagnostics_io.get_git_info",
        lambda _root: {"commit": None, "branch": None, "dirty": False},
    )
    stamp = reproducibility_stamp(tmp_path, TrackingConfigSnapshot(search_radius=10.0))
    assert stamp["git"]["commit"] is None
    assert stamp["git"]["branch"] is None
    assert stamp["git"]["dirty"] is False
