"""QC, outlier, confidence and NULL filter semantics of ``TrackDataStore._where``.

Both QC predicates are FLAGGED predicates: an object is flagged when it is a
size outlier (``size > N * median`` etc.) or belongs to a tracked track shorter
than the minimum length. ``qc_invert=False`` (the "Hide flagged" default) drops
exactly the flagged rows; ``qc_invert=True`` ("Show only flagged") returns
exactly them. A NULL size is never an outlier and an untracked row is never a
short track, so neither predicate can silently drop rows it cannot judge.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from bfs2.analytics.track_data import (
    VOLUME_SENTINEL,
    FilterSpec,
    TrackDataStore,
    discover_sources,
)

VOL = "gpu_volume_um3_C1_nuclei_Crop"


def _make_mixed_project(root: Path) -> Path:
    """One scene with tracked AND untracked objects and a NULL volume.

    Tracked (in the LUT):
    - track 100: 4 timepoints, volumes 10, 10, 30, 30
    - track 200: 4 timepoints, volumes 20, 1000, 40, 40 (1000 is the outlier)
    - track 300: 1 timepoint, volume 25 (short track)

    Untracked (no LUT row, so ``track_id`` is NULL), spanning two timepoints so
    the NULL group itself has 2 distinct timepoints:
    - object 10 at t0 with a NULL volume
    - object 11 at t1 with volume 35

    Non-null volumes sorted: 10, 10, 20, 25, 30, 30, 35, 40, 40, 1000 -> median
    30, so ``2.5 x median = 75`` flags only the 1000 row.
    Confidence: 0.9 for every tracked row except 0.5 on track 300 and 0.6 on
    object 11; object 10 has 0.95.
    """
    feat = root / "features"
    feat.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "scene_id": ["S0"] * 11,
            "timepoint": [0, 1, 2, 3, 0, 1, 2, 3, 0, 0, 1],
            "object_id": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
            VOL: [10.0, 10.0, 30.0, 30.0, 20.0, 1000.0, 40.0, 40.0, 25.0, None, 35.0],
        }
    ).to_parquet(feat / "features.parquet")
    trk = root / "tracked" / "Position_S0"
    trk.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "scene_id": ["Position_S0"] * 9,
            "timepoint": [0, 1, 2, 3, 0, 1, 2, 3, 0],
            "object_id": [1, 2, 3, 4, 5, 6, 7, 8, 9],
            "track_id": [100, 100, 100, 100, 200, 200, 200, 200, 300],
            "parent_id": [-1] * 9,
        }
    ).to_csv(trk / "object_id_to_track_id.csv", index=False)
    cls = root / "classifier_predictions" / "m1"
    cls.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "scene_id": ["S0"] * 11,
            "timepoint": [0, 1, 2, 3, 0, 1, 2, 3, 0, 0, 1],
            "object_id": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
            "predicted_class": ["G1"] * 11,
            "confidence": [0.9] * 8 + [0.5, 0.95, 0.6],
        }
    ).to_csv(cls / "predictions.csv", index=False)
    return root


def _store(tmp_path: Path) -> TrackDataStore:
    return TrackDataStore(discover_sources(_make_mixed_project(tmp_path)))


def _object_ids(store: TrackDataStore, spec: FilterSpec) -> set[int]:
    page = store.get_table_page(["object_id"], spec=spec, limit=1000)
    return {int(v) for v in page["object_id"]}


ALL_OBJECTS = set(range(1, 12))
OUTLIER_RULE = {"outlier_col": VOLUME_SENTINEL, "outlier_factor": 2.5, "outlier_direction": "above"}


@pytest.mark.unit
def test_hide_flagged_never_returns_only_outliers(tmp_path):
    """'Hide flagged' with the outlier rule on drops the outlier and nothing else."""
    store = _store(tmp_path)
    assert _object_ids(store, FilterSpec(**OUTLIER_RULE)) == ALL_OBJECTS - {6}


@pytest.mark.unit
def test_hide_flagged_keeps_null_size_rows(tmp_path):
    """A NULL volume is never an outlier, so 'Hide flagged' keeps object 10."""
    store = _store(tmp_path)
    for direction in ("above", "below", "both"):
        spec = FilterSpec(outlier_col=VOLUME_SENTINEL, outlier_factor=2.5, outlier_direction=direction)
        assert 10 in _object_ids(store, spec), direction


@pytest.mark.unit
def test_show_only_flagged_returns_outliers_and_short_tracks(tmp_path):
    """'Show only flagged' returns the UNION of outliers and short-track rows."""
    store = _store(tmp_path)
    spec = FilterSpec(**OUTLIER_RULE, min_track_length=2, qc_invert=True)
    # Object 6 is the 1000 outlier; object 9 is the 1-timepoint track 300.
    assert _object_ids(store, spec) == {6, 9}


@pytest.mark.unit
def test_min_track_length_drops_short_tracks_in_default_mode(tmp_path):
    """With the outlier rule ALSO on, 'Hide flagged' drops both kinds of flagged rows."""
    store = _store(tmp_path)
    spec = FilterSpec(**OUTLIER_RULE, min_track_length=2)
    assert _object_ids(store, spec) == ALL_OBJECTS - {6, 9}


@pytest.mark.unit
def test_min_track_length_ignores_untracked_rows(tmp_path):
    """Untracked rows (NULL track_id) are never short tracks, in either mode."""
    store = _store(tmp_path)
    hide = _object_ids(store, FilterSpec(min_track_length=2))
    assert hide == ALL_OBJECTS - {9}
    show = _object_ids(store, FilterSpec(min_track_length=2, qc_invert=True))
    assert show == {9}


@pytest.mark.unit
def test_min_track_length_counts_within_filtered_set(tmp_path):
    """Track length is counted over the ordinary-filtered rows (here t0-t1)."""
    store = _store(tmp_path)
    spec = FilterSpec(timepoint_range=(0.0, 1.0), min_track_length=3)
    # Inside t0-t1 every track has at most 2 timepoints, so all tracked rows are
    # short; only the two untracked objects survive.
    assert _object_ids(store, spec) == {10, 11}


@pytest.mark.unit
def test_qc_sql_hide_flagged_wraps_one_coalesced_flag(tmp_path):
    """Both flags are NULL-safe (COALESCE) and combined with OR under one NOT."""
    store = _store(tmp_path)
    where, params = store._where(FilterSpec(scene="S0", **OUTLIER_RULE, min_track_length=2))
    assert where.startswith("scene_key = ? AND NOT (COALESCE(")
    assert where.count("COALESCE(") == 2
    assert ") OR COALESCE(" in where
    assert "track_id IS NOT NULL" in where
    # scene, then factor + the median subquery's scene, then the short-track
    # subquery's scene + length.
    assert params == ["S0", 2.5, "S0", "S0", 2]


@pytest.mark.unit
def test_qc_sql_show_only_flagged_is_not_negated(tmp_path):
    store = _store(tmp_path)
    where, _ = store._where(FilterSpec(track_ids=(200,), min_track_length=4, qc_invert=True))
    assert where.startswith("track_id IN (?) AND (COALESCE(")
    assert "NOT (" not in where


@pytest.mark.unit
def test_qc_mode_without_active_predicates_adds_no_clause(tmp_path):
    """With no QC predicate active, both modes leave every row in place."""
    store = _store(tmp_path)
    assert store._where(FilterSpec()) == ("", [])
    assert store._where(FilterSpec(qc_invert=True)) == ("", [])
    assert _object_ids(store, FilterSpec(qc_invert=True)) == ALL_OBJECTS


@pytest.mark.unit
def test_confidence_upper_bound_applied(tmp_path):
    store = _store(tmp_path)
    where, params = store._where(FilterSpec(confidence_range=(0.0, 0.6)))
    assert where == "confidence BETWEEN ? AND ?"
    assert params == [0.0, 0.6]
    # Track 300 (0.5) and object 11 (0.6) are the only rows at or below 0.6.
    assert _object_ids(store, FilterSpec(confidence_range=(0.0, 0.6))) == {9, 11}
    assert _object_ids(store, FilterSpec(confidence_range=(0.92, 1.0))) == {10}


@pytest.mark.unit
def test_export_outlier_rows_unchanged_after_polarity_fix(tmp_path):
    """The export lists exactly the rows 'Show only flagged' shows for the rule."""
    store = _store(tmp_path)
    df = store.export_outlier_rows(VOLUME_SENTINEL, 2.5, "above")
    assert list(df["object_id"]) == [6]
    assert list(df["value"]) == [pytest.approx(1000.0)]
    below = store.export_outlier_rows(VOLUME_SENTINEL, 2.5, "below")
    # median / 2.5 = 12 -> the two 10.0 rows; the NULL-volume row is never listed.
    assert sorted(below["object_id"]) == [1, 2]
    shown = _object_ids(store, FilterSpec(outlier_col=VOLUME_SENTINEL, outlier_factor=2.5, qc_invert=True))
    assert shown == set(df["object_id"])


def _make_2d_project(root: Path) -> Path:
    """A 2-D table: an area column and no volume column; object 4 is 10x the median."""
    feat = root / "features"
    feat.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "scene_id": ["S0"] * 5,
            "timepoint": [0] * 5,
            "object_id": [1, 2, 3, 4, 5],
            "gpu_area_um2_C1_nuclei": [10.0, 12.0, 11.0, 110.0, None],
        }
    ).to_parquet(feat / "features.parquet")
    return root


@pytest.mark.unit
def test_area_column_used_for_size_rule_in_2d(tmp_path):
    store = TrackDataStore(discover_sources(_make_2d_project(tmp_path)))
    show = FilterSpec(outlier_col=VOLUME_SENTINEL, outlier_factor=2.5, qc_invert=True)
    assert _object_ids(store, show) == {4}
    hide = FilterSpec(outlier_col=VOLUME_SENTINEL, outlier_factor=2.5)
    assert _object_ids(store, hide) == {1, 2, 3, 5}
    # The size column is the area here; the volume column stays absent so volume
    # consumers (division conservation, the volume_um3 alias) stay empty.
    assert store.volume_column() is None
    assert store.size_column() == "gpu_area_um2_C1_nuclei"


@pytest.mark.unit
def test_size_column_prefers_volume(tmp_path):
    store = _store(tmp_path)
    assert store.size_column() == VOL
