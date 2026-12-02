"""Unit tests for the Data Viewer KPI engine (bfs2/analytics/viewer_kpis.py)."""

from __future__ import annotations

import logging
import math
import statistics
from pathlib import Path
from types import SimpleNamespace

import duckdb
import pandas as pd
import pytest

from bfs2.analytics import viewer_kpis as vk
from bfs2.analytics.track_data import FilterSpec, TrackDataStore, discover_sources

VOL = "gpu_volume_um3_C1_nuclei_Crop"


def _rel(df: pd.DataFrame, **kw) -> vk.FilteredRelation:
    con = duckdb.connect()
    con.register("src", df)
    con.execute("CREATE TABLE merged AS SELECT * FROM src")
    con.unregister("src")
    return vk.FilteredRelation(con, "merged", **kw)


def _cards(cards: list[vk.KpiCard]) -> dict[str, vk.KpiCard]:
    return {c.key: c for c in cards}


# ---------------------------------------------------------------- fixtures
def _tracked_frame() -> pd.DataFrame:
    """One scene, timepoints 1-4. Parents are written on a track's first row only (as tracking does).

    T1 1-4 (full movie, parent -1), T2 1-2 -> daughters T3, T4 (3-4); T5 1-3 -> daughters T6, T7 (4);
    T8 1-2 -> single child T9 (3-4, a continuation); one untracked object at t2.
    """
    tracks = {1: (1, 4, -1), 2: (1, 2, None), 3: (3, 4, 2), 4: (3, 4, 2), 5: (1, 3, None)}
    tracks |= {6: (4, 4, 5), 7: (4, 4, 5), 8: (1, 2, None), 9: (3, 4, 8)}
    rows = []
    oid = 0
    for tid, (a, b, parent) in tracks.items():
        for tp in range(a, b + 1):
            oid += 1
            rows.append(
                {
                    "scene_key": "S0",
                    "timepoint": tp,
                    "object_id": oid,
                    "track_id": tid,
                    "parent_id": parent if tp == a else None,
                    VOL: 100.0 + 10 * tp,
                    "predicted_class": "mitotic" if tid in (6, 7) else "interphase",
                    "confidence": 0.5 if tid == 9 else 0.9,
                }
            )
    rows.append(
        {
            "scene_key": "S0",
            "timepoint": 2,
            "object_id": 99,
            "track_id": None,
            "parent_id": None,
            VOL: None,
            "predicted_class": None,
            "confidence": None,
        }
    )
    df = pd.DataFrame(rows)
    df["track_id"] = df["track_id"].astype("Int64")
    df["parent_id"] = df["parent_id"].astype("Int64")
    return df


def _plate_frame(counts=(10, 20, 30, 40)) -> pd.DataFrame:
    """Scenes S0..S3 holding ``counts`` objects; volume = 100*(scene+1) + object index."""
    rows = []
    for s, n in enumerate(counts):
        for i in range(n):
            rows.append(
                {
                    "scene_key": f"S{s}",
                    "timepoint": 1,
                    "object_id": i,
                    VOL: 100.0 * (s + 1) + i,
                    "marker": float(i % 10) + s,
                    "predicted_class": "apoptotic" if i % 5 == 0 else "interphase",
                    "confidence": 0.9,
                }
            )
    return pd.DataFrame(rows)


def _well_frame() -> pd.DataFrame:
    """Two wells with two sites (scenes) each, a NULL-valued object and a constant plate."""
    rows = []
    layout = {"S0": "A01", "S1": "A01", "S2": "B02", "S3": "B02"}
    values = {"S0": [1.0, 2.0, 3.0], "S1": [10.0, 20.0], "S2": [5.0, 7.0], "S3": [6.0, 8.0, 100.0, None]}
    labels = {"S0": ["p", "n", "p"], "S1": ["n", "n"], "S2": ["p", "p"], "S3": ["n", "p", "n", None]}
    for scene, vals in values.items():
        for i, v in enumerate(vals):
            rows.append(
                {
                    "Metadata_Plate": "P1",
                    "Metadata_Well": layout[scene],
                    "scene_key": scene,
                    "value": v,
                    "label": labels[scene][i],
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- pure statistics
@pytest.mark.unit
def test_cv_matches_sample_sd_over_mean():
    assert vk.cv([10, 20, 30, 40]) == pytest.approx(statistics.stdev([10, 20, 30, 40]) / 25)


@pytest.mark.unit
@pytest.mark.parametrize("values", [[], [5.0], [None, 3.0], [-1.0, 1.0], [float("nan"), 2.0]])
def test_cv_degenerate_inputs_return_none(values):
    assert vk.cv(values) is None


@pytest.mark.unit
def test_z_prime_hand_computed():
    # means 11 and 2, sample SDs sqrt(2) each: 1 - 3 * 2*sqrt(2) / 9.
    assert vk.z_prime([10, 12], [1, 3]) == pytest.approx(1 - 3 * 2 * math.sqrt(2) / 9)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("pos", "neg", "expected"),
    [([1.0], [0.0, 1.0], None), ([1.0, 2.0], [], None), ([1.0, 3.0], [3.0, 1.0], None), ([5.0, 5.0], [1.0, 1.0], 1.0)],
)
def test_z_prime_degenerate_inputs_never_crash(pos, neg, expected):
    assert vk.z_prime(pos, neg) == expected


@pytest.mark.unit
def test_doubling_time_growth():
    assert vk.doubling_time(100, 200, 60.0) == pytest.approx(60.0)
    assert vk.doubling_time(100, 400, 60.0) == pytest.approx(30.0)


@pytest.mark.unit
@pytest.mark.parametrize(("n0", "n1", "dt"), [(100, 200, None), (100, 100, 60.0), (200, 100, 60.0), (0, 10, 60.0)])
def test_doubling_time_none_without_interval_or_growth(n0, n1, dt):
    assert vk.doubling_time(n0, n1, dt) is None


@pytest.mark.unit
def test_formatters():
    assert vk._fmt_num(392.6) == "392.6"
    assert vk._fmt_num(12.6285) == "12.6"
    assert vk._fmt_num(1.1614) == "1.16"
    assert vk._fmt_num(0.12345) == "0.123"
    assert vk._fmt_num(9815.0) == "9,815"
    assert vk._fmt_num(123456.0) == "1.23e+05"
    assert vk._fmt_num(None) == "—"
    assert vk._fmt_pct(0.38333) == "38.3%"
    assert vk._fmt_minutes(5.0) == "5.0 min"
    assert vk._fmt_minutes(59.0) == "59 min"
    assert vk._fmt_minutes(672.0) == "11.2 h"
    assert vk._fmt_minutes(None) == "—"
    assert [vk._cv_tone(v) for v in (None, 0.2, 0.31)] == ["default", "default", "warn"]
    assert [vk._z_tone(z) for z in (None, 0.7, 0.2, -1.0)] == ["default", "ok", "warn", "bad"]


# ---------------------------------------------------------------- inputs
@pytest.mark.unit
@pytest.mark.parametrize("name", ["merged; DROP TABLE x", "1abc", "", "a.b.c", 'merged"'])
def test_filtered_relation_rejects_unsafe_relation_names(name):
    with pytest.raises(ValueError, match="Invalid relation name"):
        vk.FilteredRelation(None, name)


@pytest.mark.unit
def test_filtered_relation_narrowed_ands_clauses_and_params():
    rel = _rel(_plate_frame(), where="scene_key = ?", params=["S1"])
    narrowed = rel.narrowed(f'"{VOL}" > ?', [210.0])
    sql, params = narrowed.select("COUNT(*)")
    assert params == ["S1", 210.0]
    assert narrowed.fetchall(sql, params)[0][0] == 9
    assert narrowed.scope_where == rel.scope_where
    assert vk.FilteredRelation(rel.con, "merged").narrowed("TRUE").where == "TRUE"


@pytest.mark.unit
def test_quoted_columns_survive_quotes_and_spaces():
    df = pd.DataFrame({'odd "name"': [1.0, 2.0, 3.0], "scene_key": ["S0", "S0", "S1"]})
    rel = _rel(df)
    out = vk.box_summary(rel, 'odd "name"', ["scene_key"])
    assert list(out["n"]) == [2, 1]
    with pytest.raises(ValueError, match="Invalid column name"):
        vk._q("")


@pytest.mark.unit
def test_kpi_settings_parsing_and_round_trip():
    s = vk.KpiSettings(
        marker="m",
        threshold="12.5",
        above=False,
        controls=vk.ControlSpec(negative=(" S0 ", ""), positive=("S3",), column="scene_key"),
        z_metric="class_pct",
        focus_class="mitotic",
    )
    assert s.threshold == 12.5
    assert s.controls.negative == ("S0",)
    assert vk.KpiSettings.from_dict(s.to_dict()) == s
    assert vk.KpiSettings.from_dict(None) == vk.KpiSettings()
    assert vk.KpiSettings(threshold=" auto_neg_p99 ").threshold == vk.AUTO_NEG_P99
    assert vk.KpiSettings(threshold="", marker=" ", focus_class="").to_dict()["marker"] is None
    assert vk.KpiSettings.from_dict({"z_metric": None, "unknown": 1}).z_metric == "median_y"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("kw", "match"),
    [
        ({"threshold": "high"}, "neither a number"),
        ({"threshold": float("inf")}, "finite"),
        ({"z_metric": "mean"}, "z_metric"),
    ],
)
def test_kpi_settings_rejects_bad_values(kw, match):
    with pytest.raises(ValueError, match=match):
        vk.KpiSettings(**kw)


@pytest.mark.unit
def test_column_roles_keys_include_the_dataset():
    roles = vk.ColumnRoles(group="Metadata_Well", dataset="dataset_id")
    assert roles.group_col == "Metadata_Well"
    assert roles.group_keys == ["dataset_id", "Metadata_Well"]
    assert roles.scene_keys == ["dataset_id", "scene_key"]
    assert vk.ColumnRoles().group_keys == ["scene_key"]


@pytest.mark.unit
def test_roles_from_traits_duck_typed():
    traits = SimpleNamespace(
        group_cols=("Metadata_Well", "scene_key"), class_cols=("predicted_class",), has_confidence=True, n_datasets=2
    )
    roles = vk.roles_from_traits(traits)
    assert (roles.group, roles.class_col, roles.confidence, roles.dataset) == (
        "Metadata_Well",
        "predicted_class",
        "confidence",
        "dataset_id",
    )
    bare = vk.roles_from_traits(SimpleNamespace(group_cols=(), class_cols=(), has_confidence=False, n_datasets=1))
    assert (bare.group, bare.class_col, bare.confidence, bare.dataset) == (None, None, None, None)
    assert vk.roles_from_traits(traits, group_col="scene_key").group == "scene_key"


@pytest.mark.unit
def test_roles_from_real_dataset_traits():
    dt = pytest.importorskip("bfs2.analytics.dataset_traits")
    traits = dt.build_dataset_traits(
        ["scene_key", "Metadata_Well", "predicted_class", VOL],
        [dt.SceneSummary("S0", 10, 1), dt.SceneSummary("S1", 5, 1)],
        has_predictions=True,
        has_confidence=True,
    )
    roles = vk.roles_from_traits(traits)
    assert (roles.group, roles.class_col, roles.confidence) == ("Metadata_Well", "predicted_class", "confidence")


@pytest.mark.unit
def test_mode_kpi_keys_match_the_mode_registry():
    modes = pytest.importorskip("bfs2.ui.dashboard.modes")
    assert set(vk.KPI_MODES) == set(modes.VIEW_MODES)
    for mode in vk.KPI_MODES:
        assert vk.MODE_KPI_KEYS[mode] == modes.MODE_SPECS[mode].kpis


# ---------------------------------------------------------------- spec glue
def _make_store_project(root: Path) -> Path:
    feat = root / "features"
    feat.mkdir(parents=True)
    pd.DataFrame(
        {
            "scene_id": ["S0"] * 6 + ["S1"] * 2,
            "timepoint": [0] * 8,
            "object_id": list(range(1, 9)),
            VOL: [10.0, 10.0, 12.0, None, None, 1000.0, 11.0, 9.0],
        }
    ).to_parquet(feat / "features.parquet")
    cls = root / "classifier_predictions" / "m1"
    cls.mkdir(parents=True)
    pd.DataFrame(
        {
            "scene_id": ["S0"] * 6 + ["S1"] * 2,
            "timepoint": [0] * 8,
            "object_id": list(range(1, 9)),
            "predicted_class": ["A", "A", "B", "A", "B", "A", "A", "A"],
            "confidence": [0.9] * 8,
        }
    ).to_csv(cls / "predictions.csv", index=False)
    return root


@pytest.mark.unit
def test_scope_spec_and_without_qc_on_filter_spec():
    spec = FilterSpec(
        scene="S0", classes=("A",), outlier_col="__volume__", outlier_factor=2.5, qc_invert=True, min_track_length=3
    )
    assert vk.scope_spec(spec) == FilterSpec(scene="S0")
    multi = FilterSpec(scenes=("S0", "S1"), classes=("A",))
    assert vk.scope_spec(multi) == FilterSpec(scenes=("S0", "S1"))
    unqc = vk.without_qc(spec)
    assert unqc == FilterSpec(scene="S0", classes=("A",))


@pytest.mark.unit
def test_relation_for_spec_counts_agree_with_the_store(tmp_path):
    store = TrackDataStore(discover_sources(_make_store_project(tmp_path)))
    try:
        spec = FilterSpec(scene="S0", classes=("A",), outlier_col="__volume__", outlier_factor=2.5, qc_invert=True)
        rel = vk.relation_for_spec(store._con, spec, store._where)
        impact = vk.filter_impact(rel)

        def count(s: FilterSpec) -> int:
            where, params = store._where(s)
            return store._con.execute(f"SELECT COUNT(*) FROM merged WHERE {where}", params).fetchone()[0]

        assert impact.shown == count(spec)
        assert impact.total == count(FilterSpec(scene="S0")) == 6
        assert impact.shown + impact.hidden_by_qc == count(vk.without_qc(spec)) == 4
        assert impact.hidden_by_filters == 2
        card = vk.compute_kpis(rel, "single", vk.ColumnRoles(), VOL)[0]
        assert card.value == f"{impact.shown:,}"
        assert f"of {impact.total:,}" in card.sub
    finally:
        store.close()


# ---------------------------------------------------------------- filter impact
@pytest.mark.unit
def test_filter_impact_attributes_null_size_rows_hidden_by_qc():
    df = pd.DataFrame({"cls": ["A", "A", "A", "A", "B", "B"], "vol": [10.0, 10.0, None, 1000.0, 10.0, None]})
    rel = _rel(
        df,
        where="cls = ? AND NOT (vol > ?)",
        params=["A", 25.0],
        unqc_where="cls = ?",
        unqc_params=["A"],
    )
    impact = vk.filter_impact(rel)
    # The QC clause drops the outlier AND the NULL-volume row (NOT(NULL > x) is NULL).
    assert impact == vk.FilterImpact(shown=2, total=6, hidden_by_filters=2, hidden_by_qc=2)
    assert impact.hidden == 4
    sub = vk.compute_kpis(rel, "single")[0].sub
    assert sub == "of 6 · 2 hidden by filters · 2 by QC"


@pytest.mark.unit
def test_filter_impact_without_unqc_counts_everything_as_filters():
    rel = _rel(_plate_frame(), where="scene_key = ?", params=["S0"])
    assert vk.filter_impact(rel) == vk.FilterImpact(10, 100, 90, None)
    assert vk.compute_kpis(rel, "single")[0].sub == "of 100 · 90 hidden by filters"


@pytest.mark.unit
def test_objects_card_text_variants():
    df = _plate_frame()
    none_hidden = _rel(df)
    assert vk.compute_kpis(none_hidden, "plate")[0].sub == "of 100 · none hidden"
    qc_only = _rel(df, where=f'"{VOL}" < ?', params=[400.0], unqc_where="")
    assert vk.compute_kpis(qc_only, "plate")[0].sub == "of 100 · 40 hidden by QC"
    filters_only = _rel(df, where="scene_key = ?", params=["S0"], unqc_where="scene_key = ?", unqc_params=["S0"])
    assert vk.compute_kpis(filters_only, "plate")[0].sub == "of 100 · 90 hidden by filters"


# ---------------------------------------------------------------- track summary
@pytest.mark.unit
def test_track_summary_counts_divisions_not_continuations():
    t = vk.track_summary(_rel(_tracked_frame()), vk.ColumnRoles())
    assert t.n_tracks == 9
    assert t.n_objects == 20 and t.n_tracked_objects == 19
    assert t.tracked_fraction == pytest.approx(19 / 20)
    assert t.n_divisions == 2  # parents 2 and 5; parent 8 has one child (continuation)
    assert t.n_parents == 3
    assert t.mean_length == pytest.approx(19 / 9)
    assert t.median_length == 2
    assert t.n_full_movie == 1 and t.full_movie_fraction == pytest.approx(1 / 9)
    assert t.total_span == 10  # sum of (last - first) over the 9 tracks
    assert t.mean_span == pytest.approx(10 / 9)


@pytest.mark.unit
def test_track_summary_keys_tracks_per_scene_and_dataset():
    df = _tracked_frame()
    other = df.assign(scene_key="S1")
    both = pd.concat([df, other], ignore_index=True)
    assert vk.track_summary(_rel(both), vk.ColumnRoles()).n_tracks == 18
    ds = pd.concat([df.assign(dataset_id="a"), df.assign(dataset_id="b")], ignore_index=True)
    t = vk.track_summary(_rel(ds), vk.ColumnRoles(dataset="dataset_id"))
    assert (t.n_tracks, t.n_divisions, t.n_full_movie) == (18, 4, 2)
    assert vk.track_summary(_rel(ds), vk.ColumnRoles()).n_tracks == 9  # ids collide without the dataset key


@pytest.mark.unit
def test_track_summary_full_movie_uses_each_scenes_own_span():
    df = pd.DataFrame(
        {
            "scene_key": ["S0", "S0", "S1", "S1", "S1"],
            "timepoint": [1, 2, 5, 6, 6],
            "track_id": [1, 1, 1, 1, 2],
            "parent_id": [None] * 5,
        }
    )
    t = vk.track_summary(_rel(df), vk.ColumnRoles())
    assert (t.n_tracks, t.n_full_movie) == (3, 2)


@pytest.mark.unit
def test_track_summary_requires_track_and_timepoint():
    with pytest.raises(ValueError, match="track and timepoint"):
        vk.track_summary(_rel(_tracked_frame()), vk.ColumnRoles(track=None))


@pytest.mark.unit
def test_track_summary_without_parent_column_has_no_divisions():
    t = vk.track_summary(_rel(_tracked_frame().drop(columns=["parent_id"])), vk.ColumnRoles(parent=None))
    assert (t.n_tracks, t.n_divisions, t.n_parents) == (9, 0, 0)


# ---------------------------------------------------------------- group summary
def _pandas_two_level(df: pd.DataFrame, stat: str) -> pd.DataFrame:
    vals = df.dropna(subset=["value"])
    site = (
        vals.groupby(["Metadata_Plate", "Metadata_Well", "scene_key"])["value"].agg([stat, "std", "size"]).reset_index()
    )
    well = site.groupby(["Metadata_Plate", "Metadata_Well"]).agg(
        value=(stat, stat), sd=(stat, "std"), n_objects=("size", "sum"), n_sites=("size", "size")
    )
    return well.reset_index()


@pytest.mark.unit
@pytest.mark.parametrize("stat", ["median", "mean"])
def test_group_summary_well_level_matches_pandas(stat):
    df = _well_frame()
    out = vk.group_summary(_rel(df), "value", (), stat)
    ref = _pandas_two_level(df, stat)
    assert list(out.columns) == ["Metadata_Plate", "Metadata_Well", "value", "sd", "n_objects", "n_sites"]
    pd.testing.assert_frame_equal(out, ref, check_dtype=False)


@pytest.mark.unit
def test_group_summary_site_level_and_count():
    df = _well_frame()
    sites = vk.group_summary(_rel(df), "value", (), "median", level="site")
    assert list(sites["scene_key"]) == ["S0", "S1", "S2", "S3"]
    assert list(sites["value"]) == [2.0, 15.0, 6.0, 8.0]
    assert list(sites["n_sites"]) == [1, 1, 1, 1]
    assert list(sites["n_objects"]) == [3, 2, 2, 3]
    assert sites["sd"].iloc[0] == pytest.approx(1.0)
    counts = vk.group_summary(_rel(df), None, (), "count")
    # count keeps the NULL-valued object: 5 objects in A01, 6 in B02, totalled over sites.
    assert list(counts["value"]) == [5.0, 6.0]
    assert list(counts["n_objects"]) == [5, 6]
    # Site counts: A01 [3, 2], B02 [2, 4].
    assert counts["sd"].tolist() == pytest.approx([math.sqrt(0.5), math.sqrt(2.0)])
    total = vk.group_summary(_rel(df), "value", (), "sum")
    assert list(total["value"]) == [36.0, 126.0]


@pytest.mark.unit
def test_group_summary_fraction_positive_pools_objects():
    df = _well_frame()
    by_class = vk.group_summary(
        _rel(df), None, (), "fraction_positive", positive=vk.PositiveSpec("label", "class", "p")
    )
    # A01: p,n,p | n,n -> 2/5 pooled; B02: p,p | n,p,n,(NULL) -> 3/5 (the NULL label carries no value).
    assert by_class["value"].tolist() == pytest.approx([0.4, 0.6])
    assert by_class["n_positive"].tolist() == [2, 3]
    assert by_class["n_objects"].tolist() == [5, 5]
    by_thr = vk.group_summary(
        _rel(df), None, (), "fraction_positive", positive=vk.PositiveSpec("value", "threshold", 6.5), level="site"
    )
    assert by_thr["value"].tolist() == pytest.approx([0.0, 1.0, 0.5, 2 / 3])
    below = vk.group_summary(
        _rel(df), None, (), "fraction_positive", positive=vk.PositiveSpec("value", "threshold", 6.5, above=False)
    )
    assert below["value"].tolist() == pytest.approx([3 / 5, 2 / 5])


@pytest.mark.unit
def test_group_summary_without_well_column_returns_sites():
    df = _well_frame().drop(columns=["Metadata_Well"])
    out = vk.group_summary(_rel(df), "value", (), "median")
    assert list(out["scene_key"]) == ["S0", "S1", "S2", "S3"]
    assert set(out["n_sites"]) == {1}


@pytest.mark.unit
def test_group_summary_drops_objects_without_a_well(caplog):
    df = _well_frame()
    df.loc[0, "Metadata_Well"] = None
    with caplog.at_level(logging.WARNING, logger="bfs2.analytics.viewer_kpis"):
        out = vk.group_summary(_rel(df), "value", (), "median")
    assert "1 objects have no Metadata_Well" in caplog.text
    assert out["n_objects"].tolist() == [4, 5]


@pytest.mark.unit
def test_group_summary_keys_and_filters():
    df = _well_frame()
    out = vk.group_summary(_rel(df, where="label = ?", params=["n"]), "value", ["label"], "median")
    assert list(out.columns[:3]) == ["Metadata_Plate", "Metadata_Well", "label"]
    assert out["n_objects"].tolist() == [3, 2]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("kw", "match"),
    [
        ({"statistic": "max"}, "statistic"),
        ({"level": "plate"}, "level"),
        ({"statistic": "median", "value_col": None}, "pass value_col"),
        ({"statistic": "fraction_positive"}, "positive rule"),
        ({"statistic": "fraction_positive", "positive": vk.PositiveSpec("value", "vehicle_percentile", 95)}, "resolve"),
        ({"keys": ["nope"]}, "not in merged"),
        ({"value_col": "nope"}, r"\['nope'\] not in merged"),
        ({"statistic": "fraction_positive", "positive": vk.PositiveSpec("nope", "class", "p")}, "not in merged"),
    ],
)
def test_group_summary_rejects_bad_arguments(kw, match):
    args = {"value_col": "value", "keys": (), "statistic": "median"} | kw
    with pytest.raises(ValueError, match=match):
        vk.group_summary(_rel(_well_frame()), **args)


@pytest.mark.unit
def test_group_summary_matches_dose_response_reference():
    dr = pytest.importorskip("bfs2.analytics.dose_response")
    df = _well_frame()
    for readout, positive in (
        (dr.Readout("median", "value"), None),
        (dr.Readout("count"), None),
        (
            dr.Readout("fraction_positive", positive=dr.PositiveRule("label", "class", "p")),
            dr.PositiveRule("label", "class", "p"),
        ),
    ):
        ref = dr.aggregate_wells(df, readout, site_column="scene_key")
        out = vk.group_summary(_rel(df), readout.feature, (), readout.statistic, positive=positive)
        for col in ("value", "n_objects", "n_sites"):
            assert out[col].tolist() == pytest.approx(ref[col].tolist())


# ---------------------------------------------------------------- other SQL helpers
@pytest.mark.unit
def test_box_summary_matches_pandas_quartiles_and_fences():
    df = pd.DataFrame({"g": ["a"] * 9 + ["b"] * 4, "y": [1, 2, 3, 4, 5, 6, 7, 8, 100, 1, 1, 2, float("nan")]})
    out = vk.box_summary(_rel(df), "y", ["g"])
    a = out.iloc[0]
    q1, q3 = df.y[:9].quantile(0.25), df.y[:9].quantile(0.75)
    assert (a["n"], a["q1"], a["median"], a["q3"]) == (9, q1, 5.0, q3)
    assert a["lowerfence"] == 1 and a["upperfence"] == 8  # 100 is beyond q3 + 1.5 IQR
    assert (a["min"], a["max"]) == (1, 100)
    assert out.iloc[1]["n"] == 3  # NaN ignored
    whole = vk.box_summary(_rel(df), "y")
    assert len(whole) == 1 and whole["n"].iloc[0] == 12


@pytest.mark.unit
def test_class_fractions_by_group_ignores_unclassified():
    df = pd.DataFrame({"g": ["a", "a", "a", "b", "b"], "c": ["x", "y", None, "x", "x"]})
    out = vk.class_fractions_by_group(_rel(df), "c", ["g"])
    assert out[["g", "class", "n", "n_classified"]].values.tolist() == [
        ["a", "x", 1, 2],
        ["a", "y", 1, 2],
        ["b", "x", 2, 2],
    ]
    assert out["fraction"].tolist() == pytest.approx([0.5, 0.5, 1.0])
    pooled = vk.class_fractions_by_group(_rel(df), "c")
    assert pooled["fraction"].tolist() == pytest.approx([0.75, 0.25])


@pytest.mark.unit
def test_frame_counts_with_and_without_y():
    rel = _rel(_tracked_frame())
    counts = vk.frame_counts(rel)
    assert counts["n"].tolist() == [4, 5, 5, 6]
    with_y = vk.frame_counts(rel, y=VOL)
    assert with_y["median"].tolist() == [110.0, 120.0, 130.0, 140.0]


@pytest.mark.unit
def test_group_timeseries_medians_match_pandas():
    rows = [
        {"timepoint": t, "scene_key": s, "y": float(10 * t + i + (5 if s == "S1" else 0))}
        for t in (1, 2, 3)
        for s in ("S0", "S1")
        for i in range(4)
    ]
    df = pd.DataFrame(rows)
    out = vk.group_timeseries(_rel(df), "y", "scene_key")
    assert len(out) == 6
    ref = df.groupby(["timepoint", "scene_key"])["y"]
    assert out["value"].tolist() == ref.median().tolist()
    assert out["q1"].tolist() == ref.quantile(0.25).tolist()
    assert out["q3"].tolist() == ref.quantile(0.75).tolist()
    assert out["n"].tolist() == [4] * 6
    means = vk.group_timeseries(_rel(df), "y", stat="mean")
    assert means["value"].tolist() == df.groupby("timepoint")["y"].mean().tolist()
    counts = vk.group_timeseries(_rel(df), None, "scene_key", stat="count")
    assert counts["value"].tolist() == [4.0] * 6 and counts["q1"].isna().all()


@pytest.mark.unit
def test_group_timeseries_group_with_one_timepoint():
    df = pd.DataFrame({"timepoint": [1, 2, 2], "g": ["a", "a", "b"], "y": [1.0, 2.0, 3.0]})
    out = vk.group_timeseries(_rel(df), "y", "g")
    assert out[["timepoint", "g", "value"]].values.tolist() == [[1, "a", 1.0], [2, "a", 2.0], [2, "b", 3.0]]
    with pytest.raises(ValueError, match="pass y"):
        vk.group_timeseries(_rel(df), None)
    with pytest.raises(ValueError, match="stat"):
        vk.group_timeseries(_rel(df), "y", stat="max")


@pytest.mark.unit
def test_negative_control_threshold_is_the_p99_of_negative_scenes():
    df = _plate_frame()
    controls = vk.ControlSpec(negative=("S0", "S1"), positive=("S3",))
    thr = vk.negative_control_threshold(_rel(df), "marker", controls, vk.ColumnRoles())
    assert thr == pytest.approx(df[df.scene_key.isin(["S0", "S1"])]["marker"].quantile(0.99))
    assert vk.negative_control_threshold(_rel(df), "marker", vk.ControlSpec(positive=("S3",)), vk.ColumnRoles()) is None


# ---------------------------------------------------------------- compute_kpis
@pytest.mark.unit
@pytest.mark.parametrize("mode", vk.KPI_MODES)
def test_compute_kpis_returns_each_modes_keys_in_order(mode):
    rel = _rel(_tracked_frame())
    roles = vk.ColumnRoles(class_col="predicted_class", confidence="confidence")
    cards = vk.compute_kpis(rel, mode, roles, VOL)
    assert [c.key for c in cards] == list(vk.MODE_KPI_KEYS[mode])
    assert all(isinstance(c, vk.KpiCard) and c.value for c in cards)


@pytest.mark.unit
def test_compute_kpis_rejects_bad_mode_and_interval():
    rel = _rel(_tracked_frame())
    with pytest.raises(ValueError, match="mode"):
        vk.compute_kpis(rel, "tracked")
    for bad in (0, -5.0, float("nan")):
        with pytest.raises(ValueError, match="interval_min"):
            vk.compute_kpis(rel, "tracking", interval_min=bad)


@pytest.mark.unit
def test_tracking_cards_values():
    cards = _cards(vk.compute_kpis(_rel(_tracked_frame()), "tracking", vk.ColumnRoles(), VOL))
    assert cards["tracks"].value == "9" and cards["tracks"].sub == "95.0% of objects tracked"
    assert cards["divisions"].value == "2" and cards["divisions"].sub == "22.2 per 100 tracks"
    # n_parents counts parents (2, 5 and 8), not the 5 daughter tracks that have a parent.
    assert "Parents with any child track: 3;" in cards["divisions"].tooltip
    assert "tracks have a parent" not in cards["divisions"].tooltip
    assert cards["mean_track_length"].value == "2.11 frames" and cards["mean_track_length"].sub == "median 2"
    assert cards["full_movie"].value == "11.1%" and cards["full_movie"].sub == "1 of 9 tracks"
    assert cards["objects_first_last"].value == "4 → 6" and cards["objects_first_last"].sub == "1.5×"
    assert cards["median_y"].value == "130" and cards["median_y"].sub.startswith("IQR ")


@pytest.mark.unit
def test_tracking_cards_use_a_real_interval_only():
    rel = _rel(_tracked_frame())
    plain = _cards(vk.compute_kpis(rel, "tracking", vk.ColumnRoles(), VOL))
    assert "doubling" not in plain["objects_first_last"].sub
    assert plain["mean_track_length"].value == "2.11 frames"
    timed = _cards(vk.compute_kpis(rel, "tracking", vk.ColumnRoles(), VOL, interval_min=30.0))
    # 4 -> 6 objects over 3 frames x 30 min.
    expected = vk.doubling_time(4, 6, 90.0)
    assert timed["objects_first_last"].sub == f"1.5× · doubling {vk._fmt_minutes(expected)}"
    assert timed["mean_track_length"].value == vk._fmt_minutes(10 / 9 * 30.0)
    assert timed["mean_track_length"].sub == "2.11 frames · median 2"
    rate = 2 / (10 * 30.0 / 60.0)
    assert timed["divisions"].sub == f"{vk._fmt_num(rate)} per track-hour"


@pytest.mark.unit
def test_untracked_table_in_tracking_mode_gets_placeholders():
    df = _plate_frame()
    cards = _cards(vk.compute_kpis(_rel(df), "tracking", vk.ColumnRoles(), VOL))
    assert cards["tracks"].value == "—" and cards["tracks"].sub == "no tracking"
    no_tp = _cards(vk.compute_kpis(_rel(df.drop(columns=["timepoint"])), "timelapse", vk.ColumnRoles(), VOL))
    assert no_tp["timepoints"].sub == "no timepoints"


@pytest.mark.unit
def test_timelapse_cards_values():
    rows = []
    for t, n in ((1, 4), (2, 6), (3, 8)):
        for i in range(n):
            rows.append(
                {"scene_key": "S0", "timepoint": t, "y": 100.0 + 10 * t, "c": "a" if i < n // 2 + (t == 3) else "b"}
            )
    rel = _rel(pd.DataFrame(rows))
    roles = vk.ColumnRoles(track=None, parent=None, class_col="c")
    cards = _cards(vk.compute_kpis(rel, "timelapse", roles, "y"))
    assert cards["timepoints"].value == "3" and cards["timepoints"].sub == "t 1–3"
    assert cards["objects_per_frame"].value == "6" and cards["objects_per_frame"].sub == "range 4–8"
    assert cards["fold_change"].value == "2×" and cards["fold_change"].sub == "4 → 8"
    assert cards["median_y_trend"].number == pytest.approx(10.0)
    assert cards["median_y_trend"].value == "+10 /frame"
    assert cards["class_shift"].label == "a first → last"
    assert cards["class_shift"].value == "50% → 62%"
    assert cards["class_shift"].number == pytest.approx(5 / 8 - 0.5)
    timed = _cards(vk.compute_kpis(rel, "timelapse", roles, "y", interval_min=30.0))
    assert timed["median_y_trend"].value == "+20 /h"
    assert timed["timepoints"].sub == "t 1–3 · 60 min"
    assert timed["fold_change"].sub == "4 → 8 · doubling 60 min"


@pytest.mark.unit
def test_timelapse_single_frame_placeholders():
    rel = _rel(_plate_frame())
    cards = _cards(vk.compute_kpis(rel, "timelapse", vk.ColumnRoles(class_col="predicted_class"), VOL))
    assert cards["fold_change"].sub == "one timepoint"
    assert cards["median_y_trend"].sub == "one timepoint"
    assert cards["class_shift"].sub == "one timepoint"


@pytest.mark.unit
def test_plate_cards_match_a_pandas_reference():
    df = _plate_frame((10, 20, 30, 40))
    cards = _cards(vk.compute_kpis(_rel(df), "plate", vk.ColumnRoles(class_col="predicted_class"), VOL))
    counts = df.groupby("scene_key").size()
    assert cards["groups"].value == "4" and cards["groups"].label == "Scenes"
    assert cards["objects_per_group"].number == pytest.approx(counts.mean())
    assert cards["objects_per_group"].sub == f"CV {100 * counts.std() / counts.mean():.1f}%"
    assert cards["objects_per_group"].tone == "warn"
    meds = df.groupby("scene_key")[VOL].median()
    assert cards["median_y"].sub == f"scene CV {100 * meds.std() / meds.mean():.1f}%"
    assert cards["median_y"].number == pytest.approx(df[VOL].median())
    frac = df.groupby("scene_key")["predicted_class"].apply(lambda s: (s == "interphase").mean())
    assert cards["class_mix"].label == "interphase"
    assert cards["class_mix"].number == pytest.approx(frac.mean())
    assert cards["class_mix"].sub.startswith(f"± {100 * frac.std():.1f}% per scene")


@pytest.mark.unit
def test_plate_groups_flags_low_count_groups():
    cards = _cards(vk.compute_kpis(_rel(_plate_frame((50, 50, 50, 5))), "plate"))
    assert cards["groups"].sub == "1 low-count" and cards["groups"].tone == "warn"


@pytest.mark.unit
def test_plate_cards_by_well_aggregate_sites_first():
    df = _well_frame().dropna(subset=["value"])
    roles = vk.ColumnRoles(group="Metadata_Well", class_col="label")
    cards = _cards(vk.compute_kpis(_rel(df), "plate", roles, "value"))
    assert cards["groups"].label == "Wells" and cards["groups"].value == "2"
    assert cards["objects_per_group"].label == "Objects / well" and cards["objects_per_group"].number == 5.0
    # Well medians of site medians: A01 median(2, 15) = 8.5; B02 median(6, 8) = 7.
    assert cards["median_y"].sub == f"well CV {100 * vk.cv([8.5, 7.0]):.1f}%"


@pytest.mark.unit
def test_positive_pct_with_an_explicit_threshold():
    df = _plate_frame((20, 20))
    s = vk.KpiSettings(marker="marker", threshold=7.5)
    cards = _cards(vk.compute_kpis(_rel(df), "plate", vk.ColumnRoles(), VOL, s))
    per = df.groupby("scene_key")["marker"].apply(lambda m: (m > 7.5).mean())
    assert cards["positive_pct"].number == pytest.approx(per.mean())
    assert (
        cards["positive_pct"].sub
        == f"± {100 * per.std():.1f}% per scene · overall {100 * (df.marker > 7.5).mean():.1f}%"
    )
    single = _cards(vk.compute_kpis(_rel(df[df.scene_key == "S0"]), "single", vk.ColumnRoles(), VOL, s))
    assert single["positive_pct"].value == "20.0%" and single["positive_pct"].sub == "marker > 7.5"
    below = _cards(
        vk.compute_kpis(
            _rel(df[df.scene_key == "S0"]),
            "single",
            vk.ColumnRoles(),
            VOL,
            vk.KpiSettings(marker="marker", threshold=7.5, above=False),
        )
    )
    assert below["positive_pct"].value == "80.0%"


@pytest.mark.unit
def test_positive_pct_auto_threshold_from_negative_scene_list():
    df = _plate_frame((20, 20, 20, 20))
    controls = vk.ControlSpec(negative=("S0", "S1"), positive=("S2", "S3"))
    s = vk.KpiSettings(marker="marker", threshold=vk.AUTO_NEG_P99, controls=controls)
    card = _cards(vk.compute_kpis(_rel(df), "plate", vk.ColumnRoles(), VOL, s))["positive_pct"]
    thr = df[df.scene_key.isin(["S0", "S1"])]["marker"].quantile(0.99)
    per = df.groupby("scene_key")["marker"].apply(lambda m: (m > thr).mean())
    assert card.number == pytest.approx(per.mean())
    assert "p99 of negative controls" in card.tooltip
    no_neg = vk.KpiSettings(marker="marker", threshold=vk.AUTO_NEG_P99)
    assert (
        _cards(vk.compute_kpis(_rel(df), "plate", vk.ColumnRoles(), VOL, no_neg))["positive_pct"].sub
        == "Set threshold…"
    )


@pytest.mark.unit
def test_z_prime_card_equals_a_pandas_recomputation():
    df = _plate_frame((20, 20, 20, 20, 20, 20))
    controls = vk.ControlSpec(negative=("S0", "S1", "S2"), positive=("S3", "S4", "S5"))
    card = _cards(vk.compute_kpis(_rel(df), "plate", vk.ColumnRoles(), VOL, vk.KpiSettings(controls=controls)))[
        "z_prime"
    ]
    med = df.groupby("scene_key")[VOL].median()
    ref = vk.z_prime([med[s] for s in controls.positive], [med[s] for s in controls.negative])
    assert card.number == pytest.approx(ref)
    assert card.value == f"{ref:.2f}" and card.tone == vk._z_tone(ref)
    assert card.sub.endswith("3 neg / 3 pos")


@pytest.mark.unit
def test_scene_list_controls_of_a_comparison_match_composite_scene_values():
    """A comparison's scene picker offers ``<project>::<scene>``; scene keys repeat across projects."""
    df = pd.concat(
        [
            _plate_frame((20, 20, 20, 20)).assign(dataset_id=d, marker=lambda f, k=k: f["marker"] + k)
            for k, d in enumerate("AB")
        ],
        ignore_index=True,
    )
    roles = vk.ColumnRoles(dataset="dataset_id")
    controls = vk.ControlSpec(negative=("A::S0", "B::S0"), positive=("A::S3", "B::S3"))
    card = _cards(vk.compute_kpis(_rel(df), "plate", roles, VOL, vk.KpiSettings(controls=controls)))["z_prime"]
    med = df.groupby(["dataset_id", "scene_key"])[VOL].median()
    ref = vk.z_prime([med[("A", "S3")], med[("B", "S3")]], [med[("A", "S0")], med[("B", "S0")]])
    assert card.number == pytest.approx(ref)
    assert card.sub.endswith("2 neg / 2 pos")
    thr = vk.negative_control_threshold(_rel(df), "marker", vk.ControlSpec(negative=("B::S0",)), roles)
    assert thr == pytest.approx(df[(df.dataset_id == "B") & (df.scene_key == "S0")]["marker"].quantile(0.99))


@pytest.mark.unit
def test_z_prime_card_on_class_and_positive_metrics_and_control_column():
    df = _plate_frame((20, 20, 20, 20)).assign(
        ctrl=lambda d: d.scene_key.map({"S0": "neg", "S1": "neg", "S2": "pos", "S3": "pos"})
    )
    controls = vk.ControlSpec(negative=("neg",), positive=("pos",), column="ctrl")
    roles = vk.ColumnRoles(class_col="predicted_class")
    for metric, s in (
        ("class_pct", vk.KpiSettings(controls=controls, z_metric="class_pct", focus_class="interphase")),
        ("positive_pct", vk.KpiSettings(controls=controls, z_metric="positive_pct", marker="marker", threshold=7.5)),
    ):
        card = _cards(vk.compute_kpis(_rel(df), "plate", roles, VOL, s))["z_prime"]
        if metric == "class_pct":
            per = df.groupby("scene_key")["predicted_class"].apply(lambda c: (c == "interphase").mean())
        else:
            per = df.groupby("scene_key")["marker"].apply(lambda m: (m > 7.5).mean())
        ref = vk.z_prime([per["S2"], per["S3"]], [per["S0"], per["S1"]])
        if ref is None:
            assert card.value == "—"
        else:
            assert card.number == pytest.approx(ref)


@pytest.mark.unit
def test_z_prime_card_placeholders():
    df = _plate_frame((20, 20, 20))
    rel = _rel(df)
    no_controls = _cards(vk.compute_kpis(rel, "plate", vk.ColumnRoles(), VOL))["z_prime"]
    assert no_controls.sub == "Z′ needs controls"
    one_each = vk.KpiSettings(controls=vk.ControlSpec(negative=("S0",), positive=("S1",)))
    assert _cards(vk.compute_kpis(rel, "plate", vk.ColumnRoles(), VOL, one_each))["z_prime"].sub == (
        "needs ≥2 groups per control (1 neg, 1 pos)"
    )
    missing_col = vk.KpiSettings(controls=vk.ControlSpec(negative=("a",), positive=("b",), column="nope"))
    assert (
        _cards(vk.compute_kpis(rel, "plate", vk.ColumnRoles(), VOL, missing_col))["z_prime"].sub
        == "control column missing"
    )
    two = vk.ControlSpec(negative=("S0", "S1"), positive=("S1", "S2"))
    no_y = _cards(vk.compute_kpis(rel, "plate", vk.ColumnRoles(), None, vk.KpiSettings(controls=two)))["z_prime"]
    assert no_y.sub == "Pick a Y feature"
    no_marker = vk.KpiSettings(controls=two, z_metric="positive_pct")
    assert _cards(vk.compute_kpis(rel, "plate", vk.ColumnRoles(), VOL, no_marker))["z_prime"].sub == "Set marker…"
    # A marker saved for another project: a placeholder, not a DuckDB binder error for the whole strip.
    for threshold in (7.5, vk.AUTO_NEG_P99):
        gone = vk.KpiSettings(controls=two, z_metric="positive_pct", marker="gone", threshold=threshold)
        card = _cards(vk.compute_kpis(rel, "plate", vk.ColumnRoles(), VOL, gone))["z_prime"]
        assert card.sub == "marker not in this project"
    no_class = vk.KpiSettings(controls=two, z_metric="class_pct")
    assert _cards(vk.compute_kpis(rel, "plate", vk.ColumnRoles(), VOL, no_class))["z_prime"].sub == "No classifier run"


@pytest.mark.unit
def test_placeholder_cards_say_what_they_need():
    rel = _rel(_plate_frame())
    plate = _cards(vk.compute_kpis(rel, "plate"))
    assert plate["median_y"].sub == "Pick a Y feature"
    assert plate["class_mix"].sub == "No classifier run"
    assert plate["positive_pct"].sub == "Set marker…"
    missing = _cards(
        vk.compute_kpis(
            rel,
            "plate",
            vk.ColumnRoles(class_col="predicted_class"),
            "nope",
            vk.KpiSettings(marker="nope2", threshold=1),
        )
    )
    assert missing["median_y"].sub == "Y not in this project"
    assert missing["positive_pct"].sub == "marker not in this project"
    single = _cards(vk.compute_kpis(rel, "single", vk.ColumnRoles(confidence="nope")))
    assert single["low_confidence"].sub == "No confidence values"
    no_groups = _cards(vk.compute_kpis(rel, "plate", vk.ColumnRoles(scene=None)))
    assert no_groups["groups"].sub == "no groups" and no_groups["objects_per_group"].sub == "no groups"


@pytest.mark.unit
def test_single_mode_cards():
    df = _tracked_frame()
    roles = vk.ColumnRoles(class_col="predicted_class", confidence="confidence")
    cards = _cards(vk.compute_kpis(_rel(df), "single", roles, VOL, vk.KpiSettings(focus_class="mitotic")))
    assert cards["class_mix"].label == "mitotic"
    assert cards["class_mix"].number == pytest.approx(2 / 19) and cards["class_mix"].sub == "of 19 classified"
    # Track 9 (2 objects) has confidence 0.5; the untracked object has none.
    assert cards["low_confidence"].number == pytest.approx(2 / 19)
    assert cards["low_confidence"].sub == "2 of 19 below 0.6"


@pytest.mark.unit
def test_empty_selection_does_not_crash():
    rel = _rel(_tracked_frame(), where="FALSE")
    roles = vk.ColumnRoles(class_col="predicted_class", confidence="confidence")
    settings = vk.KpiSettings(marker=VOL, threshold=1.0, controls=vk.ControlSpec(negative=("S0",), positive=("S1",)))
    for mode in vk.KPI_MODES:
        cards = vk.compute_kpis(rel, mode, roles, VOL, settings, interval_min=5.0)
        assert cards[0].value == "0"
