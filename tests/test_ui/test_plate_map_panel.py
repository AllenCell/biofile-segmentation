"""Unit tests for the Data Viewer plate-map panel (bfs2.ui.dashboard.plate_map_panel) and its figure helpers."""

from __future__ import annotations

import json
import math
import shutil
import statistics
import subprocess
from dataclasses import dataclass, field
from types import SimpleNamespace

import pandas as pd
import pytest

from bfs2.analytics.plate_plots import (
    EMPTY_TILE_COLOR,
    OUTLIER_HIGH_COLOR,
    OUTLIER_LOW_COLOR,
    SCENE_GRID_LABEL,
    SELECTED_COLOR,
    build_plate_heatmap,
    color_range,
    hover_number,
    robust_z,
    tile_key,
    tile_lookup,
)
from bfs2.analytics.store_filters import FilterSpec, StoreFiltersMixin
from bfs2.ui.dashboard import plate_map_panel as pmp

pytestmark = pytest.mark.unit

VOL = "gpu_volume_um3_C0_nuclei"
INT = "gpu_int_mean_C1_nuclei"


# --------------------------------------------------------------------------
# Synthetic store
# --------------------------------------------------------------------------


def _objects(*, wells: bool = False, plates: bool = False) -> pd.DataFrame:
    """Objects in 6 scenes. With ``wells``: S0+S1 in A01, S2+S10 in B03, S3 in C05, S4 in P24."""
    rows = []
    scenes = ["S0", "S1", "S2", "S3", "S4", "S10"]
    well_of = {"S0": "A01", "S1": "A01", "S2": "B03", "S10": "B03", "S3": "C05", "S4": "P24"}
    classes = ["interphase", "mitotic", "interphase", None]
    for s_i, scene in enumerate(scenes):
        for k in range(8 + 3 * s_i):
            vol = 100.0 + 13.0 * s_i + 7.0 * ((k * 5) % 11)
            rows.append(
                {
                    "scene_key": scene,
                    "object_id": k + 1,
                    "timepoint": 1,
                    VOL: None if k == 0 else vol,
                    INT: float((k * 37 + s_i * 11) % 97),
                    "predicted_class": classes[(k + s_i) % 4],
                }
            )
    df = pd.DataFrame(rows)
    if wells:
        df["Metadata_Well"] = df["scene_key"].map(well_of)
    if plates:
        df["Metadata_Plate"] = df["scene_key"].map(lambda s: "P2" if s in ("S3", "S4") else "P1")
    return df


class _FakeStore(StoreFiltersMixin):
    """The store surface the panel reads, over an in-memory DuckDB ``merged`` table."""

    def __init__(self, df: pd.DataFrame, *, has_predictions: bool = True) -> None:
        duckdb = pytest.importorskip("duckdb")
        self._con = duckdb.connect()
        self._con.register("objects_df", df)
        self._con.execute("CREATE TABLE merged AS SELECT * FROM objects_df")
        self._con.unregister("objects_df")
        self.has_predictions = has_predictions

    def _resolve_outlier_col(self, col):
        return col

    def all_columns(self):
        return [r[0] for r in self._con.execute("DESCRIBE merged").fetchall()]

    def numeric_feature_columns(self):
        return [VOL, INT]

    def size_column(self):
        return VOL

    def category_values(self, column):
        rows = self._con.execute(f'SELECT DISTINCT "{column}" FROM merged WHERE "{column}" IS NOT NULL ORDER BY 1')
        return [str(r[0]) for r in rows.fetchall()]


def _summary(df: pd.DataFrame, settings: dict, *, well_col=None, plate_cols=()):
    store = _FakeStore(df)
    with pmp.store_relation(store, FilterSpec()) as rel:
        return pmp.compute_plate_summary(
            rel, pmp.PlateMapSettings.from_dict(settings), well_col=well_col, plate_cols=plate_cols
        )


def _two_level(df: pd.DataFrame, stat: str, group: str, *, site_agg=None, well_agg="median") -> dict:
    """Reference: objects -> (group, scene) -> group with pandas."""
    keys = [group, "scene_key"] if group != "scene_key" else ["scene_key"]
    finite = df[df[VOL].notna()]
    if stat == "count":
        site = df.groupby(keys).size().rename("v").reset_index()
        well_agg = "sum"
    else:
        site = finite.groupby(keys)[VOL].agg(site_agg).rename("v").reset_index()
    if group == "scene_key":
        return site.set_index("scene_key")["v"].to_dict()
    return site.groupby(group)["v"].agg(well_agg).to_dict()


def _values(summary) -> dict:
    return dict(zip(summary.frame[summary.group_col], summary.frame["value"], strict=True))


def _close(a: dict, b: dict) -> bool:
    return set(a) == set(b) and all(math.isclose(a[k], b[k], rel_tol=1e-9) for k in a)


# --------------------------------------------------------------------------
# plate_plots helpers
# --------------------------------------------------------------------------


def test_robust_z_scores_against_median_and_mad():
    values = [10.0, 11.0, 12.0, 13.0, 40.0]
    med = 12.0
    mad = statistics.median(abs(v - med) for v in values)
    assert robust_z(values) == pytest.approx([(v - med) / (1.4826 * mad) for v in values])


def test_robust_z_falls_back_to_mean_absolute_deviation_when_mad_is_zero():
    z = robust_z([5.0, 5.0, 5.0, 5.0, 9.0])
    mean_ad = 4.0 / 5
    assert z[:4] == [0.0, 0.0, 0.0, 0.0]
    assert z[4] == pytest.approx(4.0 / (1.2533 * mean_ad))


def test_robust_z_all_equal_is_zero_and_missing_stays_none():
    assert robust_z([3.0, 3.0, None, 3.0, float("nan")]) == [0.0, 0.0, None, 0.0, None]


def test_robust_z_needs_three_finite_values():
    assert robust_z([1.0, 2.0, None]) == [None, None, None]


def test_color_range_full_is_none_and_robust_clips_to_percentiles():
    values = list(range(101))
    assert color_range(values, "full") is None
    cuts = statistics.quantiles(values, n=50, method="inclusive")
    assert color_range(values, "robust") == (cuts[0], cuts[-1])
    assert color_range([1.0], "robust") is None
    assert color_range([2.0, 2.0, 2.0], "robust") is None


def test_color_range_rejects_unknown_mode():
    with pytest.raises(ValueError, match="Unknown colour range mode"):
        color_range([1, 2], "log")


@pytest.mark.parametrize(
    ("value", "text"),
    [(1234, "1,234"), (12.0, "12"), (3.14159, "3.142"), (None, "–"), (float("nan"), "–"), ("x", "x"), (True, "–")],
)
def test_hover_number_formats(value, text):
    assert hover_number(value) == text


def _heat_df():
    return pd.DataFrame(
        {
            "scene_key": ["S0", "S1", "S2", "S10"],
            "value": [1.0, 2.0, 3.0, 50.0],
            "n_objects": [10, 20, 30, 40],
            "robust_z": [-1.0, 0.0, 1.0, 9.0],
        }
    )


def test_build_plate_heatmap_customdata_hover_and_outlines():
    fig = build_plate_heatmap(
        _heat_df(),
        "scene_key",
        "value",
        stat_label="Objects",
        hover=(("n_objects", "objects"),),
        z_col="robust_z",
        z_threshold=3.0,
        selected="S1",
        colorscale="Cividis",
        reverse_scale=True,
        zrange=(1.0, 3.0),
    )
    empty, trace = fig.data
    assert empty.hoverinfo == "skip" and empty.colorscale[0][1] == EMPTY_TILE_COLOR
    cells = [cell for row in trace.customdata for cell in row if cell[0] is not None]
    assert sorted(c[0] for c in cells) == ["S0", "S1", "S10", "S2"]
    assert all(isinstance(c, list) for row in trace.customdata for c in row)
    s10 = next(c for c in cells if c[0] == "S10")
    assert s10 == ["S10", "40", "+9.00"]
    assert "objects = %{customdata[1]}" in trace.hovertemplate
    assert "robust z = %{customdata[2]}" in trace.hovertemplate
    assert (trace.colorscale[0][1], trace.reversescale, trace.zmin, trace.zmax) == ("#00224e", True, 1.0, 3.0)
    colors = [s.line.color for s in fig.layout.shapes]
    assert colors == [OUTLIER_HIGH_COLOR, SELECTED_COLOR]
    assert "1 outlier outlined (|robust z| ≥ 3)" in fig.layout.title.text


def test_build_plate_heatmap_low_outlier_is_blue_and_threshold_none_draws_no_outline():
    df = _heat_df().assign(robust_z=[-5.0, 0.0, 0.0, 0.0])
    fig = build_plate_heatmap(df, "scene_key", "value", z_col="robust_z", z_threshold=3.0)
    assert [s.line.color for s in fig.layout.shapes] == [OUTLIER_LOW_COLOR]
    fig = build_plate_heatmap(df, "scene_key", "value", z_col="robust_z", z_threshold=None)
    assert fig.layout.shapes == ()


def test_build_plate_heatmap_empty_frame_returns_message():
    fig = build_plate_heatmap(_heat_df().iloc[:0], "scene_key", "value")
    assert not fig.data and "No per-well values" in fig.layout.annotations[0].text


def test_tile_lookup_maps_row_and_column_labels_to_groups():
    fig = build_plate_heatmap(_heat_df(), "scene_key", "value")
    lookup = tile_lookup(fig)
    # Scene grid of 4 groups: 2 columns, natural order S0, S1 / S2, S10.
    assert lookup == {
        tile_key("1", "1"): "S0",
        tile_key("1", "2"): "S1",
        tile_key("2", "1"): "S2",
        tile_key("2", "2"): "S10",
    }


def test_tile_lookup_of_a_non_heatmap_is_empty():
    import plotly.graph_objects as go

    assert tile_lookup(go.Figure(go.Scatter(x=[1], y=[1]))) == {}


# --------------------------------------------------------------------------
# Pure panel helpers
# --------------------------------------------------------------------------


def test_panel_types():
    assert pmp.panel_types() == ("plate_map",)


def test_plate_scope_drops_scene_and_tracks_but_keeps_filters():
    spec = FilterSpec(scene="S3", track_ids=(1, 2), classes=("mitotic",))
    scoped = pmp.plate_scope(spec)
    assert (scoped.scene, scoped.track_ids, scoped.classes) == (None, (), ("mitotic",))
    plain = FilterSpec(classes=("a",))
    assert pmp.plate_scope(plain) is plain


@dataclass(frozen=True)
class _SpecV2:
    scene: str | None = None
    scenes: tuple[str, ...] = ()
    datasets: tuple[str, ...] = field(default_factory=tuple)


def test_plate_scope_resets_a_newer_specs_scenes_field():
    scoped = pmp.plate_scope(_SpecV2(scene="S1", scenes=("S1", "S2"), datasets=("p1",)))
    assert scoped == _SpecV2(datasets=("p1",))


def test_plate_columns_detects_well_plate_and_dataset():
    assert pmp.plate_columns(["scene_key", "Metadata_Well", "metadata_plate", "dataset_id"]) == (
        "Metadata_Well",
        ("dataset_id", "metadata_plate"),
    )
    assert pmp.plate_columns(["scene_key", "x"]) == (None, ())


def test_settings_from_dict_defaults_and_invalid_values():
    assert pmp.PlateMapSettings.from_dict(None) == pmp.PlateMapSettings()
    bad = pmp.PlateMapSettings.from_dict(
        {"statistic": "max", "colorscale": "Nope", "range_mode": "log", "threshold": "abc", "z_threshold": -1}
    )
    assert (bad.statistic, bad.colorscale, bad.range_mode, bad.threshold, bad.z_threshold) == (
        "count",
        "Viridis",
        "full",
        None,
        None,
    )


def test_settings_round_trip_keeps_outlines_off():
    settings = pmp.PlateMapSettings(statistic="positive", feature=INT, threshold=4.5, above=False, z_threshold=None)
    assert pmp.PlateMapSettings.from_dict(settings.to_dict()) == settings


def test_settings_from_controls_maps_direction_and_blank_inputs():
    s = pmp.settings_from_controls({"statistic": "positive", "direction": "below", "threshold": "", "z_threshold": ""})
    assert (s.above, s.threshold, s.z_threshold) == (False, None, None)
    assert pmp.settings_from_controls({"z_threshold": 2.5}).z_threshold == 2.5


@pytest.mark.parametrize(
    ("stat", "shown"),
    [
        ("count", (False, False, False)),
        ("median", (True, False, False)),
        ("cv", (True, False, False)),
        ("class_fraction", (False, True, False)),
        ("positive", (True, False, True)),
    ],
)
def test_control_visibility(stat, shown):
    styles = pmp.control_visibility(stat)
    assert tuple(s.get("display") != "none" for s in styles) == shown


def test_ctx_filter_inputs_and_current_filter_spec():
    assert pmp.ctx_filter_inputs(SimpleNamespace()) == []
    assert pmp.current_filter_spec(SimpleNamespace(), {}) == FilterSpec()
    ctx = SimpleNamespace(
        filter_inputs=(("scene", "dep-a"),),
        filter_spec_fn=lambda values: FilterSpec(scene=values["scene"], classes=("x",)),
    )
    assert pmp.ctx_filter_inputs(ctx) == [("scene", "dep-a")]
    assert pmp.current_filter_spec(ctx, {"scene": "S2"}) == FilterSpec(classes=("x",))


# --------------------------------------------------------------------------
# compute_plate_summary against pandas
# --------------------------------------------------------------------------


def test_count_per_scene_matches_pandas_and_robust_z_is_attached():
    df = _objects()
    summary = _summary(df, {"statistic": "count"})
    assert _close(_values(summary), _two_level(df, "count", "scene_key"))
    assert summary.frame["robust_z"].tolist() == pytest.approx(robust_z(summary.frame["value"].tolist()))
    assert (summary.is_plate, summary.layout_label, summary.noun) == (False, SCENE_GRID_LABEL, "scene")
    assert summary.scenes["S10"] == ["S10"]


@pytest.mark.parametrize(("stat", "agg"), [("median", "median"), ("mean", "mean")])
def test_feature_statistic_per_scene_matches_pandas(stat, agg):
    df = _objects()
    summary = _summary(df, {"statistic": stat, "feature": VOL})
    assert _close(_values(summary), _two_level(df, stat, "scene_key", site_agg=agg))
    assert int(summary.frame["n_objects"].sum()) == int(df[VOL].notna().sum())


def test_two_level_median_per_well_is_the_median_of_site_medians():
    df = _objects(wells=True)
    summary = _summary(df, {"statistic": "median", "feature": VOL}, well_col="Metadata_Well")
    assert _close(_values(summary), _two_level(df, "median", "Metadata_Well", site_agg="median"))
    assert dict(zip(summary.frame["Metadata_Well"], summary.frame["n_sites"], strict=True))["A01"] == 2
    assert summary.scenes["B03"] == ["S2", "S10"]
    assert (summary.is_plate, summary.layout_label, summary.noun) == (True, "384-well plate", "well")


def test_count_per_well_sums_its_sites():
    df = _objects(wells=True)
    summary = _summary(df, {"statistic": "count"}, well_col="Metadata_Well")
    assert _close(_values(summary), _two_level(df, "count", "Metadata_Well"))


def test_cv_is_the_median_of_within_site_cvs():
    df = _objects(wells=True)
    finite = df[df[VOL].notna()]
    site = finite.groupby(["Metadata_Well", "scene_key"])[VOL].agg(lambda v: v.std(ddof=1) / abs(v.mean()) * 100)
    expected = site.groupby("Metadata_Well").median().to_dict()
    summary = _summary(df, {"statistic": "cv", "feature": VOL}, well_col="Metadata_Well")
    assert _close(_values(summary), expected)
    per_scene = _summary(df, {"statistic": "cv", "feature": VOL})
    assert _close(_values(per_scene), site.droplevel(0).to_dict())


def test_class_fraction_is_pooled_over_classified_objects():
    df = _objects(wells=True)
    classified = df[df["predicted_class"].notna()]
    g = classified.groupby("Metadata_Well")["predicted_class"]
    expected = (g.apply(lambda c: (c == "mitotic").sum()) / g.size() * 100).to_dict()
    summary = _summary(
        df,
        {"statistic": "class_fraction", "class_col": "predicted_class", "class_value": "mitotic"},
        well_col="Metadata_Well",
    )
    assert _close(_values(summary), expected)
    assert summary.stat_label == "% mitotic"


def test_positive_rate_with_auto_threshold_is_p90_of_shown_objects():
    df = _objects()
    finite = df[df[VOL].notna()]
    thr = finite[VOL].quantile(0.9)
    expected = (finite.groupby("scene_key")[VOL].apply(lambda v: (v > thr).mean()) * 100).to_dict()
    summary = _summary(df, {"statistic": "positive", "feature": VOL})
    assert summary.threshold == pytest.approx(thr) and summary.threshold_auto
    assert _close(_values(summary), expected)
    assert "n_positive" in summary.frame.columns


def test_positive_rate_below_a_typed_threshold():
    df = _objects()
    finite = df[df[VOL].notna()]
    expected = (finite.groupby("scene_key")[VOL].apply(lambda v: (v < 150).mean()) * 100).to_dict()
    summary = _summary(df, {"statistic": "positive", "feature": VOL, "threshold": 150, "above": False})
    assert _close(_values(summary), expected)
    assert not summary.threshold_auto and summary.stat_label.endswith("< 150")


def test_plate_columns_narrow_to_the_chosen_plate():
    df = _objects(wells=True, plates=True)
    p2 = pmp._plate_value(["P2"])
    summary = _summary(
        df, {"statistic": "count", "plate": p2}, well_col="Metadata_Well", plate_cols=("Metadata_Plate",)
    )
    assert _close(_values(summary), _two_level(df[df["Metadata_Plate"] == "P2"], "count", "Metadata_Well"))
    assert (summary.plate, summary.plate_values) == (p2, {"Metadata_Plate": "P2"})
    first = _summary(df, {"statistic": "count"}, well_col="Metadata_Well", plate_cols=("Metadata_Plate",))
    assert first.plate_values == {"Metadata_Plate": "P1"}


@pytest.mark.parametrize("well_col", ["Metadata_Well", None])
def test_a_tile_of_a_multi_project_store_picks_the_pickers_scene_value(well_col):
    """W2-70: a tile in a multi-project store carried raw scene keys.

    The scene picker of a comparison lists ``<dataset_id>::<scene>``, and the tile click
    is applied only when its scene is a picker option, so every click picked nothing.
    """
    from bfs2.analytics.multi_store import encode_scene
    from bfs2.ui.dashboard.rail import scene_from_plate_selection

    df = _objects(wells=True).assign(dataset_id=lambda d: d["scene_key"].map(lambda s: "p2" if s == "S4" else "p1"))
    summary = _summary(df, {"statistic": "count"}, well_col=well_col, plate_cols=("dataset_id",))
    group = "A01" if well_col else "S1"
    expected = ["p1::S0", "p1::S1"] if well_col else ["p1::S1"]
    assert summary.scenes[group] == expected
    options = [encode_scene(d, s) for d, s in df[["dataset_id", "scene_key"]].drop_duplicates().itertuples(index=False)]
    tiles = {"group_col": summary.group_col, "cells": {"1|1": group}, "scenes": summary.scenes, "plate_values": {}}
    picked = pmp.selection_from_click({"points": [{"y": "1", "x": "1"}]}, tiles, None, "panel-p")
    assert scene_from_plate_selection(picked, options) == expected[0]


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"statistic": "median"}, "Pick a feature"),
        ({"statistic": "class_fraction"}, "Pick a class column"),
    ],
)
def test_missing_inputs_give_a_message_not_an_error(settings, message):
    summary = _summary(_objects(), settings)
    assert message in summary.message and summary.frame.empty
    assert pmp.status_text(summary, 3.0) == summary.message


def test_unknown_feature_raises_value_error():
    with pytest.raises(ValueError, match="not in merged"):
        _summary(_objects(), {"statistic": "median", "feature": "nope"})


def test_status_text_reports_counts_outliers_threshold_and_plate():
    df = _objects(wells=True, plates=True)
    summary = _summary(
        df, {"statistic": "positive", "feature": VOL}, well_col="Metadata_Well", plate_cols=("Metadata_Plate",)
    )
    text = pmp.status_text(summary, 3.0)
    assert text.startswith("plate P1 · 2 wells · ")
    assert "outlier" in text and "auto: p90 of shown objects" in text


def test_plate_options_are_naturally_ordered_and_label_missing_values():
    df = _objects(plates=True)
    df.loc[df["scene_key"] == "S10", "Metadata_Plate"] = None
    df.loc[df["scene_key"] == "S2", "Metadata_Plate"] = "P10"
    store = _FakeStore(df)
    with pmp.store_relation(store, FilterSpec()) as rel:
        opts = pmp.plate_options(rel, ("Metadata_Plate",))
    assert [o["label"] for o in opts] == ["(none)", "P1", "P2", "P10"]
    assert pmp._decode_plate(opts[0]["value"], 1) == [None]
    assert pmp._decode_plate("not json", 1) is None
    assert pmp._decode_plate('["a", "b"]', 1) is None


# --------------------------------------------------------------------------
# Selection
# --------------------------------------------------------------------------


def _tiles(**extra):
    return {
        "group_col": "Metadata_Well",
        "cells": {tile_key("A", "1"): "A01"},
        "scenes": {"A01": ["S0", "S1"]},
        "plate_values": {"Metadata_Plate": "P1"},
        **extra,
    }


def test_selection_from_click_finds_the_tile_by_its_labels():
    click = {"points": [{"x": "1", "y": "A", "z": 3}]}
    sel = pmp.selection_from_click(click, _tiles(), None, "p-1")
    assert sel == {
        "scene": "S0",
        "scenes": ["S0", "S1"],
        "group": "A01",
        "group_col": "Metadata_Well",
        "plate": {"Metadata_Plate": "P1"},
        "panel": "p-1",
    }
    assert pmp.selection_from_click(click, _tiles(), sel, "p-2") is None


def test_selection_from_click_ignores_empty_wells_and_empty_events():
    assert pmp.selection_from_click({"points": [{"x": "2", "y": "B"}]}, _tiles(), None, "p") is pmp._NO_CHANGE
    assert pmp.selection_from_click(None, _tiles(), None, "p") is pmp._NO_CHANGE
    assert pmp.selection_from_click({"points": []}, _tiles(), None, "p") is pmp._NO_CHANGE


def test_selection_from_click_falls_back_to_customdata_on_a_scene_grid():
    sel = pmp.selection_from_click({"points": [{"customdata": ["S7", "12"]}]}, {}, None, "p")
    assert (sel["scene"], sel["scenes"], sel["group_col"]) == ("S7", ["S7"], "scene_key")


def test_selected_group_needs_the_same_grouping_and_plate():
    summary = SimpleNamespace(group_col="Metadata_Well", plate_values={"Metadata_Plate": "P1"})
    sel = {"group": "A01", "group_col": "Metadata_Well", "plate": {"Metadata_Plate": "P1"}}
    assert pmp._selected_group(sel, summary) == "A01"
    assert pmp._selected_group({**sel, "plate": {"Metadata_Plate": "P2"}}, summary) is None
    assert pmp._selected_group({**sel, "group_col": "scene_key"}, summary) is None
    assert pmp._selected_group(None, summary) is None


# --------------------------------------------------------------------------
# Figure and render
# --------------------------------------------------------------------------


def test_plate_map_figure_outlines_the_selected_well():
    summary = _summary(_objects(wells=True), {"statistic": "count"}, well_col="Metadata_Well")
    fig = pmp.plate_map_figure(summary, pmp.PlateMapSettings(z_threshold=None), "A01")
    assert [s.line.color for s in fig.layout.shapes] == [SELECTED_COLOR]
    assert fig.layout.clickmode == "event"
    assert tile_lookup(fig)[tile_key("A", "1")] == "A01"


def test_plate_map_figure_message_summary():
    summary = _summary(_objects(), {"statistic": "median"})
    fig = pmp.plate_map_figure(summary, pmp.PlateMapSettings())
    assert not fig.data and "Pick a feature" in fig.layout.annotations[0].text


def test_render_returns_figure_status_badge_tiles_and_config():
    pytest.importorskip("duckdb")
    df = _objects(wells=True)
    ctx = SimpleNamespace(
        store=_FakeStore(df),
        filter_spec_fn=lambda values: FilterSpec(scene=values.get("scene"), classes=("interphase",)),
    )
    figure, status, badge, tiles, config = pmp._render(
        ctx, pmp.PlateMapSettings(statistic="count"), {"scene": "S3"}, None
    )
    interphase = df[df["predicted_class"] == "interphase"]
    counts = {cell[0]: int(cell[1].replace(",", "")) for row in figure.data[1].customdata for cell in row if cell[0]}
    assert counts == interphase.groupby("Metadata_Well").size().to_dict()
    assert badge == "384-well plate" and status.startswith("4 wells")
    assert tiles["group_col"] == "Metadata_Well" and tiles["cells"][tile_key("A", "1")] == "A01"
    assert tiles["scenes"]["A01"] == ["S0", "S1"] and tiles["render_ms"] >= 0
    assert config["statistic"] == "count"


def test_render_turns_a_bad_column_into_a_message():
    ctx = SimpleNamespace(store=_FakeStore(_objects()))
    figure, status, badge, tiles, _ = pmp._render(ctx, pmp.PlateMapSettings(statistic="mean", feature="nope"), {}, None)
    assert status.startswith("Plate map could not be drawn") and tiles is None and badge == ""
    assert "could not be drawn" in figure.layout.annotations[0].text


# --------------------------------------------------------------------------
# Dash layout and callbacks
# --------------------------------------------------------------------------


def _ids(component) -> list:
    out = []
    stack = [component]
    while stack:
        node = stack.pop()
        if isinstance(node, (list, tuple)):
            stack.extend(node)
            continue
        if node is None or isinstance(node, (str, int, float)):
            continue
        cid = getattr(node, "id", None)
        if cid is not None:
            out.append(cid)
        stack.append(getattr(node, "children", None))
    return out


def _dash():
    pytest.importorskip("dash")
    pytest.importorskip("dash_mantine_components")
    pytest.importorskip("dash_iconify")


def test_components_hold_the_selected_scene_store():
    _dash()
    (store,) = pmp.components(SimpleNamespace())
    # Created without data (callbacks read None), so mounting it runs no callback.
    assert store.id == pmp.SELECTED_STORE_ID and "data" not in store.to_plotly_json()["props"]


def test_panel_body_namespaces_every_id_and_seeds_defaults():
    _dash()
    ctx = SimpleNamespace(store=_FakeStore(_objects(wells=True, plates=True)))
    body = pmp.panel_body("panel-7", ctx, {"statistic": "median", "feature": "gone"})
    ids = _ids(body)
    assert ids and all(i["type"].startswith("pmp-") and i["panel"] == "panel-7" for i in ids)
    by_type = {i["type"]: i for i in ids}
    assert {"pmp-graph", "pmp-stat", "pmp-feature", "pmp-tiles", "pmp-config", "pmp-plate", "pmp-clear"} <= set(by_type)
    config = next(n for n in _walk(body) if getattr(n, "id", None) == by_type["pmp-config"])
    assert config.data["feature"] == VOL and config.data["plate"] == pmp._plate_value(["P1"])
    feature = next(n for n in _walk(body) if getattr(n, "id", None) == by_type["pmp-feature"])
    assert feature.value == VOL


def _walk(component):
    stack = [component]
    while stack:
        node = stack.pop()
        if isinstance(node, (list, tuple)):
            stack.extend(node)
            continue
        if node is None or isinstance(node, (str, int, float)):
            continue
        yield node
        stack.append(getattr(node, "children", None))


def test_register_keeps_wildcards_and_wires_the_ctx_filter_inputs():
    _dash()
    from dash import Dash, Input

    app = Dash(__name__)
    ctx = SimpleNamespace(store=_FakeStore(_objects()), filter_inputs=(("scene", Input("dv-scene", "value")),))
    pmp.register(app, ctx)
    keys = list(app.callback_map)
    assert len(keys) == 5
    render = next(k for k in keys if "pmp-graph" in k and ".figure" in k)
    # The pattern id must keep MATCH as a wildcard: a stringified "MATCH" never matches a panel.
    assert '"panel":["MATCH"]' in render
    # Regression (mode-switch race): every Input of the render is per-panel, so Dash drops a
    # render queued for a panel a mode switch removed instead of raising "A nonexistent
    # object was used in an Input". The filter inputs and the selection reach it through
    # the panel's own input store, which one clientside fan-out fills.
    inputs = app.callback_map[render]["inputs"]
    assert all(json.loads(d["id"])["panel"] == ["MATCH"] for d in inputs), inputs
    assert {"id": '{"panel":["MATCH"],"type":"pmp-in"}', "property": "data"} in inputs
    fanout = app.callback_map['{"panel":["ALL"],"type":"pmp-in"}.data']
    assert [(d["id"], d["property"]) for d in fanout["inputs"]] == [
        (pmp.SELECTED_STORE_ID, "data"),
        ("dv-scene", "value"),
    ]
    select = next(k for k in keys if k.startswith(pmp.SELECTED_STORE_ID))
    assert app.callback_map[select]["inputs"][0]["id"] == '{"panel":["ALL"],"type":"pmp-graph"}'


def test_render_waits_for_its_input_store_then_reads_the_selection_and_filters():
    _dash()
    from dash import Dash, Input, no_update

    app = Dash(__name__)
    ctx = SimpleNamespace(store=_FakeStore(_objects()), filter_inputs=(("scene", Input("dv-scene", "value")),))
    pmp.register(app, ctx)
    render_key = next(k for k in app.callback_map if "pmp-graph" in k and ".figure" in k)
    render = app.callback_map[render_key]["callback"].__wrapped__
    controls = [None] * len(pmp._CONTROLS)
    assert render(*controls, {}, None) == (no_update,) * 5  # mounted, not filled yet
    selection = {"scene": "S1", "scenes": ["S1"], "group": "S1", "group_col": "scene_key", "plate": {}}
    filled = {"ready": True, "values": {"__selection__": selection, "scene": None}}
    figure, _status, _badge, tiles, _config = render(*controls, filled, None)
    assert figure is not no_update and tiles["n_tiles"] > 0


@pytest.mark.skipif(shutil.which("node") is None, reason="node is needed to run the clientside JS")
def test_input_fanout_fills_every_panel_and_skips_unchanged_ones(tmp_path):
    from bfs2.ui.dashboard.panel_render import named_input_fanout_js

    script = tmp_path / "fanout.js"
    js = named_input_fanout_js(["__selection__", "filter_state"])
    script.write_text(
        "var window = {dash_clientside: {no_update: {nu: 1}}};\n"
        f"var fan = {js};\n"
        "var nu = window.dash_clientside.no_update;\n"
        "var ids = [{panel: 'p1'}, {panel: 'p2'}];\n"
        "var filled = {ready: true, values: {filter_state: {v: 2, s: 'S0'}, __selection__: null}};\n"
        "var out = {\n"
        "  first: fan(null, {s: 'S0', v: 2}, ids, [{}, {}]),\n"
        "  unchanged: fan(null, {v: 2, s: 'S0'}, ids, [filled, {}]).map(function(v) { return v === nu; }),\n"
        "  none: fan(null, null, [], []),\n"
        "};\n"
        "console.log(JSON.stringify(out));\n",
        encoding="utf-8",
    )
    result = json.loads(subprocess.run(["node", str(script)], capture_output=True, text=True, check=True).stdout)
    want = {"ready": True, "values": {"__selection__": None, "filter_state": {"s": "S0", "v": 2}}}
    assert result["first"] == [want, want]
    assert result["unchanged"] == [True, False]  # key order is not a change; the empty store is filled
    assert result["none"] == []
