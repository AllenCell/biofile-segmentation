"""Group-aware aggregate charts and explanatory empty states (bfs2.analytics.track_plots).

Covers the bar/box/violin/stacked-area grouping rules (categorical X, natural
order, NULL groups kept, continuous X refused), Color-by columns the frame
cannot honour, the precomputed-quartile box path, and the messages an empty or
unusable figure gives instead of a bare "No data".
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import pytest

from bfs2.analytics.track_plots import ChartSpec, build_figure

pytestmark = pytest.mark.unit


def _texts(fig) -> str:
    return " ".join(a.text or "" for a in fig.layout.annotations)


def _bar_categories(fig) -> list:
    return [x for tr in fig.data if isinstance(tr, go.Bar) for x in tr.x]


def _scene_frame(n_scenes: int = 12, per_scene: int = 4) -> pd.DataFrame:
    """Untracked distribution rows over scenes S0..S<n-1>, listed in lexicographic order."""
    scenes = sorted(f"S{i}" for i in range(n_scenes))
    rows = [
        (s, float(i * 10 + j), ["G1", "S", None, "M"][j % 4]) for i, s in enumerate(scenes) for j in range(per_scene)
    ]
    df = pd.DataFrame(rows, columns=["scene_key", "volume", "predicted_class"])
    df["track_id"] = None
    return df


def _tracked_unclassified() -> pd.DataFrame:
    """A tracked timelapse with no classifier: predicted_class exists but is all NULL."""
    return pd.DataFrame(
        {
            "track_id": [1, 1, 1, 2, 2, 2],
            "timepoint": [0, 1, 2, 0, 1, 2],
            "volume": [10.0, 11.0, 12.0, 20.0, 21.0, 22.0],
            "predicted_class": [None] * 6,
        }
    )


# --- (a) NULL groups are kept --------------------------------------------------


def test_bar_tracked_all_null_class_still_draws_bars_with_note():
    # Regression: grouping by an all-NULL predicted_class dropped every row
    # (pandas groupby drops NaN keys) and returned an empty chart with no message.
    spec = ChartSpec(chart_type="bar", x="timepoint", y="volume", color_by="predicted_class")
    fig = build_figure(_tracked_unclassified(), spec)
    assert sorted(_bar_categories(fig)) == [0, 1, 2]
    assert "no classifier results" in _texts(fig)


def test_bar_all_null_class_x_returns_one_unclassified_bar():
    spec = ChartSpec(chart_type="bar", x="predicted_class", y="volume")
    fig = build_figure(_tracked_unclassified(), spec)
    bars = [tr for tr in fig.data if isinstance(tr, go.Bar)]
    assert len(bars) == 1
    assert list(bars[0].x) == ["unclassified"]
    assert list(bars[0].y) == [pytest.approx(16.0)]


def test_bar_partly_null_class_keeps_unclassified_group_last():
    df = _scene_frame()
    fig = build_figure(df, ChartSpec(chart_type="bar", x="predicted_class", y="volume"))
    assert list(fig.layout.xaxis.categoryarray) == ["G1", "M", "S", "unclassified"]
    assert sorted(_bar_categories(fig)) == ["G1", "M", "S", "unclassified"]


def test_bar_null_non_class_group_is_labelled_none():
    df = pd.DataFrame({"Metadata_Compound": ["DMSO", None, "DMSO", "Taxol"], "volume": [1.0, 2.0, 3.0, 4.0]})
    fig = build_figure(df, ChartSpec(chart_type="bar", x="Metadata_Compound", y="volume"))
    assert list(fig.layout.xaxis.categoryarray) == ["DMSO", "Taxol", "(none)"]


def test_per_run_class_column_null_label_is_unclassified():
    df = pd.DataFrame({"class__run_a": ["x", None], "volume": [1.0, 2.0]})
    fig = build_figure(df, ChartSpec(chart_type="bar", x="class__run_a", y="volume"))
    assert "unclassified" in _bar_categories(fig)


def test_histogram_partly_null_color_keeps_null_rows():
    df = _scene_frame()
    fig = build_figure(df, ChartSpec(chart_type="histogram", y="volume", color_by="predicted_class"))
    # plotly express drops NaN colour groups silently; every row must still be counted.
    assert sum(len(tr.x) for tr in fig.data) == len(df)
    assert "unclassified" in [tr.name for tr in fig.data]


def test_null_group_is_grey_when_classes_have_a_colour_map():
    cmap = {"G1": "#ff0000", "S": "#00ff00", "M": "#0000ff"}
    spec = ChartSpec(chart_type="box", x="scene_key", y="volume", color_by="predicted_class", color_map=cmap)
    fig = build_figure(_scene_frame(), spec)
    colours = {tr.name: tr.marker.color for tr in fig.data}
    assert colours["G1"] == "#ff0000"
    assert colours["unclassified"] == "#9aa0a8"


# --- Colour columns the frame cannot honour (the box/violin HTTP 500) ----------


def test_histogram_color_absent_from_frame_returns_figure_with_note():
    df = _scene_frame()[["volume", "predicted_class", "track_id"]]
    fig = build_figure(df, ChartSpec(chart_type="histogram", y="volume", color_by="scene_key"))
    assert sum(len(tr.x) for tr in fig.data) == len(df)
    assert "not available" in _texts(fig)


@pytest.mark.parametrize("chart_type", ["box", "violin"])
def test_box_color_absent_from_frame_does_not_raise(chart_type):
    # Regression: get_feature_distribution carries only feature/predicted_class/
    # track_id, so Color by scene_key raised "Value of x is not the name of a column".
    df = _scene_frame()[["volume", "predicted_class", "track_id"]]
    fig = build_figure(df, ChartSpec(chart_type=chart_type, y="volume", color_by="scene_key"))
    assert len(fig.data) == 1
    assert "not available" in _texts(fig)


def test_histogram_all_null_color_is_not_split():
    fig = build_figure(
        _tracked_unclassified(), ChartSpec(chart_type="histogram", y="volume", color_by="predicted_class")
    )
    assert len(fig.data) == 1
    assert "no classifier results" in _texts(fig)


def test_binned_x_with_absent_color_does_not_raise():
    df = pd.DataFrame({"area": [float(i) for i in range(20)], "volume": [float(i) * 2 for i in range(20)]})
    spec = ChartSpec(
        chart_type="box", x="area", y="volume", color_by="scene_key", x_bin={"mode": "percentile", "value": 4}
    )
    fig = build_figure(df, spec)
    assert any(isinstance(tr, go.Box) for tr in fig.data)
    assert "not available" in _texts(fig)


# --- (c) categorical X, natural order, continuous X refused -------------------


@pytest.mark.parametrize("chart_type", ["box", "violin"])
def test_box_by_scene_key_one_box_per_scene_in_natural_order(chart_type):
    fig = build_figure(_scene_frame(), ChartSpec(chart_type=chart_type, x="scene_key", y="volume"))
    expected = [f"S{i}" for i in range(12)]
    assert list(fig.layout.xaxis.categoryarray) == expected
    assert fig.layout.xaxis.type == "category"
    assert sorted(set(fig.data[0].x)) == sorted(expected)
    assert expected.index("S2") < expected.index("S10")


def test_box_by_scene_key_coloured_by_class_splits_each_scene():
    fig = build_figure(
        _scene_frame(), ChartSpec(chart_type="box", x="scene_key", y="volume", color_by="predicted_class")
    )
    assert [tr.name for tr in fig.data] == ["G1", "M", "S", "unclassified"]
    assert list(fig.layout.xaxis.categoryarray)[:3] == ["S0", "S1", "S2"]


def test_box_x_absent_from_frame_groups_by_color():
    # The distribution frame has no X column: the Color-by column groups the boxes.
    df = _scene_frame()[["volume", "predicted_class", "track_id"]]
    fig = build_figure(df, ChartSpec(chart_type="box", x="timepoint", y="volume", color_by="predicted_class"))
    assert [tr.name for tr in fig.data] == ["G1", "M", "S", "unclassified"]


def test_bar_by_scene_key_natural_order():
    fig = build_figure(_scene_frame(), ChartSpec(chart_type="bar", x="scene_key", y="volume"))
    assert list(fig.layout.xaxis.categoryarray) == [f"S{i}" for i in range(12)]
    assert len(_bar_categories(fig)) == 12


@pytest.mark.parametrize("chart_type", ["bar", "box", "violin"])
def test_continuous_x_is_refused_with_message(chart_type):
    # Regression: a continuous feature X drew one hair-thin bar (or box) per value.
    df = pd.DataFrame({"intensity": [0.5 + i * 0.013 for i in range(300)], "volume": [float(i) for i in range(300)]})
    fig = build_figure(df, ChartSpec(chart_type=chart_type, x="intensity", y="volume"))
    assert len(fig.data) == 0
    text = _texts(fig)
    assert "continuous" in text and "300 distinct values" in text
    assert "categorical X" in text


def test_integer_valued_continuous_x_is_refused():
    # A voxel count is integral but still one object per value.
    df = pd.DataFrame({"voxels": list(range(1000, 1300)), "volume": [float(i) for i in range(300)]})
    fig = build_figure(df, ChartSpec(chart_type="bar", x="voxels", y="volume"))
    assert len(fig.data) == 0
    assert "continuous" in _texts(fig)


def test_repeated_numeric_x_groups_like_a_category():
    # Timepoints and doses repeat across many objects: a valid grouping axis.
    df = pd.DataFrame({"timepoint": [t for t in range(40) for _ in range(3)], "volume": [1.0] * 120})
    fig = build_figure(df, ChartSpec(chart_type="bar", x="timepoint", y="volume"))
    assert len(_bar_categories(fig)) == 40
    assert list(fig.layout.xaxis.categoryarray) == list(range(40))


def test_few_distinct_numeric_x_values_always_group():
    df = pd.DataFrame({"dose": [0.1, 1.0, 10.0], "volume": [1.0, 2.0, 3.0]})
    fig = build_figure(df, ChartSpec(chart_type="bar", x="dose", y="volume"))
    assert sorted(_bar_categories(fig)) == [0.1, 1.0, 10.0]


def test_continuous_color_is_not_split():
    df = pd.DataFrame(
        {
            "scene_key": ["S0", "S1"] * 150,
            "volume": [float(i) for i in range(300)],
            "intensity": [i * 0.01 for i in range(300)],
        }
    )
    fig = build_figure(df, ChartSpec(chart_type="box", x="scene_key", y="volume", color_by="intensity"))
    assert len(fig.data) == 1
    assert "too many values" in _texts(fig)


# --- stacked area -------------------------------------------------------------


def test_stacked_area_empty_frame_says_it_needs_classes():
    # Regression: an all-NULL class column returned only "No data for the current selection."
    df = pd.DataFrame(columns=["x", "category", "count", "fraction"])
    fig = build_figure(df, ChartSpec(chart_type="stacked_area", x="timepoint", color_by="predicted_class"))
    assert len(fig.data) == 0
    text = _texts(fig)
    assert "run a classification" in text
    assert "categorical column" in text


def test_stacked_area_without_class_column_returns_message():
    df = pd.DataFrame({"x": [0, 1], "volume": [1.0, 2.0]})
    fig = build_figure(df, ChartSpec(chart_type="stacked_area", x="timepoint"))
    assert len(fig.data) == 0
    assert "run a classification" in _texts(fig)


def test_stacked_area_scene_x_is_category_axis_in_natural_order():
    df = pd.DataFrame(
        {
            "x": ["S10", "S10", "S2", "S2", "S1"],
            "category": ["a", "b", "a", "b", "a"],
            "count": [1, 3, 2, 2, 5],
            "fraction": [0.25, 0.75, 0.5, 0.5, 1.0],
        }
    )
    fig = build_figure(df, ChartSpec(chart_type="stacked_area", x="scene_key", color_by="predicted_class"))
    assert fig.layout.xaxis.type == "category"
    assert list(fig.layout.xaxis.categoryarray) == ["S1", "S2", "S10"]
    # Points within each area follow the axis order (areas connect in row order).
    trace_a = next(tr for tr in fig.data if tr.name == "a")
    assert list(trace_a.x) == ["S1", "S2", "S10"]


def test_stacked_area_continuous_x_is_refused():
    df = pd.DataFrame({"x": [i * 0.37 for i in range(291)], "category": "a", "count": 1, "fraction": 1.0})
    fig = build_figure(df, ChartSpec(chart_type="stacked_area", x="intensity"))
    assert len(fig.data) == 0
    assert "continuous" in _texts(fig)


def test_stacked_area_single_class_over_time_still_draws():
    # One row per timepoint (one class), but each row stands for many objects.
    df = pd.DataFrame({"x": range(30), "category": "interphase", "count": 100, "fraction": 1.0})
    fig = build_figure(df, ChartSpec(chart_type="stacked_area", x="timepoint"))
    assert len(fig.data) == 1
    assert fig.layout.xaxis.type != "category"


def test_stacked_area_draws_a_timelapse_longer_than_the_group_cap():
    # Regression: 600 timepoints of 10 objects each read as "a continuous feature (600
    # distinct values)", so the timelapse mode's default chart was an error message.
    df = pd.DataFrame(
        [(t, cls, n, n / 10) for t in range(600) for cls, n in (("G1", 7), ("M", 3))],
        columns=["x", "category", "count", "fraction"],
    )
    fig = build_figure(df, ChartSpec(chart_type="stacked_area", x="timepoint", color_by="predicted_class"))
    assert {tr.name for tr in fig.data} == {"G1", "M"}
    assert len(fig.data[0].x) == 600
    assert "continuous" not in _texts(fig)


def test_stacked_area_continuous_category_is_refused():
    df = pd.DataFrame({"x": [0] * 200, "category": [i * 0.11 for i in range(200)], "count": 1, "fraction": 0.005})
    fig = build_figure(df, ChartSpec(chart_type="stacked_area", x="timepoint", color_by="intensity"))
    assert len(fig.data) == 0
    assert "stacks the categories" in _texts(fig)


# --- precomputed quartiles ----------------------------------------------------


def _quartile_summary(raw: pd.DataFrame, group: str, y: str) -> pd.DataFrame:
    grouped = raw.groupby(group)[y]
    return pd.DataFrame(
        {
            "q1": grouped.quantile(0.25),
            "median": grouped.median(),
            "q3": grouped.quantile(0.75),
            "lowerfence": grouped.min(),
            "upperfence": grouped.max(),
            "mean": grouped.mean(),
        }
    ).reset_index()


def test_quartile_box_matches_raw_box_groups_and_quartiles():
    raw = _scene_frame()
    raw_fig = build_figure(raw, ChartSpec(chart_type="box", x="scene_key", y="volume"))
    summary = _quartile_summary(raw, "scene_key", "volume")
    fig = build_figure(summary, ChartSpec(chart_type="box", x="scene_key", y="volume"))
    (trace,) = fig.data
    assert isinstance(trace, go.Box)
    assert list(fig.layout.xaxis.categoryarray) == list(raw_fig.layout.xaxis.categoryarray)
    assert list(trace.x) == list(raw_fig.layout.xaxis.categoryarray)
    expected = summary.set_index("scene_key").loc[list(trace.x)]
    assert list(trace.q1) == pytest.approx(expected["q1"].tolist())
    assert list(trace.median) == pytest.approx(expected["median"].tolist())
    assert list(trace.q3) == pytest.approx(expected["q3"].tolist())
    assert list(trace.lowerfence) == pytest.approx(expected["lowerfence"].tolist())
    assert list(trace.upperfence) == pytest.approx(expected["upperfence"].tolist())
    assert trace.boxmean is True
    assert fig.layout.yaxis.title.text == "volume"


def test_quartile_box_split_by_color_one_trace_per_class():
    summary = pd.DataFrame(
        {
            "group": ["S0", "S0", "S1"],
            "predicted_class": ["G1", "M", "G1"],
            "q1": [1.0, 2.0, 3.0],
            "median": [2.0, 3.0, 4.0],
            "q3": [3.0, 4.0, 5.0],
        }
    )
    fig = build_figure(
        summary,
        ChartSpec(chart_type="box", x="timepoint", y="volume", color_by="predicted_class", color_map={"G1": "#ff0000"}),
    )
    assert [tr.name for tr in fig.data] == ["G1", "M"]
    assert fig.data[0].marker.color == "#ff0000"
    assert fig.layout.boxmode == "group"


def test_quartile_violin_draws_boxes_with_note():
    summary = pd.DataFrame({"scene_key": ["S0"], "q1": [1.0], "median": [2.0], "q3": [3.0]})
    fig = build_figure(summary, ChartSpec(chart_type="violin", x="scene_key", y="volume"))
    assert isinstance(fig.data[0], go.Box)
    assert "Violins need every value" in _texts(fig)


def test_raw_frame_with_y_column_is_not_a_quartile_summary():
    # A raw distribution frame always carries its Y column; that rules the summary path out.
    df = pd.DataFrame({"volume": [1.0, 2.0, 3.0], "median": [0.0, 0.0, 0.0], "q1": [0.0] * 3, "q3": [0.0] * 3})
    fig = build_figure(df, ChartSpec(chart_type="box", y="volume"))
    assert list(fig.data[0].y) == [1.0, 2.0, 3.0]


# --- (d) every empty figure says why ------------------------------------------


def test_scatter3d_empty_without_centroid_columns_says_so():
    fig = build_figure(pd.DataFrame(columns=["track_id"]), ChartSpec(chart_type="scatter3d"))
    assert "No centroid columns" in _texts(fig)


def test_scatter3d_2d_data_says_no_z_centroid():
    empty = pd.DataFrame(columns=["track_id", "centroid_x", "centroid_y"])
    assert "no z centroid" in _texts(build_figure(empty, ChartSpec(chart_type="scatter3d")))
    rows = pd.DataFrame({"track_id": [1, 2], "centroid_x": [1.0, 2.0], "centroid_y": [3.0, 4.0]})
    assert "no z centroid" in _texts(build_figure(rows, ChartSpec(chart_type="scatter3d")))


def test_scatter3d_empty_track_frame_mentions_tracking():
    empty = pd.DataFrame(columns=["track_id", "centroid_x", "centroid_y", "centroid_z"])
    assert "no tracking results" in _texts(build_figure(empty, ChartSpec(chart_type="scatter3d")))


def test_scatter3d_empty_object_frame_blames_filters():
    empty = pd.DataFrame(columns=["object_id", "centroid_x", "centroid_y", "centroid_z"])
    assert "filters exclude every object" in _texts(build_figure(empty, ChartSpec(chart_type="scatter3d")))


def test_empty_distribution_frame_names_the_feature():
    fig = build_figure(pd.DataFrame(columns=["volume"]), ChartSpec(chart_type="box", y="volume"))
    text = _texts(fig)
    assert "'volume'" in text and "filters" in text


def test_all_missing_y_says_every_object_lacks_it():
    df = pd.DataFrame({"track_id": [1, 2], "timepoint": [0, 1], "volume": [None, None]})
    fig = build_figure(df, ChartSpec(chart_type="scatter", y="volume"))
    assert len(fig.data) == 0
    assert "every object is missing it" in _texts(fig)


def test_untracked_line_fallback_says_why_it_is_points():
    df = pd.DataFrame({"track_id": [None, None], "timepoint": [0, 0], "area": [1.0, 2.0], "volume": [3.0, 4.0]})
    fig = build_figure(df, ChartSpec(chart_type="line", x="area", y="volume"))
    assert fig.data[0].mode == "markers"
    assert "No tracking results" in _texts(fig)


def test_tracked_line_has_no_note():
    fig = build_figure(_tracked_unclassified(), ChartSpec(chart_type="line", y="volume"))
    assert _texts(fig) == ""


# --- grouping helpers ---------------------------------------------------------


def test_natural_key_orders_embedded_numbers():
    from bfs2.analytics.track_plots import _natural_key

    names = ["S10", "S2", "s1", "A10", "A2", "S0"]
    assert sorted(names, key=_natural_key) == ["A2", "A10", "S0", "s1", "S2", "S10"]


def test_ordered_groups_numbers_ascending_and_label_last():
    from bfs2.analytics.track_plots import _ordered_groups

    assert _ordered_groups([10, 2, 1]) == [1, 2, 10]
    assert _ordered_groups(["S10", "(none)", "S2"], "(none)") == ["S2", "S10", "(none)"]
    assert _ordered_groups(["S1"], "(none)") == ["S1"]


def test_label_missing_leaves_complete_frames_untouched():
    from bfs2.analytics.track_plots import _label_missing

    df = pd.DataFrame({"g": ["a", "b"], "v": [1.0, 2.0]})
    out, orders = _label_missing(df, ["g", None])
    assert out is df
    assert orders == {"g": ["a", "b"]}


def test_label_missing_formats_numeric_groups_beside_label():
    from bfs2.analytics.track_plots import _label_missing

    df = pd.DataFrame({"dose": [1.0, 0.5, None]})
    out, orders = _label_missing(df, ["dose"])
    assert out["dose"].tolist() == ["1", "0.5", "(none)"]
    assert orders["dose"] == ["0.5", "1", "(none)"]
    assert df["dose"].isna().sum() == 1  # the caller's frame is not modified


def test_label_missing_orders_numeric_groups_by_value_not_by_their_text():
    """Regression: with a NULL present the numbers became text first, so "-2" sorted before "-10"
    and "0.5" before "0.25"."""
    from bfs2.analytics.track_plots import _label_missing

    out, orders = _label_missing(pd.DataFrame({"g": [-2.0, None, -10.0, 0.5, 0.25, 3.0]}), ["g"])
    assert orders["g"] == ["-10", "-2", "0.25", "0.5", "3", "(none)"]
    assert set(out["g"]) == set(orders["g"])
    ints = pd.DataFrame({"g": pd.array([-2, None, -10], dtype="Int64")})
    assert _label_missing(ints, ["g"])[1]["g"] == ["-10", "-2", "(none)"]
    text = pd.DataFrame({"g": ["S10", None, "S2"]})
    assert _label_missing(text, ["g"])[1]["g"] == ["S2", "S10", "(none)"]


@pytest.mark.parametrize("kind", ["box", "bar", "violin"])
def test_numeric_x_with_a_null_group_keeps_numeric_axis_order(kind):
    df = pd.DataFrame(
        {"g": [-10.0, -2.0, None, 0.25, 0.5] * 4, "v": [float(i) for i in range(20)], "track_id": range(20)}
    )
    fig = build_figure(df, ChartSpec(chart_type=kind, x="g", y="v"))
    assert fig.layout.xaxis.categoryarray == ("-10", "-2", "0.25", "0.5", "(none)")


def test_numeric_continuous_reason_and_color_note():
    from bfs2.analytics.track_plots import _continuous_color_note, _numeric_continuous_reason

    assert _numeric_continuous_reason(12, 12) is None  # few values always group
    assert _numeric_continuous_reason(100, 200) is None  # repeated values group
    assert _numeric_continuous_reason(100, 150) == "a continuous feature (100 distinct values)"
    assert _numeric_continuous_reason(600, 1e6) == "a continuous feature (600 distinct values)"
    assert _numeric_continuous_reason(600, 1e6, max_groups=None) is None
    note = _continuous_color_note("gpu_volume_um3", "a continuous feature (600 distinct values)")
    assert note.startswith("Color by '") and note.endswith(
        "is a continuous feature (600 distinct values): too many values to split by."
    )


def test_continuous_axis_reason_rules():
    from bfs2.analytics.track_plots import _continuous_axis_reason

    assert _continuous_axis_reason(pd.Series(["S0", "S1"] * 400)) is None
    assert _continuous_axis_reason(pd.Series([True, False])) is None
    assert _continuous_axis_reason(pd.Series([0.1, 0.2, 0.3])) is None
    assert _continuous_axis_reason(pd.Series([float(i) for i in range(50)])) is not None
    assert _continuous_axis_reason(pd.Series([i % 50 for i in range(200)])) is None
    assert _continuous_axis_reason(pd.Series([i % 600 for i in range(5000)])) is not None
    # An aggregated frame: 30 rows, 100 objects each.
    assert _continuous_axis_reason(pd.Series(range(30)), pd.Series([100] * 30)) is None
    # Without a group cap only repetition counts: many repeated values group, unique ones do not.
    assert _continuous_axis_reason(pd.Series([i % 600 for i in range(5000)]), max_groups=None) is None
    assert _continuous_axis_reason(pd.Series([float(i) for i in range(600)]), max_groups=None) is not None
