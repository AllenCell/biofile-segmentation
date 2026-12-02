"""Unit tests for the Data Viewer embedding figures (``bfs2.analytics.embedding_plots``).

The selection contract is the load-bearing part: Dash 4.5 / plotly 7.1 drop numpy
``customdata`` from ``clickData`` and ``selectedData``, so customdata must stay
Python lists, and a lasso must map back to frame rows through ``curveNumber`` and
``pointIndex`` alone.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

plotly = pytest.importorskip("plotly")

from bfs2.analytics import embedding_plots as ep  # noqa: E402

pytestmark = pytest.mark.unit

# plotly 6 serializes numpy arrays as base64 typed arrays ({"dtype", "bdata"}); plotly 5, still
# inside the declared plotly>=5.0, writes them as plain JSON lists.
_PLOTLY_TYPED_ARRAYS = int(plotly.__version__.split(".")[0]) >= 6

_CLASSES = ["b", "a", None, "a", "b", "a", "a", None, "b", "a", "b", "a"]


def _frame(n: int = 12, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "x": rng.normal(size=n),
            "y": rng.normal(size=n),
            "scene_key": [f"S{i % 3}" for i in range(n)],
            "timepoint": np.arange(n) % 4,
            "object_id": np.arange(n) + 100,
            "track_id": [float(i) if i % 2 == 0 else np.nan for i in range(n)],
            "predicted_class": [_CLASSES[i % len(_CLASSES)] for i in range(n)],
            "volume": np.linspace(1.0, 100.0, n),
        }
    )


def _points(fig, slices, curve: int, indices) -> dict:
    """A selectedData payload for the given points of trace ``curve``."""
    return {"points": [{"curveNumber": curve, "pointIndex": int(i), "pointNumber": int(i)} for i in indices]}


# --------------------------------------------------------------------------- slices


def test_rows_for_trace_out_of_range_returns_empty():
    slices = ep.EmbeddingSlices(np.array([2, 0, 1]), ((0, 1), (1, 3)), ("filtered_out", "group"), 3)
    assert slices.rows_for_trace(1).tolist() == [0, 1]
    assert slices.rows_for_trace(5).size == 0
    assert slices.rows_for_trace(-1).size == 0


def test_selection_to_rows_maps_curve_and_point_index_ignoring_grey_layer():
    frame = _frame()
    in_filter = np.array([True] * 8 + [False] * 4)
    fig, slices = ep.build_embedding_figure(frame, color="predicted_class", in_filter=in_filter)
    assert slices.roles[0] == "filtered_out"
    payload = {"points": []}
    expected: set[int] = set()
    for curve in range(1, len(fig.data)):
        rows = slices.rows_for_trace(curve)
        payload["points"] += _points(fig, slices, curve, range(len(rows)))["points"]
        expected |= set(rows.tolist())
    payload["points"] += _points(fig, slices, 0, range(len(fig.data[0].x)))["points"]
    got = ep.selection_to_rows(payload, slices)
    assert got.tolist() == sorted(expected)
    assert set(got.tolist()) == set(np.flatnonzero(in_filter).tolist())
    assert got.dtype == np.int64


@pytest.mark.parametrize("payload", [None, {}, {"points": None}, {"points": []}])
def test_selection_to_rows_empty_payloads_return_empty(payload):
    _, slices = ep.build_embedding_figure(_frame())
    assert ep.selection_to_rows(payload, slices).size == 0


def test_selection_to_rows_without_slices_returns_empty():
    assert ep.selection_to_rows({"points": [{"curveNumber": 0, "pointIndex": 0}]}, None).size == 0


def test_selection_to_rows_skips_stale_and_malformed_points():
    frame = _frame()
    fig, slices = ep.build_embedding_figure(frame)
    first = int(slices.rows_for_trace(0)[0])
    payload = {
        "points": [
            "not a dict",
            {"curveNumber": 0},  # no index
            {"curveNumber": 9, "pointIndex": 0},  # trace gone
            {"curveNumber": 0, "pointIndex": 999},  # index past the trace
            {"curveNumber": 0, "pointIndex": -1},
            {"curveNumber": 0, "pointIndex": True},  # bool is not an index
            {"curveNumber": False, "pointIndex": 1},
            {"curveNumber": "0", "pointIndex": 0},
            {"curveNumber": 0, "pointNumber": 0},  # pointNumber fallback
        ]
    }
    assert ep.selection_to_rows(payload, slices).tolist() == [first]


def test_selection_through_highlight_layer_unions_with_group_rows():
    frame = _frame()
    highlight = np.zeros(len(frame), bool)
    highlight[[1, 4]] = True
    fig, slices = ep.build_embedding_figure(frame, color="predicted_class", highlight_mask=highlight)
    hl = len(fig.data) - 1
    assert slices.roles[hl] == "highlight"
    assert slices.rows_for_trace(hl).tolist() == [1, 4]
    payload = _points(fig, slices, hl, [0, 1])
    group_curve = next(i for i, r in enumerate(slices.roles) if r == "group" and 4 in slices.rows_for_trace(i))
    idx_of_4 = slices.rows_for_trace(group_curve).tolist().index(4)
    payload["points"] += _points(fig, slices, group_curve, [idx_of_4])["points"]
    assert ep.selection_to_rows(payload, slices).tolist() == [1, 4]


# --------------------------------------------------------------------------- titles / labels


def test_embedding_axis_titles_pca_carries_variance():
    assert ep.embedding_axis_titles("pca", [0.081, 0.063, 0.01]) == ("PC1 (8.1%)", "PC2 (6.3%)")


def test_embedding_axis_titles_pca_without_variance():
    assert ep.embedding_axis_titles("PCA") == ("PC1", "PC2")
    assert ep.embedding_axis_titles("pca", [0.2, float("nan")]) == ("PC1 (20.0%)", "PC2")


@pytest.mark.parametrize(
    ("method", "expected"),
    [("umap", "UMAP"), ("pacmap", "PaCMAP"), ("tsne", "t-SNE"), ("isomap", "isomap")],
)
def test_embedding_axis_titles_nonlinear(method, expected):
    assert ep.embedding_axis_titles(method) == (f"{expected} 1", f"{expected} 2")


def test_compact_scene_labels_drops_tokens_every_scene_shares():
    values = [
        "284_3500008816_20260624_F3_284_S0",
        "3500008816_20260624_B10_71_S0",
        "3500008816_20260624_B10_71_S0",
        "3500008816_20260624_B10_72_S0",
    ]
    assert ep.compact_scene_labels(values) == {
        "284_3500008816_20260624_F3_284_S0": "284_F3_284",
        "3500008816_20260624_B10_71_S0": "B10_71",
        "3500008816_20260624_B10_72_S0": "B10_72",
    }


@pytest.mark.parametrize(
    "values",
    [
        ["S0", "S1", "S10"],  # nothing shared
        ["A_B", "B_A"],  # dropping the shared tokens would merge them
        ["P_S0", "P_S0_X"],  # one label would be empty
        ["only_one", "only_one"],
    ],
)
def test_compact_scene_labels_keeps_full_names_when_compaction_would_mislead(values):
    assert ep.compact_scene_labels(values) == {v: v for v in dict.fromkeys(values)}


def test_natural_key_orders_numbers_numerically():
    assert sorted(["S10", "S2", "s1", "S2a"], key=ep._natural_key) == ["s1", "S2", "S2a", "S10"]


def test_python_values_converts_integral_floats_and_missing():
    assert ep._python_values(pd.Series([1.0, np.nan, 3.0])) == [1, None, 3]
    assert ep._python_values(pd.Series([1.5, np.nan])) == [1.5, None]
    assert ep._python_values(pd.Series(["a", None, np.nan])) == ["a", None, None]
    assert ep._python_values(pd.Series(pd.array([2, None], dtype="Int64"))) == [2, None]
    values = ep._python_values(pd.Series([7, 8], dtype=np.int64))
    assert values == [7, 8] and all(type(v) is int for v in values)


def test_mask_missing_counts_false_and_length_is_checked():
    assert ep._mask(None, 3, default=True).tolist() == [True, True, True]
    assert ep._mask(pd.Series([True, None, np.nan], dtype=object), 3, default=True).tolist() == [True, False, False]
    assert ep._mask(pd.array([True, pd.NA], dtype="boolean"), 2, default=True).tolist() == [True, False]
    with pytest.raises(ValueError, match="one boolean per row"):
        ep._mask([True], 3, default=True)


# --------------------------------------------------------------------------- embedding map


def test_build_embedding_figure_trace_order_grey_first_and_slices_cover_rows_once():
    frame = _frame()
    in_filter = np.array([i % 4 != 0 for i in range(len(frame))])
    fig, slices = ep.build_embedding_figure(frame, color="predicted_class", in_filter=in_filter)
    assert [t.type for t in fig.data] == ["scattergl"] * len(fig.data)
    assert [t.name for t in fig.data] == ["Filtered out", "a", "b", ep.NONE_LABEL]
    assert slices.roles == ("filtered_out", "group", "group", "group")
    assert sorted(slices.order.tolist()) == list(range(len(frame)))
    assert slices.bounds[0] == (0, int((~in_filter).sum()))
    for curve, trace in enumerate(fig.data):
        rows = slices.rows_for_trace(curve)
        np.testing.assert_array_equal(np.asarray(trace.x), frame["x"].to_numpy(np.float32)[rows])
        np.testing.assert_array_equal(np.asarray(trace.y), frame["y"].to_numpy(np.float32)[rows])
    assert set(slices.rows_for_trace(0).tolist()) == set(np.flatnonzero(~in_filter).tolist())
    assert fig.layout.dragmode == "lasso"
    assert fig.data[0].hoverinfo == "skip"


def test_build_embedding_figure_customdata_is_python_lists_with_track_time_object():
    frame = _frame()
    fig, slices = ep.build_embedding_figure(frame, color="predicted_class")
    payload = json.loads(fig.to_json())
    for curve, trace in enumerate(payload["data"]):
        assert isinstance(trace["customdata"], list), "numpy customdata never reaches Dash events"
        rows = slices.rows_for_trace(curve)
        for row, cd in zip(rows.tolist(), trace["customdata"], strict=True):
            track = frame["track_id"].iat[row]
            assert cd == [None if np.isnan(track) else int(track), int(frame["timepoint"].iat[row]), 100 + row]
    # x/y stay compact float32 (typed arrays on the wire from plotly 6).
    assert np.asarray(fig.data[0].x).dtype == np.float32
    if _PLOTLY_TYPED_ARRAYS:
        assert payload["data"][0]["x"]["dtype"] == "f4"


def test_build_embedding_figure_nan_category_is_grey_none_last():
    fig, _ = ep.build_embedding_figure(_frame(), color="predicted_class")
    none = fig.data[-1]
    assert none.name == ep.NONE_LABEL
    assert none.marker.color == ep._NONE_COLOR
    assert "predicted_class: (none)" in none.hovertemplate


def test_build_embedding_figure_color_map_order_then_natural_order():
    frame = _frame(6).assign(cls=["S10", "S2", "keep", "S10", "S2", "keep"])
    fig, _ = ep.build_embedding_figure(frame, color="cls", color_map={"keep": "#123456", "absent": "#000000"})
    assert [t.name for t in fig.data] == ["keep", "S2", "S10"]
    assert fig.data[0].marker.color == "#123456"
    assert fig.layout.legend.title.text == "cls"


def test_build_embedding_figure_colors_follow_the_group_not_the_filter():
    frame = _frame()
    full, _ = ep.build_embedding_figure(frame, color="predicted_class")
    only_b = (frame["predicted_class"] == "b").to_numpy()
    filtered, _ = ep.build_embedding_figure(frame, color="predicted_class", in_filter=only_b, hide_filtered=True)
    colors = {t.name: t.marker.color for t in full.data}
    for trace in filtered.data:
        assert trace.marker.color == colors[trace.name]


def test_build_embedding_figure_numeric_color_has_colorbar_and_clips_outliers():
    frame = _frame(200)
    frame["volume"] = np.r_[np.linspace(0.0, 10.0, 199), 1e6]
    frame.loc[3, "volume"] = np.nan
    fig, slices = ep.build_embedding_figure(frame, color="volume", label_fn=lambda c: c.upper())
    axis = fig.layout.coloraxis
    assert axis.colorbar.title.text == "VOLUME"
    assert axis.cmax < 1e6 and axis.cmax == pytest.approx(np.nanpercentile(frame["volume"], 99))
    assert axis.cmin == pytest.approx(np.nanpercentile(frame["volume"], 1))
    value_trace, none_trace = fig.data
    assert value_trace.marker.coloraxis == "coloraxis"
    assert "%{marker.color:.4g}" in value_trace.hovertemplate
    assert value_trace.showlegend is False
    assert none_trace.name == ep.NONE_LABEL and slices.rows_for_trace(1).tolist() == [3]
    assert fig.layout.legend.orientation == "h"


def test_build_embedding_figure_constant_numeric_color_leaves_range_automatic():
    frame = _frame().assign(volume=5.0)
    fig, _ = ep.build_embedding_figure(frame, color="volume")
    assert fig.layout.coloraxis.cmin is None and fig.layout.coloraxis.cmax is None


def test_build_embedding_figure_color_kind_overrides_dtype():
    frame = _frame().assign(code=[1, 2] * 6, text_num=["1.5", "x"] * 6)
    categorical, _ = ep.build_embedding_figure(frame, color="code", color_kind="categorical")
    assert [t.name for t in categorical.data] == ["1", "2"]
    numeric, slices = ep.build_embedding_figure(frame, color="text_num", color_kind="numeric")
    assert [t.name for t in numeric.data] == ["text_num", ep.NONE_LABEL]
    assert len(slices.rows_for_trace(1)) == 6


def test_build_embedding_figure_hide_filtered_drops_grey_trace():
    frame = _frame()
    in_filter = np.array([i % 2 == 0 for i in range(len(frame))])
    fig, slices = ep.build_embedding_figure(frame, color="predicted_class", in_filter=in_filter, hide_filtered=True)
    assert "filtered_out" not in slices.roles
    assert all(t.name != "Filtered out" for t in fig.data)
    assert sorted(slices.order.tolist()) == np.flatnonzero(in_filter).tolist()


def test_build_embedding_figure_all_filtered_and_hidden_says_so():
    fig, slices = ep.build_embedding_figure(_frame(), in_filter=np.zeros(12, bool), hide_filtered=True)
    assert len(fig.data) == 0
    assert fig.layout.annotations[0].text == "All 12 objects are filtered out"
    assert slices.order.size == 0 and slices.n_rows == 12


def test_build_embedding_figure_empty_frame_shows_message():
    fig, slices = ep.build_embedding_figure(
        _frame().iloc[:0], empty_message="No objects after feature cleaning: 9,815 rows had missing values"
    )
    assert len(fig.data) == 0
    assert fig.layout.annotations[0].text.startswith("No objects after feature cleaning")
    assert slices.bounds == ()


def test_build_embedding_figure_highlight_draws_on_top_and_fades_the_rest():
    frame = _frame()
    highlight = np.zeros(len(frame), bool)
    highlight[[0, 5, 6]] = True
    in_filter = np.ones(len(frame), bool)
    in_filter[6] = False  # a filtered-out row is never highlighted
    fig, slices = ep.build_embedding_figure(
        frame, color="predicted_class", in_filter=in_filter, highlight_mask=highlight
    )
    top = fig.data[-1]
    assert top.name == "Selected" and slices.roles[-1] == "highlight"
    assert slices.rows_for_trace(len(fig.data) - 1).tolist() == [0, 5]
    colors = {t.name: t.marker.color for t in fig.data[1:-1]}
    assert list(top.marker.color) == [colors["b"], colors["a"]]
    assert [cd[4] for cd in top.customdata] == ["b", "a"]
    assert [cd[:3] for cd in top.customdata] == [[0, 0, 100], [None, 1, 105]]
    assert all(t.marker.opacity == ep._FADED_OPACITY for t in fig.data[1:-1])
    assert "%{customdata[3]}" in top.hovertemplate and "%{customdata[4]}" in top.hovertemplate


def test_build_embedding_figure_numeric_highlight_samples_the_color_axis():
    frame = _frame()
    frame.loc[2, "volume"] = np.nan
    fig, _ = ep.build_embedding_figure(frame, color="volume", highlight_mask=[i in (0, 2, 11) for i in range(12)])
    top = fig.data[-1]
    assert list(top.marker.color)[1] == ep._NONE_COLOR
    assert all(str(c).startswith("rgb") for c in (top.marker.color[0], top.marker.color[2]))
    assert top.customdata[1][4] == ep.NONE_LABEL


def test_numeric_colors_clips_to_the_axis_range_and_greys_missing():
    colors = ep._numeric_colors(
        np.array([-5.0, 0.0, 1.0, 9.0, np.nan]), {"colorscale": "Viridis", "cmin": 0.0, "cmax": 1.0}
    )
    assert colors[0] == colors[1] and colors[2] == colors[3]
    assert colors[1] != colors[2] and colors[4] == ep._NONE_COLOR
    assert ep._numeric_colors(np.array([np.nan]), {"colorscale": "Viridis"}) == [ep._NONE_COLOR]


def test_build_embedding_figure_many_categories_share_one_trace():
    frame = _frame(40).assign(well=[f"W{i}" for i in range(40)])
    frame["well"] = frame["well"].where(np.arange(40) != 7, None)
    fig, slices = ep.build_embedding_figure(frame, color="well", max_legend_categories=30)
    (trace,) = fig.data
    assert slices.roles == ("group",) and trace.showlegend is False
    wells = [ep.NONE_LABEL if pd.isna(w) else w for w in frame["well"]]
    names = sorted(set(wells) - {ep.NONE_LABEL}, key=ep._natural_key) + [ep.NONE_LABEL]
    m = len(names)
    assert trace.marker.cmin == 0.5 and trace.marker.cmax == m + 0.5
    scale = [tuple(s) for s in trace.marker.colorscale]
    assert scale[0][0] == 0 and scale[-1][0] == 1
    assert scale[-1][1] == ep._NONE_COLOR
    codes = np.asarray(trace.marker.color)
    rows = slices.rows_for_trace(0)
    for code, row in zip(codes, rows, strict=True):
        assert names[int(code) - 1] == wells[row]
    assert [cd[3] for cd in trace.customdata][:2] == [names[int(c) - 1] for c in codes[:2]]
    assert "%{customdata[3]}" in trace.hovertemplate


def test_build_embedding_figure_many_scenes_reuse_scene_text():
    frame = _frame(40).assign(scene_key=[f"plate_S{i}" for i in range(40)])
    fig, _ = ep.build_embedding_figure(frame, color="scene_key", max_legend_categories=30)
    (trace,) = fig.data
    assert all(len(cd) == 3 for cd in trace.customdata)
    assert trace.hovertemplate.count("%{text}") == 2
    assert set(trace.text) == {f"S{i}" for i in range(40)}


def test_build_embedding_figure_hover_scene_literal_for_single_scene_traces():
    frame = _frame()
    single = frame.assign(scene_key="plate_A1_S0")
    fig, _ = ep.build_embedding_figure(single, color="predicted_class")
    assert fig.data[0].text is None
    assert fig.data[0].hovertemplate.startswith("plate_A1_S0 · t %{customdata[1]} · object %{customdata[2]}")
    by_scene, _ = ep.build_embedding_figure(frame, color="scene_key")
    assert [t.text for t in by_scene.data] == [None, None, None]
    assert by_scene.data[1].hovertemplate.startswith("S1 ·")
    mixed, _ = ep.build_embedding_figure(frame, color="predicted_class")
    assert mixed.data[0].hovertemplate.startswith("%{text} ·")
    assert set(mixed.data[0].text) <= {"S0", "S1", "S2"}


def test_build_embedding_figure_hover_omits_absent_keys_and_escapes_labels():
    frame = pd.DataFrame({"x": [0.0, 1.0], "y": [1.0, 0.0], "kind": ["<b>", "a%{b}"]})
    fig, _ = ep.build_embedding_figure(frame, color="kind", label_fn=lambda c: "Kind & co")
    assert fig.data[0].hovertemplate == "Kind &amp; co: &lt;b&gt;<extra></extra>"
    assert fig.data[1].hovertemplate == "Kind &amp; co: a%&#123;b}<extra></extra>"
    assert fig.data[0].customdata == ([None, None, None],)
    plain, _ = ep.build_embedding_figure(frame)
    assert plain.data[0].hovertemplate == "<extra></extra>"
    assert plain.data[0].showlegend is False


def test_build_embedding_figure_unknown_color_column_draws_uncoloured():
    fig, _ = ep.build_embedding_figure(_frame(), color="not_a_column")
    assert [t.name for t in fig.data] == ["objects"]


def test_build_embedding_figure_track_shown_only_when_tracked():
    frame = _frame().assign(track_id=np.nan)
    fig, _ = ep.build_embedding_figure(frame)
    assert "track" not in fig.data[0].hovertemplate
    tracked, _ = ep.build_embedding_figure(_frame())
    assert "track %{customdata[0]}" in tracked.data[0].hovertemplate


@pytest.mark.skipif(not _PLOTLY_TYPED_ARRAYS, reason="the 6 MB budget assumes plotly>=6 base64 typed arrays")
def test_build_embedding_figure_json_stays_under_6mb_for_117k_points():
    """Guards the payload: list customdata plus long scene keys must not regress past 6 MB."""
    n = 117_000
    rng = np.random.default_rng(1)
    wells = [f"{r}{c}" for r in "BCDEFG" for c in range(2, 12)]
    scene_ids = rng.integers(0, 263, n)
    frame = pd.DataFrame(
        {
            "x": rng.normal(size=n),
            "y": rng.normal(size=n),
            "scene_key": [f"{s}_3500008816_20260624_{wells[s % 60]}_{s}_S0" for s in scene_ids],
            "timepoint": rng.integers(0, 200, n),
            "object_id": rng.integers(1, 3000, n),
            "track_id": np.where(rng.random(n) < 0.9, rng.integers(1, 50_000, n), np.nan),
            "predicted_class": rng.choice(["interphase", "prophase", "metaphase", None], n),
            "volume": rng.lognormal(size=n),
        }
    )
    # The two largest payloads (measured: none 4.90 MB, class 4.90, volume 5.68, scene_key 5.54).
    for color in ("volume", "scene_key"):
        fig, _ = ep.build_embedding_figure(frame, color=color)
        size = len(fig.to_json())
        assert size < 6_000_000, f"color={color}: {size / 1e6:.2f} MB"


# --------------------------------------------------------------------------- PCA panels


def test_variance_caption():
    assert ep.variance_caption([0.081, 0.063, 0.01]) == "PC1+PC2 = 14.4% of variance"
    assert ep.variance_caption([0.5]) == "PC1 = 50.0% of variance"
    assert ep.variance_caption([]) == ""


def test_build_scree_figure_cumulative_is_monotone_on_one_axis():
    evr = [0.3, np.nan, 0.2, -0.01, 0.1] + [0.01] * 30
    fig = ep.build_scree_figure(evr, max_components=20)
    bars, line = fig.data
    assert list(bars.x) == [f"PC{i}" for i in range(1, 21)]
    assert np.all(np.asarray(bars.y) >= 0)
    cumulative = np.asarray(line.y)
    assert np.all(np.diff(cumulative) >= 0)
    assert cumulative[-1] == pytest.approx(100 * (0.3 + 0.2 + 0.1 + 0.15))
    assert fig.layout.title.text == "PC1+PC2 = 30.0% of variance"
    assert "yaxis2" not in fig.to_plotly_json()["layout"]


def test_build_scree_figure_without_values_shows_message():
    fig = ep.build_scree_figure([])
    assert len(fig.data) == 0 and "run PCA first" in fig.layout.annotations[0].text


def test_category_color_map_known_categories_keep_their_slot():
    small = ep.category_color_map(["Size", "Texture"])
    large = ep.category_color_map(["Zernike", "Texture", "Size", "Shape", "Other", "Custom2", "Custom10"])
    assert small["Size"] == large["Size"] and small["Texture"] == large["Texture"]
    assert large["Other"] == ep._NONE_COLOR
    assert len({large[c] for c in ("Zernike", "Texture", "Size", "Shape", "Custom2", "Custom10")}) == 6


def _pca():
    features = ["zern_a", "zern_b", "size_vol", "size_area", "int_mean", "tex_contrast"]
    categories = ["Zernike", "Zernike", "Size", "Size", "Intensity", "Texture"]
    components = np.array(
        [
            [0.1, -0.2, 0.7, -0.5, 0.3, 0.05],
            [0.6, 0.6, 0.1, 0.0, -0.2, 0.4],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ]
    )
    return components, features, categories


def test_build_loadings_figure_shows_top_k_sorted_by_absolute_loading():
    components, features, categories = _pca()
    fig = ep.build_loadings_figure(components, features, categories, pc=1, top_k=4, label_fn=str.upper)
    yaxis = fig.layout.yaxis
    assert list(yaxis.categoryarray) == ["size_vol", "size_area", "int_mean", "zern_b"]
    assert list(yaxis.ticktext) == ["SIZE_VOL", "SIZE_AREA", "INT_MEAN", "ZERN_B"]
    assert yaxis.autorange == "reversed"
    bars = {y: x for trace in fig.data for y, x in zip(trace.y, trace.x, strict=True)}
    assert bars == {"size_vol": 0.7, "size_area": -0.5, "int_mean": 0.3, "zern_b": -0.2}
    assert sum(len(t.y) for t in fig.data) == 4
    colors = ep.category_color_map(categories)
    assert {t.name: t.marker.color for t in fig.data} == {c: colors[c] for c in ("Size", "Intensity", "Zernike")}
    assert fig.layout.xaxis.title.text == "PC1 loading"


def test_build_loadings_figure_pc_out_of_range_and_shape_mismatch():
    components, features, categories = _pca()
    fig = ep.build_loadings_figure(components, features, categories, pc=7)
    assert "PC7 is not available" in fig.layout.annotations[0].text
    with pytest.raises(ValueError, match="one name and one category"):
        ep.build_loadings_figure(components, features[:-1], categories, pc=1)


def test_build_loadings_figure_custom_category_colors():
    components, features, categories = _pca()
    fig = ep.build_loadings_figure(components, features, categories, top_k=1, category_colors={"Size": "#abcdef"})
    assert fig.data[0].marker.color == "#abcdef"


def test_category_contributions_sum_to_one_per_pc():
    components, _, categories = _pca()
    shares = ep.category_contributions(components, categories, pcs=(1, 2, 3, 9))
    assert list(shares.columns) == ["PC1", "PC2", "PC3"]
    assert list(shares.index) == ["Zernike", "Size", "Intensity", "Texture"]
    np.testing.assert_allclose(shares[["PC1", "PC2"]].sum().to_numpy(), [1.0, 1.0])
    pc1 = components[0] ** 2
    assert shares.loc["Size", "PC1"] == pytest.approx((pc1[2] + pc1[3]) / pc1.sum())
    assert shares["PC3"].sum() == 0.0
    with pytest.raises(ValueError, match="categories"):
        ep.category_contributions(components, categories[:-1])


def test_build_category_contribution_figure_stacks_to_100_percent():
    components, _, categories = _pca()
    fig = ep.build_category_contribution_figure(components, categories)
    assert fig.layout.barmode == "stack"
    totals = np.sum([np.asarray(t.y) for t in fig.data], axis=0)
    np.testing.assert_allclose(totals, [100.0, 100.0])
    assert [t.name for t in fig.data] == ["Zernike", "Size", "Intensity", "Texture"]
    empty = ep.build_category_contribution_figure(components, categories, pcs=(8,))
    assert len(empty.data) == 0 and "No principal components" in empty.layout.annotations[0].text
