"""The untracked population time course (P1-14): the per-frame SQL summary and its line chart.

:func:`bfs2.analytics.viewer_kpis.population_timecourse` counts every object of a frame and
summarises a feature's median / IQR / mean in one pass (the chart and the time-course fits
read the same numbers); :func:`bfs2.analytics.track_plots.build_population_timecourse` draws
one line per group with the IQR as a band and the objects per frame on a second axis.
"""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd
import pytest

from bfs2.analytics.track_plots import POPULATION_CHART_TYPE, ChartSpec, build_population_timecourse
from bfs2.analytics.viewer_kpis import FilteredRelation, population_timecourse


def _relation(frame: pd.DataFrame, where: str = "") -> FilteredRelation:
    con = duckdb.connect()
    con.register("merged_df", frame)
    con.execute("CREATE TABLE merged AS SELECT * FROM merged_df")
    return FilteredRelation(con, "merged", where)


def _objects() -> pd.DataFrame:
    rows = []
    for tp, n in ((0, 3), (1, 5), (2, 8)):
        for i in range(n):
            rows.append({"timepoint": tp, "cls": "A" if i % 2 == 0 else "B", "v": float(10 * tp + i)})
    rows.append({"timepoint": 2, "cls": None, "v": float("nan")})
    rows.append({"timepoint": None, "cls": "A", "v": 1.0})  # no frame: never counted
    return pd.DataFrame(rows)


@pytest.mark.unit
def test_population_timecourse_counts_every_object_and_summarises_finite_values():
    out = population_timecourse(_relation(_objects()), "v")
    assert out["timepoint"].tolist() == [0, 1, 2]
    assert out["n"].tolist() == [3, 5, 9]  # the NaN row is an object of frame 2
    assert out["n_values"].tolist() == [3, 5, 8]
    frame2 = np.arange(8, dtype=float) + 20
    assert out.loc[2, "median"] == pytest.approx(np.median(frame2))
    assert out.loc[2, "q1"] == pytest.approx(np.quantile(frame2, 0.25))
    assert out.loc[2, "q3"] == pytest.approx(np.quantile(frame2, 0.75))
    assert out.loc[2, "mean"] == pytest.approx(frame2.mean())
    assert out.attrs == {"n_groups": 0, "dropped": 0}


@pytest.mark.unit
def test_population_timecourse_without_y_counts_only():
    out = population_timecourse(_relation(_objects()), None)
    assert out["n"].tolist() == [3, 5, 9]
    assert out["median"].isna().all() and out["n_values"].tolist() == [0, 0, 0]


@pytest.mark.unit
def test_population_timecourse_groups_keep_null_and_honour_the_filter():
    out = population_timecourse(_relation(_objects(), "v < 25"), "v", "cls")
    assert list(out.columns[:2]) == ["timepoint", "group"]
    by = {(r.timepoint, r.group): r.n for r in out.itertuples()}
    assert by[(0, "A")] == 2 and by[(0, "B")] == 1 and by[(2, "A")] == 3
    assert out.attrs["n_groups"] == 2


@pytest.mark.unit
def test_population_timecourse_keeps_the_largest_groups():
    frame = pd.DataFrame(
        {"timepoint": [0] * 10 + [1] * 10, "g": ["big"] * 12 + ["mid"] * 5 + ["small"] * 2 + [None], "v": 1.0}
    )
    out = population_timecourse(_relation(frame), "v", "g", max_groups=2)
    assert set(out["group"]) == {"big", "mid"}
    assert out.attrs == {"n_groups": 4, "dropped": 2}
    # A NULL group can be one of the largest ones and is then kept.
    nulls = pd.DataFrame({"timepoint": [0] * 6, "g": [None] * 4 + ["x", "y"], "v": 1.0})
    kept = population_timecourse(_relation(nulls), "v", "g", max_groups=1)
    assert kept["group"].isna().all() and kept["n"].tolist() == [4]


def _summary(groups=("a", "b")) -> pd.DataFrame:
    rows = []
    for g in groups:
        for tp in range(4):
            rows.append({"timepoint": tp, "group": g, "n": 10 + tp, "median": 5.0 + tp, "q1": 4.0 + tp, "q3": 6.0 + tp})
    return pd.DataFrame(rows)


@pytest.mark.unit
def test_population_chart_draws_a_band_median_and_count_axis_per_group():
    spec = ChartSpec(chart_type=POPULATION_CHART_TYPE, y="v", x_time_interval_min=30, x_time_unit="hours")
    spec.color_map = {"a": "#ff0000"}
    fig = build_population_timecourse(_summary(), spec, y="v")
    names = [t.name for t in fig.data]
    assert names == ["IQR · a", "a", "a · objects", "IQR · b", "b", "b · objects"]
    band, median, count = fig.data[:3]
    assert band.fill == "toself" and band.fillcolor == "rgba(255,0,0,0.18)"
    assert median.line.color == "#ff0000" and list(median.x) == [0.0, 0.5, 1.0, 1.5]
    assert count.yaxis == "y2" and count.line.dash == "dot"
    assert list(median.customdata[1]) == [None, 1, "a", 11]
    assert fig.layout.xaxis.title.text == "Time (h)"
    assert fig.layout.yaxis2.title.text == "Objects per frame"
    assert fig.data[4].line.color != "#ff0000"  # b falls back to the palette


@pytest.mark.unit
def test_population_chart_without_y_draws_the_counts_on_the_left_axis():
    frame = _summary(groups=("a",)).drop(columns=["group"])
    frame["median"] = np.nan
    fig = build_population_timecourse(frame, ChartSpec(chart_type=POPULATION_CHART_TYPE), y=None)
    assert len(fig.data) == 1 and fig.data[0].name == "objects per frame"
    assert fig.data[0].yaxis in (None, "y") and fig.layout.yaxis.title.text == "Objects per frame"
    assert "yaxis2" not in fig.layout.to_plotly_json()


@pytest.mark.unit
def test_population_chart_empty_frame_and_note():
    empty = build_population_timecourse(pd.DataFrame(), ChartSpec(chart_type=POPULATION_CHART_TYPE))
    assert "No objects" in empty.layout.annotations[0].text
    noted = build_population_timecourse(
        _summary(), ChartSpec(chart_type=POPULATION_CHART_TYPE), y="v", note="3 left out"
    )
    assert any(a.text == "3 left out" for a in noted.layout.annotations)


@pytest.mark.unit
def test_population_chart_labels_a_missing_group():
    frame = _summary(groups=("a",))
    frame = pd.concat([frame, frame.assign(group=None)], ignore_index=True)
    fig = build_population_timecourse(frame, ChartSpec(chart_type=POPULATION_CHART_TYPE), y="v")
    assert "(none)" in [t.name for t in fig.data]
