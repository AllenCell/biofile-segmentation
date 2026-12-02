"""Whole-view snapshot: the filter description, the offline HTML document and the zip bundle."""

from __future__ import annotations

import json
import zipfile

import pytest

from bfs2.analytics.store_filters import CategoricalPredicate, FilterSpec, NumericPredicate, QCPredicate
from bfs2.analytics.view_snapshot import (
    SnapshotKpi,
    SnapshotPanel,
    build_view_snapshot_html,
    describe_filter_spec,
    snapshot_figure,
    write_view_snapshot,
)


def _fig(title: str, **layout) -> dict:
    return {"data": [{"type": "scatter", "x": [1, 2], "y": [3, 4]}], "layout": {"title": {"text": title}, **layout}}


@pytest.mark.unit
def test_describe_filter_spec_is_empty_for_an_unfiltered_view():
    assert describe_filter_spec(FilterSpec()) == []
    assert describe_filter_spec(None) == []


@pytest.mark.unit
def test_describe_filter_spec_gives_one_line_per_active_clause():
    spec = FilterSpec(
        scene="S3",
        track_ids=(1, 2),
        classes=("mitotic",),
        timepoint_range=(0.0, 15.0),
        numeric_ranges=(("vol", 100.0, 900.0),),
        confidence_range=(0.6, 1.0),
        outlier_col="__volume__",
        outlier_factor=2.5,
        outlier_direction="above",
        min_track_length=5,
    )
    lines = describe_filter_spec(spec, {"vol": "Volume (µm³)"})
    assert lines == [
        "Scene: S3",
        "Tracks: 1, 2",
        "Class (predicted_class): mitotic",
        "Timepoints: 0–15",
        "Volume (µm³): 100–900",
        "Classifier confidence: 0.6–1",
        "QC size outlier rule: hide objects with size (volume or area) above 2.5× the median",
        "QC min track length: hide tracks shorter than 5 timepoints",
    ]


@pytest.mark.unit
def test_describe_filter_spec_leaves_out_windows_that_cover_the_whole_range():
    spec = FilterSpec(timepoint_range=(1.0, 1.0), numeric_ranges=(("vol", 0.0, 10.0), ("int", 2.0, 9.0)))
    bounds = {"timepoint": (1, 1), "vol": (0.0, 10.0), "int": (0.0, 10.0)}
    assert describe_filter_spec(spec, bounds=bounds) == ["int: 2–9"]
    assert describe_filter_spec(FilterSpec(timepoint_range=(0.0, 5.0)), bounds={"timepoint": (0, 9)}) == [
        "Timepoints: 0–5"
    ]


@pytest.mark.unit
def test_describe_filter_spec_covers_the_v2_fields_and_show_only_qc():
    spec = FilterSpec(
        scenes=tuple(f"S{i}" for i in range(10)),
        datasets=("lp25",),
        object_keys=(("S0", 0, 1), ("S0", 0, 2)),
        numeric=(
            NumericPredicate("int", lo=5.0, hi=None, mode="percentile", include_missing=True),
            NumericPredicate("area", lo=1.0, hi=2.0, invert=True),
            NumericPredicate("open"),
        ),
        categorical=(CategoricalPredicate("Metadata_Well", ("B02",), exclude=True), CategoricalPredicate("x")),
        qc=(
            QCPredicate("size_outlier", mode="only", factor=3.0, direction="both"),
            QCPredicate("short_track", min_length=4),
            QCPredicate("edge"),
        ),
        outlier_col="vol",
        outlier_factor=2.0,
        outlier_direction="below",
        qc_invert=True,
    )
    lines = describe_filter_spec(spec)
    assert "Scenes: S0, S1, S2, S3, S4, S5, S6, S7 (+2 more)" in lines
    assert "Projects: lp25" in lines
    assert "Selected objects: 2" in lines
    assert "int: ≥ 5th percentile (missing values kept)" in lines
    assert "area: outside 1–2" in lines
    assert "Metadata_Well is not B02" in lines
    assert not any(line.startswith(("open", "x ")) for line in lines)
    assert "QC size outlier rule: show only objects with vol below the median / 2" in lines
    assert "QC size outlier: show only size above 3× or below 1/3× the median" in lines
    assert "QC short track: hide tracks shorter than 4 timepoints" in lines
    assert "QC edge: hide objects touching the image border" in lines


@pytest.mark.unit
def test_snapshot_figure_gives_transparent_figures_the_dark_paper_and_drops_ui_state():
    fig = snapshot_figure(
        {
            "data": [{"type": "scatter", "selectedpoints": [1]}],
            "layout": {"paper_bgcolor": "rgba(0,0,0,0)", "uirevision": "x", "dragmode": "lasso"},
        }
    )
    assert fig["layout"]["paper_bgcolor"] == "#0f1117" and fig["layout"]["template"] == "plotly_dark"
    assert "uirevision" not in fig["layout"] and "dragmode" not in fig["layout"]
    assert "selectedpoints" not in fig["data"][0]
    themed = snapshot_figure({"data": [], "layout": {"template": {"layout": {"paper_bgcolor": "rgb(17,17,17)"}}}})
    assert "paper_bgcolor" not in themed["layout"]
    pytest.importorskip("plotly")
    import plotly.graph_objects as go

    assert snapshot_figure(go.Figure(layout={"paper_bgcolor": "#ffffff"}))["layout"]["paper_bgcolor"] == "#ffffff"


@pytest.mark.unit
def test_snapshot_figure_keeps_a_plotly_figures_arrays_as_json_arrays():
    """A plotly.express figure holds numpy arrays; they must stay arrays, not text like "['B02' 'B03']"."""
    px = pytest.importorskip("plotly.express")
    import pandas as pd
    import plotly.io as pio

    frame = pd.DataFrame({"well": ["B02", "B03", "B04"], "volume": [410.0, 520.5, 388.25], "scene": ["S0", "S1", "S2"]})
    figure = px.scatter(frame, x="well", y="volume", hover_data=["scene"])
    trace = snapshot_figure(figure)["data"][0]
    assert trace["x"] == ["B02", "B03", "B04"]
    assert trace["customdata"] == [["S0"], ["S1"], ["S2"]]
    # Numbers stay numbers: a list, or plotly's own typed array ({"dtype", "bdata"}), never text.
    assert not isinstance(trace["y"], str)
    # The zip's figures/NN_*.json is this dict: plotly reopens it with every point.
    restored = pio.from_json(json.dumps(snapshot_figure(figure)))
    assert list(restored.data[0].x) == ["B02", "B03", "B04"]


@pytest.mark.unit
def test_build_view_snapshot_html_holds_every_panel_once_offline():
    pytest.importorskip("plotly")
    panels = [
        SnapshotPanel("Volume over time", "main chart", _fig("Volume over time")),
        SnapshotPanel("Histogram", "histogram", _fig("Histogram")),
        SnapshotPanel("Lineage", "lineage", _fig("Lineage")),
        SnapshotPanel("Table", "table", table=(("scene_key", "object_id"), (("S0", 1), ("S0", 2)))),
        SnapshotPanel("Plate map", "plate_map", note="this panel type has no figure to capture"),
    ]
    html = build_view_snapshot_html(
        panels,
        filters=["Scene: S0", "QC size outlier rule: hide objects with <script> above 2.5× the median"],
        kpis=[SnapshotKpi("Objects", "289", "of 338 · 49 hidden by QC")],
        view_config={"layout": [{"i": "panel-chart"}], "filters_version": 2},
        provenance={"project": "C:/p"},
        generated_at="2026-11-12T10:00:00",
    )
    assert html.count('class="plot-spec"') == 3
    assert html.count('id="plotlyjs"') == 1 and 'src="https://cdn.plot.ly' not in html
    assert "Scene: S0" in html and "&lt;script&gt; above" in html
    assert "289" in html and "of 338 · 49 hidden by QC" in html
    assert '<table class="report-table' in html and ">S0<" in html
    assert "Plate map (plate_map)" in html and "not captured" in html
    assert "view_config.json" in html and "filters_version" in html
    assert "Provenance" in html and "C:/p" in html


@pytest.mark.unit
def test_build_view_snapshot_html_says_when_nothing_is_filtered():
    html = build_view_snapshot_html([], filters=[], kpis=[])
    assert "No filters are active" in html and "The view had no panels." in html
    assert 'id="plotlyjs"' not in html


@pytest.mark.unit
def test_write_view_snapshot_html_and_zip(tmp_path):
    pytest.importorskip("plotly")
    panels = [
        SnapshotPanel("Main", "main chart", _fig("Main")),
        SnapshotPanel("Rows", "table", table=(("a",), ((1,),))),
        SnapshotPanel("Plate map", "plate_map", note="no figure"),
    ]
    filters = ["Scene: S0"]
    kpis = [SnapshotKpi("Objects", "4", "of 4 · none hidden")]
    doc = build_view_snapshot_html(panels, filters=filters, kpis=kpis)
    html_path = write_view_snapshot(tmp_path, "bfs_view_x", doc)
    assert html_path.name == "bfs_view_x.html" and b"\r\n" not in html_path.read_bytes()
    zip_path = write_view_snapshot(
        tmp_path, "bfs_view_x", doc, fmt="zip", panels=panels, filters=filters, kpis=kpis, view_config={"k": 1}
    )
    with zipfile.ZipFile(zip_path) as zf:
        names = set(zf.namelist())
        assert {"snapshot.html", "filters.txt", "kpis.csv", "view_config.json", "manifest.json"} <= names
        assert "figures/01_main.json" in names
        assert json.loads(zf.read("figures/01_main.json"))["layout"]["title"]["text"] == "Main"
        assert zf.read("filters.txt").decode() == "Scene: S0\n"
        assert zf.read("kpis.csv").decode().splitlines() == ["label,value,detail", "Objects,4,of 4 · none hidden"]
        manifest = json.loads(zf.read("manifest.json"))["panels"]
        assert [p["kind"] for p in manifest] == ["main chart", "table", "plate_map"]
        assert manifest[1]["table_rows"] == 1 and "figure" not in manifest[2]
    with pytest.raises(ValueError):
        write_view_snapshot(tmp_path, "x", doc, fmt="pdf")
    with pytest.raises(ValueError):
        write_view_snapshot(tmp_path, "..", doc)
