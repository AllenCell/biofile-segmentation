"""bfs_plot and bfs_fit_curve: charts and curve fits Claude sees as images, with the numbers as text."""

from __future__ import annotations

import asyncio
import base64
import json
import math
import shutil
from pathlib import Path
from typing import get_args

import pytest

pytest.importorskip("mcp")
pytest.importorskip("duckdb")
pytest.importorskip("plotly")
pytest.importorskip("scipy")
pytest.importorskip("pyarrow")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from mcp.types import ImageContent, TextContent  # noqa: E402

from bfs2.analytics.curve_fits import MODELS  # noqa: E402
from bfs2.analytics.explore.render import RenderedFigure  # noqa: E402
from bfs2.analytics.explore.structured_query import OPERATORS  # noqa: E402
from bfs2.analytics.explore.views import ViewCache  # noqa: E402
from bfs2.analytics.track_plots import CHART_TYPES  # noqa: E402
from bfs2.config.params_io import ensure_default_params  # noqa: E402
from bfs2.ui.assistant import plot_tools as P  # noqa: E402
from bfs2.ui.assistant.session import FIGURES_DIRNAME, AssistantSession  # noqa: E402
from bfs2.ui.assistant.tools import AssistantTools  # noqa: E402

pytestmark = pytest.mark.unit

#: A 1x1 PNG.
PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
)
CHAIN = "_Denoised_Crop"
VOL = f"gpu_volume_um3_C0_nuclei{CHAIN}"
INT = f"gpu_int_mean_C0_nuclei{CHAIN}"
STEM = "plate"
DOSES = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0)


def _hill4(dose: float, ec50: float) -> float:
    return 100.0 + 200.0 / (1.0 + ec50 / dose) if dose > 0 else 100.0


def _plate(root: Path, *, ec50: float = 1.0, per_well: int = 12, plates: bool = False) -> Path:
    """27 wells (3 DMSO, 8 doses x 3), volume a 4PL of dose with EC50 ``ec50`` uM, classes a/b."""
    rng = np.random.default_rng(0)
    wells = [("DMSO", 0.0)] * 3 + [(f"{d:g} uM", d) for d in DOSES for _ in range(3)]
    rows = []
    for s, (label, dose) in enumerate(wells):
        for o in range(1, per_well + 1):
            rows.append(
                {
                    "scene_id": f"{STEM}_S{s}",
                    "timepoint": 0,
                    "object_id": o,
                    VOL: _hill4(dose, ec50) + float(rng.normal(0, 2)),
                    INT: float(10 * o + s),
                    f"gpu_centroid_x_um_C0_nuclei{CHAIN}": float(o),
                    f"gpu_centroid_y_um_C0_nuclei{CHAIN}": float(s),
                    f"gpu_centroid_z_um_C0_nuclei{CHAIN}": float(o + s),
                    "Metadata_Well": f"W{s:02d}",
                    "Metadata_Concentration": label,
                    **({"Metadata_Plate": f"P{int(dose > 1)}" if dose else "P0"} if plates else {}),
                }
            )
    frame = pd.DataFrame(rows)
    (root / "features").mkdir(parents=True)
    frame.to_parquet(root / "features" / "features.parquet")
    run = root / "classifier_predictions" / "rf_20260101"
    run.mkdir(parents=True)
    preds = frame[["scene_id", "timepoint", "object_id"]].assign(
        predicted_class=np.where(frame["object_id"] % 2 == 1, "a", "b")
    )
    preds[frame["object_id"] != 2].to_csv(run / "predictions.csv", index=False)  # object 2 unclassified
    return root


def _timelapse(root: Path, *, tracks: int = 6, timepoints: int = 10) -> Path:
    rows = [
        {"scene_id": f"{STEM}_S0", "timepoint": t, "object_id": o, VOL: float(100 + 5 * t + o), INT: float(o)}
        for t in range(timepoints)
        for o in range(1, tracks + 1)
    ]
    (root / "features").mkdir(parents=True)
    pd.DataFrame(rows).to_parquet(root / "features" / "features.parquet")
    folder = root / "tracked" / "run0" / f"{STEM}_S0"
    folder.mkdir(parents=True)
    lut = pd.DataFrame(
        [{"scene_id": r["scene_id"], "timepoint": r["timepoint"], "object_id": r["object_id"]} for r in rows]
    ).assign(track_id=lambda d: d["object_id"], parent_id=None)
    lut.to_csv(folder / "object_id_to_track_id.csv", index=False)
    return root


def _frame(root: Path) -> pd.DataFrame:
    return pd.read_parquet(root / "features" / "features.parquet")


@pytest.fixture(autouse=True)
def views():
    cache = ViewCache()
    P._VIEW_CACHE = cache
    yield cache
    cache.close()
    P._VIEW_CACHE = None


@pytest.fixture
def figures(monkeypatch):
    """Every figure handed to the renderer; the renderer returns a fixed PNG (no kaleido needed)."""
    seen: list = []

    def fake(fig, width, height):
        seen.append(fig)
        return RenderedFigure(png=PNG, backend="kaleido", reason="", width=width, height=height)

    monkeypatch.setattr(P, "_render", fake)
    return seen


def _tools(root: Path) -> tuple[AssistantTools, str]:
    csv = root / "configs" / "processing_parameters.csv"
    ensure_default_params(csv)
    session = AssistantSession(root, csv)
    request = session.submit_request("Plot it", model=None, effort=None)
    session.claim_next_request()
    return AssistantTools(session, request_id=lambda: request["id"]), request["id"]


@pytest.fixture
def plate(tmp_path):
    root = _plate(tmp_path / "plate")
    tools, request_id = _tools(root)
    return tools, request_id, root


def _payload(result) -> dict:
    return json.loads(result.content[0].text)


# ---------------------------------------------------------------- vocabularies stay in step with the engines
def test_literals_match_the_engines_they_feed():
    assert set(get_args(P.FitModel)) == set(MODELS) - {"lowess"}
    assert get_args(P.Op) == OPERATORS
    assert set(get_args(P.PlotChart)) <= set(CHART_TYPES)
    assert set(P.PlotTools.TOOL_NAMES) == {"bfs_plot", "bfs_fit_curve"}


def test_tool_definitions_stay_small(tmp_path):
    from bfs2.ui.assistant.server import create_server

    tools, _ = _tools(tmp_path)
    listed = {t.name: t for t in asyncio.run(create_server(tools).list_tools())}
    size = sum(
        len(listed[n].description or "") + len(json.dumps(listed[n].input_schema)) for n in P.PlotTools.TOOL_NAMES
    )
    assert size < 5500, f"bfs_plot + bfs_fit_curve definitions are {size} characters"
    assert all(len(listed[n].description or "") <= 900 for n in P.PlotTools.TOOL_NAMES)


# ---------------------------------------------------------------- bfs_plot
def test_bfs_plot_returns_numbers_then_image_and_shows_it_under_the_reply(plate, figures):
    tools, request_id, root = plate
    result = tools.bfs_plot(chart="box", y="gpu_volume_um3_C0_nuclei", x="predicted_class")
    assert [type(block) for block in result.content] == [TextContent, ImageContent]
    assert base64.b64decode(result.content[1].data) == PNG
    payload = _payload(result)
    assert payload["ok"] is True and payload["axes"]["y"] == "gpu_volume_um3_C0_nuclei", "chain suffix dropped"
    assert payload["figure"]["shown_to_user"] is True
    assert (root / ".bfs_assistant" / FIGURES_DIRNAME / request_id / "fig_1.png").read_bytes() == PNG
    frame = _frame(root)
    assert payload["rows_total"] == len(frame) == payload["rows_plotted"] and payload["sampled"] is False
    assert figures[0].layout.yaxis.title.text == "gpu_volume_um3_C0_nuclei"


def test_bfs_plot_box_summary_matches_pandas_and_labels_groups_as_the_chart_does(plate, figures):
    tools, _, root = plate
    payload = _payload(tools.bfs_plot(chart="box", y="gpu_volume_um3_C0_nuclei", x="predicted_class"))
    frame = _frame(root)
    cls = np.where(frame["object_id"] == 2, "unclassified", np.where(frame["object_id"] % 2 == 1, "a", "b"))
    expected = frame.groupby(cls)[VOL].median()
    got = {g["group"]: g for g in payload["summary"]["groups"]}
    assert set(got) == {"a", "b", "unclassified"}, "the missing class is named as the chart names it"
    for name, median in expected.items():
        assert got[name]["median"] == pytest.approx(median, rel=1e-3)
        assert got[name]["n"] == int((cls == name).sum())


def test_bfs_plot_without_an_image_backend_returns_the_numbers_and_says_why(plate, monkeypatch):
    tools, request_id, root = plate
    monkeypatch.setattr(
        P,
        "_render",
        lambda fig, w, h: RenderedFigure(png=None, backend=None, reason="kaleido is not installed.", width=w, height=h),
    )
    result = tools.bfs_plot(chart="histogram", y="gpu_volume_um3_C0_nuclei")
    assert [type(block) for block in result.content] == [TextContent]
    payload = _payload(result)
    assert payload["ok"] is True and payload["render"]["image"] is False
    assert any("kaleido is not installed." in n and "numbers" in n for n in payload["notes"])
    assert payload["summary"]["groups"][0]["n"] == len(_frame(root))
    assert not (root / ".bfs_assistant" / FIGURES_DIRNAME / request_id).exists(), "no image, nothing attached"


def test_bfs_plot_where_and_scene_filter_the_rows(plate, figures):
    tools, _, root = plate
    payload = _payload(
        tools.bfs_plot(
            chart="scatter",
            y="gpu_volume_um3_C0_nuclei",
            x="gpu_int_mean_C0_nuclei",
            where=[P.Condition(column="predicted_class", op="==", value="a")],
            scene="S3",
        )
    )
    frame = _frame(root)
    expected = ((frame["scene_id"] == f"{STEM}_S3") & (frame["object_id"] % 2 == 1)).sum()
    assert payload["rows_total"] == expected and payload["rows_plotted"] == expected
    assert payload["filters"] == "predicted_class == a and scene_key == S3"
    assert {a["axis"] for a in payload["summary"]["axes"]} == {"x", "y"}


def test_bfs_plot_colours_points_by_the_color_column(plate, figures):
    tools, _, _ = plate
    tools.bfs_plot(
        chart="scatter", y="gpu_volume_um3_C0_nuclei", x="gpu_int_mean_C0_nuclei", color_by="predicted_class"
    )
    legend = {t.name for t in figures[0].data if t.showlegend}
    assert legend == {"a", "b"}, "class colours need a colour map; without one every point is the same colour"
    assert len(set(figures[0].data[0].marker.color)) == 3, "a, b and grey for the unclassified objects"


def test_bfs_plot_sample_is_seeded_reported_and_the_same_twice(plate, figures, monkeypatch):
    tools, _, root = plate
    monkeypatch.setattr(P, "MAX_POINTS", 50)
    calls = [
        _payload(tools.bfs_plot(chart="scatter", y="gpu_volume_um3_C0_nuclei", x="gpu_int_mean_C0_nuclei"))
        for _ in range(2)
    ]
    assert calls[0]["sampled"] is True and calls[0]["rows_plotted"] == 50
    assert calls[0]["rows_with_values"] == len(_frame(root))
    assert any("Sampled" in n and "seed 0" in n for n in calls[0]["notes"])
    first, second = (sorted(zip(f.data[0].x, f.data[0].y, strict=True)) for f in figures)
    assert first == second, "a fixed seed draws the same objects every time"


def test_bfs_plot_samples_a_project_without_a_timepoint_column(tmp_path, figures, monkeypatch):
    """The sample hashes only the keys the view has; hashing a missing timepoint was a BinderException."""
    root = _plate(tmp_path / "plate")
    _frame(root).drop(columns=["timepoint"]).to_parquet(root / "features" / "features.parquet")
    shutil.rmtree(root / "classifier_predictions")  # its join keys on timepoint
    tools, _ = _tools(root)
    monkeypatch.setattr(P, "MAX_POINTS", 50)
    calls = [
        _payload(tools.bfs_plot(chart="scatter", y="gpu_volume_um3_C0_nuclei", x="gpu_int_mean_C0_nuclei"))
        for _ in range(2)
    ]
    assert calls[0]["ok"] is True, calls[0].get("error")
    assert calls[0]["sampled"] is True and calls[0]["rows_plotted"] == 50
    first, second = (sorted(zip(f.data[0].x, f.data[0].y, strict=True)) for f in figures)
    assert first == second, "a fixed seed draws the same objects every time"


class _TableView:
    """A ProjectView stand-in over an in-memory ``merged`` table (``_object_rows`` needs no more)."""

    def __init__(self, frame: pd.DataFrame) -> None:
        import duckdb

        self._con = duckdb.connect()
        self._con.register("frame", frame)
        self._con.execute("CREATE TABLE merged AS SELECT * FROM frame")
        self.columns = {name: dtype for name, dtype, *_ in self._con.execute("DESCRIBE merged").fetchall()}

    def execute(self, sql, params=()):
        return self._con.execute(sql, list(params)).fetchall()

    def close(self) -> None:
        self._con.close()


@pytest.mark.parametrize(
    "keys",
    [["scene_key", "timepoint", "object_id"], ["scene_key", "object_id"], ["scene_key"], []],
    ids=["every_key", "no_timepoint", "scene_only", "no_sample_key"],
)
def test_object_rows_sample_is_the_same_whatever_order_the_rows_are_stored_in(monkeypatch, keys):
    """With all, some or none of scene_key/timepoint/object_id the sample runs and is deterministic."""
    monkeypatch.setattr(P, "MAX_POINTS", 10)
    frame = pd.DataFrame(
        {
            "scene_key": [f"S{i % 3}" for i in range(40)],
            "timepoint": 0,
            "object_id": range(40),
            "x": range(40),
            "y": np.arange(40) * 2.0,
        }
    )
    frame = frame[[*keys, "x", "y"]]
    samples = []
    for stored in (frame, frame.iloc[::-1].reset_index(drop=True).copy()):
        view = _TableView(stored)
        try:
            got = P._object_rows(view, ["x", "y"], frozenset({"x", "y"}), (), ["x", "y"])
        finally:
            view.close()
        assert got.with_values == 40 and len(got.rows) == 10 and "seed 0" in got.sampled
        samples.append(sorted(got.rows))
    assert samples[0] == samples[1]


def test_bfs_plot_samples_whole_tracks_for_a_line_chart(tmp_path, figures, monkeypatch):
    root = _timelapse(tmp_path / "lapse", tracks=6, timepoints=10)
    tools, _ = _tools(root)
    monkeypatch.setattr(P, "MAX_POINTS", 25)
    payload = _payload(tools.bfs_plot(chart="line", y="gpu_volume_um3_C0_nuclei"))
    assert payload["sampled"] is True and payload["rows_plotted"] == 20, "2 of 6 tracks, all 10 frames each"
    assert any("2 of 6 tracks" in n for n in payload["notes"])
    assert all(len(trace.x) == 10 for trace in figures[0].data if trace.mode and "lines" in trace.mode)


def test_bfs_plot_large_distribution_uses_every_value_instead_of_a_sample(plate, figures, monkeypatch):
    tools, _, root = plate
    monkeypatch.setattr(P, "MAX_POINTS", 50)
    payload = _payload(tools.bfs_plot(chart="box", y="gpu_volume_um3_C0_nuclei", x="predicted_class"))
    assert payload["sampled"] is False and payload["rows_plotted"] == len(_frame(root))
    assert any("all" in n and "values" in n for n in payload["notes"])
    frame = _frame(root)
    got = {g["group"]: g for g in payload["summary"]["groups"]}
    assert got["unclassified"]["n"] == int((frame["object_id"] == 2).sum())
    assert got["a"]["median"] == pytest.approx(frame.loc[frame["object_id"] % 2 == 1, VOL].median(), rel=1e-3)
    assert figures[0].layout.yaxis.title.text == "gpu_volume_um3_C0_nuclei"


def test_bfs_plot_per_replicate_draws_one_point_per_well(plate, figures):
    tools, _, root = plate
    payload = _payload(tools.bfs_plot(chart="bar", y="gpu_volume_um3_C0_nuclei", x="Metadata_Well", per="replicate"))
    frame = _frame(root)
    assert payload["rows_plotted"] == frame["Metadata_Well"].nunique() == 27
    medians = frame.groupby("Metadata_Well")[VOL].median()
    got = {g["group"]: g["mean"] for g in payload["summary"]["groups"]}
    for well, value in got.items():
        assert value == pytest.approx(medians[well], rel=1e-3), "the bar of one well is that well's median"
    assert any("Metadata_Well" in n for n in payload["notes"])


def test_bfs_plot_stacked_area_counts_every_object(plate, figures):
    tools, _, root = plate
    payload = _payload(tools.bfs_plot(chart="stacked_area", x="Metadata_Concentration"))
    frame = _frame(root)
    assert payload["summary"]["objects_per_category"] == {
        "a": int((frame["object_id"] % 2 == 1).sum()),
        "b": int(((frame["object_id"] % 2 == 0) & (frame["object_id"] != 2)).sum()),
        "(none)": int((frame["object_id"] == 2).sum()),
    }
    assert payload["summary"]["x_levels"] == 9


def test_bfs_plot_scatter3d_finds_the_centroid_triplet(plate, figures):
    tools, _, _ = plate
    payload = _payload(tools.bfs_plot(chart="scatter3d", color_by="predicted_class", scene="S1"))
    assert payload["axes"]["z"] == "gpu_centroid_z_um_C0_nuclei"
    assert payload["summary"]["ranges"]["gpu_centroid_y_um_C0_nuclei"] == [1.0, 1.0]
    assert figures[0].layout.scene.zaxis.title.text == "gpu_centroid_z_um_C0_nuclei"
    assert payload["summary"]["objects_per_group"] == {"a": 6, "b": 5, "(none)": 1}


def test_bfs_plot_two_projects_are_coloured_by_project(tmp_path, figures):
    a = _plate(tmp_path / "a")
    _plate(tmp_path / "b", ec50=10.0)
    tools, _ = _tools(a)
    payload = _payload(tools.bfs_plot(chart="box", y="gpu_volume_um3_C0_nuclei", projects=[".", "../b"]))
    assert payload["projects"] == ["a", "b"] and payload["axes"]["color_by"] == "project"
    assert {g["group"] for g in payload["summary"]["groups"]} == {"a", "b"}
    assert payload["rows_total"] == 2 * len(_frame(a))


def test_bfs_plot_show_user_false_keeps_the_image_from_the_user(plate, figures):
    tools, request_id, root = plate
    result = tools.bfs_plot(chart="histogram", y="gpu_volume_um3_C0_nuclei", show_user=False)
    assert [type(block) for block in result.content] == [TextContent, ImageContent]
    assert _payload(result)["figure"] == {"shown_to_user": False}
    assert not (root / ".bfs_assistant" / FIGURES_DIRNAME / request_id).exists()


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"chart": "box", "y": "gpu_volum_um3_C0_nuclei"}, "Did you mean"),
        ({"chart": "box", "y": "predicted_class"}, "numeric"),
        ({"chart": "scatter", "y": "gpu_volume_um3_C0_nuclei"}, "needs x"),
        ({"chart": "box"}, "needs y"),
        ({"chart": "pie", "y": "gpu_volume_um3_C0_nuclei"}, "Unknown chart"),
        ({"chart": "scatter3d", "per": "replicate"}, "per='object'"),
        ({"chart": "box", "y": "gpu_volume_um3_C0_nuclei", "projects": ["nowhere"]}, "does not exist"),
    ],
)
def test_bfs_plot_refusals_come_back_as_data(plate, figures, kwargs, message):
    tools, _, _ = plate
    payload = _payload(tools.bfs_plot(**kwargs))
    assert payload["ok"] is False and message in payload["error"]


def test_bfs_plot_reaches_claude_through_the_mcp_server(plate, figures):
    from bfs2.ui.assistant.server import create_server

    tools, _, _ = plate
    server = create_server(tools)
    result = asyncio.run(
        server.call_tool(
            "bfs_plot",
            {
                "chart": "violin",
                "y": "gpu_volume_um3_C0_nuclei",
                "where": [{"column": "Metadata_Concentration", "op": "in", "value": ["DMSO", "30 uM"]}],
            },
        )
    )
    assert [type(block) for block in result.content] == [TextContent, ImageContent]
    assert json.loads(result.content[0].text)["rows_total"] == 6 * 12


# ---------------------------------------------------------------- bfs_fit_curve
def test_fit_curve_on_well_medians_recovers_an_ec50_inside_the_dose_range(plate, figures):
    tools, request_id, root = plate
    result = tools.bfs_fit_curve(x="Metadata_Concentration", y="gpu_volume_um3_C0_nuclei", model="hill4")
    assert [type(block) for block in result.content] == [TextContent, ImageContent]
    payload = _payload(result)
    assert payload["per"] == "replicate" and payload["replicate"] == "Metadata_Well"
    assert payload["points"] == 27 and payload["dose_unit"] == "uM"
    assert payload["x_range_tested"] == {"min": 0.0, "min_above_zero": 0.01, "max": 30.0, "levels": 9}
    (fit,) = payload["fits"]
    assert fit["ok"] is True and fit["derived"]["ec50"] == pytest.approx(1.0, rel=0.15)
    low, high = fit["derived"]["ec50_ci_low"], fit["derived"]["ec50_ci_high"]
    assert 0.01 <= low < 1.0 < high <= 30.0
    assert "ec50_extrapolated" not in fit["flags"] and "pec50" in fit["derived"]
    value, ci_low, ci_high = fit["params"]["top"]
    assert ci_low < value < ci_high and value == pytest.approx(300, rel=0.05)
    assert payload["warnings"] == []
    assert (root / ".bfs_assistant" / FIGURES_DIRNAME / request_id / "fig_1.png").is_file()
    fig = figures[0]
    assert fig.layout.xaxis.type == "log" and "vehicle" in fig.layout.xaxis.ticktext
    assert any(t.name == "4PL (Hill) fit" for t in fig.data), "the fitted curve is drawn over the points"


def test_fit_curve_flags_an_ec50_beyond_the_highest_dose(tmp_path, figures):
    root = _plate(tmp_path / "p", ec50=100.0)
    tools, _ = _tools(root)
    payload = _payload(tools.bfs_fit_curve(x="Metadata_Concentration", y="gpu_volume_um3_C0_nuclei", model="hill4"))
    (fit,) = payload["fits"]
    assert {"ec50_extrapolated", "plateau_not_reached"} <= set(fit["flags"])
    assert fit["derived"]["ec50"] > payload["x_range_tested"]["max"]
    assert any("outside the tested dose range" in w for w in fit["warnings"])


def test_fit_curve_per_object_says_its_intervals_are_too_narrow(plate, figures):
    tools, _, root = plate
    payload = _payload(
        tools.bfs_fit_curve(x="Metadata_Concentration", y="gpu_volume_um3_C0_nuclei", model="hill4", per="object")
    )
    assert payload["points"] == len(_frame(root)) and payload["replicate"] is None
    assert any("too narrow" in w for w in payload["warnings"])


@pytest.mark.parametrize("x", ["scene_key", "object_id", "scene_id"])
def test_fit_curve_refuses_an_identifier_as_x(plate, figures, x):
    tools, _, _ = plate
    payload = _payload(tools.bfs_fit_curve(x=x, y="gpu_volume_um3_C0_nuclei", model="linear"))
    assert payload["ok"] is False and "identifier" in payload["error"]


def test_fit_curve_accepts_time_as_x_and_fits_each_group(tmp_path, figures):
    root = _timelapse(tmp_path / "lapse")
    tools, _ = _tools(root)
    payload = _payload(tools.bfs_fit_curve(x="timepoint", y="gpu_volume_um3_C0_nuclei", model="linear"))
    (fit,) = payload["fits"]
    assert fit["params"]["slope"][0] == pytest.approx(5.0, rel=1e-3), "median per frame grows 5 per frame"
    grouped = _payload(
        tools.bfs_fit_curve(
            x="timepoint", y="gpu_volume_um3_C0_nuclei", model="linear", group_by="track_id", per="object"
        )
    )
    assert [f["group"] for f in grouped["fits"]] == [str(i) for i in range(1, 7)]
    assert all(f["params"]["intercept"][0] == pytest.approx(100 + int(f["group"]), abs=1e-6) for f in grouped["fits"])
    assert figures[-1].layout.legend.title.text == "track_id"


def test_fit_curve_refuses_too_many_groups(plate, figures, monkeypatch):
    tools, _, _ = plate
    monkeypatch.setattr(P, "MAX_FIT_GROUPS", 2)
    payload = _payload(
        tools.bfs_fit_curve(
            x="Metadata_Concentration", y="gpu_volume_um3_C0_nuclei", model="hill4", group_by="Metadata_Well"
        )
    )
    assert payload["ok"] is False and "27 groups" in payload["error"]


def test_fit_curve_warns_on_few_doses_and_on_dose_confounded_with_plate(tmp_path, figures):
    root = _plate(tmp_path / "p", plates=True)
    tools, _ = _tools(root)
    payload = _payload(
        tools.bfs_fit_curve(
            x="Metadata_Concentration",
            y="gpu_volume_um3_C0_nuclei",
            model="hill4",
            where=[{"column": "Metadata_Concentration", "op": "in", "value": ["DMSO", "0.1 uM", "1 uM", "10 uM"]}],
            plot=False,
        )
    )
    assert any("Fewer than 5 x levels" in w for w in payload["warnings"])
    assert any("Metadata_Plate" in w and "batch" in w for w in payload["warnings"])


def test_fit_curve_per_replicate_grouped_by_plate_carries_the_plate_once(tmp_path, figures):
    """group_by a batch column per replicate: it is a key, so carrying it again duplicated the column."""
    root = _plate(tmp_path / "p", plates=True)
    tools, _ = _tools(root)
    payload = _payload(
        tools.bfs_fit_curve(
            x="Metadata_Concentration", y="gpu_volume_um3_C0_nuclei", model="hill4", group_by="Metadata_Plate"
        )
    )
    assert payload["ok"] is True, payload.get("error")
    assert payload["per"] == "replicate" and payload["points"] == 27
    frame = _frame(root)
    wells = frame.groupby("Metadata_Plate")["Metadata_Well"].nunique()
    assert {f["group"]: f["n"] for f in payload["fits"]} == wells.to_dict(), "one point per well, in its plate"


def _two_plates(root: Path) -> Path:
    """Wells A01-A03 on plates P1 and P2 (and A01 once more with no plate), the same dose in each
    well of both plates, every P2 volume 100 above P1's."""
    rows = []
    layout = [("P1", "A01"), ("P1", "A02"), ("P1", "A03"), ("P2", "A01"), ("P2", "A02"), ("P2", "A03"), (None, "A01")]
    for s, (plate_name, well) in enumerate(layout):
        base = (200.0 if plate_name == "P2" else 100.0) + int(well[-1])
        for o in range(1, 6):
            rows.append(
                {
                    "scene_id": f"{STEM}_S{s}",
                    "timepoint": 0,
                    "object_id": o,
                    VOL: base + 0.1 * o,
                    "Metadata_Plate": plate_name,
                    "Metadata_Well": well,
                    "Metadata_Concentration": f"{10 ** int(well[-1]):g} uM",
                }
            )
    (root / "features").mkdir(parents=True)
    pd.DataFrame(rows).to_parquet(root / "features" / "features.parquet")
    return root


def test_replicate_rows_keep_same_named_wells_on_two_plates_apart(tmp_path, views):
    """Regression (FU-replicate-wells): per-replicate rows were grouped by the well name alone, so
    well A01 of plates P1 and P2 was one replicate whose median pooled both wells' objects."""
    view = views.get(_two_plates(tmp_path / "p"))
    got = P._replicate_rows(view, "Metadata_Well", [], [VOL], (), [VOL])
    medians = {rep: (median, n) for rep, median, n in got.rows}
    assert medians == {
        "P1:A01": (pytest.approx(101.3), 5),
        "P1:A02": (pytest.approx(102.3), 5),
        "P1:A03": (pytest.approx(103.3), 5),
        "P2:A01": (pytest.approx(201.3), 5),
        "P2:A02": (pytest.approx(202.3), 5),
        "P2:A03": (pytest.approx(203.3), 5),
        "A01": (pytest.approx(101.3), 5),  # no plate: the well alone
    }
    by_scene = P._replicate_rows(view, "scene_key", [], [VOL], (), [VOL])
    assert len(by_scene.rows) == 7 and all(str(r[0]).startswith("S") for r in by_scene.rows), "scenes stay as they are"


def test_bfs_plot_and_fit_curve_per_replicate_count_each_plates_well(tmp_path, figures):
    tools, _ = _tools(_two_plates(tmp_path / "p"))
    payload = _payload(
        tools.bfs_plot(chart="box", y="gpu_volume_um3_C0_nuclei", x="Metadata_Concentration", per="replicate")
    )
    assert payload["rows_plotted"] == 7, "one point per plate and well"
    assert {g["group"]: g["n"] for g in payload["summary"]["groups"]} == {"10 uM": 3, "100 uM": 2, "1000 uM": 2}
    payload = _payload(
        tools.bfs_fit_curve(x="Metadata_Concentration", y="gpu_volume_um3_C0_nuclei", model="linear", plot=False)
    )
    assert payload["ok"] is True, payload.get("error")
    assert payload["points"] == 7


def _blank_wells(root: Path, scenes: range | None) -> Path:
    """Blank the Metadata_Well of ``scenes`` (``None``: of every scene) in a :func:`_plate` project."""
    table = root / "features" / "features.parquet"
    frame = pd.read_parquet(table)
    scene = frame["scene_id"].str.extract(r"_S(\d+)$")[0].astype(int)
    blank = scene.isin(scenes) if scenes is not None else pd.Series(True, index=frame.index)
    frame["Metadata_Well"] = frame["Metadata_Well"].astype("string").mask(blank)
    frame.to_parquet(table)
    return root


def test_bfs_plot_per_replicate_leaves_objects_without_a_well_out(tmp_path, figures):
    """Regression (FU-10): objects with no well were drawn as one more replicate (here a fourth DMSO
    point pooling the three DMSO scenes), and a well column blank on every row was the replicate unit,
    so each concentration was one point."""
    root = _blank_wells(_plate(tmp_path / "p"), range(3))  # S0..S2: the three DMSO wells
    tools, _ = _tools(root)
    payload = _payload(
        tools.bfs_plot(chart="box", y="gpu_volume_um3_C0_nuclei", x="Metadata_Concentration", per="replicate")
    )
    frame = _frame(root)
    assert payload["rows_plotted"] == 24, "one point per well that has one"
    assert payload["rows_total"] == len(frame) and payload["rows_with_values"] == len(frame) - 3 * 12
    assert "DMSO" not in {g["group"] for g in payload["summary"]["groups"]}
    blank = _blank_wells(_plate(tmp_path / "q"), None)
    tools, _ = _tools(blank)
    payload = _payload(
        tools.bfs_plot(chart="box", y="gpu_volume_um3_C0_nuclei", x="Metadata_Concentration", per="replicate")
    )
    assert payload["rows_plotted"] == 27, "one point per scene"


def test_bfs_plot_the_same_folder_twice_is_one_project(tmp_path, figures):
    """Regression (FU-25): both entries got the one cached view, relabelled "a #2" by the second, so the
    project was drawn twice under one label and its objects counted twice."""
    a = _plate(tmp_path / "a")
    tools, _ = _tools(a)
    payload = _payload(tools.bfs_plot(chart="box", y="gpu_volume_um3_C0_nuclei", projects=[".", str(a)]))
    assert payload["projects"] == ["a"]
    assert payload["rows_total"] == len(_frame(a))


def test_bfs_plot_projects_whose_folder_names_collide_keep_distinct_labels(tmp_path, figures):
    """Regression: the second ``x`` was labelled ``x_2``, the label of the folder named ``x_2``, so two
    projects' points were drawn and summarized as one."""
    roots = [_plate(tmp_path / "a" / "x"), _plate(tmp_path / "b" / "x", ec50=10.0), _plate(tmp_path / "c" / "x_2")]
    tools, _ = _tools(roots[0])
    payload = _payload(tools.bfs_plot(chart="box", y="gpu_volume_um3_C0_nuclei", projects=[str(r) for r in roots]))
    assert payload["projects"] == ["x", "x #2", "x_2"]
    assert len(payload["summary"]["groups"]) == 3


def test_fit_curve_plot_false_returns_text_only(plate, figures):
    tools, _, _ = plate
    result = tools.bfs_fit_curve(x="Metadata_Concentration", y="gpu_volume_um3_C0_nuclei", model="hill3", plot=False)
    assert [type(block) for block in result.content] == [TextContent]
    assert figures == []


def test_fit_curve_with_no_matching_objects_says_so(plate, figures):
    tools, _, _ = plate
    payload = _payload(
        tools.bfs_fit_curve(
            x="Metadata_Concentration",
            y="gpu_volume_um3_C0_nuclei",
            model="hill4",
            where=[{"column": "predicted_class", "op": "==", "value": "nope"}],
        )
    )
    assert payload["ok"] is False and "No objects" in payload["error"]


def test_fit_curve_with_only_blank_doses_says_there_is_nothing_to_fit(tmp_path, figures):
    root = tmp_path / "blank"
    (root / "features").mkdir(parents=True)
    pd.DataFrame(
        {
            "scene_id": ["x_S0", "x_S1"],
            "timepoint": 0,
            "object_id": [1, 1],
            VOL: [1.0, 2.0],
            "Metadata_Concentration": ["-", "n/a"],
        }
    ).to_parquet(root / "features" / "features.parquet")
    tools, _ = _tools(root)
    payload = _payload(tools.bfs_fit_curve(x="Metadata_Concentration", y="gpu_volume_um3_C0_nuclei", model="hill4"))
    assert payload["ok"] is False and "No objects" in payload["error"]


def test_fit_curve_without_an_image_backend_keeps_the_table(plate, monkeypatch):
    tools, _, _ = plate
    monkeypatch.setattr(
        P, "_render", lambda fig, w, h: RenderedFigure(png=None, backend=None, reason="no Chrome.", width=w, height=h)
    )
    result = tools.bfs_fit_curve(x="Metadata_Concentration", y="gpu_volume_um3_C0_nuclei", model="hill4")
    assert [type(block) for block in result.content] == [TextContent]
    payload = _payload(result)
    assert payload["fits"][0]["ok"] is True and any("no Chrome." in w for w in payload["warnings"])


# ---------------------------------------------------------------- helpers
def test_conditions_accept_models_and_dicts_and_add_the_scene():
    conds = P._conditions([P.Condition(column="a", op=">", value=1.0), {"column": "b", "op": "is_null"}], " S3 ")
    assert [(c.column, c.op, c.value) for c in conds] == [
        ("a", ">", 1.0),
        ("b", "is_null", None),
        ("scene_key", "==", "S3"),
    ]
    assert P._conditions(None, "plate_S3_x")[0].column == "scene_id", "a full scene name matches scene_id"
    assert P._conditions(None, None) == ()


def test_condition_model_refuses_unknown_fields():
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        P.Condition(column="a", op="==", value=1, extra=True)
    with pytest.raises(ValidationError):
        P.Condition(column="a", op="like", value="x")


def test_rounded_keeps_four_significant_digits_and_drops_nan():
    out = P._rounded({"a": 123.456789, "b": [np.float64(0.000123456), math.nan], "c": "x", "d": (1, True)})
    assert out == {"a": 123.5, "b": [0.0001235, None], "c": "x", "d": [1, True]}


def test_figure_messages_keep_notes_and_empty_messages_only():
    import plotly.graph_objects as go

    from bfs2.analytics.track_plots import _add_note, _empty_figure

    fig = go.Figure(go.Scatter(x=[1], y=[1]))
    fig.add_annotation(text="track_id=1")  # a facet title
    _add_note(fig, "Color by dropped:<br>too many values")
    assert P._figure_messages(fig) == ["Color by dropped: too many values"]
    assert P._figure_messages(_empty_figure("Select a <b>Y</b> feature.")) == ["Select a Y feature."]


def test_color_map_is_natural_ordered_and_refuses_a_continuous_column():
    cmap = P._color_map(pd.Series(["S10", "S2", None, "S1"]))
    assert list(cmap) == ["S1", "S2", "S10"]
    assert len(set(cmap.values())) == 3
    assert P._color_map(pd.Series(range(P.MAX_COLOR_GROUPS + 1))) is None


def test_view_connection_runs_through_the_view(tmp_path):
    from bfs2.analytics.explore.views import open_view

    view = open_view(_plate(tmp_path / "p"))
    try:
        con = P._ViewConnection(view)
        assert con.execute("SELECT COUNT(*) FROM merged").fetchone() == (27 * 12,)
        assert con.execute("SELECT 1 WHERE ?", [False]).fetchone() is None
        assert con.execute("SELECT 1 UNION ALL SELECT 2 ORDER BY 1").fetchall() == [(1,), (2,)]
    finally:
        view.close()


def test_render_hands_the_figure_and_size_to_the_explore_renderer(monkeypatch):
    from bfs2.analytics.explore import render

    seen = []
    monkeypatch.setattr(render, "render_figure", lambda fig, *, width, height: seen.append((fig, width, height)) or "r")
    assert P._render("fig", 640, 480) == "r" and seen == [("fig", 640, 480)]


def test_image_note_says_what_the_image_is():
    def rendered(png, backend):
        return RenderedFigure(png=png, backend=backend, reason="why.", width=900, height=520)

    assert P._image_note(rendered(PNG, "kaleido")) is None
    assert "simplified" in P._image_note(rendered(PNG, "matplotlib"))
    assert "why." in P._image_note(rendered(None, None))


def test_is_dose_and_group_text():
    assert P._is_dose(P._Column("Metadata_Concentration", ("Metadata_Concentration",), True))
    assert P._is_dose(P._Column("compound", ("compound",), False)), "a text x must parse as doses"
    assert not P._is_dose(P._Column("timepoint", ("timepoint",), True))
    assert P._group_text(3.0) == "3" and P._group_text(2.5) == "2.5" and P._group_text("a") == "a"


def test_caption_names_chart_axes_and_projects():
    class _V:
        label = "plate"

    assert P._caption("box", "vol", "class", None, [_V()]) == "box of vol by class (plate)"
    assert P._caption("histogram", "vol", "x", "class", [_V()]) == "histogram of vol, coloured by class (plate)"


# ---------------------------------------------------------------- less common paths
def test_view_cache_is_created_once_on_first_use(monkeypatch):
    monkeypatch.setattr(P, "_VIEW_CACHE", None)
    cache = P._view_cache()
    try:
        assert isinstance(cache, ViewCache) and P._view_cache() is cache
    finally:
        cache.close()


def test_bfs_plot_notes_what_it_ignored_and_applies_the_title(plate, figures):
    tools, _, _ = plate
    payload = _payload(
        tools.bfs_plot(
            chart="histogram", y="gpu_volume_um3_C0_nuclei", x="Metadata_Well", facet_by="Metadata_Well", title="Sizes"
        )
    )
    assert any("x was ignored" in n for n in payload["notes"])
    assert any("facet_by applies to trellis" in n for n in payload["notes"])
    assert figures[0].layout.title.text == "Sizes"


def test_bfs_plot_box_split_by_x_and_colour_summarizes_each_pair(plate, figures):
    tools, _, root = plate
    payload = _payload(
        tools.bfs_plot(
            chart="box", y="gpu_volume_um3_C0_nuclei", x="Metadata_Concentration", color_by="predicted_class"
        )
    )
    groups = {g["group"]: g for g in payload["summary"]["groups"]}
    assert payload["summary"]["group_column"] == "Metadata_Concentration | predicted_class"
    frame = _frame(root)
    dmso_a = frame[(frame["Metadata_Concentration"] == "DMSO") & (frame["object_id"] % 2 == 1)]
    assert groups["DMSO | a"]["n"] == len(dmso_a)
    assert groups["DMSO | a"]["median"] == pytest.approx(dmso_a[VOL].median(), rel=1e-3)


def test_bfs_plot_bar_of_everything_is_one_bar(plate, figures):
    tools, _, root = plate
    payload = _payload(tools.bfs_plot(chart="bar", y="gpu_volume_um3_C0_nuclei"))
    (group,) = payload["summary"]["groups"]
    assert group["group"] == "all" and group["mean"] == pytest.approx(_frame(root)[VOL].mean(), rel=1e-3)


def test_bfs_plot_by_project_in_one_project(plate, figures):
    tools, _, _ = plate
    payload = _payload(tools.bfs_plot(chart="box", y="gpu_volume_um3_C0_nuclei", color_by="project"))
    assert [g["group"] for g in payload["summary"]["groups"]] == ["plate"]


def test_bfs_plot_two_projects_keep_their_label_when_coloured_otherwise(tmp_path, figures):
    a, b = _plate(tmp_path / "a"), _plate(tmp_path / "b")
    tools, _ = _tools(a)
    payload = _payload(
        tools.bfs_plot(
            chart="bar",
            y="gpu_volume_um3_C0_nuclei",
            x="Metadata_Concentration",
            color_by="predicted_class",
            per="replicate",
            projects=[str(a), str(b)],
        )
    )
    assert payload["rows_plotted"] == 2 * 27 * 3, "per project, well and class"
    assert payload["axes"]["color_by"] == "predicted_class"


def test_projects_that_name_a_column_differently_are_refused(tmp_path, figures):
    a, b = tmp_path / "a", tmp_path / "b"
    for root, channel in ((a, "C0"), (b, "C1")):
        (root / "features").mkdir(parents=True)
        pd.DataFrame(
            {
                "scene_id": ["x_S0"] * 3,
                "timepoint": 0,
                "object_id": [1, 2, 3],
                f"gpu_volume_um3_{channel}_nuclei": [1.0, 2.0, 3.0],
            }
        ).to_parquet(root / "features" / "features.parquet")
    tools, _ = _tools(a)
    payload = _payload(tools.bfs_plot(chart="box", y="gpu_volume_um3", projects=[str(a), str(b)]))
    assert payload["ok"] is False and "differently named" in payload["error"]


def test_bfs_plot_does_not_colour_points_by_a_continuous_column(plate, figures, monkeypatch):
    tools, _, _ = plate
    monkeypatch.setattr(P, "MAX_COLOR_GROUPS", 5)
    payload = _payload(
        tools.bfs_plot(
            chart="scatter", y="gpu_volume_um3_C0_nuclei", x="gpu_int_mean_C0_nuclei", color_by="Metadata_Well"
        )
    )
    assert payload["axes"]["color_by"] is None
    assert any("points are not coloured" in n for n in payload["notes"])
    payload3d = _payload(tools.bfs_plot(chart="scatter3d", color_by="Metadata_Well"))
    assert payload3d["axes"]["color_by"] is None and "objects_per_group" not in payload3d["summary"]


def test_bfs_plot_trellis_says_when_it_drops_panels(tmp_path, figures):
    root = _timelapse(tmp_path / "lapse", tracks=25, timepoints=3)
    tools, _ = _tools(root)
    payload = _payload(tools.bfs_plot(chart="trellis", y="gpu_volume_um3_C0_nuclei"))
    assert any("first 20 of 25 track_id panels" in n for n in payload["notes"])


@pytest.mark.parametrize(
    ("kwargs", "aggregated"),
    [
        ({"chart": "histogram", "color_by": "predicted_class"}, True),
        ({"chart": "violin", "x": "predicted_class", "color_by": "Metadata_Concentration"}, False),
        ({"chart": "histogram", "color_by": "gpu_volume_um3_C0_nuclei"}, False),
    ],
)
def test_large_distributions_aggregate_only_when_one_column_groups_them(
    plate, figures, monkeypatch, kwargs, aggregated
):
    tools, _, root = plate
    monkeypatch.setattr(P, "MAX_POINTS", 50)
    payload = _payload(tools.bfs_plot(y="gpu_volume_um3_C0_nuclei", **kwargs))
    assert payload["sampled"] is (not aggregated)
    assert payload["rows_plotted"] == (len(_frame(root)) if aggregated else 50)
    if aggregated:
        assert figures[0].layout.xaxis.title.text == "gpu_volume_um3_C0_nuclei"


def test_scatter3d_takes_an_x_centroid_and_refuses_what_is_not_one(plate, figures, monkeypatch):
    tools, _, _ = plate
    payload = _payload(tools.bfs_plot(chart="scatter3d", x="gpu_centroid_x_um_C0_nuclei"))
    assert payload["axes"]["y"] == "gpu_centroid_y_um_C0_nuclei"
    refused = _payload(tools.bfs_plot(chart="scatter3d", x="gpu_int_mean_C0_nuclei"))
    assert refused["ok"] is False and "centroid x column" in refused["error"]
    monkeypatch.setattr(P, "MAX_POINTS", 40)
    sampled = _payload(tools.bfs_plot(chart="scatter3d"))
    assert sampled["sampled"] is True and sampled["rows_plotted"] == 40


def test_scatter3d_of_2d_data_says_there_is_no_z(tmp_path, figures):
    root = tmp_path / "flat"
    (root / "features").mkdir(parents=True)
    pd.DataFrame(
        {"scene_id": ["x_S0"] * 3, "timepoint": 0, "object_id": [1, 2, 3], "gpu_centroid_x_um_C0_nuclei": [1.0, 2, 3]}
    ).to_parquet(root / "features" / "features.parquet")
    tools, _ = _tools(root)
    payload = _payload(tools.bfs_plot(chart="scatter3d"))
    assert payload["ok"] is False and "no 3D view" in payload["error"]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"x": "Metadata_Concentration", "y": "gpu_volume_um3_C0_nuclei", "model": "spline"}, "Unknown model"),
        ({"x": "Metadata_Concentration", "y": "gpu_volume_um3_C0_nuclei", "model": "hill4", "per": "well"}, "per must"),
        ({"x": "Metadata_Concentration", "y": "predicted_class", "model": "hill4"}, "numeric"),
        ({"x": "predicted_class", "y": "gpu_volume_um3_C0_nuclei", "model": "hill4"}, "Cannot read"),
    ],
)
def test_fit_curve_refusals_come_back_as_data(plate, figures, kwargs, message):
    tools, _, _ = plate
    payload = _payload(tools.bfs_fit_curve(**kwargs))
    assert payload["ok"] is False and message in payload["error"]


def test_fit_curve_reports_a_fit_that_could_not_run(plate, figures):
    tools, _, _ = plate
    result = tools.bfs_fit_curve(
        x="Metadata_Concentration",
        y="gpu_volume_um3_C0_nuclei",
        model="hill4",
        where=[{"column": "Metadata_Concentration", "op": "in", "value": ["DMSO", "1 uM"]}],
    )
    (fit,) = _payload(result)["fits"]
    assert fit["ok"] is False and "needs at least" in fit["message"]
    assert not any(t.name and "fit" in t.name for t in figures[0].data), "no curve for a failed fit"


def test_fit_curve_two_projects_fit_each_project(tmp_path, figures):
    a, b = _plate(tmp_path / "a"), _plate(tmp_path / "b", ec50=0.1)
    tools, _ = _tools(a)
    payload = _payload(
        tools.bfs_fit_curve(
            x="Metadata_Concentration", y="gpu_volume_um3_C0_nuclei", model="hill4", projects=[str(a), str(b)]
        )
    )
    assert payload["group_by"] == "project"
    ec50 = {f["group"]: f["derived"]["ec50"] for f in payload["fits"]}
    assert ec50["a"] == pytest.approx(1.0, rel=0.15) and ec50["b"] == pytest.approx(0.1, rel=0.15)
    single = _payload(
        tools.bfs_fit_curve(x="Metadata_Concentration", y="gpu_volume_um3_C0_nuclei", model="hill4", group_by="project")
    )
    assert [f["group"] for f in single["fits"]] == ["a"]


def test_fit_curve_summarizes_a_continuous_x_per_replicate(plate, figures, monkeypatch):
    tools, _, _ = plate
    monkeypatch.setattr(P, "MAX_X_LEVELS", 5)
    payload = _payload(
        tools.bfs_fit_curve(x="gpu_int_mean_C0_nuclei", y="gpu_volume_um3_C0_nuclei", model="linear", log_x=True)
    )
    assert payload["points"] == 27 and payload["dose_unit"] is None
    assert any("median x" in w for w in payload["warnings"])
    assert figures[0].layout.xaxis.type == "log"


def test_fit_curve_on_objects_samples_above_the_cap(plate, figures, monkeypatch):
    tools, _, _ = plate
    monkeypatch.setattr(P, "MAX_POINTS", 60)
    payload = _payload(
        tools.bfs_fit_curve(
            x="Metadata_Concentration", y="gpu_volume_um3_C0_nuclei", model="hill4", per="object", plot=False
        )
    )
    assert payload["points"] == 60 and any("Fitted to a sample" in w for w in payload["warnings"])


def test_log_x_on_a_non_dose_axis_leaves_out_points_at_or_below_zero():
    from bfs2.analytics.curve_fits import fit_groups

    data = pd.DataFrame({"x": [0.0, 1.0, 2.0, 4.0], "y": [1.0, 2.0, 3.0, 5.0], "group": None})
    fits = fit_groups(data, "x", "y", None, ["linear"])
    fig = P._fit_figure(data, fits, "time", "size", None, None, False, "linear", True)
    assert fig.layout.xaxis.type == "log"
    assert math.isnan(fig.data[0].x[0]), "x = 0 has no place on a log axis"
