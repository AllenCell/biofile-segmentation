"""The assistant's read-only data tools (bfs2/ui/assistant/data_tools.py), called through the MCP server."""

from __future__ import annotations

import asyncio
import csv
import json
import math
import statistics
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("mcp")
pytest.importorskip("duckdb")
pd = pytest.importorskip("pandas")

from mcp.server.mcpserver.exceptions import ToolError  # noqa: E402

from bfs2.config.params_io import ensure_default_params  # noqa: E402
from bfs2.ui.assistant import data_tools as D  # noqa: E402
from bfs2.ui.assistant.data_tools import DataTools  # noqa: E402
from bfs2.ui.assistant.server import create_server  # noqa: E402
from bfs2.ui.assistant.session import AssistantSession  # noqa: E402
from bfs2.ui.assistant.tools import AssistantTools  # noqa: E402

pytestmark = pytest.mark.unit

CHAIN = "BROffsetCorrected_AttenuationCorrected_Denoised_Crop"
STEM = "3500008161_20251118_Nikon1_25.23_40.6"
MASKS_3D = (
    "Nuclei Segmentation - 3D (Cropped) [BROffsetCorrected AttenuationCorrected Denoised]"
    "|Cell Segmentation - 3D (Cropped) [BROffsetCorrected AttenuationCorrected Denoised]"
)
#: Settings that did produce CHAIN on 3D masks, so the snapshot checks as verified.
CONSISTENT = {
    "blackref_enabled": "true",
    "blackref_mode": "image",
    "zatt_enabled": "true",
    "denoise_enabled": "true",
    "denoise_input_source": "br_attenuationcorrected",
    "crop_enabled": "true",
    "seg_nuclei_method": "3d_flows",
    "seg_cell_method": "3d_flows",
    "feat_masks_selected": MASKS_3D,
}
#: The data tools' share of the ~16k characters the roadmap allows for every new assistant tool.
DEFINITION_BUDGET = 8000


# ----------------------------------------------------------------------------- fixtures


def write_params(path: Path, params: Mapping[str, str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Parameter", "Value", "Stage", "Description"])
        for key, value in params.items():
            writer.writerow([key, value, "", ""])
    return path


def make_plate(
    root: Path,
    *,
    chain: str = CHAIN,
    scenes: int = 6,
    per_scene: int = 4,
    size: float = 1.0,
    intensity: float = 1.0,
    missing: int = 0,
    outlier_scene: int | None = None,
    classes: bool = True,
    params: Mapping[str, str] | None = None,
    extra_columns: int = 0,
) -> Path:
    """A small plate: per-object GPU volume/intensity/centroid (chain-suffixed) and CellProfiler area,
    which CellProfiler repeats per channel (C0 and C1 hold the same numbers).

    ``missing`` objects per scene have no nuclear measurement; ``outlier_scene`` holds 8x the objects.
    """
    rows = []
    for s in range(scenes):
        n = per_scene * (8 if s == outlier_scene else 1)
        for o in range(1, n + 1):
            nuclear = o > missing
            area = 50.0 + 2 * s + o
            row: dict[str, Any] = {
                "scene_id": f"{STEM}_S{s}",
                "timepoint": 0,
                "object_id": o,
                f"gpu_volume_um3_C0_nuclei_{chain}": size * (100.0 + 10 * s + o) if nuclear else math.nan,
                f"gpu_int_mean_C0_nuclei_{chain}": intensity * (1000.0 + 5 * s + o) if nuclear else math.nan,
                f"gpu_centroid_x_um_C0_nuclei_{chain}": float(3 * o + s),
                "cp_Area_C0_nuclei": area,
                "cp_Area_C1_nuclei": area,
            }
            for i in range(extra_columns):
                row[f"gpu_feat{i:03d}_um3_C0_nuclei_{chain}"] = float(i + o) if nuclear else math.nan
            rows.append(row)
    (root / "features").mkdir(parents=True)
    pd.DataFrame(rows).to_parquet(root / "features" / f"{chain}_features.parquet")
    if classes:
        run = root / "classifier_predictions" / "rf_20260101_000000"
        run.mkdir(parents=True)
        preds = [
            {k: r[k] for k in ("scene_id", "timepoint", "object_id")}
            | {"predicted_class": "small" if r["object_id"] % 2 else "large", "confidence": 0.9}
            for r in rows
        ]
        pd.DataFrame(preds).to_csv(run / "predictions.csv", index=False)
    if params is not None:
        write_params(root / "features" / "processing_parameters_20260101_000000.csv", params)
    return root


@pytest.fixture
def make_server():
    def build(root: Path) -> tuple[Any, AssistantTools]:
        csv_path = root / "configs" / "processing_parameters.csv"
        ensure_default_params(csv_path)
        tools = AssistantTools(AssistantSession(root, csv_path))
        return create_server(tools), tools

    return build


def call_text(server: Any, name: str, args: dict[str, Any] | None = None) -> str:
    result = asyncio.run(server.call_tool(name, args or {}))
    (block,) = result.content
    return block.text


def call(server: Any, name: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
    return json.loads(call_text(server, name, args))


# ----------------------------------------------------------------------------- pure helpers


def test_parse_measure_reads_agg_and_column_and_refuses_unknown_aggregates():
    assert D.parse_measure("median(gpu_volume_um3_C0_nuclei)") == D.Measure("gpu_volume_um3_C0_nuclei", "median")
    assert D.parse_measure(" P95 ( x ) ") == D.Measure("x", "p95")
    assert D.parse_measure("count(*)") == D.Measure("*", "count")
    assert D.parse_measure("gpu_volume_um3_C0_nuclei") == D.Measure("gpu_volume_um3_C0_nuclei", "median")
    with pytest.raises(D.ExploreError, match="Unknown aggregate 'average'.*median"):
        D.parse_measure("average(x)")


def test_unique_labels_numbers_repeats_ignoring_case():
    assert D.unique_labels(["plate", "Plate", "other", "plate"]) == ["plate", "Plate #2", "other", "plate #3"]


@pytest.mark.parametrize(
    ("labels", "expected"),
    [
        (["sample", "sample", "sample #2"], ["sample", "sample #3", "sample #2"]),
        (["x #2", "x", "X", "x #2"], ["x #2", "x", "X #3", "x #2 #2"]),
        (["a", "a", "A #2", "a"], ["a", "a #3", "A #2", "a #4"]),
    ],
)
def test_unique_labels_never_hands_out_a_label_another_project_already_has(labels, expected):
    """Regression (W2-71): a repeat was numbered by its count alone, so ``sample, sample, sample #2``
    gave two ``sample #2``; feature_shifts keys its per-project maps by label, so one project's
    numbers overwrote the other's."""
    out = D.unique_labels(labels)
    assert out == expected
    assert len({label.casefold() for label in out}) == len(labels)


@pytest.mark.parametrize(
    ("word", "name", "family", "expected"),
    [
        ("volume", "gpu_volume_um3_C0_nuclei", "morphology", True),
        ("vol", "gpu_volume_um3_C0_nuclei", "morphology", True),
        ("C0", "gpu_volume_um3_C0_nuclei", "morphology", True),
        ("c1", "gpu_volume_um3_C10_nuclei", "morphology", False),
        ("texture", "cp_Contrast_3_00_64_C1_nuclei", "texture", True),
        ("NUCLEI", "gpu_volume_um3_C0_nuclei", "morphology", True),
        ("cell", "gpu_volume_um3_C0_nuclei", "morphology", False),
    ],
)
def test_query_matches_words_parts_and_family(word, name, family, expected):
    assert D.query_matches(word, name, family) is expected


def test_hedges_g_matches_hand_computation_and_is_none_without_spread():
    xs, ys = [3.0, 4.0, 5.0], [1.0, 2.0, 3.0]
    pooled = math.sqrt((2 * statistics.variance(xs) + 2 * statistics.variance(ys)) / 4)
    assert D.hedges_g(xs, ys) == pytest.approx((1 - 3 / (4 * 6 - 9)) * 2.0 / pooled)
    assert D.hedges_g([1.0], ys) is None
    assert D.hedges_g([2.0, 2.0], [2.0, 2.0]) is None


def test_result_limit_scales_with_projects_and_is_capped():
    assert D.result_limit(1) == D.MAX_RESULT_CHARS
    assert D.result_limit(3) == D.MAX_RESULT_CHARS + 2 * D.EXTRA_PROJECT_CHARS
    assert D.result_limit(50) == D.MAX_TOTAL_RESULT_CHARS


def test_fit_result_cuts_details_before_findings_and_records_it():
    payload = {
        "findings": [{"summary": f"finding {i}", "examples": [f"x{j}" * 20 for j in range(10)]} for i in range(4)],
        "where": [{"column": "scene_key", "op": "not_in", "value": [f"S{i}" for i in range(50)]}],
    }
    out = D.fit_result(payload, 1500)
    assert len(json.dumps(out)) <= 1500
    assert len(out["findings"]) == 4, "every finding survives; only their examples are shortened"
    assert all(len(f["examples"]) < 10 for f in out["findings"])
    assert out["where"][0]["value"] == [f"S{i}" for i in range(50)], "a where value list is never cut"
    assert out["trimmed"] == {"examples": "4 lists shortened"}


def test_fit_result_names_a_single_cut_list_and_leaves_small_results_alone():
    small = {"rows": [[1, 2], [3, 4]]}
    assert D.fit_result(small, 1000) == {"rows": [[1, 2], [3, 4]]}
    big = {"rows": [[i, "x" * 50] for i in range(100)]}
    out = D.fit_result(big, 2000)
    assert out["trimmed"]["rows"].startswith("rows: kept ") and out["trimmed"]["rows"].endswith(" of 100")
    assert all(len(r) == 2 for r in out["rows"]), "a row's own values are never cut"


def test_fit_result_says_when_it_cannot_shrink_a_result():
    out = D.fit_result({"text": "x" * 500}, 100)
    assert "narrow the request" in out["note_size"]


def test_require_analytics_gives_the_install_command(monkeypatch):
    monkeypatch.setitem(sys.modules, "duckdb", None)
    with pytest.raises(RuntimeError, match=r"bfs2\[analytics\]"):
        D.require_analytics()


def test_table_chain_reads_the_file_name_then_the_columns(tmp_path):
    from bfs2.analytics.explore.views import open_view

    named = open_view(make_plate(tmp_path / "named", classes=False))
    assert D.table_chain(named) == CHAIN
    named.close()
    bare = make_plate(tmp_path / "bare", classes=False)
    (bare / "features" / f"{CHAIN}_features.parquet").rename(bare / "features" / "features.parquet")
    view = open_view(bare)
    assert D.table_chain(view) == CHAIN, "inferred from the gpu_* column suffixes"
    view.close()


def test_replicate_medians_are_per_scene_and_skip_scenes_without_a_value(tmp_path):
    from bfs2.analytics.explore.views import open_view

    view = open_view(make_plate(tmp_path / "p", scenes=3, per_scene=3, classes=False))
    col = f"gpu_volume_um3_C0_nuclei_{CHAIN}"
    rep, medians = D.replicate_medians(view, [col])
    assert rep == "scene_key"
    assert sorted(medians[col]) == [102.0, 112.0, 122.0]
    view.close()
    empty = open_view(make_plate(tmp_path / "e", scenes=2, per_scene=2, missing=2, classes=False))
    _, medians = D.replicate_medians(empty, [col])
    assert medians[col] == []
    empty.close()


def test_replicate_medians_keep_same_named_wells_on_two_plates_apart(tmp_path):
    """Regression (FU-replicate-wells): replicates were grouped by the well name alone, so well A01 of
    plates P1 and P2 was one replicate whose median pooled both wells' objects."""
    from bfs2.analytics.explore.views import open_view

    root = make_plate(tmp_path / "p", scenes=6, per_scene=3, classes=False)
    table = root / "features" / f"{CHAIN}_features.parquet"
    frame = pd.read_parquet(table)
    scene = frame["scene_id"].str.extract(r"_S(\d+)$")[0].astype(int)
    frame["Metadata_Plate"] = ["P1" if s < 3 else "P2" for s in scene]
    frame["Metadata_Well"] = [f"A0{s % 3 + 1}" for s in scene]
    frame.to_parquet(table)
    view = open_view(root)
    try:
        col = f"gpu_volume_um3_C0_nuclei_{CHAIN}"
        rep, medians = D.replicate_medians(view, [col])
        assert rep == "Metadata_Well"
        # Scene s holds 100 + 10 s + o for o = 1..3: one median per (plate, well), i.e. per scene.
        assert sorted(medians[col]) == [102.0, 112.0, 122.0, 132.0, 142.0, 152.0]
    finally:
        view.close()


def test_replicate_medians_leave_objects_without_a_well_out(tmp_path):
    """Regression (FU-10): objects with no well became one more replicate, whose median pooled every
    scene without one (here S3..S5)."""
    from bfs2.analytics.explore.views import open_view

    root = make_plate(tmp_path / "p", scenes=6, per_scene=3, classes=False)
    table = root / "features" / f"{CHAIN}_features.parquet"
    frame = pd.read_parquet(table)
    scene = frame["scene_id"].str.extract(r"_S(\d+)$")[0].astype(int)
    frame["Metadata_Well"] = pd.array([f"A0{s + 1}" if s < 3 else None for s in scene], dtype="string")
    frame.to_parquet(table)
    view = open_view(root)
    try:
        col = f"gpu_volume_um3_C0_nuclei_{CHAIN}"
        rep, medians = D.replicate_medians(view, [col])
        assert rep == "Metadata_Well"
        assert sorted(medians[col]) == [102.0, 112.0, 122.0]
    finally:
        view.close()


# ----------------------------------------------------------------------------- registration


def test_every_data_tool_is_registered_with_a_strict_schema(tmp_path, make_server):
    server, _ = make_server(make_plate(tmp_path / "p"))
    listed = {tool.name: tool for tool in asyncio.run(server.list_tools())}
    assert set(DataTools.TOOL_NAMES) <= set(listed)
    for name in DataTools.TOOL_NAMES:
        assert listed[name].input_schema.get("additionalProperties") is False, name
    with pytest.raises(ToolError, match="Extra inputs are not permitted"):
        asyncio.run(server.call_tool("bfs_describe_features", {"project": "x"}))


def test_nested_arguments_refuse_misspelt_keys(tmp_path, make_server):
    server, _ = make_server(make_plate(tmp_path / "p"))
    with pytest.raises(ToolError, match="valu"):
        asyncio.run(
            server.call_tool("bfs_query_features", {"where": [{"column": "scene_key", "op": "==", "valu": "S1"}]})
        )


def test_tool_definitions_stay_within_their_share_of_the_budget(tmp_path, make_server):
    server, _ = make_server(make_plate(tmp_path / "p"))
    listed = {tool.name: tool for tool in asyncio.run(server.list_tools())}
    total = 0
    for name in DataTools.TOOL_NAMES:
        tool = listed[name]
        assert len(tool.description or "") <= 900, name
        assert tool.output_schema is None, f"{name} returns compact JSON text, with no output schema"
        total += len(tool.description or "") + len(json.dumps(tool.input_schema))
    assert total <= DEFINITION_BUDGET, f"data tools take {total} characters of tool definitions"


def test_results_are_compact_json_text(tmp_path, make_server):
    server, _ = make_server(make_plate(tmp_path / "p"))
    text = call_text(server, "bfs_describe_features")
    assert "\n" not in text and json.loads(text)["ok"] is True


# ----------------------------------------------------------------------------- describe, list, query, QC


def test_describe_defaults_to_this_project(tmp_path, make_server):
    root = make_plate(tmp_path / "plate1", missing=1)
    server, _ = make_server(root)
    out = call(server, "bfs_describe_features")
    (project,) = out["projects"]
    assert project["label"] == "plate1" and project["objects"] == 24
    assert project["scenes"]["count"] == 6
    assert project["column_suffix"] == f"_{CHAIN}"
    nuclear = next(p for p in project["missing_patterns"] if p["rows_missing"] == 6)
    assert nuclear["columns"] == 2 and nuclear["fraction"] == 0.25
    assert project["classifiers"][0]["classes"] == {"large": 12, "small": 12}
    assert project["cache"]["file"].startswith(".data_viewer/cache/"), "the cache path is shown relative"


def test_results_stay_within_6kb_on_a_600_column_project(tmp_path, make_server):
    server, _ = make_server(make_plate(tmp_path / "wide", extra_columns=600, missing=1, outlier_scene=2))
    calls = [
        ("bfs_describe_features", {}),
        ("bfs_list_features", {"limit": 200}),
        ("bfs_qc_checks", {}),
        ("bfs_query_features", {"rows": [f"gpu_feat{i:03d}_um3_C0_nuclei" for i in range(30)], "limit": 200}),
    ]
    for name, args in calls:
        text = call_text(server, name, args)
        assert json.loads(text)["ok"] is True, text[:300]
        assert len(text) <= D.MAX_RESULT_CHARS, f"{name}: {len(text)} characters"


def test_list_features_finds_columns_by_words_with_stats(tmp_path, make_server):
    server, _ = make_server(make_plate(tmp_path / "p", missing=1))
    out = call(server, "bfs_list_features", {"query": "volume nuclei"})
    assert out["total"] == 1 and out["families"] == {"morphology": 1}
    assert out["columns"][-4:] == ["missing_fraction", "min", "median", "max"]
    (row,) = out["rows"]
    assert row[:5] == ["gpu_volume_um3_C0_nuclei", "morphology", "C0", "nuclei", "DOUBLE"]
    assert row[5] == 0.25 and row[6] == 102.0
    assert call(server, "bfs_list_features", {"query": "location"})["rows"][0][0] == "gpu_centroid_x_um_C0_nuclei"
    assert call(server, "bfs_list_features", {"limit": 2})["truncated"] is True
    refused = call(server, "bfs_list_features", {"limit": 0})
    assert refused["ok"] is False and "between 1 and 200" in refused["error"]


def test_query_features_aggregates_string_measures_and_binds_values(tmp_path, make_server):
    server, _ = make_server(make_plate(tmp_path / "p"))
    out = call(
        server,
        "bfs_query_features",
        {"measures": ["median(gpu_volume_um3_C0_nuclei)", "count(*)"], "group_by": ["predicted_class"]},
    )
    assert out["columns"] == ["predicted_class", "median(gpu_volume_um3_C0_nuclei)", "count(*)", "n_objects"]
    assert {r[0]: r[2] for r in out["rows"]} == {"large": 12, "small": 12}
    injected = call(
        server,
        "bfs_query_features",
        {"measures": ["count(*)"], "where": [{"column": "scene_key", "op": "==", "value": "x' OR 1=1 --"}]},
    )
    assert injected["rows"] == [[0, 0]], "the value is compared literally and matches nothing"
    bad = call(server, "bfs_query_features", {"measures": ["mean(gpu_volume_um3_C0_nucleus)"]})
    assert bad["ok"] is False and "gpu_volume_um3_C0_nuclei" in bad["error"], "close matches are suggested"


def test_query_features_save_csv_writes_into_the_conversation_folder(tmp_path, make_server):
    root = make_plate(tmp_path / "p")
    server, tools = make_server(root)
    out = call(server, "bfs_query_features", {"rows": ["scene_key", "object_id"], "limit": 3, "save_csv": True})
    saved = Path(out["csv"])
    assert saved.parent == tools.session.state_dir / D.QUERIES_DIRNAME
    assert len(saved.read_text(encoding="utf-8").strip().splitlines()) == 25, "header plus every row, not just 3"
    assert len(out["rows"]) == 3 and out["truncated"] is True


def test_qc_checks_lists_the_outlier_scene_and_explains_each_check_once(tmp_path, make_server):
    server, _ = make_server(make_plate(tmp_path / "p", scenes=8, outlier_scene=3))
    out = call(server, "bfs_qc_checks")
    (project,) = out["projects"]
    count = next(f for f in project["findings"] if f["check"] == "scene_object_count")
    assert count["severity"] == "outlier" and count["numbers"]["outliers"][0]["scene"] == "S3"
    assert count["where"] == [{"column": "scene_key", "op": "not_in", "value": ["S3"]}]
    assert all("meaning" not in f and "method" not in f for f in project["findings"])
    assert set(out["checks"]) == {f["check"] for f in project["findings"]}
    assert all({"method", "meaning"} <= set(text) for text in out["checks"].values())


def test_qc_payload_keeps_a_method_that_differs_between_projects():
    findings = [
        {"project": "a", "findings": [{"check": "c", "method": "MAD", "meaning": "m", "summary": "s"}]},
        {"project": "b", "findings": [{"check": "c", "method": "mean abs dev", "meaning": "m", "summary": "t"}]},
    ]
    projects, checks = D._qc_payload(findings)
    assert checks == {"c": {"method": "MAD", "meaning": "m"}}
    assert projects[1]["findings"][0]["method_here"] == "mean abs dev"
    assert "method_here" not in projects[0]["findings"][0]


def test_compare_groups_compares_replicates_and_refuses_objects(tmp_path, make_server):
    server, _ = make_server(make_plate(tmp_path / "p"))
    out = call(server, "bfs_compare_groups", {"feature": "gpu_volume_um3_C0_nuclei", "group_by": "predicted_class"})
    assert out["replicate_unit"] == "scene_key"
    assert {g["group"]: g["n_replicates"] for g in out["groups"]} == {"large": 6, "small": 6}
    assert out["contrasts"][0]["design"] == "paired"
    assert any("circularity" in w for w in out["warnings"]), "classifier groups are flagged"
    refused = call(
        server,
        "bfs_compare_groups",
        {"feature": "gpu_volume_um3_C0_nuclei", "group_by": "predicted_class", "replicate": "object"},
    )
    assert refused["ok"] is False and "object-level p-values" in refused["error"]


def test_a_missing_analytics_extra_comes_back_as_the_install_command(tmp_path, make_server, monkeypatch):
    server, _ = make_server(make_plate(tmp_path / "p"))
    monkeypatch.setitem(sys.modules, "duckdb", None)
    out = call(server, "bfs_describe_features")
    assert out["ok"] is False and "bfs2[analytics]" in out["error"]


def test_views_stay_open_between_calls(tmp_path, make_server):
    server, tools = make_server(make_plate(tmp_path / "p"))
    first = call(server, "bfs_describe_features")["projects"][0]["cache"]["state"]
    again = call(server, "bfs_describe_features")["projects"][0]["cache"]["state"]
    assert (first, again) == ("built", "built"), "the second call reuses the open view"
    assert tools._explore_views is not None and len(tools._explore_views) == 1


# ----------------------------------------------------------------------------- analysis set


def test_analysis_set_is_saved_and_used_by_later_tools(tmp_path, make_server):
    host = make_plate(tmp_path / "host")
    a = make_plate(tmp_path / "a", size=1.0)
    b = make_plate(tmp_path / "b", size=1.5, scenes=4)
    server, tools = make_server(host)
    out = call(
        server,
        "bfs_set_analysis_projects",
        {"projects": [{"path": str(a), "label": "low", "batch": {"laser": "3%"}}, {"path": str(b), "label": "high"}]},
    )
    assert [p["label"] for p in out["projects"]] == ["low", "high"]
    assert out["projects"][0] | {"path": "", "cache": ""} == {
        "label": "low",
        "path": "",
        "features_file": f"features/{CHAIN}_features.parquet",
        "objects": 24,
        "scenes": 6,
        "timepoints": 1,
        "data_type": "single_timepoint_multiscene",
        "cache": "",
        "batch": {"laser": "3%"},
    }
    saved = json.loads((tools.session.state_dir / D.ANALYSIS_SET_FILE).read_text(encoding="utf-8"))
    assert [p["label"] for p in saved["projects"]] == ["low", "high"]
    described = call(server, "bfs_describe_features")
    assert [p["label"] for p in described["projects"]] == ["low", "high"], "no projects = the analysis set"
    assert described["projects"][0]["batch"] == {"laser": "3%"}
    one = call(server, "bfs_describe_features", {"projects": ["HIGH"]})
    assert [p["label"] for p in one["projects"]] == ["high"], "labels match ignoring case"
    by_path = call(server, "bfs_describe_features", {"projects": [str(a)]})
    assert by_path["projects"][0]["label"] == "low", "a folder in the set keeps its label"


def test_analysis_set_refuses_bad_entries_and_saves_nothing(tmp_path, make_server):
    host = make_plate(tmp_path / "host")
    empty = tmp_path / "no_features"
    empty.mkdir()
    server, tools = make_server(host)
    file = tools.session.state_dir / D.ANALYSIS_SET_FILE

    def refused(projects: list[dict[str, Any]]) -> str:
        out = call(server, "bfs_set_analysis_projects", {"projects": projects})
        assert out["ok"] is False and not file.exists()
        return out["error"]

    assert "not a folder" in refused([{"path": str(tmp_path / "gone")}])
    assert "label used twice" in refused([{"path": str(host), "label": "x"}, {"path": str(empty), "label": "X"}])
    assert "listed twice" in refused([{"path": str(host)}, {"path": str(host), "label": "other"}])
    assert "No features table" in refused([{"path": str(empty)}])
    assert "batch facts" in refused([{"path": str(host), "batch": {f"k{i}": "v" for i in range(20)}}])
    too_many = [{"path": str(host), "label": f"l{i}"} for i in range(D.MAX_PROJECTS + 1)]
    assert f"At most {D.MAX_PROJECTS}" in refused(too_many)


def test_an_empty_analysis_set_clears_it(tmp_path, make_server):
    host = make_plate(tmp_path / "host")
    server, tools = make_server(host)
    call(server, "bfs_set_analysis_projects", {"projects": [{"path": str(host), "label": "h"}]})
    out = call(server, "bfs_set_analysis_projects", {"projects": []})
    assert out["ok"] is True and out["projects"] == []
    assert not (tools.session.state_dir / D.ANALYSIS_SET_FILE).exists()
    assert call(server, "bfs_describe_features")["projects"][0]["label"] == "host"


def test_projects_resolve_relative_folders_and_name_unknown_ones(tmp_path, make_server):
    host = make_plate(tmp_path / "host")
    make_plate(tmp_path / "sibling")
    server, _ = make_server(host)
    out = call(server, "bfs_describe_features", {"projects": [".", "../sibling"]})
    assert [p["label"] for p in out["projects"]] == ["host", "sibling"]
    missing = call(server, "bfs_describe_features", {"projects": ["nope"]})
    assert (
        missing["ok"] is False
        and "neither a label of the analysis set (none set) nor a project folder" in (missing["error"])
    )


def test_projects_with_the_same_folder_name_get_distinct_labels(tmp_path, make_server):
    host = make_plate(tmp_path / "host")
    a = make_plate(tmp_path / "x" / "plate")
    b = make_plate(tmp_path / "y" / "plate")
    server, _ = make_server(host)
    out = call(server, "bfs_describe_features", {"projects": [str(a), str(b)]})
    assert [p["label"] for p in out["projects"]] == ["plate", "plate #2"]


def test_an_unreadable_analysis_set_says_how_to_fix_it(tmp_path, make_server):
    host = make_plate(tmp_path / "host")
    server, tools = make_server(host)
    file = tools.session.state_dir / D.ANALYSIS_SET_FILE
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text("{not json", encoding="utf-8")
    out = call(server, "bfs_describe_features")
    assert out["ok"] is False and "call bfs_set_analysis_projects again" in out["error"]


# ----------------------------------------------------------------------------- comparing projects


def test_compare_projects_returns_processing_differences_and_feature_shifts(tmp_path, make_server):
    low = make_plate(tmp_path / "low", params={**CONSISTENT, "denoise_method": "constant", "cp_enable_texture": "true"})
    high = make_plate(
        tmp_path / "high",
        intensity=2.0,
        params={**CONSISTENT, "denoise_method": "dynamic", "cp_enable_texture": "false"},
    )
    server, _ = make_server(tmp_path)
    text = call_text(server, "bfs_compare_projects", {"projects": [str(low), str(high)]})
    out = json.loads(text)
    assert out["ok"] is True and out["projects"] == ["low", "high"]
    processing = out["processing"]
    intensities = {d["key"]: d["values"] for d in processing["settings"]["intensities"]["differ"]}
    assert intensities["denoise_method"] == {"low": "constant", "high": "dynamic"}
    features = {d["key"] for d in processing["settings"]["features"]["differ"]}
    assert "cp_enable_texture" in features
    assert [p["upstream_settings"] for p in processing["projects"]] == ["verified", "verified"]
    assert processing["counts"]["material"] >= 2 and processing["findings"]

    shifts = out["feature_shifts"]
    assert shifts["reference"] == "low" and shifts["replicates"] == {"low": 6, "high": 6}
    assert shifts["columns"] == ["feature", "family", "median low", "median high", "ratio high", "g high"]
    top = shifts["rows"][0]
    assert top[0] == "gpu_int_mean_C0_nuclei" and top[1] == "intensity"
    assert top[4] == pytest.approx(2.0, rel=0.01) and top[5] > D.LARGE_SHIFT
    names = [r[0] for r in shifts["rows"]]
    assert "gpu_centroid_x_um_C0_nuclei" not in names, "coordinates are not compared"
    assert ("cp_Area_C0_nuclei" in names) != ("cp_Area_C1_nuclei" in names), "identical C0/C1 rows listed once"
    assert shifts["identical_rows_skipped"] == 1
    assert shifts["by_family"]["intensity"]["large"] == {"high": 1}
    assert "p_value" not in text and "No p-values" in shifts["method"]


def test_compare_projects_uses_the_analysis_set_and_its_batch_facts(tmp_path, make_server):
    a = make_plate(tmp_path / "a", params=CONSISTENT)
    b = make_plate(tmp_path / "b", params=CONSISTENT, size=2.0)
    server, _ = make_server(tmp_path)
    call(
        server,
        "bfs_set_analysis_projects",
        {"projects": [{"path": str(a), "label": "A", "batch": {"scope": "Nikon0"}}, {"path": str(b), "label": "B"}]},
    )
    out = call(server, "bfs_compare_projects", {"reference": "B", "features": ["gpu_volume_um3_C0_nuclei"]})
    assert out["batch_facts_from_user"] == {"A": {"scope": "Nikon0"}}
    shifts = out["feature_shifts"]
    assert shifts["reference"] == "B" and shifts["features_compared"] == 1
    (row,) = shifts["rows"]
    assert row[0] == "gpu_volume_um3_C0_nuclei" and row[4] == pytest.approx(0.5, rel=0.05)


def test_compare_projects_needs_two_projects(tmp_path, make_server):
    server, _ = make_server(make_plate(tmp_path / "p"))
    out = call(server, "bfs_compare_projects")
    assert out["ok"] is False and "two or more" in out["error"]


def test_feature_shifts_flag_intensities_measured_on_different_chains(tmp_path):
    from bfs2.analytics.explore.views import open_view

    a = open_view(make_plate(tmp_path / "a", chain="BROffsetCorrected_Crop", classes=False), label="a")
    b = open_view(make_plate(tmp_path / "b", chain=CHAIN, classes=False, intensity=3.0), label="b")
    out = D.feature_shifts([a, b])
    assert out["chains"] == {"a": "BROffsetCorrected_Crop", "b": CHAIN}
    assert out["chain_confounded"]["examples"] == ["gpu_int_mean_C0_nuclei"]
    assert "gpu_int_mean_C0_nuclei" not in [r[0] for r in out["rows"]], "chain-confounded rows are not ranked"
    assert "gpu_volume_um3_C0_nuclei" in [r[0] for r in out["rows"]], "names match after removing each chain"
    full = D.feature_shifts([a, b], features=[f"gpu_volume_um3_C0_nuclei_{CHAIN}"])
    assert [r[0] for r in full["rows"]] == ["gpu_volume_um3_C0_nuclei"], "a chain-suffixed name is accepted"
    with pytest.raises(D.ExploreError, match="reference 'c'"):
        D.feature_shifts([a, b], reference="c")
    with pytest.raises(D.ExploreError, match="at least two"):
        D.feature_shifts([a])
    a.close()
    b.close()


def test_feature_shifts_rank_by_ratio_when_projects_have_one_replicate(tmp_path):
    from bfs2.analytics.explore.views import open_view

    a = open_view(make_plate(tmp_path / "a", scenes=1, classes=False), label="a")
    b = open_view(make_plate(tmp_path / "b", scenes=1, classes=False, size=4.0), label="b")
    out = D.feature_shifts([a, b], top=1)
    assert out["ranked_by"].startswith("largest |log2 ratio|")
    assert out["columns"] == ["feature", "family", "median a", "median b", "ratio b"]
    assert out["rows"][0][0] == "gpu_volume_um3_C0_nuclei" and out["rows"][0][4] == pytest.approx(4.0)
    assert "median_abs_g" not in out["by_family"]["morphology"]
    a.close()
    b.close()


def test_feature_shifts_say_when_nothing_is_shared(tmp_path):
    from bfs2.analytics.explore.views import open_view

    a = open_view(make_plate(tmp_path / "a", classes=False), label="a")
    other = tmp_path / "b" / "features"
    other.mkdir(parents=True)
    pd.DataFrame({"scene_id": ["x_S0"], "timepoint": [0], "object_id": [1], "trk_speed": [1.0]}).to_parquet(
        other / "features.parquet"
    )
    b = open_view(tmp_path / "b", label="b")
    with pytest.raises(D.ExploreError, match=r"share no numeric measurement.*Channels measured: a: C0, C1; b: none"):
        D.feature_shifts([a, b])
    a.close()
    b.close()


def test_feature_shifts_skip_features_a_project_never_measured(tmp_path):
    from bfs2.analytics.explore.views import open_view

    measured = open_view(make_plate(tmp_path / "a", classes=False), label="a")
    blank = open_view(make_plate(tmp_path / "b", classes=False, missing=4), label="b")
    for views in ([measured, blank], [blank, measured]):
        out = D.feature_shifts(views)
        names = [r[0] for r in out["rows"]]
        assert "gpu_volume_um3_C0_nuclei" not in names and "cp_Area_C0_nuclei" in names
        assert out["features_compared"] == 2 and out["features_empty_in_a_project"] == 2
    with pytest.raises(D.ExploreError, match="Unknown column 'gpu_volum_C0'"):
        D.feature_shifts([measured, blank], features=["gpu_volum_C0"])
    measured.close()
    blank.close()


def test_setting_entries_carry_their_caveats_and_short_values():
    from bfs2.analytics.provenance_diff import SettingDifference

    long_value = "x" * 100
    d = SettingDifference(
        key="br_path",
        stage="io",
        category="intensities",
        values=(long_value, "y"),
        registered=True,
        path_like=True,
        default_only=True,
        unverified=("b",),
        only_unverified=True,
    )
    entry = D._setting_entry(d, ["a", "b"])
    assert entry["values"] == {"a": "x" * 57 + "...", "b": "y"}
    assert entry["default_only"] and entry["compared_by_file_name"] and entry["only_unverified"]
    assert entry["unverified"] == ["b"]


def test_list_features_across_projects_gives_stats_per_project(tmp_path, make_server):
    host = make_plate(tmp_path / "host")
    other = make_plate(tmp_path / "other", chain="BROffsetCorrected_Crop", size=2.0)
    server, _ = make_server(host)
    out = call(server, "bfs_list_features", {"query": "volume", "projects": [str(host), str(other)]})
    assert out["per_project_columns"] == ["missing_fraction", "min", "median", "max"]
    (row,) = out["rows"]
    assert row[0] == "gpu_volume_um3_C0_nuclei", "matched across projects without each chain suffix"
    assert row[5]["host"][2] * 2 == row[5]["other"][2]


def test_too_many_projects_or_a_long_label_are_refused(tmp_path, make_server):
    host = make_plate(tmp_path / "host")
    folders = []
    for i in range(D.MAX_PROJECTS + 1):
        folders.append(str(tmp_path / f"f{i}"))
        (tmp_path / f"f{i}").mkdir()
    server, _ = make_server(host)
    out = call(server, "bfs_describe_features", {"projects": folders})
    assert out["ok"] is False and f"At most {D.MAX_PROJECTS} projects per call" in out["error"]
    long_label = call(server, "bfs_set_analysis_projects", {"projects": [{"path": str(host), "label": "x" * 41}]})
    assert long_label["ok"] is False and "label must be 1-40 characters" in long_label["error"]


def test_describe_names_a_cache_kept_outside_the_project_by_its_file(tmp_path, make_server, monkeypatch):
    from bfs2.analytics.explore import views as V

    elsewhere = tmp_path / "user_cache"
    monkeypatch.setattr(V, "candidate_cache_dirs", lambda root, cache_root: [elsewhere])
    server, _ = make_server(make_plate(tmp_path / "p"))
    cache = call(server, "bfs_describe_features")["projects"][0]["cache"]
    assert cache["file"].startswith("explore_merged.") and (elsewhere / cache["file"]).is_file()


def test_provenance_summary_lists_verified_settings_first_and_counts_the_rest():
    from bfs2.analytics.provenance_diff import (
        AcquisitionFacts,
        ParamsSnapshot,
        ProjectProvenance,
        diff_provenances,
    )

    def project(label: str, params: dict[str, str]) -> ProjectProvenance:
        return ProjectProvenance(
            label=label,
            root=Path(label),
            features_table=Path(f"{CHAIN}_features.csv"),
            chain=CHAIN,
            available_chains=(CHAIN,),
            snapshot=ParamsSnapshot(Path("snap.csv"), "features_snapshot", None, params),
            upstream_status="verified",
            conflicts=(),
            acquisition=AcquisitionFacts({"instrument": label}, {"instrument": "raw file name"}),
        )

    many = {f"const_ch{i}_raw_max": str(i) for i in range(12)}
    diff = diff_provenances(
        [
            project("a", {**CONSISTENT, **many, "debug_mode": "true"}),
            project("b", {**CONSISTENT, **dict.fromkeys(many, "999"), "debug_mode": "false"}),
        ]
    )
    out = D.provenance_summary(diff)
    intensities = out["settings"]["intensities"]
    assert intensities["count"] == 12 and len(intensities["differ"]) == 8 and len(intensities["more"]) == 4
    assert intensities["differ"][0] == {"key": "const_ch0_raw_max", "values": {"a": "0", "b": "999"}}
    assert out["counts"]["cosmetic"] == 1 and out["counts"]["material"] == 12
    assert out["fact_differences"] == [{"name": "instrument", "values": {"a": "a", "b": "b"}}]
    assert out["projects"][0]["snapshot"] == "snap.csv"
