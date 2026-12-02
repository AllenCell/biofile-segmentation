"""Opt-in evaluation of the assistant's data tools on copies of real projects (P4-09).

Each scenario in ``tests/fixtures/assistant_eval/scenarios.json`` is a question a user asks (object
counts, class fractions, missing measurements, outlier wells, processing differences, batch-effect
severity on the four laser-power projects, the EC50 of a synthetic plate), the ``bfs_*`` tool call that
grounds the answer, and checks on that tool's result, measured on the real data. The tools run through
the MCP server exactly as Claude calls them (argument validation included); no model is called, so the
answers are deterministic.

The scenarios run only with ``BFS_ASSISTANT_EVAL=1`` and are marked ``slow``, so CI never runs them.
``BFS_ASSISTANT_EVAL_DATA`` lists the folders holding the source projects (``os.pathsep``-separated);
a scenario whose project is in none of them is skipped and says which. Every project is copied into a
session temp folder first: ``configs/``, ``classifier_predictions/``, ``paths_csv/`` (the file lists
the batch metadata and provenance are read from) and ``tracked/`` are copied, ``features/`` files
(only those a project lists, when it lists any) are hard-linked when the volume allows and copied
otherwise. The tools then write their caches into the copy, never into the source.
A JSON report (scenario, tool, seconds, every check with its value) is written to
``BFS_ASSISTANT_EVAL_REPORT`` or next to the copies.

Run on this workstation::

    BFS_ASSISTANT_EVAL=1 BFS_ASSISTANT_EVAL_DATA="<scratch>;F:/" python -m pytest tests/test_ui/test_assistant_data_eval.py

The checker and the scenario loader are plain functions, unit-tested below without any data.
"""

from __future__ import annotations

import asyncio
import fnmatch
import json
import math
import os
import re
import shutil
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

SCENARIOS_FILE = Path(__file__).resolve().parents[1] / "fixtures" / "assistant_eval" / "scenarios.json"
ENABLED = os.environ.get("BFS_ASSISTANT_EVAL") == "1"
#: Copied whole when present; ``features/`` is linked or copied file by file.
COPIED_FOLDERS = ("configs", "classifier_predictions", "paths_csv", "tracked")
_SELECTOR = re.compile(r"^(?P<name>[^\[\]]*)(?:\[(?P<key>[^=\]]+)=(?P<value>[^\]]*)\])?$")
_ROOT_REF = re.compile(r"^\{root:(?P<name>[^}]+)\}$")
_MISSING = object()

eval_only = pytest.mark.skipif(not ENABLED, reason="opt-in: set BFS_ASSISTANT_EVAL=1 (and BFS_ASSISTANT_EVAL_DATA)")


# ---------------------------------------------------------------------------------------- the checker
def load_scenarios(path: Path = SCENARIOS_FILE) -> dict[str, Any]:
    """The scenario file, checked: every scenario names a known project, a bfs_* tool and checks."""
    data = json.loads(path.read_text(encoding="utf-8"))
    projects = data.get("projects") or {}
    seen: set[str] = set()
    for scenario in data.get("scenarios") or []:
        sid = scenario.get("id")
        if not sid or sid in seen:
            raise ValueError(f"Scenario ids must be unique and non-empty: {sid!r}.")
        seen.add(sid)
        if scenario.get("project") not in projects:
            raise ValueError(f"Scenario {sid} uses unknown project {scenario.get('project')!r}.")
        if not str(scenario.get("tool", "")).startswith("bfs_") or not scenario.get("checks"):
            raise ValueError(f"Scenario {sid} needs a bfs_* tool and at least one check.")
        for ref in _root_refs(scenario.get("args")):
            if ref not in projects:
                raise ValueError(f"Scenario {sid} refers to unknown project {ref!r} in its args.")
    return data


def _root_refs(value: Any) -> list[str]:
    """The project names ``{root:<name>}`` strings in ``value`` refer to."""
    if isinstance(value, str):
        match = _ROOT_REF.match(value)
        return [match["name"]] if match else []
    if isinstance(value, Mapping):
        return [ref for v in value.values() for ref in _root_refs(v)]
    if isinstance(value, list):
        return [ref for v in value for ref in _root_refs(v)]
    return []


def substitute_roots(value: Any, roots: Mapping[str, Path]) -> Any:
    """``value`` with every ``{root:<name>}`` string replaced by that project's copied folder."""
    if isinstance(value, str):
        match = _ROOT_REF.match(value)
        return str(roots[match["name"]]) if match else value
    if isinstance(value, Mapping):
        return {k: substitute_roots(v, roots) for k, v in value.items()}
    if isinstance(value, list):
        return [substitute_roots(v, roots) for v in value]
    return value


def resolve(data: Any, path: str) -> Any:
    """The value at ``path`` in a tool result, or ``_MISSING``.

    ``path`` is dot-separated: a dict key, a list index, and optionally a selector ``name[key=value]``
    that picks the first list element whose ``key`` (a dict key, or an index for a list row) reads
    ``value`` as text: ``findings[check=scene_object_count]``, ``rows[0=apoptotic]``.
    """
    current = data
    for token in path.split("."):
        match = _SELECTOR.match(token)
        if match is None:
            return _MISSING
        name, key, wanted = match["name"], match["key"], match["value"]
        if name:
            current = _step(current, name)
            if current is _MISSING:
                return _MISSING
        if key is not None:
            if not isinstance(current, list):
                return _MISSING
            current = next((item for item in current if str(_step(item, key)) == wanted), _MISSING)
            if current is _MISSING:
                return _MISSING
    return current


def _step(node: Any, name: str) -> Any:
    if isinstance(node, Mapping):
        return node.get(name, _MISSING)
    if isinstance(node, list) and re.fullmatch(r"-?\d+", name):
        index = int(name)
        return node[index] if -len(node) <= index < len(node) else _MISSING
    return _MISSING


def _close(actual: Any, spec: Mapping[str, Any], target: float) -> bool:
    if not isinstance(actual, (int, float)) or isinstance(actual, bool) or not math.isfinite(actual):
        return False
    tolerance = float(spec.get("abs", 0.0)) + float(spec.get("rel", 0.0)) * abs(target)
    return abs(float(actual) - target) <= (tolerance or 1e-9)


def evaluate(result: Any, spec: Mapping[str, Any]) -> dict[str, Any]:
    """One check of ``spec`` on a tool result: ``{"path", "actual", "ok", "expected"}``.

    Ops: ``eq``, ``approx`` (with ``abs`` and/or ``rel``), ``ge``/``gt``/``le``/``lt``, ``len``,
    ``contains`` (text of the value, JSON for a container). ``over`` divides the value by the one at
    that path first (a fraction from two counts).
    """
    path = str(spec["path"])
    actual = resolve(result, path)
    if "over" in spec and actual is not _MISSING:
        total = resolve(result, str(spec["over"]))
        numbers = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (actual, total))
        actual = actual / total if numbers and total else _MISSING
    out: dict[str, Any] = {"path": path, "actual": None if actual is _MISSING else actual}
    ops = [k for k in ("eq", "approx", "ge", "gt", "le", "lt", "len", "contains") if k in spec]
    if len(ops) != 1:
        raise ValueError(f"A check needs exactly one of eq/approx/ge/gt/le/lt/len/contains: {dict(spec)}")
    op = ops[0]
    expected = spec[op]
    out["expected"] = {op: expected}
    if actual is _MISSING:
        out["ok"] = False
        return out
    number = isinstance(actual, (int, float)) and not isinstance(actual, bool)
    if op == "eq":
        ok = actual == expected
    elif op == "approx":
        ok = _close(actual, spec, float(expected))
    elif op == "len":
        ok = isinstance(actual, (list, tuple, Mapping, str)) and len(actual) == expected
    elif op == "contains":
        text = actual if isinstance(actual, str) else json.dumps(actual, default=str)
        ok = str(expected) in text
    else:
        compare = {"ge": float.__ge__, "gt": float.__gt__, "le": float.__le__, "lt": float.__lt__}[op]
        ok = number and compare(float(actual), float(expected))
    out["ok"] = bool(ok)
    return out


# ---------------------------------------------------------------------------------------- the projects
def find_source(name: str, data_roots: list[Path]) -> Path | None:
    """The first of ``data_roots`` holding a folder ``name``."""
    return next((root / name for root in data_roots if (root / name).is_dir()), None)


def _link_or_copy(src: Path, dst: Path) -> None:
    try:
        os.link(src, dst)
    except OSError:  # another volume, or a filesystem without hard links
        shutil.copy2(src, dst)


def copy_project(source: Path, dest: Path, features: list[str] | None = None) -> Path:
    """A working copy of ``source`` at ``dest`` that the tools may write caches into.

    ``features/`` files are hard-linked (read only by the tools) or copied; with ``features`` only
    the files matching one of those patterns. The rest of :data:`COPIED_FOLDERS` is copied, so a
    settings migration can never rewrite the source through a link.
    """
    dest.mkdir(parents=True, exist_ok=True)
    for folder in COPIED_FOLDERS:
        if (source / folder).is_dir():
            shutil.copytree(source / folder, dest / folder, dirs_exist_ok=True)
    (dest / "features").mkdir(exist_ok=True)
    for path in sorted((source / "features").iterdir()):
        if not path.is_file() or (features and not any(fnmatch.fnmatch(path.name, p) for p in features)):
            continue
        if not (dest / "features" / path.name).exists():
            _link_or_copy(path, dest / "features" / path.name)
    return dest


def synthetic_dose_plate(dest: Path, spec: Mapping[str, Any]) -> Path:
    """A plate whose ``gpu_int_mean_C0_nuclei`` follows a 4PL curve of ``Metadata_Dose`` (pure but for I/O).

    Each dose is imaged in ``wells_per_dose`` wells of ``cells_per_well`` nuclei with normal noise of
    ``cv`` times the curve; dose 0 is labelled DMSO. The true EC50, Hill slope and plateaus are in ``spec``.
    """
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(int(spec.get("seed", 0)))
    ec50, hill = float(spec["ec50_um"]), float(spec["hill"])
    bottom, top, cv = float(spec["bottom"]), float(spec["top"]), float(spec.get("cv", 0.08))
    rows = []
    well = 0
    for dose in spec["doses_um"]:
        for _rep in range(int(spec["wells_per_dose"])):
            name = f"{chr(65 + well // 12)}{well % 12 + 1:02d}"
            well += 1
            mu = bottom if dose <= 0 else bottom + (top - bottom) / (1.0 + (ec50 / dose) ** hill)
            for obj in range(int(spec["cells_per_well"])):
                rows.append(
                    {
                        "scene_id": f"plate1_{name}",
                        "timepoint": 0,
                        "object_id": obj + 1,
                        "Metadata_Well": name,
                        "Metadata_Dose": "DMSO" if dose <= 0 else f"{dose:g} uM",
                        "gpu_volume_um3_C0_nuclei": float(rng.normal(800.0, 60.0)),
                        "gpu_int_mean_C0_nuclei": float(rng.normal(mu, cv * mu)),
                    }
                )
    (dest / "features").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(dest / "features" / "features.parquet")
    return dest


# ---------------------------------------------------------------------------------------- the scenarios
def _scenario_ids() -> list[str]:
    try:
        return [s["id"] for s in load_scenarios()["scenarios"]]
    except (OSError, ValueError):
        return []


@pytest.fixture(scope="session")
def eval_session(tmp_path_factory):
    """The scenario file, a folder for the project copies, and the report the scenarios fill."""
    data = load_scenarios()
    roots = [Path(p) for p in os.environ.get("BFS_ASSISTANT_EVAL_DATA", "").split(os.pathsep) if p.strip()]
    work = tmp_path_factory.mktemp("assistant_eval")
    state: dict[str, Any] = {"data": data, "roots": roots, "work": work, "copies": {}, "report": []}
    yield state
    report = Path(os.environ.get("BFS_ASSISTANT_EVAL_REPORT") or work / "assistant_eval_report.json")
    report.write_text(json.dumps(state["report"], indent=1, default=str), encoding="utf-8")


def _project_root(state: dict[str, Any], name: str) -> Path:
    """The copied folder of project ``name``, made on first use; skips when its source is missing."""
    if name in state["copies"]:
        return state["copies"][name]
    spec = state["data"]["projects"][name]
    dest = state["work"] / name
    if spec.get("synthetic") == "dose_response":
        root = synthetic_dose_plate(dest, spec)
    else:
        source = find_source(spec["source"], state["roots"])
        if source is None:
            searched = ", ".join(str(r) for r in state["roots"]) or "nothing (BFS_ASSISTANT_EVAL_DATA is unset)"
            pytest.skip(f"Project {spec['source']!r} for {name} is in none of: {searched}.")
        root = copy_project(source, dest, spec.get("features"))
    from bfs2.config.params_io import ensure_default_params

    ensure_default_params(root / "configs" / "processing_parameters.csv")
    state["copies"][name] = root
    return root


def _call(root: Path, tool: str, args: dict[str, Any]) -> dict[str, Any]:
    """Call ``tool`` through the MCP server, as Claude does; the result's JSON text."""
    from mcp.types import TextContent

    from bfs2.ui.assistant.server import create_server
    from bfs2.ui.assistant.session import AssistantSession
    from bfs2.ui.assistant.tools import AssistantTools

    tools = AssistantTools(AssistantSession(root, root / "configs" / "processing_parameters.csv"))
    result = asyncio.run(create_server(tools).call_tool(tool, args))
    text = next(block.text for block in getattr(result, "content", []) if isinstance(block, TextContent))
    return json.loads(text)


@pytest.mark.slow
@eval_only
@pytest.mark.parametrize("scenario_id", _scenario_ids())
def test_scenario(eval_session, scenario_id):
    pytest.importorskip("duckdb")
    pytest.importorskip("mcp")
    state = eval_session
    scenario = next(s for s in state["data"]["scenarios"] if s["id"] == scenario_id)
    names = {scenario["project"], *_root_refs(scenario.get("args"))}
    roots = {name: _project_root(state, name) for name in sorted(names)}
    args = substitute_roots(scenario.get("args") or {}, roots)
    started = time.perf_counter()
    result = _call(roots[scenario["project"]], scenario["tool"], args)
    seconds = round(time.perf_counter() - started, 2)
    checks = [evaluate(result, spec) for spec in scenario["checks"]]
    ok_expected = scenario.get("expect_ok", True)
    state["report"].append(
        {
            "id": scenario_id,
            "question": scenario["question"],
            "tool": scenario["tool"],
            "seconds": seconds,
            "ok": result.get("ok") == ok_expected and all(c["ok"] for c in checks),
            "checks": checks,
        }
    )
    assert result.get("ok") == ok_expected, f"{scenario['tool']} returned {json.dumps(result, default=str)[:1500]}"
    failed = [c for c in checks if not c["ok"]]
    assert not failed, f"{scenario_id}: {json.dumps(failed, default=str)}"


# ---------------------------------------------------------------------------------------- self-tests (CI)
@pytest.mark.unit
def test_the_scenario_file_loads_and_covers_the_canonical_questions():
    data = load_scenarios()
    ids = [s["id"] for s in data["scenarios"]]
    assert len(ids) >= 10
    tools = {s["tool"] for s in data["scenarios"]}
    assert {"bfs_describe_features", "bfs_qc_checks", "bfs_batch_effect_report", "bfs_fit_curve"} <= tools
    for scenario in data["scenarios"]:
        for spec in scenario["checks"]:
            evaluate({}, spec)  # every check names exactly one op


@pytest.mark.unit
def test_every_scenario_tool_is_an_assistant_tool():
    pytest.importorskip("mcp")
    from bfs2.ui.assistant.tools import AssistantTools

    assert {s["tool"] for s in load_scenarios()["scenarios"]} <= set(AssistantTools.TOOL_NAMES)


@pytest.mark.unit
def test_load_scenarios_refuses_a_broken_file(tmp_path):
    def write(data):
        path = tmp_path / "s.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    base = {"projects": {"p": {"source": "x"}}}
    good = {"id": "a", "project": "p", "tool": "bfs_qc_checks", "checks": [{"path": "ok", "eq": True}]}
    assert load_scenarios(write({**base, "scenarios": [good]}))["scenarios"][0]["id"] == "a"
    for bad, message in (
        ([good, good], "unique"),
        ([{**good, "project": "q"}], "unknown project"),
        ([{**good, "tool": "rm"}], "bfs_\\* tool"),
        ([{**good, "args": {"projects": ["{root:nope}"]}}], "unknown project 'nope'"),
    ):
        with pytest.raises(ValueError, match=message):
            load_scenarios(write({**base, "scenarios": bad}))


RESULT = {
    "ok": True,
    "objects_used": 200,
    "rows": [["apoptotic", 30, 30], ["interphase", 170, 170]],
    "projects": [{"findings": [{"check": "debris", "n": 3}, {"check": "scene_object_count", "z": 3.776}]}],
    "classifiers": [{"primary": False, "n": 1}, {"primary": True, "n": 2}],
    "warnings": ["Groups come from classifier output (circularity)."],
}


@pytest.mark.unit
@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("objects_used", 200),
        ("rows[0=apoptotic].1", 30),
        ("rows.-1.0", "interphase"),
        ("projects.0.findings[check=scene_object_count].z", 3.776),
        ("classifiers[primary=True].n", 2),
    ],
)
def test_resolve_follows_keys_indices_and_selectors(path, value):
    assert resolve(RESULT, path) == value


@pytest.mark.unit
@pytest.mark.parametrize("path", ["nope", "rows.9", "rows[0=mitotic].1", "objects_used.x", "rows.x", "a[b"])
def test_resolve_reports_a_missing_value(path):
    assert resolve(RESULT, path) is _MISSING


@pytest.mark.unit
@pytest.mark.parametrize(
    ("spec", "ok"),
    [
        ({"path": "objects_used", "eq": 200}, True),
        ({"path": "objects_used", "eq": 201}, False),
        ({"path": "projects.0.findings[check=scene_object_count].z", "approx": 3.78, "abs": 0.01}, True),
        ({"path": "projects.0.findings[check=scene_object_count].z", "approx": 3.6, "rel": 0.01}, False),
        ({"path": "rows[0=apoptotic].1", "over": "objects_used", "approx": 0.15, "abs": 1e-9}, True),
        ({"path": "objects_used", "ge": 200}, True),
        ({"path": "objects_used", "gt": 200}, False),
        ({"path": "objects_used", "lt": 300}, True),
        ({"path": "objects_used", "le": 100}, False),
        ({"path": "rows", "len": 2}, True),
        ({"path": "warnings", "contains": "circularity"}, True),
        ({"path": "warnings", "contains": "confounded"}, False),
        ({"path": "ok", "ge": 1}, False),  # a bool is not a number
        ({"path": "nope", "eq": None}, False),  # missing is never equal, not even to null
    ],
)
def test_evaluate(spec, ok):
    assert evaluate(RESULT, spec)["ok"] is ok


@pytest.mark.unit
@pytest.mark.parametrize("n", [None, "5", True])
def test_evaluate_fails_a_ratio_whose_numerator_is_not_a_number(n):
    check = evaluate({"n": n, "total": 10}, {"path": "n", "over": "total", "approx": 0.5})
    assert check["ok"] is False and check["actual"] is None


@pytest.mark.unit
def test_evaluate_needs_exactly_one_op():
    with pytest.raises(ValueError, match="exactly one of"):
        evaluate(RESULT, {"path": "ok", "eq": True, "ge": 1})


@pytest.mark.unit
def test_substitute_roots_and_find_source(tmp_path):
    (tmp_path / "b" / "proj").mkdir(parents=True)
    assert find_source("proj", [tmp_path / "a", tmp_path / "b"]) == tmp_path / "b" / "proj"
    assert find_source("proj", []) is None
    args = {"projects": [{"path": "{root:x}"}, "{root:y}", "plain"], "n": 3}
    out = substitute_roots(args, {"x": Path("/X"), "y": Path("/Y")})
    assert out == {"projects": [{"path": str(Path("/X"))}, str(Path("/Y")), "plain"], "n": 3}
    assert _root_refs(args) == ["x", "y"]


@pytest.mark.unit
def test_copy_project_links_only_the_listed_features_and_copies_settings(tmp_path):
    src = tmp_path / "src"
    (src / "features").mkdir(parents=True)
    (src / "configs").mkdir()
    (src / "features" / "A_features.csv").write_text("a", encoding="utf-8")
    (src / "features" / "B_features.csv").write_text("b", encoding="utf-8")
    (src / "configs" / "processing_parameters.csv").write_text("Parameter,Value\n", encoding="utf-8")
    (src / "paths_csv").mkdir()
    (src / "paths_csv" / "file_list.csv").write_text("path,scenes\n", encoding="utf-8")
    dest = copy_project(src, tmp_path / "dst", ["A_*"])
    assert sorted(p.name for p in (dest / "features").iterdir()) == ["A_features.csv"]
    assert (dest / "paths_csv" / "file_list.csv").read_text(encoding="utf-8") == "path,scenes\n"
    settings = dest / "configs" / "processing_parameters.csv"
    settings.write_text("changed", encoding="utf-8")
    assert (src / "configs" / "processing_parameters.csv").read_text(encoding="utf-8") == "Parameter,Value\n"
    copy_project(src, dest, ["A_*"])  # a second copy into the same folder keeps what is there


@pytest.mark.unit
def test_the_synthetic_plate_follows_its_curve(tmp_path):
    pd = pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    spec = {"ec50_um": 1.0, "hill": 1.0, "bottom": 100.0, "top": 300.0, "doses_um": [0.0, 1.0, 100.0]}
    spec.update({"wells_per_dose": 2, "cells_per_well": 400, "cv": 0.01, "seed": 3})
    frame = pd.read_parquet(synthetic_dose_plate(tmp_path, spec) / "features" / "features.parquet")
    assert len(frame) == 3 * 2 * 400 and frame["Metadata_Well"].nunique() == 6
    medians = frame.groupby("Metadata_Dose")["gpu_int_mean_C0_nuclei"].median()
    assert medians["DMSO"] == pytest.approx(100.0, rel=0.01)
    assert medians["1 uM"] == pytest.approx(200.0, rel=0.01)  # half way at the EC50
    assert medians["100 uM"] == pytest.approx(298.0, rel=0.01)
