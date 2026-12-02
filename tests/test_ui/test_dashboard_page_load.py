"""What the Data Viewer's layout does the moment it mounts.

Two load-time defects, both invisible to a callback test and both found by tracing
React in a real page load:

- A ``dmc.MultiSelect`` without ``value`` gets a NEW ``[]`` default every render, and
  DMC resyncs its state to that prop in an effect, so each render scheduled the
  next. The right-click menu's ``dv-ctx-y`` ran that loop on every page load until a
  timer won the race: 30-200 consecutive effect updates, and React's "Maximum update
  depth exceeded" whenever the run passed 50 (every four-project load, some
  single-project ones).
- A ``dcc.Store`` mounted with ``data=None`` writes ``data`` back on mount, a change
  that runs every callback taking the store as an Input on each page load (nine
  requests on the four-project page, among them the Batch QC drawer's
  features-table scan of every project). A store that starts empty is created
  without ``data``; its callbacks still read None.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from bfs2.ui.dashboard.context import DashboardConfig

_DASH_DEPS = ("dash", "dash_mantine_components", "dash_ag_grid", "dash_iconify", "dash_dynamic_grid_layout")
needs_dash = pytest.mark.skipif(
    not all(importlib.util.find_spec(m) is not None for m in _DASH_DEPS),
    reason="dash/dmc/ag-grid not installed (analytics extra)",
)


def _build(tmp_path: Path):
    """The app for a small tracked, classified project, with every callback it registered."""
    from dash import _callback

    from bfs2.ui.dashboard.app import build_dash_app
    from tests.test_ui.test_dashboard_split import _store

    n0 = len(_callback.GLOBAL_CALLBACK_LIST)
    app = build_dash_app(_store(tmp_path), DashboardConfig(project_root=str(tmp_path), session_id="s"))
    # Global callbacks plus the ones modules register on the app itself (Batch QC, embedding).
    return app, [*_callback.GLOBAL_CALLBACK_LIST[n0:], *app._callback_list]


def _components(node, out: list) -> list:
    from dash.development.base_component import Component

    if isinstance(node, (list, tuple)):
        for child in node:
            _components(child, out)
        return out
    if isinstance(node, Component):
        out.append(node)
        for prop in node._prop_names:
            value = getattr(node, prop, None)
            if isinstance(value, (Component, list, tuple)):
                _components(value, out)
    return out


def _matches(comp_id, dep_id) -> bool:
    """Whether a component's id is a callback dependency's id or fits its ALL/MATCH pattern.

    Dash keeps a pattern id in the spec as a JSON string with each wildcard as a list
    (``["ALL"]``); a component keeps its dict id.
    """
    if isinstance(dep_id, str) and dep_id.startswith("{"):
        dep_id = json.loads(dep_id)
    if isinstance(comp_id, dict) and isinstance(dep_id, dict):
        return comp_id.keys() == dep_id.keys() and all(
            isinstance(want, list) or comp_id[key] == want for key, want in dep_id.items()
        )
    return comp_id == dep_id


@pytest.mark.unit
@needs_dash
def test_no_callback_input_store_starts_with_data_none(tmp_path):
    from dash import dcc

    app, specs = _build(tmp_path)
    inputs = [dep["id"] for spec in specs for dep in spec["inputs"] if dep["property"] == "data"]
    offenders = sorted(
        str(comp.id)
        for comp in _components(app.layout, [])
        if isinstance(comp, dcc.Store)
        and "data" in (props := comp.to_plotly_json()["props"])
        and props["data"] is None
        and any(_matches(comp.id, dep) for dep in inputs)
    )
    assert offenders == []


@pytest.mark.unit
def test_matches_reads_plain_ids_and_pattern_ids():
    store = {"type": "dvfb-memory", "pid": "dvfr"}
    assert _matches("dv-filter-state", "dv-filter-state") and not _matches("dv-filter-state", "dv-other")
    assert _matches(store, '{"pid":["MATCH"],"type":"dvfb-memory"}')
    assert _matches(store, '{"pid":"dvfr","type":"dvfb-memory"}')
    assert not _matches(store, '{"pid":"dv-x-browse","type":"dvfb-memory"}')
    assert not _matches(store, '{"panel":["MATCH"],"type":"dvfb-memory"}')
    assert not _matches(store, "dvfb-memory")


@pytest.mark.unit
@needs_dash
def test_every_multiselect_starts_with_a_list_value_and_list_data(tmp_path):
    app, _specs = _build(tmp_path)
    selects = [c for c in _components(app.layout, []) if type(c).__name__ == "MultiSelect"]
    assert any(c.id == "dv-ctx-y" for c in selects)
    missing = sorted(
        str(c.id)
        for c in selects
        if not isinstance((props := c.to_plotly_json()["props"]).get("value"), list)
        or not isinstance(props.get("data"), list)
    )
    assert missing == []
