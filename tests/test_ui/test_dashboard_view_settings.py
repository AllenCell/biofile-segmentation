"""Saved views carry everything the user set, and the Views menu lists what is saved now.

- A preset (and the saved default, and the view the assistant reads) keeps each embedding panel's
  settings, the KPI strip's settings and the curve-fit card's, and a load puts them back: an
  embedding panel the grid already shows is rebuilt from the loaded settings.
- The Views menu's preset list is filled when the page loads, not only when the server built the
  layout, so a view saved in another session (or tab, or by the assistant) is listed after a reload.
- A partial change that names the filter rows (an assistant's set_filters) sets them even to none.
"""

from __future__ import annotations

import importlib.util

import pytest

from bfs2.analytics.presets import delete_preset, load_presets, save_preset
from bfs2.ui.dashboard import view_config
from bfs2.ui.dashboard.context import DashboardConfig
from bfs2.ui.dashboard.panel_render import grid_item_signature
from bfs2.ui.dashboard.panels import merge_panel_config, normalize_panel
from bfs2.ui.dashboard.view_config import PRESET_CONTROL_IDS, panels_from_view_config, serialize_view_config

_DASH_DEPS = ("dash", "dash_mantine_components", "dash_ag_grid", "dash_iconify", "dash_dynamic_grid_layout")
needs_dash = pytest.mark.skipif(
    not all(importlib.util.find_spec(m) is not None for m in _DASH_DEPS), reason="dash/dmc not installed"
)

EMBED = {
    "method": "umap",
    "n_neighbors": 40,
    "features": "families",
    "families": ["morphology"],
    "color": "predicted_class",
}
KPI = {"cards": {"tracking": ["objects", "tracks"]}, "settings": {"marker": "gpu_int_mean_C0", "threshold": 2.5}}
# The panel-model and layout key of an embedding panel's settings (the saved format).
EMBEDDING_MODEL_KEY = "embedding"
EMBED_PANEL = {"id": "panel-4", "type": "embedding", "x": None, "y": None, "color_by": None}


# ---------------------------------------------------------------------------------------- pure
@pytest.mark.unit
def test_normalize_and_merge_keep_an_embedding_panels_settings():
    """Regression: normalize_panel dropped the embedding settings (only a plate map's travelled)."""
    assert normalize_panel({**EMBED_PANEL, EMBEDDING_MODEL_KEY: EMBED})[EMBEDDING_MODEL_KEY] == EMBED
    merged = merge_panel_config([{**EMBED_PANEL, EMBEDDING_MODEL_KEY: EMBED}], "panel-4", {"x_bin": {"mode": "none"}})
    assert merged[0][EMBEDDING_MODEL_KEY] == EMBED  # an unrelated edit keeps them
    edited = merge_panel_config(merged, "panel-4", {EMBEDDING_MODEL_KEY: {"method": "pca"}})
    assert edited[0][EMBEDDING_MODEL_KEY] == {"method": "pca"}


@pytest.mark.unit
def test_a_view_round_trips_the_embedding_and_kpi_settings():
    config = serialize_view_config(
        [{**EMBED_PANEL, EMBEDDING_MODEL_KEY: {**EMBED, "restore": "abc"}}], [], {}, kpi=KPI, fit={"mode": "selection"}
    )
    item = config["layout"][0]
    assert item[EMBEDDING_MODEL_KEY]["method"] == "umap" and item[EMBEDDING_MODEL_KEY]["n_neighbors"] == 40
    assert "restore" not in item[EMBEDDING_MODEL_KEY]  # a load's token is not a setting
    assert config["kpi"] == KPI and view_config.kpi_settings_from_view_config(config) == KPI
    (panel,) = panels_from_view_config(config)
    assert panel[EMBEDDING_MODEL_KEY]["method"] == "umap" and panel[EMBEDDING_MODEL_KEY]["families"] == ["morphology"]
    assert view_config.kpi_settings_from_view_config({"filters": {}}) is None
    assert view_config.kpi_settings_from_view_config(None) is None


@pytest.mark.unit
def test_every_load_rebuilds_the_embedding_panels_it_restores():
    """A kept grid item is rebuilt only when its signature changes: each load stamps a new token."""
    first = view_config.stamp_embedding_restores(
        [{**EMBED_PANEL, EMBEDDING_MODEL_KEY: EMBED}, {"id": "p", "type": "box"}], "t1"
    )
    again = view_config.stamp_embedding_restores([{**EMBED_PANEL, EMBEDDING_MODEL_KEY: EMBED}], "t2")
    assert first[1] == {"id": "p", "type": "box"}
    assert grid_item_signature(first[0]) != grid_item_signature(again[0])
    assert grid_item_signature(first[0]).startswith("embedding#")
    assert grid_item_signature(EMBED_PANEL) == "embedding"  # one added from the menu
    assert view_config.stamp_embedding_restores([EMBED_PANEL], "t3") == [
        EMBED_PANEL
    ]  # nothing saved, nothing to restore


@pytest.mark.unit
def test_loaded_view_config_picks_the_view_each_trigger_applies():
    presets = {"mine": {"kpi": KPI}, "__default__:plate": {"fit": {"mode": "selection"}}}
    assert view_config.loaded_view_config(presets, "dv-preset-load", selected="mine") == {"kpi": KPI}
    assert view_config.loaded_view_config(presets, "dv-preset-load", selected=None) is None
    assert view_config.loaded_view_config(presets, "dv-bootstrap", mode="plate") == presets["__default__:plate"]
    assert view_config.loaded_view_config(presets, "dv-bootstrap", mode="tracking") is None
    applied = {"seq": 3, "config": {"kpi": KPI}}
    assert view_config.loaded_view_config(presets, "applied", applied=applied, applied_trigger="applied") == {
        "kpi": KPI
    }
    assert view_config.loaded_view_config(presets, "applied", applied={}, applied_trigger="applied") is None


@needs_dash
@pytest.mark.unit
def test_a_partial_change_naming_no_rows_clears_them(tmp_path):
    """Regression: removing the last feature row through the assistant (a set_filters whose rows are
    empty) was dropped as "no rows", so the row stayed."""
    from dash import no_update

    from tests.test_ui.test_dashboard_split import _context

    vctx = _context(tmp_path)
    for rows in ({"numeric": []}, {"numeric_filters": {}}, {"categorical": []}):
        out = view_config.view_config_outputs(vctx, {"filters": rows}, clear_numeric=False)
        restore, numeric, categorical = out[len(view_config._LOAD_ORDER) + 1 : len(view_config._LOAD_ORDER) + 4]
        assert (restore, numeric, categorical) == ([], [], [])
    untouched = view_config.view_config_outputs(vctx, {"filters": {"chart_type": "box"}}, clear_numeric=False)
    assert untouched[len(view_config._LOAD_ORDER) + 1] is no_update


# ---------------------------------------------------------------------------------------- the callbacks
def _callback(*, inputs: str, output: str = ""):
    """The newest server callback taking Input ``inputs`` whose output key holds ``output``, and its spec."""
    from dash._callback import GLOBAL_CALLBACK_LIST, GLOBAL_CALLBACK_MAP

    for key, entry in reversed(list(GLOBAL_CALLBACK_MAP.items())):
        if (
            "callback" in entry
            and output in key
            and any(f"{i['id']}.{i['property']}" == inputs for i in entry["inputs"])
        ):
            spec = next(s for s in reversed(GLOBAL_CALLBACK_LIST) if s["output"] == key)
            return entry["callback"].__wrapped__, spec
    raise LookupError(inputs)


def _with_trigger(fn, prop_id, *args):
    """Call a callback closure as Dash does; ``prop_id`` None is the page-load call."""
    from dash._callback_context import context_value
    from dash._utils import AttributeDict

    triggered = [] if prop_id is None else [{"prop_id": prop_id, "value": None}]
    token = context_value.set(AttributeDict(triggered_inputs=triggered))
    try:
        return fn(*args)
    finally:
        context_value.reset(token)


@pytest.fixture
def app_root(tmp_path):
    from bfs2.ui.dashboard.app import build_dash_app
    from tests.test_ui.test_dashboard_split import _store

    build_dash_app(_store(tmp_path), DashboardConfig(project_root=str(tmp_path), session_id="s"))
    return tmp_path


def _save_args(name: str, *, panels=None, kpi=None, embed=(), embed_ids=()):
    """The preset Save callback's arguments: the two buttons, the name and selection, then the save States."""
    controls = dict.fromkeys(PRESET_CONTROL_IDS)
    controls.update(chart_type="scatter", x="timepoint", y=["gpu_volume_um3_C0"])
    head = (1, 0, name, None, panels, [], [], [], [], [])
    return (*head, *controls.values(), {"mode": "tracking", "dims": "3d"}, None, kpi, list(embed), list(embed_ids))


@needs_dash
@pytest.mark.unit
def test_the_preset_list_is_read_when_the_page_loads(app_root):
    """Regression: the list came from the layout the server built at start, so a view saved in an
    earlier page (or deleted there) was missing (or still listed) after a reload."""
    from dash import no_update

    manage, spec = _callback(inputs="dv-preset-save.n_clicks")
    assert spec["prevent_initial_call"] is False  # Dash runs it once at page load
    save_preset(app_root, "saved after launch", {"filters": {"chart_type": "box"}})
    save_preset(app_root, "__default__:tracking", {"filters": {}})
    options, value = _with_trigger(manage, None, *_save_args(""))
    assert options == [{"label": "saved after launch", "value": "saved after launch"}] and value is no_update
    delete_preset(app_root, "saved after launch")
    assert _with_trigger(manage, None, *_save_args(""))[0] == []


@needs_dash
@pytest.mark.unit
def test_save_keeps_the_embedding_and_kpi_settings(app_root):
    """Regression: Save left out each embedding panel's settings and the KPI strip's."""
    manage, _spec = _callback(inputs="dv-preset-save.n_clicks")
    panels = [{"id": "panel-chart", "type": "chart"}, EMBED_PANEL]
    ids = [{"type": "dv-embed-config", "panel": "panel-4"}]
    _with_trigger(
        manage, "dv-preset-save.n_clicks", *_save_args("emb", panels=panels, kpi=KPI, embed=[EMBED], embed_ids=ids)
    )
    saved = load_presets(app_root)["emb"]
    item = next(i for i in saved["layout"] if i["i"] == "panel-4")
    assert item["embedding"]["method"] == "umap" and item["embedding"]["n_neighbors"] == 40
    assert saved["kpi"] == KPI and saved["dims"] == "3d"


@needs_dash
@pytest.mark.unit
def test_a_loaded_preset_restores_its_embedding_panels(app_root):
    load, _spec = _callback(inputs="dv-preset-load.n_clicks", output="dv-preset-notice.hide")
    save_preset(
        app_root,
        "emb",
        {
            "filters_version": 2,
            "mode": "tracking",
            "layout": [{"i": "panel-4", "type": "embedding", "x": 0, "y": 0, "w": 6, "h": 6, "embedding": EMBED}],
        },
    )
    out = _with_trigger(load, "dv-preset-load.n_clicks", 1, "emb", None, None, {"mode": "tracking"})
    panels = out[-4]
    restored = next(p for p in panels if p["id"] == "panel-4")
    assert restored[EMBEDDING_MODEL_KEY]["method"] == "umap" and restored[EMBEDDING_MODEL_KEY]["restore"]
