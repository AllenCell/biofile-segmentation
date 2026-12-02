"""The Features page's Embeddings tab binds every registered ``emb_*`` row through ``sm.`` widgets.

The rows were registered (so a GUI save kept them) but no page drew them, so the only way to run
the embedding phase from the app was to edit the CSV by hand. The bindings are asserted from the
page's AST -- a key must be ``args[1]`` of a real ``sm.<widget>`` call, not merely mentioned in a
help string -- and the run action must still build its request through the adapter ``bfs batch``
uses, so the GUI and the headless run read the same rows.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import yaml

from bfs2.config._default_params import DEFAULT_PARAMS

pytestmark = pytest.mark.unit

PAGE = Path(__file__).resolve().parents[2] / "bfs2" / "ui" / "streamlit_app" / "pages" / "features.py"
EMB_KEYS = {str(row["Parameter"]) for row in DEFAULT_PARAMS if str(row["Parameter"]).startswith("emb_")}


def _tree() -> ast.Module:
    return ast.parse(PAGE.read_text(encoding="utf-8"))


def _sm_widget_keys(tree: ast.AST) -> dict[str, set[str]]:
    """Registered key -> the ``sm.<widget>`` names that bind it (``args[1]`` of the call)."""
    bound: dict[str, set[str]] = {}
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "sm"
            and len(node.args) > 1
            and isinstance(node.args[1], ast.Constant)
            and isinstance(node.args[1].value, str)
        ):
            bound.setdefault(node.args[1].value, set()).add(node.func.attr)
    return bound


def test_the_registry_has_the_seven_embedding_rows():
    assert EMB_KEYS == {
        "emb_enabled",
        "emb_model_dir",
        "emb_models",
        "emb_level",
        "emb_batch_size",
        "emb_crop_size",
        "emb_channel_order",
    }


def test_every_registered_emb_key_is_bound_by_a_real_sm_widget():
    bound = _sm_widget_keys(_tree())
    unbound = sorted(k for k in EMB_KEYS if k not in bound)
    assert not unbound, f"emb_* rows with no sm.* widget on the Features page: {unbound}"
    assert bound["emb_enabled"] == {"checkbox"}
    assert bound["emb_level"] == {"selectbox"}
    assert bound["emb_models"] == {"multiselect", "text_input"}, (
        "a model list when the folder has models, text otherwise"
    )
    assert bound["emb_batch_size"] == bound["emb_crop_size"] == {"number_input"}


def test_the_embeddings_tab_exists_and_its_widgets_live_inside_it():
    tree = _tree()
    render = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "render_features_page")
    tabs_call = next(
        n
        for n in ast.walk(render)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "tabs"
    )
    labels = [e.value for e in tabs_call.args[0].elts]  # type: ignore[attr-defined]
    index = labels.index("Embeddings")
    block = next(
        w
        for w in ast.walk(render)
        if isinstance(w, ast.With)
        and any(
            isinstance(i.context_expr, ast.Subscript)
            and isinstance(i.context_expr.slice, ast.Constant)
            and i.context_expr.slice.value == index
            for i in w.items
        )
    )
    called = {c.func.id for c in ast.walk(block) if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)}
    assert "render_embeddings_tab" in called
    tab = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "render_embeddings_tab")
    assert set(_sm_widget_keys(tab)) == EMB_KEYS, "every emb_* widget is drawn on the Embeddings tab and nowhere else"


def test_the_run_action_builds_its_request_through_the_shared_adapter():
    """So the emb_* rows reach the embedding phase from the GUI exactly as from ``bfs batch``."""
    tree = _tree()
    action = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "run_features_action")
    calls = {c.func.id for c in ast.walk(action) if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)}
    assert "params_to_feature_request" in calls
    assert "FeatureRequest" not in calls, "the page must not build a FeatureRequest of its own"


def _model(root: Path, name: str, **config) -> Path:
    folder = root / name
    folder.mkdir(parents=True)
    (folder / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    return folder


def test_embedding_model_rows_describe_each_model_and_keep_a_broken_one_visible(tmp_path):
    from bfs2.ui.streamlit_app.pages.features import EMBEDDING_MODEL_TABLE_COLUMNS, embedding_model_rows

    _model(
        tmp_path,
        "celldino3d_mitotic_v1",
        backend="celldino3d",
        embed_dim=384,
        canonical_size=[48, 80, 80],
        target_spacing_um=[0.5, 0.25, 0.25],
        channels=1,
    )
    dino = _model(
        tmp_path,
        "dinov2_vitb16_jump",
        architecture="dinov2_vitb16",
        weights="weights.pt",
        column_prefix="dinov2",
        embedding_dim=768,
        channels=["DNA", "ER", "RNA", "AGP", "Mito"],
        crop_size=224,
    )
    (dino / "weights.pt").write_bytes(b"x")
    _model(tmp_path, "broken", backend="celldino3d", embed_dim=16)  # no canonical_size / spacing / channels
    (tmp_path / "not_a_model").mkdir()

    rows = {r["name"]: r for r in embedding_model_rows(tmp_path)}
    assert set(rows) == {"celldino3d_mitotic_v1", "dinov2_vitb16_jump", "broken"}
    assert all(set(r) == set(EMBEDDING_MODEL_TABLE_COLUMNS) for r in rows.values())
    cd = rows["celldino3d_mitotic_v1"]
    assert (cd["backend"], cd["embed_dim"], cd["weights"], cd["status"]) == ("celldino3d", "384", "random init", "ok")
    assert cd["canonical_size"] == "48 x 80 x 80 @ 0.5/0.25/0.25 um"
    dn = rows["dinov2_vitb16_jump"]
    assert (dn["backend"], dn["embed_dim"], dn["canonical_size"], dn["weights"]) == (
        "deepcellmorpho",
        "768",
        "224 px crops",
        "weights.pt",
    )
    assert rows["broken"]["status"].startswith("not loadable:") and "missing" in rows["broken"]["status"]


def test_embedding_model_rows_list_a_malformed_yaml_and_a_bad_scalar_instead_of_raising(tmp_path):
    from bfs2.ui.streamlit_app.pages.features import embedding_model_rows

    (tmp_path / "unparseable").mkdir()
    (tmp_path / "unparseable" / "config.yaml").write_text("backend: [celldino3d\nembed_dim: : 3", encoding="utf-8")
    _model(
        tmp_path,
        "bad_scalar",
        backend="celldino3d",
        embed_dim=[384],
        canonical_size=[48, 80, 80],
        target_spacing_um=[0.5, 0.25, 0.25],
        channels=1,
    )
    rows = {r["name"]: r for r in embedding_model_rows(tmp_path)}
    assert set(rows) == {"unparseable", "bad_scalar"}
    assert all(r["status"].startswith("not loadable:") for r in rows.values())


def _celldino3d(root: Path, name: str, **extra) -> Path:
    return _model(
        root,
        name,
        backend="celldino3d",
        embed_dim=384,
        canonical_size=[48, 80, 80],
        target_spacing_um=[0.5, 0.25, 0.25],
        channels=1,
        **extra,
    )


def test_embedding_settings_problem_is_the_features_stages_own_refusal(tmp_path):
    """The tab runs ``parse_embedding_settings`` itself, so what it prints is what the run would raise."""
    from bfs2.ui.streamlit_app.pages.features import embedding_settings_problem

    _celldino3d(tmp_path, "cd3d")
    base = {"emb_model_dir": str(tmp_path), "emb_models": "cd3d", "voxel_xy_um": "0.25", "voxel_z_um": "0.5"}

    fov = embedding_settings_problem({**base, "emb_level": "fov"}, [tmp_path])
    assert fov is not None and "emb_level=object" in fov and "cd3d" in fov
    assert embedding_settings_problem({**base, "emb_level": "object"}, [tmp_path]) is None
    missing_voxels = embedding_settings_problem({"emb_model_dir": str(tmp_path), "emb_level": "object"}, [tmp_path])
    assert missing_voxels is not None and "physical units" in missing_voxels
    unknown = embedding_settings_problem({**base, "emb_models": "nope", "emb_level": "object"}, [tmp_path])
    assert unknown is not None and "names no model" in unknown
    # emb_enabled=False in the params must not short-circuit the check: the tab forces it on.
    assert embedding_settings_problem({**base, "emb_enabled": "False", "emb_level": "fov"}, [tmp_path]) is not None


def test_embedding_settings_problem_reports_a_malformed_config_instead_of_raising(tmp_path):
    """An empty selection loads EVERY model, so a broken config next to a good one must become text, not a
    page-breaking exception."""
    from bfs2.ui.streamlit_app.pages.features import embedding_settings_problem

    _celldino3d(tmp_path, "good")
    (tmp_path / "unparseable").mkdir()
    (tmp_path / "unparseable" / "config.yaml").write_text("backend: [celldino3d\nembed_dim: : 3", encoding="utf-8")
    params = {"emb_model_dir": str(tmp_path), "emb_level": "object", "voxel_xy_um": "0.25", "voxel_z_um": "0.5"}
    problem = embedding_settings_problem(params, [tmp_path])
    assert problem is not None and problem
    assert embedding_settings_problem({**params, "emb_models": "good"}, [tmp_path]) is None


def test_comma_list_rows_hydrate_as_lists_for_their_multiselects(monkeypatch):
    """The state sync writes each CSV cell into session_state; a multiselect fed "a,b" shows one option Streamlit
    cannot find, so the two new comma-list rows need the same parser as the other multiselects."""
    import streamlit as st

    from bfs2.ui.streamlit_app import state as state_mod

    # A private dict, restored on teardown: clearing the process-wide session_state leaked into later tests.
    session_state: dict = {"_params_widget_reload_required": True}  # the sync only runs after a CSV (re)load
    monkeypatch.setattr(st, "session_state", session_state)
    params = {"emb_models": "cd3d, dinov2", "cls_feature_families": "gpu,emb:cd3d"}
    state_mod.sync_widget_state_from_params(params)
    assert session_state["emb_models"] == ["cd3d", "dinov2"]
    assert session_state["cls_feature_families"] == ["gpu", "emb:cd3d"]


def test_models_token_changes_when_a_config_is_edited_in_place(tmp_path):
    import os
    import time

    from bfs2.ui.streamlit_app.pages.features import _embedding_models_token

    config = _celldino3d(tmp_path, "cd3d") / "config.yaml"
    before = _embedding_models_token(tmp_path)
    later = time.time() + 5
    os.utime(config, (later, later))
    assert _embedding_models_token(tmp_path) > before


def test_embedding_model_options_keep_a_stored_name_the_folder_cannot_load():
    """A pruned selection is saved back as empty, and empty means every model: the stored name must stay."""
    from bfs2.ui.streamlit_app.pages.features import embedding_model_options

    assert embedding_model_options(["a", "b"], "b, broken") == ["a", "b", "broken"]
    assert embedding_model_options(["a"], ["a", "renamed"]) == ["a", "renamed"]
    assert embedding_model_options(["a"], "") == ["a"]


def test_the_page_does_not_import_the_feature_pipeline_at_load_time():
    """``bfs2.features.embeddings`` drags batch_processor and measurement_pipeline in (~2 s); only the tab needs it."""
    tree = _tree()
    module_imports = {
        n.module for n in tree.body if isinstance(n, ast.ImportFrom) and n.module and n.module.startswith("bfs2.")
    }
    assert "bfs2.features.embeddings" not in module_imports


def _project(tmp_path: Path) -> tuple[Path, Path]:
    from bfs2.config.params_io import ensure_default_params

    csv = tmp_path / "configs" / "processing_parameters.csv"
    csv.parent.mkdir(parents=True)
    ensure_default_params(csv)
    return tmp_path, csv


_PAGE_APP = """
from bfs2.ui.streamlit_app.pages.features import render_features_page
from bfs2.ui.streamlit_app.params import get_params
from bfs2.ui.streamlit_app.state import sync_widget_state_from_params
sync_widget_state_from_params(get_params())
render_features_page()
"""


def test_the_embeddings_tab_renders_the_model_table_and_the_runtime_refusal(tmp_path, monkeypatch):
    """The whole tab drawn through Streamlit's AppTest against a model folder on disk."""
    from streamlit.testing.v1 import AppTest

    from bfs2.config.params_io import update_params_in_csv

    root, csv = _project(tmp_path)
    models = root / "models" / "embeddings"
    _celldino3d(models, "cd3d")
    update_params_in_csv(csv, {"emb_models": "cd3d", "voxel_xy_um": "0.25", "voxel_z_um": "0.5"})
    monkeypatch.chdir(root)
    at = AppTest.from_string(_PAGE_APP, default_timeout=120)
    at.session_state["project_root"] = str(root)
    at.session_state["params_csv_path"] = csv
    at.session_state["params_project_root"] = str(root)
    from bfs2.config.params_io import load_params_csv

    at.session_state["params"] = load_params_csv(csv)
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    # The folder is read once per folder state, not per rerun.
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    table = next(d for d in at.dataframe if "backend" in list(d.value.columns))
    assert list(table.value["name"]) == ["cd3d"] and list(table.value["embed_dim"]) == ["384"]
    assert at.multiselect(key="emb_models").value == ["cd3d"]
    assert at.selectbox(key="emb_level").value == "fov"
    captions = " ".join(c.value for c in at.caption)
    assert "emb_level=object" in captions, "the fov refusal is shown (as a caption while emb_enabled is off)"
