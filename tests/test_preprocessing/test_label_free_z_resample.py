"""Label-free z resampling to the model's training z spacing (``lf_model_voxel_z_um``)."""

from __future__ import annotations

import ast
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import ndimage as ndi

from bfs2.config._default_params import DEFAULT_PARAMS
from bfs2.preprocessing.label_free_z_resample import (
    pad_z_to,
    params_with_rows_voxel_z_um,
    resample_z,
    resolve_lf_z_resample_factor,
    row_voxel_z_um,
    to_model_z_grid,
)

REPO = Path(__file__).resolve().parents[2]
BFS2 = REPO / "bfs2"


# ---------------------------------------------------------------------------
# Parameter resolution
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize("value", [None, "", "  ", "None"])
def test_resolve_lf_z_resample_factor_blank_is_off(value):
    params = {"voxel_z_um": "1.0"}
    if value is not None:
        params["lf_model_voxel_z_um"] = value
    assert resolve_lf_z_resample_factor(params) is None


@pytest.mark.unit
def test_resolve_lf_z_resample_factor_registry_default_is_off():
    rows = [p for p in DEFAULT_PARAMS if p["Parameter"] == "lf_model_voxel_z_um"]
    assert len(rows) == 1
    assert rows[0]["Value"] == ""
    assert rows[0]["Stage"] == "preprocessing"
    assert resolve_lf_z_resample_factor({"voxel_z_um": "1.0", "lf_model_voxel_z_um": rows[0]["Value"]}) is None


@pytest.mark.unit
def test_resolve_lf_z_resample_factor_coarser_stack_upsamples_and_logs_both_spacings(caplog):
    with caplog.at_level(logging.INFO, logger="bfs2.preprocessing.label_free_z_resample"):
        factor = resolve_lf_z_resample_factor({"voxel_z_um": "1.0", "lf_model_voxel_z_um": "0.5"})
    assert factor == 2.0
    lines = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
    assert len(lines) == 1
    assert "voxel_z_um=1 um" in lines[0]
    assert "lf_model_voxel_z_um=0.5 um" in lines[0]
    assert "factor 2" in lines[0]


@pytest.mark.unit
def test_resolve_lf_z_resample_factor_finer_stack_downsamples():
    assert resolve_lf_z_resample_factor({"voxel_z_um": 0.25, "lf_model_voxel_z_um": 0.5}) == 0.5


@pytest.mark.unit
def test_resolve_lf_z_resample_factor_equal_spacing_is_off():
    assert resolve_lf_z_resample_factor({"voxel_z_um": "0.5", "lf_model_voxel_z_um": "0.50"}) is None


@pytest.mark.unit
@pytest.mark.parametrize("value", ["0", "-0.5", "nan", "inf", "half"])
def test_resolve_lf_z_resample_factor_rejects_non_positive_value(value):
    with pytest.raises(ValueError, match="lf_model_voxel_z_um=.*not a positive number"):
        resolve_lf_z_resample_factor({"voxel_z_um": "1.0", "lf_model_voxel_z_um": value})


@pytest.mark.unit
@pytest.mark.parametrize("params", [{}, {"voxel_z_um": ""}, {"voxel_z_um": "0"}, {"voxel_z_um": "abc"}])
def test_resolve_lf_z_resample_factor_rejects_unknown_stack_spacing(params):
    with pytest.raises(ValueError, match="voxel_z_um is blank or invalid"):
        resolve_lf_z_resample_factor({**params, "lf_model_voxel_z_um": "0.5"})


# ---------------------------------------------------------------------------
# Resample math
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize(
    ("n_z", "factor", "model_planes"), [(86, 2.0, 172), (60, 2.0, 120), (86, 0.5, 43), (1, 0.1, 1)]
)
def test_to_model_z_grid_factor_direction_and_round_trip_shape(n_z, factor, model_planes):
    vol = np.random.default_rng(0).random((n_z, 5, 7)).astype(np.float32)
    on_model = to_model_z_grid(vol, factor)
    assert on_model.shape == (model_planes, 5, 7)
    back = resample_z(on_model, n_z)
    assert back.shape == vol.shape
    assert back.dtype == np.float32


@pytest.mark.unit
def test_resample_z_round_trip_preserves_a_linear_z_ramp():
    ramp = np.broadcast_to(np.arange(20, dtype=np.float32)[:, None, None], (20, 3, 4))
    up = to_model_z_grid(ramp, 2.0)
    # Plane centres of the 0.5 um grid fall a quarter plane either side of each 1.0 um centre.
    np.testing.assert_allclose(up[1:-1, 0, 0], (np.arange(40) / 2 - 0.25)[1:-1], atol=1e-5)
    np.testing.assert_allclose(resample_z(up, 20)[1:-1], ramp[1:-1], atol=1e-5)


@pytest.mark.unit
def test_resample_z_matches_the_validated_harness_zoom():
    """Same interpolation as the harness that measured AP@0.5 0.295 -> 0.701 on plate 3500008052."""
    vol = np.random.default_rng(1).random((86, 9, 11)).astype(np.float32)
    up = ndi.zoom(vol, (2.0, 1, 1), order=1, mode="nearest", grid_mode=True)
    np.testing.assert_array_equal(to_model_z_grid(vol, 2.0), up)
    back = ndi.zoom(up, (86 / up.shape[0], 1, 1), order=1, mode="nearest", grid_mode=True)
    np.testing.assert_array_equal(resample_z(up, 86), back)


@pytest.mark.unit
def test_resample_z_same_plane_count_is_identity():
    vol = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    np.testing.assert_array_equal(resample_z(vol, 2), vol)


@pytest.mark.unit
def test_pad_z_to_pads_evenly_with_zeros_and_returns_the_own_planes():
    vol = np.ones((3, 2, 2), dtype=np.float32)
    padded, own = pad_z_to(vol, 8)
    assert padded.shape == (8, 2, 2)
    np.testing.assert_array_equal(padded[own], vol)
    assert own == slice(2, 5)  # MONAI's split: diff // 2 before, the rest after
    assert not padded[:2].any() and not padded[5:].any()


@pytest.mark.unit
def test_pad_z_to_leaves_a_deep_enough_stack_alone():
    vol = np.ones((8, 2, 2), dtype=np.float32)
    padded, own = pad_z_to(vol, 8)
    assert padded is vol
    assert own == slice(None)


# ---------------------------------------------------------------------------
# A file-list row's own z spacing (tiff_layout_json)
# ---------------------------------------------------------------------------


def _layout_row(voxel_z_um=None) -> pd.Series:
    if voxel_z_um is None:
        return pd.Series({"path": "a", "tiff_layout_json": pd.NA})
    return pd.Series({"path": "a", "tiff_layout_json": json.dumps({"kind": "single_scene", "voxel_z_um": voxel_z_um})})


@pytest.mark.unit
def test_row_voxel_z_um_reads_the_layout_spacing():
    assert row_voxel_z_um(_layout_row(0.5)) == 0.5
    assert row_voxel_z_um(_layout_row()) is None
    assert row_voxel_z_um({"tiff_layout_json": json.dumps({"kind": "single_scene"})}) is None
    assert row_voxel_z_um({}) is None


@pytest.mark.unit
def test_row_voxel_z_um_refuses_invalid_json():
    with pytest.raises(ValueError, match="Invalid tiff_layout_json for path=x"):
        row_voxel_z_um({"tiff_layout_json": "not json {{"}, where="path=x")


@pytest.mark.unit
def test_params_with_rows_voxel_z_um_uses_the_rows_spacing_for_the_factor():
    params = {"voxel_z_um": "1.0", "lf_model_voxel_z_um": "0.5"}
    got = params_with_rows_voxel_z_um(params, [_layout_row(0.5), _layout_row(0.5), _layout_row()])
    assert got["voxel_z_um"] == 0.5
    assert resolve_lf_z_resample_factor(got) is None
    assert params["voxel_z_um"] == "1.0"  # the caller's params are not changed
    assert params_with_rows_voxel_z_um(params, [_layout_row()]) is params


@pytest.mark.unit
def test_params_with_rows_voxel_z_um_refuses_rows_that_disagree():
    with pytest.raises(ValueError, match="different voxel_z_um"):
        params_with_rows_voxel_z_um({"lf_model_voxel_z_um": "0.5"}, [_layout_row(0.5), _layout_row(1.0)])


@pytest.mark.unit
@pytest.mark.parametrize("model_z", [None, "", "None"])
def test_params_with_rows_voxel_z_um_leaves_a_native_grid_run_alone(model_z):
    """Without lf_model_voxel_z_um the rows' spacing plays no part: mixed or unreadable layouts must not fail."""
    params = {"voxel_z_um": "1.0"}
    if model_z is not None:
        params["lf_model_voxel_z_um"] = model_z
    rows = [_layout_row(0.5), _layout_row(1.0), pd.Series({"path": "a", "tiff_layout_json": "not json {{"})]
    assert params_with_rows_voxel_z_um(params, rows) is params


# ---------------------------------------------------------------------------
# Wiring: every run-configured predictor build carries the factor
# ---------------------------------------------------------------------------

#: Evaluates a model on its own held-out training pairs, which are at the training z spacing.
_NOT_A_RUN_PATH = {"bfs2/training/labelfree_seg_eval.py"}


def _configured_label_free_builds() -> list[tuple[str, int, set[str]]]:
    """Every ``LabelFreeSettings(``/``LabelFreePredictor(`` call that sets ``overlap`` (a run path)."""
    found = []
    for path in sorted(BFS2.rglob("*.py")):
        rel = path.relative_to(REPO).as_posix()
        if rel in _NOT_A_RUN_PATH:
            continue
        text = path.read_text(encoding="utf-8")
        if "LabelFreeSettings(" not in text and "LabelFreePredictor(" not in text:
            continue
        for node in ast.walk(ast.parse(text)):
            if not isinstance(node, ast.Call):
                continue
            name = getattr(node.func, "id", getattr(node.func, "attr", None))
            if name not in ("LabelFreeSettings", "LabelFreePredictor"):
                continue
            kwargs = {kw.arg for kw in node.keywords if kw.arg}
            if "overlap" in kwargs:
                found.append((rel, node.lineno, kwargs))
    return found


@pytest.mark.unit
def test_every_configured_label_free_build_passes_the_z_resample_factor():
    builds = _configured_label_free_builds()
    # orchestrator x3, load_predictors, preload_lf_models, Generate Float Stats, crop preview
    assert len(builds) >= 7, builds
    missing = [f"{rel}:{line}" for rel, line, kwargs in builds if "z_resample_factor" not in kwargs]
    assert not missing, f"label-free builds that drop lf_model_voxel_z_um: {missing}"


#: Calls that hand back params carrying the rows' tiff_layout_json z spacing.
_ROW_SPACING_BUILDERS = {"params_with_rows_voxel_z_um", "_float_stats_params"}


def _is_row_spacing_call(node: ast.AST) -> bool:
    return isinstance(node, ast.Call) and getattr(node.func, "id", None) in _ROW_SPACING_BUILDERS


def _parse_lf_tuning_args(rel: str, function: str) -> list[tuple[int, bool]]:
    """``(line, carries the rows' spacing)`` for each ``parse_lf_tuning_params`` call in ``function``."""
    tree = ast.parse((REPO / rel).read_text(encoding="utf-8"))
    func = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == function)
    bound = {
        n.target.id
        for n in ast.walk(func)
        if isinstance(n, ast.NamedExpr) and isinstance(n.target, ast.Name) and _is_row_spacing_call(n.value)
    } | {
        t.id
        for n in ast.walk(func)
        if isinstance(n, ast.Assign) and _is_row_spacing_call(n.value)
        for t in n.targets
        if isinstance(t, ast.Name)
    }
    return [
        (n.lineno, _is_row_spacing_call(n.args[0]) or (isinstance(n.args[0], ast.Name) and n.args[0].id in bound))
        for n in ast.walk(func)
        if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "parse_lf_tuning_params"
    ]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("rel", "function"),
    [
        ("bfs2/preprocessing/orchestrator.py", "_process_csv_batch"),  # one pool for every row of one source
        ("bfs2/ui/streamlit_app/pages/preprocessing.py", "render_label_free_tab"),  # Generate Float Stats
    ],
)
def test_label_free_settings_built_from_project_params_take_the_rows_z_spacing(rel, function):
    """These sites read project params, not a row's; the rows' tiff_layout_json spacing must reach them."""
    calls = _parse_lf_tuning_args(rel, function)
    assert calls, f"no parse_lf_tuning_params call in {rel}::{function}"
    missing = [line for line, ok in calls if not ok]
    assert not missing, f"{rel} lines {missing} build label-free settings without the rows' voxel_z_um"


@pytest.mark.unit
@pytest.mark.parametrize("value", ["abc", "0", "-0.5"])
def test_float_stats_shows_an_invalid_model_z_spacing_instead_of_raising(monkeypatch, value):
    from bfs2.ui.streamlit_app.pages import preprocessing

    shown: list[str] = []
    monkeypatch.setattr(preprocessing.st, "error", lambda msg, *a, **k: shown.append(str(msg)))

    got = preprocessing._float_stats_params({"voxel_z_um": "1.0", "lf_model_voxel_z_um": value}, None)

    assert got is None
    assert len(shown) == 1 and "lf_model_voxel_z_um" in shown[0] and "not a positive number" in shown[0]


@pytest.mark.unit
def test_float_stats_shows_an_unknown_stack_spacing_instead_of_raising(monkeypatch):
    from bfs2.ui.streamlit_app.pages import preprocessing

    shown: list[str] = []
    monkeypatch.setattr(preprocessing.st, "error", lambda msg, *a, **k: shown.append(str(msg)))

    assert preprocessing._float_stats_params({"voxel_z_um": "", "lf_model_voxel_z_um": "0.5"}, None) is None
    assert len(shown) == 1 and "voxel_z_um is blank or invalid" in shown[0]


@pytest.mark.unit
def test_float_stats_params_use_the_selected_rows_spacing(monkeypatch):
    from bfs2.ui.streamlit_app.pages import preprocessing

    monkeypatch.setattr(preprocessing.st, "error", lambda *a, **k: pytest.fail("no error expected"))
    params = {"voxel_z_um": "1.0", "lf_model_voxel_z_um": "0.5"}

    got = preprocessing._float_stats_params(params, _layout_row(0.5))

    assert got is not None and got["voxel_z_um"] == 0.5
    assert preprocessing._float_stats_params({"voxel_z_um": "1.0"}, _layout_row(0.5)) == {"voxel_z_um": "1.0"}


@pytest.mark.unit
def test_crop_preview_refuses_an_invalid_model_z_spacing_before_loading_anything():
    from bfs2.ui.streamlit_app.pages import load_data

    def loader(*_args):
        raise AssertionError("brightfield must not be loaded")

    params = {"voxel_z_um": "", "lf_model_voxel_z_um": "0.5", "bf_channel_index": "3"}
    assert load_data._run_lf_prediction_cached("x.nd2", 0, 0, params, zstack_loader=loader) is None


@pytest.mark.unit
def test_crop_preview_caches_predictions_per_z_resample_factor(monkeypatch):
    from bfs2.ui.streamlit_app.pages import load_data

    monkeypatch.setattr(load_data, "_lf_prediction_cache", {"_lf_crop_cache_x.nd2_0_0_2.0": {"nuclei": "resampled"}})
    params = {"voxel_z_um": "1.0", "lf_model_voxel_z_um": "0.5"}
    assert load_data._run_lf_prediction_cached("x.nd2", 0, 0, params) == {"nuclei": "resampled"}


@pytest.mark.unit
def test_preprocessing_page_binds_and_collects_lf_model_voxel_z_um(monkeypatch):
    page = BFS2 / "ui/streamlit_app/pages/preprocessing.py"
    tree = ast.parse(page.read_text(encoding="utf-8"))
    bound = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "sm"
        and len(node.args) >= 2
        and isinstance(node.args[1], ast.Constant)
        and node.args[1].value == "lf_model_voxel_z_um"
    ]
    assert len(bound) == 1

    from bfs2.ui.streamlit_app.pages.preprocessing import _PREPROCESSING_PARAM_WIDGET_KEYS

    assert "lf_model_voxel_z_um" in _PREPROCESSING_PARAM_WIDGET_KEYS

    from bfs2.ui.streamlit_app import widget_collectors

    collected: list[str] = []
    monkeypatch.setattr(widget_collectors, "_collect_from_session", lambda keys: collected.extend(keys) or {})
    monkeypatch.setattr(widget_collectors, "_resolve_channel_checkboxes", lambda values, *_: values)
    widget_collectors.collect_preprocess_widgets()
    assert "lf_model_voxel_z_um" in collected
