"""Design contract of the Preprocessing page: ui_kit headings, framed theme-aware histograms, advanced options."""

from __future__ import annotations

import ast
import inspect
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("streamlit")

from bfs2.ui.streamlit_app.pages import preprocessing as page  # noqa: E402

PAGE = Path(page.__file__)
BUILDERS = ("create_float_histogram_figure", "create_intensity_histogram_figure", "create_output_histogram_figure")
EMOJI = re.compile("[\U0001f000-\U0001faff☀-➿⬀-⯿⌀-⏿]")


def _tree() -> ast.Module:
    tree = ast.parse(PAGE.read_text(encoding="utf-8"))
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            child.parent = parent  # type: ignore[attr-defined]
    return tree


def _callee(call: ast.Call) -> str:
    func = call.func
    return func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else ""


def _calls(name: str) -> list[ast.Call]:
    return [n for n in ast.walk(_tree()) if isinstance(n, ast.Call) and _callee(n) == name]


def _ancestors(node: ast.AST):
    while hasattr(node, "parent"):
        node = node.parent  # type: ignore[attr-defined]
        yield node


def _inside_with(node: ast.AST, context_manager: str) -> bool:
    return any(
        isinstance(a, ast.With)
        and any(isinstance(i.context_expr, ast.Call) and _callee(i.context_expr) == context_manager for i in a.items)
        for a in _ancestors(node)
    )


def _string_arg(call: ast.Call, index: int) -> str | None:
    if len(call.args) > index and isinstance(call.args[index], ast.Constant):
        return call.args[index].value
    return None


def _keyword(call: ast.Call, name: str) -> ast.expr | None:
    return next((k.value for k in call.keywords if k.arg == name), None)


@pytest.mark.unit
def test_every_histogram_plot_renders_inside_a_media_frame():
    """Each st.pyplot sits in a media_frame, so browser zoom cannot inflate it past the vh cap."""
    plots = _calls("pyplot")

    assert len(plots) == 3
    assert [p.lineno for p in plots if not _inside_with(p, "media_frame")] == []


@pytest.mark.unit
def test_histogram_frames_default_to_the_small_size_and_share_a_control():
    """Frames start at S and take their size from a control the page renders once per group."""
    frames = _calls("media_frame")
    controls = {_string_arg(c, 0) for c in _calls("media_size")}

    assert len(frames) == 3
    assert {_string_arg(f, 1) for f in frames} == {"S"}
    assert all(_keyword(f, "size_key") is not None for f in frames)
    assert controls == {"denoise_hist", "lf_hist"}
    assert len({ast.unparse(f.args[0]) for f in frames}) == len(frames)
    shared = {_keyword(f, "size_key") for f in frames if isinstance(_keyword(f, "size_key"), ast.Constant)}
    assert {k.value for k in shared} <= controls
    callers = [c for c in _calls("render_float_output_rescaling") if _keyword(c, "size_key") is not None]
    assert {_keyword(c, "size_key").value for c in callers} == controls


@pytest.mark.unit
def test_render_float_output_rescaling_size_key_is_optional_and_last():
    """Existing callers keep working: the new parameter is a trailing keyword with a None default."""
    parameters = inspect.signature(page.render_float_output_rescaling).parameters

    assert list(parameters)[:8] == [
        "ch",
        "ch_name",
        "param_prefix",
        "state_prefix",
        "output_stats",
        "output_scene_name",
        "params",
        "project_root",
    ]
    assert parameters["size_key"].default is None
    assert list(parameters)[-1] == "size_key"


@pytest.mark.unit
def test_displayed_histograms_take_the_page_theme_but_saved_plots_do_not():
    """On-screen figures are themed; the PNG a Save button writes keeps the legacy look."""
    calls = [c for b in BUILDERS for c in _calls(b) if isinstance(c.func, ast.Name)]

    assert len(calls) == 6

    def is_button_click(test: ast.expr) -> bool:
        """``st.button(...)``, or ``st.button(...) or pressed_by_assistant(...)`` (Claude can press Save too)."""
        if isinstance(test, ast.BoolOp):
            return any(is_button_click(v) for v in test.values)
        return isinstance(test, ast.Call) and _callee(test) == "button"

    for call in calls:
        in_save_branch = any(isinstance(a, ast.If) and is_button_click(a.test) for a in _ancestors(call))
        theme = _keyword(call, "theme")
        if in_save_branch:
            assert theme is None, f"line {call.lineno}: a saved plot must keep the legacy look"
        else:
            assert theme is not None and ast.unparse(theme) == "_figure_theme()", f"line {call.lineno}"


@pytest.mark.unit
@pytest.mark.parametrize("theme_type", ["light", "dark"])
def test_figure_theme_returns_the_streamlit_theme_type(monkeypatch, theme_type):
    """The page passes the browser's active theme to the figure builders."""
    monkeypatch.setattr(page.st, "context", SimpleNamespace(theme=SimpleNamespace(type=theme_type)))

    assert page._figure_theme() == theme_type


@pytest.mark.unit
@pytest.mark.parametrize(
    "context",
    [
        SimpleNamespace(theme=SimpleNamespace(type=None)),
        SimpleNamespace(theme=SimpleNamespace(type="sepia")),
        SimpleNamespace(theme=SimpleNamespace()),
        SimpleNamespace(),
    ],
)
def test_figure_theme_is_none_when_streamlit_cannot_say(monkeypatch, context):
    """No theme information means the builders draw their plain default figure."""
    monkeypatch.setattr(page.st, "context", context)

    assert page._figure_theme() is None


@pytest.mark.unit
def test_page_opens_with_one_page_header_and_no_markdown_headings():
    """The H1 comes from ui_kit and in-page headings are section()/subheader, never hand-written markdown."""
    headers = _calls("page_header")
    markdown_headings = [
        c.lineno for c in _calls("markdown") if (text := _string_arg(c, 0)) is not None and re.match(r"#{1,6} ", text)
    ]
    f_string_headings = [
        c.lineno
        for c in _calls("markdown")
        if c.args
        and isinstance(c.args[0], ast.JoinedStr)
        and isinstance(c.args[0].values[0], ast.Constant)
        and re.match(r"#{1,6} ", c.args[0].values[0].value)
    ]

    assert [_string_arg(h, 0) for h in headers] == ["Preprocess"]
    assert not [c for c in _calls("subheader") if _string_arg(c, 0) == "Preprocess"]
    assert markdown_headings == []
    assert f_string_headings == []


@pytest.mark.unit
def test_page_source_has_no_emoji():
    """Labels and toast icons use Material symbols, not emoji."""
    offenders = [n for n, line in enumerate(PAGE.read_text(encoding="utf-8").splitlines(), 1) if EMOJI.search(line)]

    assert offenders == []


@pytest.mark.unit
def test_skip_and_debug_checkboxes_live_in_the_advanced_expander_in_registration_order():
    """Skip-if-exists and Debug Mode moved into advanced_expander without changing keys or order."""
    render = next(
        n for n in ast.walk(_tree()) if isinstance(n, ast.FunctionDef) and n.name == "render_preprocessing_page"
    )
    checkboxes = [
        c
        for c in ast.walk(render)
        if isinstance(c, ast.Call) and _callee(c) == "checkbox" and _string_arg(c, 1) is not None
    ]
    ordered = sorted(checkboxes, key=lambda c: c.lineno)

    assert [_string_arg(c, 1) for c in ordered] == ["save_raw", "raw_skip_if_exists", "debug_mode_preproc"]
    assert [_inside_with(c, "advanced_expander") for c in ordered] == [False, True, True]


@pytest.mark.unit
def test_run_controls_use_the_shared_run_bar_with_the_original_button_keys():
    """Three st.columns buttons spread across the page and had no icons; every other stage page uses run_bar."""
    (call,) = _calls("run_bar")
    assert _string_arg(call, 0) == "run_preproc_btn"
    kwargs = {k.arg: ast.literal_eval(k.value) for k in call.keywords if isinstance(k.value, ast.Constant)}
    assert kwargs["save_key"] == "save_params_preproc"
    assert kwargs["stop_key"] == "stop_preproc"
    assert not [c for c in _calls("button") if _string_arg(c, 0) in {"Save Parameters", "Stop Processing"}]
