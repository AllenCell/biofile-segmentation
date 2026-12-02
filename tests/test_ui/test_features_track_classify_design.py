"""Design-refresh guards for the Features, Track and Classify pages.

Read the modules with ``ast`` and assert the binding (a real ``page_header`` call, a real
``run_bar`` key, a checkbox inside the advanced expander), not that a string appears somewhere.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
PAGES = REPO_ROOT / "bfs2/ui/streamlit_app/pages"

# page file -> (render function, sidebar label, run_bar keys, widget keys run_bar replaced)
EXPECTED = {
    "features.py": ("render_features_page", "Features", {"run_feat", "save_params_feat", "stop_feat"}),
    "track.py": (
        "render_track_page",
        "Track",
        {
            "run_track",
            "save_params_track",
            "stop_track",
            "autotune_run_btn",
            "autotune_apply_preset_btn",
            "run_pheno_split",
        },
    ),
    "classification.py": (
        "render_classification_page",
        "Classify",
        {"cls_pool_run", "launch_napari_annotator", "cls_train_button", "cls_predict_button", "cls_bench_run"},
    ),
}


def _tree(name: str) -> ast.Module:
    return ast.parse((PAGES / name).read_text(encoding="utf-8"))


def _calls(tree: ast.AST, func_name: str) -> list[ast.Call]:
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            name = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None
            if name == func_name:
                found.append(node)
    return found


def _str_arg(call: ast.Call, index: int = 0) -> str | None:
    if len(call.args) > index and isinstance(call.args[index], ast.Constant):
        return call.args[index].value
    return None


def _st_calls(tree: ast.AST, attr: str) -> list[ast.Call]:
    return [
        c
        for c in _calls(tree, attr)
        if isinstance(c.func, ast.Attribute) and isinstance(c.func.value, ast.Name) and c.func.value.id == "st"
    ]


@pytest.mark.unit
@pytest.mark.parametrize("page", list(EXPECTED))
def test_page_opens_with_page_header_named_like_the_sidebar(page):
    """Each page's render function starts with page_header(<sidebar label>) and has no st.subheader/st.title."""
    render_name, label, _ = EXPECTED[page]
    tree = _tree(page)
    render = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == render_name)
    first = next(s for s in render.body if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant)))
    assert isinstance(first, ast.Expr) and isinstance(first.value, ast.Call)
    assert getattr(first.value.func, "id", None) == "page_header"
    assert _str_arg(first.value) == label
    assert not _st_calls(tree, "subheader")
    assert not _st_calls(tree, "title")


@pytest.mark.unit
@pytest.mark.parametrize("page", list(EXPECTED))
def test_run_bar_keys_are_the_keys_of_the_buttons_it_replaced(page):
    """run_bar is given the existing button keys and no st.button still owns one of them."""
    _, _, expected = EXPECTED[page]
    tree = _tree(page)
    keys: set[str] = set()
    for call in _calls(tree, "run_bar"):
        run_key = _str_arg(call)
        assert run_key is not None
        keys.add(run_key)
        for kw in call.keywords:
            if kw.arg in {"save_key", "stop_key"} and isinstance(kw.value, ast.Constant):
                keys.add(kw.value.value)
    assert keys == expected

    button_keys = {
        kw.value.value
        for call in _st_calls(tree, "button")
        for kw in call.keywords
        if kw.arg == "key" and isinstance(kw.value, ast.Constant)
    }
    assert not (button_keys & expected)


@pytest.mark.unit
@pytest.mark.parametrize("page", list(EXPECTED))
def test_page_has_no_markdown_pound_headings(page):
    """Single-line headings go through ui_kit.section, not st.markdown('### ...'); multi-line help docs are exempt."""
    for call in _st_calls(_tree(page), "markdown"):
        text = _str_arg(call)
        if text is not None and "\n" not in text:
            assert not text.startswith("#"), text


@pytest.mark.unit
@pytest.mark.parametrize(
    ("page", "keys"),
    [
        ("features.py", {"feat_skip_if_exists", "feat_debug"}),
        ("track.py", {"track_skip_existing", "track_debug"}),
    ],
)
def test_skip_and_debug_checkboxes_sit_inside_the_advanced_expander(page, keys):
    tree = _tree(page)
    inside: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.With) and any(
            isinstance(item.context_expr, ast.Call) and getattr(item.context_expr.func, "id", "") == "advanced_expander"
            for item in node.items
        ):
            for call in _calls(node, "checkbox"):
                key = _str_arg(call, 1)
                if key:
                    inside.add(key)
    assert keys <= inside


@pytest.mark.unit
def test_every_classification_plot_is_inside_a_media_frame():
    tree = _tree("classification.py")
    pyplots = _st_calls(tree, "pyplot")
    assert len(pyplots) == 3
    framed: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.With) and any(
            isinstance(item.context_expr, ast.Call) and getattr(item.context_expr.func, "id", "") == "media_frame"
            for item in node.items
        ):
            framed.update(id(c) for c in _st_calls(node, "pyplot"))
    assert {id(c) for c in pyplots} == framed


@pytest.mark.unit
def test_evaluation_plots_share_one_size_control():
    keys = {_str_arg(c) for c in _calls(_tree("classification.py"), "media_frame")}
    assert {"cls_eval_cm", "cls_eval_roc", "cls_feature_curve"} == keys
    assert any(_str_arg(c) == "cls_eval" for c in _calls(_tree("classification.py"), "media_size"))


@pytest.mark.unit
@pytest.mark.parametrize(("theme", "ink"), [("dark", "#E2E8F0"), ("light", "#0F172A")])
def test_apply_figure_theme_makes_plot_transparent_with_theme_ink(theme, ink):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_hex

    from bfs2.ui.streamlit_app.pages.classification import _apply_figure_theme

    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], label="a")
    ax.legend()
    ax.set_title("t")
    returned = _apply_figure_theme(fig, theme)
    try:
        assert returned == ink
        assert fig.patch.get_alpha() == 0
        assert ax.get_facecolor()[3] == 0
        assert to_hex(ax.title.get_color()).upper() == ink.upper()
        assert to_hex(ax.xaxis.label.get_color()).upper() == ink.upper()
        assert to_hex(ax.get_legend().get_texts()[0].get_color()).upper() == ink.upper()
    finally:
        plt.close(fig)


@pytest.mark.unit
def test_theme_type_defaults_to_light_when_streamlit_has_no_theme(monkeypatch):
    import streamlit as st

    from bfs2.ui.streamlit_app.pages import classification

    class _NoTheme:
        @property
        def theme(self):
            raise RuntimeError("no script run context")

    monkeypatch.setattr(st, "context", _NoTheme())
    assert classification._theme_type() == "light"

    class _Dark:
        class theme:  # noqa: N801
            type = "dark"

    monkeypatch.setattr(st, "context", _Dark())
    assert classification._theme_type() == "dark"
