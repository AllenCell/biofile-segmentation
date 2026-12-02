"""Visualize / Postprocess / Pipeline / Plugins follow the shared page design (ui_kit)."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

PAGES = Path(__file__).resolve().parents[2] / "bfs2" / "ui" / "streamlit_app" / "pages"

#: (module, render function, the H1 the sidebar label promises)
PAGE_TITLES = [
    ("visualize", "render_visualize_page", "Visualize"),
    ("postprocessing", "render_postprocessing_page", "Postprocess"),
    ("pipeline", "render_pipeline_page", "Pipeline"),
    ("plugins", "render_plugins_page", "Plugins"),
]


def _tree(module: str) -> ast.Module:
    return ast.parse((PAGES / f"{module}.py").read_text(encoding="utf-8"))


def _function(module: str, name: str) -> ast.FunctionDef:
    return next(n for n in ast.walk(_tree(module)) if isinstance(n, ast.FunctionDef) and n.name == name)


def _call_name(node: ast.Call) -> str:
    func = node.func
    if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
        return f"{func.value.id}.{func.attr}"
    return func.id if isinstance(func, ast.Name) else ""


def _calls(node: ast.AST, name: str) -> list[ast.Call]:
    return [n for n in ast.walk(node) if isinstance(n, ast.Call) and _call_name(n) == name]


def _string(node: ast.expr) -> str | None:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


@pytest.mark.unit
@pytest.mark.parametrize(("module", "render", "title"), PAGE_TITLES)
def test_page_opens_with_a_page_header_named_like_its_sidebar_label(module, render, title):
    """Test that the first thing each page draws is its one H1, titled as the sidebar labels it."""
    body = _function(module, render).body
    statements = [s for s in body if not isinstance(s, (ast.Import, ast.ImportFrom))]
    statements = [s for s in statements if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))]
    first = statements[0]
    assert isinstance(first, ast.Expr) and isinstance(first.value, ast.Call), ast.dump(first)[:120]
    assert _call_name(first.value) == "page_header"
    assert _string(first.value.args[0]) == title


@pytest.mark.unit
@pytest.mark.parametrize(("module", "_render", "_title"), PAGE_TITLES)
def test_page_draws_headings_only_through_ui_kit(module, _render, _title):
    """Test that no st.title/header/subheader and no markdown ###/#### heading is left on the page."""
    tree = _tree(module)
    direct = [c for name in ("st.title", "st.header", "st.subheader") for c in _calls(tree, name)]
    assert not direct, [f"line {c.lineno}" for c in direct]
    markdown_headings = [
        c.lineno
        for c in _calls(tree, "st.markdown")
        if c.args and (text := _string(c.args[0])) is not None and text.lstrip().startswith("#")
    ]
    assert not markdown_headings, markdown_headings


@pytest.mark.unit
def test_visualize_images_and_plots_sit_under_media_frame():
    """Test that every st.image / st.pyplot on the Visualize page is drawn inside a media_frame."""
    tree = _tree("visualize")
    inside: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.With) and any(
            isinstance(item.context_expr, ast.Call) and _call_name(item.context_expr) == "media_frame"
            for item in node.items
        ):
            inside.update(id(c) for stmt in node.body for c in ast.walk(stmt) if isinstance(c, ast.Call))
    media = _calls(tree, "st.image") + _calls(tree, "st.pyplot")
    assert len(media) == 2, "the quick preview image and the figure are the page's only media"
    assert all(id(c) in inside for c in media), [f"line {c.lineno}" for c in media if id(c) not in inside]
    frame_keys = sorted(_string(c.args[0]) for c in _calls(tree, "media_frame"))
    assert frame_keys == ["viz_figure", "viz_preview"], "each frame needs its own key"


def _run_bars(module: str) -> list[dict[str, str | None]]:
    bars = []
    for call in _calls(_tree(module), "run_bar"):
        keys: dict[str, str | None] = {"run_key": _string(call.args[0])}
        for kw in call.keywords:
            if kw.arg in ("save_key", "stop_key"):
                keys[kw.arg] = _string(kw.value)
        bars.append(keys)
    return sorted(bars, key=lambda b: b["run_key"] or "")


@pytest.mark.unit
def test_plugins_run_bar_keeps_the_existing_button_keys():
    """Test that the Save / Run / Stop trio on Plugins keeps the keys the buttons already had."""
    assert _run_bars("plugins") == [
        {"run_key": "run_plugin_btn", "save_key": "save_plugin_btn", "stop_key": "stop_plugin_btn"}
    ]


@pytest.mark.unit
def test_postprocessing_run_bars_keep_the_existing_button_keys():
    """Test that Convert/Stop and Save/Run All on Postprocess keep their old keys."""
    assert _run_bars("postprocessing") == [
        {"run_key": "btn_convert_zarr", "stop_key": "btn_stop_convert_zarr"},
        {"run_key": "btn_run_all_postproc", "save_key": "save_params_postproc"},
    ]


@pytest.mark.unit
@pytest.mark.parametrize(("module", "_render", "_title"), PAGE_TITLES)
def test_page_labels_carry_no_emoji_or_symbol_glyphs(module, _render, _title):
    """Test that button labels are plain text; icons come from Material icons."""
    tree = _tree(module)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and _call_name(node) in ("st.button", "run_bar") and node.args:
            label = _string(node.args[0])
            if label is not None:
                assert label.isascii(), f"line {node.lineno}: {label!r}"


@pytest.mark.unit
def test_dark_screen_copy_recolours_the_copy_and_leaves_the_export_untouched(tmp_path):
    """Test that the on-screen figure is themed while the file saved from the original is unchanged."""
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from bfs2.ui.streamlit_app.pages import visualize

    fig, ax = plt.subplots(figsize=(3, 2), dpi=60)
    ax.plot([0, 1, 2], [1, 3, 2], label="counts")
    ax.legend()
    ax.text(0.5, 0.5, "no data")
    ax.set_title("Title")
    before = tmp_path / "before.png"
    after = tmp_path / "after.png"
    fig.savefig(before, dpi=60, bbox_inches="tight")

    screen = visualize._dark_screen_copy(fig)
    fig.savefig(after, dpi=60, bbox_inches="tight")

    assert before.read_bytes() == after.read_bytes()
    assert screen is not fig
    assert screen.get_facecolor() != fig.get_facecolor()
    assert matplotlib.colors.to_hex(screen.axes[0].title.get_color()) == visualize._DARK_FIGURE_TEXT.lower()
    assert matplotlib.colors.to_hex(fig.axes[0].title.get_color()) == "#000000"
    assert matplotlib.colors.to_hex(screen.axes[0].texts[0].get_color()) == visualize._DARK_FIGURE_TEXT.lower()
    assert matplotlib.colors.to_hex(fig.axes[0].texts[0].get_color()) == "#000000"
    plt.close("all")


@pytest.mark.unit
def test_preview_signature_changes_with_every_input_that_changes_the_slice():
    """Test that a stashed preview is only redrawn while its source, slice, channel, time and scale are unchanged."""
    from bfs2.ui.streamlit_app.pages import visualize

    base = visualize._preview_signature("/data/a", 3, 0, 1, False)
    assert base == visualize._preview_signature("/data/a", 3, 0, 1, False)
    for changed in [("/data/b", 3, 0, 1, False), ("/data/a", 4, 0, 1, False), ("/data/a", 3, 1, 1, False)] + [
        ("/data/a", 3, 0, 2, False),
        ("/data/a", 3, 0, 1, True),
    ]:
        assert visualize._preview_signature(*changed) != base


@pytest.mark.unit
def test_pipeline_step_and_stage_rows_centre_their_columns_vertically():
    """Test that a checkbox or status box sits level with its label instead of hanging below it."""
    rows = [
        c
        for c in _calls(_tree("pipeline"), "st.columns")
        if isinstance(c.args[0], ast.List) and len(c.args[0].elts) in (2, 3) and c.args[0].elts[0].value < 0.5
    ]
    assert len(rows) == 2
    for call in rows:
        assert {k.arg: k.value.value for k in call.keywords}.get("vertical_alignment") == "center"
