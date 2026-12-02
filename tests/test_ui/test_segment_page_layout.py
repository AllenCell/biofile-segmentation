"""Segment page layout: tab order, tab-to-renderer wiring, run bar keys and heading helpers.

The tab reorder is the one structural change of the design refresh, so the wiring is pinned from
the source (which ``tabs[i]`` block calls which renderer) as well as from a real render.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import bfs2.ui.streamlit_app.pages.segment as segment_module

SOURCE = Path(segment_module.__file__).read_text(encoding="utf-8")
TREE = ast.parse(SOURCE)

EXPECTED_TABS = [
    ("Input & Model", "render_input_model_settings"),
    ("ROI Detection", "render_roi_settings"),
    ("Preprocessing", "render_preprocessing_settings"),
    ("Merged Detection", "render_merged_settings"),
    ("Filtering", "render_filtering_settings"),
    ("Structure Segmentation", "render_structure_segmentation_settings"),
    ("Performance", "render_performance_settings"),
]


def _page_function() -> ast.FunctionDef:
    return next(n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name == "render_segment_page")


def _tab_labels() -> list[str]:
    for node in ast.walk(_page_function()):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "tabs"
            and node.args
            and isinstance(node.args[0], ast.List)
        ):
            return [ast.literal_eval(elt) for elt in node.args[0].elts]
    raise AssertionError("render_segment_page no longer calls st.tabs([...]) with a literal list")


def _renderer_by_tab_index() -> dict[int, str]:
    wiring: dict[int, str] = {}
    for node in ast.walk(_page_function()):
        if not isinstance(node, ast.With):
            continue
        for item in node.items:
            ctx = item.context_expr
            if (
                isinstance(ctx, ast.Subscript)
                and isinstance(ctx.value, ast.Name)
                and ctx.value.id == "tabs"
                and isinstance(ctx.slice, ast.Constant)
            ):
                calls = [
                    c.func.id
                    for stmt in node.body
                    for c in ast.walk(stmt)
                    if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)
                ]
                assert len(calls) == 1, f"tabs[{ctx.slice.value}] should call exactly one renderer, got {calls}"
                wiring[ctx.slice.value] = calls[0]
    return wiring


def _all_tab_indexes() -> set[int]:
    return {
        node.slice.value
        for node in ast.walk(_page_function())
        if isinstance(node, ast.Subscript)
        and isinstance(node.value, ast.Name)
        and node.value.id == "tabs"
        and isinstance(node.slice, ast.Constant)
    }


@pytest.mark.unit
def test_segment_tab_labels_put_structure_segmentation_before_performance():
    assert _tab_labels() == [label for label, _ in EXPECTED_TABS]


@pytest.mark.unit
def test_segment_every_tab_index_renders_its_own_settings():
    labels = _tab_labels()
    wiring = _renderer_by_tab_index()

    assert sorted(wiring) == list(range(len(labels)))
    assert [(labels[i], wiring[i]) for i in range(len(labels))] == EXPECTED_TABS
    assert _all_tab_indexes() == set(range(len(EXPECTED_TABS)))


def _structure_run_button_keys() -> set[str]:
    return {
        ast.literal_eval(kw.value)
        for node in ast.walk(TREE)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "button"
        and node.args
        and isinstance(node.args[0], ast.Constant)
        and node.args[0].value == "Run Structure Segmentation"
        for kw in node.keywords
        if kw.arg == "key"
    }


def _run_bar_call() -> ast.Call:
    calls = [
        n
        for n in ast.walk(_page_function())
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "run_bar"
    ]
    assert len(calls) == 1, "render_segment_page must render its Save / Run / Stop row through run_bar"
    return calls[0]


@pytest.mark.unit
def test_segment_run_bar_keeps_the_previous_button_keys_and_labels():
    call = _run_bar_call()
    kwargs = {kw.arg: ast.literal_eval(kw.value) for kw in call.keywords}

    assert ast.literal_eval(call.args[0]) == "run_seg"
    assert kwargs["save_key"] == "save_params_seg"
    assert kwargs["stop_key"] == "stop_seg"
    assert kwargs["run_label"] == "Save & Run Segmentation"
    assert kwargs["save_label"] == "Save Parameters"
    assert kwargs["stop_label"] == "Stop Processing"
    assert _structure_run_button_keys() == {"run_structure_seg"}


@pytest.mark.unit
def test_segment_debug_and_skip_checkboxes_sit_inside_the_advanced_expander():
    page = _page_function()
    inside: set[str] = set()
    for node in ast.walk(page):
        if isinstance(node, ast.With) and any(
            isinstance(i.context_expr, ast.Call)
            and isinstance(i.context_expr.func, ast.Name)
            and i.context_expr.func.id == "advanced_expander"
            for i in node.items
        ):
            for c in ast.walk(node):
                if isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute) and c.func.attr == "checkbox":
                    inside.add(ast.literal_eval(c.args[1]))
    assert inside == {"seg_debug_mode", "seg_skip_if_exists"}


@pytest.mark.unit
def test_segment_page_has_no_markdown_headings_subheaders_or_emoji():
    assert not re.search(r'st\.markdown\(f?"(#|\*\*)', SOURCE)
    assert "st.subheader(" not in SOURCE
    assert not re.search("[☀-➿\U0001f000-\U0001faff]", SOURCE)


def _segment_app():
    from bfs2.ui.streamlit_app.pages import segment

    segment.render_segment_page()


@pytest.mark.unit
def test_segment_page_renders_tabs_in_new_order_with_run_bar_keys(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    at = AppTest.from_function(_segment_app, default_timeout=120)
    at.run()

    assert not at.exception, at.exception
    assert [t.label for t in at.tabs] == [label for label, _ in EXPECTED_TABS]
    assert [t.value for t in at.title] == ["Segment"]
    buttons = {b.key: b for b in at.button}
    assert buttons["run_seg"].proto.type == "primary"
    assert buttons["save_params_seg"].proto.type != "primary"
    assert buttons["stop_seg"].proto.type != "primary"
    assert {"seg_debug_mode", "seg_skip_if_exists"} <= {c.key for c in at.checkbox}
