"""The Postprocessing page's Overwrite checkbox must reach `convert_folder`.

`_run_zarr_conversion` hardcoded `overwrite=False` and had no `overwrite` parameter,
so neither the standalone "Convert to OME-Zarr" button nor "Run All Postprocessing"
could honour `post_overwrite` — even though the page writes that key and the headless
path (`bfs2/cli.py`) reads it correctly.

Asserted over the AST rather than the rendered source: the page function is a long
Streamlit body that can't be invoked headlessly, but the call graph is exactly what
regressed, so that is what these pin.
"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

import pytest


def _page_module_ast() -> ast.Module:
    import bfs2.ui.streamlit_app.pages.postprocessing as post_mod

    return ast.parse(Path(inspect.getfile(post_mod)).read_text(encoding="utf-8"))


def _calls_named(tree: ast.AST, func_name: str) -> list[ast.Call]:
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and getattr(node.func, "id", getattr(node.func, "attr", None)) == func_name
    ]


def _keyword(call: ast.Call, name: str) -> ast.expr | None:
    for kw in call.keywords:
        if kw.arg == name:
            return kw.value
    return None


@pytest.mark.unit
def test_run_zarr_conversion_accepts_an_overwrite_argument():
    tree = _page_module_ast()
    func = next(
        node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "_run_zarr_conversion"
    )
    names = [a.arg for a in func.args.kwonlyargs] + [a.arg for a in func.args.args]
    assert "overwrite" in names


@pytest.mark.unit
def test_convert_folder_is_handed_the_callers_overwrite_flag():
    """A hardcoded constant here is exactly the bug: the flag must be the parameter."""
    tree = _page_module_ast()
    func = next(
        node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "_run_zarr_conversion"
    )
    calls = _calls_named(func, "convert_folder")
    assert calls, "_run_zarr_conversion must call convert_folder"
    for call in calls:
        value = _keyword(call, "overwrite")
        assert isinstance(value, ast.Name) and value.id == "overwrite", (
            "convert_folder(overwrite=...) must forward the parameter, not a literal"
        )


@pytest.mark.unit
def test_every_page_call_site_forwards_post_overwrite():
    tree = _page_module_ast()
    calls = _calls_named(tree, "_run_zarr_conversion")
    assert len(calls) >= 2, "expected the standalone convert button and Run All"
    # Assert the whole expression, not just that the key name appears somewhere in it:
    # `not sm.get("post_overwrite")` would satisfy a substring check and invert the
    # checkbox.
    expected = "bool(sm.get('post_overwrite', False))"
    for call in calls:
        value = _keyword(call, "overwrite")
        assert value is not None, "each call site must pass overwrite"
        assert ast.unparse(value) == expected


def _run_zarr_conversion_ast() -> ast.FunctionDef:
    return next(
        node
        for node in ast.walk(_page_module_ast())
        if isinstance(node, ast.FunctionDef) and node.name == "_run_zarr_conversion"
    )


def _st_calls(nodes, attr: str) -> list[ast.Call]:
    """`st.<attr>(...)` and `<obj>.<attr>(...)` calls anywhere under *nodes*."""
    return [
        node
        for parent in nodes
        for node in ast.walk(parent)
        if isinstance(node, ast.Call) and getattr(node.func, "attr", None) == attr
    ]


@pytest.mark.unit
def test_run_zarr_conversion_branches_the_folder_badge_on_the_returned_status():
    """A folder whose conversion reported failures must not be shown as complete.

    ``convert_folder`` reports per-position/per-file failures in its summary and
    does not raise, so the page's ``except`` never fired and every folder got the
    green ``state="complete"`` badge. Only ``result["success"]`` was read, which is
    a count, not an outcome.

    Asserted structurally rather than by string presence: the point is that the
    error branch hangs off the status test, not that the words appear somewhere in
    a 230-line function.
    """
    func = _run_zarr_conversion_ast()
    status_ifs = [
        node for node in ast.walk(func) if isinstance(node, ast.If) and "result.get('status')" in ast.unparse(node.test)
    ]
    assert status_ifs, "the conversion summary's status must be tested, not just its counts"

    branch = status_ifs[0]
    assert _st_calls(branch.body, "error"), "the failure branch must reach the user, not just a local variable"
    states = {
        ast.unparse(kw.value) for call in _st_calls(branch.body, "update") for kw in call.keywords if kw.arg == "state"
    }
    assert states == {"'error'"}, f"the failed folder's badge must be the error state, got {states}"

    ok_states = {
        ast.unparse(kw.value)
        for call in _st_calls(branch.orelse, "update")
        for kw in call.keywords
        if kw.arg == "state"
    }
    assert ok_states == {"'complete'"}, f"the clean branch must still report complete, got {ok_states}"


@pytest.mark.unit
def test_run_zarr_conversion_final_success_banner_is_conditional():
    """The closing banner must not claim success when a folder failed."""
    func = _run_zarr_conversion_ast()
    banner_ifs = [
        node
        for node in ast.walk(func)
        if isinstance(node, ast.If) and ast.unparse(node.test) == "failed_folders" and _st_calls(node.orelse, "success")
    ]
    assert banner_ifs, "st.success must sit in the else of a `if failed_folders:` branch"
    assert _st_calls(banner_ifs[0].body, "error"), "the failure side of the banner must be an st.error"
