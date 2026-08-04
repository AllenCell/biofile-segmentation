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
