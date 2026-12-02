"""Heading hierarchy across the pages: the H1 is the sidebar label, and nested headings sit a level below."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

APP_DIR = Path(__file__).resolve().parents[2] / "bfs2" / "ui" / "streamlit_app"
SOURCES = [APP_DIR / "app.py", APP_DIR / "examples.py", *sorted((APP_DIR / "pages").glob("*.py"))]


def _trees() -> dict[Path, ast.Module]:
    return {path: ast.parse(path.read_text(encoding="utf-8")) for path in SOURCES}


def _functions(trees: dict[Path, ast.Module]) -> dict[str, ast.FunctionDef]:
    return {
        node.name: node
        for tree in trees.values()
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name.startswith("render_")
    }


def _nav_labels() -> dict[str, str]:
    from bfs2.ui.streamlit_app.app import NAV_GROUPS

    return {page.page_key: page.label for _, pages in NAV_GROUPS for page in pages}


def _renderer_names(trees: dict[Path, ast.Module]) -> dict[str, str]:
    """Page key -> renderer function name, read from the dispatcher's ``page_renderers`` dict."""
    dispatcher = _functions(trees)["render_current_page"]
    for node in ast.walk(dispatcher):
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "page_renderers" for t in node.targets):
            assert isinstance(node.value, ast.Dict)
            return {
                k.value: v.id
                for k, v in zip(node.value.keys, node.value.values, strict=True)
                if isinstance(k, ast.Constant) and isinstance(v, ast.Name)
            }
    raise AssertionError("render_current_page no longer defines page_renderers")


def _h1(function: ast.FunctionDef) -> str | None:
    for node in ast.walk(function):
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "page_header":
            first = node.args[0] if node.args else next(k.value for k in node.keywords if k.arg == "title")
            assert isinstance(first, ast.Constant), (
                "a page title must be a literal so it can be checked against the sidebar"
            )
            return first.value
    return None


@pytest.mark.unit
def test_every_page_h1_equals_its_sidebar_label():
    trees = _trees()
    functions = _functions(trees)
    renderers = _renderer_names(trees)
    labels = _nav_labels()
    assert set(labels) == set(renderers), "every sidebar page needs a renderer and vice versa"
    mismatched = {
        key: (labels[key], _h1(functions[renderers[key]]))
        for key in labels
        if _h1(functions[renderers[key]]) != labels[key]
    }
    assert not mismatched, f"sidebar label vs page H1: {mismatched}"


@pytest.mark.unit
def test_the_h1_check_would_catch_a_renamed_page():
    tree = ast.parse('def render_x():\n    page_header("Segmentation")\n')
    assert _h1(tree.body[0]) == "Segmentation" != "Segment"


def _calls_by_title(path: Path, helper: str) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return {
        node.args[0].value
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and getattr(node.func, "id", "") == helper
        and node.args
        and isinstance(node.args[0], ast.Constant)
    }


#: (page, headings that sit under another heading on the page and must not share its H2 size)
NESTED = [
    (
        "features.py",
        {"Intensity Measurements", "Size & Shape Measurements", "Texture Measurements", "Texture Parameters"},
    ),
    ("track.py", {"From Mask Analysis (Static)", "Mitosis-precision gates", "Suggested Parameter Changes"}),
    ("classification.py", {"Data Sources", "Annotation Settings", "Confusion Matrix", "Export Model", "Import Model"}),
    ("segment.py", {"Nuclei Cellpose Parameters", "Cell Cellpose Parameters", "Disconnected Fragment Fixing"}),
    ("visualize.py", {"Max Projection Options", "Edit Classes", "Data Sources"}),
    ("postprocessing.py", {"Available TIFF Folders", "Conversion Parameters", "Artifact Packaging"}),
    ("pipeline.py", {"Filter by Scene", "Configuration Summary", "Recent Logs"}),
    ("plugins.py", {"Parameters"}),
    ("preprocessing.py", {"Continue from Existing Data", "Constant Rescaling Parameters"}),
]


@pytest.mark.unit
@pytest.mark.parametrize(("page", "titles"), NESTED, ids=[n[0] for n in NESTED])
def test_nested_headings_use_subsection_not_section(page, titles):
    path = APP_DIR / "pages" / page
    assert titles <= _calls_by_title(path, "subsection"), titles - _calls_by_title(path, "subsection")
    assert not titles & _calls_by_title(path, "section")


@pytest.mark.unit
def test_pages_do_not_hand_roll_h3_headings_around_the_helper():
    """``st.subheader(..., anchor=False)`` is what ``subsection`` wraps; pages must call the helper."""
    offenders = []
    for path in (APP_DIR / "pages").glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if (
                isinstance(node, ast.Call)
                and ast.unparse(node.func) == "st.subheader"
                and any(k.arg == "anchor" for k in node.keywords)
            ):
                offenders.append(f"{path.name}:{node.lineno}")
    assert not offenders, offenders
