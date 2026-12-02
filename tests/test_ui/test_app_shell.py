"""The sidebar shell: one navigation table, every page reachable, Settings included."""

from __future__ import annotations

import ast
import inspect
import textwrap

import pytest

pytest.importorskip("streamlit")

from streamlit.testing.v1 import AppTest  # noqa: E402

from bfs2.ui.streamlit_app import app, stage_jobs  # noqa: E402
from tests.test_ui.conftest import expanders  # noqa: E402

pytestmark = pytest.mark.unit

SIDEBAR_APP = "from bfs2.ui.streamlit_app.app import render_sidebar\nrender_sidebar()"
NAV_ITEMS = [item for _group, items in app.NAV_GROUPS for item in items]


def _dispatch_keys() -> set[str]:
    """Page keys of the ``page_renderers`` dict, read from the source so no page module is imported."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(app.render_current_page)))
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "page_renderers" for t in node.targets):
            assert isinstance(node.value, ast.Dict)
            return {key.value for key in node.value.keys if isinstance(key, ast.Constant)}
    raise AssertionError("render_current_page no longer defines page_renderers")


def _sidebar(tmp_path, completed=()) -> AppTest:
    at = AppTest.from_string(SIDEBAR_APP, default_timeout=30)
    at.session_state["project_root"] = str(tmp_path)
    at.session_state["stages_completed"] = list(completed)
    at.run()
    assert not at.exception, at.exception
    return at


def test_nav_table_has_unique_labels_and_page_keys():
    assert NAV_ITEMS
    assert len({item.page_key for item in NAV_ITEMS}) == len(NAV_ITEMS)
    assert len({item.label for item in NAV_ITEMS}) == len(NAV_ITEMS)


def test_nav_table_and_dispatch_cover_the_same_pages():
    """A page with a renderer and no button (Settings was one) is unreachable; a button with no renderer is a dead link."""
    assert {item.page_key for item in NAV_ITEMS} == _dispatch_keys()


def test_nav_table_lists_settings():
    assert "settings" in {item.page_key for item in NAV_ITEMS}


def test_nav_labels_match_the_names_stage_jobs_shows_on_its_open_buttons():
    """The sidebar and the "Open <page>" job buttons must name a page the same way."""
    shared = [item for item in NAV_ITEMS if item.page_key in stage_jobs.PAGE_NAMES]
    assert len(shared) == len(stage_jobs.PAGE_NAMES)
    for item in shared:
        assert item.label == stage_jobs.PAGE_NAMES[item.page_key], item.page_key


def test_sidebar_draws_one_nav_button_per_table_row_with_a_nav_key(tmp_path):
    at = _sidebar(tmp_path)
    nav = {button.key: button for button in at.button if button.key.startswith("nav_")}
    assert set(nav) == {f"nav_{item.page_key}" for item in NAV_ITEMS}
    for item in NAV_ITEMS:
        assert nav[f"nav_{item.page_key}"].label == item.label
        assert nav[f"nav_{item.page_key}"].proto.icon == f":material/{item.icon}:"


def test_sidebar_marks_a_completed_stage_with_an_icon_not_a_text_suffix(tmp_path):
    at = _sidebar(tmp_path, completed=["load_data", "segmentation"])
    for key in ("nav_load_data", "nav_segmentation"):
        assert at.button(key=key).proto.icon == ":material/check_circle:"
        assert at.button(key=key).label in {"Load Data", "Segment"}
    assert at.button(key="nav_features").proto.icon == ":material/query_stats:"
    assert "[done]" not in inspect.getsource(app)


def test_settings_button_navigates_to_the_settings_page(tmp_path):
    at = _sidebar(tmp_path)
    at.button(key="nav_settings").click().run()
    assert not at.exception
    assert at.session_state["current_page"] == "settings"


def test_sidebar_reports_system_status_with_badges(tmp_path):
    at = _sidebar(tmp_path, completed=["load_data"])
    badges = [markdown.value for markdown in at.markdown if "-badge[" in markdown.value]
    assert any("1/9 stages" in badge for badge in badges)
    assert any("GPU" in badge for badge in badges)


def test_sidebar_keeps_the_project_widgets_under_their_original_keys(tmp_path):
    at = _sidebar(tmp_path)
    assert at.text_input(key="sidebar_project_root").value == str(tmp_path)
    keys = {button.key for button in at.button}
    assert {"browse_parent", "browse_select", "create_proj_btn", "load_csv_btn", "save_csv_btn"} <= keys


def test_sidebar_without_a_project_warns_with_a_material_icon_and_opens_the_project_controls():
    at = AppTest.from_string(SIDEBAR_APP, default_timeout=30)
    at.session_state["project_root"] = ""
    at.run()
    assert not at.exception, at.exception
    assert at.warning, "the no-project warning is gone"
    assert at.warning[0].icon == ":material/warning:"
    assert [block.label for block in expanders(at) if block.label == "Change project"]
    assert expanders(at)[0].proto.expanded


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("/data/run", "/data/run"),
        ("/very/long/path/to/experiments/plate_0042/run", ".../to/experiments/plate_0042/run"),
        ("C:\\Users\\lab\\Documents\\experiments\\plate_0042", "...\\experiments\\plate_0042"),
        ("x" * 50, "..." + "x" * 32),
    ],
)
def test_abbreviate_path_keeps_the_tail_at_a_folder_boundary(path, expected):
    assert app.abbreviate_path(path) == expected


def test_nav_button_icon_swaps_in_the_check_for_a_completed_stage():
    assert app.nav_button_icon("route", completed=False) == ":material/route:"
    assert app.nav_button_icon("route", completed=True) == ":material/check_circle:"


def test_settings_page_uses_the_shared_header_and_sections():
    at = AppTest.from_string(
        "from bfs2.ui.streamlit_app.app import render_settings_page\nrender_settings_page()", default_timeout=30
    ).run()
    assert not at.exception, at.exception
    assert [title.value for title in at.title] == ["Settings"]
    assert [header.value for header in at.header] == ["GPU Settings", "Logging", "Output"]
    assert not at.subheader


def test_home_sections_are_h2_headings_and_the_featured_card_title_is_not_markdown():
    at = AppTest.from_string(
        "from unittest.mock import patch\n"
        "import streamlit as st\n"
        "from bfs2.ui.streamlit_app.app import render_home_page\n"
        "with patch('bfs2.ui.streamlit_app.app.get_params', return_value={'debug_mode': 'False'}):\n"
        "    render_home_page()\n",
        default_timeout=30,
    )
    at.session_state["project_root"] = "/data/experiment"
    at.run()
    assert not at.exception, at.exception
    assert [title.value for title in at.title] == ["Home"]
    assert [header.value for header in at.header][-2:] == ["What would you like to do?", "Featured workflow"]
    assert "Measure 3D spheroid wall thickness" in [subheader.value for subheader in at.subheader]
    assert not [m for m in at.markdown if m.value.lstrip().startswith("#")]


def test_sidebar_parameter_actions_live_in_one_open_expander(tmp_path):
    """Load / Save / Export / Import sit in one Parameters expander, open on arrival.

    It was collapsed to keep Settings on a 1080p screen, which hid the parameters import that most
    sessions start with; users asked for it open.
    """
    at = _sidebar(tmp_path)
    blocks = expanders(at.sidebar)
    labels = [block.label for block in blocks]
    assert "Parameters" in labels
    assert "Import parameters CSV" not in labels, "the import uploader sits inside the Parameters expander"
    assert not [c for c in at.sidebar.caption if c.value == "Parameters"], "no separate Parameters caption row"
    assert blocks[labels.index("Parameters")].proto.expanded


def test_sidebar_nav_buttons_are_compact():
    """13 nav buttons at the default 2.5rem overflowed a 1080 px sidebar; 2.125rem lets them all show."""
    from bfs2.ui.streamlit_app import ui_kit

    assert '[class*="st-key-nav_"] button { width: 100%;' in ui_kit._GLOBAL_CSS
    assert "min-height: 2.125rem" in ui_kit._GLOBAL_CSS


def test_shell_labels_carry_no_emoji():
    """Emoji in labels render differently per OS; icons come from ``:material/...:``."""
    for module in (app, inspect.getmodule(app.render_examples_page)):
        source = inspect.getsource(module)
        assert not [ch for ch in source if ord(ch) >= 0x1F000 or ch in "\u26a0\u2705\u274c\u2b06"], module.__name__
