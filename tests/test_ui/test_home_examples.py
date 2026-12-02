"""Home actions and guide browsing must leave scientific settings untouched."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

from bfs2 import __version__
from bfs2.ui.streamlit_app.examples import DOCS_BASE_URL, WORKFLOW_GUIDES

pytestmark = pytest.mark.integration

HOME_APP = """
from unittest.mock import patch
import streamlit as st
from bfs2.ui.streamlit_app.app import render_home_page
with patch("bfs2.ui.streamlit_app.app.get_params", return_value=st.session_state["params"]):
    render_home_page()
"""


@pytest.fixture
def home(tmp_path):
    at = AppTest.from_string(HOME_APP)
    at.session_state["project_root"] = str(tmp_path)
    at.session_state["params"] = {"raw": "sample.nd2", "voxel_xy_um": "0.1625", "debug_mode": "False"}
    at.session_state["stages_completed"] = ["load_data", "preprocessing"]
    return at.run()


def test_home_shows_real_project_and_stage_status(home):
    assert not home.exception
    metrics = {metric.label: metric.value for metric in home.metric}
    assert metrics == {"Input file": "sample.nd2", "Stages marked complete": "2/8"}
    assert any(home.session_state["project_root"] == caption.value for caption in home.caption)


@pytest.mark.parametrize(
    ("key", "page"),
    [
        ("home_load_data", "load_data"),
        ("home_pipeline", "pipeline"),
        ("home_examples", "examples"),
        ("home_visualize", "visualization"),
    ],
)
def test_home_actions_only_navigate(home, key, page):
    params = home.session_state["params"].copy()
    project = home.session_state["project_root"]
    home.button(key=key).click().run()
    assert not home.exception
    assert home.session_state["current_page"] == page
    assert home.session_state["project_root"] == project
    assert home.session_state["params"] == params
    assert home.session_state["stages_completed"] == ["load_data", "preprocessing"]


def test_home_uses_filelist_status_in_csv_mode(home):
    home.session_state["params"]["input_mode"] = "CSV File of Paths"
    home.session_state["filelist_df"] = pd.DataFrame({"path": ["first.nd2", "second.nd2"]})
    home.run()
    assert not home.exception
    assert home.metric[0].label == "Filelist rows"
    assert home.metric[0].value == "2"


def test_home_handles_empty_inputs(home):
    home.session_state["params"] = {}
    home.run()
    assert not home.exception
    assert home.metric[0].value == "Not loaded"
    home.session_state["params"]["input_mode"] = "CSV File of Paths"
    home.run()
    assert not home.exception
    assert home.metric[0].value == "0"


def test_guide_catalog_covers_readme_and_has_public_versioned_sources():
    root = Path(__file__).resolve().parents[2]
    readme = (root / "README.md").read_text(encoding="utf-8")
    readme_slugs = set(re.findall(r"docs/workflows/training/([\w-]+)\.md", readme)) - {"index"}
    assert {guide.slug for guide in WORKFLOW_GUIDES} == readme_slugs
    assert len(WORKFLOW_GUIDES) == len(readme_slugs)
    assert DOCS_BASE_URL == f"https://allencell.github.io/biofile-segmentation/{__version__}"
    for guide in WORKFLOW_GUIDES:
        assert (root / "docs/workflows/training" / f"{guide.slug}.html").is_file()


@pytest.mark.parametrize(
    "audience",
    ["Explore all workflows", "Run pretrained models", "Train or fine-tune a model", "Reproduce a pipeline"],
)
def test_examples_filters_without_changing_the_project(tmp_path, audience):
    at = AppTest.from_string("from bfs2.ui.streamlit_app.examples import render_examples_page\nrender_examples_page()")
    params = {"voxel_xy_um": "0.1625", "seg_model_nuc": "custom-checkpoint"}
    at.session_state["params"] = params.copy()
    at.session_state["project_root"] = str(tmp_path)
    at.run()
    at.selectbox(key="examples_audience").select(audience).run()
    assert not at.exception
    expected = [
        guide.title for guide in WORKFLOW_GUIDES if audience == "Explore all workflows" or guide.audience == audience
    ]
    assert [heading.value for heading in at.subheader] == expected
    # The page must still carry its caveat -- now that the packs exist, the honest
    # one is that they are synthetic, not that no bundle exists.
    assert "synthetic" in at.info[0].value
    assert not at.button, "guide browsing must not expose unvalidated processing launches"
    assert at.session_state["params"] == params
    assert at.session_state["project_root"] == str(tmp_path)


def test_examples_dispatches_through_the_real_page_router():
    at = AppTest.from_string(
        "import streamlit as st\n"
        "from bfs2.ui.streamlit_app.app import render_current_page\n"
        "st.session_state['current_page'] = 'examples'\n"
        "render_current_page()"
    ).run(timeout=30)
    assert not at.exception
    assert at.title[0].value == "Learn & Examples"


def test_home_without_project_offers_setup_instead_of_a_resume(home):
    home.session_state["project_root"] = ""
    home.run()
    assert not home.exception
    assert home.subheader[0].value == "Choose a project to begin"
    assert home.button(key="home_pipeline").disabled


def test_debug_controls_remain_available_but_collapsed(home):
    home.session_state["params"]["debug_mode"] = "True"
    home.run()
    assert not home.exception
    # AppTest lists an expander that carries an icon under ``status``, not ``expander``.
    debug = next(block for block in (*home.expander, *home.status) if block.label == "Debug: Auto-Reload Settings")
    assert not debug.proto.expanded
    assert home.button(key="load_debug_params")


def test_page_configuration_accepts_the_app_icon():
    at = AppTest.from_string("from bfs2.ui.streamlit_app.app import configure_page\nconfigure_page()").run()
    assert not at.exception


def test_examples_recovers_an_obsolete_audience_selection():
    at = AppTest.from_string("from bfs2.ui.streamlit_app.examples import render_examples_page\nrender_examples_page()")
    at.session_state["examples_audience"] = "retired-audience"
    at.run()
    assert not at.exception
    assert at.selectbox(key="examples_audience").value == "Explore all workflows"
    assert len(at.subheader) == len(WORKFLOW_GUIDES)


@pytest.mark.parametrize(
    ("project_root", "expected"),
    [
        ("/data/experiment_001", "experiment_001"),
        # A filesystem root has an empty .name, so the heading read
        # "Current project:" with no identity at all.
        ("/", "/"),
    ],
)
def test_home_heading_always_identifies_the_project(project_root, expected):
    at = AppTest.from_string(HOME_APP)
    at.session_state["project_root"] = project_root
    at.session_state["params"] = {"raw": "sample.nd2", "debug_mode": "False"}
    at.session_state["stages_completed"] = []
    at.run()
    assert not at.exception
    headings = [sub.value for sub in at.subheader]
    assert f"Current project: {expected}" in headings, headings


def test_examples_page_describes_the_example_packs_that_actually_exist():
    """The page said no example was a verified runnable bundle, which stopped being
    true when `bfs examples` shipped. Pin the copy to the CLI so it cannot drift back.
    """
    from bfs2.training.examples import EXAMPLE_RECIPES
    from bfs2.ui.streamlit_app.examples import WORKFLOW_GUIDES

    at = AppTest.from_string("from bfs2.ui.streamlit_app.examples import render_examples_page\nrender_examples_page()")
    at.run()
    assert not at.exception
    page = " ".join([el.value for el in at.info] + [el.value for el in at.caption] + [el.value for el in at.code])
    assert "bfs examples prepare bfs-examples" in page
    assert "bfs examples dry-run bfs-examples" in page
    assert "no example is marked as a verified runnable bundle" not in page

    # Honest about what the packs are: synthetic, and not an accuracy claim.
    assert "synthetic" in page
    assert "neural segmentation" in page

    # Every card names a recipe the CLI can actually prepare.
    assert {guide.slug for guide in WORKFLOW_GUIDES} == set(EXAMPLE_RECIPES)
    for guide in WORKFLOW_GUIDES:
        assert f"--recipe {guide.slug}" in page
