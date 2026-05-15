"""Guards for the pipeline-batch stage mapping ordering.

The Plugins stage was promoted out of postprocessing into its own first-class
stage that runs RIGHT BEFORE postprocess, so the postprocess discovery pass
(``discover_plugin_outputs`` -> OME-Zarr + project manifest) sees plugin
outputs in the same batch run.

These tests pin the expected ordering and defaults so a future edit to the
Streamlit pipeline page can't silently re-bury plugins or drop them between
features and postprocess again.
"""

from __future__ import annotations

import pytest


@pytest.mark.unit
def test_pipeline_stage_mapping_includes_plugins_between_track_and_postprocess():
    from bfs2.ui.streamlit_app.pages.pipeline import PIPELINE_STAGE_MAPPING

    cli_stages = [cli for _, _, cli in PIPELINE_STAGE_MAPPING]
    assert "plugins" in cli_stages, f"plugins missing from mapping: {cli_stages}"
    assert "postprocess" in cli_stages
    assert cli_stages.index("plugins") == cli_stages.index("postprocess") - 1
    assert cli_stages.index("plugins") == cli_stages.index("track") + 1


@pytest.mark.unit
def test_plugins_checkbox_defaults_off():
    from bfs2.ui.streamlit_app.pages.pipeline import PIPELINE_STAGE_MAPPING

    plugins_entry = next(e for e in PIPELINE_STAGE_MAPPING if e[2] == "plugins")
    assert plugins_entry == ("pipeline_run_plugins", False, "plugins")


@pytest.mark.unit
def test_plugins_falls_back_to_batch_pipeline_runner():
    """Plugins has no dedicated per-step action page, so the pipeline runner
    must dispatch it through ``_FALLBACK_ONLY_STAGES`` (i.e. through
    ``BFS2CLI._run_batch_pipeline``)."""
    from bfs2.ui.streamlit_app.pages.pipeline import _FALLBACK_ONLY_STAGES

    assert "plugins" in _FALLBACK_ONLY_STAGES


@pytest.mark.unit
def test_plugins_state_name_registered():
    from bfs2.ui.streamlit_app.pages.pipeline import _STAGE_STATE_NAMES

    assert _STAGE_STATE_NAMES["plugins"] == "plugins"
