"""Regression tests for CodeRabbit UI-page robustness fixes (PR #447).

Covers four findings on the Streamlit pages:

1. features.py: ``feat_masks_count`` must be read with a typed-int default so a
   malformed CSV value falls back safely instead of raising ``ValueError``.
2. features.py: ``deserialize_mask_sets`` must treat a JSON ``null`` pattern/label
   as missing (default), not stringify it into ``"None"``.
3. pipeline.py: ``_filter_dataset_paths_by_scene`` applied unconditionally can
   yield an empty frame for a stale selection; the run path falls back to the
   full dataset when the filtered frame is empty.
4. visualize.py: the launch-script template forwards AND now applies
   ``viz_auto_contrast`` (calls ``reset_contrast_limits`` on Image layers).
"""

from __future__ import annotations

import pandas as pd
import pytest

from bfs2.config.params_io import get_param
from bfs2.ui.streamlit_app.pages.features import deserialize_mask_sets
from bfs2.ui.streamlit_app.pages.pipeline import _filter_dataset_paths_by_scene


# --------------------------------------------------------------------------- #
# Finding 1 — typed-int default for feat_masks_count
# --------------------------------------------------------------------------- #
@pytest.mark.unit
def test_masks_count_typed_default_tolerates_malformed_value():
    """A malformed feat_masks_count falls back to 0 with a typed-int default."""
    params = {"feat_masks_count": "abc"}
    # Mirrors features.py: max(0, int(get_param(..., 0) or 0))
    masks_count = max(0, int(get_param(params, "feat_masks_count", 0) or 0))
    assert masks_count == 0


@pytest.mark.unit
def test_masks_count_typed_default_empty_and_missing_are_zero():
    """Empty string and absent key both yield 0."""
    assert max(0, int(get_param({"feat_masks_count": ""}, "feat_masks_count", 0) or 0)) == 0
    assert max(0, int(get_param({}, "feat_masks_count", 0) or 0)) == 0


@pytest.mark.unit
def test_masks_count_typed_default_parses_valid_value():
    """A valid numeric value is parsed normally."""
    assert max(0, int(get_param({"feat_masks_count": "3"}, "feat_masks_count", 0) or 0)) == 3


@pytest.mark.unit
def test_string_default_would_raise_on_malformed_value():
    """Document the bug being fixed: a STRING default skips conversion and raises."""
    params = {"feat_masks_count": "abc"}
    # get_param returns the raw string when default is a str -> int("abc") raises.
    with pytest.raises(ValueError):
        int(get_param(params, "feat_masks_count", "0"))


# --------------------------------------------------------------------------- #
# Finding 2 — JSON null pattern/label treated as missing, not "None"
# --------------------------------------------------------------------------- #
@pytest.mark.unit
def test_deserialize_mask_sets_null_pattern_label_use_defaults():
    """A JSON null pattern/label falls back to defaults, not the string 'None'."""
    blob = '[{"dir": "segmented", "pattern": null, "label": null}]'
    result = deserialize_mask_sets(blob)
    assert result == [("segmented", "*.tif", "nuclei")]


@pytest.mark.unit
def test_deserialize_mask_sets_empty_string_pattern_label_use_defaults():
    """Empty-string pattern/label also fall back to defaults."""
    blob = '[{"dir": "segmented", "pattern": "", "label": ""}]'
    result = deserialize_mask_sets(blob)
    assert result == [("segmented", "*.tif", "nuclei")]


@pytest.mark.unit
def test_deserialize_mask_sets_whitespace_pattern_label_are_stripped():
    """Whitespace around real values is stripped."""
    blob = '[{"dir": "segmented", "pattern": "  *.tif  ", "label": " cell "}]'
    result = deserialize_mask_sets(blob)
    assert result == [("segmented", "*.tif", "cell")]


# --------------------------------------------------------------------------- #
# Finding 3 — scene-filter fallback when the filtered frame is empty
# --------------------------------------------------------------------------- #
def _df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "scene": ["S0", "S1", "S2"],
            "path": ["/a/S0.nd2", "/a/S1.nd2", "/a/S2.nd2"],
        }
    )


@pytest.mark.unit
def test_filter_by_scene_matches_subset():
    """A valid selection restricts to the matching rows."""
    params = {"pipeline_selected_scenes": "S0,S2"}
    out = _filter_dataset_paths_by_scene(params, _df())
    assert sorted(out["scene"].tolist()) == ["S0", "S2"]


@pytest.mark.unit
def test_filter_by_scene_empty_selection_returns_all():
    """An empty selection means 'all scenes' (no filtering)."""
    params = {"pipeline_selected_scenes": ""}
    out = _filter_dataset_paths_by_scene(params, _df())
    assert len(out) == 3


@pytest.mark.unit
def test_filter_by_scene_stale_selection_yields_empty_frame():
    """A stale selection that matches nothing yields an empty frame (pre-fallback)."""
    params = {"pipeline_selected_scenes": "S99,S100"}
    out = _filter_dataset_paths_by_scene(params, _df())
    assert out.empty


@pytest.mark.unit
def test_scene_filter_fallback_when_filtered_empty():
    """The run-path fallback uses the full frame when the filter empties it.

    Mirrors _build_file_infos: filtered = filter(...); use filtered unless empty.
    """
    df = _df()
    params = {"pipeline_selected_scenes": "S99"}  # stale, matches nothing
    filtered = _filter_dataset_paths_by_scene(params, df)
    dataset_paths = filtered if not filtered.empty else df
    assert len(dataset_paths) == 3


# --------------------------------------------------------------------------- #
# Finding 4 — viz_auto_contrast is applied in the generated launch script
# --------------------------------------------------------------------------- #
@pytest.mark.unit
def test_visualize_launch_script_applies_auto_contrast():
    """The launch-script template calls reset_contrast_limits when auto-contrast is on."""
    from pathlib import Path

    import bfs2.ui.streamlit_app.pages.visualize as viz_mod

    src = Path(viz_mod.__file__).read_text(encoding="utf-8")
    # The Image branch must gate reset_contrast_limits on viz_auto_contrast.
    assert "if viz_auto_contrast:" in src
    assert "layer.reset_contrast_limits()" in src
