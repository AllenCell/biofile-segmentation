"""WPS deferred-item UI removals (WPS-M-SEG1, WPS-M-PIPE2, WPS-cleanups) + WPS-H7 UI default.

These tests guard the widget removals on the Streamlit page modules:
- each edited page module imports without error,
- the removed widget keys no longer appear as widget bindings in the page source,
- canonical survivor keys are retained,
- the WPS-H7 ``track_min_length`` widget/request default is 1 (filter opt-in).
"""

import importlib
from pathlib import Path

import pytest

_PAGES_DIR = Path(__file__).resolve().parents[1] / "bfs2" / "ui" / "streamlit_app" / "pages"

# Removed widget keys per owned page module (WPS-M-SEG1, cleanups, WPS-M-PIPE2).
_REMOVED_BY_PAGE = {
    "segment": [
        "seg_roi_timeout",
        "seg_skip_roi_if_slow",
        "seg_roi_temporal_smoothing",
        "seg_roi_smoothing_window",
        "seg_write_async",
        "seg_io_max_workers",
        "seg_resize_method",
        "seg_use_gpu_filtering",
    ],
    "preprocessing": [
        "zatt_boost_only",
    ],
    "postprocessing": [
        "post_selected_channels",
    ],
    "pipeline": [
        "pipeline_postprocess_convert",
        "pipeline_postprocess_network_copy",
        "pipeline_postprocess_manifest",
        "batch_parallel_mode",
        "batch_max_workers",
        "batch_gpu_per_worker",
        "batch_on_error",
        "batch_max_retries",
        "batch_save_logs",
        "batch_output_structure",
        "batch_consolidate_features",
    ],
}

# Canonical survivors that must still be present as quoted keys in the page source.
_KEPT_BY_PAGE = {
    "segment": ["seg_merged_volume_threshold", "seg_roi_min_size", "seg_min_object_volume"],
    "preprocessing": ["zatt_boost_only_z", "zatt_boost_only_t"],
    "postprocessing": ["post_selected_channel_indices"],
}

_EDITED_PAGES = ["segment", "preprocessing", "postprocessing", "pipeline", "track"]


def _page_source(page: str) -> str:
    return (_PAGES_DIR / f"{page}.py").read_text(encoding="utf-8")


@pytest.mark.unit
@pytest.mark.parametrize("page", _EDITED_PAGES)
def test_edited_page_imports(page):
    """Each edited page module imports without error."""
    mod = importlib.import_module(f"bfs2.ui.streamlit_app.pages.{page}")
    assert mod is not None


@pytest.mark.unit
@pytest.mark.parametrize("page", sorted(_REMOVED_BY_PAGE))
def test_removed_widget_keys_absent_from_page_source(page):
    """Removed widget keys no longer appear as quoted bindings in the page source."""
    src = _page_source(page)
    present = [key for key in _REMOVED_BY_PAGE[page] if f'"{key}"' in src]
    assert not present, f"{page}.py still references removed keys: {present}"


@pytest.mark.unit
@pytest.mark.parametrize("page", sorted(_KEPT_BY_PAGE))
def test_canonical_keys_retained_in_page_source(page):
    """Canonical survivor keys are still present in the page source."""
    src = _page_source(page)
    missing = [key for key in _KEPT_BY_PAGE[page] if f'"{key}"' not in src]
    assert not missing, f"{page}.py dropped canonical keys: {missing}"


@pytest.mark.unit
def test_render_batch_tab_removed():
    """The entire Batch Processing tab function is gone (WPS-M-PIPE2 Group B)."""
    pipeline = importlib.import_module("bfs2.ui.streamlit_app.pages.pipeline")
    assert not hasattr(pipeline, "render_batch_tab")
    assert "render_batch_tab" not in _page_source("pipeline")


@pytest.mark.unit
def test_zatt_boost_only_not_in_widget_key_list():
    """Bare ``zatt_boost_only`` removed from the widget key list; _z/_t survive."""
    from bfs2.ui.streamlit_app.pages.preprocessing import _PREPROCESSING_PARAM_WIDGET_KEYS

    assert "zatt_boost_only" not in _PREPROCESSING_PARAM_WIDGET_KEYS
    assert "zatt_boost_only_z" in _PREPROCESSING_PARAM_WIDGET_KEYS
    assert "zatt_boost_only_t" in _PREPROCESSING_PARAM_WIDGET_KEYS


@pytest.mark.unit
def test_track_min_length_ui_default_is_one():
    """WPS-H7: the track_min_length widget + request fallback default to 1 (opt-in filter)."""
    import re

    src = _page_source("track")
    # Widget default: the number_input for "track_min_length" must use default=1.
    widget_match = re.search(r'"track_min_length",\s*default=(\d+)', src)
    assert widget_match is not None, "track_min_length number_input not found"
    assert widget_match.group(1) == "1", "track_min_length widget default must be 1"
    # TrackingRequest fallback default: the page builds its request through the adapter.
    adapter_src = (_PAGES_DIR.parents[2] / "adapters" / "params_adapter.py").read_text(encoding="utf-8")
    assert '_get_int_param(params, "track_min_length", 1)' in adapter_src
    # No remaining default-3 literal for track_min_length anywhere in the page.
    assert 'get_param(params, "track_min_length", 3)' not in src
    assert not re.search(r'"track_min_length",\s*default=3\b', src)
