"""Unit tests for WPS Phase-3 (LOW / cleanup) default alignments.

WPS-L-DEFMISMATCH: the Streamlit widget default and the ``DEFAULT_PARAMS``
registry default disagreed for three keys. The registry (which the headless
CLI / adapters read) holds the canonical value; the widget default is now
aligned to it so the displayed default matches what the runner uses.

* ``track_global_window``    widget 5 -> 6  (registry "6", canonical)
* ``feature_output_format``  widget "csv" -> "parquet"  (registry/CLI "parquet")
* ``feat_split_tp``          widget True -> False  (registry "False", CLI False)

These tests assert (a) the registry default IS the canonical value, and
(b) the page-source widget default literal now equals that canonical value,
i.e. widget-default == registry-default for each key.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from bfs2.config._default_params import DEFAULT_PARAMS
from bfs2.config.params_io import get_param, load_params_csv, save_params_csv

_LOOKUP = {p["Parameter"]: p for p in DEFAULT_PARAMS}

_REPO_ROOT = Path(__file__).resolve().parents[2]
_TRACK_PAGE = _REPO_ROOT / "bfs2" / "ui" / "streamlit_app" / "pages" / "track.py"
_FEATURES_PAGE = _REPO_ROOT / "bfs2" / "ui" / "streamlit_app" / "pages" / "features.py"


def _widget_default(page_text: str, param_key: str) -> str:
    """Return the ``default=`` literal for the widget that binds ``param_key``.

    Widgets are declared as ``sm.<kind>("Label", "<param_key>", ..., default=<lit>, ...)``;
    grab the first ``default=`` literal appearing after the quoted key.
    """
    key_idx = page_text.find(f'"{param_key}"')
    assert key_idx != -1, f"widget for {param_key} not found in page source"
    after = page_text[key_idx:]
    match = re.search(r"default=([^,\n]+)", after)
    assert match is not None, f"no default= found for {param_key}"
    return match.group(1).strip()


@pytest.mark.unit
def test_track_global_window_registry_default_is_canonical():
    """track_global_window registry default is the canonical "6"."""
    assert _LOOKUP["track_global_window"]["Value"] == "6"


@pytest.mark.unit
def test_track_global_window_widget_default_matches_registry():
    """track.py widget default (6) matches the registry default (6)."""
    text = _TRACK_PAGE.read_text(encoding="utf-8")
    assert _widget_default(text, "track_global_window") == "6"


@pytest.mark.unit
def test_feature_output_format_registry_default_is_canonical():
    """feature_output_format registry default is the canonical "parquet"."""
    assert _LOOKUP["feature_output_format"]["Value"] == "parquet"


@pytest.mark.unit
def test_feature_output_format_widget_default_matches_registry():
    """features.py widget default ("parquet") matches the registry default."""
    text = _FEATURES_PAGE.read_text(encoding="utf-8")
    assert _widget_default(text, "feature_output_format") == '"parquet"'


@pytest.mark.unit
def test_feat_split_tp_registry_default_is_canonical():
    """feat_split_tp registry default is the canonical "False"."""
    assert _LOOKUP["feat_split_tp"]["Value"] == "False"


@pytest.mark.unit
def test_feat_split_tp_widget_default_matches_registry():
    """features.py widget default (False) matches the registry default (False)."""
    text = _FEATURES_PAGE.read_text(encoding="utf-8")
    assert _widget_default(text, "feat_split_tp") == "False"


@pytest.mark.unit
def test_defmismatch_keys_roundtrip_registry_default(tmp_path: Path):
    """Registry-default CSV -> reload -> get_param yields the canonical value.

    Confirms a runner reading the registry default gets the canonical value
    that the now-aligned widget default also displays.
    """
    csv_path = tmp_path / "processing parameter.csv"
    rows = [
        {
            "Parameter": "track_global_window",
            "Value": _LOOKUP["track_global_window"]["Value"],
            "Stage": "track",
            "Description": "",
        },
        {
            "Parameter": "feature_output_format",
            "Value": _LOOKUP["feature_output_format"]["Value"],
            "Stage": "features",
            "Description": "",
        },
        {
            "Parameter": "feat_split_tp",
            "Value": _LOOKUP["feat_split_tp"]["Value"],
            "Stage": "features",
            "Description": "",
        },
    ]
    save_params_csv(csv_path, rows)
    params = load_params_csv(csv_path)

    # int default 6 (runner reads via get_param(..., 6))
    assert get_param(params, "track_global_window", 6) == 6
    # canonical string "parquet"
    assert get_param(params, "feature_output_format", "parquet") == "parquet"
    # canonical bool False
    assert get_param(params, "feat_split_tp", False) is False
