"""Round-trip regression tests for Load Data widget <-> CSV param sync.

Covers WPS-H18 (br_path), WPS-H20 single-path half (crop_timepoint off-by-one),
and WPS-H21 (channel_name_map JSON blob). The Streamlit widgets are too coupled
to test directly, so these assert the pure GUI->CSV->runner loop through
bfs2.config.params_io exactly as the collectors persist values (bool->'true'/'false',
list->comma-join, ints as str), then reload and read back via get_param.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from bfs2.config.params_io import (
    ensure_default_params,
    get_param,
    load_params_csv,
    migrate_params_csv,
    update_params_in_csv,
)


def _fresh_csv(tmp_path: Path) -> Path:
    """Create a default-seeded, migrated params CSV (Foundation rows present)."""
    csv_path = tmp_path / "processing_parameters.csv"
    ensure_default_params(csv_path)
    migrate_params_csv(csv_path)
    return csv_path


@pytest.mark.unit
class TestBrPathRoundTrip:
    """WPS-H18: the BR-path widget must persist canonical br_path to CSV."""

    def test_br_path_written_to_csv_round_trips(self, tmp_path: Path) -> None:
        csv_path = _fresh_csv(tmp_path)
        # The collector persists br_path as a plain string (set_param value).
        update_params_in_csv(csv_path, {"br_path": "/data/blackref.nd2"})

        reloaded = load_params_csv(csv_path)
        assert get_param(reloaded, "br_path", "") == "/data/blackref.nd2"

    def test_br_path_default_is_empty(self, tmp_path: Path) -> None:
        csv_path = _fresh_csv(tmp_path)
        reloaded = load_params_csv(csv_path)
        # Registered with empty default; get_param returns the supplied default.
        assert get_param(reloaded, "br_path", "FALLBACK") == "FALLBACK"


@pytest.mark.unit
class TestCropTimepointRoundTrip:
    """WPS-H20 (single-path half): displayed value is 1-based, canonical is 0-based."""

    def test_crop_timepoint_persists_displayed_minus_one(self, tmp_path: Path) -> None:
        csv_path = _fresh_csv(tmp_path)
        # Widget shows 1-based; collector persists displayed-1 (0-based canonical).
        displayed_value = 3
        update_params_in_csv(csv_path, {"crop_timepoint": str(displayed_value - 1)})

        reloaded = load_params_csv(csv_path)
        stored = get_param(reloaded, "crop_timepoint", 0)
        assert stored == displayed_value - 1
        # Re-display adds +1 to recover the original 1-based widget value.
        assert int(stored) + 1 == displayed_value

    def test_crop_timepoint_default_is_zero_based(self, tmp_path: Path) -> None:
        csv_path = _fresh_csv(tmp_path)
        reloaded = load_params_csv(csv_path)
        # Canonical default is 0 (0-based, i.e. first timepoint).
        assert get_param(reloaded, "crop_timepoint", -1) == 0


@pytest.mark.unit
class TestChannelNameMapRoundTrip:
    """WPS-H21: channel_name_map is a JSON blob that must rehydrate on reload."""

    def test_channel_name_map_json_round_trips(self, tmp_path: Path) -> None:
        csv_path = _fresh_csv(tmp_path)
        channel_map = {"C0": "488", "C1": "640", "C2": "brightfield"}
        # Persist exactly as the collector does: json.dumps(...).
        update_params_in_csv(csv_path, {"channel_name_map": json.dumps(channel_map)})

        reloaded = load_params_csv(csv_path)
        raw = get_param(reloaded, "channel_name_map", "")
        assert raw != ""
        assert json.loads(raw) == channel_map

    def test_channel_name_map_default_is_empty(self, tmp_path: Path) -> None:
        csv_path = _fresh_csv(tmp_path)
        reloaded = load_params_csv(csv_path)
        # Empty default; get_param returns the supplied default for "".
        assert get_param(reloaded, "channel_name_map", "") == ""
