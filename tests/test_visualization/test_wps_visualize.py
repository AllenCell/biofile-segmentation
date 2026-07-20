"""WPS-H16 round-trip tests for napari source picks.

The visualize page binds the "Image Sources" / "Mask Sources" multiselects to
the registered CSV keys ``viz_image_sources`` / ``viz_mask_sources`` (no
``param_name`` override), so the widget key *is* the CSV key. Persistence
serializes a list to a comma-joined string and hydration comma-splits it back
(``state.py`` ``multiselect_param_parsers`` and the ``StateManager.multiselect``
first-render seed).

These tests exercise the pure GUI->CSV->reload round-trip via
``bfs2.config.params_io`` rather than the Streamlit widget itself, mirroring how
the collectors persist and how the parsers rehydrate.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from bfs2.config._default_params import DEFAULT_PARAMS
from bfs2.config.params_io import get_param, load_params_csv, save_params_csv

# Parser identical to state.py:428-429 (viz_image_sources / viz_mask_sources).
_COMMA_SPLIT = lambda v: [item.strip() for item in str(v).split(",") if item.strip()]  # noqa: E731

VIZ_SOURCE_KEYS = ("viz_image_sources", "viz_mask_sources")


def _registry_row(name: str) -> dict[str, str]:
    for row in DEFAULT_PARAMS:
        if row.get("Parameter") == name:
            return row
    raise AssertionError(f"{name} not registered in DEFAULT_PARAMS")


def _roundtrip(csv_path: Path, key: str, selection: list[str]) -> list[str]:
    """Persist as the on_change collector does, reload, and parse back."""
    persisted = ",".join(str(v) for v in selection)  # list -> comma-join
    rows = [{"Parameter": key, "Value": persisted, "Stage": "visualization", "Description": ""}]
    save_params_csv(csv_path, rows, backup=False)
    reloaded = load_params_csv(csv_path)
    return _COMMA_SPLIT(get_param(reloaded, key, ""))


@pytest.mark.unit
@pytest.mark.parametrize("key", VIZ_SOURCE_KEYS)
def test_viz_source_key_registered_with_empty_comma_default(key: str) -> None:
    """Test that both viz source keys are registered with an empty default."""
    row = _registry_row(key)
    assert row["Value"] == ""
    assert row["Stage"] == "visualization"


@pytest.mark.unit
@pytest.mark.parametrize("key", VIZ_SOURCE_KEYS)
def test_viz_source_roundtrips_multi_select(tmp_path: Path, key: str) -> None:
    """Test that a multi-pick selection survives GUI->CSV->reload as a list."""
    selection = ["Raw", "preprocessed/Crop", "segmented"]
    assert _roundtrip(tmp_path / "processing_parameters.csv", key, selection) == selection


@pytest.mark.unit
@pytest.mark.parametrize("key", VIZ_SOURCE_KEYS)
def test_viz_source_roundtrips_single_select(tmp_path: Path, key: str) -> None:
    """Test that a single-pick selection survives the round-trip without splitting."""
    selection = ["tracked"]
    assert _roundtrip(tmp_path / "processing_parameters.csv", key, selection) == selection


@pytest.mark.unit
@pytest.mark.parametrize("key", VIZ_SOURCE_KEYS)
def test_viz_source_empty_selection_roundtrips_to_empty_list(tmp_path: Path, key: str) -> None:
    """Test that clearing the selection persists/reloads as an empty list (not stale)."""
    assert _roundtrip(tmp_path / "processing_parameters.csv", key, []) == []
