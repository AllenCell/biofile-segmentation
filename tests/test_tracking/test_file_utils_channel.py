"""Regression tests for well/channel disambiguation in tracking filename parsing."""

import pytest

from bfs2.tracking.file_utils import parse_filename


@pytest.mark.unit
@pytest.mark.parametrize("channel", [0, 1, 3])
def test_parse_filename_row_c_well_does_not_truncate_full_position(channel):
    """Test that a row-C well is not mistaken for the channel marker.

    With well ``C11`` and channel ``C1`` the marker search must find the
    trailing channel token, not the well, or ``full_position`` is truncated and
    distinct sequences get merged downstream.
    """
    name = f"049_3500008817_20260622_C11_49_S0_C{channel}_T0001.tif"
    parsed = parse_filename(name)

    assert parsed["channel"] == f"C{channel}"
    assert parsed["timepoint"] == 1
    assert parsed["full_position"] == "049_3500008817_20260622_C11_49_S0"


@pytest.mark.unit
def test_parse_filename_zero_padded_channel_does_not_match_well():
    """Test that a zero-padded channel token is located by position, not by string.

    ``_C01_`` parses to index 1; rebuilding the search token as ``"C1"`` would
    land on the row-C well ``_C11_`` and truncate ``full_position``.
    """
    parsed = parse_filename("049_3500008817_20260622_C11_49_S0_C01_T0001.tif")

    assert parsed["channel"] == "C1"
    assert parsed["full_position"] == "049_3500008817_20260622_C11_49_S0"
