"""Tests for bfs2/utils/channel_naming.py.

The plate well name precedes the channel token in BFS2 filenames
(``..._C11_49_S0_C0_T0001.tif``), so a naive ``_C(\\d+)_`` search returns the
well for row-C wells. These tests pin the well/channel distinction.
"""

import pytest

from bfs2.utils.channel_naming import (
    CHANNEL_REGEX_LAST,
    CHANNEL_REGEX_LAST_RE,
    CHANNEL_TOKEN_RE,
    find_channel_token,
    has_channel_token,
    parse_channel_index,
    replace_channel_index,
)


@pytest.mark.unit
@pytest.mark.parametrize("well", ["C1", "C2", "C3", "C4", "C9", "C10", "C11", "C12"])
@pytest.mark.parametrize("channel", [0, 1, 3])
def test_parse_channel_index_row_c_well_returns_channel(well, channel):
    """Test that a row-C well name is not returned as the channel index."""
    name = f"049_3500008817_20260622_{well}_49_S0_C{channel}_T0001.tif"
    assert parse_channel_index(name) == channel


@pytest.mark.unit
@pytest.mark.parametrize("well", ["A5", "B11", "D7", "H12"])
def test_parse_channel_index_non_c_rows_unaffected(well):
    """Test that wells outside row C are unaffected by the well/channel split."""
    name = f"049_3500008817_20260622_{well}_49_S0_C1_T0001.tif"
    assert parse_channel_index(name) == 1


@pytest.mark.unit
@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("data_C0_T0001.tif", 0),
        ("data_C00_T0001.tif", 0),
        ("data_C12_T0001.tif", 12),
        ("data_c2_T0001.tif", 2),
        ("scene_S0_C3_T0001.tif", 3),
        ("Scene01_C2_T0001_megaseg_masks.tif", 2),
        ("exp_S0_C4_T0001_cp_masks.tif", 4),
        ("sample_C0_BR.nd2", 0),
        ("sample-C1-BR.nd2", 1),
        ("exp_S0_C4.tif", 4),
        ("C0_T0001.tif", 0),
        ("data_T0001.tif", None),
        ("ABC0_T0001.tif", None),
    ],
)
def test_parse_channel_index_conventional_names(name, expected):
    """Test channel extraction across the naming conventions used in BFS2."""
    assert parse_channel_index(name) == expected


@pytest.mark.unit
def test_parse_channel_index_well_only_name_returns_none():
    """Test that a name carrying only a well (no channel token) yields None."""
    assert parse_channel_index("049_3500008817_20260622_C11_49_S0_T0001.tif") is None


@pytest.mark.unit
def test_has_channel_token_rejects_bare_well_name():
    """Test that a row-C well alone does not count as a channel token."""
    assert has_channel_token("049_x_C11_49_S0_C0_T0001.tif") is True
    assert has_channel_token("049_x_C11_49_S0_T0001.tif") is False


@pytest.mark.unit
def test_replace_channel_index_preserves_well_name():
    """Test that rewriting the channel index leaves the well name intact."""
    out = replace_channel_index("049_x_C11_49_S0_C0_T0001.tif", 5)
    assert out == "049_x_C11_49_S0_C5_T0001.tif"


@pytest.mark.unit
def test_replace_channel_index_without_token_is_noop():
    """Test that a name with no channel token is returned unchanged."""
    name = "049_x_C11_49_S0_T0001.tif"
    assert replace_channel_index(name, 5) == name


@pytest.mark.unit
def test_channel_token_re_first_match_is_the_channel():
    """Test that a plain search (not just findall[-1]) skips the well token.

    Call sites that pass the compiled pattern to a generic scanner rely on
    ``search`` alone being correct.
    """
    m = CHANNEL_TOKEN_RE.search("049_3500008817_20260622_C11_49_S0_C0_T0001.tif")
    assert m is not None
    assert m.group(1) == "0"


@pytest.mark.unit
@pytest.mark.parametrize(
    "name",
    [
        "049_3500008817_20260622_C11_49_S0_C0_T0001.tif",
        "049_3500008817_20260622_C11_49_S0_T0001.tif",
        "049_3500008817_20260622_C2_96_S0_C3_T0001.tif",
        "sample-C1-BR.nd2",
        "exp_S0_C4.tif",
        "C0_T0001.tif",
        "data_c2_T0001.tif",
        "data_T0001.tif",
    ],
)
def test_channel_regex_last_string_agrees_with_parse_channel_index(name):
    """Test that the regex-string form matches the helper for every name.

    ``CHANNEL_REGEX_LAST`` is handed to APIs that compile it and call
    ``search().group(1)`` (the OME-Zarr converter's ``channel_regex``), so it
    must agree with :func:`parse_channel_index` or those callers silently
    disagree with the rest of the pipeline.
    """
    import re

    match = re.search(CHANNEL_REGEX_LAST, name)
    from_regex = int(match.group(1)) if match else None
    assert from_regex == parse_channel_index(name)


@pytest.mark.unit
def test_find_channel_token_returns_last_token_not_first():
    """Test that a name with two valid tokens resolves to the trailing one."""
    m = find_channel_token("exp_C2_S0_C0_T0001.tif")
    assert m is not None
    assert m.group(1) == "0"
    # CHANNEL_TOKEN_RE.search would keep the leading _C2 token instead.
    assert CHANNEL_TOKEN_RE.search("exp_C2_S0_C0_T0001.tif").group(1) == "2"


@pytest.mark.unit
def test_find_channel_token_preserves_zero_padding_and_position():
    """Test that the match exposes the token's original spelling and offset."""
    name = "049_3500008817_20260622_C11_49_S0_C01_T0001.tif"
    m = find_channel_token(name)
    assert m is not None
    assert m.group(1) == "01"
    assert name[: m.start()] == "049_3500008817_20260622_C11_49_S0"


@pytest.mark.unit
@pytest.mark.parametrize(
    "name",
    [
        "exp_C2_S0_C0_T0001.tif",
        "049_3500008817_20260622_C11_49_S0_C0_T0001.tif",
        "049_3500008817_20260622_C11_49_S0_T0001.tif",
        "sample-C1-BR.nd2",
        "data_T0001.tif",
    ],
)
def test_precompiled_last_regex_search_agrees_with_parse_channel_index(name):
    """Test the precompiled form handed to generic ``.search()`` scanners."""
    match = CHANNEL_REGEX_LAST_RE.search(name)
    assert (int(match.group(1)) if match else None) == parse_channel_index(name)
