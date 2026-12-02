"""The Napari launcher's voxel coercion must reject non-finite values.

The viewer is launched through a GENERATED child script that renders the voxel
size into its source. `float("inf")` parses fine and `inf > 0` is True, so a junk
CSV cell survived the positivity check and was written into the child as the bare
token `inf` -- not a Python literal -- so the child died with `NameError` before
napari ever opened.
"""

from __future__ import annotations

import pytest


@pytest.mark.unit
@pytest.mark.parametrize("value", ["inf", "-inf", "Infinity", "nan", "NaN", "  inf  "])
def test_non_finite_voxel_values_are_rejected(value):
    """Test that inf/nan strings coerce to None rather than a "positive" float."""
    from bfs2.ui.streamlit_app.pages.visualize import _positive_float

    assert _positive_float(value) is None, f"{value!r} survived the positivity check"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("0.14499", 0.14499),
        (0.5, 0.5),
        ("0", None),
        ("-1", None),
        ("", None),
        (None, None),
        ("not a number", None),
    ],
)
def test_ordinary_voxel_values_are_unchanged(value, expected):
    """Test that the finite guard did not change any real value's handling."""
    from bfs2.ui.streamlit_app.pages.visualize import _positive_float

    result = _positive_float(value)
    if expected is None:
        assert result is None
    else:
        assert result == pytest.approx(expected)
