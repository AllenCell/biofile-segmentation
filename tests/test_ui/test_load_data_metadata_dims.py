"""The Load Data Dimensions metric shows the axis order, not bioio's Dimensions repr."""

from __future__ import annotations

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

from bfs2.ui.streamlit_app.pages.load_data import dims_axis_order

BIOIO_REPR = "<Dimensions [T: 3, C: 3, Z: 8, Y: 128, X: 128]>"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("dims", "expected"),
    [
        (BIOIO_REPR, "TCZYX"),
        ("<Dimensions [C: 2, Y: 5, X: 5]>", "CYX"),
        ("TCZYX", "TCZYX"),
        ("N/A", "N/A"),
        ("T=2 C=4 Z=5", "T=2 C=4 Z=5"),
        ("<Dimensions [Scene: 1, Y: 5]>", "<Dimensions [Scene: 1, Y: 5]>"),
    ],
)
def test_dims_axis_order_compacts_only_the_bioio_repr(dims, expected):
    assert dims_axis_order(dims) == expected


@pytest.mark.unit
def test_dims_axis_order_reads_a_real_bioio_dimensions_object():
    dimensions = pytest.importorskip("bioio_base.dimensions")
    assert dims_axis_order(dimensions.Dimensions("TCZYX", (3, 3, 8, 128, 128))) == "TCZYX"


@pytest.mark.unit
def test_metadata_section_shows_the_axis_order_in_the_dimensions_metric():
    def script():
        from bfs2.ui.streamlit_app.pages.load_data import render_metadata_section

        render_metadata_section({"dims": "<Dimensions [T: 3, C: 3, Z: 8, Y: 128, X: 128]>"}, {})

    at = AppTest.from_function(script, default_timeout=30).run()
    assert not at.exception, at.exception
    assert {m.label: m.value for m in at.metric}["Dimensions"] == "TCZYX"
