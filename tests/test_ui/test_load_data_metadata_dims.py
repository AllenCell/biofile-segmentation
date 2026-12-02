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


@pytest.mark.unit
def test_load_data_reads_the_channel_names_claude_derives_from_a_tiff_and_from_its_folder(tmp_path):
    """Seen live: with the input set to a single ImageJ TIFF, Load Data saved bioio's raw "Channel:0:0"
    while Claude's rule (extract_metadata) said "Channel_0", and the name flipped with every input
    change and was written back over Claude's twice. Both now read one rule."""
    pytest.importorskip("bioio_tifffile")
    import numpy as np
    import tifffile

    from bfs2.config.param_resolution import channel_metadata_updates, ui_metadata
    from bfs2.io.metadata_extractor import extract_metadata
    from bfs2.ui.streamlit_app.pages.load_data import get_cached_metadata

    image = tmp_path / "nuclei.tif"
    tifffile.imwrite(
        image,
        np.zeros((3, 8, 16, 16), dtype=np.uint16),
        imagej=True,
        resolution=(5.0, 5.0),
        metadata={"axes": "TZYX", "spacing": 0.5, "unit": "um", "finterval": 300},
    )
    get_cached_metadata.clear()
    page = channel_metadata_updates(get_cached_metadata(str(image)))
    assert page["ch0_name"] == "Channel_0", page
    assert page == channel_metadata_updates(ui_metadata(extract_metadata(str(image))))
    assert page == channel_metadata_updates(get_cached_metadata(str(tmp_path))), "the file and its folder agree"


@pytest.mark.unit
@pytest.mark.parametrize(("num_z", "expected"), [(1, "2d_stitched"), (8, "3d_flows")])
def test_metadata_section_segments_a_single_plane_file_with_2d_stitching(num_z, expected):
    """A 2-D file's project segments with 2D+stitching; a stack keeps the 3d_flows default."""

    def script():
        import streamlit as st

        from bfs2.ui.streamlit_app.pages.load_data import render_metadata_section
        from bfs2.ui.streamlit_app.params import get_params, set_param

        set_param("seg_nuclei_method", "3d_flows")
        set_param("seg_cell_method", "3d_flows")
        render_metadata_section({"dims": "TCZYX", "num_z": st.session_state["_num_z"]}, get_params())
        st.text(f"{get_params()['seg_nuclei_method']},{get_params()['seg_cell_method']}")

    at = AppTest.from_function(script, default_timeout=30)
    at.session_state["_num_z"] = num_z
    at.run()
    assert not at.exception, at.exception
    assert at.text[-1].value == f"{expected},{expected}"
