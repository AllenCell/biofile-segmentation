"""Unit tests for the Data Viewer plate-map figure (bfs2.analytics.plate_plots)."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import pytest

from bfs2.analytics.plate_plots import (
    PLATE_FORMATS,
    SCENE_GRID_LABEL,
    build_plate_map,
    parse_well,
    plate_geometry,
    scene_grid,
)

pytestmark = pytest.mark.unit


def _tiles(fig) -> list:
    return [v for row in fig.data[0].customdata for v in row if v is not None]


@pytest.mark.parametrize(
    ("well", "expected"),
    [("A1", (0, 0)), ("a01", (0, 0)), ("H12", (7, 11)), ("P24", (15, 23)), (" b 3 ", (1, 2)), ("AF48", (31, 47))],
)
def test_parse_well_accepts_plate_spellings(well, expected):
    assert parse_well(well) == expected


@pytest.mark.parametrize("value", ["S0", "x", "", None, float("nan"), "A", "12"])
def test_parse_well_rejects_non_wells(value):
    assert parse_well(value) is None


def test_plate_geometry_picks_smallest_standard_plate():
    assert plate_geometry(["A01", "H12"]).label == "96-well plate"
    plate = plate_geometry(["A01", "P24"])
    assert (plate.n_rows, plate.n_cols, plate.label) == (16, 24, "384-well plate")
    # Row I does not exist on a 96-well plate.
    assert plate_geometry(["I1"]).label == "384-well plate"
    assert plate_geometry(["B2"]).label == "6-well plate"
    assert plate.row_labels[:3] == ("A", "B", "C")
    assert plate.col_labels[-1] == "24"
    assert plate.positions["P24"] == (15, 23)


def test_plate_geometry_formats_are_ascending():
    sizes = [r * c for r, c in PLATE_FORMATS]
    assert sizes == sorted(sizes)
    assert {6, 12, 24, 48, 96, 384}.issubset(sizes)


def test_plate_geometry_1536_uses_two_letter_rows():
    plate = plate_geometry(["AF48"])
    assert plate.label == "1536-well plate"
    assert plate.row_labels[25:27] == ("Z", "AA")


@pytest.mark.parametrize("wells", [[], ["A1", "S0"], ["A1", "A01"], ["not-a-well"]])
def test_plate_geometry_refuses_unplaceable_groups(wells):
    assert plate_geometry(wells) is None


@pytest.mark.parametrize(("n", "shape"), [(25, (5, 5)), (90, (9, 10)), (1, (1, 1)), (3, (2, 2))])
def test_scene_grid_shape(n, shape):
    grid = scene_grid([f"S{i}" for i in range(n)])
    assert (grid.n_rows, grid.n_cols) == shape
    assert len(grid.positions) == n
    assert grid.label == SCENE_GRID_LABEL
    assert not grid.is_plate


def test_scene_grid_natural_order():
    grid = scene_grid(["S10", "S2", "S1", "S0"])
    assert grid.positions["S0"] == (0, 0)
    assert grid.positions["S1"] == (0, 1)
    assert grid.positions["S2"] == (1, 0)
    assert grid.positions["S10"] == (1, 1)


def test_build_plate_map_scene_grid_tiles_and_customdata():
    df = pd.DataFrame({"scene_key": [f"S{i}" for i in range(25)], "objects": range(25)})
    fig = build_plate_map(df, "scene_key", "objects", title="Objects per scene")
    (heat,) = fig.data
    assert isinstance(heat, go.Heatmap)
    assert sorted(_tiles(fig)) == sorted(df["scene_key"])
    assert list(heat.customdata[0]) == ["S0", "S1", "S2", "S3", "S4"]
    assert heat.z[2][0] == 10.0  # S10 sits at row 2, column 0
    assert heat.texttemplate == "%{text}"
    assert SCENE_GRID_LABEL in fig.layout.title.text
    assert "Objects per scene" in fig.layout.title.text
    assert fig.layout.paper_bgcolor == "#0f1117"


def test_build_plate_map_scene_keys_are_never_read_as_wells():
    # 'S10' parses as row S, column 10 -- but scene_key is not a well column.
    df = pd.DataFrame({"scene_key": ["S1", "S10"], "objects": [1, 2]})
    assert SCENE_GRID_LABEL in build_plate_map(df, "scene_key", "objects").layout.title.text


def test_build_plate_map_well_column_uses_plate_positions():
    df = pd.DataFrame({"Metadata_Well": ["A01", "B03", "H12"], "median_volume": [1.0, 2.5, None]})
    fig = build_plate_map(df, "Metadata_Well", "median_volume")
    (heat,) = fig.data
    assert (len(heat.z), len(heat.z[0])) == (8, 12)
    assert heat.customdata[1][2] == "B03"
    assert heat.z[1][2] == 2.5
    assert heat.customdata[7][11] == "H12" and heat.z[7][11] is None
    assert heat.customdata[0][1] is None  # an empty well
    assert len(_tiles(fig)) == 3
    assert list(heat.y[:2]) == ["A", "B"]
    assert fig.layout.yaxis.autorange == "reversed"
    assert "96-well plate" in fig.layout.title.text


def test_build_plate_map_counts_groups_without_a_well():
    df = pd.DataFrame({"Metadata_Well": ["A01", None], "objects": [3, 4]})
    fig = build_plate_map(df, "Metadata_Well", "objects")
    assert len(_tiles(fig)) == 1
    assert "1 group without a Metadata_Well not shown" in fig.layout.title.text


def test_build_plate_map_unparseable_wells_fall_back_to_scene_grid():
    df = pd.DataFrame({"Metadata_Well": ["A01", "unknown"], "objects": [3, 4]})
    assert SCENE_GRID_LABEL in build_plate_map(df, "Metadata_Well", "objects").layout.title.text


def test_build_plate_map_empty_frame_says_why():
    fig = build_plate_map(pd.DataFrame({"scene_key": [], "objects": []}), "scene_key", "objects")
    assert len(fig.data) == 0
    assert "no rows for this selection" in fig.layout.annotations[0].text


def test_build_plate_map_missing_column_raises():
    with pytest.raises(ValueError, match="lacks \\['objects'\\]"):
        build_plate_map(pd.DataFrame({"scene_key": ["S0"]}), "scene_key", "objects")


def test_build_plate_map_non_numeric_stat_raises():
    with pytest.raises(ValueError, match="must be numeric"):
        build_plate_map(pd.DataFrame({"scene_key": ["S0"], "objects": ["many"]}), "scene_key", "objects")


def test_build_plate_map_duplicate_groups_raise():
    df = pd.DataFrame({"scene_key": ["S0", "S0"], "objects": [1, 2]})
    with pytest.raises(ValueError, match="one row per 'scene_key'"):
        build_plate_map(df, "scene_key", "objects")
