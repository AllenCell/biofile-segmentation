"""Unit tests for Data Viewer lineage utilities (bfs2.analytics.lineage)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import plotly.graph_objects as go
import pytest

from bfs2.analytics.lineage import (
    build_lineage_tree_figure,
    exact_tracks_bounds,
    lineage_ancestors,
    lineage_layout,
    lineage_subgraph,
    lineage_subtree_bounds,
    lineage_tree_group,
    load_lineage,
    load_track_time_spans,
    parent_daughter_group,
    resolve_lineage_json,
    subtree_for_tracks,
    union_subtree_bounds,
)

# Linear lineage: 1 -> 2 -> 3 (graph is child -> [parents]).
_LINEAR_GRAPH = {2: [1], 3: [2]}
# Division: parent 10 splits into daughters 11 and 12.
_DIVISION_GRAPH = {11: [10], 12: [10]}
# A bigger forest with two divisions for sizing/layout tests.
_FOREST_GRAPH = {11: [10], 12: [10], 13: [11], 14: [11], 20: [10]}


@pytest.mark.unit
def test_parent_daughter_group_middle_node_includes_parent_and_daughter():
    """The clicked node, its direct parent, and its direct daughter are grouped."""
    assert parent_daughter_group(_LINEAR_GRAPH, 2) == [1, 2, 3]


@pytest.mark.unit
def test_parent_daughter_group_root_has_no_parent():
    """A root track returns itself plus only its daughter."""
    assert parent_daughter_group(_LINEAR_GRAPH, 1) == [1, 2]


@pytest.mark.unit
def test_parent_daughter_group_leaf_has_no_daughter():
    """A leaf track returns itself plus only its parent."""
    assert parent_daughter_group(_LINEAR_GRAPH, 3) == [2, 3]


@pytest.mark.unit
def test_parent_daughter_group_division_includes_both_daughters():
    """Clicking the dividing parent groups it with both daughters."""
    assert parent_daughter_group(_DIVISION_GRAPH, 10) == [10, 11, 12]


@pytest.mark.unit
def test_parent_daughter_group_daughter_includes_sibling_via_parent():
    """Clicking one daughter groups its parent (sibling is not a direct relation)."""
    assert parent_daughter_group(_DIVISION_GRAPH, 11) == [10, 11]


@pytest.mark.unit
def test_parent_daughter_group_unknown_track_returns_itself():
    """A track absent from the graph yields just itself."""
    assert parent_daughter_group(_LINEAR_GRAPH, 999) == [999]


@pytest.mark.unit
def test_build_lineage_tree_figure_returns_figure_with_node_track_ids():
    """The figure is a go.Figure and node customdata carries every track id."""
    fig = build_lineage_tree_figure(_DIVISION_GRAPH)
    assert isinstance(fig, go.Figure)
    node_traces = [t for t in fig.data if getattr(t, "customdata", None) is not None]
    assert node_traces, "expected a node trace carrying customdata track ids"
    ids = {int(row[0]) for t in node_traces for row in t.customdata}
    assert ids == {10, 11, 12}


@pytest.mark.unit
def test_build_lineage_tree_figure_highlights_group():
    """Highlighted nodes render in the accent color; others in the base color."""
    fig = build_lineage_tree_figure(_DIVISION_GRAPH, highlight=[10, 11])
    node_trace = next(t for t in fig.data if getattr(t, "customdata", None) is not None)
    color_by_id = {int(row[0]): c for row, c in zip(node_trace.customdata, node_trace.marker.color)}
    assert color_by_id[10] == color_by_id[11]
    assert color_by_id[12] != color_by_id[10]


@pytest.mark.unit
def test_build_lineage_tree_figure_empty_graph_returns_figure():
    """An empty lineage graph still yields a (annotated) Figure, not an error."""
    fig = build_lineage_tree_figure({})
    assert isinstance(fig, go.Figure)


# --- F20: dendrogram layout + sizing + lasso ------------------------------


@pytest.mark.unit
def test_lineage_layout_places_daughters_below_parent():
    """Daughters sit one generation (a larger Y) below their parent."""
    pos = lineage_layout(_DIVISION_GRAPH)
    _, parent_y = pos[10]
    _, d1_y = pos[11]
    _, d2_y = pos[12]
    # Y increases with generation depth (drawn downward); daughters are deeper.
    assert d1_y > parent_y
    assert d2_y > parent_y
    assert d1_y == d2_y  # siblings share a generation


@pytest.mark.unit
def test_lineage_layout_spreads_siblings_and_centers_parent():
    """Siblings occupy distinct X slots and the parent is centered over them."""
    pos = lineage_layout(_DIVISION_GRAPH)
    px, _ = pos[10]
    x1, _ = pos[11]
    x2, _ = pos[12]
    assert x1 != x2  # siblings spread horizontally
    # Parent X is the mean of its daughters' X (centered over the division).
    assert px == pytest.approx((x1 + x2) / 2.0)


@pytest.mark.unit
def test_lineage_layout_linear_chain_increasing_generation():
    """A linear chain 1->2->3 stacks one generation per step."""
    pos = lineage_layout(_LINEAR_GRAPH)
    assert pos[1][1] == 0.0
    assert pos[2][1] == 1.0
    assert pos[3][1] == 2.0


@pytest.mark.unit
def test_lineage_layout_covers_every_node():
    """Every id mentioned as a child or parent gets a position."""
    pos = lineage_layout(_FOREST_GRAPH)
    assert set(pos) == {10, 11, 12, 13, 14, 20}


@pytest.mark.unit
def test_build_lineage_tree_figure_size_scales_with_tree():
    """A bigger tree yields a larger figure (never compressed to a fixed canvas)."""
    small = build_lineage_tree_figure(_DIVISION_GRAPH)
    big = build_lineage_tree_figure(_FOREST_GRAPH)
    # The deeper/wider forest is taller AND wider than the single division.
    assert big.layout.height > small.layout.height
    assert big.layout.width >= small.layout.width
    # Sizes are concrete pixel dimensions (so the app can scroll), not None.
    assert isinstance(int(big.layout.width), int)
    assert isinstance(int(big.layout.height), int)


@pytest.mark.unit
def test_build_lineage_tree_figure_dragmode_is_lasso():
    """The figure is lasso-selectable (selectedData -> track ids)."""
    fig = build_lineage_tree_figure(_FOREST_GRAPH)
    assert fig.layout.dragmode == "lasso"
    assert fig.layout.clickmode == "event+select"


@pytest.mark.unit
def test_build_lineage_tree_figure_node_customdata_matches_track_ids():
    """Node markers carry every track id at customdata[0] (selection domain)."""
    fig = build_lineage_tree_figure(_FOREST_GRAPH)
    node_trace = next(t for t in fig.data if getattr(t, "customdata", None) is not None)
    ids = {int(row[0]) for row in node_trace.customdata}
    assert ids == {10, 11, 12, 13, 14, 20}


@pytest.mark.unit
def test_build_lineage_tree_figure_uses_time_spans_for_y_axis():
    """When time spans are supplied the Y axis is Timepoint (napari SVG style)."""
    spans = {10: (0, 3), 11: (4, 8), 12: (4, 6)}
    fig = build_lineage_tree_figure(_DIVISION_GRAPH, time_spans=spans)
    assert fig.layout.yaxis.title.text == "Timepoint"
    # F37: unfocused, the figure fits the full tree, so the Y range is pinned
    # high->low (reversed order) in timepoint units rather than left on autorange.
    y_hi, y_lo = fig.layout.yaxis.range
    assert y_hi > y_lo


@pytest.mark.unit
def test_build_lineage_tree_figure_generation_y_axis_without_spans():
    """Without time spans the Y axis falls back to Generation."""
    fig = build_lineage_tree_figure(_DIVISION_GRAPH)
    assert fig.layout.yaxis.title.text == "Generation"


# --- F28: zoom the lineage dendrogram to a track's subtree -----------------


@pytest.mark.unit
def test_lineage_subtree_bounds_contains_track_and_relations():
    """The box covers the clicked track plus its parent and both daughters."""
    bounds = lineage_subtree_bounds(_FOREST_GRAPH, 11)
    assert bounds is not None
    x_min, x_max, y_min, y_max = bounds

    pos = lineage_layout(_FOREST_GRAPH)
    # parent_daughter_group(11) = {10, 11, 13, 14} (parent 10, daughters 13/14).
    for node in (10, 11, 13, 14):
        nx, ny = pos[node]
        assert x_min <= nx <= x_max
        # The node's vertical generation segment (gen .. gen+0.8) is inside Y.
        assert y_min <= ny
        assert ny + 0.8 <= y_max


@pytest.mark.unit
def test_lineage_subtree_bounds_unknown_track_returns_none():
    """An absent track yields None so the caller skips focusing."""
    assert lineage_subtree_bounds(_FOREST_GRAPH, 999) is None


@pytest.mark.unit
def test_build_lineage_tree_figure_focus_track_sets_axis_ranges():
    """focus_track pins the X/Y axis ranges to the subtree bounds (zoomed view)."""
    bounds = lineage_subtree_bounds(_FOREST_GRAPH, 11)
    assert bounds is not None
    x_min, x_max, y_min, y_max = bounds

    fig = build_lineage_tree_figure(_FOREST_GRAPH, focus_track=11)
    assert list(fig.layout.xaxis.range) == [x_min, x_max]
    # Y is drawn reversed: range is [high, low] so later generations sit lower.
    assert list(fig.layout.yaxis.range) == [y_max, y_min]
    assert fig.layout.yaxis.autorange is None


@pytest.mark.unit
def test_build_lineage_tree_figure_no_focus_fits_full_tree():
    """F37: without any focus the figure fits the FULL tree's overall bounds.

    The unfocused default is a sensible zoomed-out fit (explicit axis ranges
    covering every node), not an arbitrary crop and not left on autorange.
    """
    fig = build_lineage_tree_figure(_FOREST_GRAPH)
    assert fig.layout.yaxis.autorange is None
    x_min, x_max = fig.layout.xaxis.range
    y_hi, y_lo = fig.layout.yaxis.range  # reversed axis -> high first
    assert y_hi > y_lo

    pos = lineage_layout(_FOREST_GRAPH)
    # Every node's X and generation segment is inside the fitted full-tree box.
    for node in (10, 11, 12, 13, 14, 20):
        nx, ny = pos[node]
        assert x_min <= nx <= x_max
        assert y_lo <= ny
        assert ny + 0.8 <= y_hi


@pytest.mark.unit
def test_lineage_subtree_bounds_uses_timepoint_units_when_spans_given():
    """With time_spans the Y bounds span the subtree's real timepoints, not generations."""
    # parent 10 splits into daughters 11, 12; spans are far beyond generation rows.
    spans = {10: (0, 5), 11: (6, 20), 12: (6, 12)}
    bounds = lineage_subtree_bounds(_DIVISION_GRAPH, 10, time_spans=spans)
    assert bounds is not None
    _, _, y_min, y_max = bounds
    # Subtree of 10 = {10, 11, 12}; Y must cover t_start=0 .. t_end=20 (+ padding),
    # which is timepoint scale, NOT the generation rows (which top out near 1.8).
    assert y_min <= 0.0
    assert y_max >= 20.0


@pytest.mark.unit
def test_build_lineage_tree_figure_focus_y_range_matches_timepoint_span():
    """focus_track with time_spans pins the Y range to the subtree's timepoint span."""
    spans = {10: (0, 5), 11: (6, 20), 12: (6, 12)}
    bounds = lineage_subtree_bounds(_DIVISION_GRAPH, 10, time_spans=spans)
    assert bounds is not None
    _, _, y_min, y_max = bounds

    fig = build_lineage_tree_figure(_DIVISION_GRAPH, time_spans=spans, focus_track=10)
    # Y is drawn reversed, so the range is [high, low] in timepoint units.
    assert list(fig.layout.yaxis.range) == [y_max, y_min]
    # The axis is the timepoint axis the figure draws (not generation units).
    assert fig.layout.yaxis.title.text == "Timepoint"


# --- F37: filtered-track subtrees default + fit-to-view --------------------

# Two independent divisions: 10 -> {11, 12} and 20 -> {21, 22}.
_TWO_FAMILIES_GRAPH = {11: [10], 12: [10], 21: [20], 22: [20]}


@pytest.mark.unit
def test_subtree_for_tracks_unions_multiple_tracks_parent_and_daughters():
    """The union covers each focus track plus its parent(s) and daughter(s)."""
    # Focus the two dividing parents from different families.
    assert subtree_for_tracks(_TWO_FAMILIES_GRAPH, [10, 20]) == [10, 11, 12, 20, 21, 22]
    # Focus a daughter in one family + the parent of the other: union of both groups.
    # group(11) = {10, 11}; group(20) = {20, 21, 22}.
    assert subtree_for_tracks(_TWO_FAMILIES_GRAPH, [11, 20]) == [10, 11, 20, 21, 22]


@pytest.mark.unit
def test_subtree_for_tracks_empty_returns_empty():
    """An empty focus set yields an empty union (caller renders the full tree)."""
    assert subtree_for_tracks(_TWO_FAMILIES_GRAPH, []) == []


@pytest.mark.unit
def test_subtree_for_tracks_unknown_track_contributes_itself():
    """An id absent from the graph still contributes itself to the union."""
    assert subtree_for_tracks(_TWO_FAMILIES_GRAPH, [11, 999]) == [10, 11, 999]


@pytest.mark.unit
def test_union_subtree_bounds_with_time_spans_covers_union_timepoint_span():
    """With time_spans the box spans the union's real timepoints, not generations."""
    # Union of focus {10} and {20} = both families = all six nodes.
    spans = {10: (0, 4), 11: (5, 9), 12: (5, 7), 20: (0, 3), 21: (4, 30), 22: (4, 8)}
    bounds = union_subtree_bounds(_TWO_FAMILIES_GRAPH, [10, 20], time_spans=spans)
    assert bounds is not None
    x_min, x_max, y_min, y_max = bounds

    pos = lineage_layout(_TWO_FAMILIES_GRAPH)
    members = subtree_for_tracks(_TWO_FAMILIES_GRAPH, [10, 20])
    # X covers every union member.
    for node in members:
        assert x_min <= pos[node][0] <= x_max
    # Y is timepoint scale: spans the earliest t_start (0) to the latest t_end (30),
    # NOT the small generation rows (which top out near 1.8).
    assert y_min <= 0.0
    assert y_max >= 30.0


@pytest.mark.unit
def test_union_subtree_bounds_empty_focus_returns_none():
    """An empty focus set yields None so the caller fits the full tree."""
    assert union_subtree_bounds(_TWO_FAMILIES_GRAPH, []) is None


@pytest.mark.unit
def test_build_lineage_tree_figure_focus_tracks_sets_axis_ranges_to_exact_set():
    """focus_tracks pins the X/Y axis ranges to EXACTLY the passed set's bounds.

    V5-REVIEW-MED2: the figure frames the passed set verbatim (no
    subtree_for_tracks re-expansion), so the bounds are exact_tracks_bounds, not
    union_subtree_bounds.
    """
    bounds = exact_tracks_bounds(_TWO_FAMILIES_GRAPH, [11, 20])
    assert bounds is not None
    x_min, x_max, y_min, y_max = bounds

    fig = build_lineage_tree_figure(_TWO_FAMILIES_GRAPH, focus_tracks=[11, 20])
    assert list(fig.layout.xaxis.range) == [x_min, x_max]
    # Y is drawn reversed: range is [high, low].
    assert list(fig.layout.yaxis.range) == [y_max, y_min]
    assert fig.layout.yaxis.autorange is None


@pytest.mark.unit
def test_build_lineage_tree_figure_focus_tracks_highlights_exact_set():
    """focus_tracks recolors EXACTLY the passed track ids in the accent color.

    V5-REVIEW-MED2: the passed set is highlighted verbatim (no re-expansion); the
    caller supplies the precise parent+self+daughters group it wants highlighted.
    """
    fig = build_lineage_tree_figure(_TWO_FAMILIES_GRAPH, focus_tracks=[10, 11, 12])
    node_trace = next(t for t in fig.data if getattr(t, "customdata", None) is not None)
    color_by_id = {int(row[0]): c for row, c in zip(node_trace.customdata, node_trace.marker.color)}
    # The exact passed set {10, 11, 12} is highlighted; the other family is not.
    assert color_by_id[10] == color_by_id[11] == color_by_id[12]
    assert color_by_id[21] != color_by_id[10]
    # A focus that omits a daughter highlights ONLY the passed ids (no expansion).
    fig2 = build_lineage_tree_figure(_TWO_FAMILIES_GRAPH, focus_tracks=[10, 11])
    node_trace2 = next(t for t in fig2.data if getattr(t, "customdata", None) is not None)
    colors2 = {int(row[0]): c for row, c in zip(node_trace2.customdata, node_trace2.marker.color)}
    assert colors2[10] == colors2[11]
    assert colors2[12] != colors2[10]  # daughter 12 NOT pulled in


@pytest.mark.unit
def test_build_lineage_tree_figure_focus_tracks_zooms_tighter_than_full_fit():
    """A focus_tracks view frames a sub-box of the full-tree fit (it zooms in)."""
    full = build_lineage_tree_figure(_TWO_FAMILIES_GRAPH)
    focused = build_lineage_tree_figure(_TWO_FAMILIES_GRAPH, focus_tracks=[10])
    fx_min, fx_max = full.layout.xaxis.range
    zx_min, zx_max = focused.layout.xaxis.range
    # The focused X window is strictly inside the full-tree X window (one family).
    assert fx_min <= zx_min
    assert zx_max <= fx_max
    assert (zx_max - zx_min) < (fx_max - fx_min)


@pytest.mark.unit
def test_build_lineage_tree_figure_single_focus_track_precedence_over_focus_tracks():
    """An explicit single focus_track wins over a focus_tracks set."""
    single = lineage_subtree_bounds(_TWO_FAMILIES_GRAPH, 10)
    assert single is not None
    x_min, x_max, y_min, y_max = single

    fig = build_lineage_tree_figure(_TWO_FAMILIES_GRAPH, focus_track=10, focus_tracks=[20])
    assert list(fig.layout.xaxis.range) == [x_min, x_max]
    assert list(fig.layout.yaxis.range) == [y_max, y_min]


def _write_tracking_json(path, graph: dict[int, list[int]]) -> None:
    """Write a minimal tracking_data.json encoding ``child -> [parents]``."""
    tracks: dict[str, list[dict]] = {}
    nodes = set(graph) | {p for parents in graph.values() for p in parents}
    for node in nodes:
        parents = graph.get(node, [])
        nucleus = {"timepoint": 1, "centroid": [0.0, 0.0, 0.0]}
        if parents:
            nucleus["parent_id"] = parents[0]
        tracks[str(node)] = [nucleus]
    path.write_text(json.dumps({"tracks": tracks}))


@pytest.mark.unit
def test_resolve_lineage_json_finds_scene_folder(tmp_path):
    """resolve_lineage_json locates tracked/<base>_tracked/<scene>/tracking_data.json."""
    scene_dir = tmp_path / "tracked" / "myrun_tracked" / "S0"
    scene_dir.mkdir(parents=True)
    json_path = scene_dir / "tracking_data.json"
    _write_tracking_json(json_path, _LINEAR_GRAPH)

    resolved = resolve_lineage_json(tmp_path, "Position_S0")
    assert resolved == str(json_path)


@pytest.mark.unit
def test_resolve_lineage_json_missing_returns_none(tmp_path):
    """No tracked/ tree (or no matching scene) returns None."""
    assert resolve_lineage_json(tmp_path, "S0") is None


def _write_run_folder(folder, scene_id: str, mtime: int, *, with_json: bool = True) -> None:
    """A tracking output folder: a one-row LUT (stamped ``mtime``) and optionally its tracking_data.json."""
    folder.mkdir(parents=True)
    lut = folder / "object_id_to_track_id.csv"
    lut.write_text(f"scene_id,timepoint,object_id,track_id,parent_id\n{scene_id},0,1,1,\n", encoding="utf-8")
    os.utime(lut, (mtime, mtime))
    if with_json:
        _write_tracking_json(folder / "tracking_data.json", _LINEAR_GRAPH)


@pytest.mark.unit
def test_resolve_lineage_json_follows_the_joined_lut_run(tmp_path):
    """Follow-up 14: the lineage comes from the run whose LUT the store joins (the newest), not the first folder."""
    from bfs2.analytics.track_data import discover_sources

    old = tmp_path / "tracked" / "a_tracked" / "stem_S0"
    new = tmp_path / "tracked" / "b_tracked" / "stem_S0"
    _write_run_folder(old, "stem_S0", 1_000_000)
    _write_run_folder(new, "stem_S0", 2_000_000)

    resolved = resolve_lineage_json(tmp_path, "S0")
    assert resolved == str(new / "tracking_data.json")
    assert Path(resolved).parent == Path(discover_sources(tmp_path).lut_globs[0]).parent


@pytest.mark.unit
def test_resolve_lineage_json_never_takes_another_runs_json(tmp_path, caplog):
    """The joined run wrote no tracking_data.json: no lineage, and the reason is logged."""
    _write_run_folder(tmp_path / "tracked" / "a_tracked" / "stem_S0", "stem_S0", 1_000_000)
    _write_run_folder(tmp_path / "tracked" / "b_tracked" / "stem_S0", "stem_S0", 2_000_000, with_json=False)
    legacy = tmp_path / "tracked" / "c_tracked" / "stem_S0"  # a JSON with no LUT beside it
    legacy.mkdir(parents=True)
    _write_tracking_json(legacy / "tracking_data.json", _LINEAR_GRAPH)

    with caplog.at_level("WARNING", logger="bfs2.analytics.lineage"):
        assert resolve_lineage_json(tmp_path, "Position_S0") is None
    assert "b_tracked/stem_S0" in caplog.text


@pytest.mark.unit
def test_resolve_lineage_json_without_scene_takes_a_joined_run(tmp_path):
    """With no scene, the first scene's joined run answers, never an older run of it."""
    _write_run_folder(tmp_path / "tracked" / "a_tracked" / "stem_S0", "stem_S0", 1_000_000)
    _write_run_folder(tmp_path / "tracked" / "b_tracked" / "stem_S0", "stem_S0", 2_000_000)
    _write_run_folder(tmp_path / "tracked" / "a_tracked" / "stem_S1", "stem_S1", 1_000_000)

    expected = tmp_path / "tracked" / "b_tracked" / "stem_S0" / "tracking_data.json"
    assert resolve_lineage_json(tmp_path, None) == str(expected)


@pytest.mark.unit
def test_resolve_lineage_json_position_without_scene_token(tmp_path):
    """Follow-up 15: ``Pos1_C1``/``Pos1_C2`` are runs of position ``Pos1``; the newest one's JSON answers."""
    _write_run_folder(tmp_path / "tracked" / "Raw_tracked" / "Pos1_C1", "Pos1", 1_000_000)
    _write_run_folder(tmp_path / "tracked" / "Raw_tracked" / "Pos1_C2", "Pos1", 2_000_000)

    expected = tmp_path / "tracked" / "Raw_tracked" / "Pos1_C2" / "tracking_data.json"
    assert resolve_lineage_json(tmp_path, "Pos1") == str(expected)


def _write_features(root, scene_id: str) -> None:
    """A one-object features table for ``scene_id``, so a TrackDataStore can be built over ``root``."""
    import pandas as pd

    (root / "features").mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"scene_id": [scene_id], "timepoint": [0], "object_id": [1]}).to_parquet(
        root / "features" / "features.parquet"
    )


@pytest.mark.unit
def test_resolve_lineage_json_follows_a_store_rebuild_onto_a_newer_run(tmp_path):
    """Follow-up 6: the resolution was cached per (root, scene) for the life of the process.

    After a newer tracking run and a store rebuild, the store joined the new run's tracks while
    the lineage stayed on the old run's JSON until a restart. It now follows the runs the latest
    store joined: the old run until the rebuild, the new one after it.
    """
    from bfs2.analytics.track_data import TrackDataStore, discover_sources

    _write_features(tmp_path, "stem_S0")
    old = tmp_path / "tracked" / "a_tracked" / "stem_S0"
    new = tmp_path / "tracked" / "b_tracked" / "stem_S0"
    _write_run_folder(old, "stem_S0", 1_000_000)
    TrackDataStore(discover_sources(tmp_path), use_cache=False).close()
    assert resolve_lineage_json(tmp_path, "S0") == str(old / "tracking_data.json")

    _write_run_folder(new, "stem_S0", 2_000_000)
    # Not rebuilt yet: the store still joins the old run's track ids, and so does the lineage.
    assert resolve_lineage_json(tmp_path, "S0") == str(old / "tracking_data.json")

    TrackDataStore(discover_sources(tmp_path), use_cache=False).close()
    assert resolve_lineage_json(tmp_path, "S0") == str(new / "tracking_data.json")


@pytest.mark.unit
def test_resolve_lineage_json_skips_a_run_written_after_the_store_was_built(tmp_path):
    """A scene the store joined no LUT for gets no lineage from a run tracked after the build.

    The legacy scan excluded only the store's own LUT folders, so a newer ``stem_S1`` run
    (LUT and JSON) passed as a legacy folder and its lineage numbered tracks the store never
    joined. A legacy folder holding only a JSON still answers.
    """
    from bfs2.analytics.track_data import TrackDataStore, discover_sources

    _write_features(tmp_path, "stem_S0")
    _write_run_folder(tmp_path / "tracked" / "a_tracked" / "stem_S0", "stem_S0", 1_000_000)
    TrackDataStore(discover_sources(tmp_path), use_cache=False).close()

    _write_run_folder(tmp_path / "tracked" / "a_tracked" / "stem_S1", "stem_S1", 2_000_000)
    assert resolve_lineage_json(tmp_path, "S1") is None

    legacy = tmp_path / "tracked" / "a_tracked" / "stem_S2"
    legacy.mkdir()
    _write_tracking_json(legacy / "tracking_data.json", _LINEAR_GRAPH)
    assert resolve_lineage_json(tmp_path, "S2") == str(legacy / "tracking_data.json")


@pytest.mark.unit
def test_load_lineage_rereads_a_json_a_rerun_rewrote_in_place(tmp_path):
    """A re-run into the same folder rewrites tracking_data.json at the same path.

    The parse caches were keyed on the path alone, so the old graph and spans were served for
    the rest of the process. They are keyed on the file's mtime and size too.
    """
    from bfs2.analytics.track_data import TrackDataStore, discover_sources

    _write_features(tmp_path, "stem_S0")
    run = tmp_path / "tracked" / "a_tracked" / "stem_S0"
    _write_run_folder(run, "stem_S0", 1_000_000)
    TrackDataStore(discover_sources(tmp_path), use_cache=False).close()
    assert load_lineage(tmp_path, "S0") == {2: [1], 3: [2]}
    assert load_track_time_spans(tmp_path, "S0") == {1: (1, 1), 2: (1, 1), 3: (1, 1)}

    _write_tracking_json_with_times(run / "tracking_data.json", {4: [0, 3]})
    os.utime(run / "tracking_data.json", (2_000_000, 2_000_000))
    os.utime(run / "object_id_to_track_id.csv", (2_000_000, 2_000_000))
    TrackDataStore(discover_sources(tmp_path), use_cache=False).close()
    assert load_lineage(tmp_path, "S0") == {}
    assert load_track_time_spans(tmp_path, "S0") == {4: (0, 3)}


@pytest.mark.unit
def test_file_stamp_is_mtime_and_size_or_none(tmp_path):
    from bfs2.analytics.lineage import _file_stamp

    path = tmp_path / "tracking_data.json"
    path.write_text("{}", encoding="utf-8")
    os.utime(path, (1_000_000, 1_000_000))
    assert _file_stamp(str(path)) == (1_000_000 * 10**9, 2)
    assert _file_stamp(str(tmp_path / "missing.json")) is None
    assert _file_stamp(None) is None


@pytest.mark.unit
def test_load_lineage_parses_tracking_json(tmp_path):
    """load_lineage resolves the scene JSON and returns the child->parents graph."""
    scene_dir = tmp_path / "tracked" / "myrun_tracked" / "S1"
    scene_dir.mkdir(parents=True)
    _write_tracking_json(scene_dir / "tracking_data.json", _LINEAR_GRAPH)

    graph = load_lineage(tmp_path, "S1")
    assert graph == {2: [1], 3: [2]}


@pytest.mark.unit
def test_load_lineage_caches_parse_and_returns_fresh_copy(tmp_path, monkeypatch):
    """The lineage JSON is parsed ONCE then cached (the Data Viewer re-loads it on
    every dv-panels edit — uncached re-parsing was the multi-second update lag), and
    each call returns a fresh copy so a caller can't poison the cache."""
    import bfs2.analytics.lineage as lin
    import bfs2.visualization.napari_viewer as nv

    lin._load_lineage_cached.cache_clear()
    lin._resolve_lineage_json_cached.cache_clear()
    scene_dir = tmp_path / "tracked" / "myrun_tracked" / "S1"
    scene_dir.mkdir(parents=True)
    _write_tracking_json(scene_dir / "tracking_data.json", _LINEAR_GRAPH)

    calls = []
    real = nv.load_lineage_graph_from_json
    monkeypatch.setattr(nv, "load_lineage_graph_from_json", lambda p: calls.append(p) or real(p))

    g1 = lin.load_lineage(tmp_path, "S1")
    g2 = lin.load_lineage(tmp_path, "S1")
    assert g1 == {2: [1], 3: [2]} and g2 == g1
    assert len(calls) == 1  # parsed once; the second call hit the cache
    g1[2].append(999)  # mutate the returned copy
    assert lin.load_lineage(tmp_path, "S1")[2] == [1]  # cache unaffected


@pytest.mark.unit
def test_load_lineage_absent_returns_empty(tmp_path):
    """A project with no tracking JSON yields an empty graph."""
    assert load_lineage(tmp_path, "S0") == {}


def _write_tracking_json_with_times(path, spans: dict[int, list[int]]) -> None:
    """Write a tracking_data.json where each track has nuclei at the given times."""
    tracks = {str(tid): [{"timepoint": t, "centroid": [0.0, 0.0, 0.0]} for t in times] for tid, times in spans.items()}
    path.write_text(json.dumps({"tracks": tracks}))


@pytest.mark.unit
def test_load_track_time_spans_returns_min_max_per_track(tmp_path):
    """Each track's span is (min timepoint, max timepoint) across its nuclei."""
    scene_dir = tmp_path / "tracked" / "myrun_tracked" / "S0"
    scene_dir.mkdir(parents=True)
    _write_tracking_json_with_times(scene_dir / "tracking_data.json", {1: [0, 1, 2], 2: [3, 5, 4]})

    spans = load_track_time_spans(tmp_path, "S0")
    assert spans == {1: (0, 2), 2: (3, 5)}


@pytest.mark.unit
def test_load_track_time_spans_absent_returns_empty(tmp_path):
    """No tracking JSON yields an empty span map (figure falls back to generation)."""
    assert load_track_time_spans(tmp_path, "S0") == {}


# --- F50/F51: lineage node volume + division conservation in hover ---------


def _node_trace(fig):
    """Return the node-marker trace (the one carrying customdata track ids)."""
    return next(t for t in fig.data if getattr(t, "customdata", None) is not None)


@pytest.mark.unit
def test_build_lineage_tree_figure_volumes_in_node_customdata():
    """F50: a per-track volume lands in node customdata[1] (customdata[0] stays track id)."""
    volumes = {10: 100.0, 11: 60.0, 12: 55.0}
    fig = build_lineage_tree_figure(_DIVISION_GRAPH, volumes=volumes)
    node = _node_trace(fig)
    vol_by_id = {int(row[0]): row[1] for row in node.customdata}
    assert vol_by_id == {10: 100.0, 11: 60.0, 12: 55.0}
    # customdata[0] is still the track id (selection contract).
    assert {int(row[0]) for row in node.customdata} == {10, 11, 12}


@pytest.mark.unit
def test_build_lineage_tree_figure_volume_in_node_hover():
    """F50: the node hover text shows the volume in µm³ for tracks with a volume."""
    fig = build_lineage_tree_figure(_DIVISION_GRAPH, volumes={10: 100.0, 11: 60.0, 12: 55.0})
    node = _node_trace(fig)
    hover_by_id = dict(zip(sorted({10, 11, 12}), node.hovertext))
    assert "volume=100 µm³" in hover_by_id[10]
    assert "Track 10" in hover_by_id[10]


@pytest.mark.unit
def test_build_lineage_tree_figure_absent_volume_shows_only_track_id():
    """F50: a node without a volume shows only the track id (no 'volume=None' text)."""
    # Only track 10 has a volume; 11 and 12 do not.
    fig = build_lineage_tree_figure(_DIVISION_GRAPH, volumes={10: 100.0})
    node = _node_trace(fig)
    hover_by_id = dict(zip(sorted({10, 11, 12}), node.hovertext))
    vol_by_id = {int(row[0]): row[1] for row in node.customdata}
    # No volume -> customdata[1] is None and no 'volume=' substring in hover.
    assert vol_by_id[11] is None
    assert "volume" not in hover_by_id[11]
    assert "None" not in hover_by_id[11]
    assert hover_by_id[11] == "Track 11"


@pytest.mark.unit
def test_build_lineage_tree_figure_conservation_in_parent_hover():
    """F51: a parent's hover names the REAL daughter track ids (not 'D1+D2')."""
    fig = build_lineage_tree_figure(
        _DIVISION_GRAPH,
        volumes={10: 100.0, 11: 60.0, 12: 55.0},
        conservation={10: 1.15},
    )
    node = _node_trace(fig)
    hover_by_id = dict(zip(sorted({10, 11, 12}), node.hovertext))
    assert "vol conservation (T11+T12)/T10 = 1.15" in hover_by_id[10]
    # Daughters carry no conservation entry, so no conservation text on them.
    assert "conservation" not in hover_by_id[11]
    assert "conservation" not in hover_by_id[12]


@pytest.mark.unit
def test_build_lineage_tree_figure_node_hover_includes_timepoint():
    """The node hover shows the track's (first) timepoint when time spans are known."""
    fig = build_lineage_tree_figure(
        _DIVISION_GRAPH,
        volumes={10: 100.0},
        time_spans={10: (0, 5), 11: (6, 10), 12: (6, 12)},
    )
    node = _node_trace(fig)
    hover_by_id = dict(zip(sorted({10, 11, 12}), node.hovertext))
    assert "timepoint = 0" in hover_by_id[10]
    assert "timepoint = 6" in hover_by_id[11]


@pytest.mark.unit
def test_build_lineage_tree_figure_parent_end_node_marker():
    """A dividing parent gets a SECOND (end) marker at its last timepoint carrying the
    pre-division volume + real-daughter conservation, so the volume just before
    division is hoverable."""
    fig = build_lineage_tree_figure(
        _DIVISION_GRAPH,
        volumes={10: 100.0, 11: 60.0, 12: 55.0},
        conservation={10: 1.15},
        predivision_volumes={10: 100.0},
        time_spans={10: (0, 5), 11: (6, 10), 12: (6, 12)},
    )
    # The END trace is the markers-only (no text) customdata trace; the TOP trace is
    # markers+text. Find the END trace and confirm it carries the parent-end hover.
    end_traces = [
        t for t in fig.data if getattr(t, "customdata", None) is not None and getattr(t, "mode", "") == "markers"
    ]
    assert end_traces, "expected a parent-end marker trace"
    end = end_traces[0]
    end_by_id = {int(row[0]): hov for row, hov in zip(end.customdata, end.hovertext)}
    assert 10 in end_by_id
    assert "timepoint = 5" in end_by_id[10]  # parent's LAST timepoint
    assert "volume before division" in end_by_id[10]
    assert "(T11+T12)/T10" in end_by_id[10]


# --- F59: dividing parent's pre-division volume in its node hover -----------


@pytest.mark.unit
def test_build_lineage_tree_figure_predivision_volume_in_parent_hover():
    """F59: a dividing parent's hover shows its volume just before division."""
    fig = build_lineage_tree_figure(
        _DIVISION_GRAPH,
        predivision_volumes={10: 100.0},
    )
    node = _node_trace(fig)
    hover_by_id = dict(zip(sorted({10, 11, 12}), node.hovertext))
    # The dividing parent shows its pre-division (last-frame) volume.
    assert "volume before division = 100 µm³" in hover_by_id[10]
    # Daughters carry no pre-division entry, so no such text on them.
    assert "volume before division" not in hover_by_id[11]
    assert "volume before division" not in hover_by_id[12]


@pytest.mark.unit
def test_build_lineage_tree_figure_no_predivision_volume_omits_text():
    """F59: without predivision_volumes no node shows the pre-division line."""
    fig = build_lineage_tree_figure(_DIVISION_GRAPH)
    node = _node_trace(fig)
    for hover in node.hovertext:
        assert "volume before division" not in hover


# --- F55: persistent visible track-id labels --------------------------------


@pytest.mark.unit
def test_build_lineage_tree_figure_nodes_render_track_id_as_text():
    """F55: node markers use 'markers+text' mode with the track id as visible text."""
    fig = build_lineage_tree_figure(_DIVISION_GRAPH)
    node = _node_trace(fig)
    assert "text" in str(node.mode)
    assert set(node.text) == {"10", "11", "12"}


# --- F54: lineage Y axis in the selected time units -------------------------


@pytest.mark.unit
def test_build_lineage_tree_figure_minutes_scales_y_and_labels():
    """F54: minutes scales timepoint Y spans by the interval and labels 'Time (min)'."""
    spans = {10: (0, 3), 11: (4, 8), 12: (4, 6)}
    fig = build_lineage_tree_figure(_DIVISION_GRAPH, time_spans=spans, x_time_unit="minutes", x_time_interval_min=2.0)
    assert fig.layout.yaxis.title.text == "Time (min)"
    # The figure's framed Y range scales by the interval vs the frames default.
    frames = build_lineage_tree_figure(_DIVISION_GRAPH, time_spans=spans)
    f_hi, _ = frames.layout.yaxis.range
    m_hi, _ = fig.layout.yaxis.range
    assert m_hi == pytest.approx(f_hi * 2.0)


@pytest.mark.unit
def test_build_lineage_tree_figure_hours_scales_y_and_labels():
    """F54: hours scales timepoint Y by interval/60 and labels 'Time (h)'."""
    spans = {10: (0, 30), 11: (40, 80), 12: (40, 60)}
    fig = build_lineage_tree_figure(_DIVISION_GRAPH, time_spans=spans, x_time_unit="hours", x_time_interval_min=30.0)
    assert fig.layout.yaxis.title.text == "Time (h)"
    frames = build_lineage_tree_figure(_DIVISION_GRAPH, time_spans=spans)
    f_hi, _ = frames.layout.yaxis.range
    h_hi, _ = fig.layout.yaxis.range
    # interval 30 min/frame -> hours factor = 30/60 = 0.5.
    assert h_hi == pytest.approx(f_hi * 0.5)


@pytest.mark.unit
def test_build_lineage_tree_figure_frames_default_keeps_timepoint_label():
    """F54: the default (frames) keeps the 'Timepoint' axis and unscaled Y."""
    spans = {10: (0, 3), 11: (4, 8), 12: (4, 6)}
    fig = build_lineage_tree_figure(_DIVISION_GRAPH, time_spans=spans)
    assert fig.layout.yaxis.title.text == "Timepoint"
    # No interval -> minutes request still falls back to frames (no scaling).
    no_interval = build_lineage_tree_figure(_DIVISION_GRAPH, time_spans=spans, x_time_unit="minutes")
    assert no_interval.layout.yaxis.title.text == "Timepoint"
    assert list(no_interval.layout.yaxis.range) == list(fig.layout.yaxis.range)


# --- V5-REVIEW-MED2: click-to-zoom frames EXACTLY the focus set -------------

# Parent 1 divides into 2 and 3; 2 divides into 4,5; 3 divides into 6,7.
_TWO_GEN_GRAPH = {2: [1], 3: [1], 4: [2], 5: [2], 6: [3], 7: [3]}


@pytest.mark.unit
def test_exact_tracks_bounds_does_not_expand_to_siblings():
    """exact_tracks_bounds frames the passed set verbatim (no subtree re-expansion).

    Click on 2's group = {1, 2, 4, 5}; subtree_for_tracks would re-expand this to
    include 3 (parent 1's OTHER daughter), widening the frame. The exact bounds
    must cover the passed nodes WITHOUT widening to node 3's subtree.
    """
    focus = [1, 2, 4, 5]
    # subtree_for_tracks DOES pull in 3 — the over-framing we must avoid.
    assert 3 in subtree_for_tracks(_TWO_GEN_GRAPH, focus)

    exact = exact_tracks_bounds(_TWO_GEN_GRAPH, focus)
    union = union_subtree_bounds(_TWO_GEN_GRAPH, focus)  # re-expands via subtree_for_tracks
    assert exact is not None and union is not None
    ex_min, ex_max, _, _ = exact
    un_min, un_max, _, _ = union

    pos = lineage_layout(_TWO_GEN_GRAPH)
    # Every passed node is inside the exact frame.
    for node in focus:
        assert ex_min <= pos[node][0] <= ex_max
    # The exact frame is strictly narrower than the re-expanded union frame: it
    # does NOT widen to include node 3's subtree (6 at X=2.0, 7 at X=3.0).
    assert ex_max < un_max
    assert pos[7][0] > ex_max  # node 3's far daughter is outside the exact frame


@pytest.mark.unit
def test_build_lineage_tree_figure_focus_tracks_frames_exact_set_no_sibling():
    """V5-REVIEW-MED2: focus_tracks frames EXACTLY the passed set, not a sibling subtree.

    graph {2:[1],3:[1],4:[2],5:[2],6:[3],7:[3]}, focus {1,2,4,5} must frame
    exactly {1,2,4,5} and NOT pull in 3 (the parent's other daughter subtree).
    """
    fig = build_lineage_tree_figure(_TWO_GEN_GRAPH, focus_tracks=[1, 2, 4, 5])
    x_min, x_max = fig.layout.xaxis.range
    pos = lineage_layout(_TWO_GEN_GRAPH)
    for node in (1, 2, 4, 5):
        assert x_min <= pos[node][0] <= x_max
    # The figure frames the EXACT set, not the re-expanded union: its x_max matches
    # exact_tracks_bounds and stays inside the union (re-expanded) x_max.
    exact = exact_tracks_bounds(_TWO_GEN_GRAPH, [1, 2, 4, 5])
    union = union_subtree_bounds(_TWO_GEN_GRAPH, [1, 2, 4, 5])
    assert exact is not None and union is not None
    assert x_max == pytest.approx(exact[1])
    assert x_max < union[1]
    # Node 3's far daughter (7) is outside the framed window — no over-framing.
    assert pos[7][0] > x_max


# --- F58: fit_focus toggles whether explicit axis ranges are forced ---------


@pytest.mark.unit
def test_build_lineage_tree_figure_fit_focus_false_omits_axis_ranges():
    """F58: fit_focus=False leaves NO explicit X/Y range (uirevision governs zoom)."""
    fig = build_lineage_tree_figure(_FOREST_GRAPH, focus_tracks=[11], fit_focus=False)
    assert fig.layout.xaxis.range is None
    assert fig.layout.yaxis.range is None
    # uirevision is still set either way so manual pan/zoom persists across reruns.
    fig2 = build_lineage_tree_figure(_FOREST_GRAPH, uirevision="rev-1", fit_focus=False)
    assert fig2.layout.uirevision == "rev-1"


@pytest.mark.unit
def test_build_lineage_tree_figure_fit_focus_true_sets_axis_ranges():
    """F58: fit_focus=True (default) pins the focus bounds as explicit ranges."""
    bounds = exact_tracks_bounds(_FOREST_GRAPH, [11])
    assert bounds is not None
    x_min, x_max, y_min, y_max = bounds

    fig = build_lineage_tree_figure(_FOREST_GRAPH, focus_tracks=[11], fit_focus=True)
    assert list(fig.layout.xaxis.range) == [x_min, x_max]
    # Y is drawn reversed: range is [high, low].
    assert list(fig.layout.yaxis.range) == [y_max, y_min]
    assert fig.layout.yaxis.autorange is None


@pytest.mark.unit
def test_load_frame_statistics_reads_sibling_csv(tmp_path):
    """load_frame_statistics reads frame_statistics.csv beside the tracking JSON."""
    from bfs2.analytics.lineage import load_frame_statistics

    scene_dir = tmp_path / "tracked" / "myrun_tracked" / "S0"
    scene_dir.mkdir(parents=True)
    _write_tracking_json(scene_dir / "tracking_data.json", {2: [1]})
    (scene_dir / "frame_statistics.csv").write_text(
        "timepoint,new_object_count,lost_object_count,split_object_count,"
        "merged_object_count,merged_object_ids,total_objects\n"
        "1,5,0,0,0,,5\n2,1,2,3,4,12;13,6\n"
    )
    rows = load_frame_statistics(tmp_path, "Position_S0")
    assert len(rows) == 2
    assert rows[1]["merged_object_ids"] == "12;13"


@pytest.mark.unit
def test_load_frame_statistics_absent_returns_empty(tmp_path):
    from bfs2.analytics.lineage import load_frame_statistics

    assert load_frame_statistics(tmp_path, "S0") == []


# --- Full lineage tree (the Data Viewer's "Full tree" view) -----------------

# An organoid grown from ONE founder: 1 -> 2,3 -> 4..7 -> 8..15 (child -> [parent]).
_ORGANOID_GRAPH = {c: [c // 2] for c in range(2, 16)}
_ORGANOID_TREE = list(range(1, 16))
# A second, unrelated founder tree: 100 -> 101,102 -> 103 (from 101).
_SECOND_TREE_GRAPH = {101: [100], 102: [100], 103: [101]}


@pytest.mark.unit
def test_lineage_tree_group_leaf_returns_whole_founder_tree():
    """Clicking a leaf selects the founder and every descendant, not just the parent."""
    assert lineage_tree_group(_ORGANOID_GRAPH, [13]) == _ORGANOID_TREE


@pytest.mark.unit
def test_lineage_tree_group_internal_node_returns_whole_founder_tree():
    """An internal node (generation 2) also yields the full tree, siblings' clades included."""
    assert lineage_tree_group(_ORGANOID_GRAPH, [5]) == _ORGANOID_TREE


@pytest.mark.unit
def test_lineage_tree_group_root_returns_whole_founder_tree():
    """The founder itself (only ever a parent, never a graph key) yields its tree."""
    assert lineage_tree_group(_ORGANOID_GRAPH, [1]) == _ORGANOID_TREE


@pytest.mark.unit
def test_lineage_tree_group_never_pulls_an_unrelated_tree():
    """With two founders, a track in tree A selects tree A only, and vice versa."""
    forest = {**_ORGANOID_GRAPH, **_SECOND_TREE_GRAPH}
    assert lineage_tree_group(forest, [13]) == _ORGANOID_TREE
    assert lineage_tree_group(forest, [103]) == [100, 101, 102, 103]
    # A lasso spanning both trees selects both.
    assert lineage_tree_group(forest, [13, 102]) == [*_ORGANOID_TREE, 100, 101, 102, 103]


@pytest.mark.unit
def test_lineage_tree_group_unknown_track_returns_itself():
    """A track with no lineage (absent from the graph) yields just itself."""
    assert lineage_tree_group(_ORGANOID_GRAPH, [999]) == [999]


@pytest.mark.unit
def test_lineage_tree_group_deep_chain_is_iterative():
    """A 100k-generation chain resolves without recursion (no RecursionError)."""
    chain = {c: [c - 1] for c in range(1, 100_000)}
    group = lineage_tree_group(chain, [99_999])
    assert len(group) == 100_000 and group[0] == 0


@pytest.mark.unit
def test_lineage_ancestors_is_the_path_back_to_the_founder():
    """A leaf's ancestry is itself plus each ancestor up to the root — no siblings."""
    assert lineage_ancestors(_ORGANOID_GRAPH, [13]) == [1, 3, 6, 13]
    assert lineage_ancestors(_ORGANOID_GRAPH, [1]) == [1]


@pytest.mark.unit
def test_lineage_subgraph_keeps_only_the_tree_and_its_root():
    """The restricted graph keys every kept track (the root maps to []) and drops others."""
    forest = {**_ORGANOID_GRAPH, **_SECOND_TREE_GRAPH}
    sub = lineage_subgraph(forest, [100, 101, 102, 103])
    assert sub == {100: [], 101: [100], 102: [100], 103: [101]}
    assert set(lineage_layout(sub)) == {100, 101, 102, 103}
    # A lone track still lays out as one node.
    assert lineage_subgraph(forest, [999]) == {999: []}


@pytest.mark.unit
def test_build_lineage_tree_figure_path_tracks_overlays_the_ancestry():
    """path_tracks adds one accent line overlay and enlarges exactly the path's markers."""
    base = build_lineage_tree_figure(_ORGANOID_GRAPH, focus_tracks=_ORGANOID_TREE)
    fig = build_lineage_tree_figure(_ORGANOID_GRAPH, focus_tracks=_ORGANOID_TREE, path_tracks=[1, 3, 6, 13])
    assert len(fig.data) == len(base.data) + 1
    line_traces = [t for t in fig.data if t.mode == "lines"]
    overlay = line_traces[-1]
    assert overlay.line.width > max(t.line.width for t in base.data if t.mode == "lines")
    # 4 bars (3 points each) + 3 path connectors (4 points each).
    assert len(overlay.x) == 4 * 3 + 3 * 4
    node = _node_trace(fig)
    size_by_id = {int(row[0]): size for row, size in zip(node.customdata, node.marker.size, strict=True)}
    assert {n for n, size in size_by_id.items() if size > 12} == {1, 3, 6, 13}
    # No path -> markers keep the scalar default size.
    assert _node_trace(base).marker.size == 12
