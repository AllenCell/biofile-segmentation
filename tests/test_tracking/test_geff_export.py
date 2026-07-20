"""Unit tests for bfs2.tracking.geff_export.

Covers the conversion of a BFS ``tracking_data`` dict (the ``tracking_data.json``
shape) into a geff spatial-graph:

- ``tracking_data_to_digraph`` builds one node per detection, within-track edges
  between consecutive detections, and a parent -> daughter edge at a division
  (so the dividing node has two successors),
- coordinates are scaled to micrometers when voxel sizes are given and left as
  raw pixels otherwise (anisotropy preserved: z uses ``voxel_z_um``),
- ``write_geff`` round-trips through a real geff store and back via
  ``geff.read`` with matching node/edge counts.
"""

from __future__ import annotations

import pytest

from bfs2.tracking.geff_export import tracking_data_to_digraph, write_geff


def _division_tracking_data() -> dict:
    """A parent track (1) that divides into two daughters (2, 3) at t=2.

    Parent has detections at t=0,1,2 (object_ids 10,11,12). Each daughter starts
    at t=3 with parent linkage back to the parent's t=2 detection (object 12).
    """
    return {
        "tracks": {
            "1": [
                {
                    "timepoint": 0,
                    "object_id": 10,
                    "centroid": [1.0, 2.0, 3.0],
                    "track_id": 1,
                    "area": 100,
                    "volume_um3": 0.1,
                    "parent_id": None,
                },
                {
                    "timepoint": 1,
                    "object_id": 11,
                    "centroid": [1.1, 2.1, 3.1],
                    "track_id": 1,
                    "area": 100,
                    "volume_um3": 0.1,
                    "parent_id": None,
                },
                {
                    "timepoint": 2,
                    "object_id": 12,
                    "centroid": [1.2, 2.2, 3.2],
                    "track_id": 1,
                    "area": 100,
                    "volume_um3": 0.1,
                    "parent_id": None,
                },
            ],
            "2": [
                {
                    "timepoint": 3,
                    "object_id": 20,
                    "centroid": [1.3, 2.3, 3.3],
                    "track_id": 2,
                    "area": 60,
                    "volume_um3": 0.05,
                    "parent_id": 1,
                    "parent_image_number": 2,
                    "parent_object_number": 12,
                },
                {
                    "timepoint": 4,
                    "object_id": 21,
                    "centroid": [1.4, 2.4, 3.4],
                    "track_id": 2,
                    "area": 60,
                    "volume_um3": 0.05,
                    "parent_id": None,
                },
            ],
            "3": [
                {
                    "timepoint": 3,
                    "object_id": 30,
                    "centroid": [9.0, 8.0, 7.0],
                    "track_id": 3,
                    "area": 60,
                    "volume_um3": 0.05,
                    "parent_id": 1,
                    "parent_image_number": 2,
                    "parent_object_number": 12,
                },
            ],
        },
        "next_track_id": 4,
    }


@pytest.mark.unit
def test_tracking_data_to_digraph_nodes_and_division():
    """Graph has one node per detection and the division node has 2 successors."""
    data = _division_tracking_data()
    graph = tracking_data_to_digraph(data, voxel_xy_um=None, voxel_z_um=None)

    # 3 (track 1) + 2 (track 2) + 1 (track 3) = 6 detections.
    assert graph.number_of_nodes() == 6

    # Within-track edges: 2 (track1) + 1 (track2) + 0 (track3) = 3,
    # plus 2 division edges (parent -> each daughter) = 5.
    assert graph.number_of_edges() == 5

    # Find the parent's t=2 detection (seg_id 12) and assert it divides.
    parent_node = next(n for n, d in graph.nodes(data=True) if d["seg_id"] == 12)
    successors = list(graph.successors(parent_node))
    assert len(successors) == 2
    daughter_seg_ids = {graph.nodes[s]["seg_id"] for s in successors}
    assert daughter_seg_ids == {20, 30}


@pytest.mark.unit
def test_tracking_data_to_digraph_scales_to_micrometers():
    """Voxel sizes scale coordinates; z and xy scale independently (anisotropy)."""
    data = _division_tracking_data()
    graph = tracking_data_to_digraph(data, voxel_xy_um=0.5, voxel_z_um=2.0)

    node = next(n for n, d in graph.nodes(data=True) if d["seg_id"] == 10)
    attrs = graph.nodes[node]
    # centroid [z, y, x] = [1.0, 2.0, 3.0]
    assert attrs["z"] == pytest.approx(1.0 * 2.0)
    assert attrs["y"] == pytest.approx(2.0 * 0.5)
    assert attrs["x"] == pytest.approx(3.0 * 0.5)


@pytest.mark.unit
def test_tracking_data_to_digraph_keeps_pixels_without_voxel_sizes():
    """Without voxel sizes, raw pixel coordinates are preserved."""
    data = _division_tracking_data()
    graph = tracking_data_to_digraph(data, voxel_xy_um=None, voxel_z_um=None)

    node = next(n for n, d in graph.nodes(data=True) if d["seg_id"] == 10)
    attrs = graph.nodes[node]
    assert (attrs["z"], attrs["y"], attrs["x"]) == (1.0, 2.0, 3.0)


@pytest.mark.unit
def test_write_geff_roundtrips(tmp_path):
    """write_geff produces a store that geff.read loads with matching topology."""
    geff = pytest.importorskip("geff")
    data = _division_tracking_data()
    out = write_geff(data, tmp_path / "tracking_graph.geff", voxel_xy_um=0.5, voxel_z_um=2.0)
    assert out.exists()

    graph, meta = geff.read(str(out), backend="networkx")
    assert graph.number_of_nodes() == 6
    assert graph.number_of_edges() == 5

    # Axis metadata: time + 3 micrometer space axes.
    axes = {a.name: (a.type, a.unit) for a in meta.axes}
    assert axes["t"][0] == "time"
    assert axes["x"] == ("space", "micrometer")


@pytest.mark.unit
def test_tracking_data_to_digraph_missing_exact_parent_linkage_uses_parent_track_last_detection():
    """A daughter without exact parent linkage links to the parent's last detection.

    When `parent_image_number`/`parent_object_number` are absent, _resolve_parent_node
    falls back to looking up the parent track (by `parent_id`) and connecting from its
    latest detection.
    """
    data = {
        "tracks": {
            "1": [
                {
                    "timepoint": 0,
                    "object_id": 10,
                    "centroid": [1.0, 2.0, 3.0],
                    "track_id": 1,
                    "area": 100,
                    "volume_um3": 0.1,
                    "parent_id": None,
                },
                {
                    "timepoint": 1,
                    "object_id": 11,
                    "centroid": [1.1, 2.1, 3.1],
                    "track_id": 1,
                    "area": 100,
                    "volume_um3": 0.1,
                    "parent_id": None,
                },
            ],
            "2": [
                # Daughter has parent_id but NO parent_image_number/parent_object_number.
                {
                    "timepoint": 2,
                    "object_id": 20,
                    "centroid": [1.2, 2.2, 3.2],
                    "track_id": 2,
                    "area": 60,
                    "volume_um3": 0.05,
                    "parent_id": 1,
                },
            ],
        },
        "next_track_id": 3,
    }
    graph = tracking_data_to_digraph(data, voxel_xy_um=None, voxel_z_um=None)

    parent_last = next(n for n, d in graph.nodes(data=True) if d["seg_id"] == 11)
    daughter = next(n for n, d in graph.nodes(data=True) if d["seg_id"] == 20)
    assert graph.has_edge(parent_last, daughter)
    # The earlier parent detection (seg_id 10) is not the division source.
    parent_first = next(n for n, d in graph.nodes(data=True) if d["seg_id"] == 10)
    assert not graph.has_edge(parent_first, daughter)
