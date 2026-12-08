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

from bfs2.tracking.geff_export import _order_props_metadata, tracking_data_to_digraph, write_geff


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


def _three_frame_tracking_data() -> dict:
    """One track across acquisition timepoints 100-102, dividing into two daughters at 103."""
    parent = [
        {"timepoint": tp, "object_id": 5, "centroid": [2.0, 10.0, 20.0], "track_id": 1, "parent_id": None}
        for tp in (100, 101, 102)
    ]
    daughters = {
        str(tid): [
            {
                "timepoint": 103,
                "object_id": oid,
                "centroid": [2.0, 10.0, 20.0 + oid],
                "track_id": tid,
                "parent_id": 1,
                "parent_image_number": 102,
                "parent_object_number": 5,
            }
        ]
        for tid, oid in ((2, 6), (3, 7))
    }
    return {"tracks": {"1": parent, **daughters}}


@pytest.mark.unit
def test_tracking_data_to_digraph_frame_timepoints_reindexes_to_frame_order():
    """A splat stack starts at frame 0, so node t must be the frame index, not T100."""
    graph = tracking_data_to_digraph(_three_frame_tracking_data(), frame_timepoints=[103, 100, 101, 102])

    frames = sorted((d["timepoint"], d["t"]) for _, d in graph.nodes(data=True))
    assert frames == [(100, 0), (101, 1), (102, 2), (103, 3), (103, 3)]
    assert [n for n in graph.nodes if graph.out_degree(n) == 2]  # the division survives


@pytest.mark.unit
def test_tracking_data_to_digraph_frame_timepoints_drops_unfitted_detections_and_edges():
    """Detections outside the fitted frames go, and so do the edges that touched them."""
    graph = tracking_data_to_digraph(_three_frame_tracking_data(), frame_timepoints=[100, 101])

    assert graph.number_of_nodes() == 2
    assert graph.number_of_edges() == 1
    assert sorted(d["t"] for _, d in graph.nodes(data=True)) == [0, 1]


@pytest.mark.unit
def test_tracking_data_to_digraph_without_frame_timepoints_keeps_acquisition_timepoints():
    graph = tracking_data_to_digraph(_three_frame_tracking_data())

    assert sorted({d["t"] for _, d in graph.nodes(data=True)}) == [100, 101, 102, 103]
    assert all("timepoint" not in d for _, d in graph.nodes(data=True))


@pytest.mark.unit
def test_tracking_data_to_digraph_voxel_space_keeps_voxel_coordinates():
    graph = tracking_data_to_digraph(
        _three_frame_tracking_data(), voxel_xy_um=0.5, voxel_z_um=2.0, coordinate_space="voxel"
    )

    _, data = next(iter(graph.nodes(data=True)))
    assert (data["z"], data["y"], data["x"]) == (2.0, 10.0, 20.0)


@pytest.mark.unit
def test_write_geff_voxel_space_records_voxel_size_as_axis_scale(tmp_path):
    """luxar's read_geff multiplies positions by each axis' scale to get micrometers."""
    pytest.importorskip("geff")
    import zarr

    out = write_geff(
        _three_frame_tracking_data(),
        tmp_path / "tracks.geff",
        voxel_xy_um=0.5,
        voxel_z_um=2.0,
        coordinate_space="voxel",
        frame_timepoints=[100, 101, 102, 103],
    )

    group = zarr.open_group(str(out), mode="r")
    axes = {ax["name"]: ax for ax in dict(group.attrs)["geff"]["axes"]}
    assert (axes["z"]["scale"], axes["y"]["scale"], axes["x"]["scale"]) == (2.0, 0.5, 0.5)
    # geff: `unit` is the STORED unit, `scaled_unit` the unit after `scale`.
    assert [axes[a]["unit"] for a in "zyx"] == ["pixel"] * 3
    assert [axes[a]["scaled_unit"] for a in "zyx"] == ["micrometer"] * 3
    z = group["nodes/props/z/values"][:]
    assert float(z[0]) * axes["z"]["scale"] == pytest.approx(4.0)  # 2 voxels x 2 um
    assert sorted(set(group["nodes/props/t/values"][:].tolist())) == [0, 1, 2, 3]


@pytest.mark.unit
def test_tracking_data_to_digraph_warns_when_a_skipped_detection_breaks_a_track(caplog):
    """A malformed centroid used to raise KeyError; now it is dropped, so it must be visible."""
    data = _three_frame_tracking_data()
    data["tracks"]["1"][1]["centroid"] = [1.0, 2.0]

    with caplog.at_level("WARNING", logger="bfs2.tracking.geff_export"):
        graph = tracking_data_to_digraph(data)

    assert graph.number_of_nodes() == 4
    assert "dropped 2 edge(s)" in caplog.text


@pytest.mark.unit
def test_tracking_data_to_digraph_warns_when_a_division_parent_track_is_missing(caplog):
    """Older tracking outputs (before #764/#780) can name a parent track that is not in the file."""
    data = _division_tracking_data()
    del data["tracks"]["1"]

    with caplog.at_level("WARNING", logger="bfs2.tracking.geff_export"):
        graph = tracking_data_to_digraph(data)

    assert graph.number_of_edges() == 1  # daughter 2's own link; no parent edges
    assert "division edges of 1 parent track(s) that are not in tracking_data: [1]" in caplog.text


@pytest.mark.unit
def test_tracking_data_to_digraph_unfitted_parent_counts_as_a_dropped_edge_not_a_missing_track(caplog):
    with caplog.at_level("INFO", logger="bfs2.tracking.geff_export"):
        tracking_data_to_digraph(_three_frame_tracking_data(), frame_timepoints=[103])

    assert "not in tracking_data" not in caplog.text
    assert "dropped 4 edge(s)" in caplog.text


@pytest.mark.unit
def test_tracking_data_to_digraph_subset_drop_is_not_a_warning(caplog):
    with caplog.at_level("INFO", logger="bfs2.tracking.geff_export"):
        tracking_data_to_digraph(_three_frame_tracking_data(), frame_timepoints=[100, 101])

    records = [r for r in caplog.records if "dropped" in r.getMessage()]
    assert records and all(r.levelname == "INFO" for r in records)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("space", "units", "scales", "scaled"),
    [
        (
            "voxel",
            ["frame", "pixel", "pixel", "pixel"],
            [None, 2.0, 0.5, 0.5],
            [None, "micrometer", "micrometer", "micrometer"],
        ),
        ("physical", ["frame", "micrometer", "micrometer", "micrometer"], None, None),
    ],
)
def test_write_geff_passes_axis_metadata_for_each_space(tmp_path, monkeypatch, space, units, scales, scaled):
    """CI installs no geff, so the real round-trip skips there; this pins what write_geff hands it."""
    import sys
    import types

    import zarr

    calls = {}

    def fake_write(graph, store, **kw):
        calls.update(kw, graph=graph)
        zarr.open_group(store, mode="w", zarr_format=2).attrs["geff"] = {}  # write_geff reopens the store

    fake = types.ModuleType("geff")
    fake.write = fake_write  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "geff", fake)

    write_geff(
        _three_frame_tracking_data(),
        tmp_path / "t.geff",
        voxel_xy_um=0.5,
        voxel_z_um=2.0,
        coordinate_space=space,
        frame_timepoints=[100, 101, 102, 103],
    )

    assert calls["axis_units"] == units
    assert calls["axis_scales"] == scales
    assert calls["scaled_units"] == scaled
    assert sorted({d["t"] for _, d in calls["graph"].nodes(data=True)}) == [0, 1, 2, 3]


def _props_order(store, key="node_props_metadata"):
    """The property names of a geff store's metadata, in the order they are written on disk.

    Read through zarr: the attributes are in ``.zattrs`` in a zarr v2 store and in
    ``zarr.json`` in a v3 one, and geff's default format differs between its releases.
    """
    import zarr

    return list(zarr.open_group(str(store), mode="r").attrs["geff"][key])


@pytest.mark.unit
def test_order_props_metadata_writes_property_entries_in_name_order(tmp_path):
    """geff lists properties from a set; the store must not depend on the hash seed's order."""
    import zarr

    store = tmp_path / "t.geff"
    group = zarr.open_group(str(store), mode="w", zarr_format=2)
    group.attrs["geff"] = {
        "geff_version": "1.2",
        "node_props_metadata": {"y": {"dtype": "float64"}, "t": {"dtype": "int64"}, "area": {"dtype": "int64"}},
        "edge_props_metadata": {"w": {"dtype": "float64"}, "a": {"dtype": "float64"}},
    }

    _order_props_metadata(store)

    assert _props_order(store) == ["area", "t", "y"]
    assert _props_order(store, "edge_props_metadata") == ["a", "w"]
    meta = dict(zarr.open_group(str(store), mode="r").attrs["geff"])
    assert meta["geff_version"] == "1.2"
    assert meta["node_props_metadata"]["t"] == {"dtype": "int64"}


@pytest.mark.unit
def test_write_geff_orders_the_property_metadata(tmp_path, monkeypatch):
    """CI installs no geff: a stand-in writes the metadata in a scrambled order, as a set can."""
    import sys
    import types

    import zarr

    def fake_write(graph, store, **kw):
        names = sorted({k for _, d in graph.nodes(data=True) for k in d}, reverse=True)
        zarr.open_group(store, mode="w", zarr_format=2).attrs["geff"] = {
            "node_props_metadata": {name: {"identifier": name} for name in names}
        }

    fake = types.ModuleType("geff")
    fake.write = fake_write  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "geff", fake)

    out = write_geff(_three_frame_tracking_data(), tmp_path / "t.geff", voxel_xy_um=0.5, voxel_z_um=2.0)

    order = _props_order(out)
    assert len(order) > 2
    assert order == sorted(order)


@pytest.mark.unit
def test_write_geff_property_metadata_is_in_name_order_with_real_geff(tmp_path):
    """With eight properties a set comes out in name order about once in 40,000 seeds."""
    pytest.importorskip("geff")
    out = write_geff(_division_tracking_data(), tmp_path / "tracking_graph.geff", voxel_xy_um=0.5, voxel_z_um=2.0)

    order = _props_order(out)
    assert len(order) >= 6
    assert order == sorted(order)
