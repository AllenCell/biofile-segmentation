"""Export nucleus tracking results to geff (Graph Exchange File Format).

geff is a Zarr-based standard for spatial graphs from the Live Image Tracking
Tools group (https://liveimagetrackingtools.org/geff/). Exporting BFS lineage
graphs to geff lets them flow into the wider cell-tracking ecosystem
(motile, napari tracking, Trackmate interop).

The converter operates on the same ``tracking_data`` dict that
``NucleusTracker.save_tracking_data`` writes to ``tracking_data.json``
(see ``bfs2/tracking/nucleus_tracker.py``), so it works both in-process and
over already-written JSON. Each detection becomes a node (``t,z,y,x`` plus
``seg_id``); consecutive detections in a track and division (parent -> child)
relationships become directed edges. A cell division is simply a node with
more than one outgoing edge.
"""

import logging
from pathlib import Path

import networkx as nx

logger = logging.getLogger(__name__)


def tracking_data_to_digraph(
    tracking_data: dict,
    *,
    voxel_xy_um: float | None = None,
    voxel_z_um: float | None = None,
) -> nx.DiGraph:
    """Build a directed lineage graph from a BFS ``tracking_data`` dict.

    Parameters
    ----------
    tracking_data : dict
        The ``{"tracks": {track_id: [nucleus, ...]}, ...}`` structure written
        by :meth:`NucleusTracker.save_tracking_data`. Each nucleus record has
        ``timepoint``, ``object_id``, ``centroid`` ``[z, y, x]``, ``track_id``,
        ``parent_id``, ``parent_object_number`` and ``parent_image_number``.
    voxel_xy_um, voxel_z_um : float or None
        Physical voxel sizes. When both are provided, node coordinates are
        scaled to micrometers (z by ``voxel_z_um``, y/x by ``voxel_xy_um``);
        otherwise raw voxel coordinates are kept. This correctly preserves
        anisotropy rather than assuming isotropic spacing.

    Returns
    -------
    networkx.DiGraph
        Nodes carry ``t, z, y, x, seg_id, track_id, volume_um3, area``.
        Edges connect each detection to its successor in the same track, plus
        parent -> daughter edges at divisions.
    """
    use_um = voxel_xy_um is not None and voxel_z_um is not None
    z_scale = voxel_z_um if use_um else 1.0
    xy_scale = voxel_xy_um if use_um else 1.0

    graph = nx.DiGraph()

    # Map (timepoint, object_id) -> node_id. object_id is the mask label, which
    # is unique within a frame, so this key uniquely identifies a detection and
    # lets us resolve a daughter's exact parent node for division edges.
    node_by_key: dict[tuple[int, int], int] = {}
    next_node_id = 0

    tracks: dict = tracking_data.get("tracks", {})

    # Pass 1: create a node per detection.
    for nuclei in tracks.values():
        for n in nuclei:
            timepoint = int(n.get("timepoint", 0))
            object_id = int(n.get("object_id", n.get("label_id", 0)))
            centroid = n.get("centroid", [0.0, 0.0, 0.0])
            if len(centroid) != 3:
                continue
            z, y, x = (float(c) for c in centroid)

            node_id = next_node_id
            next_node_id += 1
            node_by_key[(timepoint, object_id)] = node_id

            graph.add_node(
                node_id,
                t=timepoint,
                z=z * z_scale,
                y=y * xy_scale,
                x=x * xy_scale,
                seg_id=object_id,
                track_id=int(n.get("track_id", 0)),
                volume_um3=float(n.get("volume_um3", 0.0)),
                area=float(n.get("area", 0.0)),
            )

    # Pass 2: within-track edges (consecutive detections) + division edges.
    for nuclei in tracks.values():
        ordered = sorted(nuclei, key=lambda n: int(n.get("timepoint", 0)))
        for prev, curr in zip(ordered, ordered[1:], strict=False):
            prev_key = (int(prev.get("timepoint", 0)), int(prev.get("object_id", prev.get("label_id", 0))))
            curr_key = (int(curr.get("timepoint", 0)), int(curr.get("object_id", curr.get("label_id", 0))))
            graph.add_edge(node_by_key[prev_key], node_by_key[curr_key])

        # Division: connect a parent detection to this track's first detection.
        if not ordered:
            continue
        first = ordered[0]
        if first.get("parent_id") is None:
            continue
        child_node = node_by_key[
            (int(first.get("timepoint", 0)), int(first.get("object_id", first.get("label_id", 0))))
        ]
        parent_node = _resolve_parent_node(first, tracks, node_by_key)
        if parent_node is not None and parent_node != child_node:
            graph.add_edge(parent_node, child_node)

    return graph


def _resolve_parent_node(
    first: dict,
    tracks: dict,
    node_by_key: dict[tuple[int, int], int],
) -> int | None:
    """Resolve the parent detection node for a daughter's first detection.

    Prefers the exact ``(parent_image_number, parent_object_number)`` linkage.
    Falls back to the last detection of the parent track (by ``parent_id``),
    mirroring the robustness of ``load_lineage_graph_from_json``
    (``bfs2/visualization/napari_viewer.py``).
    """
    p_image = first.get("parent_image_number")
    p_object = first.get("parent_object_number")
    if p_image is not None and p_object is not None:
        node = node_by_key.get((int(p_image), int(p_object)))
        if node is not None:
            return node

    parent_id = first.get("parent_id")
    if parent_id is None:
        return None
    parent_nuclei = tracks.get(str(parent_id)) or tracks.get(parent_id)
    if not parent_nuclei:
        return None
    last = max(parent_nuclei, key=lambda n: int(n.get("timepoint", 0)))
    return node_by_key.get((int(last.get("timepoint", 0)), int(last.get("object_id", last.get("label_id", 0)))))


def write_geff(
    tracking_data: dict,
    output_path: str | Path,
    *,
    voxel_xy_um: float | None = None,
    voxel_z_um: float | None = None,
    overwrite: bool = True,
) -> Path:
    """Write a BFS ``tracking_data`` dict to a geff store.

    Parameters
    ----------
    tracking_data : dict
        Tracking data in the ``tracking_data.json`` shape.
    output_path : str or Path
        Destination geff store (conventionally ``tracking_graph.geff``).
    voxel_xy_um, voxel_z_um : float or None
        Physical voxel sizes; see :func:`tracking_data_to_digraph`. When both
        are given the space axes are written in micrometers, else pixels.
    overwrite : bool
        Overwrite an existing store at ``output_path``.

    Returns
    -------
    pathlib.Path
        The path written.
    """
    import geff

    output_path = Path(output_path)
    graph = tracking_data_to_digraph(tracking_data, voxel_xy_um=voxel_xy_um, voxel_z_um=voxel_z_um)

    space_unit = "micrometer" if (voxel_xy_um is not None and voxel_z_um is not None) else "pixel"
    geff.write(
        graph,
        str(output_path),
        axis_names=["t", "z", "y", "x"],
        axis_units=["frame", space_unit, space_unit, space_unit],
        axis_types=["time", "space", "space", "space"],
        overwrite=overwrite,
    )
    logger.info(
        f"Wrote geff tracking graph ({graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges) to {output_path}"
    )
    return output_path
