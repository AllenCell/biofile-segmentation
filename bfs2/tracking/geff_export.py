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
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import networkx as nx

logger = logging.getLogger(__name__)

CoordinateSpace = Literal["physical", "voxel"]
COORDINATE_SPACES: tuple[CoordinateSpace, ...] = ("physical", "voxel")


def tracking_data_to_digraph(
    tracking_data: dict,
    *,
    voxel_xy_um: float | None = None,
    voxel_z_um: float | None = None,
    coordinate_space: CoordinateSpace = "physical",
    frame_timepoints: Sequence[int] | None = None,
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
    coordinate_space : {"physical", "voxel"}
        ``"voxel"`` keeps raw voxel coordinates even when voxel sizes are given;
        :func:`write_geff` then records the voxel size as each axis' ``scale``.
    frame_timepoints : sequence of int or None
        When given, node ``t`` becomes the index of the detection's timepoint in
        the sorted, de-duplicated sequence (the frame order of a stack built from
        those timepoints) and the source timepoint is kept as ``timepoint``.
        Detections at other timepoints are dropped, with their edges.

    Returns
    -------
    networkx.DiGraph
        Nodes carry ``t, z, y, x, seg_id, track_id, volume_um3, area``.
        Edges connect each detection to its successor in the same track, plus
        parent -> daughter edges at divisions.
    """
    use_um = voxel_xy_um is not None and voxel_z_um is not None and coordinate_space == "physical"
    z_scale = voxel_z_um if use_um else 1.0
    xy_scale = voxel_xy_um if use_um else 1.0

    frame_of = None if frame_timepoints is None else {tp: i for i, tp in enumerate(sorted(set(frame_timepoints)))}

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
            if len(centroid) != 3 or (frame_of is not None and timepoint not in frame_of):
                continue
            z, y, x = (float(c) for c in centroid)

            node_id = next_node_id
            next_node_id += 1
            node_by_key[(timepoint, object_id)] = node_id

            extra = {} if frame_of is None else {"timepoint": timepoint}
            graph.add_node(
                node_id,
                t=timepoint if frame_of is None else frame_of[timepoint],
                z=z * z_scale,
                y=y * xy_scale,
                x=x * xy_scale,
                seg_id=object_id,
                track_id=int(n.get("track_id", 0)),
                volume_um3=float(n.get("volume_um3", 0.0)),
                area=float(n.get("area", 0.0)),
                **extra,
            )

    # Pass 2: within-track edges (consecutive detections) + division edges.
    # An edge whose endpoint was not made a node (malformed centroid, or a
    # timepoint outside frame_timepoints) is dropped and counted.
    dropped_edges = 0
    missing_parents: set = set()
    for nuclei in tracks.values():
        ordered = sorted(nuclei, key=lambda n: int(n.get("timepoint", 0)))
        for prev, curr in zip(ordered, ordered[1:], strict=False):
            prev_key = (int(prev.get("timepoint", 0)), int(prev.get("object_id", prev.get("label_id", 0))))
            curr_key = (int(curr.get("timepoint", 0)), int(curr.get("object_id", curr.get("label_id", 0))))
            if prev_key in node_by_key and curr_key in node_by_key:
                graph.add_edge(node_by_key[prev_key], node_by_key[curr_key])
            else:
                dropped_edges += 1

        # Division: connect a parent detection to this track's first detection.
        if not ordered:
            continue
        first = ordered[0]
        if first.get("parent_id") is None:
            continue
        child_node = node_by_key.get(
            (int(first.get("timepoint", 0)), int(first.get("object_id", first.get("label_id", 0))))
        )
        if child_node is None:
            dropped_edges += 1
            continue
        parent_node = _resolve_parent_node(first, tracks, node_by_key)
        if parent_node is None:
            parent_id = first["parent_id"]
            if tracks.get(str(parent_id)) or tracks.get(parent_id):
                dropped_edges += 1
            else:
                missing_parents.add(parent_id)
        elif parent_node != child_node:
            graph.add_edge(parent_node, child_node)

    if missing_parents:
        # Tracking outputs written before #764/#780 can name a parent track the
        # length filter removed; the division then has nothing to attach to.
        logger.warning(
            f"geff export omitted the division edges of {len(missing_parents)} parent track(s) that are not in "
            f"tracking_data: {sorted(missing_parents, key=str)[:20]}"
        )
    if dropped_edges:
        # Expected when frame_timepoints selects a subset; otherwise it means
        # detections were skipped and their tracks are broken in the output.
        log = logger.info if frame_of is not None else logger.warning
        log(f"geff export dropped {dropped_edges} edge(s) whose detection was not exported")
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


def _order_props_metadata(store: Path) -> None:
    """Rewrite a geff store's metadata with its property entries in name order.

    geff collects a graph's property names in a set, so the order of ``node_props_metadata``
    and ``edge_props_metadata`` followed Python's hash seed: two runs of one tracking result
    wrote attribute files that differed in bytes and in nothing else.
    """
    import zarr

    group = zarr.open_group(str(store), mode="r+")
    meta = dict(group.attrs["geff"])
    for key in ("node_props_metadata", "edge_props_metadata"):
        if isinstance(meta.get(key), dict):
            meta[key] = dict(sorted(meta[key].items()))
    group.attrs["geff"] = meta


def write_geff(
    tracking_data: dict,
    output_path: str | Path,
    *,
    voxel_xy_um: float | None = None,
    voxel_z_um: float | None = None,
    coordinate_space: CoordinateSpace = "physical",
    frame_timepoints: Sequence[int] | None = None,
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
    coordinate_space, frame_timepoints
        See :func:`tracking_data_to_digraph`. With ``"voxel"`` and both voxel
        sizes, coordinates stay in voxels: each space axis has unit ``pixel``,
        its voxel size as ``scale`` and ``scaled_unit`` micrometer (the geff
        convention), so a reader that multiplies by the axis scale -- luxar's
        ``read_geff`` does -- recovers micrometers.
    overwrite : bool
        Overwrite an existing store at ``output_path``.

    Returns
    -------
    pathlib.Path
        The path written.
    """
    import geff

    output_path = Path(output_path)
    graph = tracking_data_to_digraph(
        tracking_data,
        voxel_xy_um=voxel_xy_um,
        voxel_z_um=voxel_z_um,
        coordinate_space=coordinate_space,
        frame_timepoints=frame_timepoints,
    )

    has_voxels = voxel_xy_um is not None and voxel_z_um is not None
    space_unit = "micrometer" if has_voxels and coordinate_space == "physical" else "pixel"
    axis_scales: list[float | None] | None = None
    scaled_units: list[str | None] | None = None
    if has_voxels and coordinate_space == "voxel":
        axis_scales = [None, voxel_z_um, voxel_xy_um, voxel_xy_um]
        scaled_units = [None, "micrometer", "micrometer", "micrometer"]
    geff.write(
        graph,
        str(output_path),
        axis_names=["t", "z", "y", "x"],
        axis_units=["frame", space_unit, space_unit, space_unit],
        axis_types=["time", "space", "space", "space"],
        axis_scales=axis_scales,
        scaled_units=scaled_units,
        overwrite=overwrite,
    )
    _order_props_metadata(output_path)
    logger.info(
        f"Wrote geff tracking graph ({graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges) to {output_path}"
    )
    return output_path
