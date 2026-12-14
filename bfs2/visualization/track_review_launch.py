"""Launch the tracking-case review (``bfs review-tracks``)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from bfs2.utils.xp import get_array_module
from bfs2.visualization.track_review_data import TiffSeries, TrackReviewData, load_manifest, load_review

xp = get_array_module("numpy")


@dataclass(frozen=True)
class TrackReviewRequest:
    manifest: Path
    annotations_file: Path | None = None
    row: int = 0


@dataclass(frozen=True)
class TrackReviewResult:
    annotations_file: Path
    cases: int
    frames: int


def _result(data: TrackReviewData) -> TrackReviewResult:
    return TrackReviewResult(data.table.path, len(data.table.frame), len(data.times))


def validate_review(request: TrackReviewRequest) -> TrackReviewResult:
    """Check every case, layer and lineage against the masks without Qt; creates the working CSV."""
    data = load_review(load_manifest(request.manifest), request.annotations_file)
    for warning in data.warnings:
        print(f"WARNING: {warning}", flush=True)
    print(
        f"{len(data.table.frame)} cases; {len(data.times)} frames T{data.times[0]}-T{data.times[-1]}; "
        f"volume {data.shape}; trackers {list(data.masks)}",
        flush=True,
    )
    return _result(data)


def _lazy(layer: Any) -> Any:
    return layer.lazy() if isinstance(layer, TiffSeries) else layer


def launch_review(request: TrackReviewRequest) -> TrackReviewResult:
    """Open napari on a validated review; images and masks are read lazily and never written."""
    data = load_review(load_manifest(request.manifest), request.annotations_file)
    for warning in data.warnings:
        print(f"WARNING: {warning}", flush=True)
    import napari

    from bfs2.visualization.track_review import TrackReviewer

    manifest, table = data.manifest, data.table
    row = max(0, min(request.row, len(table.frame) - 1))
    viewer = napari.Viewer(title=f"BFS track review: {table.path.name}")
    image = _lazy(data.image)
    t, coords = table.position(row)
    z = min(round(coords[0]), data.shape[0] - 1)  # z = 2.75 of 3 planes is inside the volume and rounds to 3
    sample = xp.asarray(image[t - data.times[0], z])  # one plane, never the whole stack
    low, high = (float(v) for v in xp.percentile(sample, [1, 99.8]))
    viewer.add_image(
        image, name=manifest.image_name, scale=manifest.scale, contrast_limits=(low, max(high, low + 1)), cache=True
    )
    tracker_layers = {}
    for name, files in data.masks.items():
        layer = viewer.add_labels(
            _lazy(files), name=f"{name} tracked masks", scale=manifest.scale, cache=True, visible=False
        )
        layer.editable = False
        tracker_layers[name] = layer
    extra = {}
    for key, paths, name in (
        ("segmentation", data.segmentation, "Input segmentation labels"),
        ("compare", data.compare, "Comparison masks"),
    ):
        if paths is not None:
            extra[key] = viewer.add_labels(_lazy(paths), name=name, scale=manifest.scale, cache=True, visible=False)
            extra[key].editable = False
    lineage_layers = {
        name: viewer.add_tracks(tracks, graph=graph, name=f"{name} lineage", scale=manifest.scale, visible=False)
        for name, (tracks, graph, _) in data.tracks.items()
    }
    # Retain the controller while Qt owns its signal connections.
    controller = TrackReviewer(
        viewer,
        table,
        data.times,
        tracker_layers,
        {name: records for name, (_, _, records) in data.tracks.items()},
        scale=manifest.scale,
        classes=manifest.classes,
        segmentation=extra.get("segmentation"),
        lineage_layers=lineage_layers,
        ctc_origin=manifest.ctc_origin,
    )
    controller.show(row)
    napari.run()
    del controller
    return _result(data)
