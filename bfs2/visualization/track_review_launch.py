"""Launch the tracking-case review (``bfs review-tracks``)."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pandas as pd

from bfs2.analytics.track_cases import COLUMNS, build_cases
from bfs2.utils.xp import get_array_module
from bfs2.visualization.track_review_data import (
    TiffSeries,
    TrackReviewData,
    autosave_path,
    load_manifest,
    load_review,
    tracked_series,
)
from bfs2.visualization.track_review_page import ReviewPageResult, write_review_page

xp = get_array_module("numpy")


LAYOUTS = ("dock", "keys", "crops")  # napari layouts of the review (docs/track-review.md)


@dataclass(frozen=True)
class TrackReviewRequest:
    manifest: Path
    annotations_file: Path | None = None
    row: int = 0
    layout: str = "dock"


@dataclass(frozen=True)
class TrackReviewResult:
    annotations_file: Path
    cases: int
    frames: int


def _result(data: TrackReviewData) -> TrackReviewResult:
    return TrackReviewResult(data.table.path, len(data.table.frame), len(data.times))


def _report(data: TrackReviewData) -> None:
    for warning in data.warnings:
        print(f"WARNING: {warning}", flush=True)
    print(
        f"{len(data.table.frame)} cases; {len(data.times)} frames T{data.times[0]}-T{data.times[-1]}; "
        f"volume {data.shape}; trackers {list(data.masks)}",
        flush=True,
    )


def validate_review(request: TrackReviewRequest) -> TrackReviewResult:
    """Check every case, layer and lineage against the masks without Qt; creates the working CSV."""
    data = load_review(load_manifest(request.manifest), request.annotations_file)
    _report(data)
    return _result(data)


def build_review_page(request: TrackReviewRequest) -> ReviewPageResult:
    """Write the browser review page of the review's working sheet (``<sheet>.html`` and ``<sheet>_img/``)."""
    data = load_review(load_manifest(request.manifest), request.annotations_file)
    _report(data)
    return write_review_page(data)


def build_case_sheet(request: TrackReviewRequest) -> TrackReviewResult:
    """Write the manifest's case sheet from every tracker's lineage, validated before it is written."""
    manifest = load_manifest(request.manifest)
    # The review opens an autosave or an existing annotations file in place of the sheet.
    sheets = [manifest.cases, autosave_path(manifest.cases)]
    if request.annotations_file:
        sheets += [request.annotations_file, autosave_path(request.annotations_file)]
    if existing := [path for path in sheets if path.exists()]:
        raise FileExistsError(
            f"{existing[0]} already exists and may hold verdicts, and the review would open it instead of a "
            f"rebuilt sheet; point 'cases' in {manifest.path.name} (and --annotations-file) at new files, "
            "or move it away to rebuild"
        )
    voxel = (manifest.voxel_z_um, manifest.voxel_xy_um, manifest.voxel_xy_um)
    rows = []
    for name, source in manifest.trackers.items():
        if not source.tracking_json.exists():
            raise FileNotFoundError(
                f"No tracking JSON for {name}: {source.tracking_json} (set trackers.{name}.tracking_json)"
            )
        tracks = json.loads(source.tracking_json.read_text(encoding="utf-8"))["tracks"]
        mask_names = {t: path.name for t, path in tracked_series(source.masks, manifest.ctc_origin).items()}
        rows.extend(build_cases(tracks, voxel, name, mask_names))
    if not rows:
        raise ValueError(f"No lineage events in {[str(s.tracking_json) for s in manifest.trackers.values()]}")
    rows.sort(key=lambda r: (int(r["priority"]), int(r["timepoint"]), r["tracker"], r["case_id"]))
    manifest.cases.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=manifest.cases.stem, suffix=".tmp.csv", dir=manifest.cases.parent)
    os.close(descriptor)
    try:  # validate every row and layer before the sheet exists, so a bad manifest leaves nothing behind
        pd.DataFrame(rows, columns=list(COLUMNS)).to_csv(name, index=False)
        data = load_review(replace(manifest, cases=Path(name)))
    except BaseException:
        Path(name).unlink(missing_ok=True)
        raise
    targets = list(dict.fromkeys(path.resolve() for path in (manifest.cases, request.annotations_file) if path))
    published: list[Path] = []
    try:  # all or nothing: a half-published build would block its own retry
        for target in targets:
            _publish(Path(name), target)
            published.append(target)
        if appeared := [path for path in sheets if path.resolve() not in targets and path.exists()]:
            raise FileExistsError(
                f"{appeared[0]} appeared during the build; the review would open it instead of the new sheet"
            )
    except BaseException:
        built = Path(name).read_bytes()
        for target in published:  # a sheet saved since it was published holds verdicts: keep it
            if target.exists() and target.read_bytes() == built:
                target.unlink()
        raise
    finally:
        Path(name).unlink(missing_ok=True)
    print(f"Wrote {len(rows)} cases to {manifest.cases}", flush=True)
    _report(data)
    return TrackReviewResult(request.annotations_file or manifest.cases, len(rows), len(data.times))


def _publish(built: Path, target: Path) -> None:
    """Copy ``built`` to ``target``, which must not exist: one that appeared meanwhile may hold verdicts."""
    target.parent.mkdir(parents=True, exist_ok=True)
    created = False
    try:
        with open(built, "rb") as source, open(target, "xb") as sheet:
            created = True
            shutil.copyfileobj(source, sheet)
    except BaseException:
        if created:  # never leave a truncated sheet that would block the retry
            target.unlink(missing_ok=True)
        raise


def _lazy(layer: Any) -> Any:
    return layer.lazy() if isinstance(layer, TiffSeries) else layer


def launch_review(request: TrackReviewRequest) -> TrackReviewResult:
    """Open napari on a validated review; images and masks are never written.

    ``layout`` is ``dock`` (fields in a dock, the whole volume read lazily), ``keys`` (no dock:
    the question on the canvas and one key per verdict) or ``crops`` (each case as a small box
    held in memory).
    """
    if request.layout not in LAYOUTS:
        raise ValueError(f"Unknown layout {request.layout!r}. Choose one of: {', '.join(LAYOUTS)}")
    data = load_review(load_manifest(request.manifest), request.annotations_file)
    for warning in data.warnings:
        print(f"WARNING: {warning}", flush=True)
    import napari

    from bfs2.visualization.track_review import TrackReviewer

    manifest, table = data.manifest, data.table
    row = max(0, min(request.row, len(table.frame) - 1))
    viewer = napari.Viewer(title=f"BFS track review: {table.path.name}")
    if request.layout == "crops":
        from bfs2.visualization.track_review_crops import CropReviewer

        crops = CropReviewer(viewer, data, row)  # retained while Qt owns its signal connections
        napari.run()
        del crops
        return _result(data)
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
        keys_only=request.layout == "keys",
    )
    controller.show(row)
    napari.run()
    del controller
    return _result(data)
