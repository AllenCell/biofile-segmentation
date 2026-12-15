"""Set up a tracking review from one BFS tracking run (``bfs make-review-cases``).

Writes the manifest, the ranked case sheet of ``bfs review-tracks --build-cases`` and,
unless turned off, the browser review page, so the run can be reviewed in napari or in
a browser.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from bfs2.visualization.track_review_data import autosave_path, load_manifest, load_review
from bfs2.visualization.track_review_launch import TrackReviewRequest, build_case_sheet
from bfs2.visualization.track_review_page import write_review_page


@dataclass(frozen=True)
class ReviewCasesRequest:
    masks: Path
    image: Path
    output_dir: Path
    voxel_z_um: float
    voxel_xy_um: float
    image_pattern: str = "*_T*.tif*"
    tracker: str = "BFS"
    segmentation: Path | None = None
    html: bool = True


@dataclass(frozen=True)
class ReviewCasesResult:
    manifest: Path
    cases_file: Path
    cases: int
    case_types: dict[str, int]
    page: Path | None


def _taken(path: Path) -> FileExistsError:
    return FileExistsError(
        f"{path} already exists and may hold review verdicts. Choose another --output-dir, or move that file away first"
    )


def make_review_cases(request: ReviewCasesRequest) -> ReviewCasesResult:
    """Write ``review.json``, ``cases.csv`` and the review page into ``output_dir``."""
    masks = request.masks.expanduser().resolve()
    tracking_json = masks / "tracking_data.json"
    if not tracking_json.exists():
        raise FileNotFoundError(
            f"No tracking_data.json in {masks}. Point --masks at the folder a BFS tracking run wrote "
            "(its *_tracked.tif masks and tracking_data.json, e.g. <project>/tracked/<preprocessing>/<scene>)"
        )
    output_dir = request.output_dir.expanduser().resolve()
    cases_file, manifest = output_dir / "cases.csv", output_dir / "review.json"
    contents: dict[str, Any] = {
        "cases": cases_file.name,
        "voxel_z_um": request.voxel_z_um,
        "voxel_xy_um": request.voxel_xy_um,
        "image": {"path": request.image.expanduser().resolve().as_posix(), "pattern": request.image_pattern},
        "trackers": {request.tracker: {"masks": masks.as_posix()}},
    }
    if request.segmentation:
        contents["segmentation"] = {"path": request.segmentation.expanduser().resolve().as_posix()}
    for path in (cases_file, autosave_path(cases_file), manifest):
        if path.exists():
            raise _taken(path)
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        # Exclusive creation, so a manifest is never replaced, not even by a second run started at the same moment.
        handle = open(manifest, "x", encoding="utf-8", newline="")
    except FileExistsError:
        raise _taken(manifest) from None
    try:
        with handle:
            handle.write(json.dumps(contents, indent=2) + "\n")
        build_case_sheet(TrackReviewRequest(manifest))
    except BaseException:
        # A manifest whose sheet could not be built must not be left behind looking usable.
        manifest.unlink(missing_ok=True)
        raise
    case_types = Counter(pd.read_csv(cases_file, dtype=str, keep_default_na=False)["case_type"])
    page = write_review_page(load_review(load_manifest(manifest))).page if request.html else None
    return ReviewCasesResult(manifest, cases_file, sum(case_types.values()), dict(case_types), page)
