"""Launch the portable membrane-point review from BFS's existing CLI."""

from dataclasses import dataclass
from pathlib import Path

from bfs2.utils.xp import get_array_module
from bfs2.visualization.membrane_review_data import ReviewTable, load_manifest

xp = get_array_module("numpy")


@dataclass(frozen=True)
class MembraneReviewRequest:
    manifest: Path
    annotations_file: Path | None = None


@dataclass(frozen=True)
class MembraneReviewResult:
    annotations_file: Path
    cases: int


def validate_review(request: MembraneReviewRequest) -> MembraneReviewResult:
    """Check portable crops before creating or reopening a review CSV."""
    manifest = load_manifest(request.manifest)
    seen = set()
    for case in manifest["cases"]:
        if case["asset"] in seen:
            continue
        seen.add(case["asset"])
        with xp.load(request.manifest.parent / case["asset"], allow_pickle=False) as arrays:
            required = {"raw", "restored", "reference", "cpsam_raw", "cpsam_restored", "cpdino_raw", "cpdino_restored"}
            if not required.issubset(arrays.files):
                raise ValueError(f"Missing crop arrays: {sorted(required - set(arrays.files))}")
            if any(arrays[k].shape != tuple(case["shape"]) for k in required):
                raise ValueError(f"Misaligned crop arrays in {case['asset']}")
    if manifest.get("review_geometry") == "perimeter" and manifest.get("annotation_mode") != "shared":
        raise ValueError("Perimeter reviews require annotation_mode: shared")
    csv_path = request.annotations_file or request.manifest.parent / (
        "ANNOTATE_PERIMETERS.csv" if manifest.get("review_geometry") == "perimeter" else "ANNOTATE_MEMBRANES.csv"
    )
    table = ReviewTable(csv_path, manifest["cases"], shared=manifest.get("annotation_mode") == "shared")
    return MembraneReviewResult(csv_path, len(table.rows))


def launch_review(request: MembraneReviewRequest) -> MembraneReviewResult:
    """Open napari lazily; validation and CSV operations do not require Qt."""
    result = validate_review(request)
    import napari

    from bfs2.visualization.membrane_review import MembraneReviewer

    viewer = napari.Viewer(title="BFS membrane boundary review")
    # Retain the controller while Qt owns its signal connections.
    controller = MembraneReviewer(viewer, request.manifest, result.annotations_file)
    napari.run()
    del controller
    return result
