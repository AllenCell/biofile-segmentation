"""Launch the contact-sheet review window.

    python -m bfs2.scripts.launch_sheet_reviewer \\
        --index_csv  <export>/contact_sheet_index.csv \\
        --annotations_file <project>/annotations/annotations_YYYYmmdd_HHMMSS.json

Or ``bfs review-sheets --index_csv ... --annotations_file ...``, which spawns
exactly that command in its own console.

Reviewing needs neither the raw data nor a GPU: the sheets and their index are
self-contained. Optional arguments unlock the extras — raw/mask directories
enable "open in napari", and a project root enables re-segmentation — and each
degrades to a disabled button naming what is missing rather than failing at
click time.

The diagnostics preamble mirrors launch_annotator: a Qt segfault never reaches
Python's excepthook, so without faulthandler and line-buffered stdout a crashed
session leaves an empty log.
"""

from __future__ import annotations

import argparse
import faulthandler
import os
import sys
import traceback
from pathlib import Path

faulthandler.enable()

# getattr, not a bare call in a try: sys.stdout is typed TextIO, and
# reconfigure exists only on TextIOWrapper -- the probe IS the check the
# except-AttributeError was making implicitly.
_reconfigure = getattr(sys.stdout, "reconfigure", None)
if _reconfigure is not None:
    try:
        _reconfigure(line_buffering=True)
    except ValueError:  # pragma: no cover - non-standard stdout
        pass

# Matching launch_annotator: async slicing runs a worker thread that has been
# caught deadlocked against the dims slider, and this window does not slice at all.
os.environ.setdefault("NAPARI_ASYNC", "0")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Review an exported contact sheet and correct its annotations.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--index_csv",
        required=True,
        help="contact_sheet_index.csv from an export (annotations, predictions, or disagreements)",
    )
    parser.add_argument(
        "--annotations_file",
        required=True,
        help="Annotations JSON the corrections are appended to. A NEW stamped file is written; "
        "this one is never modified.",
    )
    parser.add_argument(
        "--reviewer",
        default="",
        help="Recorded in the review sidecar, so a shared set says who judged what",
    )
    parser.add_argument("--raw_dir", default=None, help="Intensity data, to enable 'open in napari'")
    parser.add_argument("--mask_dir", default=None, help="Label data, to enable 'open in napari'")
    parser.add_argument("--voxel_z", type=float, default=0.5, help="Z voxel size in microns")
    parser.add_argument("--voxel_xy", type=float, default=0.16, help="XY voxel size in microns")
    parser.add_argument(
        "--image_channels",
        default=None,
        help="Comma-separated image channels to load in napari (default: all)",
    )
    parser.add_argument(
        "--mask_channels",
        default=None,
        help="Comma-separated mask channels to load in napari (default: all)",
    )
    parser.add_argument("--project_root", default=None, help="Project root, to enable re-segmentation")
    parser.add_argument(
        "--segmented_variant",
        default="",
        help="Variant folder under segmented/, e.g. FixedOffsetCorrected_Denoised_Crop_3d_flows",
    )
    parser.add_argument("--params_csv", default=None, help="processing_parameters.csv to seed the re-seg settings")
    parser.add_argument("--seg_model", default="", help="Cellpose model for re-segmentation (default: cpsam)")
    parser.add_argument("--gpu_device", type=int, default=0, help="CUDA device for re-segmentation")
    return parser


def _read_params(path: str | None) -> dict[str, str]:
    """A processing_parameters.csv as {Parameter: Value}, or empty.

    Empty is a working default — ResegSettings.from_params falls back to the
    pipeline's own values for every key — so a missing or unreadable file costs
    tuning, not the feature.
    """
    if not path:
        return {}
    # The shared loader, not a local csv.DictReader: it retries a transient OS
    # error, which on Windows is what a read during save_params_csv's atomic
    # rename looks like -- a hand-rolled reader silently returns {} there and
    # the session runs on default settings without saying so.
    from bfs2.config.params_io import load_params_csv

    params = load_params_csv(Path(path))
    if not params:
        print(f"[WARN] No parameters read from {path}; using the default re-segmentation settings")
    return params


def _channels(value: str | None) -> list[int] | None:
    """'0,2' -> [0, 2]. None when unset, so the loader keeps its own default."""
    if not value:
        return None
    return [int(part) for part in str(value).split(",") if part.strip()]


def main(
    index_csv: str,
    annotations_file: str,
    reviewer: str = "",
    raw_dir: str | None = None,
    mask_dir: str | None = None,
    voxel_z: float = 0.5,
    voxel_xy: float = 0.16,
    image_channels: list[int] | None = None,
    mask_channels: list[int] | None = None,
    project_root: str | None = None,
    segmented_variant: str = "",
    params_csv: str | None = None,
    seg_model: str = "",
    gpu_device: int = 0,
) -> int:
    """Open the window and run until it is closed. Returns a process exit code."""
    from qtpy.QtWidgets import QApplication

    from bfs2.classification.annotation_versioning import template_from_annotations_json
    from bfs2.segmentation.reseg_review import derive_project_paths
    from bfs2.segmentation.reseg_settings import ResegSettings
    from bfs2.visualization.inspection_viewer import InspectionViewer
    from bfs2.visualization.reseg_context import ResegContext
    from bfs2.visualization.sheet_review_app import open_review_window

    index_path = Path(index_csv)
    annotations_path = Path(annotations_file)
    if not index_path.exists():
        print(f"[ERROR] No such index CSV: {index_path}")
        return 2
    if not annotations_path.exists():
        print(f"[ERROR] No such annotations file: {annotations_path}")
        return 2

    # The template is where the class shortcuts live. Reading it from the
    # annotations file rather than regenerating keeps the same keys the napari
    # annotator uses, so muscle memory carries between the two windows.
    template = template_from_annotations_json(annotations_path)
    shortcuts = template.shortcuts if template is not None else None
    class_colors = template.colors if template is not None else None
    if shortcuts:
        print(f"[INFO] Class shortcuts from the saved template: {shortcuts}")
    else:
        print("[WARN] No template in the annotations file; class shortcuts are unavailable")

    # Built even without directories: it reports why it is unavailable, which
    # is what the disabled button's tooltip shows.
    inspector = InspectionViewer(
        raw_source=raw_dir,
        mask_source=mask_dir,
        voxel_size=(voxel_z, voxel_xy, voxel_xy),
        image_channels=image_channels,
        mask_channels=mask_channels,
    )
    if inspector.available:
        print(f"[INFO] 'Open in napari' enabled (raw={raw_dir}, mask={mask_dir})")
    else:
        print(f"[INFO] {inspector.unavailable_reason()}")

    # Anisotropy comes from the voxel size and eval_3d_flows_for_resegmentation
    # RAISES on a missing one, so it is computed here rather than at click time.
    # Fall back to what --mask_dir already spells out. Without this the panel
    # came up disabled asking for two paths the launcher had, in a different
    # form, all along.
    derived_root, derived_variant = derive_project_paths(mask_dir)
    resolved_root = Path(project_root) if project_root else derived_root
    resolved_variant = segmented_variant or derived_variant
    params = _read_params(params_csv)
    reseg = ResegContext(
        project_root=resolved_root,
        segmented_variant=resolved_variant,
        settings=ResegSettings.from_params(params),
        model_name=seg_model,
        cellpose_model_dir=params.get("cellpose_model_dir", ""),
        anisotropy=float(voxel_z) / float(voxel_xy) if voxel_xy else 1.0,
        gpu_device=gpu_device,
    )
    print(f"[INFO] {'Re-segmentation enabled' if reseg.available else reseg.reason}")

    app = QApplication.instance() or QApplication(sys.argv)
    window = open_review_window(
        index_path,
        annotations_path,
        class_shortcuts=shortcuts,
        reviewer=reviewer,
        inspector=inspector,
        reseg=reseg,
        class_colors=class_colors,
    )
    window.resize(1400, 900)
    window.show()
    print(f"[INFO] Reviewing {len(window.session.items)} tile(s) from {index_path}")
    print(f"[INFO] Corrections will be appended to a new stamped copy of {annotations_path.name}")
    return int(app.exec() if hasattr(app, "exec") else app.exec_())


if __name__ == "__main__":
    args = build_parser().parse_args()
    try:
        from bfs2.utils.logging_setup import configure_logging, mirror_prints_to_log

        configure_logging(log_dir=Path(args.annotations_file).parent.parent / "logs")
        mirror_prints_to_log(logger_name="bfs2.sheet_review")
    except Exception as exc:  # noqa: BLE001 - never block the reviewer over logging
        print(f"[WARN] Could not set up structured logging: {exc}")

    try:
        sys.exit(
            main(
                args.index_csv,
                args.annotations_file,
                args.reviewer,
                raw_dir=args.raw_dir,
                mask_dir=args.mask_dir,
                voxel_z=args.voxel_z,
                voxel_xy=args.voxel_xy,
                image_channels=_channels(args.image_channels),
                mask_channels=_channels(args.mask_channels),
                project_root=args.project_root,
                segmented_variant=args.segmented_variant,
                params_csv=args.params_csv,
                seg_model=args.seg_model,
                gpu_device=args.gpu_device,
            )
        )
    except Exception:  # noqa: BLE001 - top-level handler; the traceback must reach the console
        traceback.print_exc()
        print("\nPress Enter to close this window...")
        input()
        sys.exit(1)
