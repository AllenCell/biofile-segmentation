"""
Visualization Page for BFS2 Streamlit UI.

Handles Napari viewer launch, quick preview, and export functions
for creating publication-ready visualizations.
"""

from __future__ import annotations

import glob
import hashlib
import json
import math
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from bfs2.classification.annotations import DEFAULT_MITOTIC_STAGES
from bfs2.types.requests import (
    MONTAGE_TYPES,
    PROJECTION_TYPES,
    TRACK_COLOR_MODES,
    FeatureHeatmapExportRequest,
    MaxProjectionExportRequest,
    MontageExportRequest,
    TimepointSeriesExportRequest,
    TrackOverlayExportRequest,
    VisualizationExportRequest,
    ZStackMovieExportRequest,
)
from bfs2.types.results import VisualizationExportResult
from bfs2.utils.tiff_writer import mask_plane_count

from ..assistant_panel import pressed_by_assistant
from ..params import get_param, get_params, set_param
from ..perf_helpers import dir_mtime_token, quick_preview_bounds
from ..state import get_state
from ..state_manager import sm
from ..ui_kit import media_frame, page_header, section, subsection


def _positive_float(value: object) -> float | None:
    """Return ``value`` as a positive float, or ``None``.

    A params value is ``""`` when the row exists but is unset, ``None`` when the
    row is missing entirely, and a string otherwise. All three of "blank",
    "absent" and "not a number" mean the same thing to a caller — the value is
    unknown — so they collapse to ``None`` instead of raising or defaulting.
    """
    try:
        number = float(str(value).strip())
    except (TypeError, ValueError):
        return None
    # "inf" and "nan" parse fine and `inf > 0` is True, so a junk CSV cell would
    # survive as a voxel size. The viewer is launched through a GENERATED child
    # script, where the value is rendered as the bare token `inf` -- not a Python
    # literal -- so the child dies with `NameError` before napari opens.
    if not math.isfinite(number):
        return None
    return number if number > 0 else None


# U6: cap the number of frames an export reads into memory at once. Exports
# stream one frame at a time, but without a ceiling a long time series can
# still exhaust RAM building the frame list.
MAX_EXPORT_FRAMES = 600

#: Export Type label -> the typed request its exporter takes. This is the one
#: list of exports: the picker's options and run_export's dispatch both read it.
#: Dispatch to the exporter stays an if/elif on module globals so a caller can
#: still substitute a single function.
EXPORT_REQUEST_TYPES: dict[str, type[VisualizationExportRequest]] = {
    "Max Projection": MaxProjectionExportRequest,
    "Z-Stack Movie": ZStackMovieExportRequest,
    "Track Overlay Video": TrackOverlayExportRequest,
    "Feature Heatmap": FeatureHeatmapExportRequest,
    "Montage": MontageExportRequest,
    "Timepoint Series": TimepointSeriesExportRequest,
}

# Conditional imports for optional dependencies
try:
    import imageio.v3 as iio

    HAS_IMAGEIO = True
except ImportError:
    HAS_IMAGEIO = False


# ==================== HELPER FUNCTIONS ====================


@st.cache_data(ttl=60, show_spinner=False)
def _cached_preview_z_bound(source_path: str, mtime_token: int) -> int:
    """Return the 0-based max Z index for the Quick Preview slider (U26).

    Reads only the TIFF header (no pixel data) via ``get_tiff_metadata`` and
    derives the Z bound from the array shape. Falls back to 200 (the previous
    hardcoded bound) when metadata is unavailable.
    """
    from bfs2.visualization.dask_loaders import get_tiff_metadata

    p = Path(source_path)
    target = None
    if p.is_dir():
        tifs = sorted(p.glob("*.tif")) + sorted(p.glob("*.tiff"))
        target = tifs[0] if tifs else None
    elif p.exists():
        target = p
    if target is None:
        return 200
    try:
        shape, _ = get_tiff_metadata(str(target))
    except Exception:  # noqa: BLE001
        return 200
    return max(0, quick_preview_bounds(tuple(shape)).get("z_max", 0))


@st.cache_data(ttl=120, show_spinner=False)
def _cached_discover_zarr_subdirs(network_root: str) -> dict:
    """Cached network Zarr discovery (U18).

    Wraps ``zarr_loaders.discover_zarr_subdirs`` so the (potentially slow,
    over-the-network) scan does not run on every rerun. Bust via the
    "Rescan" button which calls ``.clear()``.
    """
    from bfs2.visualization.zarr_loaders import discover_zarr_subdirs

    return discover_zarr_subdirs(network_root)


def generate_shortcuts(class_names_list):
    """Generate keyboard shortcuts for class names (letters only, no numbers).

    Uses only keys that don't conflict with napari's default shortcuts.
    Reserved by napari: 1-7 (tools), A, B, D, E, F, I, L, M, O, P, R, S, T, V, X, Y, Z
    Safe keys: C, G, H, J, K, N, Q, U, W
    """
    fallback_keys = list("cghjknquw")
    napari_reserved = set("1234567abdefilmoprstuvxyz")
    used_shortcuts = set()
    shortcuts = {}

    for name in class_names_list:
        first_letter = name[0].lower() if name else None
        if first_letter and first_letter not in napari_reserved and first_letter not in used_shortcuts:
            shortcut = first_letter
        else:
            shortcut = None
            for key in fallback_keys:
                if key not in used_shortcuts:
                    shortcut = key
                    break

        if shortcut:
            used_shortcuts.add(shortcut)
            shortcuts[name] = shortcut
        else:
            shortcuts[name] = ""

    return shortcuts


def load_classes_from_annotation_file(file_path):
    """Load class names from an existing annotation JSON or CSV file."""
    file_path = Path(file_path)
    try:
        if file_path.suffix.lower() == ".csv":
            import csv

            with open(file_path, newline="") as f:
                reader = csv.DictReader(f)
                class_names = []
                for row in reader:
                    if "class_name" in row:
                        class_names.append(row["class_name"])
                    elif "name" in row:
                        class_names.append(row["name"])
                return class_names if class_names else None
        else:
            # JSON format
            with open(file_path) as f:
                data = json.load(f)
            if "template" in data and "classes" in data["template"]:
                return [c["name"] for c in data["template"]["classes"]]
            return None
    except Exception:
        return None


def get_default_mitotic_classes():
    """Return default mitotic stage class names."""
    return [c["name"] for c in DEFAULT_MITOTIC_STAGES]


def save_annotation_template(
    template_name: str,
    class_names: list[str],
    output_dir: Path,
    output_format: str = "json",
) -> Path | None:
    """Save annotation template to file.

    Parameters
    ----------
    template_name : str
        Descriptive name for the template (used as filename)
    class_names : list[str]
        List of class names to save
    output_dir : Path
        Directory to save template to
    output_format : str
        Either "json" or "csv"

    Returns
    -------
    Path | None
        Path to saved file, or None if failed
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # Clean template name for filename
    safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in template_name)
    if not safe_name:
        safe_name = "annotation_template"

    shortcuts = generate_shortcuts(class_names)

    # Default colors
    default_colors = [
        "#FF0000",
        "#00FF00",
        "#0000FF",
        "#FFFF00",
        "#FF00FF",
        "#00FFFF",
        "#FFA500",
        "#800080",
        "#008000",
        "#FFC0CB",
        "#A52A2A",
        "#808080",
        "#000080",
        "#008080",
        "#800000",
    ]

    if output_format.lower() == "json":
        output_file = output_dir / f"{safe_name}.json"
        template_data = {
            "template": {
                "name": template_name,
                "classes": [
                    {
                        "name": name,
                        "shortcut": shortcuts.get(name, ""),
                        "color": default_colors[i % len(default_colors)],
                        "description": f"Class: {name}",
                    }
                    for i, name in enumerate(class_names)
                ],
            },
            "annotations": {},
        }
        try:
            with open(output_file, "w") as f:
                json.dump(template_data, f, indent=2)
            return output_file
        except Exception:
            return None

    elif output_format.lower() == "csv":
        output_file = output_dir / f"{safe_name}.csv"
        try:
            import csv

            with open(output_file, "w", newline="") as f:
                writer = csv.writer(f)
                # Include class_id for classifier compatibility
                writer.writerow(["class_name", "class_id", "shortcut", "color", "description"])
                for i, name in enumerate(class_names):
                    writer.writerow(
                        [
                            name,
                            i,  # class_id (0-indexed)
                            shortcuts.get(name, ""),
                            default_colors[i % len(default_colors)],
                            f"Class: {name}",
                        ]
                    )
            return output_file
        except Exception:
            return None

    return None


def load_annotations_for_export(annotations_dir: Path) -> list[dict] | None:
    """Load annotations from JSON files in directory for export.

    Returns normalized annotation records with columns compatible with classifier training.
    """
    if not annotations_dir.exists():
        return None

    all_annotations = []
    for json_file in annotations_dir.glob("*.json"):
        try:
            with open(json_file) as f:
                data = json.load(f)

            # Get class names for class_id mapping
            class_names = []
            if "class_names" in data:
                class_names = data["class_names"]
            elif "template" in data and "classes" in data["template"]:
                class_names = [c["name"] for c in data["template"]["classes"]]

            # Build class_name -> class_id mapping
            class_to_id = {name: i for i, name in enumerate(class_names)}

            # Extract annotations
            for ann in data.get("annotations", []):
                # Normalize field names for classifier compatibility
                normalized = {
                    # Use object_id (primary) or track_id (backwards compat)
                    "object_id": ann.get("object_id", ann.get("track_id")),
                    "timepoint": ann.get("timepoint"),
                    # Use class_label (primary) or label (annotations.py format)
                    "class_label": ann.get("class_label", ann.get("label")),
                    # Use scene_id (primary) or position (backwards compat)
                    "scene_id": ann.get("scene_id", ann.get("position", "")),
                    "confidence": ann.get("confidence", 1.0),
                    "source": ann.get("source", "manual"),
                }
                # Add class_id based on class_name lookup
                if normalized["class_label"] and normalized["class_label"] in class_to_id:
                    normalized["class_id"] = class_to_id[normalized["class_label"]]
                else:
                    normalized["class_id"] = -1  # Unknown class

                all_annotations.append(normalized)

        except Exception:
            continue

    return all_annotations if all_annotations else None


def export_annotations_for_training(
    annotations: list[dict],
    output_path: Path,
    output_format: str = "csv",
) -> Path | None:
    """Export annotations in format compatible with classifier training.

    Parameters
    ----------
    annotations : list[dict]
        List of normalized annotation records
    output_path : Path
        Output file path (without extension)
    output_format : str
        Either "csv" or "json"

    Returns
    -------
    Path | None
        Path to saved file, or None if failed
    """
    if not annotations:
        return None

    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_format.lower() == "csv":
        output_file = output_path.with_suffix(".csv")
        try:
            import csv

            # Columns expected by classifier training
            columns = ["object_id", "timepoint", "class_label", "class_id", "scene_id", "confidence", "source"]
            with open(output_file, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(annotations)
            return output_file
        except Exception:
            return None

    elif output_format.lower() == "json":
        output_file = output_path.with_suffix(".json")
        try:
            # Get unique class labels
            class_names = sorted({a["class_label"] for a in annotations if a.get("class_label")})

            # Build output in annotation_manager.py format for best compatibility
            data = {
                "version": "1.0",
                "class_names": class_names,
                "annotations": annotations,
                "metadata": {
                    "exported_from": "visualize_tab",
                    "n_annotations": len(annotations),
                },
            }
            with open(output_file, "w") as f:
                json.dump(data, f, indent=2)
            return output_file
        except Exception:
            return None

    return None


def _has_zarr_children(path: Path) -> bool:
    """Check if *path* directly contains any ``.zarr`` subdirectories."""
    try:
        return any(p.suffix == ".zarr" for p in path.iterdir() if p.is_dir())
    except OSError:
        return False


_MASK_KEYWORDS = {"mask", "track", "segment", "tracked", "segmented"}


@st.cache_data(ttl=10, show_spinner=False)
def scan_mask_directories(project_root: Path) -> list[tuple[str, str]]:
    """Scan project for available mask directories.

    Returns a list of (display_name, relative_path) tuples. OME-Zarr mask
    directories are prefixed with "OME-Zarr" so the launcher can distinguish
    them from local TIF folders.

    Cached for 10s so widget reruns (e.g., toggling Template Source) don't
    re-walk the project tree; rglob over many .tif files dominated page
    latency on large projects.
    """
    available = []

    # Check for tracked masks in tracked/ folder.
    #
    # Match by CONTENT, not by folder name. `get_track_folder_name` appends
    # `_tracked`, so a GUI or `bfs batch` run lands on `tracked/<seg>_tracked` and
    # a name test works -- but `orchestrator.run_tracking(output_dir=...)` takes an
    # explicit directory and applies no naming rule, so a headless/tuning run
    # writes `tracked/<whatever>` full of `*_tracked.tif` and the folder was
    # invisible here while its files were plainly tracked masks. The segmented
    # branch below has always tested content; this one now matches it.
    tracked_root = project_root / "tracked"
    if tracked_root.exists():
        for subdir in sorted(tracked_root.iterdir()):
            if not subdir.is_dir():
                continue
            if subdir.name.endswith("_tracked") or any(subdir.rglob("*_tracked.tif")):
                available.append((f"Tracked - {subdir.name}", f"tracked/{subdir.name}"))

    # Check segmented directory for mask subdirs
    segmented = project_root / "segmented"
    if segmented.exists():
        for subdir in segmented.iterdir():
            if subdir.is_dir():
                if any(subdir.rglob("*_cp_masks*.tif")) or any(subdir.rglob("*_tracked.tif")):
                    available.append((f"Segmentation - {subdir.name}", f"segmented/{subdir.name}"))

    # Check for generic Masks directory (legacy)
    masks_path = project_root / "Masks"
    if masks_path.exists():
        available.append(("Masks", "Masks"))

    # Plugin output masks (one entry per plugin's labels/ subfolder that
    # contains at least one label/mask TIFF). Plugins write to the
    # canonical type-based layout under plugin_output/<slug>/labels/.
    plugin_output_root = project_root / "plugin_output"
    if plugin_output_root.is_dir():
        for sub in sorted(plugin_output_root.iterdir()):
            if not sub.is_dir():
                continue
            labels_sub = sub / "labels"
            if labels_sub.is_dir() and (any(labels_sub.rglob("*.tif")) or any(labels_sub.rglob("*.tiff"))):
                available.append((f"Plugin - {sub.name}/labels", f"plugin_output/{sub.name}/labels"))

    # Check for OME-Zarr postprocessing output (ZarrOut/{tracked,segment,...})
    zarr_out = project_root / "ZarrOut"
    if zarr_out.exists():
        zarr_mask_subdirs = ["tracked", "segment", "segmented", "masks", "TRACK_zarr", "SEG_zarr"]
        for sub_name in zarr_mask_subdirs:
            sub_path = zarr_out / sub_name
            if not sub_path.exists() or not sub_path.is_dir():
                continue
            if _has_zarr_children(sub_path):
                # Flat layout: ZarrOut/tracked/Position_S0.zarr
                available.append((f"OME-Zarr {sub_name}", f"ZarrOut/{sub_name}"))
            else:
                # Container layout: ZarrOut/tracked/<child>/Position_S0.zarr
                try:
                    children = sorted(sub_path.iterdir())
                except OSError:
                    continue
                for child in children:
                    if child.is_dir() and _has_zarr_children(child):
                        rel = f"ZarrOut/{sub_name}/{child.name}"
                        available.append((f"OME-Zarr {sub_name}/{child.name}", rel))
        # Also check root-level zarr mask dirs (TRACK_zarr/, SEG_zarr/)
        for sub_name in ["TRACK_zarr", "SEG_zarr"]:
            sub_path = project_root / sub_name
            if sub_path.exists() and _has_zarr_children(sub_path):
                available.append((f"OME-Zarr {sub_name}", sub_name))

    return available


@st.cache_data(ttl=10, show_spinner=False)
def scan_image_directories(project_root: Path) -> list[tuple[str, str]]:
    """Scan project for available image/raw directories.

    Includes both local TIF folders and OME-Zarr postprocessed datasets
    under ``ZarrOut/``. Cached for 10s; see scan_mask_directories.
    """
    available = []

    # Check preprocessed directory for image subdirs
    preprocessed = project_root / "preprocessed"
    if preprocessed.exists():
        for subdir in preprocessed.iterdir():
            if subdir.is_dir() and any(subdir.rglob("*.tif")):
                available.append((f"Preprocessed - {subdir.name}", f"preprocessed/{subdir.name}"))

    # Check for common raw directories at project root
    raw_candidates = [
        ("Raw", "Raw"),
        ("Raw_Denoised", "Raw_Denoised"),
        ("FixedOffsetCorrected", "FixedOffsetCorrected"),
        ("BROffsetCorrected", "BROffsetCorrected"),
    ]
    for display_name, dir_name in raw_candidates:
        dir_path = project_root / dir_name
        if dir_path.exists() and any(dir_path.rglob("*.tif")):
            available.append((display_name, dir_name))

    # Plugin image overlays. Plugins write colour-encoded overlays to
    # plugin_output/<slug>/images/<kind>/<scene>/. For that per-kind/per-scene
    # layout, expose one selectable source per <kind> (e.g. streamlines,
    # flow_arrows, vorticity) so the user can load a single overlay type
    # instead of being forced to load every kind at once. Plugins using a
    # flat per-scene images/ layout keep a single "images" entry.
    plugin_output_root = project_root / "plugin_output"
    if plugin_output_root.is_dir():
        for sub in sorted(plugin_output_root.iterdir()):
            if not sub.is_dir():
                continue
            images_sub = sub / "images"
            if not images_sub.is_dir():
                continue
            if not (any(images_sub.rglob("*.tif")) or any(images_sub.rglob("*.tiff"))):
                continue
            # A "kind" is an immediate subdir with no direct TIFs but TIFs
            # nested deeper (its scene subfolders). A subdir with direct TIFs
            # is a scene dir, i.e. the flat per-scene layout.
            kinds: list[str] = []
            flat_layout = False
            for child in sorted(images_sub.iterdir()):
                if not child.is_dir():
                    continue
                if any(child.glob("*.tif")) or any(child.glob("*.tiff")):
                    flat_layout = True
                    break
                if any(child.rglob("*.tif")) or any(child.rglob("*.tiff")):
                    kinds.append(child.name)
            if kinds and not flat_layout:
                for kind in kinds:
                    available.append((f"Plugin - {sub.name}/images/{kind}", f"plugin_output/{sub.name}/images/{kind}"))
            else:
                available.append((f"Plugin - {sub.name}/images", f"plugin_output/{sub.name}/images"))

    # Check for OME-Zarr postprocessing output (ZarrOut/{Raw,FixedOffsetCorrected,...})
    zarr_out = project_root / "ZarrOut"
    if zarr_out.exists():
        mask_skip = {"tracked", "segment", "segmented", "masks", "track_zarr", "seg_zarr"}
        for subdir in zarr_out.iterdir():
            if not subdir.is_dir():
                continue
            name_lower = subdir.name.lower()
            # Skip mask subdirs (handled by scan_mask_directories)
            if name_lower in mask_skip:
                continue
            if _has_zarr_children(subdir):
                # Flat layout: ZarrOut/Raw/Position_S0.zarr
                available.append((f"OME-Zarr {subdir.name}", f"ZarrOut/{subdir.name}"))
            else:
                # Container layout: ZarrOut/preprocessed/<child>/Position_S0.zarr
                try:
                    children = sorted(subdir.iterdir())
                except OSError:
                    continue
                for child in children:
                    if not child.is_dir() or not _has_zarr_children(child):
                        continue
                    # Skip children that look like mask folders
                    if any(kw in child.name.lower() for kw in _MASK_KEYWORDS):
                        continue
                    rel = f"ZarrOut/{subdir.name}/{child.name}"
                    available.append((f"OME-Zarr {subdir.name}/{child.name}", rel))

    return available


# ==================== MAIN RENDER FUNCTION ====================


def resolve_project_root(raw: object) -> Path:
    """Resolve the session's project_root into the absolute path every tab globs.

    The sidebar's Project Root is a free-text input, so the session value can be
    blank -- and ``Path("").resolve()`` is the process CWD, the very fallback the
    typed export requests refuse. Reject a blank value here instead of quietly
    pointing the page at whatever directory the app was started from.
    """
    text = str(raw or "").strip()
    if not text:
        raise ValueError(
            "Project Root is empty. Set it in the sidebar before using this page; an empty "
            "value would read and write in the directory the app was started from."
        )
    return Path(text).resolve()


def render_visualize_page():
    """Render the Visualization page."""
    page_header(
        "Visualize", subtitle="Inspect images and masks in napari, preview slices, and export figures and movies."
    )

    params = get_params()
    # Resolve here, once: every tab globs the project tree, and the export
    # requests refuse a relative project_root rather than fall back to the CWD.
    try:
        project_root = resolve_project_root(get_state("project_root", "project"))
    except ValueError as e:
        st.error(str(e))
        return

    # Create tabs
    # Keyed, so the Claude assistant can open the tab of a button it presses.
    tabs = st.tabs(["Napari Viewer", "Quick Preview", "Export", "Figures"], key="visualize_tab", on_change="rerun")

    # ==================== NAPARI VIEWER ====================
    with tabs[0]:
        render_napari_tab(params, project_root)

    # ==================== QUICK PREVIEW ====================
    with tabs[1]:
        render_preview_tab(params, project_root)

    # ==================== EXPORT ====================
    with tabs[2]:
        render_export_tab(params, project_root)

    # ==================== FIGURES ====================
    with tabs[3]:
        render_figures_tab(params, project_root)


def render_napari_tab(params: dict, project_root: Path):
    """Render Napari viewer tab."""
    section("Launch Napari Viewer")
    st.caption("Uses the BFS2 visualization module with position selector and track filter widgets")

    # ==================== DATA SOURCE TYPE ====================
    # Detect what's available locally vs as OME-Zarr postprocessed output
    zarr_out_root = project_root / "ZarrOut"
    has_zarr = False
    if zarr_out_root.exists():
        try:
            top_dirs = list(zarr_out_root.iterdir())
        except OSError:
            top_dirs = []
        for sub in top_dirs:
            if not sub.is_dir():
                continue
            if _has_zarr_children(sub):
                has_zarr = True
                break
            # Check one level deeper for container dirs
            try:
                children = list(sub.iterdir())
            except OSError:
                continue
            for child in children:
                if child.is_dir() and _has_zarr_children(child):
                    has_zarr = True
                    break
            if has_zarr:
                break

    source_options = ["Local TIFs", "OME-Zarr (Postprocessed)", "Network OME-Zarr Path"]
    default_source = "OME-Zarr (Postprocessed)" if has_zarr else "Local TIFs"

    sm.radio(
        "Data Source",
        "viz_data_source",
        options=source_options,
        default=default_source,
        help=(
            "Local TIFs: scan project for .tif folders. "
            "OME-Zarr: use postprocessed .zarr files in this project's ZarrOut/. "
            "Network: enter a custom path to OME-Zarr files (e.g., on a network drive)."
        ),
    )
    data_source_choice = sm.get("viz_data_source") or default_source
    is_zarr_mode = data_source_choice in ("OME-Zarr (Postprocessed)", "Network OME-Zarr Path")

    # Network path input
    discovered_image_dirs: list[str] = []
    discovered_mask_dirs: list[str] = []
    if data_source_choice == "Network OME-Zarr Path":
        st.caption("Enter the network path to a ZarrOut-style directory")
        sm.text_input(
            "Network ZarrOut root (auto-discovers preprocessed, segmented, tracked)",
            "viz_network_zarr_root",
            default="",
            placeholder=r"\\server\share\project\ZarrOut",
            help="Will auto-discover image and mask subdirectories",
        )
        network_root = sm.get("viz_network_zarr_root") or ""
        if network_root:
            # U18: network Zarr discovery used to run uncached on every rerun.
            # Cache the (slow, network) scan and give the user an explicit
            # "Rescan" button to bust it when the share contents change.
            if st.button("Rescan network path", key="viz_zarr_rescan") or pressed_by_assistant("viz_zarr_rescan"):
                _cached_discover_zarr_subdirs.clear()
            try:
                discovered = _cached_discover_zarr_subdirs(network_root)
                discovered_image_dirs = discovered["image_dirs"]
                discovered_mask_dirs = discovered["mask_dirs"]
                n_img = len(discovered_image_dirs)
                n_mask = len(discovered_mask_dirs)
                if n_img or n_mask:
                    st.success(f"Discovered {n_img} image dir(s), {n_mask} mask dir(s)")
                else:
                    st.warning(f"No .zarr subdirectories found in {network_root}")
            except Exception as e:
                st.error(f"Error scanning network path: {e}")

    # ==================== DATA SOURCES ====================
    subsection("Data Sources")
    col_src1, col_src2 = st.columns(2)

    def _is_zarr_option(name: str) -> bool:
        return name.startswith("OME-Zarr")

    with col_src1:
        if data_source_choice == "Network OME-Zarr Path":
            if discovered_image_dirs:
                # Build display keys that are unique even when leaf names collide
                # (e.g., segmented/CellposeNuclei and tracked/CellposeNuclei share leaf name)
                leaf_counts: dict[str, int] = {}
                for d in discovered_image_dirs:
                    leaf_counts[Path(d).name] = leaf_counts.get(Path(d).name, 0) + 1
                image_options = {}
                for d in discovered_image_dirs:
                    leaf = Path(d).name
                    key = f"{Path(d).parent.name}/{leaf}" if leaf_counts[leaf] > 1 else leaf
                    image_options[key] = d
                image_option_keys = list(image_options.keys())
                default_selections = [image_option_keys[0]] if image_option_keys else []
                current_sel = sm.get("viz_network_image_sources") or []
                valid_sel = [v for v in current_sel if v in image_options]
                if valid_sel != current_sel:
                    st.session_state["viz_network_image_sources"] = valid_sel
                sm.multiselect(
                    "Image Sources",
                    "viz_network_image_sources",
                    options=image_option_keys,
                    default=valid_sel or default_selections,
                    help="Select image directories to visualize",
                )
                selected_images = sm.get("viz_network_image_sources") or []
                selected_images = [s for s in selected_images if s in image_options]
                image_dirs = [Path(image_options[img]) for img in selected_images]
            else:
                selected_images = []
                image_dirs = []
                st.warning("No image directories discovered")
        else:
            # Image/Raw source selector
            all_image_dirs = scan_image_directories(project_root)
            available_image_dirs = [(n, p) for n, p in all_image_dirs if _is_zarr_option(n) == is_zarr_mode]

            if available_image_dirs:
                image_options = dict(available_image_dirs)
                image_option_keys = list(image_options.keys())
                default_selections = [image_option_keys[0]] if image_option_keys else []
                # Sanitize stale session-state selections *before* constructing
                # the multiselect. After switching TIF/Zarr/network modes the
                # stored values can reference options that no longer exist,
                # which would make Streamlit raise InvalidOptionValue while
                # building the widget. Filtering afterward is too late.
                current_image_selection = sm.get("viz_image_sources") or []
                valid_image_selection = [v for v in current_image_selection if v in image_options]
                if valid_image_selection != current_image_selection:
                    st.session_state["viz_image_sources"] = valid_image_selection
                sm.multiselect(
                    "Image Sources",
                    "viz_image_sources",
                    options=image_option_keys,
                    default=valid_image_selection or default_selections,
                    help="Select one or more directories containing raw/preprocessed images",
                )
                selected_images = sm.get("viz_image_sources") or []
                # Belt-and-suspenders: still filter after the widget in case
                # the current rerun somehow surfaces a stale value.
                selected_images = [s for s in selected_images if s in image_options]
                image_dirs = [project_root / image_options[img] for img in selected_images]
            else:
                selected_images = []
                image_dirs = []
                if is_zarr_mode:
                    st.warning("No OME-Zarr image directories found in ZarrOut/")
                else:
                    st.warning("No TIF image directories found")

    with col_src2:
        if data_source_choice == "Network OME-Zarr Path":
            if discovered_mask_dirs:
                # Build display keys that are unique even when leaf names collide
                leaf_counts_m: dict[str, int] = {}
                for d in discovered_mask_dirs:
                    leaf_counts_m[Path(d).name] = leaf_counts_m.get(Path(d).name, 0) + 1
                mask_options = {}
                for d in discovered_mask_dirs:
                    leaf = Path(d).name
                    key = f"{Path(d).parent.name}/{leaf}" if leaf_counts_m[leaf] > 1 else leaf
                    mask_options[key] = d
                mask_option_keys = list(mask_options.keys())
                default_selections = [mask_option_keys[0]] if mask_option_keys else []
                current_sel = sm.get("viz_network_mask_sources") or []
                valid_sel = [v for v in current_sel if v in mask_options]
                if valid_sel != current_sel:
                    st.session_state["viz_network_mask_sources"] = valid_sel
                sm.multiselect(
                    "Mask Sources",
                    "viz_network_mask_sources",
                    options=mask_option_keys,
                    default=valid_sel or default_selections,
                    help="Select mask directories (segmented/tracked)",
                )
                selected_masks = sm.get("viz_network_mask_sources") or []
                selected_masks = [s for s in selected_masks if s in mask_options]
                mask_dirs = [Path(mask_options[msk]) for msk in selected_masks]
            else:
                selected_masks = []
                mask_dirs = []
                st.warning(
                    "No mask directories discovered. Check that segmented/ or tracked/ folders contain .zarr files."
                )
        else:
            # Mask source selector
            all_mask_dirs = scan_mask_directories(project_root)
            available_mask_dirs = [(n, p) for n, p in all_mask_dirs if _is_zarr_option(n) == is_zarr_mode]

            if available_mask_dirs:
                mask_options = dict(available_mask_dirs)
                mask_option_keys = list(mask_options.keys())
                default_selections = [mask_option_keys[0]] if mask_option_keys else []
                # Sanitize stale session-state selections *before* constructing
                # the multiselect (see Image Sources above for rationale).
                current_mask_selection = sm.get("viz_mask_sources") or []
                valid_mask_selection = [v for v in current_mask_selection if v in mask_options]
                if valid_mask_selection != current_mask_selection:
                    st.session_state["viz_mask_sources"] = valid_mask_selection
                sm.multiselect(
                    "Mask Sources",
                    "viz_mask_sources",
                    options=mask_option_keys,
                    default=valid_mask_selection or default_selections,
                    help="Select one or more mask directories (tracked and/or segmented)",
                )
                selected_masks = sm.get("viz_mask_sources") or []
                selected_masks = [s for s in selected_masks if s in mask_options]
                mask_dirs = [project_root / mask_options[msk] for msk in selected_masks]
            else:
                selected_masks = []
                mask_dirs = []
                if is_zarr_mode:
                    st.warning("No OME-Zarr mask directories found in ZarrOut/")
                else:
                    st.warning("No TIF mask directories found. Run segmentation or tracking first.")

    # ==================== DATA VIEWER ====================
    # Rendered before the mask-required guard below: the Data Viewer only needs
    # discovered feature artifacts, so it must stay available in feature-only
    # workflows that have no mask source selected.
    st.divider()
    sm.checkbox(
        "Data Viewer (interactive analysis window)",
        "viz_enable_data_viewer",
        default=False,
        help="Open a Plotly dashboard to graph track features over time and "
        "filter the napari viewer by clicking/selecting tracks.",
    )
    if sm.get("viz_enable_data_viewer"):
        from uuid import uuid4

        from .data_viewer_panel import render_data_viewer_launcher

        dv_session = st.session_state.setdefault("dv_session", uuid4().hex)
        render_data_viewer_launcher(
            image_dirs,
            mask_dirs,
            "zarr" if is_zarr_mode else "tif",
            project_root,
            params,
            dv_session,
        )

    # ==================== QC REPORT ====================
    # Also before the mask guard: the report reads only the features tables.
    st.divider()
    from .qc_report_panel import render_qc_report_panel

    render_qc_report_panel(project_root)

    if not mask_dirs:
        st.error("Cannot launch visualization without mask data. Select at least one mask source.")
        return

    # Build selected_layers for compatibility - include all selected sources
    selected_layers = []
    # Explicit element type: the [None] fallback is a "no image dir" sentinel,
    # so the list is Path | None, not Path.
    image_dir_options: list[Path | None] = list(image_dirs) if image_dirs else [None]
    for mask_dir in mask_dirs:
        for image_dir in image_dir_options:
            selected_layers.append(("masks", str(mask_dir), str(image_dir) if image_dir else ""))

    # ==================== ANNOTATION SETTINGS ====================
    st.divider()
    sm.checkbox(
        "Enable Annotation Mode",
        "viz_enable_annotations",
        default=False,
        help="Enable cell annotation widget for classification",
    )
    enable_annotations = sm.get("viz_enable_annotations")

    class_names = get_default_mitotic_classes()
    shortcuts = {}
    annotation_classes = ""

    if enable_annotations:
        subsection("Annotation Template")

        # Clear any previously-selected annotation file; only the "Load from
        # Annotation File" source below re-sets it. This is read by the Data
        # Viewer launcher so its napari loads the SAME file (not a fresh one).
        set_param("viz_selected_annotation_file", "", save=True)

        # Check for existing annotation files and saved templates
        annotations_dir = project_root / "annotations"
        templates_dir = project_root / "annotation_templates"
        existing_annotation_files = []
        existing_template_files = []

        if annotations_dir.exists():
            # Newest-first (by mtime) so the "Select Annotation File" selectbox
            # DEFAULTS to the most recent training set instead of an arbitrary
            # glob-order file. The old unsorted list defaulted to an OLDER file,
            # which then got loaded + saved by the Data Viewer's napari (the
            # user-reported "it loaded the wrong annotation file"). An explicit
            # pick still wins — the selectbox key persists the chosen value.
            existing_annotation_files = sorted(
                annotations_dir.glob("*.json"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
        if templates_dir.exists():
            existing_template_files = list(templates_dir.glob("*.json")) + list(templates_dir.glob("*.csv"))

        # Template source selection
        template_options = ["Mitotic Stages (Default)", "Custom Classes"]
        if existing_template_files:
            template_options.append("Load from Saved Template")
        if existing_annotation_files:
            template_options.append("Load from Annotation File")

        sm.radio(
            "Template Source",
            "viz_template_source",
            options=template_options,
            default="Mitotic Stages (Default)",
            horizontal=True,
            help="Choose where to get class definitions from",
        )
        template_source = sm.get("viz_template_source")

        # Get class names based on source
        if template_source == "Mitotic Stages (Default)":
            class_names = get_default_mitotic_classes()
            shortcuts = generate_shortcuts(class_names)

        elif template_source == "Load from Saved Template":
            template_file_names = [f.name for f in existing_template_files]
            selected_template_file = st.selectbox(
                "Select Saved Template",
                options=template_file_names,
                key="viz_load_template_file",
                help="Load class definitions from a saved template (JSON or CSV)",
            )
            loaded_classes = load_classes_from_annotation_file(templates_dir / selected_template_file)
            if loaded_classes:
                class_names = loaded_classes
                shortcuts = generate_shortcuts(class_names)
                st.success(f"Loaded {len(class_names)} classes from {selected_template_file}")
            else:
                st.warning("Could not load classes from template, using defaults")
                class_names = get_default_mitotic_classes()
                shortcuts = generate_shortcuts(class_names)

        elif template_source == "Load from Annotation File":
            ann_file_names = [f.name for f in existing_annotation_files]
            selected_ann_file = st.selectbox(
                "Select Annotation File",
                options=ann_file_names,
                key="viz_load_ann_file",
                help="Load class definitions from an existing annotation file",
            )
            if selected_ann_file:
                # Persist the chosen file so the Data Viewer's napari loads it.
                set_param(
                    "viz_selected_annotation_file",
                    str((annotations_dir / selected_ann_file).resolve()).replace("\\", "/"),
                    save=True,
                )
            loaded_classes = load_classes_from_annotation_file(annotations_dir / selected_ann_file)
            if loaded_classes:
                class_names = loaded_classes
                shortcuts = generate_shortcuts(class_names)
                st.success(f"Loaded {len(class_names)} classes from {selected_ann_file}")
            else:
                st.warning("Could not load classes from file, using defaults")
                class_names = get_default_mitotic_classes()
                shortcuts = generate_shortcuts(class_names)

        else:  # Custom Classes
            if "viz_custom_class_list" not in st.session_state:
                st.session_state.viz_custom_class_list = ["healthy", "apoptotic", "mitotic", "other"]

            current_shortcuts = generate_shortcuts(st.session_state.viz_custom_class_list)

            subsection("Edit Classes")

            # Show classes with remove buttons
            classes_to_remove = []
            for i, cls_name in enumerate(st.session_state.viz_custom_class_list):
                col_cls, col_rm = st.columns([4, 1])
                with col_cls:
                    shortcut = current_shortcuts.get(cls_name, "")
                    st.text(f"  [{shortcut}] {cls_name}" if shortcut else f"  [ ] {cls_name}")
                with col_rm:
                    if st.button("", key=f"viz_remove_{i}", icon=":material/close:", help=f"Remove {cls_name}"):
                        classes_to_remove.append(cls_name)

            for cls in classes_to_remove:
                st.session_state.viz_custom_class_list.remove(cls)
                st.rerun()

            # Add new class
            col_add1, col_add2 = st.columns([3, 1])
            with col_add1:
                new_class_name = st.text_input(
                    "New Class Name",
                    value="",
                    key="viz_new_class_input",
                    placeholder="Enter new class name...",
                    label_visibility="collapsed",
                )
            with col_add2:
                if st.button("Add", key="viz_add_class") or pressed_by_assistant("viz_add_class"):
                    if new_class_name.strip():
                        if new_class_name.strip() not in st.session_state.viz_custom_class_list:
                            st.session_state.viz_custom_class_list.append(new_class_name.strip())
                            st.rerun()
                        else:
                            st.warning("Class already exists")

            class_names = st.session_state.viz_custom_class_list
            shortcuts = current_shortcuts

        # ==================== SAVE TEMPLATE ====================
        subsection("Save Annotation Template")
        col_save1, col_save2, col_save3 = st.columns([2, 1, 1])

        with col_save1:
            sm.text_input(
                "Template Name",
                "viz_template_name",
                default="custom_annotation_template",
                placeholder="Enter descriptive template name...",
                help="Name for the saved template file",
            )
            template_name = sm.get("viz_template_name")

        with col_save2:
            sm.selectbox(
                "Format",
                "viz_template_format",
                options=["JSON", "CSV"],
                default="JSON",
                help="Output format for template file",
            )
            template_format = sm.get("viz_template_format")

        with col_save3:
            st.markdown("")  # Spacer to align button
            st.markdown("")
            if st.button("Save Template", key="viz_save_template") or pressed_by_assistant("viz_save_template"):
                if class_names:
                    templates_dir = project_root / "annotation_templates"
                    saved_path = save_annotation_template(
                        template_name=template_name,
                        class_names=class_names,
                        output_dir=templates_dir,
                        output_format=template_format.lower(),
                    )
                    if saved_path:
                        st.success(f"Template saved: {saved_path}")
                    else:
                        st.error("Failed to save template")
                else:
                    st.warning("No classes defined to save")

        # Display all classes with shortcuts
        subsection("Annotation Classes & Keyboard Shortcuts")
        num_cols = min(3, len(class_names)) if class_names else 1
        cols = st.columns(num_cols)
        for i, cls_name in enumerate(class_names):
            col_idx = i % num_cols
            shortcut = shortcuts.get(cls_name, "")
            with cols[col_idx]:
                if shortcut:
                    st.markdown(f"**`[{shortcut}]`** {cls_name}")
                else:
                    st.markdown(f"**`[ ]`** {cls_name}")
        st.caption(f"Total: {len(class_names)} classes. Press the shortcut key in Napari to quickly assign a class.")

        # Annotation file settings
        subsection("Annotation File Settings")
        col_ann1, col_ann2 = st.columns(2)

        with col_ann1:
            sm.text_input(
                "Annotation File Name",
                "viz_annotation_save_name",
                default="annotations",
                help="Base name for saving annotations",
            )

        with col_ann2:
            sm.checkbox(
                "Add timestamp to filename",
                "viz_ann_add_timestamp",
                default=True,
                help="Append datetime to prevent overwriting existing files",
            )

        # Build annotation_classes string for launch
        annotation_classes = ",".join(class_names)
        set_param("viz_custom_classes", annotation_classes, save=True)

        # ==================== EXPORT ANNOTATIONS FOR TRAINING ====================
        subsection("Export Annotations for Classifier Training")
        st.caption("Export annotations in normalized format compatible with classification training")

        col_exp1, col_exp2 = st.columns(2)

        with col_exp1:
            sm.text_input(
                "Export File Name",
                "viz_export_name",
                default="training_annotations",
                placeholder="training_annotations",
                help="Name for the exported annotations file",
            )
            export_name = sm.get("viz_export_name")

        with col_exp2:
            sm.selectbox(
                "Export Format",
                "viz_export_format",
                options=["CSV", "JSON"],
                default="CSV",
                help="CSV recommended for classifier training",
            )
            export_format = sm.get("viz_export_format")

        col_exp3, col_exp4 = st.columns(2)

        with col_exp3:
            sm.checkbox(
                "Add timestamp to export filename",
                "viz_export_add_timestamp",
                default=True,
                help="Append datetime to prevent overwriting existing exports",
            )
            export_add_timestamp = sm.get("viz_export_add_timestamp")

        with col_exp4:
            if st.button("Export for Training", key="viz_export_annotations") or pressed_by_assistant(
                "viz_export_annotations"
            ):
                annotations_dir = project_root / "annotations"
                annotations = load_annotations_for_export(annotations_dir)
                if annotations:
                    export_dir = project_root / "training_data"
                    # Build export filename with optional timestamp
                    from datetime import datetime

                    if export_add_timestamp:
                        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                        export_filename = f"{export_name}_{timestamp}"
                    else:
                        export_filename = export_name
                    export_path = export_dir / export_filename
                    saved_path = export_annotations_for_training(
                        annotations=annotations, output_path=export_path, output_format=export_format.lower()
                    )
                    if saved_path:
                        st.success(f"Exported {len(annotations)} annotations to: {saved_path}")
                        st.caption("Columns: object_id, timepoint, class_label, class_id, scene_id, confidence, source")
                    else:
                        st.error("Failed to export annotations")
                else:
                    st.warning("No annotations found in project. Create annotations in Napari first.")

    # ==================== DISPLAY OPTIONS ====================
    st.divider()
    with st.expander("Display Options", expanded=False):
        col1, col2 = st.columns(2)

        with col1:
            colormap_options = [
                "gray",
                "viridis",
                "plasma",
                "magma",
                "inferno",
                "green",
                "red",
                "blue",
                "cyan",
                "magenta",
            ]
            sm.selectbox(
                "Image Colormap",
                "viz_colormap",
                options=colormap_options,
                default="gray",
            )

            sm.checkbox(
                "Auto Contrast",
                "viz_auto_contrast",
                default=True,
            )

            sm.checkbox(
                "3D View",
                "viz_3d",
                default=False,
                help="Enable 3D rendering mode",
            )

        with col2:
            label_cmap_options = ["default", "random", "glasbey", "direct"]
            sm.selectbox(
                "Labels Colormap",
                "viz_label_colormap",
                options=label_cmap_options,
                default="default",
            )

            tracks_display_options = ["points", "lines", "both"]
            sm.selectbox(
                "Show Tracks As",
                "viz_tracks_display",
                options=tracks_display_options,
                default="both",
            )

            sm.checkbox(
                "Show Label Outlines Only",
                "viz_outlines",
                default=False,
            )

    # ==================== LAUNCH BUTTON ====================
    st.divider()
    if st.button("Launch Napari", type="primary", width="stretch"):
        # Get annotation filename settings
        ann_save_name = sm.get("viz_annotation_save_name") or "annotations"
        ann_add_timestamp = bool(sm.get("viz_ann_add_timestamp"))
        launch_napari_subprocess(
            selected_layers,
            params,
            project_root,
            enable_annotations=enable_annotations,
            annotation_classes=annotation_classes,
            annotation_save_name=ann_save_name,
            annotation_add_timestamp=ann_add_timestamp,
            image_dirs=image_dirs,
            mask_dirs=mask_dirs,
            source_type="zarr" if is_zarr_mode else "tif",
            viz_colormap=sm.get("viz_colormap") or "gray",
            viz_auto_contrast=bool(sm.get("viz_auto_contrast")),
            viz_3d=bool(sm.get("viz_3d")),
            viz_label_colormap=sm.get("viz_label_colormap") or "default",
            viz_tracks_display=sm.get("viz_tracks_display") or "both",
            viz_outlines=bool(sm.get("viz_outlines")),
        )


def render_preview_tab(params: dict, project_root: Path):
    """Render quick preview tab."""
    section("Quick Preview")
    st.info("View 2D slices without launching Napari")

    available_data = get_available_data(params, project_root)

    if not available_data:
        st.warning("No data available for preview")
        return

    # Data source selection
    preview_options = [name for _, name, _ in available_data]
    sm.selectbox(
        "Data Source",
        "preview_source",
        options=preview_options,
        default=preview_options[0] if preview_options else None,
    )
    preview_source = sm.get("preview_source")

    # Find selected source
    source_path = None
    source_type = None
    for data_id, name, path in available_data:
        if name == preview_source:
            source_path = path
            source_type = data_id
            break

    if source_path:
        col1, col2, col3 = st.columns(3)

        # U26: derive the Z slider bound from the file metadata instead of the
        # old hardcoded max_value=200 (which both over- and under-shot real
        # stacks). Reads only the TIFF header, not pixel data.
        _z_max = _cached_preview_z_bound(str(source_path), dir_mtime_token(Path(source_path)))
        # Clamp any stale persisted value so number_input never gets value>max.
        if int(st.session_state.get("preview_z", 0) or 0) > _z_max:
            st.session_state["preview_z"] = _z_max

        with col1:
            sm.number_input(
                "Z Slice",
                "preview_z",
                default=min(50, _z_max),
                min_value=0,
                max_value=_z_max,
            )
            z_slice = sm.get("preview_z")

        with col2:
            sm.number_input(
                "Channel",
                "preview_channel",
                default=0,
                min_value=0,
                max_value=max(0, get_param(params, "channel_count", 1) - 1),
            )
            channel = sm.get("preview_channel")

        with col3:
            sm.number_input(
                "Timepoint",
                "preview_timepoint",
                default=0,
                min_value=0,
                max_value=max(0, get_param(params, "num_timepoints", 1) - 1),
            )
            timepoint = sm.get("preview_timepoint")

        col1, col2 = st.columns(2)

        with col1:
            sm.checkbox("Show Colorbar", "preview_colorbar", default=True)
            show_colorbar = sm.get("preview_colorbar")
        with col2:
            sm.checkbox("Log Scale", "preview_log", default=False)
            use_log_scale = sm.get("preview_log")

        if st.button("Load Preview", key="viz_preview_btn", width="stretch") or pressed_by_assistant("viz_preview_btn"):
            render_preview_image(source_path, source_type, z_slice, channel, timepoint, show_colorbar, use_log_scale)
        else:
            last_preview = st.session_state.get(_PREVIEW_STATE_KEY)
            if last_preview and last_preview["signature"] == _preview_signature(
                source_path, z_slice, channel, timepoint, use_log_scale
            ):
                _show_preview(last_preview["image"], last_preview["caption"], last_preview["detail"])


def render_export_tab(params: dict, project_root: Path):
    """Render export options tab."""
    section("Export Visualizations")

    available_data = get_available_data(params, project_root)

    if not available_data:
        st.warning("No data available for export")
        return

    # Offer exactly the exports that have a typed request, so the picker cannot
    # list an option run_export would refuse.
    export_type_options = list(EXPORT_REQUEST_TYPES)
    sm.selectbox(
        "Export Type",
        "export_type",
        options=export_type_options,
        default="Max Projection",
    )
    export_type = sm.get("export_type")

    st.divider()

    # Common options
    col1, col2 = st.columns(2)

    with col1:
        format_options = get_formats_for_type(export_type)
        sm.selectbox(
            "Format",
            "export_format",
            options=format_options,
            default="PNG",
        )
        export_format = sm.get("export_format")

        scale_options = ["1x", "2x", "0.5x", "0.25x", "4x"]
        sm.selectbox(
            "Scale Factor",
            "export_scale",
            options=scale_options,
            default="1x",
        )

    with col2:
        sm.checkbox(
            "Add Scale Bar",
            "export_scalebar",
            default=True,
        )

        default_timestamp = "Movie" in export_type or "Video" in export_type
        sm.checkbox(
            "Add Timestamp",
            "export_timestamp",
            default=default_timestamp,
        )

    # Type-specific options
    st.divider()

    if export_type == "Max Projection":
        render_max_projection_options(params)
    elif export_type == "Z-Stack Movie":
        render_zstack_movie_options(params)
    elif export_type == "Track Overlay Video":
        render_track_overlay_options(params)
    elif export_type == "Feature Heatmap":
        render_feature_heatmap_options(params, project_root)
    elif export_type == "Montage":
        render_montage_options(params)
    elif export_type == "Timepoint Series":
        render_timepoint_series_options(params)

    # Output path
    st.divider()
    export_dir = project_root / "visualizations"

    sm.text_input(
        "Export Directory",
        "export_path",
        default=str(export_dir),
    )
    export_path = sm.get("export_path")

    default_export_name = f"{export_type.lower().replace(' ', '_')}_{datetime.now():%Y%m%d_%H%M%S}"
    sm.text_input(
        "File Name (without extension)",
        "export_name",
        default=default_export_name,
    )
    export_name = sm.get("export_name")

    if st.button("Export", type="primary", width="stretch", key="viz_export_btn") or pressed_by_assistant(
        "viz_export_btn"
    ):
        run_export(export_type, export_format, export_path, export_name, params, project_root)


def render_figures_tab(params: dict, project_root: Path):
    """Render publication figures tab."""
    section("Publication Figures")

    figure_type_options = [
        "Cell Count Over Time",
        "Track Statistics",
        "Feature Distribution",
        "Classification Summary",
        "Spatial Distribution",
    ]
    sm.selectbox(
        "Figure Type",
        "figure_type",
        options=figure_type_options,
        default="Cell Count Over Time",
    )
    figure_type = sm.get("figure_type")

    st.divider()

    # Figure dimensions
    col1, col2, col3 = st.columns(3)

    with col1:
        sm.number_input(
            "Width (inches)",
            "fig_width",
            default=8.0,
            min_value=2.0,
            max_value=20.0,
            step=0.5,
        )

    with col2:
        sm.number_input(
            "Height (inches)",
            "fig_height",
            default=6.0,
            min_value=2.0,
            max_value=20.0,
            step=0.5,
        )

    with col3:
        sm.number_input(
            "DPI",
            "fig_dpi",
            default=300,
            min_value=72,
            max_value=600,
            step=50,
        )

    # Style options
    col1, col2 = st.columns(2)

    with col1:
        style_options = ["default", "seaborn", "ggplot", "bmh", "fivethirtyeight"]
        sm.selectbox(
            "Style",
            "fig_style",
            options=style_options,
            default="default",
        )

    with col2:
        sm.number_input(
            "Font Size",
            "fig_fontsize",
            default=12,
            min_value=6,
            max_value=24,
        )

    # Type-specific options
    st.divider()

    if figure_type == "Cell Count Over Time":
        render_cell_count_figure_options(params)
    elif figure_type == "Track Statistics":
        render_track_stats_figure_options(params)
    elif figure_type == "Feature Distribution":
        render_feature_dist_figure_options(params, project_root)
    elif figure_type == "Classification Summary":
        render_classification_figure_options(params)
    elif figure_type == "Spatial Distribution":
        render_spatial_figure_options(params)

    if st.button("Generate Figure", type="primary", width="stretch", key="viz_figure_btn") or pressed_by_assistant(
        "viz_figure_btn"
    ):
        generate_figure(figure_type, params, project_root)
    else:
        last_figure = st.session_state.get(_FIGURE_STATE_KEY)
        if last_figure and last_figure["signature"] == _figure_signature(figure_type, params, project_root):
            _show_generated_figure(last_figure["fig"], last_figure["saved_to"])


# ==================== HELPER FUNCTIONS ====================


def _resolve_path(path_str: str, project_root: Path) -> Path | None:
    """Resolve a path string to an absolute Path, checking if it exists."""
    if not path_str:
        return None
    path = Path(path_str)
    if path.is_absolute():
        return path if path.exists() else None
    # Try relative to project root
    rel_path = project_root / path_str
    if rel_path.exists():
        return rel_path
    return None


def get_available_data(params: dict, project_root: Path) -> list:
    """Check if data is available for napari visualization.

    Returns a simple list indicating what data types are available.
    The actual data loading is handled by the bfs2.visualization module.

    Uses the same path resolution logic as render_napari_tab:
    - seg_output_folder is relative to project_root/segmented/
    - preproc_output_folder is relative to project_root/preprocessed/
    - track_masks_folder is relative to project_root
    """
    available_data = []

    # Check for mask/tracking data (required for visualization)
    track_masks = get_param(params, "track_masks_folder", "")
    seg_output = get_param(params, "seg_output_folder", "")

    mask_dir = None

    # Check for tracked masks first
    # track_masks_folder is relative to project_root
    if track_masks:
        track_path = _resolve_path(track_masks, project_root)
        if track_path:
            # Tracked folder is in tracked/ subfolder (like preprocessed/ and segmented/)
            tracked_dir = project_root / "tracked" / f"{track_path.name}_tracked"
            if tracked_dir.exists():
                mask_dir = tracked_dir
                available_data.append(("tracked", f"Tracked Masks: {tracked_dir.name}", str(tracked_dir)))
            elif track_path.exists():
                mask_dir = track_path
                available_data.append(("masks", f"Masks: {track_path.name}", str(track_path)))

    # Check segmentation output
    # seg_output_folder is relative to project_root/segmented/
    if not mask_dir and seg_output:
        # First try as relative to segmented/
        seg_path = project_root / "segmented" / seg_output
        if seg_path.exists():
            mask_dir = seg_path
            available_data.append(("masks", f"Segmentation: {seg_path.name}", str(seg_path)))
        else:
            # Fall back to direct resolution
            seg_path = _resolve_path(seg_output, project_root)
            if seg_path:
                mask_dir = seg_path
                available_data.append(("masks", f"Segmentation: {seg_path.name}", str(seg_path)))

    # Check for raw/preprocessed images
    raw_path = get_param(params, "raw", "")
    preprocess_output = get_param(params, "preproc_output_folder", "")

    # preproc_output_folder is relative to project_root/preprocessed/
    if preprocess_output:
        # First try as relative to preprocessed/
        preprocess_path = project_root / "preprocessed" / preprocess_output
        if preprocess_path.exists():
            available_data.append(("images", f"Preprocessed: {preprocess_path.name}", str(preprocess_path)))
        else:
            # Fall back to direct resolution
            preprocess_path = _resolve_path(preprocess_output, project_root)
            if preprocess_path:
                available_data.append(("images", f"Preprocessed: {preprocess_path.name}", str(preprocess_path)))

    if raw_path:
        raw_path_obj = Path(raw_path)
        if raw_path_obj.exists():
            if raw_path_obj.suffix.lower() in [".nd2"]:
                available_data.append(("raw", f"Raw: {raw_path_obj.name}", raw_path))
            elif raw_path_obj.is_dir():
                # Check if it contains image files (not just a CSV)
                has_images = list(raw_path_obj.glob("**/*.tif"))[:1] or list(raw_path_obj.glob("**/*.nd2"))[:1]
                if has_images:
                    available_data.append(("raw", f"Raw: {raw_path_obj.name}", raw_path))

    return available_data


def get_formats_for_type(export_type: str) -> list:
    """Get valid export formats for a given export type."""
    if export_type == "Max Projection":
        # Raster only: _write_projection_image cannot emit a vector container,
        # so offering SVG/PDF here only produces an export error at click time.
        return ["PNG", "TIFF"]
    if "Movie" in export_type or "Video" in export_type:
        return ["MP4", "GIF", "AVI", "WebM"]
    elif "Series" in export_type or "Montage" in export_type:
        return ["PNG", "TIFF", "PDF"]
    else:
        return ["PNG", "TIFF", "SVG", "PDF"]


def render_max_projection_options(params: dict):
    """Render max projection export options."""
    subsection("Max Projection Options")

    col1, col2 = st.columns(2)

    with col1:
        # Offer exactly the reductions MaxProjectionExportRequest accepts, so the
        # widget and the validator cannot drift apart.
        proj_type_options = list(PROJECTION_TYPES)
        sm.selectbox(
            "Projection Type",
            "proj_type",
            options=proj_type_options,
            default="max",
        )

        sm.text_input(
            "Z Range (e.g., 10-50, empty for all)",
            "proj_z_range",
            default="",
        )

    with col2:
        sm.checkbox(
            "Overlay Segmentation",
            "proj_overlay_masks",
            default=False,
        )

        if sm.get("proj_overlay_masks"):
            sm.slider(
                "Overlay Opacity",
                "proj_opacity",
                default=0.3,
                min_value=0.0,
                max_value=1.0,
            )


def render_zstack_movie_options(params: dict):
    """Render Z-stack movie options."""
    subsection("Z-Stack Movie Options")

    col1, col2 = st.columns(2)

    with col1:
        sm.number_input(
            "FPS",
            "zstack_fps",
            default=10,
            min_value=1,
            max_value=60,
        )

        sm.checkbox(
            "Bounce (play forward then backward)",
            "zstack_bounce",
            default=False,
        )

    with col2:
        sm.number_input(
            "Number of Loops (0=infinite)",
            "zstack_loops",
            default=0,
            min_value=0,
            max_value=100,
        )


def render_track_overlay_options(params: dict):
    """Render track overlay video options."""
    subsection("Track Overlay Options")

    col1, col2 = st.columns(2)

    with col1:
        sm.number_input(
            "FPS",
            "track_fps",
            default=10,
            min_value=1,
            max_value=60,
        )

        sm.number_input(
            "Track Tail Length (frames)",
            "track_tail",
            default=10,
            min_value=1,
            max_value=100,
        )

    with col2:
        # Offer exactly the modes the exporter implements (TRACK_COLOR_MODES),
        # so the widget and the request validator cannot drift apart.
        sm.selectbox(
            "Color Tracks By",
            "track_color_by",
            options=list(TRACK_COLOR_MODES),
            default="track_id",
        )

        sm.checkbox(
            "Show Track IDs",
            "track_show_ids",
            default=False,
        )


def render_feature_heatmap_options(params: dict, project_root: Path):
    """Render feature heatmap options."""
    subsection("Feature Heatmap Options")

    # Try to load feature names
    feature_names = []
    metadata_cols = {
        "scene_id",
        "timepoint",
        "object_id",
        "label_id",
        "track_id",
        "scene",
        "t",
        "cp_channel",
        "cp_mask_type",
    }

    # Try parquet first, then CSV
    features_path = project_root / "features" / "features.parquet"
    if not features_path.exists():
        features_path = project_root / "features" / "features.csv"

    if features_path.exists():
        try:
            import pandas as pd

            if features_path.suffix == ".parquet":
                df = pd.read_parquet(features_path)
            else:
                df = pd.read_csv(features_path, nrows=1)
            # Get numeric columns excluding metadata
            feature_names = [
                c
                for c in df.columns
                if c not in metadata_cols and df[c].dtype in ["float64", "float32", "int64", "int32"]
            ]
        except Exception:
            pass

    if not feature_names:
        st.warning("No feature data found. Run feature extraction first.")
        return

    sm.selectbox(
        "Feature to Visualize",
        "heatmap_feature",
        options=feature_names,
        default=feature_names[0],
    )

    col1, col2 = st.columns(2)

    with col1:
        heatmap_cmap_options = ["viridis", "plasma", "coolwarm", "RdBu_r", "jet"]
        sm.selectbox(
            "Colormap",
            "heatmap_cmap",
            options=heatmap_cmap_options,
            default="viridis",
        )

    with col2:
        sm.checkbox(
            "Normalize Values",
            "heatmap_normalize",
            default=True,
        )


def render_montage_options(params: dict):
    """Render montage options."""
    subsection("Montage Options")

    col1, col2 = st.columns(2)

    with col1:
        sm.number_input(
            "Number of Columns",
            "montage_cols",
            default=4,
            min_value=1,
            max_value=10,
        )

        sm.number_input(
            "Spacing (pixels)",
            "montage_spacing",
            default=5,
            min_value=0,
            max_value=50,
        )

    with col2:
        # Offer exactly the panel sources MontageExportRequest accepts, so the
        # widget and the validator cannot drift apart.
        montage_type_options = list(MONTAGE_TYPES)
        sm.selectbox(
            "Montage Type",
            "montage_type",
            options=montage_type_options,
            default="timepoints",
        )


def render_timepoint_series_options(params: dict):
    """Render timepoint series options."""
    subsection("Timepoint Series Options")

    col1, col2 = st.columns(2)

    with col1:
        sm.number_input(
            "Timepoint Step",
            "series_step",
            default=1,
            min_value=1,
            max_value=50,
        )

    with col2:
        sm.number_input(
            "Number of Frames (0=all)",
            "series_num",
            default=0,
            min_value=0,
            max_value=500,
        )


def render_cell_count_figure_options(params: dict):
    """Render cell count figure options."""
    subsection("Cell Count Options")

    col1, col2 = st.columns(2)

    with col1:
        count_group_options = ["none", "class", "scene"]
        sm.selectbox(
            "Group By",
            "count_group",
            options=count_group_options,
            default="none",
        )

    with col2:
        sm.checkbox(
            "Show Error Bars",
            "count_error",
            default=True,
        )


def render_track_stats_figure_options(params: dict):
    """Render track statistics figure options."""
    subsection("Track Statistics Options")

    track_metrics_options = ["track_length", "displacement", "velocity", "msd", "directionality"]
    sm.multiselect(
        "Metrics to Plot",
        "track_metrics",
        options=track_metrics_options,
        default=["track_length", "velocity"],
    )


def render_feature_dist_figure_options(params: dict, project_root: Path):
    """Render feature distribution figure options."""
    subsection("Feature Distribution Options")

    # Load feature names if possible
    feature_names = []
    metadata_cols = {
        "scene_id",
        "timepoint",
        "object_id",
        "label_id",
        "track_id",
        "scene",
        "t",
        "cp_channel",
        "cp_mask_type",
    }

    # Try parquet first, then CSV
    features_path = project_root / "features" / "features.parquet"
    if not features_path.exists():
        features_path = project_root / "features" / "features.csv"

    if features_path.exists():
        try:
            import pandas as pd

            if features_path.suffix == ".parquet":
                df = pd.read_parquet(features_path)
            else:
                df = pd.read_csv(features_path, nrows=1)  # Just need columns
            # Get numeric columns excluding metadata
            feature_names = [
                c
                for c in df.columns
                if c not in metadata_cols and df[c].dtype in ["float64", "float32", "int64", "int32"]
            ][:50]
        except Exception:
            pass

    if not feature_names:
        st.warning("No feature data found. Run feature extraction first.")
        return

    default_features = feature_names[:3]

    sm.multiselect(
        "Features to Plot",
        "dist_features",
        options=feature_names,
        default=default_features,
    )

    dist_plot_type_options = ["histogram", "violin", "box", "density"]
    sm.selectbox(
        "Plot Type",
        "dist_plot_type",
        options=dist_plot_type_options,
        default="histogram",
    )


def render_classification_figure_options(params: dict):
    """Render classification figure options."""
    subsection("Classification Summary Options")

    class_plot_options = ["pie", "bar", "stacked_bar", "confusion_matrix"]
    sm.selectbox(
        "Plot Type",
        "class_plot_type",
        options=class_plot_options,
        default="pie",
    )


def render_spatial_figure_options(params: dict):
    """Render spatial distribution figure options."""
    subsection("Spatial Distribution Options")

    spatial_proj_options = ["xy", "xz", "yz", "3d"]
    sm.selectbox(
        "Projection",
        "spatial_projection",
        options=spatial_proj_options,
        default="xy",
    )

    spatial_color_options = ["density", "class", "timepoint", "track_id"]
    sm.selectbox(
        "Color By",
        "spatial_color",
        options=spatial_color_options,
        default="density",
    )


def tracked_mask_dir_first(mask_dirs: list[Path]) -> list[Path]:
    """Move the first tracked mask folder to the front of ``mask_dirs``.

    The viewer treats ``mask_dirs[0]`` as the primary source, and only the
    primary gets the Tracks layer, the lineage tree and track picking; every
    other folder loads as plain labels. The selection order is whatever the
    multiselect (or the saved CSV row) holds, so picking a segmentation folder
    before a tracked one silently dropped the tracks.

    A tracked folder is ``tracked/<x>``, ``ZarrOut/tracked[/<x>]``,
    ``[ZarrOut/]TRACK_zarr`` or ``<x>_tracked`` -- every tracked source
    ``scan_mask_directories`` offers.
    """
    for i, d in enumerate(mask_dirs):
        if d.name.endswith("_tracked") or {"tracked", "track_zarr"} & {d.name.lower(), d.parent.name.lower()}:
            return [d, *mask_dirs[:i], *mask_dirs[i + 1 :]]
    return list(mask_dirs)


def launch_napari_subprocess(
    selected_layers: list,
    params: dict,
    project_root: Path,
    enable_annotations: bool = False,
    annotation_classes: str = "",
    annotation_save_name: str = "annotations",
    annotation_add_timestamp: bool = True,
    image_dirs: list[Path] | None = None,
    mask_dirs: list[Path] | None = None,
    source_type: str = "tif",
    viz_colormap: str = "gray",
    viz_auto_contrast: bool = True,
    viz_3d: bool = False,
    viz_label_colormap: str = "default",
    viz_tracks_display: str = "both",
    viz_outlines: bool = False,
):
    """Launch Napari in a separate process using the BFS2 visualization module.

    This is a direct copy of the BFS annotation tool (scripts/launch_annotator.py)
    for proper multi-channel image, mask, and track loading with annotation support.

    Parameters
    ----------
    selected_layers : list
        Not used (kept for compatibility)
    params : dict
        Parameters dictionary
    project_root : Path
        Project root directory
    enable_annotations : bool
        If True, enables the annotation widget for cell classification
    annotation_classes : str
        Comma-separated list of custom annotation class names
    annotation_save_name : str
        Base name for annotation file (without extension)
    annotation_add_timestamp : bool
        If True, adds timestamp to annotation filename
    image_dirs : list[Path], optional
        List of image directories to load
    mask_dirs : list[Path], optional
        List of mask directories to load
    viz_colormap : str
        Image layer colormap. Default "gray" reproduces current behavior.
    viz_auto_contrast : bool
        If True (default), image contrast limits are auto-reset on load.
    viz_3d : bool
        If True, switch the viewer to 3D (ndisplay=3) after the initial load.
    viz_label_colormap : str
        Labels colormap mode for NON-TRACKED mask layers only. One of
        "default" (no override), "random", "glasbey", "direct".
    viz_tracks_display : str
        Tracks display mode: "both" (default), "points", or "lines".
    viz_outlines : bool
        If True, render Labels layers as outlines only (contour=1).
    """
    import subprocess
    import sys

    # Use provided directories if available, otherwise fall back to params
    if mask_dirs and len(mask_dirs) > 0:
        # The first mask directory is primary for VisualizationState
        mask_dirs = tracked_mask_dir_first(mask_dirs)
        mask_dir = str(mask_dirs[0])
        additional_mask_dirs = [str(d) for d in mask_dirs[1:]] if len(mask_dirs) > 1 else []
        st.info(f"Loading {len(mask_dirs)} mask source(s): {[d.name for d in mask_dirs]}")
    else:
        # Fall back to param-based discovery
        track_masks = get_param(params, "track_masks_folder", "")
        seg_output = get_param(params, "seg_output_folder", "")
        mask_dir = ""
        additional_mask_dirs = []

        if track_masks:
            track_path = _resolve_path(track_masks, project_root)
            if track_path:
                tracked_dir = project_root / "tracked" / f"{track_path.name}_tracked"
                if tracked_dir.exists():
                    mask_dir = str(tracked_dir)
                elif track_path.exists():
                    mask_dir = str(track_path)

        if not mask_dir and seg_output:
            seg_path = project_root / "segmented" / seg_output
            if seg_path.exists():
                mask_dir = str(seg_path)
            else:
                seg_path = _resolve_path(seg_output, project_root)
                if seg_path:
                    mask_dir = str(seg_path)

    if image_dirs and len(image_dirs) > 0:
        # Use the first image directory as primary for VisualizationState
        raw_dir = str(image_dirs[0])
        additional_raw_dirs = [str(d) for d in image_dirs[1:]] if len(image_dirs) > 1 else []
        st.info(f"Loading {len(image_dirs)} image source(s): {[d.name for d in image_dirs]}")
    else:
        # Fall back to param-based discovery
        raw_path_param = get_param(params, "raw", "")
        preprocess_output = get_param(params, "preproc_output_folder", "")
        raw_dir = ""
        additional_raw_dirs = []

        if preprocess_output:
            preprocess_path = project_root / "preprocessed" / preprocess_output
            if preprocess_path.exists():
                raw_dir = str(preprocess_path)
            else:
                preprocess_path = _resolve_path(preprocess_output, project_root)
                if preprocess_path:
                    raw_dir = str(preprocess_path)

        # Auto-discover preprocessed folder if not set but mask_dir is available
        if not raw_dir and mask_dir:
            preprocessed_root = project_root / "preprocessed"
            if preprocessed_root.exists():
                mask_dir_path = Path(mask_dir)
                mask_positions = {d.name for d in mask_dir_path.iterdir() if d.is_dir()}
                for preproc_candidate in preprocessed_root.iterdir():
                    if preproc_candidate.is_dir():
                        preproc_positions = {d.name for d in preproc_candidate.iterdir() if d.is_dir()}
                        if mask_positions & preproc_positions:
                            sample_pos = list(mask_positions & preproc_positions)[0]
                            sample_path = preproc_candidate / sample_pos
                            if list(sample_path.glob("*.tif"))[:1]:
                                raw_dir = str(preproc_candidate)
                                break

        if not raw_dir and raw_path_param:
            raw_path_obj = Path(raw_path_param)
            if raw_path_obj.exists() and raw_path_obj.is_dir():
                has_images = list(raw_path_obj.glob("*/*.tif"))[:1] or list(raw_path_obj.glob("*/*.tiff"))[:1]
                if has_images:
                    raw_dir = str(raw_path_obj)

    # Get voxel sizes. A blank param is "" rather than None, so the old
    # ``is not None`` guard let float("") through and raised; a missing row fell
    # through to 1.0, which renders an anisotropic stack as a cube with nothing
    # said about it. Both now degrade to 1.0 *visibly*.
    voxel_z = _positive_float(get_param(params, "voxel_z_um", None))
    voxel_xy = _positive_float(get_param(params, "voxel_xy_um", None))
    # A 2-D image has no Z step to set and no Z to compress.
    single_plane = source_type != "zarr" and bool(mask_dir) and mask_plane_count(mask_dir) == 1
    if voxel_xy is None or (voxel_z is None and not single_plane):
        st.warning(
            "Voxel size is not set in this project, so napari will show the stack at "
            "1:1:1 scale and Z will look compressed. Set Voxel XY / Voxel Z on the "
            "Load Data page for correct physical proportions."
        )
    voxel_z = voxel_z or 1.0
    voxel_xy = voxel_xy or 1.0

    # Convert paths for safe embedding (handle Windows backslashes)
    safe_raw_dir = str(raw_dir).replace("\\", "/") if raw_dir else ""
    safe_mask_dir = str(mask_dir).replace("\\", "/") if mask_dir else ""
    # Async slicing exists here only to serve 3D view, and its worker thread
    # has deadlocked a 2D session; don't pay that risk when 2D was requested.
    async_slicing_default = "1" if viz_3d else "0"
    safe_project_root = str(project_root).replace("\\", "/")

    # Convert additional directories (initialized above based on provided lists)
    try:
        safe_additional_raw_dirs = [d.replace("\\", "/") for d in additional_raw_dirs] if additional_raw_dirs else []
    except NameError:
        safe_additional_raw_dirs = []
    try:
        safe_additional_mask_dirs = [d.replace("\\", "/") for d in additional_mask_dirs] if additional_mask_dirs else []
    except NameError:
        safe_additional_mask_dirs = []

    if not safe_mask_dir:
        st.error("No mask directory found. Run segmentation or tracking first.")
        return

    # Annotations file path - build from save_name with optional timestamp
    from datetime import datetime

    if annotation_add_timestamp:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        annotations_filename = f"{annotation_save_name}_{timestamp}.json"
    else:
        annotations_filename = f"{annotation_save_name}.json"
    annotations_file = str(project_root / "annotations" / annotations_filename).replace("\\", "/")

    # Safe annotation classes string
    safe_annotation_classes = annotation_classes.replace('"', '\\"') if annotation_classes else ""

    # Coerce Display-Options against fixed allow-lists before embedding into the
    # generated script (defensive injection guard; values come from selectboxes).
    _colormap_allowed = {
        "gray",
        "viridis",
        "plasma",
        "magma",
        "inferno",
        "green",
        "red",
        "blue",
        "cyan",
        "magenta",
    }
    safe_viz_colormap = viz_colormap if viz_colormap in _colormap_allowed else "gray"
    safe_viz_label_colormap = (
        viz_label_colormap if viz_label_colormap in {"default", "random", "glasbey", "direct"} else "default"
    )
    safe_viz_tracks_display = viz_tracks_display if viz_tracks_display in {"both", "points", "lines"} else "both"

    # Build the script - supports multiple image and mask directories
    script = rf'''#!/usr/bin/env python
"""
Napari visualization launched from BFS2 Streamlit UI.
Supports multiple image and mask sources loaded as separate layers.
"""
import faulthandler
import os
import sys

# Dump a native traceback if the interpreter hard-crashes. A Qt/PySide6
# segfault or stack overflow never reaches Python's excepthook, so without
# this the launch log stays completely silent -- which is exactly what a
# crashed annotation session looks like. faulthandler writes straight to the
# stderr file descriptor, so its output survives the crash even though
# Python's own buffered prints may not.
faulthandler.enable()

# Napari async slicing, on ONLY when this launch actually asked for 3D view —
# that is its sole justification (slicing 4D Dask arrays in 3D). Its worker
# thread has been caught deadlocked against the main thread's dims-slider
# update during a 2D-mode session, where it was buying nothing. setdefault, so
# NAPARI_ASYNC in the environment still overrides. Full note in
# bfs2/scripts/launch_annotator.py.
os.environ.setdefault("NAPARI_ASYNC", "{async_slicing_default}")

# Add BFS2 to path
sys.path.insert(0, r"{safe_project_root}")

import napari
from pathlib import Path

from bfs2.visualization import (
    VisualizationState,
    create_position_selector_widget,
    create_track_filter_widget,
    discover_positions,
    load_additional_layers,
)
from bfs2.visualization.resolution_scale_widget import apply_dock_features_to_all_viewer_docks
from bfs2.visualization.zarr_loaders import discover_positions_zarr

# Configuration - primary directories for VisualizationState
raw_dir = r"{safe_raw_dir}"
mask_dir = r"{safe_mask_dir}"
voxel_size = ({voxel_z}, {voxel_xy}, {voxel_xy})
enable_annotations = {str(enable_annotations)}
annotations_file = r"{annotations_file}"
annotation_classes_str = "{safe_annotation_classes}"
source_type = "{source_type}"

# Display options forwarded from the BFS2 Streamlit Display-Options panel.
# All values are NO-OP at their registered defaults (reproduce current behavior).
viz_colormap = "{safe_viz_colormap}"
viz_auto_contrast = {str(bool(viz_auto_contrast))}
viz_3d = {str(bool(viz_3d))}
viz_label_colormap = "{safe_viz_label_colormap}"
viz_tracks_display = "{safe_viz_tracks_display}"
viz_outlines = {str(bool(viz_outlines))}

# Additional directories to load as extra layers
additional_raw_dirs = {safe_additional_raw_dirs}
additional_mask_dirs = {safe_additional_mask_dirs}

print(f"[INFO] Source type: {{source_type}}")
print(f"[INFO] Primary raw dir: {{raw_dir}}")
print(f"[INFO] Primary mask dir: {{mask_dir}}")
if additional_raw_dirs:
    print(f"[INFO] Additional raw dirs: {{additional_raw_dirs}}")
if additional_mask_dirs:
    print(f"[INFO] Additional mask dirs: {{additional_mask_dirs}}")
print(f"[INFO] Voxel size: {{voxel_size}}")
print(f"[INFO] Annotations enabled: {{enable_annotations}}")
if annotation_classes_str:
    print(f"[INFO] Custom annotation classes: {{annotation_classes_str}}")

# Debug: Check for tracking_data.json files (only for TIF; zarr loader handles its own search)
if source_type != "zarr":
    print("[DEBUG] Searching for tracking_data.json files...")
    import glob
    json_files = glob.glob(os.path.join(mask_dir, "**/tracking_data.json"), recursive=True)
    if json_files:
        print(f"[INFO] Found {{len(json_files)}} tracking_data.json files:")
        for jf in json_files[:5]:
            print(f"  - {{jf}}")
    else:
        print("[WARN] No tracking_data.json files found in mask_dir")
        # List structure to help debug
        try:
            for pos_dir in os.listdir(mask_dir)[:3]:
                pos_path = os.path.join(mask_dir, pos_dir)
                if os.path.isdir(pos_path):
                    contents = os.listdir(pos_path)[:10]
                    print(f"[DEBUG] {{pos_dir}}/: {{contents}}")
        except Exception as e:
            print(f"[DEBUG] Error listing directories: {{e}}")

# Initialize state (line 196-200 of launch_annotator.py)
state = VisualizationState(voxel_size=voxel_size)
state.source_type = source_type
state.raw_dir = raw_dir
state.mask_dir = mask_dir
state.image_channels = None  # Load all
state.mask_channels = None   # Load all
state.additional_mask_dirs = additional_mask_dirs
state.additional_raw_dirs = additional_raw_dirs

if source_type == "zarr":
    state.zarr_raw_dir = raw_dir
    state.zarr_mask_dir = mask_dir
    all_positions = discover_positions_zarr(mask_dir)
else:
    # Discover available positions (line 225 of launch_annotator.py)
    all_positions = discover_positions(mask_dir)

if not all_positions:
    print(f"[ERROR] No valid positions found in {{mask_dir}}")
    print("[INFO] Looking for subdirectories with *_tracked.tif, *_cp_masks.tif, or *.tif files")
    # List contents of mask_dir for debugging
    try:
        contents = os.listdir(mask_dir)
        print(f"[DEBUG] Contents of mask_dir: {{contents[:20]}}")
        for item in contents[:5]:
            item_path = os.path.join(mask_dir, item)
            if os.path.isdir(item_path):
                subcontents = os.listdir(item_path)[:10]
                print(f"[DEBUG] Contents of {{item}}: {{subcontents}}")
    except Exception as e:
        print(f"[DEBUG] Could not list mask_dir: {{e}}")
    sys.exit(1)

state.available_positions = all_positions
print(f"[INFO] Found {{len(all_positions)}} positions: {{all_positions}}")

# Create viewer (line 242 of launch_annotator.py)
state.viewer = napari.Viewer(title="BFS2 Visualization")

# Patch napari's built-in dock widgets (Layer Controls, Layer List, Console)
# so their "float this panel" buttons produce movable/resizable windows.
apply_dock_features_to_all_viewer_docks(state.viewer)

# Create the position selector widget (line 246 of launch_annotator.py)
print(f"[INFO] Creating position selector widget with {{len(state.available_positions)}} positions")
position_selector_widget = create_position_selector_widget(state, state.available_positions)


def _apply_display_options(state):
    """Apply BFS2 Streamlit Display-Options to the current viewer layers.

    NO-OP at defaults (gray / auto-contrast / 2D / default cmap / both / no
    outline) so the default scientific view is unchanged. ``viz_label_colormap``
    is applied ONLY to NON-TRACKED ("masks") labels layers so the tracked
    label<->track color synchronization is preserved.
    """
    import napari.layers

    v = state.viewer
    for layer in list(v.layers):
        try:
            if isinstance(layer, napari.layers.Image):
                if viz_colormap and viz_colormap != "gray":
                    layer.colormap = viz_colormap  # add_image_layer set gray/green
                # viz_auto_contrast=True re-derives contrast limits from the data;
                # False leaves the post-load limits untouched.
                if viz_auto_contrast:
                    try:
                        layer.reset_contrast_limits()
                    except Exception as e:
                        print(f"[WARN] reset_contrast_limits: {{e}}")
            elif isinstance(layer, napari.layers.Labels):
                if viz_outlines:
                    layer.contour = 1  # outline-only
                # Only override colormap on NON-TRACKED masks layers so the
                # tracked-label<->track color sync (set in widgets.py) survives.
                is_tracked_layer = "tracked" in layer.name.lower()
                if not is_tracked_layer and viz_label_colormap != "default":
                    if viz_label_colormap == "random":
                        try:
                            layer.colormap = napari.utils.colormaps.label_colormap(49)
                        except Exception as e:
                            print(f"[WARN] label colormap: {{e}}")
                    elif viz_label_colormap == "glasbey":
                        try:
                            layer.colormap = "glasbey"
                        except Exception as e:
                            print(f"[WARN] glasbey: {{e}}")
                    elif viz_label_colormap == "direct":
                        try:
                            layer.show_selected_label = True
                        except Exception as e:
                            print(f"[WARN] direct: {{e}}")
            elif isinstance(layer, napari.layers.Tracks):
                if viz_tracks_display == "points":
                    layer.tail_length = 0
                elif viz_tracks_display == "lines":
                    layer.head_length = 0
                # "both" -> leave add_tracks_layer defaults (tail_length=10, head_length=0)
        except Exception as e:
            print(f"[WARN] Could not apply display options to {{layer.name}}: {{e}}")
    if viz_3d:
        try:
            v.dims.ndisplay = 3
            print("[INFO] 3D view enabled from Display Options")
        except Exception as e:
            print(f"[WARN] Could not set 3D view: {{e}}")


# Create the track filter widget (line 252 of launch_annotator.py)
print("[INFO] Creating track filter widget")
track_filter_widget = create_track_filter_widget(state)
state.track_filter_widget = track_filter_widget

# Add the widgets to viewer (re-enable floating so panels can be detached)
def _add_floatable(widget, **kwargs):
    dw = state.viewer.window.add_dock_widget(widget, **kwargs)
    from bfs2.visualization.resolution_scale_widget import _apply_dock_features

    _apply_dock_features(dw)
    return dw

_add_floatable(position_selector_widget, area="left", name="Position Selector")
_add_floatable(track_filter_widget, area="left", name="Track Filter")

# Resolution scale widget — lets the user pick which pyramid level gets
# rendered in 3D volume mode so napari does not default to the coarsest
# level. Safe to attach before layers are loaded; it reacts to layer
# insertions automatically.
try:
    from bfs2.visualization.resolution_scale_widget import add_resolution_widget
    add_resolution_widget(state.viewer, area="right")
    print("[INFO] Resolution scale widget attached")
except Exception as _rs_exc:
    print(f"[WARN] Could not attach resolution scale widget: {{_rs_exc}}")

# Load the first position by default (line 264-272 of launch_annotator.py)
if state.available_positions:
    print(f"[INFO] Loading default position: {{state.available_positions[0]}}")
    try:
        position_selector_widget()
        print("[DEBUG] Default position loaded successfully")
        # Check if tracks were loaded
        if state.current_track_data is not None:
            print(f"[INFO] Tracks loaded: {{len(state.current_track_data)}} track points")
        else:
            print("[WARN] No track data loaded - check for tracking_data.json in position folder")
    except Exception as e:
        print(f"[ERROR] Failed to load default position: {{e}}")
        import traceback
        traceback.print_exc()

# Apply the forwarded Display-Options to the freshly loaded layers, then re-apply
# on every scene switch (layers are recreated by the scene selector each load).
# The lambda drops the scene_id arg passed by on_scene_loaded_callbacks.
_apply_display_options(state)
state.on_scene_loaded_callbacks.append(lambda _sid: _apply_display_options(state))

# Additional mask/image layers are now loaded automatically by the scene selector
# via load_additional_layers when state.additional_mask_dirs / additional_raw_dirs are set.

# Add annotation widget if enabled (line 275-317 of launch_annotator.py)
if enable_annotations:
    from bfs2.classification.annotations import AnnotationTemplate, AnnotationClass
    from bfs2.classification.annotation_manager import CellAnnotationManager
    from bfs2.visualization import create_full_annotation_interface

    # Function to create template from custom classes (copied from launch_annotator.py)
    def create_template_from_classes(class_names, class_colors=None):
        default_colors = [
            "#FF0000", "#00FF00", "#0000FF", "#FFFF00", "#FF00FF",
            "#00FFFF", "#FFA500", "#800080", "#008000", "#FFC0CB"
        ]
        fallback_keys = list("cghjknquw")
        napari_reserved = set("1234567abdefilmoprstuvxyz")
        used_shortcuts = set()

        custom_classes = []
        for i, name in enumerate(class_names):
            first_letter = name[0].lower() if name else None
            if first_letter and first_letter not in napari_reserved and first_letter not in used_shortcuts:
                shortcut = first_letter
            else:
                shortcut = None
                for key in fallback_keys:
                    if key not in used_shortcuts:
                        shortcut = key
                        break
            if shortcut:
                used_shortcuts.add(shortcut)
            color = default_colors[i % len(default_colors)]
            if class_colors and name in class_colors:
                color = class_colors[name]
            custom_classes.append(AnnotationClass(
                name=name,
                description=f"Class: {{name}}",
                color=color,
                shortcut=shortcut,
            ))
        return AnnotationTemplate(classes=custom_classes)

    # Check for existing annotations to get saved class colors
    existing_class_colors = None
    existing_class_names = None
    annotations_path = Path(annotations_file)
    if annotations_path.exists():
        try:
            existing_manager = CellAnnotationManager.load(annotations_path)
            existing_class_names = [c for c in existing_manager.class_names if c != "unlabeled"]
            if existing_class_names:
                print(f"[INFO] Found existing annotations with classes: {{existing_class_names}}")
            if existing_manager.class_colors:
                existing_class_colors = existing_manager.class_colors.copy()
                print(f"[INFO] Found existing class colors")
        except Exception as e:
            print(f"[WARN] Could not load existing annotations: {{e}}")

    # Create template - priority: custom classes > existing annotations > default
    if annotation_classes_str:
        class_list = [c.strip() for c in annotation_classes_str.split(",") if c.strip()]
        print(f"[INFO] Creating template with custom classes: {{class_list}}")
        template = create_template_from_classes(class_list, existing_class_colors)
    elif existing_class_names:
        print(f"[INFO] Using classes from existing annotations: {{existing_class_names}}")
        template = create_template_from_classes(existing_class_names, existing_class_colors)
    else:
        print("[INFO] Using default mitotic stages template")
        template = AnnotationTemplate()

    print(f"[INFO] Template has {{len(template.classes)}} classes: {{template.class_names}}")

    # Ensure annotations directory exists
    Path(annotations_file).parent.mkdir(parents=True, exist_ok=True)

    def add_annotation_widget():
        import napari.layers
        for layer in state.viewer.layers:
            is_labels_layer = isinstance(layer, napari.layers.Labels)
            has_labels_name = 'labels' in layer.name.lower() or 'tracked' in layer.name.lower()
            if is_labels_layer or has_labels_name:
                print(f"[INFO] Adding annotation widget for layer: {{layer.name}}")
                create_full_annotation_interface(
                    viewer=state.viewer,
                    labels_layer=layer,
                    template=template,
                    save_path=annotations_file,
                    visualization_state=state,
                    predictions_df=None,
                )
                print(f"[INFO] Annotations will be saved to: {{annotations_file}}")
                return True
        return False

    if not add_annotation_widget():
        print("[WARN] No labels layer found yet. Annotation widget will be added when available.")
        @state.viewer.layers.events.inserted.connect
        def on_layer_inserted(event):
            import napari.layers
            layer = event.value
            is_labels_layer = isinstance(layer, napari.layers.Labels)
            has_labels_name = 'labels' in layer.name.lower() or 'tracked' in layer.name.lower()
            if is_labels_layer or has_labels_name:
                add_annotation_widget()

# Open maximized; napari only persists geometry on a clean close.
try:
    from bfs2.utils.qt_dock import maximize_napari_window

    maximize_napari_window(state.viewer)
except Exception as _max_err:
    print(f"[WARN] Could not maximize the napari window: {{_max_err}}")

napari.run()
'''

    try:
        import time
        from datetime import datetime

        # Keep launch logs with the rest of the project's logs rather than
        # scattering them through whichever mask folder happened to be first
        # in the selection — same directory configure_logging() uses for the
        # Streamlit JSONL, so there is one place to look after a crash.
        # Exclusive creation, not a timestamp plus mode "w": a formatted clock
        # value is an identifier only by luck, and two launches in the same
        # tick would truncate each other's log.
        from bfs2.utils.logging_setup import open_new_log_file

        log_file, _log_probe = open_new_log_file(Path(project_root) / "logs", "napari_launch_")
        _log_probe.close()
        # The child process inherits its own handle via Popen(stdout=...),
        # so close ours immediately after spawn to avoid locking the log
        # file (and its parent folder) for the lifetime of the Streamlit
        # process on Windows.
        # -u (unbuffered) is what makes the log usable after a hard crash:
        # redirected stdout is block-buffered, so on a segfault the last
        # several KB — the lines right before the crash — are never flushed.
        with open(log_file, "w", encoding="utf-8") as log_fh:  # noqa: PTH123 - name already claimed above
            # sys.platform, not platform.system(): the checker recognises the
            # former as a platform guard, so CREATE_NEW_CONSOLE resolves.
            if sys.platform == "win32":
                proc = subprocess.Popen(
                    [sys.executable, "-u", "-c", script],
                    stdout=log_fh,
                    stderr=subprocess.STDOUT,
                    creationflags=subprocess.CREATE_NEW_CONSOLE,
                )
            else:
                proc = subprocess.Popen(
                    [sys.executable, "-u", "-c", script],
                    stdout=log_fh,
                    stderr=subprocess.STDOUT,
                )

        # Brief poll to detect immediate crashes
        time.sleep(1.5)
        exit_code = proc.poll()

        if exit_code is not None:
            log_contents = log_file.read_text(encoding="utf-8", errors="replace")
            st.error("Napari exited immediately (likely a crash).")
            st.info(f"Exit code: {exit_code}")
            if log_contents.strip():
                st.markdown("**Error log:**")
                st.code(log_contents[-3000:])
            else:
                st.warning("No output captured. Try running manually.")
            st.info(f"Log file: {log_file}")
        else:
            st.success("Napari launched in separate process")
            st.info(f"Mask directory: {mask_dir}")
            st.info(f"Launch log: {log_file}")
            if raw_dir:
                st.info(f"Image directory: {raw_dir}")
            if enable_annotations:
                st.info(f"Annotations will be saved to: {annotations_file}")
    except Exception as e:
        st.error(f"Failed to launch Napari subprocess: {e}")


_PREVIEW_STATE_KEY = "viz_preview_last"


def _preview_signature(source_path: str, z_slice: int, channel: int, timepoint: int, use_log: bool) -> tuple:
    """Everything the slice depends on, including when the source was last written."""
    try:
        written = Path(source_path).stat().st_mtime_ns
    except OSError:
        written = None
    return (str(source_path), written, z_slice, channel, timepoint, use_log)


def _show_preview(image: np.ndarray, caption: str, detail: str) -> None:
    with media_frame("viz_preview"):
        st.image(image)
    st.caption(f"{caption} | {detail}")


def render_preview_image(
    source_path: str, source_type: str, z_slice: int, channel: int, timepoint: int, show_colorbar: bool, use_log: bool
):
    """Render a 2D preview image."""
    # A failed render must not let the next rerun redraw the previous slice as if it were this one.
    st.session_state.pop(_PREVIEW_STATE_KEY, None)
    try:
        import numpy as np

        path = Path(source_path)

        # Try to load data
        if path.is_dir():
            tiff_files = list(path.glob("*.tif*"))
            if tiff_files:
                import tifffile

                data = tifffile.imread(str(tiff_files[0]))
            else:
                st.error("No TIFF files found in directory")
                return
        else:
            import tifffile

            data = tifffile.imread(str(path))

        # Extract slice based on data shape
        if data.ndim == 2:
            slice_data = data
        elif data.ndim == 3:
            z_idx = min(z_slice, data.shape[0] - 1)
            slice_data = data[z_idx]
        elif data.ndim == 4:
            z_idx = min(z_slice, data.shape[1] - 1)
            c_idx = min(channel, data.shape[0] - 1)
            slice_data = data[c_idx, z_idx]
        elif data.ndim == 5:
            t_idx = min(timepoint, data.shape[0] - 1)
            c_idx = min(channel, data.shape[1] - 1)
            z_idx = min(z_slice, data.shape[2] - 1)
            slice_data = data[t_idx, c_idx, z_idx]
        else:
            st.error(f"Unsupported data shape: {data.shape}")
            return

        if use_log:
            slice_data = np.log1p(slice_data.astype(float))

        # Normalize for display
        slice_normalized = (
            (slice_data - slice_data.min()) / (slice_data.max() - slice_data.min() + 1e-8) * 255
        ).astype(np.uint8)

        caption = f"Z={z_slice}, C={channel}, T={timepoint}"
        detail = f"Shape: {data.shape} | Slice range: [{slice_data.min():.1f}, {slice_data.max():.1f}]"
        # Kept so resizing the frame (a rerun) redraws the slice instead of dropping it.
        st.session_state[_PREVIEW_STATE_KEY] = {
            "signature": _preview_signature(source_path, z_slice, channel, timepoint, use_log),
            "image": slice_normalized,
            "caption": caption,
            "detail": detail,
        }
        _show_preview(slice_normalized, caption, detail)

    except ImportError:
        st.error("tifffile not installed. Install with: pip install tifffile")
    except Exception as e:
        st.error(f"Preview error: {e}")


# ==================== EXPORT/FIGURE HELPER FUNCTIONS ====================


@st.cache_data(ttl=300, show_spinner=False)
def _cached_load_tracking_data(project_root_str: str, mtime_token: int) -> dict | None:
    """Cached tracking JSON load (U25), keyed on the tracked/ dir mtime token."""
    tracked_dir = Path(project_root_str) / "tracked"
    if not tracked_dir.exists():
        return None

    # Look for tracking_data.json in any tracked subdirectory
    for subdir in tracked_dir.iterdir():
        if subdir.is_dir() and subdir.name.endswith("_tracked"):
            tracking_file = subdir / "tracking_data.json"
            if tracking_file.exists():
                with open(tracking_file) as f:
                    return json.load(f)
    return None


def load_tracking_data(project_root: Path) -> dict | None:
    """Load tracking_data.json from tracked/ subdirectories (cached on mtime)."""
    return _cached_load_tracking_data(str(project_root), dir_mtime_token(project_root / "tracked"))


@st.cache_data(ttl=300, show_spinner=False)
def _cached_load_feature_data(project_root_str: str, mtime_token: int) -> pd.DataFrame | None:
    """Cached feature-table load (U25), keyed on the features/ dir mtime token."""
    import pandas as pd

    project_root = Path(project_root_str)
    # Try parquet first
    parquet_path = project_root / "features" / "features.parquet"
    if parquet_path.exists():
        return pd.read_parquet(parquet_path)

    # Fall back to CSV
    csv_path = project_root / "features" / "features.csv"
    if csv_path.exists():
        return pd.read_csv(csv_path)

    # Try any parquet in features/
    features_dir = project_root / "features"
    if features_dir.exists():
        parquet_files = list(features_dir.glob("*.parquet"))
        if parquet_files:
            return pd.read_parquet(parquet_files[0])

    return None


def load_feature_data(project_root: Path) -> pd.DataFrame | None:
    """Load features from Parquet or CSV (cached on mtime)."""
    return _cached_load_feature_data(str(project_root), dir_mtime_token(project_root / "features"))


def find_image_files(
    project_root: Path, data_type: str, scene: str | None = None, channel: int | None = None
) -> list[Path]:
    """Find and sort TIFF files by timepoint.

    Parameters
    ----------
    data_type : str
        One of: 'preprocessed', 'segmented', 'tracked'
    """
    import re

    base_dir = project_root / data_type
    if not base_dir.exists():
        return []

    # Scene folders were taken as `subdirs[0]` from an UNSORTED iterdir(), so
    # which scene you got depended on filesystem order. Sort them.
    subdirs = sorted((d for d in base_dir.iterdir() if d.is_dir()), key=lambda d: d.name)

    if not subdirs:
        tiff_files = list(base_dir.glob("*.tif*"))
    else:
        if scene is not None:
            chosen = next((d for d in subdirs if d.name == scene), None)
            if chosen is None:
                return []
        else:
            chosen = subdirs[0]
        # rglob, not glob: the real layout nests
        # `preprocessed/<stem>_S<n>/...`, and crop outputs nest one deeper
        # (`preprocessed/Raw_Crop/S0/*.tif`), where a one-level glob found
        # nothing at all.
        tiff_files = list(chosen.rglob("*.tif*"))
        if not tiff_files and scene is None:
            # A flat layout can still hold a non-scene directory (`qc/`, `logs/`,
            # `.ipynb_checkpoints/`). Sorting then picks that as `chosen`, rglob
            # finds nothing, and the caller raises FileNotFoundError even though
            # TIFFs sit directly under base_dir. Fall back to those.
            tiff_files = list(base_dir.glob("*.tif*"))

    if not tiff_files:
        return []

    # Keep a single channel. A scene holding C0 and C1 otherwise yields two
    # files per timepoint, so the caller silently interleaves channels.
    def channel_of(p: Path) -> int | None:
        m = re.search(r"_C(\d+)_", p.name, re.IGNORECASE)
        return int(m.group(1)) if m else None

    channels = {c for c in (channel_of(f) for f in tiff_files) if c is not None}
    if channels:
        wanted = channel if channel is not None else min(channels)
        tiff_files = [f for f in tiff_files if channel_of(f) == wanted]

    # Sort by timepoint. The real names are `..._C{c}_T{t:04d}.tif`, which the
    # old `_t?(\d+)\.tif` pattern did not match, so everything scored 0 and the
    # order was whatever the filesystem returned.
    def timepoint_of(p: Path) -> tuple[int, str]:
        m = re.search(r"_T(\d+)", p.name, re.IGNORECASE) or re.search(r"_t?(\d+)\.tif", p.name, re.IGNORECASE)
        return (int(m.group(1)) if m else 0, p.name)

    return sorted(tiff_files, key=timepoint_of)


def normalize_image(data: np.ndarray, percentile_low: float = 1, percentile_high: float = 99) -> np.ndarray:
    """Normalize to 0-255 range using percentile clipping."""
    import numpy as np

    data = data.astype(np.float32)
    p_low = np.percentile(data, percentile_low)
    p_high = np.percentile(data, percentile_high)

    if p_high - p_low < 1e-8:
        return np.zeros_like(data, dtype=np.uint8)

    normalized = (data - p_low) / (p_high - p_low)
    normalized = np.clip(normalized, 0, 1)
    return (normalized * 255).astype(np.uint8)


def setup_figure(params: dict) -> tuple:
    """Create figure with user-specified width, height, DPI, style, fontsize.

    Returns
    -------
    tuple
        (fig, ax) matplotlib figure and axes
    """
    import matplotlib.pyplot as plt

    width = get_param(params, "fig_width", 8.0)
    height = get_param(params, "fig_height", 6.0)
    dpi = get_param(params, "fig_dpi", 300)
    style = get_param(params, "fig_style", "default")
    fontsize = get_param(params, "fig_fontsize", 12)

    # Apply style
    if style != "default" and style in plt.style.available:
        plt.style.use(style)
    else:
        plt.style.use("default")

    # Set font size
    plt.rcParams.update({"font.size": fontsize})

    fig, ax = plt.subplots(figsize=(width, height), dpi=dpi)
    return fig, ax


def get_distinct_colors(n: int) -> list:
    """Generate n visually distinct colors."""
    import matplotlib.pyplot as plt

    if n <= 10:
        cmap = plt.cm.tab10
    elif n <= 20:
        cmap = plt.cm.tab20
    else:
        cmap = plt.cm.nipy_spectral

    return [cmap(i / max(n - 1, 1)) for i in range(n)]


def run_export(
    export_type: str, export_format: str, export_path: str, export_name: str, params: dict, project_root: Path
) -> VisualizationExportResult:
    """Run visualization export."""
    started_at = datetime.now()

    def _result(
        request: VisualizationExportRequest | None,
        *,
        error_message: str | None = None,
        output_files: list[Path] | None = None,
    ) -> VisualizationExportResult:
        completed_at = datetime.now()
        return VisualizationExportResult(
            analysis_id=request.analysis_id if request else "",
            run_id=request.run_id if request else "",
            success=error_message is None,
            error_message=error_message,
            export_type=export_type,
            output_dir=Path(request.output_dir) if request else None,
            output_files=output_files or [],
            started_at=started_at.isoformat(),
            completed_at=completed_at.isoformat(),
            duration_seconds=(completed_at - started_at).total_seconds(),
        )

    with st.spinner(f"Exporting {export_type}..."):
        request: VisualizationExportRequest | None = None
        try:
            request_type = EXPORT_REQUEST_TYPES.get(export_type)
            if request_type is None:
                message = f"Unknown export type: {export_type}. Choose one of: {', '.join(EXPORT_REQUEST_TYPES)}."
                st.error(message)
                return _result(None, error_message=message)

            # File Name must be ONE path component. The destination below and
            # the success glob further down derive the name independently, and
            # they only agree while that holds: "sub/out" puts output_dir at
            # <Export Directory>/sub while the glob still looks for "sub/out*"
            # inside it, so the export writes its file and is then reported as
            # "produced no output". "../out" additionally lands outside the
            # Export Directory the user chose. Path().name is the platform's
            # own answer -- it catches "\" on Windows, where it is a separator,
            # and leaves it alone on Linux, where it is a legal filename byte.
            if Path(export_name).name != export_name:
                message = (
                    f"File Name is {export_name!r}, but it must be a plain file name with no "
                    f"directory part -- the export writes it inside the Export Directory. Move the "
                    f"directory part into Export Directory and set File Name to a plain name such as "
                    f"{Path(export_name).name or 'max_projection'!r}."
                )
                st.error(message)
                return _result(None, error_message=message)

            # Range and format validation happens here, at construction, so a
            # bad CSV value cannot reach the exporter's arithmetic at all.
            request = request_type.from_params(
                params, Path(export_path) / f"{export_name}.{export_format.lower()}", project_root
            )
            # Create the directory the request resolved, not the raw text: a
            # relative Export Directory is anchored to project_root, so making
            # the raw path would create an empty directory beside the CWD and
            # leave the exporter writing into one that does not exist.
            export_dir = request.output_dir
            export_dir.mkdir(parents=True, exist_ok=True)

            # Snapshot what is already on disk. Anything present now predates this
            # run and cannot count as evidence that it succeeded.
            #
            # Compare against the SNAPSHOT, not against a wall-clock stamp: file
            # mtimes on Windows come from the ~15.6 ms system tick while
            # time.time_ns() is high-resolution, so a file written milliseconds
            # after the stamp can carry an mtime BELOW it and be misread as stale.
            # This comparison is clock-independent.
            def _snapshot() -> dict[str, tuple[int, int]]:
                snap = {}
                # glob.escape: `[` and `?` in a user-supplied name are wildcards
                # and would silently change which files this matches.
                for match in export_dir.glob(f"{glob.escape(export_name)}*"):
                    # Timepoint Series writes its frames INTO <export_name>/, and
                    # rewriting existing frames does not change that directory's
                    # own mtime -- so a repeat export would look like it produced
                    # nothing unless the frames themselves are compared. Files
                    # only: a directory is not an output, and its mtime changes
                    # for reasons that are not this export writing anything.
                    for f in match.rglob("*") if match.is_dir() else (match,):
                        if not f.is_file():
                            continue
                        try:
                            stat_result = f.stat()
                        except OSError:
                            continue
                        snap[str(f)] = (stat_result.st_mtime_ns, stat_result.st_size)
                return snap

            before = _snapshot()

            if export_type == "Max Projection":
                assert isinstance(request, MaxProjectionExportRequest), (
                    f"EXPORT_REQUEST_TYPES maps {export_type!r} to {type(request).__name__}, "
                    f"but export_max_projection needs a MaxProjectionExportRequest."
                )
                export_max_projection(request)
            elif export_type == "Z-Stack Movie":
                assert isinstance(request, ZStackMovieExportRequest), (
                    f"EXPORT_REQUEST_TYPES maps {export_type!r} to {type(request).__name__}, "
                    f"but export_zstack_movie needs a ZStackMovieExportRequest."
                )
                export_zstack_movie(request)
            elif export_type == "Track Overlay Video":
                assert isinstance(request, TrackOverlayExportRequest), (
                    f"EXPORT_REQUEST_TYPES maps {export_type!r} to {type(request).__name__}, "
                    f"but export_track_overlay needs a TrackOverlayExportRequest."
                )
                export_track_overlay(request)
            elif export_type == "Feature Heatmap":
                assert isinstance(request, FeatureHeatmapExportRequest), (
                    f"EXPORT_REQUEST_TYPES maps {export_type!r} to {type(request).__name__}, "
                    f"but export_feature_heatmap needs a FeatureHeatmapExportRequest."
                )
                export_feature_heatmap(request)
            elif export_type == "Montage":
                assert isinstance(request, MontageExportRequest), (
                    f"EXPORT_REQUEST_TYPES maps {export_type!r} to {type(request).__name__}, "
                    f"but export_montage needs a MontageExportRequest."
                )
                export_montage(request)
            elif export_type == "Timepoint Series":
                assert isinstance(request, TimepointSeriesExportRequest), (
                    f"EXPORT_REQUEST_TYPES maps {export_type!r} to {type(request).__name__}, "
                    f"but export_timepoint_series needs a TimepointSeriesExportRequest."
                )
                export_timepoint_series(request)
            else:
                # EXPORT_REQUEST_TYPES gained a key without a branch here.
                raise ValueError(
                    f"No exporter is wired for export type {export_type!r}. Add a dispatch branch for it in run_export."
                )

            # Only claim success for a file written DURING this run. Checking
            # mere existence is not enough: several exporters return quietly
            # when they find no input, and a leftover file from an earlier
            # export would then be reported as a fresh success.
            # Produced == created during this run, or changed while it ran.
            after = _snapshot()
            produced = sorted(Path(path) for path, meta in after.items() if before.get(path) != meta)
            if produced:
                st.success(f"Exported to: {produced[0]}")
                return _result(request, output_files=produced)
            message = (
                f"Export produced no output for {export_type}. "
                f"Check that the required input data exists under {project_root}."
            )
            st.error(message)
            return _result(request, error_message=message)

        except Exception as e:
            # Name the export and its destination: the result object is the only
            # record a non-UI caller gets, and "Export error: <text>" alone does
            # not say which export failed or where it was writing.
            destination = request.output_file if request else Path(export_path) / export_name
            message = f"Export error for {export_type} writing to {destination}: {e}"
            st.error(message)
            return _result(request, error_message=message)


def _write_projection_image(output_file: Path, array: np.ndarray) -> None:
    """Write a projection into the container the chosen Format implies.

    The Format selector only ever set the file *extension* -- every write here
    went through ``tifffile``. Selecting PNG therefore produced a file named
    ``.png`` that ``file(1)`` reports as ``TIFF image data`` and that imageio
    refuses to open. The sibling exporters (feature heatmap, montage, timepoint
    series) already branch on the suffix; this matches them.

    Non-TIFF containers cannot hold floats, and ``mean``/``std``/``sum``
    projections promote to float64, so those are min-max scaled to uint16 for
    display. TIFF keeps the exact values.
    """
    import tifffile

    suffix = output_file.suffix.lower()
    if suffix in (".tif", ".tiff"):
        tifffile.imwrite(str(output_file), array)
        return
    # Validate the suffix BEFORE the dependency check. Reversed, a .svg target in
    # an environment without imageio raised "Writing .svg requires imageio",
    # telling the user to install a package that cannot make SVG work either --
    # and it made the vector-format test depend on imageio being present.
    if suffix not in (".png", ".jpg", ".jpeg"):
        raise ValueError(
            f"Cannot write a projection as {suffix}: it is a raster image. "
            f"Choose PNG or TIFF for Max Projection exports."
        )
    if not HAS_IMAGEIO:
        raise RuntimeError(
            f"Writing {suffix} requires imageio, which is not installed. Choose the TIFF format, or install imageio."
        )

    arr = np.asarray(array)
    if arr.dtype in (np.uint8, np.uint16):
        iio.imwrite(str(output_file), arr)
        return

    # Everything else is rescaled, never truncated. astype(np.uint16) WRAPS:
    # a sum projection is uint32, and two 65535 slices sum to 131070, which
    # lands as 65534 -- silent corruption in the writer added to prevent it.
    finite = np.isfinite(arr) if arr.dtype.kind == "f" else np.ones(arr.shape, dtype=bool)
    if not finite.any():
        iio.imwrite(str(output_file), np.zeros(arr.shape, dtype=np.uint16))
        return
    lo = float(arr[finite].min())
    hi = float(arr[finite].max())
    if hi <= lo:
        # Constant image: preserve the level when it fits, rather than zeroing.
        level = int(np.clip(lo, 0, 65535)) if lo == lo else 0
        iio.imwrite(str(output_file), np.full(arr.shape, level, dtype=np.uint16))
        return
    scaled = (np.clip(arr.astype(np.float64), lo, hi) - lo) / (hi - lo) * 65535.0
    iio.imwrite(str(output_file), scaled.astype(np.uint16))


def _to_display_rgb(array: np.ndarray) -> np.ndarray:
    """Normalize any projection to a uint8 RGB render for annotation burning."""
    import numpy as np

    norm = normalize_image(np.asarray(array))
    return np.stack([norm, norm, norm], axis=-1).astype(np.uint8)


def _blend_label_overlay(rgb: np.ndarray, labels: np.ndarray, opacity: float) -> np.ndarray:
    """Alpha-blend per-label colors onto a uint8 RGB image where labels > 0."""
    import numpy as np

    label_ids = np.unique(labels)
    label_ids = label_ids[label_ids > 0]
    if label_ids.size == 0 or opacity <= 0:
        return rgb
    # One vectorized pass: map every pixel's label to its palette row instead
    # of scanning the full image once per label (thousands of nuclei add up).
    palette = get_distinct_colors(min(int(label_ids.size), 64))
    colors = np.array(
        [[c * 255 for c in palette[i % len(palette)][:3]] for i in range(label_ids.size)],
        dtype=np.float32,
    )
    slot = np.searchsorted(label_ids, labels)
    slot = np.clip(slot, 0, label_ids.size - 1)
    hit = label_ids[slot] == labels
    out = rgb.astype(np.float32)
    out[hit] = (1.0 - opacity) * out[hit] + opacity * colors[slot][hit]
    return np.clip(out, 0, 255).astype(np.uint8)


def _nice_scalebar_um(target_um: float) -> float:
    """Largest 1/2/5 x 10^k length in micrometers not exceeding the target."""
    import math

    if target_um <= 0:
        return 1.0
    base = 10.0 ** math.floor(math.log10(target_um))
    for mantissa in (5.0, 2.0):
        if mantissa * base <= target_um:
            return mantissa * base
    return base


def _draw_scalebar(rgb: np.ndarray, um_per_px: float) -> np.ndarray:
    """Burn a white scale bar (with a µm label when PIL is present) bottom-right."""
    import numpy as np

    out = np.array(rgb, copy=True)
    height, width = out.shape[:2]
    bar_um = _nice_scalebar_um(width * um_per_px * 0.25)
    bar_px = max(1, int(round(bar_um / um_per_px)))
    bar_px = min(bar_px, max(1, width - 2))
    thickness = max(2, height // 80)
    margin = max(4, height // 40)
    y0 = height - margin - thickness
    x1 = width - margin
    x0 = x1 - bar_px
    out[y0 : y0 + thickness, max(0, x0) : x1] = 255
    label = f"{bar_um:g} um"
    try:
        from PIL import Image, ImageDraw

        img = Image.fromarray(out)
        draw = ImageDraw.Draw(img)
        text_y = max(0, y0 - margin - 8)
        draw.text((max(0, x0), text_y), label, fill=(255, 255, 255))
        out = np.asarray(img)
    except Exception:  # noqa: BLE001 -- the unlabeled bar is still a scale bar
        pass
    return out


def _load_label_projection(project_root: Path) -> np.ndarray | None:
    """Max-project the first tracked (else segmented) mask stack to 2D labels."""
    import numpy as np
    import tifffile

    for data_type in ("tracked", "segmented"):
        mask_files = find_image_files(project_root, data_type)
        if mask_files:
            labels = np.asarray(tifffile.imread(str(mask_files[0])))
            while labels.ndim > 2:
                labels = labels.max(axis=0)
            return labels
    return None


def _annotate_projection(request: MaxProjectionExportRequest, projected: np.ndarray) -> np.ndarray:
    """Apply the requested burned-in annotations, or return the data unchanged.

    With neither annotation requested the exact projection values pass through
    (TIFF keeps them bit-exact). Any annotation turns the export into a uint8
    RGB display render — a burned-in overlay or scale bar is inherently a
    display product, not measurement data.
    """
    if not (request.proj_overlay_masks or (request.export_scalebar and request.scalebar_um_per_px)):
        if request.export_scalebar and not request.scalebar_um_per_px:
            print("[EXPORT] Scale bar requested but no XY pixel size is set (voxel_xy_um); skipping the bar")
        return projected
    rgb = _to_display_rgb(projected)
    if request.proj_overlay_masks:
        labels = _load_label_projection(request.project_root)
        if labels is not None and labels.shape == rgb.shape[:2]:
            rgb = _blend_label_overlay(rgb, labels, float(request.proj_opacity))
        elif labels is None:
            print("[EXPORT] Mask overlay requested but no tracked/segmented masks were found; exporting without it")
        else:
            print(
                f"[EXPORT] Mask overlay skipped: mask shape {labels.shape} does not match "
                f"projection shape {rgb.shape[:2]}"
            )
    if request.export_scalebar and request.scalebar_um_per_px:
        rgb = _draw_scalebar(rgb, float(request.scalebar_um_per_px))
    return rgb


def export_max_projection(request: MaxProjectionExportRequest) -> None:
    """Export a Z projection.

    Honours ``proj_type`` (max/mean/sum/std) and ``proj_z_range``. Both are
    collected by the UI but were previously ignored: the projection was always
    a max over the full stack, so mean/sum/std silently produced max.

    Raises
    ------
    FileNotFoundError
        If no source image is found, so the caller does not report success for
        an export that wrote nothing.
    """
    import numpy as np
    import tifffile

    output_file = request.output_file
    # A plain glob of `preprocessed/` found nothing under the real layout,
    # which nests scene folders (`<stem>_S<n>/`) and can nest deeper still for
    # crop outputs. find_image_files handles both.
    tiff_files = find_image_files(request.project_root, "preprocessed")
    if not tiff_files:
        raise FileNotFoundError(
            f"No preprocessed images found under {request.project_root / 'preprocessed'}. "
            f"Run preprocessing for this project, or set Project Root to a project that has a "
            f"preprocessed/ directory."
        )

    data = tifffile.imread(str(tiff_files[0]))
    if data.ndim < 3:
        _write_projection_image(output_file, _annotate_projection(request, data))
        return

    z_axis = -3 if data.ndim > 3 else 0

    if request.proj_z_range is not None:
        # Format and ordering were validated at construction; only the check
        # against this stack's depth needs the data.
        start, end = request.proj_z_range
        z_count = data.shape[z_axis]
        if start >= z_count:
            raise ValueError(
                f"proj_z_range {start}-{end} selects no Z slices: the stack has {z_count} (use indices 0-{z_count - 1})"
            )
        # An empty selection would export zeros for sum and NaNs for mean/std.
        data = np.take(data, range(start, min(end + 1, z_count)), axis=z_axis)

    # proj_type is one of PROJECTION_TYPES, each the name of the numpy
    # reduction to apply -- validated at construction.
    proj_type = request.proj_type
    projected = getattr(np, proj_type)(data, axis=z_axis)
    # mean/std/sum promote to float64; keep the source dtype for max so the
    # output matches what the previous behaviour produced.
    if proj_type == "max":
        projected = projected.astype(data.dtype)
    elif projected.dtype.itemsize == 8:
        # numpy promotes these: mean/std -> float64, and sum over an unsigned
        # source -> uint64. Either doubles the file size with no precision to
        # gain from a uint16 input, and 64-bit samples are unusual in TIFF.
        # Narrow to the 32-bit type of the SAME kind, and only when every value
        # still fits -- silently wrapping a sum would be far worse than a large
        # file. (Size/convention choice, NOT a readability fix: imageio and
        # OpenCV both read float64 TIFFs. The unreadable files seen during
        # /verify-app were TIFF bytes under a .png extension -- that is M07.)
        # Branch per kind rather than looking the type up in a dict: a dict joins its
        # value types, and finfo/iinfo each reject that join even though the kind check
        # guarantees the right one at runtime.
        kind = projected.dtype.kind
        narrowed: type | None = None
        info_max: float | None = None
        if kind == "f":
            narrowed, info_max = np.float32, float(np.finfo(np.float32).max)
        elif kind == "u":
            narrowed, info_max = np.uint32, float(np.iinfo(np.uint32).max)
        elif kind == "i":
            narrowed, info_max = np.int32, float(np.iinfo(np.int32).max)
        if narrowed is not None and info_max is not None:
            if projected.size and float(np.nanmax(np.abs(projected))) <= info_max:
                projected = projected.astype(narrowed)

    _write_projection_image(output_file, _annotate_projection(request, projected))


def export_zstack_movie(request: ZStackMovieExportRequest) -> None:
    """Export Z-stack as movie.

    Parameters used: zstack_fps, zstack_bounce, zstack_loops, export_scale
    """
    import numpy as np
    import tifffile

    if not HAS_IMAGEIO:
        st.error("imageio not installed. Install with: pip install imageio[ffmpeg]")
        return

    output_file = request.output_file
    fps = request.zstack_fps
    bounce = request.zstack_bounce
    loops = request.zstack_loops
    scale_factor = request.export_scale

    # Find 3D data
    tiff_files = find_image_files(request.project_root, "preprocessed")
    if not tiff_files:
        st.error("No preprocessed images found.")
        return

    # Load the first file (should be 3D)
    data = tifffile.imread(str(tiff_files[0]))

    # Handle different dimensionalities
    if data.ndim < 3:
        st.error("Data must be 3D (Z-stack) for Z-stack movie.")
        return

    # Assume Z is the first axis for 3D, or handle TZCYX
    if data.ndim == 3:
        z_stack = data  # ZYX
    elif data.ndim == 4:
        # Assume ZCYX or TZYX - take first time/channel
        z_stack = data[0]  # YX slices along first axis
        if z_stack.ndim == 3:
            z_stack = z_stack  # ZYX
    else:
        # 5D+ data - take first T and C
        z_stack = data[0, :, 0] if data.ndim == 5 else data[0, 0]

    # Create frames from Z slices
    frames = []
    for z in range(z_stack.shape[0]):
        slice_2d = z_stack[z]
        if slice_2d.ndim > 2:
            slice_2d = slice_2d[0]  # Take first channel if multi-channel

        # Normalize
        frame = normalize_image(slice_2d)

        # Scale if needed
        if scale_factor != 1.0:
            from scipy.ndimage import zoom

            frame = zoom(frame, scale_factor, order=1)

        # Convert to RGB for video
        frame_rgb = np.stack([frame, frame, frame], axis=-1)
        frames.append(frame_rgb)

    # Add bounce (reversed frames)
    if bounce and len(frames) > 1:
        frames = frames + frames[-2:0:-1]

    # Determine format and write
    suffix = output_file.suffix.lower()
    if suffix == ".gif":
        iio.imwrite(str(output_file), frames, fps=fps, loop=loops)
    else:
        # MP4, AVI, WebM
        iio.imwrite(str(output_file), frames, fps=fps)


def _track_color_map(tracks: dict, color_by: str) -> dict:
    """Per-track RGB (floats in [0,1]) for the requested coloring mode.

    "track_id" assigns each track a distinct hue; "velocity" colormaps each
    track by its mean per-frame step distance (px/frame), so faster tracks
    stand apart from slower ones.
    """
    import numpy as np

    track_ids = sorted(tracks.keys())
    if color_by != "velocity":
        colors = get_distinct_colors(len(track_ids))
        return {tid: colors[i][:3] for i, tid in enumerate(track_ids)}

    speeds = {}
    for tid in track_ids:
        points = sorted(tracks[tid])  # (t, z, y, x) sorts by t first
        steps = []
        for (t0, _z0, y0, x0), (t1, _z1, y1, x1) in zip(points, points[1:], strict=False):
            dt = t1 - t0
            if dt > 0:
                steps.append(float(np.hypot(y1 - y0, x1 - x0)) / dt)
        speeds[tid] = float(np.mean(steps)) if steps else 0.0

    vmax = max(speeds.values(), default=0.0)
    from matplotlib import colormaps

    cmap = colormaps["viridis"]
    return {tid: tuple(cmap(speeds[tid] / vmax if vmax > 0 else 0.0)[:3]) for tid in track_ids}


def _format_frame_timestamp(t: int, frame_interval_min: float | None) -> str:
    """Timestamp label for frame ``t``: elapsed time when the interval is known."""
    if frame_interval_min is None:
        return f"t={t}"
    total_min = t * frame_interval_min
    if total_min >= 60:
        # Round to whole minutes BEFORE splitting: rounding the remainder
        # alone turns 119.7 min into "1:60 h".
        total = round(total_min)
        return f"{total // 60}:{total % 60:02d} h"
    return f"{total_min:g} min"


def _draw_frame_annotations(frame: np.ndarray, id_labels: list, timestamp_text: str | None) -> np.ndarray:
    """Burn track-id labels and/or a timestamp into a uint8 RGB frame via PIL."""
    import numpy as np

    if not id_labels and not timestamp_text:
        return frame
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        print("[EXPORT] Pillow is not installed; skipping track-id/timestamp labels")
        return frame

    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img)
    height, width = frame.shape[:2]
    for text, y, x in id_labels:
        tx = min(max(0, int(x) + 5), max(0, width - 8 * len(text)))
        ty = min(max(0, int(y) - 12), max(0, height - 12))
        draw.text((tx, ty), text, fill=(255, 255, 255))
    if timestamp_text:
        draw.text((6, 4), timestamp_text, fill=(255, 255, 255))
    return np.asarray(img)


def _build_track_overlay_frames(
    request: TrackOverlayExportRequest,
    tracks: dict,
    track_colors: dict,
    image_files: list,
    n_frames: int,
) -> list:
    """Render the track-overlay frames: image MIP, trails, markers, annotations.

    Extracted from ``export_track_overlay`` so the drawing loop is testable
    without imageio (only the final video write needs it).
    """
    import numpy as np
    import tifffile

    tail_length = request.track_tail
    frames = []
    for t in range(n_frames):
        # Load and max-project image
        img_data = tifffile.imread(str(image_files[t]))
        if img_data.ndim > 2:
            img_2d = img_data.max(axis=tuple(range(img_data.ndim - 2)))
        else:
            img_2d = img_data

        # Normalize to RGB
        img_norm = normalize_image(img_2d)
        frame = np.stack([img_norm, img_norm, img_norm], axis=-1).astype(np.float32)

        # Draw tracks
        id_labels: list[tuple[str, float, float]] = []
        for tid, points in tracks.items():
            # Filter points for this timepoint and tail
            relevant = [(pt[2], pt[3]) for pt in points if t - tail_length <= pt[0] <= t]
            if len(relevant) < 1:
                continue

            color = track_colors[tid]
            color_rgb = [int(c * 255) for c in color[:3]]

            # Draw trail
            for i in range(len(relevant) - 1):
                y1, x1 = int(relevant[i][0]), int(relevant[i][1])
                y2, x2 = int(relevant[i + 1][0]), int(relevant[i + 1][1])

                # Simple line drawing (Bresenham-like)
                dy, dx = abs(y2 - y1), abs(x2 - x1)
                steps = max(dy, dx, 1)
                for s in range(steps + 1):
                    yy = int(y1 + (y2 - y1) * s / steps)
                    xx = int(x1 + (x2 - x1) * s / steps)
                    if 0 <= yy < frame.shape[0] and 0 <= xx < frame.shape[1]:
                        frame[yy, xx] = color_rgb

            # Draw current position marker (circle)
            current = [(pt[2], pt[3]) for pt in points if pt[0] == t]
            if current:
                cy, cx = int(current[0][0]), int(current[0][1])
                for dy in range(-3, 4):
                    for dx in range(-3, 4):
                        if dy * dy + dx * dx <= 9:  # Circle radius 3
                            yy, xx = cy + dy, cx + dx
                            if 0 <= yy < frame.shape[0] and 0 <= xx < frame.shape[1]:
                                frame[yy, xx] = color_rgb
                if request.track_show_ids:
                    id_labels.append((str(tid), cy, cx))

        frame_u8 = frame.astype(np.uint8)
        timestamp_text = _format_frame_timestamp(t, request.frame_interval_min) if request.export_timestamp else None
        frames.append(_draw_frame_annotations(frame_u8, id_labels, timestamp_text))
    return frames


def export_track_overlay(request: TrackOverlayExportRequest) -> None:
    """Export track overlay video.

    Parameters used: track_fps, track_tail, track_color_by, track_show_ids,
    export_timestamp, frame_interval_min
    """

    if not HAS_IMAGEIO:
        st.error("imageio not installed. Install with: pip install imageio[ffmpeg]")
        return

    output_file = request.output_file
    fps = request.track_fps

    # Load tracking data
    tracking_data = load_tracking_data(request.project_root)
    if not tracking_data:
        st.error("No tracking data found. Run tracking first.")
        return

    # Load images
    image_files = find_image_files(request.project_root, "preprocessed")
    if not image_files:
        st.error("No preprocessed images found.")
        return

    # Parse tracks into a more usable format: {track_id: [(t, z, y, x), ...]}
    tracks: dict[Any, list[Any]] = {}
    if "tracks" in tracking_data:
        for track in tracking_data["tracks"]:
            tid = track.get("track_id", track.get("id"))
            if tid is not None:
                tracks[tid] = []
                for point in track.get("points", []):
                    t = point.get("t", point.get("timepoint", 0))
                    z = point.get("z", 0)
                    y = point.get("y", point.get("centroid_y", 0))
                    x = point.get("x", point.get("centroid_x", 0))
                    tracks[tid].append((t, z, y, x))
    elif "objects" in tracking_data:
        # Alternative format: list of objects with track assignments
        for obj in tracking_data["objects"]:
            tid = obj.get("track_id")
            if tid is not None:
                if tid not in tracks:
                    tracks[tid] = []
                t = obj.get("timepoint", obj.get("t", 0))
                z = obj.get("z", 0)
                y = obj.get("centroid_y", obj.get("y", 0))
                x = obj.get("centroid_x", obj.get("x", 0))
                tracks[tid].append((t, z, y, x))

    if not tracks:
        st.error("No tracks found in tracking data.")
        return

    # Assign colors to tracks per the requested mode
    track_colors = _track_color_map(tracks, request.track_color_by)

    # Determine number of timepoints
    max_t = max(max(pt[0] for pt in pts) for pts in tracks.values()) + 1
    n_frames = min(len(image_files), max_t)
    # U6: bound the number of frames read into memory for the export so a long
    # time series cannot exhaust RAM building the frame list.
    if n_frames > MAX_EXPORT_FRAMES:
        print(f"[EXPORT] Capping export to first {MAX_EXPORT_FRAMES} of {n_frames} frames (U6 memory bound)")
        n_frames = MAX_EXPORT_FRAMES

    frames = _build_track_overlay_frames(request, tracks, track_colors, image_files, n_frames)

    # Write video
    suffix = output_file.suffix.lower()
    if suffix == ".gif":
        iio.imwrite(str(output_file), frames, fps=fps, loop=0)
    else:
        iio.imwrite(str(output_file), frames, fps=fps)


def export_feature_heatmap(request: FeatureHeatmapExportRequest) -> None:
    """Export feature heatmap.

    Parameters used: heatmap_feature, heatmap_cmap, heatmap_normalize
    """
    import matplotlib.pyplot as plt
    import numpy as np
    import tifffile

    output_file = request.output_file
    feature_name = request.heatmap_feature
    cmap_name = request.heatmap_cmap
    normalize = request.heatmap_normalize

    # Load feature data
    features_df = load_feature_data(request.project_root)
    if features_df is None:
        st.error("No feature data found. Run feature extraction first.")
        return

    # Get numeric feature columns (exclude metadata columns)
    metadata_cols = {
        "scene_id",
        "timepoint",
        "object_id",
        "label_id",
        "track_id",
        "scene",
        "t",
        "cp_channel",
        "cp_mask_type",
    }
    numeric_cols = [
        c
        for c in features_df.columns
        if c not in metadata_cols and features_df[c].dtype in ["float64", "float32", "int64", "int32"]
    ]

    if feature_name not in features_df.columns:
        if numeric_cols:
            feature_name = numeric_cols[0]
            st.info(f"Using first numeric feature: {feature_name}")
        else:
            st.error(f"No numeric features found in data. Available columns: {list(features_df.columns)[:10]}")
            return

    # Find segmentation mask
    mask_files = find_image_files(request.project_root, "segmented")
    if not mask_files:
        # Try tracked
        mask_files = find_image_files(request.project_root, "tracked")
    if not mask_files:
        st.error("No segmentation masks found.")
        return

    # Load first mask
    mask = tifffile.imread(str(mask_files[0]))
    if mask.ndim > 2:
        mask = mask.max(axis=tuple(range(mask.ndim - 2)))

    # Build lookup: label_id -> feature_value
    label_col = "label_id" if "label_id" in features_df.columns else features_df.columns[0]
    feature_lookup = dict(zip(features_df[label_col], features_df[feature_name], strict=False))

    # Map values onto mask
    heatmap = np.zeros(mask.shape, dtype=np.float32)
    for label_id, value in feature_lookup.items():
        if np.isfinite(value):
            heatmap[mask == label_id] = value

    # Normalize if requested
    if normalize:
        valid = heatmap[mask > 0]
        if len(valid) > 0:
            vmin, vmax = np.percentile(valid, [2, 98])
            if vmax > vmin:
                heatmap = (heatmap - vmin) / (vmax - vmin)
                heatmap = np.clip(heatmap, 0, 1)

    # Apply colormap
    cmap = plt.get_cmap(cmap_name)
    colored = cmap(heatmap)[:, :, :3]  # RGB only
    colored[mask == 0] = 0  # Background black

    # Save
    colored_uint8 = (colored * 255).astype(np.uint8)
    if output_file.suffix.lower() in [".tif", ".tiff"]:
        tifffile.imwrite(str(output_file), colored_uint8)
    else:
        iio.imwrite(str(output_file), colored_uint8)


def export_montage(request: MontageExportRequest) -> None:
    """Export montage image.

    Parameters used: montage_cols, montage_spacing, montage_type
    """
    import numpy as np
    import tifffile

    output_file = request.output_file
    project_root = request.project_root
    # Ranges were enforced when the request was built, so the grid arithmetic
    # below cannot divide by zero or size a negative canvas.
    n_cols = request.montage_cols
    spacing = request.montage_spacing
    montage_type = request.montage_type

    # Collect panels based on montage_type
    panels = []

    if montage_type == "timepoints":
        image_files = find_image_files(project_root, "preprocessed")
        if not image_files:
            st.error("No preprocessed images found.")
            return

        # Sample evenly across timepoints
        n_panels = min(len(image_files), n_cols * 4)  # Max 4 rows
        indices = np.linspace(0, len(image_files) - 1, n_panels, dtype=int)

        for idx in indices:
            data = tifffile.imread(str(image_files[idx]))
            if data.ndim > 2:
                panel = data.max(axis=tuple(range(data.ndim - 2)))
            else:
                panel = data
            panels.append(normalize_image(panel))

    elif montage_type == "z_slices":
        tiff_files = find_image_files(project_root, "preprocessed")
        if not tiff_files:
            st.error("No preprocessed images found.")
            return

        data = tifffile.imread(str(tiff_files[0]))
        if data.ndim < 3:
            st.error("Data must be 3D for Z-slice montage.")
            return

        # Extract Z slices
        if data.ndim == 3:
            z_stack = data
        else:
            z_stack = data[0] if data.ndim == 4 else data[0, :, 0]

        n_slices = z_stack.shape[0]
        n_panels = min(n_slices, n_cols * 4)
        indices = np.linspace(0, n_slices - 1, n_panels, dtype=int)

        for idx in indices:
            slice_2d = z_stack[idx]
            if slice_2d.ndim > 2:
                slice_2d = slice_2d[0]
            panels.append(normalize_image(slice_2d))

    elif montage_type == "channels":
        tiff_files = find_image_files(project_root, "preprocessed")
        if not tiff_files:
            st.error("No preprocessed images found.")
            return

        data = tifffile.imread(str(tiff_files[0]))
        # Assume channels are in a specific axis - common formats: ZCYX, TZCYX
        if data.ndim < 4:
            st.warning("Single channel data - showing single panel.")
            if data.ndim > 2:
                panel = data.max(axis=tuple(range(data.ndim - 2)))
            else:
                panel = data
            panels.append(normalize_image(panel))
        else:
            # Find channel axis (usually second to last or after T,Z)
            if data.ndim == 4:
                # ZCYX or TCYX
                n_channels = data.shape[-3]
                for c in range(n_channels):
                    channel_data = data[:, c] if data.shape[0] < data.shape[-3] else data[..., c, :, :]
                    panel = channel_data.max(axis=tuple(range(channel_data.ndim - 2)))
                    panels.append(normalize_image(panel))
            else:
                # TZCYX
                n_channels = data.shape[2]
                for c in range(n_channels):
                    channel_data = data[0, :, c]
                    panel = channel_data.max(axis=0)
                    panels.append(normalize_image(panel))

    elif montage_type == "cells":
        st.warning("Cell montage requires cell crops - using timepoints instead.")
        # Fall back to timepoints
        return export_montage(replace(request, montage_type="timepoints"))

    if not panels:
        st.error("No panels to create montage.")
        return

    # Ensure all panels are the same size
    max_h = max(p.shape[0] for p in panels)
    max_w = max(p.shape[1] for p in panels)

    padded = []
    for p in panels:
        if p.shape[0] < max_h or p.shape[1] < max_w:
            new_p = np.zeros((max_h, max_w), dtype=p.dtype)
            new_p[: p.shape[0], : p.shape[1]] = p
            padded.append(new_p)
        else:
            padded.append(p)

    # Create montage grid
    n_panels = len(padded)
    n_rows = (n_panels + n_cols - 1) // n_cols

    montage_h = n_rows * max_h + (n_rows - 1) * spacing
    montage_w = n_cols * max_w + (n_cols - 1) * spacing
    montage = np.zeros((montage_h, montage_w), dtype=np.uint8)

    for i, panel in enumerate(padded):
        row = i // n_cols
        col = i % n_cols
        y = row * (max_h + spacing)
        x = col * (max_w + spacing)
        montage[y : y + max_h, x : x + max_w] = panel

    # Save
    if output_file.suffix.lower() in [".tif", ".tiff"]:
        tifffile.imwrite(str(output_file), montage)
    else:
        iio.imwrite(str(output_file), montage)


def export_timepoint_series(request: TimepointSeriesExportRequest) -> None:
    """Export timepoint series as individual files.

    Parameters used: series_step, series_num
    """
    import tifffile

    output_file = request.output_file
    # Enforced at construction, so step is a usable range() stride here.
    step = request.series_step
    num_frames = request.series_num  # 0 = all

    # Find images
    image_files = find_image_files(request.project_root, "preprocessed")
    if not image_files:
        st.error("No preprocessed images found.")
        return

    # Select timepoints
    indices = list(range(0, len(image_files), step))
    if num_frames > 0:
        indices = indices[:num_frames]

    # Create output directory (use output_file as base, create subdir)
    output_dir = output_file.parent / output_file.stem
    output_dir.mkdir(parents=True, exist_ok=True)

    # Export each frame
    suffix = output_file.suffix if output_file.suffix else ".png"
    for i, idx in enumerate(indices):
        data = tifffile.imread(str(image_files[idx]))

        # Max project if 3D+
        if data.ndim > 2:
            frame = data.max(axis=tuple(range(data.ndim - 2)))
        else:
            frame = data

        # Normalize
        frame_norm = normalize_image(frame)

        # Save
        frame_path = output_dir / f"frame_{i:04d}{suffix}"
        if suffix.lower() in [".tif", ".tiff"]:
            tifffile.imwrite(str(frame_path), frame_norm)
        else:
            iio.imwrite(str(frame_path), frame_norm)

    st.info(f"Exported {len(indices)} frames to: {output_dir}")


_FIGURE_STATE_KEY = "viz_figure_last"


def _figure_signature(figure_type: str, params: dict, project_root: Path) -> str:
    """Hash of the figure type, project, every parameter and the analysis outputs it reads.

    Changing any option, or rerunning features or tracking, hides the stale figure.
    """
    payload = json.dumps(
        {
            "type": figure_type,
            "root": str(project_root),
            "params": params,
            "inputs": {
                "features": dir_mtime_token(project_root / "features"),
                "tracked": dir_mtime_token(project_root / "tracked"),
            },
        },
        sort_keys=True,
        default=str,
    )
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()


_DARK_FIGURE_TEXT = "#E2E8F0"
_DARK_FIGURE_PANEL = "#0F1D3A"


def _dark_screen_copy(fig):
    """Return a recoloured deep copy of ``fig`` that reads on the dark theme.

    Only the on-screen copy is recoloured; the exported PNG is written from the untouched figure.
    """
    import copy

    from matplotlib.colors import to_hex

    screen = copy.deepcopy(fig)
    screen.set_facecolor(_DARK_FIGURE_PANEL)
    for ax in screen.axes:
        ax.set_facecolor(_DARK_FIGURE_PANEL)
        for spine in ax.spines.values():
            spine.set_color(_DARK_FIGURE_TEXT)
        ax.tick_params(which="both", colors=_DARK_FIGURE_TEXT)
        ax.xaxis.label.set_color(_DARK_FIGURE_TEXT)
        ax.yaxis.label.set_color(_DARK_FIGURE_TEXT)
        ax.title.set_color(_DARK_FIGURE_TEXT)
        for text in ax.texts:
            if to_hex(text.get_color()) == "#000000":
                text.set_color(_DARK_FIGURE_TEXT)
        legend = ax.get_legend()
        if legend is not None:
            legend.get_frame().set(facecolor=_DARK_FIGURE_PANEL, edgecolor=_DARK_FIGURE_TEXT)
            legend.get_title().set_color(_DARK_FIGURE_TEXT)
            for text in legend.get_texts():
                text.set_color(_DARK_FIGURE_TEXT)
    for text in screen.texts:
        text.set_color(_DARK_FIGURE_TEXT)
    return screen


def _show_generated_figure(fig, saved_to: Path) -> None:
    try:
        dark = st.context.theme.type == "dark"
    except Exception:  # noqa: BLE001 - theme is unavailable outside a browser session
        dark = False
    with media_frame("viz_figure"):
        st.pyplot(_dark_screen_copy(fig) if dark else fig)
    st.success(f"Figure saved to: {saved_to}")


def generate_figure(figure_type: str, params: dict, project_root: Path):
    """Generate publication figure with user-specified settings."""
    st.session_state.pop(_FIGURE_STATE_KEY, None)
    with st.spinner(f"Generating {figure_type} figure..."):
        try:
            import matplotlib.pyplot as plt

            # Use setup_figure to apply user settings
            fig, ax = setup_figure(params)
            dpi = get_param(params, "fig_dpi", 300)

            # Dispatch to specific figure generators
            if figure_type == "Cell Count Over Time":
                _generate_cell_count_figure(fig, ax, params, project_root)
            elif figure_type == "Track Statistics":
                _generate_track_stats_figure(fig, ax, params, project_root)
            elif figure_type == "Feature Distribution":
                _generate_feature_dist_figure(fig, ax, params, project_root)
            elif figure_type == "Classification Summary":
                _generate_classification_figure(fig, ax, params, project_root)
            elif figure_type == "Spatial Distribution":
                _generate_spatial_figure(fig, ax, params, project_root)
            else:
                ax.text(
                    0.5, 0.5, f"Unknown figure type: {figure_type}", ha="center", va="center", transform=ax.transAxes
                )

            plt.tight_layout()

            # Save figure
            save_path = project_root / "figures" / f"{figure_type.lower().replace(' ', '_')}.png"
            save_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(str(save_path), dpi=dpi, bbox_inches="tight")
            plt.close(fig)

            # Kept so resizing the frame (a rerun) redraws the figure instead of dropping it.
            st.session_state[_FIGURE_STATE_KEY] = {
                "signature": _figure_signature(figure_type, params, project_root),
                "fig": fig,
                "saved_to": save_path,
            }
            _show_generated_figure(fig, save_path)

        except ImportError as e:
            st.error(f"Missing dependency: {e}. Install with: pip install matplotlib")
        except Exception as e:
            st.error(f"Figure generation error: {e}")
            import traceback

            st.code(traceback.format_exc())


def _generate_cell_count_figure(fig, ax, params: dict, project_root: Path):
    """Generate cell count over time figure.

    Parameters used: count_group, count_error
    """

    group_by = get_param(params, "count_group", "none")
    show_error = get_param(params, "count_error", True)

    # Try to load data from features or tracking
    features_df = load_feature_data(project_root)
    tracking_data = load_tracking_data(project_root)

    if features_df is not None and "timepoint" in features_df.columns:
        # Count from features
        if group_by == "class" and "class" in features_df.columns:
            # Group by class
            classes = features_df["class"].unique()
            colors = get_distinct_colors(len(classes))
            for i, cls in enumerate(classes):
                cls_df = features_df[features_df["class"] == cls]
                counts = cls_df.groupby("timepoint").size()
                ax.plot(counts.index, counts.values, label=str(cls), color=colors[i], marker="o")
            ax.legend()
        elif group_by == "scene" and "scene" in features_df.columns:
            # Group by scene
            scenes = features_df["scene"].unique()
            colors = get_distinct_colors(len(scenes))
            for i, scene in enumerate(scenes):
                scene_df = features_df[features_df["scene"] == scene]
                counts = scene_df.groupby("timepoint").size()
                ax.plot(counts.index, counts.values, label=f"Scene {scene}", color=colors[i], marker="o")
            ax.legend()
        else:
            # No grouping
            counts = features_df.groupby("timepoint").size()
            ax.plot(counts.index, counts.values, marker="o", color="steelblue")

            if show_error and "scene" in features_df.columns:
                # Show error bars from scene variation
                scene_counts = features_df.groupby(["timepoint", "scene"]).size().unstack(fill_value=0)
                means = scene_counts.mean(axis=1)
                stds = scene_counts.std(axis=1)
                ax.fill_between(means.index, means - stds, means + stds, alpha=0.3, color="steelblue")

    elif tracking_data:
        # Count from tracking data
        if "objects" in tracking_data:
            # Count unique labels per timepoint
            timepoint_counts: dict[Any, int] = {}
            for obj in tracking_data["objects"]:
                t = obj.get("timepoint", obj.get("t", 0))
                timepoint_counts[t] = timepoint_counts.get(t, 0) + 1

            timepoints = sorted(timepoint_counts.keys())
            counts = [timepoint_counts[t] for t in timepoints]
            ax.plot(timepoints, counts, marker="o", color="steelblue")
        else:
            ax.text(0.5, 0.5, "No object data in tracking file", ha="center", va="center", transform=ax.transAxes)
    else:
        ax.text(
            0.5,
            0.5,
            "No feature or tracking data found.\nRun feature extraction or tracking first.",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )

    ax.set_xlabel("Timepoint")
    ax.set_ylabel("Cell Count")
    ax.set_title("Cell Count Over Time")


def _generate_track_stats_figure(fig, ax, params: dict, project_root: Path):
    """Generate track statistics figure.

    Parameters used: track_metrics
    """
    import numpy as np

    metrics_str = get_param(params, "track_metrics", "track_length,velocity")
    metrics = [m.strip() for m in metrics_str.split(",") if m.strip()]

    if not metrics:
        metrics = ["track_length"]

    tracking_data = load_tracking_data(project_root)
    if not tracking_data:
        ax.text(
            0.5, 0.5, "No tracking data found.\nRun tracking first.", ha="center", va="center", transform=ax.transAxes
        )
        return

    # Parse tracks
    tracks: dict[Any, list[Any]] = {}
    if "tracks" in tracking_data:
        for track in tracking_data["tracks"]:
            tid = track.get("track_id", track.get("id"))
            if tid is not None:
                tracks[tid] = []
                for point in track.get("points", []):
                    t = point.get("t", point.get("timepoint", 0))
                    z = point.get("z", 0)
                    y = point.get("y", point.get("centroid_y", 0))
                    x = point.get("x", point.get("centroid_x", 0))
                    tracks[tid].append((t, z, y, x))
    elif "objects" in tracking_data:
        for obj in tracking_data["objects"]:
            tid = obj.get("track_id")
            if tid is not None:
                if tid not in tracks:
                    tracks[tid] = []
                t = obj.get("timepoint", obj.get("t", 0))
                z = obj.get("z", 0)
                y = obj.get("centroid_y", obj.get("y", 0))
                x = obj.get("centroid_x", obj.get("x", 0))
                tracks[tid].append((t, z, y, x))

    if not tracks:
        ax.text(0.5, 0.5, "No tracks found in data.", ha="center", va="center", transform=ax.transAxes)
        return

    # Compute metrics for each track
    computed_metrics: dict[str, list[Any]] = {m: [] for m in metrics}

    for _tid, points in tracks.items():
        points = sorted(points, key=lambda p: p[0])  # Sort by time

        if len(points) < 2:
            continue

        # Track length (number of timepoints)
        if "track_length" in metrics:
            computed_metrics["track_length"].append(len(points))

        # Displacement (start to end)
        if "displacement" in metrics:
            start = np.array(points[0][1:])  # z, y, x
            end = np.array(points[-1][1:])
            disp = np.linalg.norm(end - start)
            computed_metrics["displacement"].append(disp)

        # Velocity (total path / time)
        if "velocity" in metrics or "msd" in metrics or "directionality" in metrics:
            total_dist = 0
            for i in range(len(points) - 1):
                p1 = np.array(points[i][1:])
                p2 = np.array(points[i + 1][1:])
                total_dist += np.linalg.norm(p2 - p1)

            duration = points[-1][0] - points[0][0]
            if duration > 0:
                if "velocity" in metrics:
                    computed_metrics["velocity"].append(total_dist / duration)

        # MSD (mean squared displacement)
        if "msd" in metrics and len(points) >= 3:
            coords = np.array([p[1:] for p in points])
            displacements = []
            for lag in range(1, min(len(coords), 10)):
                for i in range(len(coords) - lag):
                    d = np.linalg.norm(coords[i + lag] - coords[i])
                    displacements.append(d**2)
            if displacements:
                computed_metrics["msd"].append(np.mean(displacements))

        # Directionality (displacement / total path)
        if "directionality" in metrics and total_dist > 0:
            start = np.array(points[0][1:])
            end = np.array(points[-1][1:])
            disp = np.linalg.norm(end - start)
            computed_metrics["directionality"].append(disp / total_dist)

    # Create subplots if multiple metrics
    n_metrics = len([m for m in metrics if computed_metrics.get(m)])
    if n_metrics == 0:
        ax.text(0.5, 0.5, "No data for selected metrics.", ha="center", va="center", transform=ax.transAxes)
        return

    # Remove the main axis and create subplots
    ax.remove()
    axes = fig.subplots(1, n_metrics, squeeze=False)[0]

    metric_labels = {
        "track_length": "Track Length (frames)",
        "displacement": "Displacement (pixels)",
        "velocity": "Velocity (pixels/frame)",
        "msd": "MSD (pixels²)",
        "directionality": "Directionality Ratio",
    }

    plot_idx = 0
    for metric in metrics:
        values = computed_metrics.get(metric, [])
        if not values:
            continue

        ax_sub = axes[plot_idx]
        ax_sub.hist(values, bins=20, color="steelblue", edgecolor="white", alpha=0.7)
        ax_sub.axvline(np.mean(values), color="red", linestyle="--", label=f"Mean: {np.mean(values):.2f}")
        ax_sub.axvline(np.median(values), color="orange", linestyle=":", label=f"Median: {np.median(values):.2f}")
        ax_sub.set_xlabel(metric_labels.get(metric, metric))
        ax_sub.set_ylabel("Count")
        ax_sub.legend(fontsize=8)
        plot_idx += 1


def _generate_feature_dist_figure(fig, ax, params: dict, project_root: Path):
    """Generate feature distribution figure.

    Parameters used: dist_features, dist_plot_type
    """
    import numpy as np

    features_str = get_param(params, "dist_features", "")
    feature_names = [f.strip() for f in features_str.split(",") if f.strip()]
    plot_type = get_param(params, "dist_plot_type", "histogram")

    features_df = load_feature_data(project_root)
    if features_df is None:
        ax.text(
            0.5,
            0.5,
            "No feature data found.\nRun feature extraction first.",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        return

    # Get numeric feature columns (exclude metadata columns)
    metadata_cols = {
        "scene_id",
        "timepoint",
        "object_id",
        "label_id",
        "track_id",
        "scene",
        "t",
        "cp_channel",
        "cp_mask_type",
    }
    numeric_cols = [
        c
        for c in features_df.columns
        if c not in metadata_cols and features_df[c].dtype in ["float64", "float32", "int64", "int32"]
    ]

    # Filter to valid features or use defaults
    valid_features = [f for f in feature_names if f in features_df.columns]
    if not valid_features:
        # Fall back to first few numeric columns
        valid_features = numeric_cols[:3] if numeric_cols else []

    if not valid_features:
        ax.text(
            0.5,
            0.5,
            f"No numeric features found.\nAvailable columns: {list(features_df.columns)[:10]}",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        return

    # Create subplots
    n_features = len(valid_features)
    ax.remove()
    axes = fig.subplots(1, n_features, squeeze=False)[0]

    colors = get_distinct_colors(n_features)

    for i, feature in enumerate(valid_features):
        ax_sub = axes[i]
        data = features_df[feature].dropna()

        if plot_type == "histogram":
            ax_sub.hist(data, bins=30, color=colors[i], edgecolor="white", alpha=0.7)
            ax_sub.set_ylabel("Count")
        elif plot_type == "violin":
            parts = ax_sub.violinplot([data], showmeans=True, showmedians=True)
            for pc in parts["bodies"]:
                pc.set_facecolor(colors[i])
                pc.set_alpha(0.7)
            ax_sub.set_xticks([1])
            ax_sub.set_xticklabels([feature])
        elif plot_type == "box":
            bp = ax_sub.boxplot([data], patch_artist=True)
            bp["boxes"][0].set_facecolor(colors[i])
            bp["boxes"][0].set_alpha(0.7)
            ax_sub.set_xticks([1])
            ax_sub.set_xticklabels([feature])
        elif plot_type == "density":
            try:
                from scipy.stats import gaussian_kde

                kde = gaussian_kde(data)
                x_range = np.linspace(data.min(), data.max(), 200)
                ax_sub.fill_between(x_range, kde(x_range), alpha=0.7, color=colors[i])
                ax_sub.set_ylabel("Density")
            except Exception:
                ax_sub.hist(data, bins=30, density=True, color=colors[i], edgecolor="white", alpha=0.7)
                ax_sub.set_ylabel("Density")

        ax_sub.set_xlabel(feature)
        ax_sub.set_title(feature)


def _generate_classification_figure(fig, ax, params: dict, project_root: Path):
    """Generate classification summary figure.

    Parameters used: class_plot_type
    """

    plot_type = get_param(params, "class_plot_type", "pie")

    # Load classification data
    features_df = load_feature_data(project_root)

    class_column = None
    if features_df is not None:
        for col in ["class", "classification", "label", "category", "predicted_class"]:
            if col in features_df.columns:
                class_column = col
                break

    if class_column is None:
        ax.text(
            0.5,
            0.5,
            "No classification data found.\nRun classification first or ensure 'class' column exists.",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        return

    # Count per class
    class_counts = features_df[class_column].value_counts()
    classes = class_counts.index.tolist()
    counts = class_counts.values.tolist()
    colors = get_distinct_colors(len(classes))

    if plot_type == "pie":
        ax.pie(counts, labels=classes, autopct="%1.1f%%", colors=colors)
        ax.set_title("Classification Distribution")
    elif plot_type == "bar":
        ax.bar(range(len(classes)), counts, color=colors)
        ax.set_xticks(range(len(classes)))
        ax.set_xticklabels(classes, rotation=45, ha="right")
        ax.set_ylabel("Count")
        ax.set_title("Classification Distribution")
    elif plot_type == "stacked_bar":
        if "timepoint" in features_df.columns:
            # Stacked by timepoint
            pivot = features_df.groupby(["timepoint", class_column]).size().unstack(fill_value=0)
            pivot.plot(kind="bar", stacked=True, ax=ax, color=colors[: len(pivot.columns)])
            ax.set_xlabel("Timepoint")
            ax.set_ylabel("Count")
            ax.legend(title="Class")
        else:
            ax.bar(range(len(classes)), counts, color=colors)
            ax.set_xticks(range(len(classes)))
            ax.set_xticklabels(classes, rotation=45, ha="right")
        ax.set_title("Classification Distribution")
    elif plot_type == "confusion_matrix":
        # Need ground truth and predictions
        if "true_class" in features_df.columns and class_column in features_df.columns:
            from sklearn.metrics import confusion_matrix

            true = features_df["true_class"]
            pred = features_df[class_column]
            labels = sorted(set(true) | set(pred))
            cm = confusion_matrix(true, pred, labels=labels)

            im = ax.imshow(cm, cmap="Blues")
            ax.set_xticks(range(len(labels)))
            ax.set_yticks(range(len(labels)))
            ax.set_xticklabels(labels, rotation=45, ha="right")
            ax.set_yticklabels(labels)
            ax.set_xlabel("Predicted")
            ax.set_ylabel("True")
            ax.set_title("Confusion Matrix")

            # Add text annotations
            for i in range(len(labels)):
                for j in range(len(labels)):
                    ax.text(
                        j,
                        i,
                        str(cm[i, j]),
                        ha="center",
                        va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black",
                    )

            fig.colorbar(im, ax=ax)
        else:
            ax.text(
                0.5,
                0.5,
                "Confusion matrix requires 'true_class' column.",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )


def _generate_spatial_figure(fig, ax, params: dict, project_root: Path):
    """Generate spatial distribution figure.

    Parameters used: spatial_projection, spatial_color
    """
    import numpy as np

    projection = get_param(params, "spatial_projection", "xy")
    color_by = get_param(params, "spatial_color", "density")

    # Load coordinate data
    features_df = load_feature_data(project_root)
    tracking_data = load_tracking_data(project_root)

    coords = []
    metadata = []  # For coloring

    if features_df is not None:
        # Get centroid columns
        x_col = next((c for c in ["centroid_x", "x", "X"] if c in features_df.columns), None)
        y_col = next((c for c in ["centroid_y", "y", "Y"] if c in features_df.columns), None)
        z_col = next((c for c in ["centroid_z", "z", "Z"] if c in features_df.columns), None)

        if x_col and y_col:
            for _, row in features_df.iterrows():
                x = row[x_col]
                y = row[y_col]
                z = row.get(z_col, 0) if z_col else 0
                coords.append((x, y, z))

                # Metadata for coloring
                meta = {
                    "class": row.get("class", row.get("classification", "unknown")),
                    "timepoint": row.get("timepoint", 0),
                    "track_id": row.get("track_id", 0),
                }
                metadata.append(meta)

    elif tracking_data:
        if "objects" in tracking_data:
            for obj in tracking_data["objects"]:
                x = obj.get("centroid_x", obj.get("x", 0))
                y = obj.get("centroid_y", obj.get("y", 0))
                z = obj.get("centroid_z", obj.get("z", 0))
                coords.append((x, y, z))

                meta = {
                    "class": obj.get("class", "unknown"),
                    "timepoint": obj.get("timepoint", obj.get("t", 0)),
                    "track_id": obj.get("track_id", 0),
                }
                metadata.append(meta)

    if not coords:
        ax.text(
            0.5,
            0.5,
            "No coordinate data found.\nRun feature extraction or tracking first.",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        return

    # New name, not a rebind: `coords` is built above as a list of (x, y, z) tuples,
    # so reusing it hides the 2-D subscripts below behind a list type.
    coord_array = np.array(coords)

    # Select projection axes
    if projection == "xy":
        plot_x, plot_y = coord_array[:, 0], coord_array[:, 1]
        xlabel, ylabel = "X", "Y"
    elif projection == "xz":
        plot_x, plot_y = coord_array[:, 0], coord_array[:, 2]
        xlabel, ylabel = "X", "Z"
    elif projection == "yz":
        plot_x, plot_y = coord_array[:, 1], coord_array[:, 2]
        xlabel, ylabel = "Y", "Z"
    elif projection == "3d":
        # Convert to 3D axes
        ax.remove()
        ax = fig.add_subplot(111, projection="3d")
        plot_x, plot_y, plot_z = coord_array[:, 0], coord_array[:, 1], coord_array[:, 2]
    else:
        plot_x, plot_y = coord_array[:, 0], coord_array[:, 1]
        xlabel, ylabel = "X", "Y"

    # Determine colors
    if color_by == "density":
        try:
            from scipy.stats import gaussian_kde

            if projection == "3d":
                xy = np.vstack([plot_x, plot_y, plot_z])
            else:
                xy = np.vstack([plot_x, plot_y])
            kde = gaussian_kde(xy)
            colors = kde(xy)
            cmap = "viridis"
        except Exception:
            colors = "steelblue"
            cmap = None
    elif color_by == "class":
        class_values = [m["class"] for m in metadata]
        unique_classes = sorted(set(class_values))
        class_colors = get_distinct_colors(len(unique_classes))
        class_map = {c: i for i, c in enumerate(unique_classes)}
        colors = [class_colors[class_map[c]] for c in class_values]
        cmap = None
    elif color_by == "timepoint":
        colors = [m["timepoint"] for m in metadata]
        cmap = "viridis"
    elif color_by == "track_id":
        track_values = [m["track_id"] for m in metadata]
        unique_tracks = sorted(set(track_values))
        track_colors = get_distinct_colors(len(unique_tracks))
        track_map = {t: i for i, t in enumerate(unique_tracks)}
        colors = [track_colors[track_map[t]] for t in track_values]
        cmap = None
    else:
        colors = "steelblue"
        cmap = None

    # Plot
    if projection == "3d":
        if isinstance(colors, str):
            sc = ax.scatter(plot_x, plot_y, plot_z, c=colors, alpha=0.6, s=10)
        elif cmap:
            sc = ax.scatter(plot_x, plot_y, plot_z, c=colors, cmap=cmap, alpha=0.6, s=10)
            fig.colorbar(sc, ax=ax, label=color_by)
        else:
            sc = ax.scatter(plot_x, plot_y, plot_z, c=colors, alpha=0.6, s=10)
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")
    else:
        if isinstance(colors, str):
            sc = ax.scatter(plot_x, plot_y, c=colors, alpha=0.6, s=10)
        elif cmap:
            sc = ax.scatter(plot_x, plot_y, c=colors, cmap=cmap, alpha=0.6, s=10)
            fig.colorbar(sc, ax=ax, label=color_by)
        else:
            sc = ax.scatter(plot_x, plot_y, c=colors, alpha=0.6, s=10)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)

    ax.set_title(f"Spatial Distribution ({projection.upper()}, colored by {color_by})")
