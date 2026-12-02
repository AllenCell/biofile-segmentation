"""
Postprocessing Page for BFS2 Streamlit UI.

Handles OME-Zarr conversion, network copy, manifest generation,
and user plugins. Wires UI controls to the real backend in bfs2.postprocessing.
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypedDict, cast

import streamlit as st

from bfs2.postprocessing.manifest_generator import scan_zarr_outputs
from bfs2.recipes import run_provenance
from bfs2.utils.channel_naming import parse_channel_index
from bfs2.utils.path_utils import is_zarr_staging_path, join_paths, to_posix_path

from ..assistant_panel import pressed_by_assistant
from ..background_jobs import JobState
from ..params import get_param, get_params, save_params_csv_simple, set_param
from ..stage_jobs import active_job, render_job_panel, start_or_attach, stop_active_job
from ..state import add_completed_stage, get_state
from ..state_manager import sm
from ..ui_kit import page_header, run_bar, section, subsection

logger = logging.getLogger(__name__)


@st.cache_resource(ttl=30)
def _cached_detect_gpus():
    """Cached NVML GPU probe (U16) — keeps detect_gpus() out of the rerun path."""
    try:
        from bfs2.utils.gpu_scheduler import detect_gpus

        return detect_gpus()
    except Exception:  # noqa: BLE001
        return []


# Sentinel for "use full dimension extent" in chunk size calculations
_FULL_EXTENT_SENTINEL = 2_147_483_647

# Folder name keywords that indicate mask/label data
_MASK_KEYWORDS = {"mask", "track", "segment", "label", "tracked", "segmented"}
_STRONG_MASK_KEYWORDS = {"mask", "track", "segment", "tracked", "segmented"}
# Folder name keywords that indicate image data
_IMAGE_KEYWORDS = {"raw", "denoise", "corrected", "offset", "stitched"}
_ARTIFACT_GROUP_LABELS = {
    "features": "Features",
    "classification": "Classification",
    "tracking": "Tracking CSV",
    "config": "Processing Parameters",
    "performance_reports": "Performance Reports",
}
_MANIFEST_SUFFIX_RE = (
    r"([_-](?:"
    r"features|feature|classification|classifier_predictions|predictions|"
    r"tracking|tracked\d*|track\d*|segment(?:ation)?|cp(?:_masks?)?|masks?|labels?|metrics?|"
    r"csv|parquet"
    r"))+$"
)
# Typed shapes for postprocessing helpers. The *Item shapes (PackageItem) are
# accreted across discovery + layout passes — many keys are optional. Use
# ``total=False`` so each pass can add what it knows.


class TiffFolder(TypedDict):
    """Top-level TIFF folder discovered under the project root."""

    name: str
    path: str
    file_count: int
    folder_type: str  # "image" | "mask"


class ZarrFolder(TypedDict):
    """A directory containing one or more .zarr stores."""

    name: str
    path: str
    zarr_count: int
    folder_type: str


class TiffTarget(TypedDict):
    """Selectable conversion target (a folder or a recursive subfolder)."""

    label: str
    folder_name: str
    folder_path: str
    folder_type: str
    target_path: str
    target_rel_path: str
    output_rel_dir: str
    mode: str  # "all" | "branch" | "leaf"
    file_count: int


class _DirInfo(TypedDict):
    """Internal helper struct used while expanding TIFF targets."""

    dir_path: Path
    rel_path: str
    direct_tif_count: int
    descendant_tif_count: int
    has_child_tiff_dirs: bool


class ChannelOption(TypedDict):
    """Channel index + friendly name surfaced by ``_discover_channel_indices``."""

    index: int
    name: str
    display: str


class PackageItem(TypedDict, total=False):
    """Zarr/artifact item flowing through discovery, layout, and packaging.

    Different code paths set different keys (zarr vs artifact vs config),
    so all keys are optional and consumers use ``.get(...)``.
    """

    label: str
    name: str
    path: str
    relative_path: str
    hierarchy_path: str
    size_mb: float
    item_type: str
    folder_type: str
    artifact_group: str
    manifest_group: str
    manifest_location_name: str
    source_label: str
    scene_name: str


_SCENE_PATTERNS = (
    re.compile(r"(Position_S\d+)", re.IGNORECASE),
    re.compile(r"(Scene[_-]?\d+)", re.IGNORECASE),
    re.compile(r"(?<![A-Za-z0-9])(S\d+)(?=[_.-]|$)", re.IGNORECASE),
    re.compile(r"(?<![A-Za-z0-9])(P\d+)(?=[_.-]|$)", re.IGNORECASE),
)


def _is_label_free_folder(name: str) -> bool:
    """Treat label-free prediction outputs as image folders, not label masks."""
    name_lower = name.lower()
    return "labelfree" in name_lower or "label_free" in name_lower or "label-free" in name_lower


def _is_mask_folder_name(name: str) -> bool:
    """Classify tracked/segmented mask outputs without mislabeling label-free images."""
    name_lower = name.lower()
    if any(kw in name_lower for kw in _STRONG_MASK_KEYWORDS):
        return True
    if _is_label_free_folder(name):
        return False
    return "label" in name_lower


def _param_as_bool(params: dict[str, str], key: str, default: bool = False) -> bool:
    """Parse boolean-ish parameter values stored in the session CSV."""
    value = get_param(params, key, default)
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


# =============================================================================
# HELPER: Discover TIFF folders
# =============================================================================


def _is_readable_file(path: Path) -> bool:
    """``path.is_file()``, but False for a path the OS cannot stat.

    A symlink created from WSL/Cygwin is a reparse point Windows cannot follow,
    so ``is_file()``/``is_dir()`` raise ``OSError`` (WinError 1920) instead of
    returning False -- one such link anywhere in the project took the whole
    page down.
    """
    try:
        return path.is_file()
    except OSError as exc:
        logger.debug("Skipping unreadable path %s: %s", path, exc)
        return False


def _is_readable_dir(path: Path) -> bool:
    """``path.is_dir()``, but False for a path the OS cannot stat (see _is_readable_file)."""
    try:
        return path.is_dir()
    except OSError as exc:
        logger.debug("Skipping unreadable path %s: %s", path, exc)
        return False


def _count_readable_tiffs(folder: Path) -> int:
    """Count TIFF files under ``folder``, skipping any the OS cannot stat."""
    tiffs = [f for f in folder.rglob("*") if f.suffix.lower() in (".tif", ".tiff")]
    count = sum(1 for f in tiffs if _is_readable_file(f))
    if count < len(tiffs):
        logger.warning(
            "Skipped %d unreadable TIFF(s) under %s (e.g. WSL/Cygwin symlinks Windows cannot follow)",
            len(tiffs) - count,
            folder,
        )
    return count


@st.cache_data(ttl=30, show_spinner=False)
def _discover_tiff_folders(project_root: Path) -> list[TiffFolder]:
    """Scan project_root for subdirectories containing TIFF files.

    Returns list of dicts with keys: name, path, file_count, folder_type.
    """
    folders: list[TiffFolder] = []
    if not project_root.is_dir():
        return folders

    for child in sorted(project_root.iterdir()):
        if not _is_readable_dir(child):
            continue
        # Skip hidden dirs, output dirs, config dirs
        if child.name.startswith((".", "_")) or child.name in (
            "ZarrOut",
            "configs",
            "manifest_logs",
            "FEATURES",
            "CLASSIFICATION",
            "classifier_predictions",
            "performance_reports",
            "__pycache__",
        ):
            continue

        # plugin_output holds one subfolder per plugin, each containing
        # canonical type-based subfolders (images/, labels/, tables/, ...).
        # Only the raster subfolders (images/, labels/) are surfaced here
        # for OME-Zarr conversion; non-raster artifacts are emitted through
        # the combined project manifest instead.
        if child.name == "plugin_output":
            from bfs2.postprocessing.plugin_manifest import (
                discover_plugin_outputs,
                filter_raster_entries,
            )

            raster_entries = filter_raster_entries(discover_plugin_outputs(project_root))
            for entry in raster_entries:
                sub_path = entry["path"]
                folders.append(
                    {
                        "name": f"plugin_output/{entry['plugin_id']}/{entry['kind']}",
                        "path": str(sub_path),
                        "file_count": entry["file_count"],
                        "folder_type": "mask" if entry["kind"] == "labels" else "image",
                    }
                )
            continue

        # Count TIFF files (including in position subfolders)
        tif_count = _count_readable_tiffs(child)
        if tif_count == 0:
            continue

        # Classify as image or mask
        name_lower = child.name.lower()
        if _is_mask_folder_name(child.name):
            folder_type = "mask"
        elif _is_label_free_folder(child.name):
            folder_type = "image"
        elif any(kw in name_lower for kw in _IMAGE_KEYWORDS):
            folder_type = "image"
        else:
            folder_type = "image"  # default to image

        folders.append(
            {
                "name": child.name,
                "path": str(child),
                "file_count": tif_count,
                "folder_type": folder_type,
            }
        )

    return folders


def _tiff_counts_by_dir(folder_path: Path) -> dict[Path, tuple[int, int]]:
    """One walk of *folder_path*: every directory -> (direct TIFF count, descendant TIFF count).

    The previous shape re-walked each subtree once per directory and once more
    per child (``rglob`` inside ``rglob``), which is quadratic in the number of
    position folders and cost 9 s for 25 positions on a network-style mount.
    Nothing is pruned here: hidden and QC folders are skipped when targets are
    emitted, but their TIFFs still count toward their parents exactly as the
    ``rglob`` counts did.
    """
    direct: dict[Path, int] = {folder_path: 0}
    for root, dirnames, filenames in os.walk(folder_path):
        root_path = Path(root)
        for name in dirnames:
            direct.setdefault(root_path / name, 0)
        direct[root_path] = sum(1 for name in filenames if name.lower().endswith((".tif", ".tiff")))
    descendant = dict(direct)
    for dir_path in sorted(direct, key=lambda d: len(d.parts), reverse=True):
        if dir_path != folder_path:
            descendant[dir_path.parent] += descendant[dir_path]
    return {dir_path: (direct[dir_path], descendant[dir_path]) for dir_path in direct}


@st.cache_data(ttl=30, show_spinner=False)
def _discover_tiff_targets(tiff_folders: list[TiffFolder]) -> list[TiffTarget]:
    """Expand top-level TIFF folders into recursive conversion targets.

    Emits an aggregate ``folder/*`` target per folder plus one target per
    nested TIFF-bearing subfolder. The picker only *displays* a subset
    (see :func:`_picker_target_labels`), but the full set is still needed
    for conversion: ``convert_folder`` only treats *immediate* children of the
    input dir as positions, so reaching positions nested under an intermediate
    folder (e.g. ``preprocessed/Raw_Crop/S0``) requires a target whose
    ``target_path`` points at the intermediate folder.
    """
    targets: list[TiffTarget] = []

    for folder in tiff_folders:
        folder_path = Path(folder["path"])
        dir_infos: list[_DirInfo] = []

        _skip_folders = {"sensorqc", "preprocesscrops", "roi_viz", "qc", "thumbnails", "preview", "__pycache__"}
        counts = _tiff_counts_by_dir(folder_path)
        children: dict[Path, list[Path]] = {}
        for dir_path in counts:
            if dir_path != folder_path:
                children.setdefault(dir_path.parent, []).append(dir_path)
        for dir_path in sorted(counts):
            rel_path = dir_path.relative_to(folder_path)
            if any(part.startswith(".") or part.lower() in _skip_folders for part in rel_path.parts):
                continue
            direct_tif_count, descendant_tif_count = counts[dir_path]
            if descendant_tif_count == 0:
                continue

            dir_infos.append(
                {
                    "dir_path": dir_path,
                    "rel_path": "." if rel_path == Path(".") else str(rel_path),
                    "direct_tif_count": direct_tif_count,
                    "descendant_tif_count": descendant_tif_count,
                    "has_child_tiff_dirs": any(counts[child][1] > 0 for child in children.get(dir_path, [])),
                }
            )

        # Add aggregate top-level target first
        targets.append(
            {
                "label": f"{folder['name']}/*",
                "folder_name": folder["name"],
                "folder_path": folder["path"],
                "folder_type": folder["folder_type"],
                "target_path": folder["path"],
                "target_rel_path": ".",
                "output_rel_dir": folder["name"],
                "mode": "all",
                "file_count": folder["file_count"],
            }
        )

        for info in dir_infos:
            if info["rel_path"] == ".":
                continue

            rel_path_obj = Path(info["rel_path"])
            if info["has_child_tiff_dirs"]:
                output_rel_dir = Path(folder["name"]) / rel_path_obj
            elif len(rel_path_obj.parts) <= 1:
                output_rel_dir = Path(folder["name"]) / rel_path_obj
            else:
                output_rel_dir = Path(folder["name"]) / rel_path_obj.parent

            targets.append(
                {
                    "label": f"{folder['name']}/{info['rel_path']}",
                    "folder_name": folder["name"],
                    "folder_path": folder["path"],
                    "folder_type": folder["folder_type"],
                    "target_path": str(info["dir_path"]),
                    "target_rel_path": info["rel_path"],
                    "output_rel_dir": str(output_rel_dir),
                    "mode": "branch" if info["has_child_tiff_dirs"] else "leaf",
                    "file_count": info["descendant_tif_count"],
                }
            )

    return targets


def _picker_target_labels(tiff_targets: list[TiffTarget]) -> list[str]:
    """Labels shown in the conversion picker.

    For a folder whose immediate children are *output-type* subfolders — each
    holding position subfolders (e.g. ``Preprocessed/Raw_Crop/S0``) — list
    those output-type subfolders one level down, so users select a specific
    output type rather than the bare top-level catch-all. For a folder whose
    immediate children are positions (TIFFs directly inside, e.g.
    ``Raw/Position_S0``), or which has no subfolders, list the single aggregate
    ``folder/*`` entry instead, so the picker is not flooded with one entry per
    position. The nested/leaf targets stay in ``tiff_targets`` for conversion.
    """
    by_folder: dict[str, list[TiffTarget]] = {}
    for target in tiff_targets:
        by_folder.setdefault(target["folder_name"], []).append(target)

    labels: list[str] = []
    seen: set[str] = set()
    for group in by_folder.values():
        # An output-type folder is an immediate (depth-1) child that itself
        # contains TIFF-bearing position subfolders (mode == "branch").
        output_type_labels = [
            target["label"]
            for target in group
            if target.get("mode") == "branch" and len(Path(target["target_rel_path"]).parts) == 1
        ]
        chosen = output_type_labels or [target["label"] for target in group if target.get("mode") == "all"]
        for label in chosen:
            if label not in seen:
                seen.add(label)
                labels.append(label)
    return labels


def _discover_channel_indices(
    params: dict[str, str],
    tiff_targets: list[TiffTarget],
) -> list[ChannelOption]:
    """Scan selected TIFF targets for channel ids and map them to friendly names."""

    found: set[int] = set()
    for target in tiff_targets:
        target_path = Path(target["target_path"])
        for f in target_path.rglob("*"):
            if f.suffix.lower() not in (".tif", ".tiff") or not _is_readable_file(f):
                continue
            channel_idx = parse_channel_index(f.name)
            if channel_idx is not None:
                found.add(channel_idx)

    if not found:
        channel_count = int(get_param(params, "channel_count", 0) or 0)
        found = set(range(max(channel_count, 0)))

    # Build label-free channel index lookup for friendly names
    lf_nuclei_idx = get_param(params, "lf_nuclei_channel_index", None)
    lf_cell_idx = get_param(params, "lf_cell_channel_index", None)
    lf_names: dict[int, str] = {}
    if lf_nuclei_idx is not None and str(lf_nuclei_idx).strip():
        try:
            lf_names[int(lf_nuclei_idx)] = "Labelfree Nuclei"
        except (ValueError, TypeError):
            pass
    if lf_cell_idx is not None and str(lf_cell_idx).strip():
        try:
            lf_names[int(lf_cell_idx)] = "Labelfree Cell"
        except (ValueError, TypeError):
            pass

    options: list[ChannelOption] = []
    used_labels: set[str] = set()
    for idx in sorted(found):
        name = str(get_param(params, f"ch{idx}_name", "") or "").strip()
        if not name and idx in lf_names:
            name = lf_names[idx]
        if not name:
            name = f"Channel {idx}"
        display = name
        if not display or display in used_labels or display == f"Channel {idx}":
            display = f"{name} (C{idx})"
        used_labels.add(display)
        options.append({"index": idx, "name": name, "display": display})

    return options


def _parse_index_csv(value: Any) -> list[int]:
    """Parse a comma-separated list of integers."""
    if value is None:
        return []
    if isinstance(value, int):
        return [value]
    out: list[int] = []
    for item in str(value).split(","):
        item = item.strip()
        if not item:
            continue
        try:
            out.append(int(item))
        except ValueError:
            continue
    return out


def _find_latest_processing_params_file(project_root: Path) -> Path | None:
    """Return the newest timestamped processing_parameters CSV if present."""
    candidates: list[Path] = []
    config_dir = project_root / "configs"
    if config_dir.exists():
        candidates.extend(sorted(config_dir.glob("processing_parameters*.csv")))
    candidates.extend(sorted(project_root.glob("processing_parameters*.csv")))
    if not candidates:
        return None
    return max(candidates, key=lambda path: path.stat().st_mtime)


def _build_processing_params_item(project_root: Path) -> PackageItem | None:
    """Build a package item for the copied processing-parameters CSV."""
    params_file = _find_latest_processing_params_file(project_root)
    if params_file is None or not params_file.is_file():
        return None
    rel_path = params_file.relative_to(project_root)
    size_mb = params_file.stat().st_size / (1024 * 1024)
    return {
        "label": f"Processing Parameters: {rel_path}",
        "name": params_file.stem,
        "path": str(params_file),
        "relative_path": str(rel_path),
        "size_mb": round(size_mb, 2),
        "item_type": "file",
        "folder_type": "artifact",
        "artifact_group": "config",
        "manifest_group": "artifact_config",
    }


def _canonical_manifest_group_name(item: PackageItem) -> str:
    """Collapse related zarr/artifact outputs onto the same FOV-like group name."""
    rel_path = item.get("relative_path") or item.get("path") or item.get("name") or "package"
    base_name = Path(str(rel_path)).stem
    cleaned = base_name
    while True:
        stripped = re.sub(_MANIFEST_SUFFIX_RE, "", cleaned, flags=re.IGNORECASE)
        stripped = stripped.rstrip("_- ")
        if stripped == cleaned:
            break
        cleaned = stripped
    return cleaned or base_name or "package"


def _group_package_items_for_manifests(
    package_items: list[PackageItem],
    grouping: str = "per_scene",
) -> dict[str, list[PackageItem]]:
    """Group selected package items for manifest generation.

    Parameters
    ----------
    grouping : str
        ``"per_scene"`` (default) — one manifest per ROI scene with full
        folder context in the name (e.g., ``Raw_Crop_filename_S0``).
        ``"per_type"`` — one manifest per output type defined by
        ``manifest_group`` (e.g., ``zarr_image``, ``artifact_features``).
    """
    groups: dict[str, list[PackageItem]] = {}
    for item in package_items:
        if grouping == "per_type":
            group_name = str(item.get("manifest_group") or _canonical_manifest_group_name(item))
        else:
            group_name = str(item.get("scene_name") or _canonical_manifest_group_name(item))
        groups.setdefault(group_name, []).append(item)
    return groups


def _sanitize_path_component(value: str) -> str:
    """Normalize free-form labels into safe path components."""
    cleaned = re.sub(r"[<>:\"/\\\\|?*]+", "_", str(value).strip())
    cleaned = re.sub(r"\s+", "_", cleaned)
    cleaned = cleaned.strip("._-")
    return cleaned or "dataset"


def _extract_scene_name(item: PackageItem) -> str:
    """Infer a stable scene/FOV identifier including folder context.

    Builds a name like ``Raw_Crop_3500008161_20251118_Nikon1_S0`` from the
    hierarchy path so that scenes from different folders do not collide
    (previously bare ``S0`` would overwrite across folders).
    """
    # Prefer hierarchy_path (zarr) > relative_path (artifact) > path > name
    hierarchy = str(item.get("hierarchy_path") or item.get("relative_path") or "")
    if hierarchy:
        hp = Path(hierarchy.replace("\\", "/"))
        # Parent folder provides context (e.g., "Raw_Crop")
        folder_context = hp.parent.name if hp.parent != Path(".") else ""
        stem = hp.stem  # e.g., "3500008161_20251118_Nikon1_S0"
        # Build full context name: folder_stem
        if folder_context and stem:
            full_name = f"{folder_context}_{stem}"
        elif stem:
            full_name = stem
        elif folder_context:
            full_name = folder_context
        else:
            full_name = ""
        if full_name:
            return _sanitize_path_component(full_name)

    # Fallback: try all candidate strings for a scene pattern
    candidates = [
        str(item.get("path") or ""),
        str(item.get("name") or ""),
    ]
    for candidate in candidates:
        if not candidate:
            continue
        for pattern in _SCENE_PATTERNS:
            match = pattern.search(candidate)
            if match:
                return _sanitize_path_component(match.group(1))
    return _sanitize_path_component(_canonical_manifest_group_name(item))


def _source_label_for_item(item: PackageItem) -> str:
    """Choose a compact label for the modality/source bucket."""
    source = item.get("source_label") or item.get("artifact_group") or item.get("folder_type") or "output"
    source_path = Path(str(source))
    return _sanitize_path_component(source_path.name or str(source))


def _apply_dataset_layout(package_items: list[PackageItem], dataset_name: str) -> list[PackageItem]:
    """Rewrite relative paths so copied/packaged data lands under one dataset root.

    Preserves the project folder hierarchy instead of flattening to scene/source_label.
    Zarr items use ``hierarchy_path`` (project-relative, without ZarrOut prefix).
    Artifact items use their existing ``relative_path`` (project-relative).
    """
    dataset_root = _sanitize_path_component(dataset_name)
    laid_out: list[PackageItem] = []
    for item in package_items:
        updated: PackageItem = cast("PackageItem", dict(item))
        item_path = Path(str(item.get("path", "")))
        basename = item_path.name or f"{updated.get('name', 'item')}"

        if updated.get("artifact_group") == "config":
            hierarchy = updated.get("relative_path") or f"configs/{basename}"
            rel_path = Path(dataset_root) / hierarchy
            updated["scene_name"] = "configs"
            updated["manifest_location_name"] = "processing_parameters"
        else:
            # Use hierarchy_path (zarr items) or relative_path (artifact items)
            # to preserve the project folder structure
            hierarchy = updated.get("hierarchy_path") or updated.get("relative_path") or basename
            rel_path = Path(dataset_root) / hierarchy

            # Set scene_name and manifest_location_name as metadata for grouping
            scene_name = _extract_scene_name(updated)
            source_label = _source_label_for_item(updated)
            location_label = f"{source_label}/{updated.get('name', basename)}"
            updated["scene_name"] = scene_name
            updated["manifest_location_name"] = location_label

        updated["relative_path"] = str(rel_path)
        laid_out.append(updated)
    return laid_out


def _saved_zarr_dir_selection(saved_value: str, available_zarrs: list[str]) -> list[str]:
    """Widget default for the zarr-directory picker: only what was actually saved.

    Never falls back to ``available_zarrs``. Those options are zarr stores that
    have *already been converted*, so pre-selecting them all wrote a subset of
    past outputs into the CSV on the next save — a selection nobody made — and
    ``bfs batch`` then narrowed later headless runs to whatever had been
    converted first. Empty already means "all in checked categories" downstream.

    Labels absent from *available_zarrs* are dropped: a session_state value
    naming a vanished option raises Streamlit's ``InvalidOptionValue``.
    """
    return [
        label.strip() for label in str(saved_value).split("|") if label.strip() and label.strip() in available_zarrs
    ]


def _resolve_tiff_targets(
    tiff_targets: list[TiffTarget],
    selected_labels: list[str],
) -> list[TiffTarget]:
    """Empty selection means every TIFF target visible after checkbox filtering.

    `tiff_targets` is already filtered by the include-image / include-mask
    checkboxes, so falling back to the full list respects those toggles.
    """
    if not selected_labels:
        return list(tiff_targets)
    return [t for t in tiff_targets if t["label"] in selected_labels]


# =============================================================================
# HELPER: Discover Zarr directories
# =============================================================================


@st.cache_data(ttl=30, show_spinner=False)
def _discover_zarr_folders(project_root: Path) -> list[ZarrFolder]:
    """Scan project_root for directories containing .zarr files.

    Groups by parent directory (e.g., "FixedOffsetCorrected", "Raw"),
    not by individual .zarr file. Returns one entry per directory with
    a count of zarr files inside it.

    Cached for 30s to keep widget interactions snappy. Callers that mutate
    the project tree (e.g., after conversion completes) should invoke
    ``_discover_zarr_folders.clear()`` to force a refresh.
    """
    from collections import defaultdict

    if not project_root.is_dir():
        return []

    # Walk only until we hit a `.zarr` directory — don't descend into the
    # pyramid/chunk tree underneath. ``rglob("*.zarr")`` would otherwise scan
    # every chunk directory inside each store, which is the slow path.
    dir_zarrs: dict[str, list[Path]] = defaultdict(list)

    def _walk(directory: Path) -> None:
        try:
            entries = list(directory.iterdir())
        except OSError:
            return
        for entry in entries:
            if not entry.is_dir():
                continue
            if is_zarr_staging_path(entry.name):
                # An unpublished conversion staging tree. Its suffix is not
                # ``.zarr``, so without this the walk descends into it and lists
                # the half-written store nested inside as a real output.
                continue
            if entry.suffix == ".zarr":
                dir_zarrs[str(entry.parent)].append(entry)
                continue  # don't descend into zarr internals
            _walk(entry)

    _walk(project_root)

    folders: list[ZarrFolder] = []
    for parent_str, zarr_paths in sorted(dir_zarrs.items()):
        parent = Path(parent_str)
        # Use relative path from project_root for display name
        try:
            rel_parent = str(parent.relative_to(project_root))
        except ValueError:
            rel_parent = parent.name

        # Classify based on directory name
        if _is_mask_folder_name(rel_parent):
            folder_type = "mask"
        elif _is_label_free_folder(rel_parent):
            folder_type = "image"
        else:
            folder_type = "image"

        folders.append(
            {
                "name": rel_parent,
                "path": str(parent),
                "zarr_count": len(zarr_paths),
                "folder_type": folder_type,
            }
        )

    return folders


@st.cache_data(ttl=30, show_spinner=False)
def _discover_packaging_artifacts(project_root: Path) -> list[PackageItem]:
    """Discover non-zarr outputs that should be packageable in postprocessing.

    Cached for 30s to keep widget interactions snappy. Callers that mutate
    the project tree should invoke ``_discover_packaging_artifacts.clear()``
    to force a refresh.
    """
    artifacts: list[PackageItem] = []
    seen_paths: set[Path] = set()

    def add_file(file_path: Path, group: str) -> None:
        if not _is_readable_file(file_path) or file_path in seen_paths:
            return
        if any(part.endswith(".zarr") for part in file_path.parts):
            return
        rel_path = file_path.relative_to(project_root)
        size_mb = file_path.stat().st_size / (1024 * 1024)
        artifacts.append(
            {
                "label": f"{_ARTIFACT_GROUP_LABELS[group]}: {rel_path}",
                "name": file_path.stem,
                "path": str(file_path),
                "relative_path": str(rel_path),
                "size_mb": round(size_mb, 2),
                "item_type": "file",
                "folder_type": "artifact",
                "artifact_group": group,
                "manifest_group": f"artifact_{group}",
                "source_label": group,
            }
        )
        seen_paths.add(file_path)

    for dirname, group in (
        ("FEATURES", "features"),
        ("features", "features"),
        ("CLASSIFICATION", "classification"),
        ("classifier_predictions", "classification"),
    ):
        root = project_root / dirname
        if not _is_readable_dir(root):
            continue
        for file_path in sorted(root.rglob("*")):
            if _is_readable_file(file_path):
                add_file(file_path, group)

    # Walk project tree for tracking CSVs but skip the zarr chunk forest. With
    # pyramid OME-Zarr stores there are tens of thousands of chunk directories
    # under every .zarr; rglob would scan them all.
    def _walk_skipping_zarrs(root: Path):
        try:
            entries = list(root.iterdir())
        except OSError:
            return
        for entry in entries:
            if _is_readable_dir(entry):
                if entry.suffix == ".zarr":
                    continue
                yield from _walk_skipping_zarrs(entry)
            elif entry.suffix == ".csv" and _is_readable_file(entry):
                yield entry

    for file_path in sorted(_walk_skipping_zarrs(project_root)):
        lower_parts = {part.lower() for part in file_path.parts}
        # Skip files that belong to performance_reports or configs directories
        if "performance_reports" in lower_parts or "configs" in lower_parts:
            continue
        if "track" in lower_parts or any("track" in part for part in lower_parts):
            add_file(file_path, "tracking")

    # Performance reports
    perf_root = project_root / "performance_reports"
    if _is_readable_dir(perf_root):
        for file_path in sorted(perf_root.rglob("*")):
            if _is_readable_file(file_path):
                add_file(file_path, "performance_reports")

    # Config files
    config_root = project_root / "configs"
    if _is_readable_dir(config_root):
        for file_path in sorted(config_root.rglob("*")):
            if _is_readable_file(file_path):
                add_file(file_path, "config")

    return artifacts


# =============================================================================
# MAIN RENDER
# =============================================================================


def render_postprocessing_page():
    """Render the Postprocessing page."""
    page_header(
        "Postprocess",
        subtitle="Convert results to OME-Zarr, copy them to the network and generate manifests.",
    )
    params = get_params()
    project_root = Path(get_state("project_root", ""))

    if not project_root or not project_root.is_dir():
        st.warning("Please set a project root in Load Data first.")
        return

    # ==================== OME-ZARR CONVERSION ====================
    section("OME-Zarr Conversion")

    tiff_folders = _discover_tiff_folders(project_root)

    # Always show filter checkboxes so pipeline can be configured before results exist
    col_img, col_mask = st.columns(2)
    with col_img:
        sm.checkbox("Include image folders", "post_include_image_folders", default=True)
    with col_mask:
        sm.checkbox("Include mask folders", "post_include_mask_folders", default=True)

    if not tiff_folders:
        st.caption("No TIFF folders found yet. Checked folder types will be converted when they are produced.")
    else:
        # Show available folders
        subsection("Available TIFF Folders")
        for f in tiff_folders:
            st.markdown(f"- {f['name']} ({f['file_count']} files) - {f['folder_type']}")

        # Filter folder list and expand into selectable subfolder targets
        include_images = sm.get("post_include_image_folders", True)
        include_masks = sm.get("post_include_mask_folders", True)
        filtered_folders = [
            f
            for f in tiff_folders
            if (f["folder_type"] == "image" and include_images) or (f["folder_type"] == "mask" and include_masks)
        ]
        # tiff_targets keeps the full nested set for conversion; the picker only
        # shows the aggregate folder/* entries (one per dataset folder).
        tiff_targets = _discover_tiff_targets(filtered_folders)
        available_target_labels = _picker_target_labels(tiff_targets)

        # Persist selection across page switches via session state
        # Uses pipe-delimited storage because folder names may contain commas
        def _on_change_pipe_delimited(param_name: str, widget_key: str) -> callable:
            def _cb() -> None:
                set_param(param_name, "|".join(st.session_state[widget_key]), save=True)

            return _cb

        saved_selection = get_param(params, "post_selected_tiff_targets", "")
        if saved_selection:
            saved_labels = [s.strip() for s in str(saved_selection).split("|") if s.strip()]
            default_labels = [label for label in saved_labels if label in available_target_labels]
        else:
            default_labels = available_target_labels
        # Seed defaults only on first render. Afterwards, prune stale entries
        # (options that no longer exist) but otherwise respect the user's
        # selection — including an intentionally empty one. Re-seeding empty
        # back to default_labels made "Clear all" instantly repopulate every
        # option; empty already means "all in checked categories" downstream.
        if "post_selected_tiff_targets" not in st.session_state:
            st.session_state["post_selected_tiff_targets"] = default_labels
        else:
            current_selection = st.session_state.get("post_selected_tiff_targets") or []
            st.session_state["post_selected_tiff_targets"] = [
                label for label in current_selection if label in available_target_labels
            ]
        st.multiselect(
            "Select folders to convert (leave empty for all)",
            options=available_target_labels,
            key="post_selected_tiff_targets",
            on_change=_on_change_pipe_delimited("post_selected_tiff_targets", "post_selected_tiff_targets"),
            help=(
                "One entry per output-type subfolder, one level down from each top-level "
                "folder (e.g. Preprocessed/BROffsetCorrected_Denoised_Crop, Segmented/<model>, "
                "Tracked/<model>). Folders whose subfolders are positions (TIFFs directly inside) "
                "show a single folder/* entry instead. Each converts every TIFF beneath it. "
                "Empty selection means every entry whose category (image/mask) is checked above."
            ),
        )

        if tiff_targets:
            st.caption("Each entry converts all TIFFs beneath it, preserving its nested position structure.")

        # --- Conversion Parameters ---
        subsection("Conversion Parameters")

        row1_c1, row1_c2, row1_c3 = st.columns(3)
        with row1_c1:
            _chunk_mode_options = ["Auto", "Fixed", "NVMe"]
            sm.selectbox(
                "Chunking Mode",
                "post_chunk_mode",
                options=_chunk_mode_options,
                default="Auto",
                help=(
                    "Auto targets ~16 MB per chunk, which reads fastest: a viewer turns each chunk "
                    "into one task, so ~14-28 MB chunks stream at 2.1-2.2 GB/s against 1.8 at 7 MB. "
                    "Fixed uses the XY/Z values below. "
                    "NVMe writes one chunk per volume - simplest to write, but a single task per "
                    "timepoint, measured ~3x slower to read. Leave this on Auto unless you know "
                    "you need otherwise."
                ),
            )
            chunk_mode = {"Auto": "auto", "Fixed": "fixed", "NVMe": "nvme"}.get(
                sm.get("post_chunk_mode", "Auto"), "auto"
            )

        with row1_c2:
            sm.number_input(
                "XY Chunk Size",
                "post_xy_chunk",
                default=1024,
                min_value=64,
                max_value=4096,
                step=64,
                disabled=chunk_mode in ("auto", "nvme"),
            )

        with row1_c3:
            sm.slider(
                "Compression Level",
                "post_clevel",
                default=1,
                min_value=0,
                max_value=5,
                help="Codec effort only. This does not create lower-resolution pyramid levels.",
            )

        row2_c1, row2_c2, row2_c3 = st.columns(3)
        with row2_c1:
            sm.number_input(
                "Threads per Worker",
                "post_threads",
                default=16,
                min_value=1,
                max_value=256,
                help="Threads for parallel read+write I/O. 32-64 for NVMe with compression, 64-128 for uncompressed mmap.",
            )

        with row2_c2:
            sm.number_input(
                "Z Chunk Size",
                "post_z_chunk",
                default=8,
                min_value=1,
                max_value=512,
                step=1,
                disabled=chunk_mode in ("auto", "nvme"),
            )

        with row2_c3:
            sm.number_input(
                "Parallel Workers",
                "post_workers",
                default=4,
                min_value=1,
                max_value=16,
            )

        row3_c1, row3_c2, row3_c3, row3_c4 = st.columns(4)
        with row3_c1:
            # Persist the canonical value ("2"/"3"); show friendly labels via format_func.
            _zarr_format_labels = {"2": "v2 (default)", "3": "v3"}
            sm.selectbox(
                "Zarr Format",
                "post_zarr_format",
                options=["2", "3"],
                default="2",
                format_func=lambda v: _zarr_format_labels.get(str(v), str(v)),
                help="v2 is recommended for maximum compatibility with napari and other viewers",
            )
            _zf_raw = str(sm.get("post_zarr_format", "2")).strip().lower()
            zarr_format_val = 3 if _zf_raw == "3" else 2

        with row3_c2:
            sm.checkbox(
                "Use full XY extent per stack",
                "post_full_xy_chunk",
                default=False,
                help="Uses the full Y/X dimensions of each stack as one chunk. Useful for small cropped stacks; often slower for large volumes.",
                disabled=chunk_mode in ("auto", "nvme"),
            )
        with row3_c3:
            sm.checkbox(
                "Use full Z extent per stack",
                "post_full_z_chunk",
                default=False,
                help="Uses the full Z depth of each stack as one chunk. Better for small crops; worse for large stacks because it reduces chunk parallelism.",
                disabled=chunk_mode in ("auto", "nvme"),
            )
        with row3_c4:
            sm.number_input(
                "Prefetch I/O Readers",
                "post_prefetch_readers",
                default=4,
                min_value=1,
                max_value=64,
                help="Background threads that pre-load TIF files into RAM so the GPU doesn't stall waiting for disk I/O. NVMe: 16-32, SATA SSD: 3-4, HDD: 2. Higher values (32-64) help saturate NVMe bandwidth.",
            )

        row4_c1, row4_c2, _row4_c3 = st.columns(3)
        with row4_c1:
            sm.number_input(
                "GPU Batch Size",
                "post_gpu_batch_size",
                default=8,
                min_value=1,
                max_value=32,
                help=(
                    "Number of 3D volumes uploaded to the GPU in a single nvCOMP batch "
                    "encode call. Higher values amortize PCIe transfer overhead and "
                    "improve GPU utilization, but require more GPU memory. "
                    "Each volume uses ~1.8 GB VRAM (for 859×1053×1076 uint16). "
                    "Recommended: 4 (safe, ~7 GB/batch), 8 (balanced, ~14 GB/batch), "
                    "12 (aggressive, ~22 GB/batch for 48 GB GPUs). "
                    "With dual GPUs, batches alternate between devices via round-robin."
                ),
            )

        # --- Pyramid & Sharding ---
        subsection("Pyramid & Sharding")
        pyr_c1, pyr_c2, pyr_c3, pyr_c4 = st.columns(4)
        with pyr_c1:
            sm.checkbox(
                "Generate pyramid levels",
                "post_pyramid_enabled",
                default=False,
                help=(
                    "Create a multi-resolution pyramid. Strongly recommended: without it a 3D view has "
                    "to load the full-resolution volume for every timepoint."
                ),
            )
        with pyr_c2:
            sm.number_input(
                "Pyramid levels",
                "post_pyramid_levels",
                default=0,
                min_value=0,
                max_value=8,
                disabled=not sm.get("post_pyramid_enabled", False),
                help="Number of downsample levels (0 = auto: halve Z/Y/X until < 2048×2048 or 8 levels max)",
            )
        with pyr_c3:
            sm.checkbox(
                "Enable sharding",
                "post_sharding_enabled",
                default=False,
                help=(
                    "Group chunks into one file per volume, so a long time series is not millions of "
                    "files. Requires Zarr v3. Chunk size is unchanged, so reads stay fast "
                    "(measured 1376 MB/s sharded against 1507 unsharded)."
                ),
            )
        with pyr_c4:
            sm.number_input(
                "Shard Z blocks",
                "post_shard_z_blocks",
                default=0,
                min_value=0,
                max_value=64,
                disabled=not sm.get("post_sharding_enabled", False),
                help="Z-chunk blocks per shard (0 = full Z stack per shard)",
            )

        # Auto-switch to v3 when sharding is enabled
        if sm.get("post_sharding_enabled", False):
            zarr_format_val = 3

        available_channels = _discover_channel_indices(
            params,
            _resolve_tiff_targets(tiff_targets, sm.get("post_selected_tiff_targets", [])),
        )
        selected_channel_indices: list[int] = []

        if available_channels:
            subsection("Channels to Include")
            saved_channel_indices = _parse_index_csv(get_param(params, "post_selected_channel_indices", ""))
            if not saved_channel_indices:
                saved_channel_indices = [opt["index"] for opt in available_channels]

            channel_cols = st.columns(min(len(available_channels), 4))
            for idx, option in enumerate(available_channels):
                with channel_cols[idx % len(channel_cols)]:
                    sm.checkbox(
                        option["display"],
                        f"post_channel_select_{option['index']}",
                        default=option["index"] in saved_channel_indices,
                    )
                    if sm.get(f"post_channel_select_{option['index']}"):
                        selected_channel_indices.append(int(option["index"]))

            set_param(
                "post_selected_channel_indices",
                ",".join(str(idx) for idx in selected_channel_indices),
                save=False,
            )
            if not selected_channel_indices:
                st.warning("Select at least one channel to include in the zarr output.")
        else:
            st.info("Channel names were not detected from the selected TIFF folders. All channels will be included.")

        # Persist the canonical value ("blosc"/"nvcomp"); show friendly labels via format_func.
        _compression_labels = {"blosc": "Blosc Zstd (default)", "nvcomp": "nvCOMP Zstd (experimental)"}
        sm.selectbox(
            "Compression Backend",
            "post_compression_backend",
            options=["blosc", "nvcomp"],
            default="blosc",
            format_func=lambda v: _compression_labels.get(str(v), str(v)),
            help="nvCOMP is only used for Zarr v2 and requires the optional nvidia-nvcomp Python package. Keep this off unless you control the reader environment.",
        )
        compression_backend = "nvcomp" if str(sm.get("post_compression_backend", "blosc")) == "nvcomp" else "blosc"

        detected_gpus = _cached_detect_gpus()
        if detected_gpus:
            gpu_labels = [f"GPU {gid}: {name} ({mem // (1024**3)} GB)" for gid, name, mem in detected_gpus]
            gpu_id_by_label = {label: gid for label, (gid, _, _) in zip(gpu_labels, detected_gpus, strict=False)}
            saved_gpu_ids = set(_parse_index_csv(get_param(params, "post_nvcomp_devices", "")))
            default_gpu_labels = [label for label, gid in gpu_id_by_label.items() if gid in saved_gpu_ids]
            if not default_gpu_labels and detected_gpus:
                default_gpu_labels = [gpu_labels[0]]

            def _on_change_gpu_devices() -> None:
                labels = st.session_state["post_nvcomp_device_select"]
                ids = sorted(gpu_id_by_label[lbl] for lbl in labels if lbl in gpu_id_by_label)
                set_param("post_nvcomp_devices", ",".join(str(gid) for gid in ids), save=True)

            if "post_nvcomp_device_select" not in st.session_state:
                st.session_state["post_nvcomp_device_select"] = default_gpu_labels
            st.multiselect(
                "nvCOMP GPU Devices",
                options=gpu_labels,
                key="post_nvcomp_device_select",
                on_change=_on_change_gpu_devices,
                help="GPU(s) for nvCOMP compression. Each selected device gets its own compressor worker.",
                disabled=compression_backend != "nvcomp",
            )
            _selected_gpu_labels = sm.get("post_nvcomp_device_select", [])
            selected_gpu_ids = (
                sorted(gpu_id_by_label[label] for label in _selected_gpu_labels if label in gpu_id_by_label)
                if _selected_gpu_labels
                else [detected_gpus[0][0]]
            )
            nvcomp_devices = ",".join(str(gid) for gid in selected_gpu_ids)
        else:
            sm.text_input(
                "nvCOMP GPU Devices",
                "post_nvcomp_devices",
                default="0",
                help="Fallback device-id list used when GPU names cannot be detected.",
                disabled=compression_backend != "nvcomp",
            )
            nvcomp_devices = sm.get("post_nvcomp_devices", "0")
        set_param("post_nvcomp_devices", nvcomp_devices, save=False)

        st.caption(
            "The writer currently emits resolution level 0 only. Downsampling/pyramid generation is separate from compression. Auto chunking targets practical chunk sizes from the actual volume shape."
        )

        # Voxel sizes (read-only from Load Data metadata)
        voxel_xy = get_param(params, "voxel_xy_um", None)
        voxel_z = get_param(params, "voxel_z_um", None)

        subsection("Voxel Size (microns)", help="Read from the Load Data metadata; set it on the Load Data page.")
        vox_c1, vox_c2 = st.columns(2)
        with vox_c1:
            st.number_input(
                "XY Voxel Size (\u00b5m)",
                value=float(voxel_xy) if voxel_xy else 0.0,
                disabled=True,
                key="post_voxel_xy_display",
                help="Set in Load Data page from image metadata",
            )
        with vox_c2:
            st.number_input(
                "Z Voxel Size (\u00b5m)",
                value=float(voxel_z) if voxel_z else 0.0,
                disabled=True,
                key="post_voxel_z_display",
                help="Set in Load Data page from image metadata",
            )

        # Output directory name
        sm.text_input(
            "Output Directory Name",
            "post_output_dir_name",
            default="ZarrOut",
            help="Subdirectory under project root for zarr outputs",
        )

        # Layer name components for unique napari layer names
        _layer_component_options = ["Folder", "Subfolder", "Position"]

        def _on_change_layer_components() -> None:
            set_param(
                "post_layer_name_components",
                "|".join(st.session_state["post_layer_name_components"]),
                save=True,
            )

        _saved_layer_components = str(get_param(params, "post_layer_name_components", "Subfolder|Position"))
        _default_components = [
            c.strip() for c in _saved_layer_components.split("|") if c.strip() in _layer_component_options
        ]
        if not _default_components:
            _default_components = ["Subfolder", "Position"]
        if "post_layer_name_components" not in st.session_state:
            st.session_state["post_layer_name_components"] = _default_components
        st.multiselect(
            "Napari Layer Name Components",
            options=_layer_component_options,
            key="post_layer_name_components",
            on_change=_on_change_layer_components,
            help=(
                "Select which parts to include in napari layer names. "
                "**Folder**: top-level folder (e.g. Preprocessed, Segmented). "
                "**Subfolder**: the conversion target name (e.g. BROffsetCorrected_Denoised_Crop). "
                "**Position**: scene/position name (e.g. S0). "
                "Channel name is always appended. "
                "Example: Folder+Subfolder+Position → Preprocessed_BROffsetCorrected_Crop_S0_488nm"
            ),
        )

        # --- Convert Button ---
        render_job_panel("zarr_conversion", project_root, label="OME-Zarr conversion")
        convert_bar = run_bar(
            "btn_convert_zarr",
            run_label="Convert to OME-Zarr",
            stop_key="btn_stop_convert_zarr",
            stop_label="Stop Conversion",
        )
        if convert_bar.stop:
            stop_active_job("zarr_conversion", project_root)
            stop_active_job("postprocessing", project_root)
            st.warning("Stop requested - conversion will stop after the current folder completes")
        if convert_bar.run:
            busy = _postprocess_busy(project_root)
            if busy is not None:
                st.warning(f"{busy.capitalize()} is already running for this project; finish or stop it first.")
                return
            save_params_csv_simple()
            if available_channels and not selected_channel_indices:
                st.error("Select at least one channel before starting conversion.")
                return
            _run_zarr_conversion(
                project_root=project_root,
                all_targets=tiff_targets,
                selected_targets=_resolve_tiff_targets(tiff_targets, sm.get("post_selected_tiff_targets", [])),
                output_dir_name=sm.get("post_output_dir_name", "ZarrOut"),
                chunk_mode=chunk_mode,
                xy_chunk=int(sm.get("post_xy_chunk", 1024)),
                z_chunk=int(sm.get("post_z_chunk", 8)),
                use_full_xy_chunk=bool(sm.get("post_full_xy_chunk", False)),
                use_full_z_chunk=bool(sm.get("post_full_z_chunk", False)),
                channels=(
                    "all"
                    if not available_channels or len(selected_channel_indices) == len(available_channels)
                    else ",".join(str(idx) for idx in selected_channel_indices)
                ),
                channel_name_map={int(opt["index"]): str(opt["name"]) for opt in available_channels},
                clevel=int(sm.get("post_clevel", 1)),
                compression_backend=compression_backend,
                nvcomp_devices=nvcomp_devices,
                threads=int(sm.get("post_threads", 16)),
                workers=int(sm.get("post_workers", 4)),
                prefetch_readers=int(sm.get("post_prefetch_readers", 4)),
                gpu_batch_size=int(sm.get("post_gpu_batch_size", 8)),
                zarr_format=zarr_format_val,
                voxel_xy=float(voxel_xy) if voxel_xy else None,
                voxel_z=float(voxel_z) if voxel_z else None,
                layer_name_components=sm.get("post_layer_name_components", ["Subfolder", "Position"]),
                pyramid_levels=(int(sm.get("post_pyramid_levels", 0)) or -1)
                if sm.get("post_pyramid_enabled", False)
                else 0,
                enable_sharding=bool(sm.get("post_sharding_enabled", False)),
                shard_z_blocks=int(sm.get("post_shard_z_blocks", 0)) or None,
                source_image_path=(get_param(params, "raw", "") or None),
                overwrite=bool(sm.get("post_overwrite", False)),
            )

    st.divider()

    # ==================== NETWORK COPY & MANIFEST GENERATION ====================
    section("Network Copy & Manifest Generation")

    zarr_folders = _discover_zarr_folders(project_root)

    # Show available zarr directories
    subsection("Available Zarr Directories")
    if not zarr_folders:
        st.caption("No zarr directories found yet.")
    else:
        for zf in zarr_folders:
            count = zf["zarr_count"]
            label = "file" if count == 1 else "files"
            st.markdown(f"- {zf['name']}: {count} zarr {label} - {zf['folder_type']}")

    col_img2, col_mask2 = st.columns(2)
    with col_img2:
        sm.checkbox("Include image zarrs", "post_include_image_zarrs", default=True)
    with col_mask2:
        sm.checkbox("Include mask zarrs", "post_include_mask_zarrs", default=True)

    available_zarrs = [
        zf["name"]
        for zf in zarr_folders
        if (zf["folder_type"] == "image" and sm.get("post_include_image_zarrs"))
        or (zf["folder_type"] == "mask" and sm.get("post_include_mask_zarrs"))
    ]

    def _on_change_zarr_dirs() -> None:
        set_param("post_selected_zarr_dirs", "|".join(st.session_state["post_selected_zarr_dirs"]), save=True)

    default_zarrs = _saved_zarr_dir_selection(get_param(params, "post_selected_zarr_dirs", ""), available_zarrs)
    if "post_selected_zarr_dirs" not in st.session_state:
        st.session_state["post_selected_zarr_dirs"] = default_zarrs
    else:
        # Prune stale options before rendering: ``available_zarrs`` shrinks when
        # an image/mask category is unchecked or a zarr folder is removed, and a
        # session_state value referencing a vanished option raises Streamlit's
        # InvalidOptionValue. Mirrors the TIFF-target pruning pattern.
        _existing_zarr = st.session_state["post_selected_zarr_dirs"]
        if isinstance(_existing_zarr, list):
            _pruned_zarr = [z for z in _existing_zarr if z in available_zarrs]
            if _pruned_zarr != _existing_zarr:
                st.session_state["post_selected_zarr_dirs"] = _pruned_zarr
    st.multiselect(
        "Select zarr directories (leave empty for all in checked categories)",
        options=available_zarrs,
        key="post_selected_zarr_dirs",
        on_change=_on_change_zarr_dirs,
        help="Empty selection means every zarr whose category (image/mask) is checked above.",
    )

    subsection("Artifact Packaging")
    artifact_items = _discover_packaging_artifacts(project_root)

    # Always show artifact type checkboxes so pipeline can be configured before results exist
    artifact_c1, artifact_c2, artifact_c3 = st.columns(3)
    with artifact_c1:
        sm.checkbox("Include FEATURES", "post_include_feature_artifacts", default=True)
    with artifact_c2:
        sm.checkbox("Include CLASSIFICATION", "post_include_classification_artifacts", default=True)
    with artifact_c3:
        sm.checkbox("Include tracking CSVs", "post_include_tracking_artifacts", default=True)

    artifact_c4, artifact_c5 = st.columns(2)
    with artifact_c4:
        # Off by default — performance_reports can have hundreds of files per
        # project, drowning out the items users actually want to package.
        sm.checkbox("Include performance reports", "post_include_performance_report_artifacts", default=False)
    with artifact_c5:
        sm.checkbox("Include configs", "post_include_config_artifacts", default=True)

    enabled_groups = {
        group
        for group, enabled in (
            ("features", sm.get("post_include_feature_artifacts")),
            ("classification", sm.get("post_include_classification_artifacts")),
            ("tracking", sm.get("post_include_tracking_artifacts")),
            ("performance_reports", sm.get("post_include_performance_report_artifacts")),
            ("config", sm.get("post_include_config_artifacts")),
        )
        if enabled
    }

    if artifact_items:
        available_artifact_labels = [
            item["label"] for item in artifact_items if item["artifact_group"] in enabled_groups
        ]

        def _on_change_artifact_items() -> None:
            set_param(
                "post_selected_artifact_items",
                "|".join(st.session_state["post_selected_artifact_items"]),
                save=True,
            )

        saved_art_sel = get_param(params, "post_selected_artifact_items", "")
        if saved_art_sel:
            default_arts = [
                s.strip() for s in str(saved_art_sel).split("|") if s.strip() and s.strip() in available_artifact_labels
            ]
        else:
            default_arts = available_artifact_labels
        if "post_selected_artifact_items" not in st.session_state:
            st.session_state["post_selected_artifact_items"] = default_arts
        else:
            # Prune stale selections from disabled groups to avoid InvalidOptionValue
            st.session_state["post_selected_artifact_items"] = [
                label
                for label in st.session_state["post_selected_artifact_items"]
                if label in available_artifact_labels
            ]
        st.multiselect(
            "Select artifact files (leave empty for all in checked categories)",
            options=available_artifact_labels,
            key="post_selected_artifact_items",
            on_change=_on_change_artifact_items,
            help="Empty selection means every artifact whose category is checked above.",
        )
        # Empty selection = include every artifact whose category is checked.
        selected_artifact_labels = sm.get("post_selected_artifact_items", []) or available_artifact_labels
        selected_artifact_items = [item for item in artifact_items if item["label"] in selected_artifact_labels]
    else:
        st.caption("No artifacts found yet. Checked artifact types will be included when they are produced.")
        selected_artifact_items = []

    # --- Network Destination ---
    subsection("Network Destination")

    sm.text_input(
        "Network Base Path",
        "post_network_base",
        default="",
        help="Network path where packaged outputs will be copied",
    )

    sm.text_input(
        "Manifest Output Path",
        "post_manifest_output",
        default=str(project_root / "manifest_logs" / "manifests"),
        help="Directory where manifest files will be saved",
    )

    sm.checkbox(
        "Overwrite existing files",
        "post_overwrite",
        default=False,
    )

    row_net3, row_net4 = st.columns(2)
    with row_net3:
        sm.number_input(
            "Copy Workers (threads)",
            "post_copy_workers",
            default=8,
            min_value=1,
            max_value=64,
            help="Number of parallel threads for network copy",
        )

    with row_net4:
        sm.selectbox(
            "Manifest Format",
            "post_manifest_format",
            options=["yaml", "csv"],
            default="yaml",
        )

    sm.text_input(
        "Manifest Name (short descriptor)",
        "post_manifest_name",
        default=project_root.name,
        help="Short name for the manifest (e.g., experiment name)",
    )

    sm.selectbox(
        "Manifest Grouping",
        "post_manifest_grouping",
        options=["per_scene", "per_type"],
        default="per_scene",
        help=(
            "per_scene: one manifest per ROI scene with full folder context "
            "(e.g., Raw_Crop_filename_S0). "
            "per_type: one manifest per output type (e.g., zarr_image, artifact_features)"
        ),
    )

    selected_zarr_items: list[PackageItem] = []
    # Empty selection = include every zarr that matches the include checkboxes.
    # Lets users skip the multiselect entirely and still get a sensible default.
    _selected_zarrs = sm.get("post_selected_zarr_dirs", []) or available_zarrs
    _zarr_out_prefix = sm.get("post_output_dir_name", "ZarrOut")
    for zf in zarr_folders:
        if zf["name"] in _selected_zarrs:
            # Skip per-chunk size walk on page render — pyramid OME-Zarr stores
            # have tens of thousands of chunk files. Sizes are recomputed lazily
            # only when generating CSV manifests (the only consumer of size_mb).
            items = scan_zarr_outputs(zf["path"], recursive=True, compute_size=False)
            # Build the project-relative folder path without ZarrOut prefix
            zf_rel = str(zf["name"]).replace("\\", "/")
            if zf_rel.startswith(f"{_zarr_out_prefix}/"):
                zf_rel = zf_rel[len(f"{_zarr_out_prefix}/") :]
            elif zf_rel == _zarr_out_prefix:
                zf_rel = ""
            for item in items:
                item["folder_type"] = zf["folder_type"]
                item["item_type"] = "directory"
                item["manifest_group"] = f"zarr_{zf['folder_type']}"
                item["source_label"] = Path(zf["name"]).name
                # Store full hierarchy path: e.g., preprocessed/Raw_Crop/sample_S0.zarr
                item["hierarchy_path"] = f"{zf_rel}/{item['relative_path']}" if zf_rel else item["relative_path"]
            selected_zarr_items.extend(items)

    _manifest_name = sm.get("post_manifest_name", project_root.name)
    selected_package_items = _apply_dataset_layout(
        selected_zarr_items + selected_artifact_items,
        _manifest_name,
    )

    render_job_panel("network_copy", project_root, label="network copy")
    render_job_panel("manifest_generation", project_root, label="manifest generation")
    render_job_panel("postprocessing", project_root, label="Run All postprocessing")

    btn_c1, btn_c2 = st.columns(2)

    with btn_c1:
        if st.button(
            "Copy to Network",
            key="btn_copy_network",
            width="stretch",
        ):
            busy = _postprocess_busy(project_root)
            if busy is not None:
                st.warning(f"{busy.capitalize()} is already running for this project; finish or stop it first.")
                return
            save_params_csv_simple()
            _run_network_copy(
                project_root=project_root,
                package_items=selected_package_items,
                dataset_name=_manifest_name,
                network_base=sm.get("post_network_base", ""),
                overwrite=bool(sm.get("post_overwrite", False)),
                n_workers=int(sm.get("post_copy_workers", 8)),
            )

    with btn_c2:
        if st.button(
            "Generate Manifest",
            key="btn_gen_manifest",
            width="stretch",
        ) or pressed_by_assistant("btn_gen_manifest"):
            busy = _postprocess_busy(project_root)
            if busy is not None:
                st.warning(f"{busy.capitalize()} is already running for this project; finish or stop it first.")
                return
            save_params_csv_simple()
            _run_manifest_generation(
                project_root=project_root,
                package_items=selected_package_items,
                manifest_output=sm.get("post_manifest_output", str(project_root / "manifest_logs" / "manifests")),
                manifest_format=sm.get("post_manifest_format", "yaml"),
                manifest_name=_manifest_name,
                network_base=sm.get("post_network_base", ""),
                manifest_grouping=sm.get("post_manifest_grouping", "per_scene"),
                params=params,
            )

    st.divider()
    run_all_bar = run_bar(
        "btn_run_all_postproc",
        run_label="Run All Postprocessing",
        save_key="save_params_postproc",
        save_label="Save Parameters",
    )
    if run_all_bar.save:
        save_params_csv_simple()
        st.success("Parameters saved to processing_parameters.csv")

    if run_all_bar.run:
        busy = _postprocess_busy(project_root)
        if busy is not None:
            st.warning(f"{busy.capitalize()} is already running for this project; finish or stop it first.")
            st.stop()
        save_params_csv_simple()
        # Step 1: OME-Zarr conversion — abort early if channel selection invalid
        if available_channels and not selected_channel_indices:
            st.error("Select at least one channel before starting conversion.")
            st.stop()
        _conversion_plan = _prepare_zarr_conversion(
            project_root=project_root,
            all_targets=tiff_targets,
            selected_targets=_resolve_tiff_targets(tiff_targets, sm.get("post_selected_tiff_targets", [])),
            output_dir_name=sm.get("post_output_dir_name", "ZarrOut"),
            chunk_mode=chunk_mode,
            xy_chunk=int(sm.get("post_xy_chunk", 1024)),
            z_chunk=int(sm.get("post_z_chunk", 8)),
            use_full_xy_chunk=bool(sm.get("post_full_xy_chunk", False)),
            use_full_z_chunk=bool(sm.get("post_full_z_chunk", False)),
            channels=(
                "all"
                if not available_channels or len(selected_channel_indices) == len(available_channels)
                else ",".join(str(idx) for idx in selected_channel_indices)
            ),
            channel_name_map={int(opt["index"]): str(opt["name"]) for opt in available_channels},
            clevel=int(sm.get("post_clevel", 1)),
            compression_backend=compression_backend,
            nvcomp_devices=nvcomp_devices,
            threads=int(sm.get("post_threads", 16)),
            workers=int(sm.get("post_workers", 4)),
            prefetch_readers=int(sm.get("post_prefetch_readers", 4)),
            gpu_batch_size=int(sm.get("post_gpu_batch_size", 8)),
            zarr_format=zarr_format_val,
            voxel_xy=float(voxel_xy) if voxel_xy else None,
            voxel_z=float(voxel_z) if voxel_z else None,
            layer_name_components=sm.get("post_layer_name_components", ["Subfolder", "Position"]),
            # Same pyramid/sharding settings as the standalone Convert button:
            # Run All used to drop them and silently convert without either.
            pyramid_levels=(int(sm.get("post_pyramid_levels", 0)) or -1)
            if sm.get("post_pyramid_enabled", False)
            else 0,
            enable_sharding=bool(sm.get("post_sharding_enabled", False)),
            shard_z_blocks=int(sm.get("post_shard_z_blocks", 0)) or None,
            source_image_path=(get_param(params, "raw", "") or None),
            overwrite=bool(sm.get("post_overwrite", False)),
        )
        # Step 2: Network copy (only when a network base is set)
        _network_base = sm.get("post_network_base", "")
        _copy_plan = (
            _prepare_network_copy(
                project_root=project_root,
                package_items=selected_package_items,
                dataset_name=_manifest_name,
                network_base=_network_base,
                overwrite=bool(sm.get("post_overwrite", False)),
                n_workers=int(sm.get("post_copy_workers", 8)),
            )
            if _network_base
            else None
        )
        # Step 3: Manifest generation
        _manifest_plan = _prepare_manifest_generation(
            project_root=project_root,
            package_items=selected_package_items,
            manifest_output=sm.get("post_manifest_output", str(project_root / "manifest_logs" / "manifests")),
            manifest_format=sm.get("post_manifest_format", "yaml"),
            manifest_name=_manifest_name,
            network_base=sm.get("post_network_base", ""),
            manifest_grouping=sm.get("post_manifest_grouping", "per_scene"),
            params=params,
        )
        # One job for the whole sequence: a lost browser session between
        # steps must not drop the later ones, and the stage is only marked
        # complete when every step ran clean.
        _plans = [p for p in (_conversion_plan, _copy_plan, _manifest_plan) if p is not None]
        if _plans:
            _run_postprocess_sequence(project_root, _plans)


# =============================================================================
# ACTION: OME-Zarr Conversion
# =============================================================================


@dataclass
class StepPlan:
    """A postprocessing step, preflighted on the page thread, ready to run as a job.

    ``target(job)`` runs on the job thread (no Streamlit calls) and returns a
    result dict with an ``ok`` flag; ``on_complete(result)`` applies page-side
    side effects once; ``render_summary(result, status)`` draws the outcome.
    Standalone buttons run one plan; **Run All** runs several in one job so a
    lost browser session between steps cannot drop the later ones.
    """

    stage: str
    label: str
    target: Callable[[JobState], dict]
    render_summary: Callable[[dict, str], None]
    on_complete: Callable[[dict], None] | None = None


_POSTPROCESS_STAGES = (
    ("zarr_conversion", "OME-Zarr conversion"),
    ("network_copy", "network copy"),
    ("manifest_generation", "manifest generation"),
    ("postprocessing", "Run All postprocessing"),
)


def _postprocess_busy(project_root: Path) -> str | None:
    """Label of the postprocessing job already running for this project, if any."""
    for stage, label in _POSTPROCESS_STAGES:
        if active_job(stage, project_root) is not None:
            return label
    return None


def _run_step(project_root: Path, plan: StepPlan) -> None:
    """Run one preflighted step as its own background job and block on it."""

    def _on_complete(job: JobState) -> None:
        if plan.on_complete is not None:
            plan.on_complete(job.result)

    def _render_summary(job: JobState) -> None:
        plan.render_summary(job.result, job.status)

    start_or_attach(
        plan.stage,
        project_root,
        plan.target,
        on_complete=_on_complete if plan.on_complete is not None else None,
        render_summary=_render_summary,
        label=plan.label,
    )


def _run_postprocess_sequence(project_root: Path, plans: list[StepPlan]) -> None:
    """Run several steps in ONE background job, stopping at the first failure."""

    def _sequence_worker(job: JobState) -> dict:
        results: dict = {"steps": [], "stopped": False, "ok": True}
        for plan in plans:
            if job.stop_requested:
                results["stopped"] = True
                break
            job.log("info", f"--- {plan.label} ---")
            r = plan.target(job)
            results[plan.stage] = r
            results["steps"].append(plan.stage)
            if r.get("stopped"):
                results["stopped"] = True
                break
            if not r.get("ok", False):
                results["ok"] = False
                job.log("error", f"{plan.label} did not complete cleanly; later steps were not run")
                break
        return results

    def _on_complete(job: JobState) -> None:
        r = job.result
        for plan in plans:
            if plan.on_complete is not None and plan.stage in r:
                plan.on_complete(r[plan.stage])
        if job.status == "completed" and r.get("ok") and len(r.get("steps", [])) == len(plans):
            add_completed_stage("postprocessing")

    def _render_summary(job: JobState) -> None:
        r = job.result
        for plan in plans:
            if plan.stage in r:
                st.markdown(f"**{plan.label.capitalize()}**")
                plan.render_summary(r[plan.stage], "stopped" if r[plan.stage].get("stopped") else "completed")
            else:
                st.caption(f"{plan.label.capitalize()}: not run")
        if job.status == "completed" and r.get("ok") and len(r.get("steps", [])) == len(plans):
            st.success("All postprocessing complete!")
        elif job.status == "stopped" or r.get("stopped"):
            st.warning("Postprocessing stopped by request")
        else:
            st.error("Postprocessing finished with failures; see the steps above")

    start_or_attach(
        "postprocessing",
        project_root,
        _sequence_worker,
        on_complete=_on_complete,
        render_summary=_render_summary,
        label="Run All postprocessing",
    )


def _prepare_zarr_conversion(
    *,
    project_root: Path,
    all_targets: list[TiffTarget],
    selected_targets: list[TiffTarget],
    output_dir_name: str,
    chunk_mode: str,
    xy_chunk: int,
    z_chunk: int,
    use_full_xy_chunk: bool,
    use_full_z_chunk: bool,
    channels: str,
    channel_name_map: dict[int, str],
    clevel: int,
    compression_backend: str,
    nvcomp_devices: str,
    threads: int,
    workers: int,
    prefetch_readers: int,
    gpu_batch_size: int = 8,
    zarr_format: int,
    voxel_xy: float | None,
    voxel_z: float | None,
    layer_name_components: list[str] | None = None,
    pyramid_levels: int = 0,
    enable_sharding: bool = False,
    shard_z_blocks: int | None = None,
    source_image_path: str | None = None,
    overwrite: bool = False,
) -> StepPlan | None:
    """Preflight the OME-Zarr conversion and return its job plan (None = nothing to do)."""
    from bfs2.postprocessing.omezarr_converter import convert_folder

    if layer_name_components is None:
        layer_name_components = ["Subfolder", "Position"]

    if not selected_targets:
        st.warning("No folders or subfolders selected for conversion.")
        return None

    output_base = project_root / output_dir_name
    effective_xy_chunk = _FULL_EXTENT_SENTINEL if use_full_xy_chunk else xy_chunk
    effective_z_chunk = _FULL_EXTENT_SENTINEL if use_full_z_chunk else z_chunk
    direct_child_targets: dict[str, list[TiffTarget]] = {}
    for target in all_targets:
        if target.get("mode") == "all":
            continue
        if len(Path(target["target_rel_path"]).parts) == 1:
            direct_child_targets.setdefault(target["folder_name"], []).append(target)

    expanded_targets: list[TiffTarget] = []
    for target in selected_targets:
        if target.get("mode") == "all":
            expanded_targets.extend(direct_child_targets.get(target["folder_name"], [target]))
        else:
            expanded_targets.append(target)

    normalized_targets: list[TiffTarget] = []
    seen_target_paths: set[tuple[str, str]] = set()
    for target in expanded_targets:
        key = (target["folder_name"], target["target_rel_path"])
        if key in seen_target_paths:
            continue
        seen_target_paths.add(key)
        normalized_targets.append(target)

    # Drop descendants when an ancestor branch is already selected.
    filtered_targets: list[TiffTarget] = []
    for target in sorted(normalized_targets, key=lambda item: (item["folder_name"], item["target_rel_path"])):
        rel_path = Path(target["target_rel_path"])
        skip = False
        for existing in filtered_targets:
            if existing["folder_name"] != target["folder_name"]:
                continue
            existing_rel = Path(existing["target_rel_path"])
            if existing_rel != Path(".") and existing_rel in rel_path.parents:
                skip = True
                break
        if not skip:
            filtered_targets.append(target)

    total = len(filtered_targets)
    # Read here, on the script thread: the worker cannot reach the session's parameters.
    provenance = run_provenance(dict(get_params()))

    def _conversion_worker(job: JobState) -> dict:
        """The folder loop, on the background thread. No Streamlit calls in here.

        Process folders sequentially so each gets full GPU + SSD bandwidth.
        Parallel folder conversion causes PCIe contention and thread starvation
        (each store gets 2 threads instead of 16, dropping from GB/s to ~100 MB/s).
        Sequential is faster because each OME-Zarr writes timepoints in order,
        enabling optimal prefetch and sequential SSD writes.
        """
        folders: list[dict] = []
        failed_folders: list[str] = []
        stopped = False
        # Progress is folders x 100 so the per-position progress inside a
        # folder still moves the bar.
        job.update(total=total * 100, completed=0, current="Starting conversion...")

        for idx, target in enumerate(filtered_targets, start=1):
            if job.stop_requested:
                stopped = True
                break
            folder_name = target["label"]
            input_dir = Path(target["target_path"])
            folder_output = output_base / target["output_rel_dir"]
            job.update(completed=(idx - 1) * 100, current=f"[{idx}/{total}] Converting {folder_name}...")

            def _progress_cb(current: int, total_positions: int, msg: str, _idx=idx, _folder_name=folder_name):
                position_pct = current / max(total_positions, 1)
                job.update(
                    completed=int(((_idx - 1) + position_pct) * 100),
                    current=f"[{_idx}/{total}] {_folder_name}: {msg}",
                )

            # Build layer name prefix from selected components
            prefix_parts: list[str] = []
            if "Folder" in layer_name_components:
                prefix_parts.append(target["folder_name"])
            if "Subfolder" in layer_name_components:
                prefix_parts.append(input_dir.name)
            built_prefix = "_".join(prefix_parts) if prefix_parts else ""
            include_position = "Position" in layer_name_components

            # Infer pipeline step names from the selected folder hierarchy
            # so the BFS provenance block in zarr.json records what was
            # applied (e.g. "BROffsetCorrection", "Denoising", "Cropping").
            pipeline_steps: list[str] = []
            folder_name_val = target.get("folder_name")
            if folder_name_val:
                pipeline_steps.append(str(folder_name_val))
            if input_dir.name and input_dir.name not in pipeline_steps:
                pipeline_steps.append(input_dir.name)

            folder_state = "complete"
            detail = ""
            try:
                result = convert_folder(
                    input_dir=str(input_dir),
                    output_dir=str(folder_output),
                    channels=channels,
                    channel_name_map=channel_name_map,
                    chunk_mode=chunk_mode,
                    xy_chunk=effective_xy_chunk,
                    z_chunk=effective_z_chunk,
                    clevel=clevel,
                    compression_backend=compression_backend,
                    nvcomp_devices=nvcomp_devices,
                    threads=threads,
                    workers=workers,
                    prefetch_readers=prefetch_readers,
                    gpu_batch_size=gpu_batch_size,
                    zarr_format=zarr_format,
                    voxel_xy_um=voxel_xy,
                    voxel_z_um=voxel_z,
                    layer_name_prefix=built_prefix,
                    include_position_in_prefix=include_position,
                    overwrite=overwrite,
                    progress_callback=_progress_cb,
                    output_callback=lambda msg: job.log("info", msg),
                    pyramid_levels=pyramid_levels,
                    is_mask=target.get("folder_type") == "mask",
                    enable_sharding=enable_sharding,
                    shard_z_blocks=shard_z_blocks,
                    source_image_path=source_image_path,
                    pipeline_steps=pipeline_steps,
                    run_provenance=provenance,
                )
                n_converted = result.get("success", result.get("total", 0))
                # convert_folder reports per-position/per-file failures in its
                # summary rather than raising, so reading only "success" showed a
                # green "N files converted" for a folder that partly failed.
                if result.get("status") == "failed":
                    failed_folders.append(folder_name)
                    n_failed = result.get("failed", 0)
                    folder_state = "error"
                    detail = f"FAILED ({n_failed} failed, {n_converted} converted)"
                    job.log("error", f"{folder_name}: {n_failed} item(s) failed to convert")
                else:
                    folder_state = "complete"
                    detail = f"{n_converted} files converted"
                    job.log("info", f"{folder_name}: {detail}")
            except Exception as e:  # noqa: BLE001 - one folder's failure must not sink the batch
                failed_folders.append(folder_name)
                logger.exception(f"Conversion failed for {folder_name}")
                folder_state = "error"
                detail = f"FAILED: {e}"
                job.log("error", f"Error converting {folder_name}: {e}")
            folders.append({"label": folder_name, "state": folder_state, "detail": detail})
            job.update(completed=idx * 100, current=f"Completed {idx}/{total} folders")

        if not stopped:
            job.update(current="Conversion complete!")
        return {
            "ok": not failed_folders and not stopped,
            "folders": folders,
            "failed_folders": failed_folders,
            "total": total,
            "stopped": stopped,
        }

    return StepPlan(
        stage="zarr_conversion",
        label="OME-Zarr conversion",
        target=_conversion_worker,
        render_summary=_render_zarr_conversion_result,
        on_complete=_zarr_conversion_on_complete,
    )


def _run_zarr_conversion(**kwargs: Any) -> None:
    """Run OME-Zarr conversion for selected TIFF folders as a background job."""
    plan = _prepare_zarr_conversion(**kwargs)
    if plan is not None:
        _run_step(kwargs["project_root"], plan)


def _zarr_conversion_on_complete(result: dict) -> None:
    # New zarrs were just written — invalidate cached discovery so the next
    # render lists them.
    _discover_zarr_folders.clear()
    _discover_packaging_artifacts.clear()


def _render_zarr_conversion_result(r: dict, status: str) -> None:
    total = r.get("total", 0)
    failed_folders = r.get("failed_folders", [])
    for folder in r.get("folders", []):
        if folder["state"] == "error":
            st.error(f"{folder['label']}: {folder['detail']}")
        else:
            st.caption(f"{folder['label']}: {folder['detail']}")
    if status == "stopped" or r.get("stopped"):
        st.warning(f"OME-Zarr conversion stopped by request after {len(r.get('folders', []))} of {total} folder(s)")
        return
    if status == "failed":
        st.error(
            f"OME-Zarr conversion failed after {len(r.get('folders', []))} of {total} folder(s); see the error above"
        )
        return
    if failed_folders:
        st.error(
            f"OME-Zarr conversion finished with failures in {len(failed_folders)} of {total} folder(s): "
            f"{', '.join(failed_folders)}"
        )
    else:
        st.success(f"OME-Zarr conversion finished for {total} folder(s)")


# =============================================================================
# ACTION: Network Copy
# =============================================================================


def _prepare_network_copy(
    *,
    project_root: Path,
    package_items: list[PackageItem],
    dataset_name: str,
    network_base: str,
    overwrite: bool,
    n_workers: int,
) -> StepPlan | None:
    """Preflight the network copy and return its job plan (None = nothing to do)."""
    from bfs2.postprocessing.manifest_generator import copy_to_network

    if not network_base:
        st.warning("Please enter a Network Base Path.")
        return None

    if not package_items:
        st.warning("No zarr directories or artifact files selected for copying.")
        return None

    params_item = _build_processing_params_item(project_root)
    effective_items = list(package_items)
    if params_item and all(Path(item["path"]) != Path(params_item["path"]) for item in effective_items):
        effective_items.extend(_apply_dataset_layout([params_item], dataset_name))

    def _copy_worker(job: JobState) -> dict:
        """On the background thread: no Streamlit calls in here."""

        def _progress(current: int, total: int, msg: str) -> None:
            job.update(completed=current, total=max(total, 1), current=f"[{current}/{total}] {msg}")

        job.update(total=max(len(effective_items), 1), completed=0, current="Copying to network...")
        try:
            # Use project_root as source since items have full paths
            result = copy_to_network(
                source_dir=str(project_root),
                network_path=network_base,
                zarr_items=effective_items,
                overwrite=overwrite,
                n_workers=n_workers,
                progress_callback=_progress,
                output_callback=lambda msg: job.log("info", msg),
            )
        except Exception as e:  # noqa: BLE001 - reported in the summary, the job itself completes
            logger.exception("Network copy failed")
            job.log("error", f"Network copy error: {e}")
            return {"ok": False, "error": str(e), "success": 0, "failed": 0, "total_mb": 0.0}
        # copy_to_network reports an unreachable share or an empty match as a
        # status, not as an exception, and neither dict carries the counts.
        status = result.get("status", "completed")
        if status != "completed":
            error = result.get("error") or (
                "no files matched the selected package items"
                if status == "no_files"
                else f"copy ended with status {status!r}"
            )
            job.log("error", f"Network copy did not run: {error}")
            return {"ok": False, "error": error, "success": 0, "failed": 0, "total_mb": 0.0}
        success = result.get("success", 0)
        failed = result.get("failed", 0)
        return {
            "ok": failed == 0,
            "error": None,
            "success": success,
            "failed": failed,
            "total_mb": float(result.get("total_mb", 0)),
        }

    return StepPlan(
        stage="network_copy",
        label="network copy",
        target=_copy_worker,
        render_summary=_render_network_copy_result,
    )


def _run_network_copy(**kwargs: Any) -> None:
    """Copy selected zarr directories and artifact files to the network location."""
    plan = _prepare_network_copy(**kwargs)
    if plan is not None:
        _run_step(kwargs["project_root"], plan)


def _render_network_copy_result(r: dict, status: str) -> None:
    if r.get("error"):
        st.error(f"Network copy error: {r['error']}")
    elif r.get("failed", 0) == 0:
        st.success(f"Network copy complete: {r.get('success', 0)} package items ({r.get('total_mb', 0):.1f} MB)")
    else:
        st.error(f"Network copy: {r.get('success', 0)} succeeded, {r.get('failed', 0)} failed")


# =============================================================================
# ACTION: Manifest Generation
# =============================================================================


def _prepare_manifest_generation(
    *,
    project_root: Path,
    package_items: list[PackageItem],
    manifest_output: str,
    manifest_format: str,
    manifest_name: str,
    network_base: str,
    manifest_grouping: str = "per_scene",
    params: dict[str, str],
) -> StepPlan | None:
    """Preflight manifest generation and return its job plan (None = nothing to do)."""
    from bfs2.postprocessing.manifest_generator import generate_manifest

    if not package_items:
        st.warning("No zarr directories or artifact files selected for manifest generation.")
        return None

    output_path = Path(manifest_output)
    output_path.mkdir(parents=True, exist_ok=True)

    # Build conversion parameters for manifest
    conversion_params = {
        "chunk_mode": str(get_param(params, "post_chunk_mode", "auto")),
        "xy_chunk": int(get_param(params, "post_xy_chunk", 1024)),
        "z_chunk": int(get_param(params, "post_z_chunk", 8)),
        "full_xy_chunk": _param_as_bool(params, "post_full_xy_chunk", False),
        "full_z_chunk": _param_as_bool(params, "post_full_z_chunk", False),
        "clevel": int(get_param(params, "post_clevel", 1)),
        "compression_backend": str(get_param(params, "post_compression_backend", "blosc")),
        "nvcomp_devices": str(get_param(params, "post_nvcomp_devices", "0,1")),
        "workers": int(get_param(params, "post_workers", 4)),
        "threads": int(get_param(params, "post_threads", 8)),
        "prefetch_readers": int(get_param(params, "post_prefetch_readers", 4)),
    }

    # Build pixel metadata
    voxel_xy = get_param(params, "voxel_xy_um", None)
    voxel_z = get_param(params, "voxel_z_um", None)
    pixel_metadata = {}
    if voxel_xy:
        pixel_metadata["voxel_xy_um"] = float(voxel_xy)
    if voxel_z:
        pixel_metadata["voxel_z_um"] = float(voxel_z)

    # Find processing_parameters.csv path
    params_path = _find_latest_processing_params_file(project_root)
    params_file = str(params_path) if params_path else None
    params_item = _build_processing_params_item(project_root)
    laid_out_params = _apply_dataset_layout([params_item], manifest_name) if params_item else []
    if laid_out_params and network_base:
        manifest_params_file = to_posix_path(join_paths(network_base, laid_out_params[0]["relative_path"]))
    else:
        manifest_params_file = params_file

    groups = _group_package_items_for_manifests(package_items, grouping=manifest_grouping)

    def _manifest_worker(job: JobState) -> dict:
        """On the background thread: no Streamlit calls in here."""
        generated: list[str] = []
        copied: list[str] = []
        copy_error: str | None = None
        job.update(total=max(len(groups), 1), completed=0, current="Generating manifests...")
        try:
            for i, (group_name, items) in enumerate(groups.items(), start=1):
                if not items:
                    continue
                readable_group = group_name.replace("zarr_", "").replace("artifact_", "")
                name = f"{manifest_name}_{readable_group}" if readable_group else manifest_name
                ext = ".yaml" if manifest_format == "yaml" else ".csv"
                out_file = output_path / f"{name}{ext}"
                result_path = generate_manifest(
                    zarr_items=items,
                    output_path=out_file,
                    format=manifest_format,
                    network_base_path=network_base if network_base else None,
                    manifest_name=name,
                    parameters=conversion_params,
                    pixel_metadata=pixel_metadata if pixel_metadata else None,
                    processing_params_file=manifest_params_file,
                    add_timestamp=True,
                )
                generated.append(str(result_path))
                job.log("info", f"Manifest generated: {result_path}")
                job.update(completed=i, current=f"Generated {name}{ext}")

            # Copy manifests to network base path if provided
            if generated and network_base:
                import shutil

                net_manifest_dir = Path(network_base) / "manifests"
                try:
                    net_manifest_dir.mkdir(parents=True, exist_ok=True)
                    for manifest_file in generated:
                        dest = net_manifest_dir / Path(manifest_file).name
                        shutil.copy2(manifest_file, str(dest))
                        copied.append(str(dest))
                        job.log("info", f"Copied manifest to network: {dest}")
                except Exception as err:  # noqa: BLE001 - the network copy of manifests is best-effort
                    logger.warning("Failed to copy manifests to network: %s", err)
                    copy_error = str(err)
        except Exception as e:  # noqa: BLE001 - reported in the summary, the job itself completes
            logger.exception("Manifest generation failed")
            job.log("error", f"Manifest generation error: {e}")
            return {"ok": False, "error": str(e), "generated": generated, "copied": copied, "copy_error": copy_error}
        return {
            "ok": bool(generated),
            "error": None,
            "generated": generated,
            "copied": copied,
            "copy_error": copy_error,
            "format": manifest_format,
        }

    return StepPlan(
        stage="manifest_generation",
        label="manifest generation",
        target=_manifest_worker,
        render_summary=_render_manifest_generation_result,
    )


def _run_manifest_generation(**kwargs: Any) -> None:
    """Generate manifest files for selected zarr directories and artifact files."""
    plan = _prepare_manifest_generation(**kwargs)
    if plan is not None:
        _run_step(kwargs["project_root"], plan)


def _render_manifest_generation_result(r: dict, status: str) -> None:
    if r.get("error"):
        st.error(f"Manifest generation error: {r['error']}")
        return
    generated = r.get("generated", [])
    for path_str in generated:
        st.success(f"Manifest generated: {path_str}")
        path = Path(path_str)
        if path.exists():
            with st.expander(f"Preview: {path.name}"):
                st.code(path.read_text(encoding="utf-8"), language="yaml" if r.get("format") == "yaml" else None)
    for dest in r.get("copied", []):
        st.info(f"Copied manifest to network: {dest}")
    if r.get("copy_error"):
        st.warning(f"Could not copy manifests to network: {r['copy_error']}")
    if not generated:
        st.warning("No zarr items matched for manifest generation.")
