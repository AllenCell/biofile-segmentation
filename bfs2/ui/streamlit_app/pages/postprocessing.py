"""
Postprocessing Page for BFS2 Streamlit UI.

Handles OME-Zarr conversion, network copy, and manifest generation.
Wires UI controls to the real backend in bfs2.postprocessing.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

import streamlit as st

from bfs2.postprocessing.manifest_generator import scan_zarr_outputs
from bfs2.utils.path_utils import join_paths, to_posix_path

from ..params import get_param, get_params, save_params_csv_simple, set_param
from ..state import add_completed_stage, get_state

logger = logging.getLogger(__name__)

# Sentinel for "use full dimension extent" in chunk size calculations
_FULL_EXTENT_SENTINEL = 2_147_483_647

# Folder name keywords that indicate mask/label data
_MASK_KEYWORDS = {"mask", "track", "segment", "label", "tracked", "segmented"}
# Folder name keywords that indicate image data
_IMAGE_KEYWORDS = {"raw", "denoise", "corrected", "offset", "stitched"}
_ARTIFACT_GROUP_LABELS = {
    "features": "Features",
    "classification": "Classification",
    "tracking": "Tracking CSV",
    "config": "Processing Parameters",
}
_MANIFEST_SUFFIX_RE = (
    r"([_-](?:"
    r"features|feature|classification|classifier_predictions|predictions|"
    r"tracking|tracked\d*|track\d*|segment(?:ation)?|cp(?:_masks?)?|masks?|labels?|metrics?|"
    r"csv|parquet"
    r"))+$"
)
_SCENE_PATTERNS = (
    re.compile(r"(Position_S\d+)", re.IGNORECASE),
    re.compile(r"(Scene[_-]?\d+)", re.IGNORECASE),
    re.compile(r"(?<![A-Za-z0-9])(S\d+)(?=[_.-]|$)", re.IGNORECASE),
    re.compile(r"(?<![A-Za-z0-9])(P\d+)(?=[_.-]|$)", re.IGNORECASE),
)


def _param_as_bool(params: list[dict[str, Any]], key: str, default: bool = False) -> bool:
    """Parse boolean-ish parameter values stored in the session CSV."""
    value = get_param(params, key, default)
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


# =============================================================================
# HELPER: Discover TIFF folders
# =============================================================================


def _discover_tiff_folders(project_root: Path) -> list[dict[str, Any]]:
    """Scan project_root for subdirectories containing TIFF files.

    Returns list of dicts with keys: name, path, file_count, folder_type.
    """
    folders: list[dict[str, Any]] = []
    if not project_root.is_dir():
        return folders

    for child in sorted(project_root.iterdir()):
        if not child.is_dir():
            continue
        # Skip hidden dirs, output dirs, config dirs
        if child.name.startswith((".", "_")) or child.name in (
            "ZarrOut",
            "configs",
            "manifest_logs",
            "FEATURES",
            "__pycache__",
        ):
            continue

        # Count TIFF files (including in position subfolders)
        tif_count = sum(1 for f in child.rglob("*") if f.is_file() and f.suffix.lower() in (".tif", ".tiff"))
        if tif_count == 0:
            continue

        # Classify as image or mask
        name_lower = child.name.lower()
        if any(kw in name_lower for kw in _MASK_KEYWORDS):
            folder_type = "mask"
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


def _discover_tiff_targets(tiff_folders: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Expand top-level TIFF folders into recursive selectable conversion targets."""
    targets: list[dict[str, Any]] = []

    for folder in tiff_folders:
        folder_path = Path(folder["path"])
        dir_infos: list[dict[str, Any]] = []

        _skip_folders = {"sensorqc", "preprocesscrops", "roi_viz", "qc", "thumbnails", "preview", "__pycache__"}
        for dir_path in [folder_path, *sorted(p for p in folder_path.rglob("*") if p.is_dir())]:
            rel_path = dir_path.relative_to(folder_path)
            if any(part.startswith(".") or part.lower() in _skip_folders for part in rel_path.parts):
                continue
            direct_tif_count = sum(
                1 for f in dir_path.glob("*") if f.is_file() and f.suffix.lower() in (".tif", ".tiff")
            )
            descendant_tif_count = sum(
                1 for f in dir_path.rglob("*") if f.is_file() and f.suffix.lower() in (".tif", ".tiff")
            )
            if descendant_tif_count == 0:
                continue

            child_dirs_with_tifs = []
            for child in sorted(dir_path.iterdir()):
                if not child.is_dir():
                    continue
                child_tif_count = sum(
                    1 for f in child.rglob("*") if f.is_file() and f.suffix.lower() in (".tif", ".tiff")
                )
                if child_tif_count > 0:
                    child_dirs_with_tifs.append(child)

            dir_infos.append(
                {
                    "dir_path": dir_path,
                    "rel_path": "." if rel_path == Path(".") else str(rel_path),
                    "direct_tif_count": direct_tif_count,
                    "descendant_tif_count": descendant_tif_count,
                    "has_child_tiff_dirs": bool(child_dirs_with_tifs),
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


def _discover_channel_indices(
    params: list[dict[str, Any]],
    tiff_targets: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Scan selected TIFF targets for channel ids and map them to friendly names."""
    chan_re = re.compile(r"_C(\d+)(?=[_.]|$)")

    found: set[int] = set()
    for target in tiff_targets:
        target_path = Path(target["target_path"])
        for f in target_path.rglob("*"):
            if not f.is_file() or f.suffix.lower() not in (".tif", ".tiff"):
                continue
            match = chan_re.search(f.name)
            if match:
                found.add(int(match.group(1)))

    if not found:
        channel_count = int(get_param(params, "channel_count", 0) or 0)
        found = set(range(max(channel_count, 0)))

    options: list[dict[str, Any]] = []
    used_labels: set[str] = set()
    for idx in sorted(found):
        name = str(get_param(params, f"ch{idx}_name", f"Channel {idx}") or f"Channel {idx}").strip()
        display = name or f"Channel {idx}"
        if not display or display in used_labels or display == f"Channel {idx}":
            display = f"{name or f'Channel {idx}'} (C{idx})"
        used_labels.add(display)
        options.append({"index": idx, "name": name or f"Channel {idx}", "display": display})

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


def _build_processing_params_item(project_root: Path) -> dict[str, Any] | None:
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


def _canonical_manifest_group_name(item: dict[str, Any]) -> str:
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


def _group_package_items_for_manifests(package_items: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Group selected package items into per-FOV manifest bundles."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for item in package_items:
        group_name = str(item.get("scene_name") or _canonical_manifest_group_name(item))
        groups.setdefault(group_name, []).append(item)
    return groups


def _sanitize_path_component(value: str) -> str:
    """Normalize free-form labels into safe path components."""
    cleaned = re.sub(r"[<>:\"/\\\\|?*]+", "_", str(value).strip())
    cleaned = re.sub(r"\s+", "_", cleaned)
    cleaned = cleaned.strip("._-")
    return cleaned or "dataset"


def _extract_scene_name(item: dict[str, Any]) -> str:
    """Infer a stable scene/FOV identifier from an item path or name."""
    candidates = [
        str(item.get("scene_name") or ""),
        str(item.get("relative_path") or ""),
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


def _source_label_for_item(item: dict[str, Any]) -> str:
    """Choose a compact label for the modality/source bucket."""
    source = item.get("source_label") or item.get("artifact_group") or item.get("folder_type") or "output"
    source_path = Path(str(source))
    return _sanitize_path_component(source_path.name or str(source))


def _apply_dataset_layout(package_items: list[dict[str, Any]], dataset_name: str) -> list[dict[str, Any]]:
    """Rewrite relative paths so copied/package data lands under one dataset root."""
    dataset_root = _sanitize_path_component(dataset_name)
    laid_out: list[dict[str, Any]] = []
    for item in package_items:
        updated = dict(item)
        item_path = Path(str(item.get("path", "")))
        basename = item_path.name or f"{updated.get('name', 'item')}"
        item_type = updated.get("item_type", "directory")

        if updated.get("artifact_group") == "config":
            rel_path = Path(dataset_root) / "configs" / basename
            updated["scene_name"] = "configs"
            updated["manifest_location_name"] = "processing_parameters"
        else:
            scene_name = _extract_scene_name(updated)
            source_label = _source_label_for_item(updated)
            rel_path = Path(dataset_root) / scene_name / source_label / basename
            location_label = f"{source_label}/{updated.get('name', basename)}"
            if item_type == "file":
                location_label = f"{source_label}/{basename}"
            updated["scene_name"] = scene_name
            updated["manifest_location_name"] = location_label

        updated["relative_path"] = str(rel_path)
        laid_out.append(updated)
    return laid_out


# =============================================================================
# HELPER: Discover Zarr directories
# =============================================================================


def _discover_zarr_folders(project_root: Path) -> list[dict[str, Any]]:
    """Scan project_root for directories containing .zarr files.

    Groups by parent directory (e.g., "FixedOffsetCorrected", "Raw"),
    not by individual .zarr file. Returns one entry per directory with
    a count of zarr files inside it.
    """
    from collections import defaultdict

    if not project_root.is_dir():
        return []

    # Group zarr files by their immediate parent directory
    dir_zarrs: dict[str, list[Path]] = defaultdict(list)
    for zarr_path in sorted(project_root.rglob("*.zarr")):
        if not zarr_path.is_dir():
            continue
        # The parent directory is the grouping key (e.g., ZarrOut/Raw)
        parent = zarr_path.parent
        dir_zarrs[str(parent)].append(zarr_path)

    folders: list[dict[str, Any]] = []
    for parent_str, zarr_paths in sorted(dir_zarrs.items()):
        parent = Path(parent_str)
        # Use relative path from project_root for display name
        try:
            rel_parent = str(parent.relative_to(project_root))
        except ValueError:
            rel_parent = parent.name

        # Classify based on directory name
        name_lower = rel_parent.lower()
        if any(kw in name_lower for kw in _MASK_KEYWORDS):
            folder_type = "mask"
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


def _discover_packaging_artifacts(project_root: Path) -> list[dict[str, Any]]:
    """Discover non-zarr outputs that should be packageable in postprocessing."""
    artifacts: list[dict[str, Any]] = []
    seen_paths: set[Path] = set()

    def add_file(file_path: Path, group: str) -> None:
        if not file_path.is_file() or file_path in seen_paths:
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
        if not root.exists():
            continue
        for file_path in sorted(root.rglob("*")):
            if file_path.is_file():
                add_file(file_path, group)

    for file_path in sorted(project_root.rglob("*.csv")):
        lower_parts = {part.lower() for part in file_path.parts}
        if "track" in lower_parts or any("track" in part for part in lower_parts):
            add_file(file_path, "tracking")

    return artifacts


# =============================================================================
# MAIN RENDER
# =============================================================================


def render_postprocessing_page():
    """Render the Postprocessing page."""
    params = get_params()
    project_root = Path(get_state("project_root", ""))

    if not project_root or not project_root.is_dir():
        st.warning("Please set a project root in Load Data first.")
        return

    # ==================== OME-ZARR CONVERSION ====================
    st.header("OME-Zarr Conversion")

    tiff_folders = _discover_tiff_folders(project_root)

    if not tiff_folders:
        st.info("No TIFF folders found in project root.")
    else:
        # Show available folders
        st.markdown("**Available TIFF Folders:**")
        for f in tiff_folders:
            st.markdown(f"- {f['name']} ({f['file_count']} files) - {f['folder_type']}")

        # Filter checkboxes
        col_img, col_mask = st.columns(2)
        with col_img:
            include_images = st.checkbox(
                "Include image folders",
                value=_param_as_bool(params, "post_include_image_folders", True),
                key="post_include_image_folders",
            )
            set_param("post_include_image_folders", str(include_images).lower(), save=False)
        with col_mask:
            include_masks = st.checkbox(
                "Include mask folders",
                value=_param_as_bool(params, "post_include_mask_folders", True),
                key="post_include_mask_folders",
            )
            set_param("post_include_mask_folders", str(include_masks).lower(), save=False)

        # Filter folder list and expand into selectable subfolder targets
        filtered_folders = [
            f
            for f in tiff_folders
            if (f["folder_type"] == "image" and include_images) or (f["folder_type"] == "mask" and include_masks)
        ]
        tiff_targets = _discover_tiff_targets(filtered_folders)
        available_target_labels = [target["label"] for target in tiff_targets]

        # Persist selection across page switches via session state
        saved_selection = get_param(params, "post_selected_tiff_targets", "")
        if saved_selection:
            saved_labels = [s.strip() for s in str(saved_selection).split("|") if s.strip()]
            default_labels = [label for label in saved_labels if label in available_target_labels]
        else:
            default_labels = available_target_labels
        selected_targets = st.multiselect(
            "Select folders or subfolders to convert",
            options=available_target_labels,
            default=default_labels,
            key="post_selected_tiff_targets",
            help="Select an entire top-level folder (`*`) to include all first-level TIFF subfolders, or select any recursive subfolder branch/leaf containing TIFFs",
        )
        set_param("post_selected_tiff_targets", "|".join(selected_targets), save=False)

        if tiff_targets:
            st.caption("Selecting `folder/*` expands to all first-level TIFF-bearing subfolders under that folder.")

        # --- Conversion Parameters ---
        st.markdown("**Conversion Parameters**")

        row1_c1, row1_c2, row1_c3 = st.columns(3)
        with row1_c1:
            _chunk_mode_options = ["Auto", "Fixed", "NVMe"]
            _saved_chunk_mode = str(get_param(params, "post_chunk_mode", "auto")).lower()
            _chunk_mode_index = {"auto": 0, "fixed": 1, "nvme": 2}.get(_saved_chunk_mode, 0)
            chunk_mode_label = st.selectbox(
                "Chunking Mode",
                options=_chunk_mode_options,
                index=_chunk_mode_index,
                key="post_chunk_mode",
                help=(
                    "Auto picks chunk sizes from stack shape and dtype. "
                    "Fixed uses the XY/Z values below. "
                    "NVMe uses large chunks (2048 XY, full Z) optimized for NVMe SSD throughput."
                ),
            )
            chunk_mode = {"Auto": "auto", "Fixed": "fixed", "NVMe": "nvme"}[chunk_mode_label]
            set_param("post_chunk_mode", chunk_mode, save=False)

        with row1_c2:
            xy_chunk = st.number_input(
                "XY Chunk Size",
                min_value=64,
                max_value=4096,
                value=int(get_param(params, "post_xy_chunk", 1024)),
                step=64,
                key="post_xy_chunk",
                disabled=chunk_mode in ("auto", "nvme"),
            )
            set_param("post_xy_chunk", str(xy_chunk), save=False)

        with row1_c3:
            clevel = st.slider(
                "Compression Level",
                min_value=0,
                max_value=5,
                value=int(get_param(params, "post_clevel", 1)),
                key="post_clevel",
                help="Codec effort only. This does not create lower-resolution pyramid levels.",
            )
            set_param("post_clevel", str(clevel), save=False)

        row2_c1, row2_c2, row2_c3 = st.columns(3)
        with row2_c1:
            threads = st.number_input(
                "Threads per Worker",
                min_value=1,
                max_value=256,
                value=int(get_param(params, "post_threads", 16)),
                key="post_threads",
                help="Threads for parallel read+write I/O. 32-64 for NVMe with compression, 64-128 for uncompressed mmap.",
            )
            set_param("post_threads", str(threads), save=False)

        with row2_c2:
            z_chunk = st.number_input(
                "Z Chunk Size",
                min_value=1,
                max_value=512,
                value=int(get_param(params, "post_z_chunk", 64)),
                step=1,
                key="post_z_chunk",
                disabled=chunk_mode in ("auto", "nvme"),
            )
            set_param("post_z_chunk", str(z_chunk), save=False)

        with row2_c3:
            workers = st.number_input(
                "Parallel Workers",
                min_value=1,
                max_value=16,
                value=int(get_param(params, "post_workers", 4)),
                key="post_workers",
            )
            set_param("post_workers", str(workers), save=False)

        row3_c1, row3_c2, row3_c3, row3_c4 = st.columns(4)
        with row3_c1:
            zarr_format_label = st.selectbox(
                "Zarr Format",
                options=["v2 (napari compatible)", "v3"],
                index=0,
                key="post_zarr_format",
                help="v2 is recommended for maximum compatibility with napari and other viewers",
            )
            zarr_format_val = 2 if "v2" in zarr_format_label else 3
            set_param("post_zarr_format", str(zarr_format_val), save=False)

        with row3_c2:
            use_full_xy_chunk = st.checkbox(
                "Use full XY extent per stack",
                value=_param_as_bool(params, "post_full_xy_chunk", False),
                key="post_full_xy_chunk",
                help="Uses the full Y/X dimensions of each stack as one chunk. Useful for small cropped stacks; often slower for large volumes.",
                disabled=chunk_mode in ("auto", "nvme"),
            )
            set_param("post_full_xy_chunk", str(use_full_xy_chunk), save=False)
        with row3_c3:
            use_full_z_chunk = st.checkbox(
                "Use full Z extent per stack",
                value=_param_as_bool(params, "post_full_z_chunk", False),
                key="post_full_z_chunk",
                help="Uses the full Z depth of each stack as one chunk. Better for small crops; worse for large stacks because it reduces chunk parallelism.",
                disabled=chunk_mode in ("auto", "nvme"),
            )
            set_param("post_full_z_chunk", str(use_full_z_chunk), save=False)
        with row3_c4:
            prefetch_readers = st.number_input(
                "Prefetch I/O Readers",
                min_value=1,
                max_value=64,
                value=int(get_param(params, "post_prefetch_readers", 4)),
                key="post_prefetch_readers",
                help="Background threads that pre-load TIF files into RAM so the GPU doesn't stall waiting for disk I/O. NVMe: 16-32, SATA SSD: 3-4, HDD: 2. Higher values (32-64) help saturate NVMe bandwidth.",
            )
            set_param("post_prefetch_readers", str(prefetch_readers), save=False)

        available_channels = _discover_channel_indices(
            params,
            [t for t in tiff_targets if t["label"] in selected_targets],
        )
        selected_channel_indices: list[int] = []
        selected_channel_names: list[str] = []

        if available_channels:
            st.markdown("**Channels to Include**")
            saved_channel_indices = _parse_index_csv(get_param(params, "post_selected_channel_indices", ""))
            if not saved_channel_indices:
                saved_channel_indices = [opt["index"] for opt in available_channels]

            channel_cols = st.columns(min(len(available_channels), 4))
            for idx, option in enumerate(available_channels):
                with channel_cols[idx % len(channel_cols)]:
                    if st.checkbox(
                        option["display"],
                        value=option["index"] in saved_channel_indices,
                        key=f"post_channel_select_{option['index']}",
                    ):
                        selected_channel_indices.append(int(option["index"]))
                        selected_channel_names.append(str(option["name"]))

            set_param(
                "post_selected_channel_indices",
                ",".join(str(idx) for idx in selected_channel_indices),
                save=False,
            )
            set_param(
                "post_selected_channels",
                ",".join(selected_channel_names),
                save=False,
            )
            if not selected_channel_indices:
                st.warning("Select at least one channel to include in the zarr output.")
        else:
            st.info("Channel names were not detected from the selected TIFF folders. All channels will be included.")

        compression_backend_label = st.selectbox(
            "Compression Backend",
            options=["Blosc Zstd (default)", "nvCOMP Zstd (experimental)"],
            index=0 if str(get_param(params, "post_compression_backend", "blosc")).lower() != "nvcomp" else 1,
            key="post_compression_backend",
            help="nvCOMP is only used for Zarr v2 and requires the optional nvidia-nvcomp Python package. Keep this off unless you control the reader environment.",
        )
        compression_backend = "nvcomp" if "nvCOMP" in compression_backend_label else "blosc"
        set_param("post_compression_backend", compression_backend, save=False)

        from bfs2.utils.gpu_scheduler import detect_gpus

        detected_gpus = detect_gpus()
        if detected_gpus:
            gpu_labels = [f"GPU {gid}: {name} ({mem // (1024**3)} GB)" for gid, name, mem in detected_gpus]
            gpu_id_by_label = {label: gid for label, (gid, _, _) in zip(gpu_labels, detected_gpus)}
            saved_gpu_ids = set(_parse_index_csv(get_param(params, "post_nvcomp_devices", "")))
            default_gpu_labels = [label for label, gid in gpu_id_by_label.items() if gid in saved_gpu_ids]
            if not default_gpu_labels and detected_gpus:
                default_gpu_labels = [gpu_labels[0]]

            selected_gpu_labels = st.multiselect(
                "nvCOMP GPU Devices",
                options=gpu_labels,
                default=default_gpu_labels,
                key="post_nvcomp_device_select",
                help="Select one or more GPUs for nvCOMP compression.",
                disabled=compression_backend != "nvcomp",
            )
            selected_gpu_ids = (
                sorted(gpu_id_by_label[label] for label in selected_gpu_labels)
                if selected_gpu_labels
                else [detected_gpus[0][0]]
            )
            nvcomp_devices = ",".join(str(gid) for gid in selected_gpu_ids)
        else:
            nvcomp_devices = st.text_input(
                "nvCOMP GPU Devices",
                value=get_param(params, "post_nvcomp_devices", "0"),
                key="post_nvcomp_devices",
                help="Fallback device-id list used when GPU names cannot be detected.",
                disabled=compression_backend != "nvcomp",
            )
        set_param("post_nvcomp_devices", nvcomp_devices, save=False)

        st.caption(
            "The writer currently emits resolution level 0 only. Downsampling/pyramid generation is separate from compression. Auto chunking targets practical chunk sizes from the actual volume shape."
        )

        # Voxel sizes (read-only from Load Data metadata)
        voxel_xy = get_param(params, "voxel_xy_um", None)
        voxel_z = get_param(params, "voxel_z_um", None)

        st.markdown("**Voxel Size (microns)** — *from Load Data metadata*")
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
        output_dir_name = st.text_input(
            "Output Directory Name",
            value=get_param(params, "post_output_dir_name", "ZarrOut"),
            key="post_output_dir_name",
            help="Subdirectory under project root for zarr outputs",
        )
        set_param("post_output_dir_name", output_dir_name, save=False)

        # Layer name components for unique napari layer names
        _layer_component_options = ["Folder", "Subfolder", "Position"]
        _saved_layer_components = str(get_param(params, "post_layer_name_components", "Subfolder|Position"))
        _default_components = [
            c.strip() for c in _saved_layer_components.split("|") if c.strip() in _layer_component_options
        ]
        if not _default_components:
            _default_components = ["Subfolder", "Position"]
        layer_name_components = st.multiselect(
            "Napari Layer Name Components",
            options=_layer_component_options,
            default=_default_components,
            key="post_layer_name_components",
            help=(
                "Select which parts to include in napari layer names. "
                "**Folder**: top-level folder (e.g. Preprocessed, Segmented). "
                "**Subfolder**: the conversion target name (e.g. BROffsetCorrected_Denoised_Crop). "
                "**Position**: scene/position name (e.g. S0). "
                "Channel name is always appended. "
                "Example: Folder+Subfolder+Position → Preprocessed_BROffsetCorrected_Crop_S0_488nm"
            ),
        )
        set_param("post_layer_name_components", "|".join(layer_name_components), save=False)

        # --- Convert Button ---
        if st.button("Convert to OME-Zarr", type="primary", key="btn_convert_zarr"):
            save_params_csv_simple()
            if available_channels and not selected_channel_indices:
                st.error("Select at least one channel before starting conversion.")
                return
            _run_zarr_conversion(
                project_root=project_root,
                all_targets=tiff_targets,
                selected_targets=[t for t in tiff_targets if t["label"] in selected_targets],
                output_dir_name=output_dir_name,
                chunk_mode=chunk_mode,
                xy_chunk=int(xy_chunk),
                z_chunk=int(z_chunk),
                use_full_xy_chunk=bool(use_full_xy_chunk),
                use_full_z_chunk=bool(use_full_z_chunk),
                channels=(
                    "all"
                    if not available_channels or len(selected_channel_indices) == len(available_channels)
                    else ",".join(str(idx) for idx in selected_channel_indices)
                ),
                channel_name_map={int(opt["index"]): str(opt["name"]) for opt in available_channels},
                clevel=int(clevel),
                compression_backend=compression_backend,
                nvcomp_devices=nvcomp_devices,
                threads=int(threads),
                workers=int(workers),
                prefetch_readers=int(prefetch_readers),
                zarr_format=zarr_format_val,
                voxel_xy=float(voxel_xy) if voxel_xy else None,
                voxel_z=float(voxel_z) if voxel_z else None,
                layer_name_components=layer_name_components,
            )

    st.divider()

    # ==================== NETWORK COPY & MANIFEST GENERATION ====================
    st.header("Network Copy & Manifest Generation")

    zarr_folders = _discover_zarr_folders(project_root)

    # Show available zarr directories
    st.markdown("**Available Zarr Directories:**")
    if not zarr_folders:
        st.caption("No zarr directories found yet.")
    else:
        for zf in zarr_folders:
            count = zf["zarr_count"]
            label = "file" if count == 1 else "files"
            st.markdown(f"- {zf['name']}: {count} zarr {label} - {zf['folder_type']}")

    col_img2, col_mask2 = st.columns(2)
    with col_img2:
        include_image_zarrs = st.checkbox(
            "Include image zarrs",
            value=_param_as_bool(params, "post_include_image_zarrs", True),
            key="post_include_image_zarrs",
        )
        set_param("post_include_image_zarrs", str(include_image_zarrs).lower(), save=False)
    with col_mask2:
        include_mask_zarrs = st.checkbox(
            "Include mask zarrs",
            value=_param_as_bool(params, "post_include_mask_zarrs", True),
            key="post_include_mask_zarrs",
        )
        set_param("post_include_mask_zarrs", str(include_mask_zarrs).lower(), save=False)

    available_zarrs = [
        zf["name"]
        for zf in zarr_folders
        if (zf["folder_type"] == "image" and include_image_zarrs)
        or (zf["folder_type"] == "mask" and include_mask_zarrs)
    ]

    saved_zarr_sel = get_param(params, "post_selected_zarr_dirs", "")
    if saved_zarr_sel:
        default_zarrs = [
            s.strip() for s in str(saved_zarr_sel).split("|") if s.strip() and s.strip() in available_zarrs
        ]
    else:
        default_zarrs = available_zarrs
    selected_zarrs = st.multiselect(
        "Select zarr directories to copy/manifest",
        options=available_zarrs,
        default=default_zarrs,
        key="post_selected_zarr_dirs",
    )
    set_param("post_selected_zarr_dirs", "|".join(selected_zarrs), save=False)

    st.markdown("**Artifact Packaging**")
    artifact_items = _discover_packaging_artifacts(project_root)
    if artifact_items:
        artifact_c1, artifact_c2, artifact_c3 = st.columns(3)
        with artifact_c1:
            include_features = st.checkbox(
                "Include FEATURES",
                value=_param_as_bool(params, "post_include_feature_artifacts", True),
                key="post_include_feature_artifacts",
            )
            set_param("post_include_feature_artifacts", str(include_features).lower(), save=False)
        with artifact_c2:
            include_classification = st.checkbox(
                "Include CLASSIFICATION",
                value=_param_as_bool(params, "post_include_classification_artifacts", True),
                key="post_include_classification_artifacts",
            )
            set_param("post_include_classification_artifacts", str(include_classification).lower(), save=False)
        with artifact_c3:
            include_tracking = st.checkbox(
                "Include tracking CSVs",
                value=_param_as_bool(params, "post_include_tracking_artifacts", True),
                key="post_include_tracking_artifacts",
            )
            set_param("post_include_tracking_artifacts", str(include_tracking).lower(), save=False)

        enabled_groups = {
            group
            for group, enabled in (
                ("features", include_features),
                ("classification", include_classification),
                ("tracking", include_tracking),
            )
            if enabled
        }
        available_artifact_labels = [
            item["label"] for item in artifact_items if item["artifact_group"] in enabled_groups
        ]
        saved_art_sel = get_param(params, "post_selected_artifact_items", "")
        if saved_art_sel:
            default_arts = [
                s.strip() for s in str(saved_art_sel).split("|") if s.strip() and s.strip() in available_artifact_labels
            ]
        else:
            default_arts = available_artifact_labels
        selected_artifact_labels = st.multiselect(
            "Select artifact files to copy/manifest",
            options=available_artifact_labels,
            default=default_arts,
            key="post_selected_artifact_items",
        )
        set_param("post_selected_artifact_items", "|".join(selected_artifact_labels), save=False)
        selected_artifact_items = [item for item in artifact_items if item["label"] in selected_artifact_labels]
    else:
        st.caption("No FEATURES, CLASSIFICATION, or tracking CSV artifacts were found in the project.")
        selected_artifact_items = []

    # --- Network Destination ---
    st.markdown("**Network Destination**")

    network_base = st.text_input(
        "Network Base Path",
        value=get_param(params, "post_network_base", ""),
        key="post_network_base",
        help="Network path where packaged outputs will be copied",
    )
    set_param("post_network_base", network_base, save=False)

    manifest_output = st.text_input(
        "Manifest Output Path",
        value=get_param(
            params,
            "post_manifest_output",
            str(project_root / "manifest_logs" / "manifests"),
        ),
        key="post_manifest_output",
        help="Directory where manifest files will be saved",
    )
    set_param("post_manifest_output", manifest_output, save=False)

    overwrite = st.checkbox(
        "Overwrite existing files",
        value=_param_as_bool(params, "post_overwrite", False),
        key="post_overwrite",
    )
    set_param("post_overwrite", str(overwrite).lower(), save=False)

    row_net3, row_net4 = st.columns(2)
    with row_net3:
        copy_workers = st.number_input(
            "Copy Workers (threads)",
            min_value=1,
            max_value=64,
            value=int(get_param(params, "post_copy_workers", 8)),
            key="post_copy_workers",
            help="Number of parallel threads for network copy",
        )
        set_param("post_copy_workers", str(copy_workers), save=False)

    with row_net4:
        manifest_format = st.selectbox(
            "Manifest Format",
            options=["yaml", "csv"],
            index=0,
            key="post_manifest_format",
        )
        set_param("post_manifest_format", manifest_format, save=False)

    manifest_name = st.text_input(
        "Manifest Name (short descriptor)",
        value=get_param(params, "post_manifest_name", project_root.name),
        key="post_manifest_name",
        help="Short name for the manifest (e.g., experiment name)",
    )
    set_param("post_manifest_name", manifest_name, save=False)

    selected_zarr_items: list[dict[str, Any]] = []
    for zf in zarr_folders:
        if zf["name"] in selected_zarrs:
            items = scan_zarr_outputs(zf["path"], recursive=True)
            for item in items:
                item["folder_type"] = zf["folder_type"]
                item["item_type"] = "directory"
                item["manifest_group"] = f"zarr_{zf['folder_type']}"
                item["source_label"] = Path(zf["name"]).name
            selected_zarr_items.extend(items)

    selected_package_items = _apply_dataset_layout(
        selected_zarr_items + selected_artifact_items,
        manifest_name,
    )

    btn_c1, btn_c2 = st.columns(2)

    with btn_c1:
        if st.button(
            "Copy to Network",
            key="btn_copy_network",
            use_container_width=True,
        ):
            save_params_csv_simple()
            _run_network_copy(
                project_root=project_root,
                package_items=selected_package_items,
                dataset_name=manifest_name,
                network_base=network_base,
                overwrite=overwrite,
                n_workers=int(copy_workers),
            )

    with btn_c2:
        if st.button(
            "Generate Manifest",
            key="btn_gen_manifest",
            use_container_width=True,
        ):
            save_params_csv_simple()
            _run_manifest_generation(
                project_root=project_root,
                package_items=selected_package_items,
                manifest_output=manifest_output,
                manifest_format=manifest_format,
                manifest_name=manifest_name,
                network_base=network_base,
                params=params,
            )

    st.divider()
    btn_s1, btn_s2 = st.columns(2)

    with btn_s1:
        if st.button("Save Parameters", key="save_params_postproc", use_container_width=True):
            save_params_csv_simple()
            st.success("Parameters saved to processing_parameters.csv")

    with btn_s2:
        if st.button(
            "Run All Postprocessing",
            key="btn_run_all_postproc",
            type="primary",
            use_container_width=True,
        ):
            save_params_csv_simple()
            if network_base:
                _run_network_copy(
                    project_root=project_root,
                    package_items=selected_package_items,
                    dataset_name=manifest_name,
                    network_base=network_base,
                    overwrite=overwrite,
                    n_workers=int(copy_workers),
                )
            _run_manifest_generation(
                project_root=project_root,
                package_items=selected_package_items,
                manifest_output=manifest_output,
                manifest_format=manifest_format,
                manifest_name=manifest_name,
                network_base=network_base,
                params=params,
            )
            add_completed_stage("postprocessing")
            st.success("All postprocessing complete!")


# =============================================================================
# ACTION: OME-Zarr Conversion
# =============================================================================


def _run_zarr_conversion(
    *,
    project_root: Path,
    all_targets: list[dict[str, Any]],
    selected_targets: list[dict[str, Any]],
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
    zarr_format: int,
    voxel_xy: float | None,
    voxel_z: float | None,
    layer_name_components: list[str] | None = None,
) -> None:
    """Run OME-Zarr conversion for selected TIFF folders."""
    from bfs2.postprocessing.omezarr_converter import convert_folder

    if layer_name_components is None:
        layer_name_components = ["Subfolder", "Position"]

    if not selected_targets:
        st.warning("No folders or subfolders selected for conversion.")
        return

    output_base = project_root / output_dir_name
    effective_xy_chunk = _FULL_EXTENT_SENTINEL if use_full_xy_chunk else xy_chunk
    effective_z_chunk = _FULL_EXTENT_SENTINEL if use_full_z_chunk else z_chunk
    direct_child_targets: dict[str, list[dict[str, Any]]] = {}
    for target in all_targets:
        if target.get("mode") == "all":
            continue
        if len(Path(target["target_rel_path"]).parts) == 1:
            direct_child_targets.setdefault(target["folder_name"], []).append(target)

    expanded_targets: list[dict[str, Any]] = []
    for target in selected_targets:
        if target.get("mode") == "all":
            expanded_targets.extend(direct_child_targets.get(target["folder_name"], [target]))
        else:
            expanded_targets.append(target)

    normalized_targets: list[dict[str, Any]] = []
    seen_target_paths: set[tuple[str, str]] = set()
    for target in expanded_targets:
        key = (target["folder_name"], target["target_rel_path"])
        if key in seen_target_paths:
            continue
        seen_target_paths.add(key)
        normalized_targets.append(target)

    # Drop descendants when an ancestor branch is already selected.
    filtered_targets: list[dict[str, Any]] = []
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
    overall_progress = st.progress(0, text="Starting conversion...")

    # Process folders sequentially so each gets full GPU + SSD bandwidth.
    # Parallel folder conversion causes PCIe contention and thread starvation
    # (each store gets 2 threads instead of 16, dropping from GB/s to ~100 MB/s).
    # Sequential is faster because each OME-Zarr writes timepoints in order,
    # enabling optimal prefetch and sequential SSD writes.
    for idx, target in enumerate(filtered_targets, start=1):
        folder_name = target["label"]
        input_dir = Path(target["target_path"])
        folder_output = output_base / target["output_rel_dir"]

        with st.status(f"[{idx}/{total}] Converting {folder_name}...", expanded=(total == 1)) as status:
            log_container = st.empty()
            log_lines: list[str] = []

            def _output_cb(msg: str, _lines=log_lines, _container=log_container):
                _lines.append(msg)
                _container.code("\n".join(_lines[-20:]), language=None)

            def _progress_cb(
                current: int,
                total_positions: int,
                msg: str,
                _idx=idx,
                _folder_name=folder_name,
            ):
                # Blend position progress within the overall folder progress
                folder_pct = (_idx - 1) / total
                position_pct = current / max(total_positions, 1) / total
                overall_progress.progress(
                    min(folder_pct + position_pct, 1.0),
                    text=f"[{_idx}/{total}] {_folder_name}: {msg}",
                )

            # Build layer name prefix from selected components
            prefix_parts: list[str] = []
            if "Folder" in layer_name_components:
                prefix_parts.append(target["folder_name"])
            if "Subfolder" in layer_name_components:
                prefix_parts.append(input_dir.name)
            built_prefix = "_".join(prefix_parts) if prefix_parts else ""
            include_position = "Position" in layer_name_components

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
                    zarr_format=zarr_format,
                    voxel_xy_um=voxel_xy,
                    voxel_z_um=voxel_z,
                    layer_name_prefix=built_prefix,
                    include_position_in_prefix=include_position,
                    overwrite=False,
                    progress_callback=_progress_cb,
                    output_callback=_output_cb,
                )
                n_converted = result.get("success", result.get("total", 0))
                status.update(
                    label=f"{folder_name}: {n_converted} files converted",
                    state="complete",
                )
            except Exception as e:
                logger.exception(f"Conversion failed for {folder_name}")
                status.update(label=f"{folder_name}: FAILED", state="error")
                st.error(f"Error converting {folder_name}: {e}")

        overall_progress.progress(idx / total, text=f"Completed {idx}/{total} folders")

    overall_progress.progress(1.0, text="Conversion complete!")
    st.success(f"OME-Zarr conversion finished for {total} folder(s)")


# =============================================================================
# ACTION: Network Copy
# =============================================================================


def _run_network_copy(
    *,
    project_root: Path,
    package_items: list[dict[str, Any]],
    dataset_name: str,
    network_base: str,
    overwrite: bool,
    n_workers: int,
) -> None:
    """Copy selected zarr directories and artifact files to network location."""
    from bfs2.postprocessing.manifest_generator import copy_to_network

    if not network_base:
        st.warning("Please enter a Network Base Path.")
        return

    if not package_items:
        st.warning("No zarr directories or artifact files selected for copying.")
        return

    params_item = _build_processing_params_item(project_root)
    effective_items = list(package_items)
    if params_item and all(Path(item["path"]) != Path(params_item["path"]) for item in effective_items):
        effective_items.extend(_apply_dataset_layout([params_item], dataset_name))

    with st.status("Copying to network...", expanded=True) as status:
        log_container = st.empty()
        log_lines: list[str] = []
        progress_bar = st.progress(0)

        def output_cb(msg: str):
            log_lines.append(msg)
            log_container.code("\n".join(log_lines[-20:]), language=None)

        def progress_cb(current: int, total: int, msg: str):
            progress_bar.progress(current / max(total, 1), text=f"[{current}/{total}] {msg}")

        try:
            # Determine source dir from the zarr items
            # Use project_root as source since items have full paths
            result = copy_to_network(
                source_dir=str(project_root),
                network_path=network_base,
                zarr_items=effective_items,
                overwrite=overwrite,
                n_workers=n_workers,
                progress_callback=progress_cb,
                output_callback=output_cb,
            )

            success = result.get("success", 0)
            failed = result.get("failed", 0)
            total_mb = result.get("total_mb", 0)

            if failed == 0:
                status.update(
                    label=f"Network copy complete: {success} package items ({total_mb:.1f} MB)",
                    state="complete",
                )
            else:
                status.update(
                    label=f"Network copy: {success} succeeded, {failed} failed",
                    state="error",
                )

        except Exception as e:
            logger.exception("Network copy failed")
            status.update(label="Network copy: FAILED", state="error")
            st.error(f"Network copy error: {e}")


# =============================================================================
# ACTION: Manifest Generation
# =============================================================================


def _run_manifest_generation(
    *,
    project_root: Path,
    package_items: list[dict[str, Any]],
    manifest_output: str,
    manifest_format: str,
    manifest_name: str,
    network_base: str,
    params: dict[str, str],
) -> None:
    """Generate manifest files for selected zarr directories and artifact files."""
    from bfs2.postprocessing.manifest_generator import generate_manifest

    if not package_items:
        st.warning("No zarr directories or artifact files selected for manifest generation.")
        return

    output_path = Path(manifest_output)
    output_path.mkdir(parents=True, exist_ok=True)

    # Build conversion parameters for manifest
    conversion_params = {
        "chunk_mode": str(get_param(params, "post_chunk_mode", "auto")),
        "xy_chunk": int(get_param(params, "post_xy_chunk", 1024)),
        "z_chunk": int(get_param(params, "post_z_chunk", 64)),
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

    generated: list[Path] = []

    with st.status("Generating manifests...", expanded=True) as status:
        try:
            groups = _group_package_items_for_manifests(package_items)

            for group_name, items in groups.items():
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
                generated.append(result_path)
                st.success(f"Manifest generated: {result_path}")

                # Show manifest preview
                if result_path.exists():
                    content = result_path.read_text(encoding="utf-8")
                    lang = "yaml" if manifest_format == "yaml" else None
                    st.code(content, language=lang)

            if generated:
                status.update(
                    label=f"Generated {len(generated)} manifest(s)",
                    state="complete",
                )
            else:
                status.update(label="No manifests generated", state="error")
                st.warning("No zarr items matched for manifest generation.")

        except Exception as e:
            logger.exception("Manifest generation failed")
            status.update(label="Manifest generation: FAILED", state="error")
            st.error(f"Manifest generation error: {e}")
