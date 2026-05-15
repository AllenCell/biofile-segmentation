"""
Postprocessing Page for BFS2 Streamlit UI.

Handles OME-Zarr conversion, network copy, and manifest generation.
Wires UI controls to the real backend in bfs2.postprocessing.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import streamlit as st

from ..params import get_param, get_params, save_params_csv_simple, set_param
from ..state import add_completed_stage, get_state

logger = logging.getLogger(__name__)

# Folder name keywords that indicate mask/label data
_MASK_KEYWORDS = {"mask", "track", "segment", "label", "tracked", "segmented"}
# Folder name keywords that indicate image data
_IMAGE_KEYWORDS = {"raw", "denoise", "corrected", "offset", "stitched"}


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

    # ==================== SAVE PARAMETERS ====================
    if st.button("Save Parameters", key="save_params_post", use_container_width=False):
        save_params_csv_simple()
        st.success("Parameters saved")

    st.divider()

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
                value=get_param(params, "post_include_image_folders", True),
                key="post_include_image_folders",
            )
        with col_mask:
            include_masks = st.checkbox(
                "Include mask folders",
                value=get_param(params, "post_include_mask_folders", True),
                key="post_include_mask_folders",
            )

        # Filter folder list
        available = [
            f["name"]
            for f in tiff_folders
            if (f["folder_type"] == "image" and include_images) or (f["folder_type"] == "mask" and include_masks)
        ]

        selected_folders = st.multiselect(
            "Select folders to convert",
            options=available,
            default=available,
            key="post_selected_tiff_folders",
            help="Choose which TIFF folders to convert to OME-Zarr",
        )

        # --- Conversion Parameters ---
        st.markdown("**Conversion Parameters**")

        row1_c1, row1_c2, row1_c3 = st.columns(3)
        with row1_c1:
            xy_chunk = st.number_input(
                "XY Chunk Size",
                min_value=64,
                max_value=4096,
                value=int(get_param(params, "post_xy_chunk", 1024)),
                step=64,
                key="post_xy_chunk",
            )
            set_param("post_xy_chunk", str(xy_chunk), save=False)

        with row1_c2:
            clevel = st.slider(
                "Compression Level",
                min_value=0,
                max_value=5,
                value=int(get_param(params, "post_clevel", 1)),
                key="post_clevel",
            )
            set_param("post_clevel", str(clevel), save=False)

        with row1_c3:
            threads = st.number_input(
                "Threads per Worker",
                min_value=1,
                max_value=32,
                value=int(get_param(params, "post_threads", 8)),
                key="post_threads",
            )
            set_param("post_threads", str(threads), save=False)

        row2_c1, row2_c2, row2_c3 = st.columns(3)
        with row2_c1:
            z_chunk = st.number_input(
                "Z Chunk Size",
                min_value=1,
                max_value=512,
                value=int(get_param(params, "post_z_chunk", 64)),
                step=1,
                key="post_z_chunk",
            )
            set_param("post_z_chunk", str(z_chunk), save=False)

        with row2_c2:
            workers = st.number_input(
                "Parallel Workers",
                min_value=1,
                max_value=16,
                value=int(get_param(params, "post_workers", 4)),
                key="post_workers",
            )
            set_param("post_workers", str(workers), save=False)

        with row2_c3:
            zarr_format_label = st.selectbox(
                "Zarr Format",
                options=["v2 (napari compatible)", "v3"],
                index=0 if int(get_param(params, "post_zarr_format", 2)) == 2 else 1,
                key="post_zarr_format_label",
                help="v2 is recommended for maximum compatibility with napari and other viewers",
            )
            zarr_format_val = 2 if "v2" in zarr_format_label else 3
            set_param("post_zarr_format", str(zarr_format_val), save=False)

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

        # --- Convert Button ---
        if st.button("Convert to OME-Zarr", type="primary", key="btn_convert_zarr"):
            save_params_csv_simple()
            _run_zarr_conversion(
                project_root=project_root,
                selected_folders=[f for f in tiff_folders if f["name"] in selected_folders],
                output_dir_name=output_dir_name,
                xy_chunk=int(xy_chunk),
                z_chunk=int(z_chunk),
                clevel=int(clevel),
                threads=int(threads),
                workers=int(workers),
                zarr_format=zarr_format_val,
                voxel_xy=float(voxel_xy) if voxel_xy else None,
                voxel_z=float(voxel_z) if voxel_z else None,
            )

    st.divider()

    # ==================== NETWORK COPY & MANIFEST GENERATION ====================
    st.header("Network Copy & Manifest Generation")

    zarr_folders = _discover_zarr_folders(project_root)

    if not zarr_folders:
        st.info(
            "No zarr directories found. Run OME-Zarr conversion first, or ensure zarr outputs exist in the project."
        )
    else:
        # Show available zarr directories
        st.markdown("**Available Zarr Directories:**")
        for zf in zarr_folders:
            count = zf["zarr_count"]
            label = "file" if count == 1 else "files"
            st.markdown(f"- {zf['name']}: {count} zarr {label} - {zf['folder_type']}")

        # Filter checkboxes
        col_img2, col_mask2 = st.columns(2)
        with col_img2:
            include_image_zarrs = st.checkbox(
                "Include image zarrs",
                value=get_param(params, "post_include_image_zarrs", True),
                key="post_include_image_zarrs",
            )
        with col_mask2:
            include_mask_zarrs = st.checkbox(
                "Include mask zarrs",
                value=get_param(params, "post_include_mask_zarrs", True),
                key="post_include_mask_zarrs",
            )

        available_zarrs = [
            zf["name"]
            for zf in zarr_folders
            if (zf["folder_type"] == "image" and include_image_zarrs)
            or (zf["folder_type"] == "mask" and include_mask_zarrs)
        ]

        selected_zarrs = st.multiselect(
            "Select directories to copy/manifest",
            options=available_zarrs,
            default=available_zarrs,
            key="post_selected_zarr_dirs",
        )

        # --- Network Destination ---
        st.markdown("**Network Destination**")

        network_base = st.text_input(
            "Network Base Path",
            value=get_param(params, "post_network_base", ""),
            key="post_network_base",
            help="Network path where zarr files will be copied (e.g., //server/share/project/zarrs)",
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

        row_net1, row_net2 = st.columns(2)
        with row_net1:
            overwrite = st.checkbox(
                "Overwrite existing files",
                value=get_param(params, "post_overwrite", False),
                key="post_overwrite",
            )
        with row_net2:
            pass  # spacer

        row_net3, row_net4 = st.columns(2)
        with row_net3:
            copy_workers = st.number_input(
                "Copy Workers (threads)",
                min_value=1,
                max_value=32,
                value=int(get_param(params, "post_copy_workers", 8)),
                key="post_copy_workers",
                help="Number of parallel threads for network copy (8-16 for 10Gbit)",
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

        # --- Action Buttons ---
        btn_c1, btn_c2, btn_c3 = st.columns(3)

        # Build the filtered zarr_items list for actions by scanning
        # the selected directories for individual .zarr files
        from bfs2.postprocessing.manifest_generator import scan_zarr_outputs

        selected_zarr_items: list[dict[str, Any]] = []
        for zf in zarr_folders:
            if zf["name"] in selected_zarrs:
                items = scan_zarr_outputs(zf["path"], recursive=True)
                # Add folder_type from the parent directory classification
                for item in items:
                    item["folder_type"] = zf["folder_type"]
                selected_zarr_items.extend(items)

        with btn_c1:
            if st.button(
                "Copy to Network",
                key="btn_copy_network",
                use_container_width=True,
            ):
                save_params_csv_simple()
                _run_network_copy(
                    project_root=project_root,
                    zarr_items=selected_zarr_items,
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
                    zarr_items=selected_zarr_items,
                    manifest_output=manifest_output,
                    manifest_format=manifest_format,
                    manifest_name=manifest_name,
                    network_base=network_base,
                    params=params,
                )

        with btn_c3:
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
                        zarr_items=selected_zarr_items,
                        network_base=network_base,
                        overwrite=overwrite,
                        n_workers=int(copy_workers),
                    )
                _run_manifest_generation(
                    project_root=project_root,
                    zarr_items=selected_zarr_items,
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
    selected_folders: list[dict[str, Any]],
    output_dir_name: str,
    xy_chunk: int,
    z_chunk: int,
    clevel: int,
    threads: int,
    workers: int,
    zarr_format: int,
    voxel_xy: float | None,
    voxel_z: float | None,
) -> None:
    """Run OME-Zarr conversion for selected TIFF folders."""
    from bfs2.postprocessing.omezarr_converter import convert_folder

    if not selected_folders:
        st.warning("No folders selected for conversion.")
        return

    output_base = project_root / output_dir_name

    total = len(selected_folders)
    overall_progress = st.progress(0, text="Starting conversion...")

    for idx, folder in enumerate(selected_folders):
        folder_name = folder["name"]
        input_dir = Path(folder["path"])
        folder_output = output_base / folder_name

        with st.status(f"Converting {folder_name}...", expanded=True) as status:
            log_container = st.empty()
            log_lines: list[str] = []

            def make_output_cb(lines: list[str], container):
                def _cb(msg: str):
                    lines.append(msg)
                    # Show last 20 lines
                    container.code("\n".join(lines[-20:]), language=None)

                return _cb

            def make_progress_cb(folder_idx: int, total_folders: int):
                def _cb(current: int, total_files: int, msg: str):
                    pct = (folder_idx / total_folders) + (current / max(total_files, 1)) / total_folders
                    overall_progress.progress(
                        min(pct, 1.0),
                        text=f"[{folder_idx + 1}/{total_folders}] {msg}",
                    )

                return _cb

            output_cb = make_output_cb(log_lines, log_container)
            progress_cb = make_progress_cb(idx, total)

            try:
                result = convert_folder(
                    input_dir=str(input_dir),
                    output_dir=str(folder_output),
                    xy_chunk=xy_chunk,
                    z_chunk=z_chunk,
                    clevel=clevel,
                    threads=threads,
                    workers=workers,
                    zarr_format=zarr_format,
                    voxel_xy_um=voxel_xy,
                    voxel_z_um=voxel_z,
                    overwrite=False,
                    progress_callback=progress_cb,
                    output_callback=output_cb,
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

    overall_progress.progress(1.0, text="Conversion complete!")
    st.success(f"OME-Zarr conversion finished for {total} folder(s)")


# =============================================================================
# ACTION: Network Copy
# =============================================================================


def _run_network_copy(
    *,
    project_root: Path,
    zarr_items: list[dict[str, Any]],
    network_base: str,
    overwrite: bool,
    n_workers: int,
) -> None:
    """Copy selected zarr directories to network location."""
    from bfs2.postprocessing.manifest_generator import copy_to_network

    if not network_base:
        st.warning("Please enter a Network Base Path.")
        return

    if not zarr_items:
        st.warning("No zarr directories selected for copying.")
        return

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
                zarr_items=zarr_items,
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
                    label=f"Network copy complete: {success} zarrs ({total_mb:.1f} MB)",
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
    zarr_items: list[dict[str, Any]],
    manifest_output: str,
    manifest_format: str,
    manifest_name: str,
    network_base: str,
    params: list[dict[str, Any]],
) -> None:
    """Generate manifest files for selected zarr directories."""
    from bfs2.postprocessing.manifest_generator import generate_manifest

    if not zarr_items:
        st.warning("No zarr directories selected for manifest generation.")
        return

    output_path = Path(manifest_output)
    output_path.mkdir(parents=True, exist_ok=True)

    # Build parameters dict from CSV params
    param_dict: dict[str, Any] = {}
    for item in params:
        param_dict[item.get("Parameter", item.get("parameter", ""))] = item.get("Value", item.get("value", ""))

    # Build conversion parameters for manifest
    conversion_params = {
        "xy_chunk": int(get_param(params, "post_xy_chunk", 1024)),
        "z_chunk": int(get_param(params, "post_z_chunk", 64)),
        "clevel": int(get_param(params, "post_clevel", 1)),
        "workers": int(get_param(params, "post_workers", 4)),
        "threads": int(get_param(params, "post_threads", 8)),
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
    config_dir = project_root / "configs"
    params_files = sorted(config_dir.glob("processing_parameters*.csv")) if config_dir.exists() else []
    params_file = str(params_files[-1]) if params_files else None

    # Group zarr items by folder type and generate separate manifests
    image_items = [z for z in zarr_items if z["folder_type"] == "image"]
    mask_items = [z for z in zarr_items if z["folder_type"] == "mask"]

    generated: list[Path] = []

    with st.status("Generating manifests...", expanded=True) as status:
        try:
            for items, suffix in [(image_items, ""), (mask_items, "_masks")]:
                if not items:
                    continue

                folder_name = items[0].get("parent_dir", "")
                name = f"{manifest_name}_{folder_name}" if folder_name else manifest_name

                ext = ".yaml" if manifest_format == "yaml" else ".csv"
                out_file = output_path / f"{name}{suffix}{ext}"

                result_path = generate_manifest(
                    zarr_items=items,
                    output_path=out_file,
                    format=manifest_format,
                    network_base_path=network_base if network_base else None,
                    manifest_name=name,
                    parameters=conversion_params,
                    pixel_metadata=pixel_metadata if pixel_metadata else None,
                    processing_params_file=params_file,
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
