"""
Manifest Generator for BFS2 Postprocessing

Generates YAML or CSV manifest files for OME-Zarr converted data,
and provides utilities for copying zarr files to network drives.

The manifest format is compatible with the endothelial pipeline manifest schema,
where each location (position/folder) maps to a network path for the zarr file.

Example YAML Output
-------------------
name: image_zarr
workflow: BFS2 Pipeline
parameters:
  xy_chunk: 1024
  z_chunk: 64
  clevel: 1
locations:
  position_001:
    path: //server/share/project/zarr/position_001.zarr
  position_002:
    path: //server/share/project/zarr/position_002.zarr
"""

from __future__ import annotations

import csv
import logging
import shutil
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

# Import cross-platform path utilities
from bfs2.utils.path_utils import (
    is_zarr_staging_path,
    join_paths,
    to_posix_path,
)

logger = logging.getLogger(__name__)

try:
    import yaml

    HAVE_YAML = True
except ImportError:
    HAVE_YAML = False
    logger.warning("PyYAML not available; YAML manifest output disabled")


def scan_zarr_outputs(
    output_dir: str | Path,
    recursive: bool = True,
    compute_size: bool = True,
) -> list[dict[str, Any]]:
    """
    Scan directory for .zarr outputs and extract metadata.

    Parameters
    ----------
    output_dir : str or Path
        Directory to scan for .zarr folders
    recursive : bool
        Search recursively in subdirectories
    compute_size : bool
        If True, walk every chunk file to compute ``size_mb``. Pyramid
        OME-Zarr stores can contain tens of thousands of chunk files, so
        this can be slow. Pass ``False`` for fast UI listings; ``size_mb``
        will be ``0.0`` and can be recomputed lazily by the caller.

    Returns
    -------
    list[dict]
        List of dicts with 'name', 'path', 'size_mb' for each zarr
    """
    output_dir = Path(output_dir)
    zarr_dirs = []

    if recursive:
        pattern = "**/*.zarr"
    else:
        pattern = "*.zarr"

    for zarr_path in output_dir.glob(pattern):
        if zarr_path.is_dir():
            # A conversion killed mid-flight leaves its staging tree behind, and the
            # dot prefix does not hide the `<name>.zarr` store nested inside it from
            # the `**/*.zarr` glob. Reporting that as an output is how a partial
            # store gets manifested and copied to the network drive as real data.
            if is_zarr_staging_path(zarr_path):
                continue

            if compute_size:
                total_size = sum(f.stat().st_size for f in zarr_path.rglob("*") if f.is_file())
                size_mb = round(total_size / (1024 * 1024), 2)
            else:
                size_mb = 0.0

            zarr_dirs.append(
                {
                    "name": zarr_path.stem,
                    "path": str(zarr_path),
                    "relative_path": str(zarr_path.relative_to(output_dir)),
                    "size_mb": size_mb,
                    "item_type": "directory",
                }
            )

    return sorted(zarr_dirs, key=lambda x: x["name"])


def compute_zarr_size_mb(zarr_path: str | Path) -> float:
    """Walk a zarr store and return its total size in MB."""
    path = Path(zarr_path)
    if not path.is_dir():
        return 0.0
    total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return round(total / (1024 * 1024), 2)


def _resolve_item_size_mb(item: Mapping[str, Any], src_path: Path) -> float:
    """Size of a copy item in MB, tolerating items with no precomputed ``size_mb``.

    Plugin per-label artifacts (``.npy`` thickness maps, theta profiles, etc.) are
    built without a ``size_mb`` key; the network-copy loop used to ``KeyError`` on
    them. Prefer the precomputed value, else measure ``src_path`` (file or dir),
    else ``0.0`` when the source can't be stat'd.
    """
    size_mb = item.get("size_mb")
    if size_mb is not None:
        return float(size_mb)
    try:
        if src_path.is_dir():
            return sum(f.stat().st_size for f in src_path.rglob("*") if f.is_file()) / (1024 * 1024)
        return src_path.stat().st_size / (1024 * 1024)
    except OSError:
        return 0.0


def generate_manifest(
    zarr_items: Sequence[Mapping[str, Any]],
    output_path: str | Path,
    format: str = "yaml",
    network_base_path: str | None = None,
    manifest_name: str = "image_zarr",
    workflow_name: str = "BFS2 Pipeline",
    parameters: dict[str, Any] | None = None,
    pixel_metadata: dict[str, Any] | None = None,
    processing_params_file: str | None = None,
    add_timestamp: bool = True,
) -> Path:
    """
    Generate a manifest file (YAML or CSV) for zarr outputs.

    Parameters
    ----------
    zarr_items : list[dict]
        List of zarr metadata dicts from scan_zarr_outputs()
    output_path : str or Path
        Path for the output manifest file
    format : str
        Output format: 'yaml' or 'csv'
    network_base_path : str, optional
        Network path prefix to prepend to zarr paths
    manifest_name : str
        Name field for the manifest
    workflow_name : str
        Workflow field for the manifest
    parameters : dict, optional
        Processing parameters to include in manifest
    pixel_metadata : dict, optional
        Pixel/voxel metadata (voxel_xy_um, voxel_z_um, etc.)
    processing_params_file : str, optional
        Path to the processing_parameters.csv file used
    add_timestamp : bool
        If True, append datetime stamp to filename (default True)

    Returns
    -------
    Path
        Path to the generated manifest file

    Raises
    ------
    ValueError
        If format is 'yaml' but PyYAML is not installed
    """
    output_path = Path(output_path)
    now = datetime.now()
    generated_at = now.isoformat()

    # Add timestamp to filename if requested
    if add_timestamp:
        timestamp = now.strftime("%Y%m%d_%H%M%S")
        stem = output_path.stem
        suffix = output_path.suffix if output_path.suffix else f".{format}"
        output_path = output_path.parent / f"{stem}_{timestamp}{suffix}"

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Build locations dict
    locations: dict[str, dict[str, Any]] = {}
    for item in zarr_items:
        name = str(item.get("manifest_location_name") or item["name"])
        if network_base_path:
            # Replace local path with network path (cross-platform)
            full_path = join_paths(network_base_path, item["relative_path"])
            # Normalize to POSIX style for consistent manifest format
            full_path = to_posix_path(full_path)
        else:
            full_path = item["path"]

        location = {"path": full_path}
        if "item_type" in item:
            location["item_type"] = item["item_type"]
        if "artifact_group" in item:
            location["artifact_group"] = item["artifact_group"]

        unique_name = name
        # dedupe_index, not `suffix`: that name already holds the file
        # extension (a str) earlier in this function.
        dedupe_index = 2
        while unique_name in locations:
            unique_name = f"{name}_{dedupe_index}"
            dedupe_index += 1
        locations[unique_name] = location

    if format.lower() == "yaml":
        if not HAVE_YAML:
            raise ValueError("PyYAML not installed. Install with: pip install pyyaml")

        metadata: dict[str, Any] = {
            "generated": generated_at,
            "parameters": parameters or {},
            "item_count": len(zarr_items),
        }
        if pixel_metadata:
            metadata["pixel_metadata"] = pixel_metadata
        if processing_params_file:
            metadata["processing_parameters_file"] = processing_params_file
        if network_base_path:
            metadata["network_base_path"] = to_posix_path(network_base_path)

        # Build comprehensive manifest with nested metadata
        manifest = {
            "name": manifest_name,
            "workflow": workflow_name,
            "metadata": metadata,
        }

        # Add locations
        manifest["locations"] = locations

        with open(output_path, "w") as f:
            yaml.dump(manifest, f, default_flow_style=False, sort_keys=False)

        logger.info(f"Generated YAML manifest: {output_path}")

    elif format.lower() == "csv":
        with open(output_path, "w", newline="") as f:
            writer = csv.writer(f)
            # Extended header with metadata columns
            writer.writerow(["name", "path", "item_type", "artifact_group", "size_mb", "voxel_xy_um", "voxel_z_um"])
            voxel_xy = pixel_metadata.get("voxel_xy_um", "") if pixel_metadata else ""
            voxel_z = pixel_metadata.get("voxel_z_um", "") if pixel_metadata else ""

            for item in zarr_items:
                if network_base_path:
                    # Cross-platform path joining with POSIX output
                    path = to_posix_path(join_paths(network_base_path, item["relative_path"]))
                else:
                    path = item["path"]
                # Compute size_mb lazily: scan_zarr_outputs may have skipped the
                # walk for performance. Only the CSV writer needs accurate sizes.
                size_mb = item.get("size_mb") or 0
                if not size_mb:
                    src = Path(item["path"])
                    item_type = item.get("item_type", "directory")
                    try:
                        if item_type == "directory" and src.is_dir():
                            size_mb = compute_zarr_size_mb(src)
                        elif src.is_file():
                            size_mb = round(src.stat().st_size / (1024 * 1024), 2)
                    except OSError:
                        size_mb = 0
                writer.writerow(
                    [
                        item["name"],
                        path,
                        item.get("item_type", "directory"),
                        item.get("artifact_group", ""),
                        size_mb,
                        voxel_xy,
                        voxel_z,
                    ]
                )

        logger.info(f"Generated CSV manifest: {output_path}")

    else:
        raise ValueError(f"Unsupported format: {format}. Use 'yaml' or 'csv'.")

    return output_path


def _copy_file_worker(args: tuple) -> tuple[str, bool, str]:
    """
    Worker function for parallel file copying.

    Parameters
    ----------
    args : tuple
        (src_path, dst_path) tuple

    Returns
    -------
    tuple
        (src_path, success, error_message)
    """
    src_path, dst_path = args
    try:
        # Ensure parent directory exists
        Path(dst_path).parent.mkdir(parents=True, exist_ok=True)
        # Use binary copy with large buffer for network efficiency
        with open(src_path, "rb") as fsrc:
            with open(dst_path, "wb") as fdst:
                # 8MB buffer for optimal 10Gbit throughput
                shutil.copyfileobj(fsrc, fdst, length=8 * 1024 * 1024)
        return (str(src_path), True, "")
    except Exception as e:
        return (str(src_path), False, str(e))


def _copy_single_file(
    src_path: Path,
    dst_path: Path,
) -> None:
    """Copy one file with metadata-preserving semantics."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_path, dst_path)


def _parallel_copy_directory(
    src_dir: Path,
    dst_dir: Path,
    n_workers: int = 8,
) -> tuple[int, int, list[tuple[str, str]]]:
    """
    Copy directory contents using parallel threads for 10Gbit saturation.

    Parameters
    ----------
    src_dir : Path
        Source directory
    dst_dir : Path
        Destination directory
    n_workers : int
        Number of parallel copy threads (default 8 for 10Gbit)

    Returns
    -------
    tuple
        (files_copied, files_failed, failed_items)
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    # Collect all files to copy
    copy_tasks = []
    for src_file in src_dir.rglob("*"):
        if src_file.is_file():
            rel_path = src_file.relative_to(src_dir)
            dst_file = dst_dir / rel_path
            copy_tasks.append((str(src_file), str(dst_file)))

    if not copy_tasks:
        return (0, 0, [])

    files_copied = 0
    files_failed = 0
    failed_items = []

    # Use ThreadPoolExecutor for I/O-bound parallel copying
    with ThreadPoolExecutor(max_workers=n_workers) as executor:
        futures = {executor.submit(_copy_file_worker, task): task for task in copy_tasks}

        for future in as_completed(futures):
            src_path, success, error = future.result()
            if success:
                files_copied += 1
            else:
                files_failed += 1
                failed_items.append((src_path, error))

    return (files_copied, files_failed, failed_items)


def copy_to_network(
    source_dir: str | Path,
    network_path: str | Path,
    zarr_items: Sequence[Mapping[str, Any]] | None = None,
    overwrite: bool = False,
    n_workers: int = 8,
    progress_callback: Callable[[int, int, str], None] | None = None,
    output_callback: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """
    Copy package items to a network location using parallel threads.

    Uses multithreaded file copying to saturate 10Gbit network connections.
    Each zarr directory's files are copied in parallel using n_workers threads.

    Parameters
    ----------
    source_dir : str or Path
        Source directory containing package items
    network_path : str or Path
        Destination network path
    zarr_items : list[dict], optional
        Specific package items to copy.
        Directory items are copied recursively; file items are copied directly.
    overwrite : bool
        Overwrite existing files on network
    n_workers : int
        Number of parallel copy threads (default 8 for 10Gbit saturation).
        Recommended: 8-16 for 10Gbit, 4-8 for 1Gbit networks.
    progress_callback : callable, optional
        Progress callback: fn(current, total, message)
    output_callback : callable, optional
        Output callback: fn(message)

    Returns
    -------
    dict
        Copy summary with success/failed counts and transfer statistics
    """
    source_dir = Path(source_dir)
    network_path = Path(network_path)

    # Scan for zarr files if not provided
    if zarr_items is None:
        zarr_items = scan_zarr_outputs(source_dir, recursive=False)

    if not zarr_items:
        msg = "No package items found to copy"
        logger.warning(msg)
        if output_callback:
            output_callback(f"WARNING: {msg}")
        return {"status": "no_files", "total": 0}

    # Create network directory
    try:
        network_path.mkdir(parents=True, exist_ok=True)
    except Exception as e:
        error_msg = f"Cannot create network directory {network_path}: {e}"
        logger.error(error_msg)
        if output_callback:
            output_callback(f"ERROR: {error_msg}")
        return {"status": "error", "error": error_msg}

    total = len(zarr_items)
    success_count = 0
    failed_items = []
    total_bytes = 0.0
    total_time = 0.0

    if output_callback:
        output_callback(f"Copying {total} package items to {network_path}")
        output_callback(f"Using {n_workers} parallel threads for 10Gbit optimization")

    for idx, item in enumerate(zarr_items, start=1):
        src_path = Path(item["path"])
        dst_path = network_path / item["relative_path"]
        item_type = item.get("item_type", "directory")

        # Some artifact items (e.g. plugin per-label .npy arrays) are built without a
        # precomputed 'size_mb'; the copy stats below must not KeyError on them.
        size_mb = _resolve_item_size_mb(item, src_path)

        if progress_callback:
            progress_callback(idx, total, f"Copying {item['name']}")

        if output_callback:
            output_callback(f"[{idx}/{total}] Copying: {item['name']} ({size_mb:.1f} MB)")

        try:
            if dst_path.exists():
                if overwrite:
                    if dst_path.is_dir():
                        shutil.rmtree(dst_path)
                    else:
                        dst_path.unlink()
                else:
                    if output_callback:
                        output_callback("  SKIPPED (exists)")
                    success_count += 1
                    continue

            start_time = time.time()
            if item_type == "file":
                _copy_single_file(src_path, dst_path)
                file_errors: list[tuple[str, str]]
                files_copied, files_failed, file_errors = 1, 0, []
            else:
                dst_path.mkdir(parents=True, exist_ok=True)
                files_copied, files_failed, file_errors = _parallel_copy_directory(
                    src_path, dst_path, n_workers=n_workers
                )
            elapsed = time.time() - start_time

            # Calculate statistics
            size_bytes = size_mb * 1024 * 1024
            total_bytes += size_bytes
            total_time += elapsed
            speed_mbps = (size_bytes * 8 / 1024 / 1024) / elapsed if elapsed > 0 else 0
            speed_mbs = size_mb / elapsed if elapsed > 0 else 0

            if files_failed == 0:
                success_count += 1
                if output_callback:
                    output_callback(f"  SUCCESS: {files_copied} files ({speed_mbs:.1f} MB/s, {speed_mbps:.0f} Mbps)")
            else:
                failed_items.append((item["name"], f"{files_failed} files failed"))
                if output_callback:
                    output_callback(f"  PARTIAL: {files_copied} copied, {files_failed} failed")

        except Exception as e:
            failed_items.append((item["name"], str(e)))
            logger.error(f"Failed to copy {item['name']}: {e}")
            if output_callback:
                output_callback(f"  FAILED: {e}")

    # Calculate overall statistics
    total_mb = total_bytes / (1024 * 1024)
    avg_speed_mbs = total_mb / total_time if total_time > 0 else 0
    avg_speed_mbps = (total_bytes * 8 / 1024 / 1024) / total_time if total_time > 0 else 0

    summary = {
        "status": "completed",
        "total": total,
        "success": success_count,
        "failed": len(failed_items),
        "failed_items": failed_items,
        "source_dir": str(source_dir),
        "network_path": str(network_path),
        "total_mb": round(total_mb, 2),
        "total_time_sec": round(total_time, 2),
        "avg_speed_mbs": round(avg_speed_mbs, 2),
        "avg_speed_mbps": round(avg_speed_mbps, 2),
        "n_workers": n_workers,
    }

    if output_callback:
        output_callback(f"\nCopy complete: {success_count}/{total} succeeded")
        output_callback(
            f"Total: {total_mb:.1f} MB in {total_time:.1f}s ({avg_speed_mbs:.1f} MB/s, {avg_speed_mbps:.0f} Mbps)"
        )
        if failed_items:
            output_callback(f"Failed items: {[f[0] for f in failed_items]}")

    return summary


def generate_manifest_from_project(
    project_root: str | Path,
    output_path: str | Path,
    format: str = "yaml",
    network_base_path: str | None = None,
    manifest_name: str | None = None,
    include_raw: bool = True,
    include_masks: bool = True,
    include_plugin_outputs: bool = True,
    parameters: dict[str, Any] | None = None,
    output_callback: Callable[[str], None] | None = None,
) -> dict[str, Path]:
    """
    Generate manifests for all zarr outputs in a BFS2 project.

    Scans standard BFS2 output directories (ZarrOut, TRACK_zarr, etc.)
    and generates separate manifests for images and masks.

    Parameters
    ----------
    project_root : str or Path
        BFS2 project root directory
    output_path : str or Path
        Base path for manifest files (without extension)
    format : str
        Output format: 'yaml' or 'csv'
    network_base_path : str, optional
        Network path prefix for zarr locations
    manifest_name : str, optional
        Base name for manifests (defaults to project folder name)
    include_raw : bool
        Include image zarr outputs
    include_masks : bool
        Include mask zarr outputs
    parameters : dict, optional
        Processing parameters to include
    output_callback : callable, optional
        Output callback: fn(message)

    Returns
    -------
    dict[str, Path]
        Dict mapping manifest type to output path
    """
    project_root = Path(project_root)
    output_path = Path(output_path)

    if manifest_name is None:
        manifest_name = project_root.name

    manifests = {}
    ext = ".yaml" if format.lower() == "yaml" else ".csv"

    # Standard BFS2 zarr output locations
    image_dirs = ["ZarrOut", "Raw_zarr", "Denoised_zarr"]
    mask_dirs = ["TRACK_zarr", "segment_zarr", "masks_zarr"]

    # Scan for image zarrs
    if include_raw:
        image_items = []
        for dir_name in image_dirs:
            dir_path = project_root / dir_name
            if dir_path.exists():
                items = scan_zarr_outputs(dir_path, recursive=True)
                for item in items:
                    item["source_dir"] = dir_name
                image_items.extend(items)
                if output_callback:
                    output_callback(f"Found {len(items)} zarr files in {dir_name}")

        if image_items:
            image_manifest_path = output_path.parent / f"{output_path.stem}_image{ext}"
            network_image_path = f"{network_base_path}/images" if network_base_path else None
            actual_image_path = generate_manifest(
                zarr_items=image_items,
                output_path=image_manifest_path,
                format=format,
                network_base_path=network_image_path,
                manifest_name=f"{manifest_name}_image_zarr",
                workflow_name="BFS2 Pipeline",
                parameters=parameters,
            )
            manifests["image"] = actual_image_path
            if output_callback:
                output_callback(f"Generated image manifest: {actual_image_path}")

    # Scan for mask zarrs
    if include_masks:
        mask_items = []
        for dir_name in mask_dirs:
            dir_path = project_root / dir_name
            if dir_path.exists():
                items = scan_zarr_outputs(dir_path, recursive=True)
                for item in items:
                    item["source_dir"] = dir_name
                mask_items.extend(items)
                if output_callback:
                    output_callback(f"Found {len(items)} zarr files in {dir_name}")

        if mask_items:
            mask_manifest_path = output_path.parent / f"{output_path.stem}_mask{ext}"
            network_mask_path = f"{network_base_path}/masks" if network_base_path else None
            actual_mask_path = generate_manifest(
                zarr_items=mask_items,
                output_path=mask_manifest_path,
                format=format,
                network_base_path=network_mask_path,
                manifest_name=f"{manifest_name}_mask_zarr",
                workflow_name="BFS2 Pipeline",
                parameters=parameters,
            )
            manifests["mask"] = actual_mask_path
            if output_callback:
                output_callback(f"Generated mask manifest: {actual_mask_path}")

    # Scan for plugin outputs (both converted zarrs and non-raster file
    # artifacts). Tables, plots, arrays, and metadata are emitted as
    # item_type="file" entries so the combined plugin manifest lists
    # every artifact a plugin produced, not just the TIFFs that went
    # through OME-Zarr conversion.
    if include_plugin_outputs:
        plugin_items = _collect_plugin_output_items(project_root, output_callback)
        if plugin_items:
            plugin_manifest_path = output_path.parent / f"{output_path.stem}_plugin{ext}"
            network_plugin_path = network_base_path
            actual_plugin_path = generate_manifest(
                zarr_items=plugin_items,
                output_path=plugin_manifest_path,
                format=format,
                network_base_path=network_plugin_path,
                manifest_name=f"{manifest_name}_plugin_outputs",
                workflow_name="BFS2 Pipeline",
                parameters=parameters,
            )
            manifests["plugin"] = actual_plugin_path
            if output_callback:
                output_callback(f"Generated plugin manifest: {actual_plugin_path}")

    return manifests


def _collect_plugin_output_items(
    project_root: Path,
    output_callback: Callable[[str], None] | None = None,
) -> list[dict[str, Any]]:
    """Inventory plugin outputs: converted zarrs + non-raster artifact files."""
    from bfs2.postprocessing.plugin_manifest import discover_plugin_outputs

    items: list[dict[str, Any]] = []

    # Zarrs already produced from plugin images/ and labels/ folders by
    # the OME-Zarr pass. These live under ZarrOut/plugin_output/<slug>/...
    zarr_plugin_root = project_root / "ZarrOut" / "plugin_output"
    if zarr_plugin_root.is_dir():
        for plugin_zarr_dir in sorted(zarr_plugin_root.iterdir()):
            if not plugin_zarr_dir.is_dir():
                continue
            plugin_id = plugin_zarr_dir.name
            for zarr_item in scan_zarr_outputs(plugin_zarr_dir, recursive=True):
                zarr_item["artifact_group"] = plugin_id
                zarr_item["manifest_location_name"] = f"{plugin_id}/{zarr_item['relative_path']}"
                # Re-base relative_path to project_root so copy_to_network puts
                # these under ZarrOut/plugin_output/... at the destination too.
                zarr_path = Path(zarr_item["path"])
                try:
                    zarr_item["relative_path"] = zarr_path.relative_to(project_root).as_posix()
                except ValueError:
                    pass
                items.append(zarr_item)

    # Non-raster artifacts: tables, plots, arrays, metadata. Include any
    # per-plugin manifest.json too so a downstream tool can reconstruct
    # the full inventory even if it only consumes this combined manifest.
    entries = discover_plugin_outputs(project_root)
    for entry in entries:
        if entry["kind"] in ("images", "labels"):
            continue  # handled by the zarr pass above
        plugin_id = entry["plugin_id"]
        for file_path in entry["files"]:
            try:
                rel_path = file_path.relative_to(project_root).as_posix()
            except ValueError:
                rel_path = file_path.name
            try:
                size_bytes = file_path.stat().st_size
            except OSError:
                size_bytes = 0
            items.append(
                {
                    "name": file_path.stem,
                    "path": str(file_path),
                    "relative_path": rel_path,
                    "size_mb": round(size_bytes / (1024 * 1024), 4),
                    "item_type": "file",
                    "artifact_group": plugin_id,
                    "manifest_location_name": f"{plugin_id}/{entry['kind']}/{file_path.name}",
                }
            )

    # Include per-plugin manifest.json files if present.
    plugin_output_root = project_root / "plugin_output"
    if plugin_output_root.is_dir():
        for plugin_dir in sorted(plugin_output_root.iterdir()):
            if not plugin_dir.is_dir():
                continue
            mf = plugin_dir / "manifest.json"
            if not mf.is_file():
                continue
            try:
                rel_path = mf.relative_to(project_root).as_posix()
            except ValueError:
                rel_path = mf.name
            size_bytes = mf.stat().st_size
            items.append(
                {
                    "name": f"{plugin_dir.name}_manifest",
                    "path": str(mf),
                    "relative_path": rel_path,
                    "size_mb": round(size_bytes / (1024 * 1024), 4),
                    "item_type": "file",
                    "artifact_group": plugin_dir.name,
                    "manifest_location_name": f"{plugin_dir.name}/manifest.json",
                }
            )

    if output_callback and items:
        output_callback(f"Found {len(items)} plugin artifact(s) across ZarrOut + plugin_output")
    return items
