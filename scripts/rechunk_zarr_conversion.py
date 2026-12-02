"""
rechunk_zarr_conversion.py

Reads one or more local OME-Zarr v3 stores from the AICS filesystem,
merges them along the channel axis, and rewrites as a single OME-Zarr v3
with:
  - Proper pyramid levels (Z, Y, X downsampled by 2x each level)
  - Proper chunking targeting 16 MB per chunk with whole YX planes
  - Optional sharding (disabled by default)

Each source zarr contributes one or more channels to the combined output.
Sources must share the same (T, Z, Y, X) dimensions; they are stacked
along C. All data is always 5D TCZYX.

Uses zarr 3.x to read directly from the filesystem (paths like
/allen/aics/...) and bioio_ome_zarr.writers.OMEZarrWriter to write
the output — same writer as 3D_lumenoids_zarr_conversion.py.

Usage:
    RECHUNK_OUTPUT_PATH=/path/to/combined.ome.zarr python rechunk_zarr_conversion.py

RECHUNK_OUTPUT_PATH is required: an existing store at that path is removed and replaced.
"""

import json
import math
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from queue import Queue
from threading import Thread

import numpy as np
import zarr
from bioio_ome_zarr.writers import Channel, OMEZarrWriter
from tqdm import tqdm
from zarr.codecs import BloscCodec

# ============================================================
# Configuration
# ============================================================

# Each source is a dict with:
#   "path":          filesystem path to the .ome.zarr
#   "channel_label": label for the channel(s) from this source
SOURCES = [
    {
        "path": "/allen/aics/lumenoid/bfs_workflow_outputs/Project_Lattice_H2B_488/Project_lattice/S0/FixedOffsetCorrected_Denoised_Crop_3d_flows_tracked/20260206_AICS61_H2Blumenoid_4stacks_48hr_concatenated_S0.zarr",
        "channel_label": "nuclei_segmentation",
    },
    {
        "path": "/allen/aics/lumenoid/bfs_workflow_outputs/Project_Lattice_H2B_488/Project_lattice/S0/FixedOffsetCorrected_Denoised_Crop/20260206_AICS61_H2Blumenoid_4stacks_48hr_concatenated_S0.zarr",
        "channel_label": "raw_nuc",
    },
]

# Output path for the combined rechunked zarr (required; an existing store there is replaced)
OUTPUT_PATH = os.environ.get("RECHUNK_OUTPUT_PATH", "")

MEM_TARGET_BYTES = 16 * 1024 * 1024  # 16 MB per chunk
USE_SHARDING = False  # Set to True to enable sharding
USE_COMPRESSION = True  # Set to False for no compression (faster writes)
PREFETCH_AHEAD = 2  # timepoints to read ahead while writing
READ_WORKERS = 4  # threads for parallel source reads within a timepoint


# ============================================================
# Read source metadata from zarr.json files
# ============================================================


def read_source_metadata(source_path: str) -> dict:
    """Parse the root zarr.json and per-level zarr.json to extract
    shape, dtype, channels, physical pixel sizes, and level info.
    Always returns shapes as 5D TCZYX."""

    root_json_path = os.path.join(source_path, "zarr.json")
    with open(root_json_path) as f:
        root_meta = json.load(f)

    attrs = root_meta.get("attributes", {})
    ome = attrs.get("ome", {})
    multiscales = ome["multiscales"][0]
    omero = ome.get("omero", {})

    # Extract channel info
    channels_meta = omero.get("channels", [])

    # Build axis name list to understand dimension order
    axes = multiscales.get("axes", [])
    axis_names = [a["name"] for a in axes]

    # Extract per-level metadata
    datasets = multiscales["datasets"]
    levels = []
    for ds in datasets:
        level_path = os.path.join(source_path, ds["path"], "zarr.json")
        with open(level_path) as f:
            level_meta = json.load(f)
        scale = [1.0] * 5
        for t in ds.get("coordinateTransformations", []):
            if t["type"] == "scale":
                scale = t["scale"]

        raw_shape = tuple(level_meta["shape"])
        raw_chunks = tuple(level_meta["chunk_grid"]["configuration"]["chunk_shape"])

        # Normalize to 5D TCZYX if needed
        shape_5d = _normalize_to_5d(raw_shape, axis_names)
        chunk_5d = _normalize_to_5d(raw_chunks, axis_names)
        scale_5d = _normalize_scale_to_5d(scale, axis_names)

        levels.append(
            {
                "path": ds["path"],
                "shape": shape_5d,
                "dtype": np.dtype(level_meta["data_type"]),
                "chunk_shape": chunk_5d,
                "scale": scale_5d,
                "meta": level_meta,
            }
        )

    return {
        "root_meta": root_meta,
        "channels": channels_meta,
        "levels": levels,
        "multiscales": multiscales,
        "axis_names": axis_names,
    }


def _normalize_to_5d(shape: tuple[int, ...], axis_names: list[str]) -> tuple[int, ...]:
    """Pad shape to 5D TCZYX by inserting size-1 dims for missing axes."""
    # Map axis names to positions
    dim_map = {}
    for i, name in enumerate(axis_names):
        dim_map[name] = shape[i] if i < len(shape) else 1

    return (
        dim_map.get("t", 1),
        dim_map.get("c", 1),
        dim_map.get("z", 1),
        dim_map.get("y", 1),
        dim_map.get("x", 1),
    )


def _normalize_scale_to_5d(scale: list[float], axis_names: list[str]) -> list[float]:
    """Pad scale to 5D TCZYX."""
    dim_map = {}
    for i, name in enumerate(axis_names):
        dim_map[name] = scale[i] if i < len(scale) else 1.0

    return [
        dim_map.get("t", 1.0),
        dim_map.get("c", 1.0),
        dim_map.get("z", 1.0),
        dim_map.get("y", 1.0),
        dim_map.get("x", 1.0),
    ]


def _normalize_array_to_tczyx(arr: np.ndarray, axis_names: list[str]) -> np.ndarray:
    """Reshape ``arr`` from its native axis order into 5D TCZYX.

    Axes named in ``axis_names`` are moved to their canonical positions;
    missing axes are added as size-1 dimensions. Falls back to the input
    array when ``axis_names`` already happens to be ``["t","c","z","y","x"]``.
    Needed because individual sources on disk may be stored as ``CZYX``,
    ``ZYX``, or any other axis order even when our combined output is 5D
    TCZYX.
    """
    names = [n.lower() for n in axis_names]
    if names == ["t", "c", "z", "y", "x"]:
        return arr

    # Reorder present axes into T, C, Z, Y, X (skipping axes not in names).
    canonical = ["t", "c", "z", "y", "x"]
    present = [a for a in canonical if a in names]
    source_positions = [names.index(a) for a in present]
    target_positions = list(range(len(present)))
    reordered = np.moveaxis(arr, source_positions, target_positions)

    # Insert size-1 axes for any missing dims.
    shape_iter = iter(reordered.shape)
    new_shape: list[int] = []
    for axis in canonical:
        if axis in present:
            new_shape.append(next(shape_iter))
        else:
            new_shape.append(1)
    return reordered.reshape(tuple(new_shape))


# ============================================================
# Pyramid / chunking helpers (same pattern as other scripts)
# ============================================================


def compute_level_shapes(
    shape: tuple[int, ...],
) -> tuple[tuple[int, ...], ...]:
    """Downsample Z, Y, X by 2x each level until < 2048*2048 or 8 levels.

    Uses ceil division to match :func:`downsample_zyx`, which slices with
    ``::factor`` (ceil semantics). Floor division would produce level
    shapes smaller than the actual downsampled arrays for odd-sized
    dimensions and trip a shape-mismatch error in the writer.
    """
    level_shapes = [shape]
    done = False
    while not done:
        last = level_shapes[-1]
        new_shape = (
            last[0],
            last[1],
            max(1, math.ceil(last[2] / 2)),
            max(1, math.ceil(last[3] / 2)),
            max(1, math.ceil(last[4] / 2)),
        )
        xyz = math.prod(new_shape[2:])
        if xyz < 2048 * 2048 or len(level_shapes) >= 8 or new_shape == last:
            done = True
        else:
            level_shapes.append(new_shape)
    return tuple(level_shapes)


def chunk_shape_yx_from_memory_target(
    shape: tuple[int, ...],
    dtype: str | np.dtype,
    memory_target_bytes: int = MEM_TARGET_BYTES,
) -> tuple[int, ...]:
    """Chunk shape: full YX planes, as many Z planes as fit in memory target."""
    plane_size = shape[-2] * shape[-1]
    plane_size_bytes = plane_size * np.dtype(dtype).itemsize
    n_planes = max(1, memory_target_bytes // plane_size_bytes)
    return (1, 1, max(1, min(shape[-3], n_planes)), shape[-2], shape[-1])


def compute_chunk_shapes(
    level_shapes: tuple[tuple[int, ...], ...],
    dtype: np.dtype,
) -> tuple[tuple[int, ...], ...]:
    return tuple(chunk_shape_yx_from_memory_target(s, dtype) for s in level_shapes)


def compute_shard_shapes(
    level_shapes: tuple[tuple[int, ...], ...],
    chunk_shapes: tuple[tuple[int, ...], ...],
) -> tuple[tuple[int, ...], ...]:
    """One shard = 1 timepoint, all C, all Z, all Y, all X.
    Each dimension is rounded up to the nearest chunk multiple."""

    def _round_up(val: int, multiple: int) -> int:
        return math.ceil(val / multiple) * multiple

    shards = []
    for ls, cs in zip(level_shapes, chunk_shapes):
        shards.append(
            (
                cs[0],
                _round_up(ls[1], cs[1]),
                _round_up(ls[2], cs[2]),
                _round_up(ls[3], cs[3]),
                _round_up(ls[4], cs[4]),
            )
        )
    return tuple(shards)


def compute_scales(
    level_shapes: tuple[tuple[int, ...], ...],
) -> tuple[tuple[float, ...], ...]:
    """Scale factors for each level relative to level 0 (skip level 0)."""
    shape0 = level_shapes[0]
    scales = []
    for curr in level_shapes[1:]:
        scale = tuple(curr[j] / shape0[j] for j in range(len(curr)))
        scales.append(scale)
    return tuple(scales)


def downsample_zyx(data: np.ndarray, factor: int) -> np.ndarray:
    """Nearest-neighbor downsample on Z, Y, X axes by integer factor."""
    return data[..., ::factor, ::factor, ::factor]


# ============================================================
# Main conversion
# ============================================================


def main():
    if not OUTPUT_PATH:
        raise SystemExit(
            "Set RECHUNK_OUTPUT_PATH to the .ome.zarr path to write (an existing store there is replaced)."
        )

    # --- Read metadata from all sources ---
    print("Reading source metadata...")
    all_meta = []
    src_arrays = []
    total_channels = 0

    for i, src in enumerate(SOURCES):
        src_path = src["path"]
        print(f"\n  Source {i}: {src_path}")
        meta = read_source_metadata(src_path)
        all_meta.append(meta)

        lvl0 = meta["levels"][0]
        print(f"    Shape (5D TCZYX): {lvl0['shape']}  dtype: {lvl0['dtype']}")
        print(f"    Scale: {lvl0['scale']}")
        print(f"    Source levels: {len(meta['levels'])}")
        print(f"    Source chunks: {lvl0['chunk_shape']}")

        # Open zarr for reading
        store = zarr.open_group(src_path, mode="r")
        arr = store["0"]
        src_arrays.append(arr)
        print(f"    Zarr array shape: {arr.shape}  dtype: {arr.dtype}")

        # Count channels from this source
        src_c = lvl0["shape"][1]  # C dim in 5D TCZYX
        total_channels += src_c

    # Validate: all sources must have same T, Z, Y, X
    ref = all_meta[0]["levels"][0]
    ref_shape = ref["shape"]
    ref_dtype = ref["dtype"]
    for i, m in enumerate(all_meta[1:], 1):
        other = m["levels"][0]["shape"]
        # Compare T, Z, Y, X (skip C at index 1)
        if (ref_shape[0], ref_shape[2], ref_shape[3], ref_shape[4]) != (other[0], other[2], other[3], other[4]):
            raise ValueError(f"Shape mismatch in T/Z/Y/X: source 0 has {ref_shape}, source {i} has {other}")
        if m["levels"][0]["dtype"] != ref_dtype:
            # Fail fast instead of silently narrowing/truncating into
            # ref_dtype during the channel_data[...] = raw assignment.
            raise ValueError(
                f"dtype mismatch: source 0 has {ref_dtype}, "
                f"source {i} has {m['levels'][0]['dtype']}. "
                f"Rechunking requires all sources to share one dtype — convert "
                f"sources explicitly before running this script."
            )

    n_t = ref_shape[0]
    z_dim = ref_shape[2]
    y_dim = ref_shape[3]
    x_dim = ref_shape[4]

    # Combined output shape: (T, C_total, Z, Y, X)
    output_shape = (n_t, total_channels, z_dim, y_dim, x_dim)

    # Physical pixel size from first source's scale
    src_scale = ref["scale"]
    physical_pixel_size = (
        src_scale[0],  # T
        1.0,  # C (always 1.0)
        src_scale[2],  # Z
        src_scale[3],  # Y
        src_scale[4],  # X
    )

    print(f"\n{'=' * 60}")
    print(f"Combined output shape (TCZYX): {output_shape}")
    print(f"  T={n_t}  C={total_channels}  Z={z_dim}  Y={y_dim}  X={x_dim}")
    print(f"  Physical pixel size (T,C,Z,Y,X): {physical_pixel_size}")

    # --- Compute new pyramid ---
    level_shapes = compute_level_shapes(output_shape)
    chunk_shapes = compute_chunk_shapes(level_shapes, ref_dtype)
    shard_shapes = compute_shard_shapes(level_shapes, chunk_shapes) if USE_SHARDING else None
    scales = compute_scales(level_shapes)

    print(f"\nSharding: {'ENABLED' if USE_SHARDING else 'DISABLED'}")
    print(f"Compression: {'ENABLED (zstd)' if USE_COMPRESSION else 'DISABLED'}")
    print(f"Pyramid ({len(level_shapes)} levels):")
    for i, (ls, cs) in enumerate(zip(level_shapes, chunk_shapes)):
        ss_str = f"  shard={shard_shapes[i]}" if shard_shapes else ""
        print(f"  Level {i}: shape={ls}  chunks={cs}{ss_str}")

    # --- Prepare output ---
    # Write into a sibling ".tmp" path and rename on success. A failure
    # mid-conversion on these large stores would otherwise leave a
    # half-populated OME-Zarr at OUTPUT_PATH that readers can't tell
    # apart from a real output.
    if os.path.exists(OUTPUT_PATH):
        print(f"\nRemoving existing output: {OUTPUT_PATH}")
        shutil.rmtree(OUTPUT_PATH, ignore_errors=True)
        time.sleep(0.5)

    os.makedirs(os.path.dirname(OUTPUT_PATH) or ".", exist_ok=True)

    tmp_output_path = OUTPUT_PATH + ".tmp"
    if os.path.exists(tmp_output_path):
        shutil.rmtree(tmp_output_path, ignore_errors=True)

    # Build Channel list from source configs
    # Channel() requires both label and color
    default_colors = ["#FF0000", "#00FF00", "#0000FF", "#FFFF00", "#FF00FF", "#00FFFF"]
    channels = []
    for i, src in enumerate(SOURCES):
        src_c = all_meta[i]["levels"][0]["shape"][1]  # number of C in this source
        if src_c == 1:
            # Single channel source — use the config label
            label = src.get("channel_label", f"channel_{len(channels)}")
            color = default_colors[len(channels) % len(default_colors)]
            channels.append(Channel(label=label, color=color))
        else:
            # Multi-channel source — use source metadata or generate defaults
            src_ch_meta = all_meta[i]["channels"]
            for ci in range(src_c):
                if ci < len(src_ch_meta):
                    label = src_ch_meta[ci].get("label", f"channel_{len(channels)}")
                    color = src_ch_meta[ci].get("color", default_colors[len(channels) % len(default_colors)])
                    if not color.startswith("#"):
                        color = f"#{color}"
                else:
                    label = f"channel_{len(channels)}"
                    color = default_colors[len(channels) % len(default_colors)]
                channels.append(Channel(label=label, color=color))

    compressor = BloscCodec(cname="zstd", clevel=3) if USE_COMPRESSION else None

    print("\nInitializing OMEZarrWriter...")
    print(f"  Output (staging): {tmp_output_path}")
    print(f"  Final target:     {OUTPUT_PATH}")
    print(f"  Channels: {[ch.label for ch in channels]}")

    writer = OMEZarrWriter(
        store=tmp_output_path,
        shape=output_shape,
        dtype=ref_dtype,
        chunk_shape=chunk_shapes,
        # shard_factor=shard_shapes,
        scale=scales,
        compressor=compressor,
        physical_pixel_size=physical_pixel_size,
        channels=channels,
    )

    # Force initialization to access zarr arrays directly (3D_lumenoids pattern)
    writer._initialize()
    zarr_arrays = writer.datasets

    print(f"Initialized {len(zarr_arrays)} pyramid levels:")
    for i, arr in enumerate(zarr_arrays):
        print(f"  Level {i}: shape={arr.shape} chunks={arr.chunks}")

    # --- Build channel mapping: which source provides which C indices ---
    # Each source contributes src_c channels starting at c_offset. We also
    # capture each source's native axis order so ``_read_one_source`` can
    # normalise slices into TCZYX regardless of how the source is stored.
    source_channel_map = []  # list of (src_index, src_array, c_start, src_c, axis_names)
    c_offset = 0
    for i, _src in enumerate(SOURCES):
        src_c = all_meta[i]["levels"][0]["shape"][1]
        source_channel_map.append((i, src_arrays[i], c_offset, src_c, all_meta[i]["axis_names"]))
        c_offset += src_c

    # --- Pipelined read + write ---
    # A background thread reads sources in parallel and fills a queue;
    # the main thread consumes and writes.  This overlaps I/O.
    total_start = time.time()
    prefetch_q: Queue = Queue(maxsize=PREFETCH_AHEAD)
    errors: list[Exception] = []

    def _read_one_source(args):
        """Read a single source for timepoint t. Runs in thread pool.

        Normalises the raw array into TCZYX regardless of the source's
        on-disk axis order, then drops the singleton T axis since we
        already selected a specific timepoint upstream.
        """
        src_idx, src_arr, c_start, src_c, axis_names, t = args
        names_lower = [n.lower() for n in axis_names]
        # Index into the T axis directly when it exists; otherwise the whole
        # array represents one timepoint.
        if "t" in names_lower:
            t_pos = names_lower.index("t")
            # Build a slicer that picks index t on the T axis and : on all others.
            slicer = [slice(None)] * src_arr.ndim
            slicer[t_pos] = t
            raw = np.asarray(src_arr[tuple(slicer)])
            axes_after = [n for n in axis_names if n.lower() != "t"]
        else:
            raw = np.asarray(src_arr)
            axes_after = list(axis_names)
        # Promote the slice back into 5D TCZYX (T will be size-1 after the slice)
        # and drop the T axis so downstream code can treat it as (C, Z, Y, X).
        normalised = _normalize_array_to_tczyx(raw, ["t", *axes_after])
        czyx = normalised[0]
        return (c_start, src_c, czyx)

    def prefetch_worker():
        """Background thread: read all sources for each timepoint and enqueue."""
        try:
            for t in range(n_t):
                channel_data = np.empty((total_channels, z_dim, y_dim, x_dim), dtype=ref_dtype)
                # Read all sources in parallel
                tasks = [
                    (src_idx, src_arr, c_start, src_c, axis_names, t)
                    for src_idx, src_arr, c_start, src_c, axis_names in source_channel_map
                ]
                with ThreadPoolExecutor(max_workers=READ_WORKERS) as pool:
                    for c_start, src_c, raw in pool.map(_read_one_source, tasks):
                        if raw.ndim == 4:
                            channel_data[c_start : c_start + src_c] = raw
                        elif raw.ndim == 3:
                            channel_data[c_start] = raw
                        else:
                            raise ValueError(f"Unexpected ndim={raw.ndim} at T={t}. Expected 3 or 4 after T-indexing.")
                prefetch_q.put((t, channel_data))
        except Exception as e:
            errors.append(e)
            prefetch_q.put(None)  # sentinel

    prefetch_thread = Thread(target=prefetch_worker, daemon=True)
    prefetch_thread.start()

    print(
        f"\nProcessing {n_t} timepoints ({total_channels} channels, "
        f"prefetch={PREFETCH_AHEAD}, read_workers={READ_WORKERS})..."
    )
    pbar = tqdm(total=n_t, desc="Rechunking", unit="tp")

    try:
        for _ in range(n_t):
            item = prefetch_q.get()
            if item is None:
                break
            t, channel_data = item
            t0 = time.time()

            # Write each pyramid level
            for lvl, zarr_arr in enumerate(zarr_arrays):
                if lvl == 0:
                    zarr_arr[t] = channel_data
                else:
                    zarr_arr[t] = downsample_zyx(channel_data, 2**lvl)

            t_write = time.time()
            pbar.update(1)

            if t < 3 or t % 25 == 0:
                elapsed = time.time() - total_start
                tp_per_s = (t + 1) / elapsed if elapsed > 0 else 0
                eta = (n_t - t - 1) / tp_per_s if tp_per_s > 0 else 0
                pbar.write(
                    f"  T{t:03d}: write={t_write - t0:.1f}s  avg={elapsed / (t + 1):.1f}s/tp  ETA={eta / 60:.0f}m"
                )

            del channel_data

        pbar.close()
        prefetch_thread.join(timeout=30)

        if errors:
            print(f"\nERROR during prefetch: {errors[0]}")
            raise errors[0]

        # All timepoints written successfully — atomically rename staging to final.
        os.replace(tmp_output_path, OUTPUT_PATH)
    except BaseException:
        # Any failure (including KeyboardInterrupt) leaves OUTPUT_PATH
        # untouched and discards the partial staging directory so the next
        # run starts clean.
        pbar.close()
        print(f"\nAborted — removing staging directory: {tmp_output_path}")
        shutil.rmtree(tmp_output_path, ignore_errors=True)
        raise

    elapsed = time.time() - total_start
    print(f"\nDone! {n_t} timepoints × {total_channels} channels in {elapsed:.0f}s ({elapsed / max(n_t, 1):.1f}s/tp)")
    print(f"Output: {os.path.abspath(OUTPUT_PATH)}")


if __name__ == "__main__":
    main()
