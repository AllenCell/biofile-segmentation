"""
OME-Zarr Converter for BFS2

Fast, tile-aligned converter for folders of TIFF/ND2/CZI into OME-Zarr (NGFF),
optimized for 3D segmentation (Cellpose 3DFlow, BFS 2.0).

Key Features
------------
- Recursively scans folders for image files and converts each to `.zarr`
- Handles single/multi-channel stacks with optional timepoints
- Timelapse mode: combines files by timepoint pattern into single zarr
- Chunking matches GPU tiles: default (1,1,64,1024,1024) for (T,C,Z,Y,X)
- Blosc(Zstd, BITSHUFFLE) compression for fast read/write
- Parallel processing with configurable workers
- Lazy reads using tifffile.aszarr() + dask for huge TIFFs
- Zarr v2 format for maximum tool compatibility

Performance Tips
----------------
- NVMe SSDs: workers 8-12 (overlapping I/O smooths bursty writes)
- SATA SSDs: workers 4-6
- HDDs: workers 2 max
- Thread tuning: 1.5-2.5x CPU threads for I/O overlap
- Compression level 1 for speed, 2-3 for better compression

Dependencies
------------
pip install dask zarr numcodecs tifffile
pip install bioio bioio-nd2 bioio-czi  # For ND2/CZI files
"""

from __future__ import annotations

import gc
import logging
import os
import re
import shutil
import time
import traceback
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

import dask
import dask.array as da
import numcodecs
import numpy as np
import zarr

from .nvcomp_codec import HAVE_NVCOMP, NvcompZstdCompat

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

# Optional: BioIO for ND2/CZI
HAVE_BIOIO = True
try:
    from bioio import BioImage
except ImportError:
    HAVE_BIOIO = False
    logger.warning("bioio not available; ND2/CZI will use TIFF path")


def _configure_thread_env(blosc_threads: int = 1) -> None:
    """Keep nested native threading from fighting Dask chunk parallelism."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    os.environ["BLOSC_NTHREADS"] = str(max(1, int(blosc_threads)))


def _store_dask_array(source: da.Array, target: zarr.Array, threads: int) -> None:
    """Write chunks in parallel without serializing the entire store call."""
    with dask.config.set({
        "scheduler": "threads",
        "num_workers": int(max(1, threads)),
        "optimization.fuse.active": True,
    }):
        da.store(source, target, lock=False, compute=True)


def _align_down(value: int, step: int, minimum: int = 1) -> int:
    """Round down to a useful chunk boundary without dropping below minimum."""
    if value <= minimum:
        return minimum
    return max(minimum, (value // step) * step)


def resolve_chunk_shape(
    shape_5d: tuple[int, int, int, int, int],
    dtype: np.dtype,
    chunk_mode: str,
    xy_chunk: int,
    z_chunk: int,
    target_chunk_mb: int = 32,
) -> tuple[int, int, int, int, int]:
    """Resolve a practical chunk tuple for the given array shape."""
    t, c, z, y, x = shape_5d
    chunk_mode = str(chunk_mode or "fixed").strip().lower()

    if chunk_mode != "auto":
        return (
            1,
            1,
            min(int(z_chunk), z),
            min(int(xy_chunk), y),
            min(int(xy_chunk), x),
        )

    itemsize = max(1, np.dtype(dtype).itemsize)
    target_bytes = max(1, int(target_chunk_mb)) * 1024 * 1024
    target_voxels = max(1, target_bytes // itemsize)
    volume_voxels = max(1, z * y * x)

    if volume_voxels <= target_voxels:
        return (1, 1, z, y, x)

    if y * x <= target_voxels:
        chunk_y = y
        chunk_x = x
        chunk_z = max(1, min(z, target_voxels // max(1, chunk_y * chunk_x)))
        chunk_z = _align_down(chunk_z, 4, minimum=1)
        return (1, 1, min(z, chunk_z), chunk_y, chunk_x)

    side = int(target_voxels ** 0.5)
    side = min(side, y, x)
    side = _align_down(side, 64, minimum=min(y, x, 64))
    chunk_y = min(y, max(64, side)) if y >= 64 else y
    chunk_x = min(x, max(64, side)) if x >= 64 else x

    plane_voxels = max(1, chunk_y * chunk_x)
    chunk_z = max(1, min(z, target_voxels // plane_voxels))
    if chunk_z > 1:
        chunk_z = _align_down(chunk_z, 4, minimum=1)

    return (1, 1, min(z, chunk_z), chunk_y, chunk_x)


def _normalize_nvcomp_devices(nvcomp_devices: str | list[int] | tuple[int, ...] | None) -> list[int]:
    """Parse nvCOMP device selection into a normalized device-id list."""
    if nvcomp_devices is None:
        return [0]
    if isinstance(nvcomp_devices, str):
        tokens = [tok.strip() for tok in nvcomp_devices.split(",") if tok.strip()]
        return [int(tok) for tok in tokens] if tokens else [0]
    return [int(device) for device in nvcomp_devices] or [0]


def _set_nvcomp_device(device_id: int | None) -> None:
    """Bind the current process to one nvCOMP device selection."""
    if device_id is None:
        os.environ.pop("BFS2_NVCOMP_DEVICE_ID", None)
    else:
        os.environ["BFS2_NVCOMP_DEVICE_ID"] = str(int(device_id))


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def parse_index_list(spec: str | None) -> list[int] | None:
    """
    Parse comma-separated index list or range.

    Parameters
    ----------
    spec : str or None
        Index specification like '0,2,5' or '0-3' or 'all'

    Returns
    -------
    list[int] or None
        List of indices, or None for 'all'/None

    Examples
    --------
    >>> parse_index_list('0,2,5')
    [0, 2, 5]
    >>> parse_index_list('0-3')
    [0, 1, 2, 3]
    >>> parse_index_list('all')
    None
    """
    if spec is None:
        return None
    spec = str(spec).strip().lower()
    if spec in ("all", ""):
        return None

    indices: list[int] = []
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if "-" in tok:
            a, b = tok.split("-", 1)
            indices.extend(range(int(a), int(b) + 1))
        else:
            indices.append(int(tok))
    return indices


def parse_ome_sizes(ome_xml: str) -> tuple[int | None, ...]:
    """
    Extract dimension sizes from OME-XML metadata.

    Parameters
    ----------
    ome_xml : str
        OME-XML string from TIFF metadata

    Returns
    -------
    tuple
        (SizeX, SizeY, SizeZ, SizeC, SizeT, DimensionOrder)
    """
    def find_int(tag: str) -> int | None:
        m = re.search(fr'{tag}="(\d+)"', ome_xml)
        return int(m.group(1)) if m else None

    sx = find_int("SizeX")
    sy = find_int("SizeY")
    sz = find_int("SizeZ")
    sc = find_int("SizeC")
    st = find_int("SizeT")
    mo = re.search(r'DimensionOrder="([A-Z]{5})"', ome_xml)
    order = mo.group(1) if mo else None
    return sx, sy, sz, sc, st, order


def bioimage_to_dask(path: str) -> tuple[da.Array, tuple[str, ...]]:
    """
    Load ND2/CZI via BioImage and return dask array with dimension labels.

    Parameters
    ----------
    path : str
        Path to ND2 or CZI file

    Returns
    -------
    tuple
        (dask_array, dimension_tuple) e.g., (darr, ('t', 'c', 'z', 'y', 'x'))
    """
    img = BioImage(path)

    if hasattr(img, "xarray_dask_data"):
        xa = img.xarray_dask_data
        darr = xa.data
        dims = tuple(xa.dims)
    elif hasattr(img, "xarray_data"):
        xa = img.xarray_data
        darr = xa.data
        if not isinstance(darr, da.Array):
            darr = da.from_array(darr, chunks="auto")
        dims = tuple(xa.dims)
    elif hasattr(img, "dask_data"):
        darr = img.dask_data
        nd = darr.ndim
        if nd == 5:
            dims = ("t", "c", "z", "y", "x")
        elif nd == 4:
            dims = ("c", "z", "y", "x")
        elif nd == 3:
            dims = ("z", "y", "x")
        elif nd == 2:
            darr = darr[None, ...]
            dims = ("z", "y", "x")
        else:
            raise ValueError(f"Unsupported array rank from BioIO: ndim={nd}")
    else:
        raise AttributeError("BioImage has no dask-compatible data attribute")

    if len(dims) != darr.ndim:
        raise ValueError(f"Dims mismatch: {len(dims)} labels != ndim {darr.ndim}")

    return darr, dims


def tiff_to_dask(path: str, lazy: bool = True) -> tuple[da.Array, tuple[str, ...]]:
    """
    Load TIFF file using tifffile with optional lazy loading.

    Parameters
    ----------
    path : str
        Path to TIFF file
    lazy : bool
        If True, use lazy loading (memory efficient for large files)
        If False, load immediately (more reliable but uses more memory)

    Returns
    -------
    tuple
        (dask_array, dimension_tuple)
    """
    import tifffile

    # Get metadata first
    with tifffile.TiffFile(path) as tf:
        ome_xml = tf.ome_metadata or ""
        shape = tf.series[0].shape if tf.series else tf.pages[0].shape
        file_dtype = tf.series[0].dtype if tf.series else tf.pages[0].dtype

    sx, sy, sz, sc, st, order = parse_ome_sizes(ome_xml)

    # Determine dimensions based on shape
    nd = len(shape)
    if nd == 3:
        dims = ("z", "y", "x")
        final_shape = shape
    elif nd == 2:
        dims = ("z", "y", "x")
        final_shape = (1,) + shape
    else:
        # Try squeezing
        squeezed = tuple(s for s in shape if s > 1)
        if len(squeezed) == 2:
            dims = ("z", "y", "x")
            final_shape = (1,) + squeezed
        elif len(squeezed) == 3:
            dims = ("z", "y", "x")
            final_shape = squeezed
        else:
            raise ValueError(f"Unsupported TIFF shape {shape} for {path}")

    if lazy:
        darr = _lazy_tiff_volume_to_dask(
            path,
            shape=final_shape,
            dtype=file_dtype,
            chunks_zyx=None,
        )
    else:
        # Immediate loading
        data = tifffile.imread(path)
        data = _normalize_tiff_volume(data)
        darr = da.from_array(data, chunks=data.shape)

    return darr, dims


def get_tiff_metadata(path: str) -> tuple[tuple[int, ...], np.dtype, str]:
    """
    Get TIFF metadata without loading data.

    Returns (shape, dtype, ome_xml)
    """
    import tifffile

    with tifffile.TiffFile(path) as tf:
        ome_xml = tf.ome_metadata or ""
        shape = tf.series[0].shape if tf.series else tf.pages[0].shape
        file_dtype = tf.series[0].dtype if tf.series else tf.pages[0].dtype

    # Normalize to 3D
    if len(shape) == 2:
        shape = (1,) + shape
    elif len(shape) > 3:
        squeezed = tuple(s for s in shape if s > 1)
        if len(squeezed) == 2:
            shape = (1,) + squeezed
        elif len(squeezed) == 3:
            shape = squeezed

    return shape, file_dtype, ome_xml


def _normalize_tiff_volume(data: np.ndarray) -> np.ndarray:
    """Normalize TIFF data to a plain (Z, Y, X) volume view."""
    if data.ndim == 2:
        return data[None, ...]
    if data.ndim > 3:
        data = np.squeeze(data)
        if data.ndim == 2:
            return data[None, ...]
    return data


def _lazy_tiff_volume_to_dask(
    path: str,
    shape: tuple[int, int, int],
    dtype: np.dtype,
    chunks_zyx: tuple[int, int, int] | None = None,
) -> da.Array:
    """Prefer chunked memmap-backed reads; fall back to delayed full-volume reads."""
    import tifffile

    if chunks_zyx is not None:
        chunks_zyx = tuple(min(int(chunk), int(size)) for chunk, size in zip(chunks_zyx, shape, strict=False))

    try:
        mm = tifffile.memmap(path)
        mm = _normalize_tiff_volume(mm)
        arr = da.from_array(mm, chunks=chunks_zyx or mm.shape, asarray=False, fancy=False)
        if arr.dtype != dtype:
            arr = arr.astype(dtype)
        return arr
    except Exception:
        def _load() -> np.ndarray:
            data = tifffile.imread(path)
            data = _normalize_tiff_volume(data)
            if data.dtype != dtype:
                data = data.astype(dtype)
            return data

        delayed_data = dask.delayed(_load)()
        arr = da.from_delayed(delayed_data, shape=shape, dtype=dtype)
        if chunks_zyx is not None and chunks_zyx != shape:
            arr = arr.rechunk(chunks_zyx)
        return arr


def subset_axes(
    darr: da.Array,
    dims: tuple[str, ...],
    channels: list[int] | None,
    times: list[int] | None,
) -> da.Array:
    """Slice channel/time axes if requested."""
    if "t" in dims and times is not None:
        darr = da.take(darr, sorted(set(times)), axis=dims.index("t"))
    if "c" in dims and channels is not None:
        darr = da.take(darr, sorted(set(channels)), axis=dims.index("c"))
    return darr


def ensure_axes_order(
    darr: da.Array,
    dims: tuple[str, ...],
    target: tuple[str, ...] = ("t", "c", "z", "y", "x"),
) -> da.Array:
    """
    Reorder array axes to target order, adding singletons for missing axes.

    Parameters
    ----------
    darr : da.Array
        Input dask array
    dims : tuple[str, ...]
        Current dimension labels
    target : tuple[str, ...]
        Target dimension order

    Returns
    -------
    da.Array
        Reordered array with shape matching target order
    """
    cur_dims = list(dims)
    arr = darr

    for ax in target:
        if ax not in cur_dims:
            arr = arr[None, ...]
            cur_dims = [ax] + cur_dims

    if arr.ndim != len(cur_dims):
        raise ValueError(f"Dim mismatch: ndim={arr.ndim}, labels={cur_dims}")

    axes = [cur_dims.index(ax) for ax in target]
    if axes != list(range(arr.ndim)):
        arr = da.transpose(arr, axes=axes)

    return arr


# =============================================================================
# ZARR HELPERS (v2/v3 compatible)
# =============================================================================

def open_zarr_group(
    out_path: str,
    overwrite: bool,
    zarr_format: int | None = 2,
) -> zarr.Group:
    """
    Open/create a Zarr group with v2/v3 compatibility.

    For zarr_format=2: Creates .zattrs/.zgroup files (napari compatible)
    For zarr_format=3: Creates zarr.json files (newer spec)

    Uses LocalStore with explicit zarr_format for zarr-python 3.x to ensure
    proper v2 file creation (.zattrs instead of zarr.json).
    """
    if overwrite and os.path.exists(out_path):
        shutil.rmtree(out_path)

    fmt = zarr_format if zarr_format is not None else 2

    # Detect zarr-python library version
    zarr_lib_version = getattr(zarr, '__version__', '2.0.0')
    is_zarr_lib_v3 = zarr_lib_version.startswith('3')

    logger.info(f"Creating Zarr group: format={fmt}, zarr-python={zarr_lib_version}")

    if fmt == 2:
        # Force Zarr v2 format (.zattrs/.zgroup files)
        # Use NestedDirectoryStore for "/" dimension separator (required by ome-zarr reader)
        if is_zarr_lib_v3:
            # zarr-python 3.x: use LocalStore with explicit zarr_format=2
            try:
                from zarr.storage import LocalStore
                store = LocalStore(out_path)
                grp = zarr.open_group(store=store, mode="w", zarr_format=2)
                logger.info(f"Created Zarr v2 group using LocalStore at {out_path}")
            except (ImportError, TypeError) as e:
                # Fallback: try direct open_group with zarr_format
                logger.warning(f"LocalStore approach failed ({e}), trying direct open_group")
                try:
                    grp = zarr.open_group(out_path, mode="w", zarr_format=2)
                except TypeError:
                    # Last resort: basic open_group
                    grp = zarr.open_group(out_path, mode="w")
        else:
            # zarr-python 2.x: use NestedDirectoryStore for "/" dimension separator
            # This is required for ome-zarr reader compatibility (expects nested chunks)
            try:
                from zarr.storage import NestedDirectoryStore
                store = NestedDirectoryStore(out_path)
                grp = zarr.group(store=store, overwrite=overwrite)
                logger.info(f"Created Zarr v2 group using NestedDirectoryStore at {out_path}")
            except ImportError:
                # Fallback to DirectoryStore (uses "." separator)
                from zarr.storage import DirectoryStore
                store = DirectoryStore(out_path)
                grp = zarr.group(store=store, overwrite=overwrite)
                logger.warning(f"NestedDirectoryStore not available, using DirectoryStore at {out_path}")
    else:
        # Zarr v3 format (zarr.json files)
        if is_zarr_lib_v3:
            try:
                from zarr.storage import LocalStore
                store = LocalStore(out_path)
                grp = zarr.open_group(store=store, mode="w", zarr_format=3)
                logger.info(f"Created Zarr v3 group using LocalStore at {out_path}")
            except (ImportError, TypeError):
                grp = zarr.open_group(out_path, mode="w", zarr_format=3)
        else:
            # zarr-python 2.x doesn't support v3 format, fall back to v2 with nested structure
            logger.warning("zarr-python 2.x doesn't support Zarr v3 format, using v2")
            try:
                from zarr.storage import NestedDirectoryStore
                store = NestedDirectoryStore(out_path)
                grp = zarr.group(store=store, overwrite=overwrite)
            except ImportError:
                from zarr.storage import DirectoryStore
                store = DirectoryStore(out_path)
                grp = zarr.group(store=store, overwrite=overwrite)

    return grp


def create_zarr_array(
    root: zarr.Group,
    name: str,
    shape: tuple[int, ...],
    chunks: tuple[int, ...],
    dtype: np.dtype,
    clevel: int,
    compression_backend: str = "blosc",
) -> zarr.Array:
    """
    Create a compressed array under the Zarr group.

    Compatible with both Zarr 2.x and 3.x APIs.
    The array inherits the zarr_format from its parent group.
    """
    # Detect zarr-python library version
    zarr_lib_version = getattr(zarr, '__version__', '2.0.0')
    is_zarr_lib_v3 = zarr_lib_version.startswith('3')

    # Determine zarr storage format from group metadata
    # In zarr-python 3.x, groups have a metadata.zarr_format attribute
    zarr_storage_format = 2  # default
    if is_zarr_lib_v3:
        try:
            zarr_storage_format = root.metadata.zarr_format
        except AttributeError:
            pass

    logger.debug(
        "Creating array '%s': zarr-python=%s, storage_format=%s, compression_backend=%s",
        name,
        zarr_lib_version,
        zarr_storage_format,
        compression_backend,
    )

    compression_backend = str(compression_backend or "blosc").strip().lower()

    def _build_v2_compressor():
        if clevel <= 0:
            return None
        if compression_backend == "nvcomp":
            if HAVE_NVCOMP:
                return NvcompZstdCompat(level=max(1, int(clevel)))
            logger.warning("nvCOMP requested but not installed; falling back to Blosc Zstd")
        return numcodecs.Blosc(
            cname="zstd",
            clevel=int(clevel),
            shuffle=numcodecs.Blosc.BITSHUFFLE,
        )

    if is_zarr_lib_v3:
        if zarr_storage_format == 2:
            compressor = _build_v2_compressor()

            # Use "/" dimension separator for ome-zarr reader compatibility
            # In zarr-python 3.x, this is set via chunk_key_encoding
            return root.create_array(
                name, shape=shape, chunks=chunks, dtype=dtype,
                compressor=compressor, overwrite=True,
                chunk_key_encoding={'name': 'v2', 'separator': '/'}
            )
        else:
            # Zarr v3 storage format: use zarr.codecs
            if compression_backend == "nvcomp":
                logger.warning("nvCOMP compression is only enabled for Zarr v2 storage; using Blosc for v3")
            if clevel > 0:
                from zarr.codecs import BloscCodec
                compressors = [BloscCodec(cname="zstd", clevel=int(clevel), shuffle="bitshuffle")]
            else:
                compressors = None

            return root.create_array(
                name, shape=shape, chunks=chunks, dtype=dtype,
                compressors=compressors, overwrite=True
            )
    else:
        compressor = _build_v2_compressor()

        # Check if it's Zarr 2.x (has create_dataset) or 3.x (has create_array)
        root_type = type(root).__module__ + '.' + type(root).__name__

        if 'hierarchy' in root_type:
            return root.create_dataset(
                name, shape=shape, chunks=chunks, dtype=dtype,
                compressor=compressor, overwrite=True
            )
        else:
            return root.create_array(
                name, shape=shape, chunks=chunks, dtype=dtype,
                compressor=compressor, overwrite=True
            )


def write_omezarr(
    darr: da.Array,
    out_path: str,
    chunk_mode: str,
    xy_chunk: int,
    z_chunk: int,
    clevel: int,
    compression_backend: str,
    threads: int,
    overwrite: bool = False,
    channel_label: str | None = None,
    zarr_format: int | None = None,
) -> None:
    """
    Write (t,c,z,y,x) dask array to OME-Zarr format.

    Parameters
    ----------
    darr : da.Array
        5D dask array in (T, C, Z, Y, X) order
    out_path : str
        Output path for .zarr directory
    chunk_mode : str
        Chunking mode: 'fixed' or 'auto'
    xy_chunk : int
        Manual XY chunk size used in fixed mode
    z_chunk : int
        Manual Z chunk size used in fixed mode
    clevel : int
        Blosc compression level (0=none, 1-5)
    compression_backend : str
        Compression backend: 'blosc' or 'nvcomp'
    threads : int
        Number of Dask threads
    overwrite : bool
        Whether to overwrite existing
    channel_label : str, optional
        Channel label for OMERO metadata
    zarr_format : int, optional
        Zarr version (2 or 3), default 2
    """
    root = open_zarr_group(out_path, overwrite=overwrite, zarr_format=zarr_format)
    _configure_thread_env(blosc_threads=1)

    chunks_eff = resolve_chunk_shape(
        darr.shape,
        np.dtype(darr.dtype),
        chunk_mode=chunk_mode,
        xy_chunk=xy_chunk,
        z_chunk=z_chunk,
    )

    darr = darr.rechunk(chunks_eff)

    zds = create_zarr_array(
        root, "0",
        shape=darr.shape,
        chunks=chunks_eff,
        dtype=darr.dtype,
        clevel=clevel,
        compression_backend=compression_backend,
    )

    _store_dask_array(darr, zds, threads=threads)

    # OME-NGFF metadata
    root.attrs.update({
        "multiscales": [{
            "version": "0.4",
            "datasets": [{"path": "0"}],
            "axes": [
                {"name": "t", "type": "time"},
                {"name": "c", "type": "channel"},
                {"name": "z", "type": "space"},
                {"name": "y", "type": "space"},
                {"name": "x", "type": "space"},
            ]
        }]
    })

    if channel_label is not None:
        root.attrs["omero"] = {
            "channels": [{"label": str(channel_label), "active": True}]
        }

    try:
        zarr.consolidate_metadata(root)
    except Exception:
        pass


# =============================================================================
# MAIN CONVERSION FUNCTIONS
# =============================================================================

def convert_single_file(
    in_path: str,
    out_dir: str,
    chunk_mode: str = "fixed",
    xy_chunk: int = 1024,
    z_chunk: int = 64,
    clevel: int = 1,
    compression_backend: str = "blosc",
    nvcomp_device: int | None = None,
    threads: int = 8,
    channels: list[int] | None = None,
    times: list[int] | None = None,
    dtype: str | None = None,
    overwrite: bool = False,
    channel_token: str | None = None,
    zarr_format: int | None = 2,
) -> Path:
    """
    Convert a single TIFF/ND2/CZI file to OME-Zarr.

    Parameters
    ----------
    in_path : str
        Input file path
    out_dir : str
        Output directory
    chunk_mode : str
        Chunking mode: 'fixed' or 'auto'
    xy_chunk : int
        Manual XY chunk size used in fixed mode
    z_chunk : int
        Manual Z chunk size used in fixed mode
    clevel : int
        Compression level
    compression_backend : str
        Compression backend: 'blosc' or 'nvcomp'
    threads : int
        Number of compression threads
    channels : list[int], optional
        Channel indices to extract
    times : list[int], optional
        Timepoint indices to extract
    dtype : str, optional
        Force output dtype
    overwrite : bool
        Overwrite existing output
    channel_token : str, optional
        Channel label for filename and metadata
    zarr_format : int, optional
        Zarr version (2 or 3)

    Returns
    -------
    Path
        Output zarr path
    """
    lower = in_path.lower()
    _set_nvcomp_device(nvcomp_device if compression_backend == "nvcomp" else None)

    # Load file
    if HAVE_BIOIO and lower.endswith((".nd2", ".czi")):
        darr, dims = bioimage_to_dask(in_path)
    else:
        darr, dims = tiff_to_dask(in_path)

    # Subset and reorder
    darr = subset_axes(darr, dims, channels=channels, times=times)
    darr = ensure_axes_order(darr, dims)

    # Coerce dtype
    if dtype is not None:
        darr = darr.astype(np.dtype(dtype), copy=False)

    # Build output path
    stem = Path(in_path).stem
    out_name = f"{stem}.zarr" if not channel_token else f"{stem}_C{channel_token}.zarr"
    out_path = Path(out_dir) / out_name

    write_omezarr(
        darr=darr,
        out_path=str(out_path),
        chunk_mode=chunk_mode,
        xy_chunk=xy_chunk,
        z_chunk=z_chunk,
        clevel=clevel,
        compression_backend=compression_backend,
        threads=threads,
        overwrite=overwrite,
        channel_label=channel_token,
        zarr_format=zarr_format,
    )

    return out_path


def _convert_file_worker(
    in_path: str,
    out_dir: str,
    chunk_mode: str,
    xy_chunk: int,
    z_chunk: int,
    clevel: int,
    compression_backend: str,
    nvcomp_device: int | None,
    threads: int,
    chan_sel: list[int] | None,
    time_sel: list[int] | None,
    dtype: str | None,
    overwrite: bool,
    chan_re: re.Pattern | None,
    zarr_format: int | None,
) -> str | None:
    """
    Worker function for parallel file conversion.

    Returns error message string or None on success.
    """
    _configure_thread_env(blosc_threads=1)
    _set_nvcomp_device(nvcomp_device if compression_backend == "nvcomp" else None)

    try:
        # Extract channel token from filename
        token = None
        if chan_re is not None:
            m = chan_re.search(os.path.basename(in_path))
            token = m.group(1) if m else None

        convert_single_file(
            in_path=in_path,
            out_dir=out_dir,
            chunk_mode=chunk_mode,
            xy_chunk=xy_chunk,
            z_chunk=z_chunk,
            clevel=clevel,
            compression_backend=compression_backend,
            nvcomp_device=nvcomp_device,
            threads=threads,
            channels=chan_sel,
            times=time_sel,
            dtype=dtype,
            overwrite=overwrite,
            channel_token=token,
            zarr_format=zarr_format,
        )
        return None

    except Exception as e:
        return f"[SKIP] {in_path}: {e}"


def convert_folder(
    input_dir: str | Path,
    output_dir: str | Path,
    patterns: str = "*.tif,*.tiff,*.nd2,*.czi",
    recurse: bool = True,
    channels: str | None = None,
    times: str | None = None,
    channel_regex: str = r"_C(\d+)_",
    chunk_mode: str = "fixed",
    xy_chunk: int = 1024,
    z_chunk: int = 64,
    clevel: int = 1,
    compression_backend: str = "blosc",
    nvcomp_devices: str | list[int] | tuple[int, ...] | None = None,
    threads: int = 8,
    workers: int = 1,
    combine_time: bool = True,
    time_regex: str = r"_T(\d+)",
    dtype: str | None = None,
    overwrite: bool = False,
    zarr_format: int | None = 2,
    preserve_structure: bool = True,
    selected_subdirs: list[str] | None = None,
    channel_name_map: dict[int, str] | None = None,
    voxel_xy_um: float | None = None,
    voxel_z_um: float | None = None,
    progress_callback: Callable[[int, int, str], None] | None = None,
    output_callback: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """
    Convert all matching files in a folder to OME-Zarr.

    Handles BFS2 project structure where TIFF files are organized by position:
    - Raw/Position_S0/*.tif -> ZarrOut/Raw/Position_S0.zarr
    - FixedOffsetCorrected/Position_S0/*.tif -> ZarrOut/FixedOffsetCorrected/Position_S0.zarr

    Each position subfolder becomes a single OME-Zarr with all channels and timepoints.

    Parameters
    ----------
    input_dir : str or Path
        Input directory to scan (e.g., project/Raw)
    output_dir : str or Path
        Output directory for zarr files
    patterns : str
        Comma-separated glob patterns for files
    recurse : bool
        Recursively scan subdirectories
    channels : str, optional
        Channel indices ('0,2' or '0-3' or 'all')
    times : str, optional
        Time indices ('0' or '0,5-7' or 'all')
    channel_regex : str
        Regex to extract channel index from filename (default: _C(\\d+)_)
    xy_chunk : int
        XY chunk size
    z_chunk : int
        Z chunk size
    clevel : int
        Compression level (0-5)
    threads : int
        Threads per worker
    workers : int
        Parallel processes
    combine_time : bool
        Combine timepoints into single zarr (default True for timelapse)
    time_regex : str
        Regex to extract timepoint from filename
    dtype : str, optional
        Force output dtype
    overwrite : bool
        Overwrite existing outputs
    zarr_format : int, optional
        Zarr version
    preserve_structure : bool
        Preserve position subfolder structure (each subfolder -> one zarr)
    selected_subdirs : list[str], optional
        Restrict conversion to a subset of immediate position subfolders.
    voxel_xy_um : float, optional
        XY voxel size in microns (from metadata/processing_parameters.csv)
    voxel_z_um : float, optional
        Z voxel size in microns (from metadata/processing_parameters.csv)
    progress_callback : callable, optional
        Progress callback: fn(current, total, message)
    output_callback : callable, optional
        Output callback: fn(message)

    Returns
    -------
    dict
        Conversion summary with stats
    """
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    _configure_thread_env(blosc_threads=1)

    normalized_nvcomp_devices = _normalize_nvcomp_devices(nvcomp_devices)
    if compression_backend == "nvcomp":
        _set_nvcomp_device(normalized_nvcomp_devices[0])
        if output_callback and workers <= 1:
            output_callback(
                "WARNING: nvCOMP is currently single-process per conversion. "
                "With workers <= 1, compression will use one GPU."
            )

    # Build voxel size tuple (z, y, x) - warn if not provided
    if voxel_xy_um is None or voxel_z_um is None:
        logger.warning(
            "Voxel sizes not provided - OME-Zarr will lack proper scale metadata. "
            "Set voxel_xy_um and voxel_z_um from processing_parameters.csv."
        )
        voxel_size_um = None
    else:
        voxel_size_um = (voxel_z_um, voxel_xy_um, voxel_xy_um)  # z, y, x

    # Parse selections
    chan_list = parse_index_list(channels)

    # Check for position subfolders (BFS2 structure)
    position_dirs = _find_position_subfolders(input_dir, patterns, selected_subdirs=selected_subdirs)

    if position_dirs and preserve_structure:
        # Process each position subfolder as a single zarr
        return _convert_position_folders(
            position_dirs=position_dirs,
            input_dir=input_dir,
            output_dir=output_dir,
            patterns=patterns,
            chan_list=chan_list,
            chunk_mode=chunk_mode,
            xy_chunk=xy_chunk,
            z_chunk=z_chunk,
            clevel=clevel,
            compression_backend=compression_backend,
            nvcomp_devices=normalized_nvcomp_devices,
            threads=threads,
            workers=workers,
            channel_regex=channel_regex,
            time_regex=time_regex,
            dtype=dtype,
            overwrite=overwrite,
            zarr_format=zarr_format,
            channel_name_map=channel_name_map,
            voxel_size_um=voxel_size_um,
            progress_callback=progress_callback,
            output_callback=output_callback,
        )

    # Fallback: collect all files and process
    files = _collect_files(input_dir, patterns, recurse)
    if not files:
        msg = f"No matching files found in {input_dir}"
        logger.warning(msg)
        if output_callback:
            output_callback(f"WARNING: {msg}")
        return {"status": "no_files", "total": 0}

    time_list = parse_index_list(times)
    chan_re = re.compile(channel_regex) if channel_regex else None

    total_files = len(files)
    success_count = 0
    failed_files = []

    if output_callback:
        output_callback(f"Found {total_files} files to convert")
        if compression_backend == "nvcomp" and total_files < 2:
            output_callback(
                "WARNING: Only one file task is available, so nvCOMP compression will only use one GPU."
            )

    # Handle timelapse combination mode
    if combine_time:
        return _convert_with_time_combine(
            files=files,
            output_dir=output_dir,
            chunk_mode=chunk_mode,
            xy_chunk=xy_chunk,
            z_chunk=z_chunk,
            clevel=clevel,
            compression_backend=compression_backend,
            nvcomp_devices=normalized_nvcomp_devices,
            threads=threads,
            workers=workers,
            chan_list=chan_list,
            time_list=time_list,
            chan_re=chan_re,
            time_regex=time_regex,
            dtype=dtype,
            overwrite=overwrite,
            zarr_format=zarr_format,
            progress_callback=progress_callback,
            output_callback=output_callback,
        )

    # Standard conversion (one zarr per file)
    if workers <= 1:
        # Sequential
        for idx, f in enumerate(files, start=1):
            if progress_callback:
                progress_callback(idx, total_files, f"Converting {Path(f).name}")
            if output_callback:
                output_callback(f"[{idx}/{total_files}] Converting: {Path(f).name}")

            try:
                token = _extract_channel_token(f, chan_re)
                convert_single_file(
                    in_path=f,
                    out_dir=str(output_dir),
                    chunk_mode=chunk_mode,
                    xy_chunk=xy_chunk,
                    z_chunk=z_chunk,
                    clevel=clevel,
                    compression_backend=compression_backend,
                    nvcomp_device=normalized_nvcomp_devices[0],
                    threads=threads,
                    channels=chan_list,
                    times=time_list,
                    dtype=dtype,
                    overwrite=overwrite,
                    channel_token=token,
                    zarr_format=zarr_format,
                )
                success_count += 1
                if output_callback:
                    output_callback("  SUCCESS")
            except Exception as e:
                failed_files.append((f, str(e)))
                if output_callback:
                    output_callback(f"  FAILED: {e}")
                logger.error(f"Failed to convert {f}: {e}")
    else:
        # Parallel
        convert_func = partial(
            _convert_file_worker,
            out_dir=str(output_dir),
            chunk_mode=chunk_mode,
            xy_chunk=xy_chunk,
            z_chunk=z_chunk,
            clevel=clevel,
            compression_backend=compression_backend,
            threads=threads,
            chan_sel=chan_list,
            time_sel=time_list,
            dtype=dtype,
            overwrite=overwrite,
            chan_re=chan_re,
            zarr_format=zarr_format,
        )

        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {}
            for idx, f in enumerate(files):
                device_id = None
                if compression_backend == "nvcomp":
                    device_id = normalized_nvcomp_devices[idx % len(normalized_nvcomp_devices)]
                future = executor.submit(
                    convert_func,
                    f,
                    nvcomp_device=device_id,
                )
                futures[future] = f

            for idx, future in enumerate(as_completed(futures), start=1):
                f = futures[future]
                if progress_callback:
                    progress_callback(idx, total_files, f"Converting {Path(f).name}")

                try:
                    result = future.result()
                    if result is None:
                        success_count += 1
                        if output_callback:
                            output_callback(f"[{idx}/{total_files}] SUCCESS: {Path(f).name}")
                    else:
                        failed_files.append((f, result))
                        if output_callback:
                            output_callback(f"[{idx}/{total_files}] {result}")
                except Exception as e:
                    failed_files.append((f, str(e)))
                    if output_callback:
                        output_callback(f"[{idx}/{total_files}] FAILED: {Path(f).name}: {e}")

    # Summary
    summary = {
        "status": "completed",
        "total": total_files,
        "success": success_count,
        "failed": len(failed_files),
        "failed_files": failed_files,
        "output_dir": str(output_dir),
    }

    if output_callback:
        output_callback(f"\nConversion complete: {success_count}/{total_files} succeeded")

    return summary


def _find_position_subfolders(
    input_dir: Path,
    patterns: str,
    selected_subdirs: list[str] | None = None,
) -> list[Path]:
    """
    Find position subfolders containing TIFF files.

    BFS2 structure: Raw/Position_S0/*.tif, Raw/Position_S1/*.tif, etc.
    Returns list of position directories that contain matching files.
    """
    candidate_dirs: list[Path] = []
    pats = [p.strip() for p in patterns.split(",") if p.strip()]
    selected = {name for name in (selected_subdirs or []) if name}

    for subdir in [input_dir, *sorted(p for p in input_dir.rglob("*") if p.is_dir())]:
        if not subdir.is_dir():
            continue
        # Skip hidden directories and special folders
        rel_parts = subdir.relative_to(input_dir).parts if subdir != input_dir else ()
        if any(part.startswith(".") for part in rel_parts) or subdir.name in ("roi_viz", "logs", "debug"):
            continue
        if selected and rel_parts and rel_parts[0] not in selected:
            continue

        if any(subdir.glob(pat) for pat in pats):
            candidate_dirs.append(subdir)

    leaf_dirs: list[Path] = []
    for subdir in sorted(candidate_dirs):
        if any(subdir != other and subdir in other.parents for other in candidate_dirs):
            continue
        leaf_dirs.append(subdir)

    return leaf_dirs


def _convert_position_folders(
    position_dirs: list[Path],
    input_dir: Path,
    output_dir: Path,
    patterns: str,
    chan_list: list[int] | None,
    chunk_mode: str,
    xy_chunk: int,
    z_chunk: int,
    clevel: int,
    compression_backend: str,
    nvcomp_devices: list[int],
    threads: int,
    workers: int,
    channel_regex: str,
    time_regex: str,
    dtype: str | None,
    overwrite: bool,
    zarr_format: int | None,
    channel_name_map: dict[int, str] | None,
    voxel_size_um: tuple[float, float, float] | None,
    progress_callback: Callable | None,
    output_callback: Callable | None,
) -> dict[str, Any]:
    """
    Convert position subfolders to individual OME-Zarr files.

    Each position folder becomes one zarr with dimensions (T, C, Z, Y, X).
    Files within a position are grouped by channel and timepoint.
    """
    total_positions = len(position_dirs)
    success_count = 0
    failed_positions = []

    if output_callback:
        output_callback(f"Found {total_positions} position folders to convert")
        if compression_backend == "nvcomp" and total_positions < 2:
            output_callback(
                "WARNING: Only one position task is available, so nvCOMP compression will only use one GPU."
            )

    if workers <= 1:
        for idx, pos_dir in enumerate(position_dirs, start=1):
            pos_name, ok, detail = _convert_position_worker(
                pos_dir=pos_dir,
                output_dir=output_dir,
                patterns=patterns,
                chan_list=chan_list,
                chunk_mode=chunk_mode,
                xy_chunk=xy_chunk,
                z_chunk=z_chunk,
                clevel=clevel,
                compression_backend=compression_backend,
                nvcomp_device=nvcomp_devices[0] if compression_backend == "nvcomp" else None,
                threads=threads,
                channel_regex=channel_regex,
                time_regex=time_regex,
                dtype=dtype,
                overwrite=overwrite,
                zarr_format=zarr_format,
                channel_name_map=channel_name_map,
                voxel_size_um=voxel_size_um,
            )

            if progress_callback:
                progress_callback(idx, total_positions, f"Converting {pos_name}")
            if output_callback:
                output_callback(f"\n[{idx}/{total_positions}] Converting: {pos_name}")
                output_callback(f"  {detail}")

            if ok:
                success_count += 1
            else:
                failed_positions.append((pos_name, detail))
    else:
        worker_func = partial(
            _convert_position_worker,
            output_dir=output_dir,
            patterns=patterns,
            chan_list=chan_list,
            chunk_mode=chunk_mode,
            xy_chunk=xy_chunk,
            z_chunk=z_chunk,
            clevel=clevel,
            compression_backend=compression_backend,
            threads=threads,
            channel_regex=channel_regex,
            time_regex=time_regex,
            dtype=dtype,
            overwrite=overwrite,
            zarr_format=zarr_format,
            channel_name_map=channel_name_map,
            voxel_size_um=voxel_size_um,
        )

        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {}
            for idx, pos_dir in enumerate(position_dirs):
                device_id = None
                if compression_backend == "nvcomp":
                    device_id = nvcomp_devices[idx % len(nvcomp_devices)]
                future = executor.submit(
                    worker_func,
                    pos_dir,
                    nvcomp_device=device_id,
                )
                futures[future] = pos_dir

            for idx, future in enumerate(as_completed(futures), start=1):
                pos_dir = futures[future]
                pos_name = pos_dir.name
                if progress_callback:
                    progress_callback(idx, total_positions, f"Converting {pos_name}")
                if output_callback:
                    output_callback(f"\n[{idx}/{total_positions}] Converting: {pos_name}")

                try:
                    pos_name, ok, detail = future.result()
                    if output_callback:
                        output_callback(f"  {detail}")
                    if ok:
                        success_count += 1
                    else:
                        failed_positions.append((pos_name, detail))
                except Exception as e:
                    detail = str(e)
                    failed_positions.append((pos_name, detail))
                    if output_callback:
                        output_callback(f"  FAILED: {detail}")
                    logger.error(f"Failed to convert {pos_name}: {detail}\n{traceback.format_exc()}")

    summary = {
        "status": "completed",
        "total": total_positions,
        "success": success_count,
        "failed": len(failed_positions),
        "failed_positions": failed_positions,
        "output_dir": str(output_dir),
    }

    if output_callback:
        output_callback(f"\nConversion complete: {success_count}/{total_positions} positions")

    return summary


def _convert_position_worker(
    pos_dir: Path,
    output_dir: Path,
    patterns: str,
    chan_list: list[int] | None,
    chunk_mode: str,
    xy_chunk: int,
    z_chunk: int,
    clevel: int,
    compression_backend: str,
    nvcomp_device: int | None,
    threads: int,
    channel_regex: str,
    time_regex: str,
    dtype: str | None,
    overwrite: bool,
    zarr_format: int | None,
    channel_name_map: dict[int, str] | None,
    voxel_size_um: tuple[float, float, float] | None,
) -> tuple[str, bool, str]:
    """Convert one position folder and return a compact status tuple."""
    _configure_thread_env(blosc_threads=1)
    _set_nvcomp_device(nvcomp_device if compression_backend == "nvcomp" else None)

    pos_name = pos_dir.name
    zarr_out_path = output_dir / f"{pos_name}.zarr"

    try:
        if zarr_out_path.exists():
            if overwrite:
                shutil.rmtree(zarr_out_path)
            else:
                return pos_name, True, f"SKIPPED (exists): {zarr_out_path}"

        files = _collect_files(pos_dir, patterns, recurse=False)
        if not files:
            return pos_name, True, "SKIPPED (no files)"

        organized, orig_channels, _orig_timepoints = _organize_position_files(
            files, channel_regex, time_regex, chan_list=chan_list
        )
        resolved_channel_labels = [
            channel_name_map.get(chan_idx, f"C{chan_idx}") if channel_name_map else chan_idx
            for chan_idx in orig_channels
        ]

        _convert_position_to_zarr(
            organized=organized,
            out_path=zarr_out_path,
            chunk_mode=chunk_mode,
            xy_chunk=xy_chunk,
            z_chunk=z_chunk,
            clevel=clevel,
            compression_backend=compression_backend,
            threads=threads,
            dtype=dtype,
            zarr_format=zarr_format,
            output_callback=None,
            channel_labels=resolved_channel_labels,
            voxel_size_um=voxel_size_um,
        )
        return pos_name, True, f"SUCCESS: {zarr_out_path.name}"

    except Exception as e:
        logger.error(f"Failed to convert {pos_name}: {e}\n{traceback.format_exc()}")
        return pos_name, False, f"FAILED: {e}"


def _organize_position_files(
    files: list[str],
    channel_regex: str,
    time_regex: str,
    chan_list: list[int] | None = None,
) -> tuple[dict[tuple[int, int], str], list[int], list[int]]:
    """
    Organize files by (channel, timepoint) indices.

    Returns tuple of:
        - dict mapping (channel_idx, time_idx) -> file_path (0-based indices)
        - sorted list of unique channel indices found
        - sorted list of unique timepoint indices found
    """
    chan_re = re.compile(channel_regex) if channel_regex else None
    time_re = re.compile(time_regex) if time_regex else None

    # First pass: collect raw indices from filenames
    raw_data: list[tuple[int, int, str]] = []

    for f in files:
        fname = os.path.basename(f)

        # Extract channel index
        chan_idx = 0
        if chan_re:
            m = chan_re.search(fname)
            if m:
                chan_idx = int(m.group(1))

        # Extract timepoint index
        time_idx = 0
        if time_re:
            m = time_re.search(fname)
            if m:
                time_idx = int(m.group(1))

        raw_data.append((chan_idx, time_idx, f))

    # Get unique sorted indices
    unique_channels = sorted({c for c, t, f in raw_data})
    if chan_list is not None:
        selected_channels = {int(c) for c in chan_list}
        raw_data = [(c, t, f) for c, t, f in raw_data if c in selected_channels]
        unique_channels = sorted({c for c, t, f in raw_data})
    unique_timepoints = sorted({t for c, t, f in raw_data})

    if not raw_data:
        raise ValueError("No files matched the selected channel filter")

    # Create mapping from raw indices to 0-based indices
    chan_map = {c: i for i, c in enumerate(unique_channels)}
    time_map = {t: i for i, t in enumerate(unique_timepoints)}

    # Build organized dict with 0-based indices
    organized: dict[tuple[int, int], str] = {}
    for chan_raw, time_raw, f in raw_data:
        chan_idx = chan_map[chan_raw]
        time_idx = time_map[time_raw]
        organized[(chan_idx, time_idx)] = f

    return organized, unique_channels, unique_timepoints


def _convert_position_to_zarr(
    organized: dict[tuple[int, int], str],
    out_path: Path,
    chunk_mode: str,
    xy_chunk: int,
    z_chunk: int,
    clevel: int,
    compression_backend: str,
    threads: int,
    dtype: str | None,
    zarr_format: int | None,
    output_callback: Callable | None,
    channel_labels: list[str | int] | None = None,
    voxel_size_um: tuple[float, float, float] | None = None,
) -> None:
    """
    Convert organized position files to a single OME-Zarr.

    Creates (T, C, Z, Y, X) array from individual TIFF files using parallel writes.

    Parameters
    ----------
    organized : dict
        Mapping of (channel_idx, time_idx) -> file_path (0-based indices)
    out_path : Path
        Output zarr path
    chunk_mode : str
        Chunking mode: 'fixed' or 'auto'
    xy_chunk : int
        Manual XY chunk size used in fixed mode
    z_chunk : int
        Manual Z chunk size used in fixed mode
    clevel : int
        Compression level
    compression_backend : str
        Compression backend: 'blosc' or 'nvcomp'
    threads : int
        Number of threads for parallel I/O
    dtype : str, optional
        Force output dtype
    zarr_format : int, optional
        Zarr version
    output_callback : callable, optional
        Output callback
    channel_labels : list[str | int], optional
        Original channel labels or friendly channel names
    voxel_size_um : tuple, optional
        Voxel sizes in microns (z, y, x)
    """
    if not organized:
        raise ValueError("No files to convert")

    # Determine dimensions from 0-based indices
    n_channels = max(c for c, t in organized.keys()) + 1 if organized else 1
    n_timepoints = max(t for c, t in organized.keys()) + 1 if organized else 1

    if output_callback:
        output_callback(f"  Organizing: {len(organized)} files -> T={n_timepoints}, C={n_channels}")

    # Get spatial dimensions from first file (metadata only, no data load)
    first_file = next(iter(organized.values()))
    first_shape, first_dtype, _ = get_tiff_metadata(first_file)
    z_size, y_size, x_size = first_shape

    arr_dtype = first_dtype if dtype is None else np.dtype(dtype)

    # Create output zarr
    root = open_zarr_group(str(out_path), overwrite=True, zarr_format=zarr_format or 2)

    # Align chunks to data shape
    chunks_eff = resolve_chunk_shape(
        (n_timepoints, n_channels, z_size, y_size, x_size),
        arr_dtype,
        chunk_mode=chunk_mode,
        xy_chunk=xy_chunk,
        z_chunk=z_chunk,
    )

    zds = create_zarr_array(
        root, "0",
        shape=(n_timepoints, n_channels, z_size, y_size, x_size),
        chunks=chunks_eff,
        dtype=arr_dtype,
        clevel=clevel,
        compression_backend=compression_backend,
    )

    chunk_zyx = chunks_eff[2:]

    # Build list of lazy arrays for each (t, c) position
    delayed_arrays = []
    for (chan_idx, time_idx), file_path in sorted(organized.items()):
        darr = _lazy_tiff_volume_to_dask(
            file_path,
            shape=(z_size, y_size, x_size),
            dtype=arr_dtype,
            chunks_zyx=chunk_zyx,
        )
        darr = darr[None, None, :, :, :]
        delayed_arrays.append((time_idx, chan_idx, darr))

    # Build full 5D array by stacking
    # First, organize by timepoint then channel
    time_arrays = {}
    for time_idx, chan_idx, darr in delayed_arrays:
        if time_idx not in time_arrays:
            time_arrays[time_idx] = {}
        time_arrays[time_idx][chan_idx] = darr

    # Stack channels for each timepoint, then stack timepoints
    timepoint_stacks = []
    for t in range(n_timepoints):
        if t in time_arrays:
            channel_list = []
            for c in range(n_channels):
                if c in time_arrays[t]:
                    channel_list.append(time_arrays[t][c])
                else:
                    # Missing channel - create zeros
                    zeros = da.zeros((1, 1, z_size, y_size, x_size), dtype=arr_dtype)
                    channel_list.append(zeros)
            # Concatenate along channel axis (axis=1)
            t_stack = da.concatenate(channel_list, axis=1)
        else:
            # Missing timepoint - create zeros
            t_stack = da.zeros((1, n_channels, z_size, y_size, x_size), dtype=arr_dtype)
        timepoint_stacks.append(t_stack)

    # Concatenate along time axis (axis=0)
    full_array = da.concatenate(timepoint_stacks, axis=0)

    if output_callback:
        output_callback(f"  Writing with {threads} threads...")

    _configure_thread_env(blosc_threads=1)
    _store_dask_array(full_array, zds, threads=threads)

    # Build OME-NGFF metadata following bioio spec
    # Reference: https://github.com/bioio-devs/bioio-ome-zarr
    image_name = out_path.stem

    # Build coordinate transformations for voxel scale
    # Voxel sizes should come from processing_parameters.csv (set in Load Data)
    if voxel_size_um is not None:
        z_um, y_um, x_um = voxel_size_um
        # Scale transform: physical size per pixel for each axis (t, c, z, y, x)
        # t and c use 1.0 as they don't have physical units
        scale_transform = {
            "type": "scale",
            "scale": [1.0, 1.0, float(z_um), float(y_um), float(x_um)]
        }
        coordinate_transforms = [scale_transform]
    else:
        # No voxel sizes - use identity scale
        logger.warning(f"No voxel sizes provided for {out_path.name} - using default scale [1,1,1,1,1]")
        coordinate_transforms = [{"type": "scale", "scale": [1.0, 1.0, 1.0, 1.0, 1.0]}]

    # Build multiscales metadata (OME-NGFF 0.4 spec)
    multiscales_entry = {
        "version": "0.4",
        "name": image_name,
        "axes": [
            {"name": "t", "type": "time", "unit": "second"},
            {"name": "c", "type": "channel"},
            {"name": "z", "type": "space", "unit": "micrometer"},
            {"name": "y", "type": "space", "unit": "micrometer"},
            {"name": "x", "type": "space", "unit": "micrometer"},
        ],
        "datasets": [{
            "path": "0",
            "coordinateTransformations": coordinate_transforms
        }],
        # Root-level coordinateTransformations (optional, for global transforms)
        "coordinateTransformations": [{"type": "identity"}],
    }

    root.attrs["multiscales"] = [multiscales_entry]

    # Build OMERO channel metadata following bioio spec
    labels = channel_labels if channel_labels else list(range(n_channels))

    # Use grayscale (white) for all channels - napari displays this correctly
    # FFFFFF = white/grayscale, which works well for fluorescence microscopy
    grayscale_color = "FFFFFF"

    # Determine contrast limits based on dtype
    if arr_dtype == np.uint8:
        dtype_min, dtype_max = 0, 255
    elif arr_dtype == np.uint16:
        dtype_min, dtype_max = 0, 65535
    else:
        dtype_min, dtype_max = 0, 65535  # Default for other dtypes

    omero_channels = []
    for label in labels:
        if isinstance(label, (int, np.integer)):
            label_text = f"C{int(label)}"
        else:
            label_text = str(label).strip() or "Channel"
        channel_meta = {
            "active": True,
            "coefficient": 1,
            "color": grayscale_color,
            "family": "linear",
            "inverted": False,
            "label": label_text,
            "window": {
                "start": dtype_min,
                "end": dtype_max,
                "min": dtype_min,
                "max": dtype_max,
            }
        }
        omero_channels.append(channel_meta)

    # Build OMERO metadata
    omero_meta = {
        "id": 1,
        "name": image_name,
        "version": "0.4",
        "channels": omero_channels,
        "rdefs": {
            "defaultT": 0,
            "defaultZ": z_size // 2,
            "model": "greyscale"
        }
    }
    root.attrs["omero"] = omero_meta

    try:
        zarr.consolidate_metadata(root)
    except Exception:
        pass

    # Cleanup: release zarr handles (helps with Windows file locking)
    del zds, root
    gc.collect()


def _collect_files(
    input_dir: Path,
    patterns: str,
    recurse: bool,
) -> list[str]:
    """Collect files matching patterns."""
    import glob as glob_module

    pats = [p.strip() for p in patterns.split(",") if p.strip()]
    files: list[str] = []

    for p in pats:
        if recurse:
            files.extend(glob_module.glob(str(input_dir / "**" / p), recursive=True))
        else:
            files.extend(glob_module.glob(str(input_dir / p)))

    # De-duplicate and sort
    return sorted(dict.fromkeys(files))


def _extract_channel_token(
    path: str,
    regex: re.Pattern | None,
) -> str | None:
    """Extract channel token from filename."""
    if regex is None:
        return None
    m = regex.search(os.path.basename(path))
    return m.group(1) if m else None


def _group_files_by_timepoint(
    files: list[str],
    time_regex: str,
) -> dict[str, list[tuple[int, str]]]:
    """
    Group files by base name (excluding timepoint).

    Returns dict of {base_name: [(t_index, file_path), ...]}
    """
    tre = re.compile(time_regex)
    groups: dict[str, list[tuple[int, str]]] = {}

    for f in files:
        fname = os.path.basename(f)
        m = tre.search(fname)
        if m:
            t_idx = int(m.group(1))
            base_name = tre.sub("", fname)
            base_name = os.path.splitext(base_name)[0]

            if base_name not in groups:
                groups[base_name] = []
            groups[base_name].append((t_idx, f))
        else:
            base_name = os.path.splitext(fname)[0]
            if base_name not in groups:
                groups[base_name] = []
            groups[base_name].append((0, f))

    # Sort by timepoint
    for base_name in groups:
        groups[base_name].sort(key=lambda x: x[0])

    return groups


def _convert_with_time_combine(
    files: list[str],
    output_dir: Path,
    chunk_mode: str,
    xy_chunk: int,
    z_chunk: int,
    clevel: int,
    compression_backend: str,
    nvcomp_devices: list[int],
    threads: int,
    workers: int,
    chan_list: list[int] | None,
    time_list: list[int] | None,
    chan_re: re.Pattern | None,
    time_regex: str,
    dtype: str | None,
    overwrite: bool,
    zarr_format: int | None,
    progress_callback: Callable | None,
    output_callback: Callable | None,
) -> dict[str, Any]:
    """
    Convert files with timepoint combination.

    Two-step process:
    1. Convert all files to individual zarrs (parallel, fast)
    2. Concatenate into time series (parallel with locking)
    """
    groups = _group_files_by_timepoint(files, time_regex)
    total_files = len(files)
    total_series = len(groups)

    if output_callback:
        output_callback(f"Found {total_series} time series ({total_files} total files)")
        output_callback("\nStep 1/2: Converting individual timepoints...")

    # Step 1: Convert all files
    success_count = 0
    failed_files = []

    if workers <= 1:
        for idx, f in enumerate(files, start=1):
            if progress_callback:
                progress_callback(idx, total_files, f"Converting {Path(f).name}")

            try:
                token = _extract_channel_token(f, chan_re)
                convert_single_file(
                    in_path=f,
                    out_dir=str(output_dir),
                    chunk_mode=chunk_mode,
                    xy_chunk=xy_chunk,
                    z_chunk=z_chunk,
                    clevel=clevel,
                    compression_backend=compression_backend,
                    nvcomp_device=nvcomp_devices[0] if compression_backend == "nvcomp" else None,
                    threads=threads,
                    channels=chan_list,
                    times=time_list,
                    dtype=dtype,
                    overwrite=overwrite,
                    channel_token=token,
                    zarr_format=zarr_format,
                )
                success_count += 1
            except Exception as e:
                failed_files.append((f, str(e)))
                logger.error(f"Failed: {f}: {e}")
    else:
        convert_func = partial(
            _convert_file_worker,
            out_dir=str(output_dir),
            chunk_mode=chunk_mode,
            xy_chunk=xy_chunk,
            z_chunk=z_chunk,
            clevel=clevel,
            compression_backend=compression_backend,
            threads=threads,
            chan_sel=chan_list,
            time_sel=time_list,
            dtype=dtype,
            overwrite=overwrite,
            chan_re=chan_re,
            zarr_format=zarr_format,
        )

        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {}
            for idx, f in enumerate(files):
                device_id = None
                if compression_backend == "nvcomp":
                    device_id = nvcomp_devices[idx % len(nvcomp_devices)]
                future = executor.submit(
                    convert_func,
                    f,
                    nvcomp_device=device_id,
                )
                futures[future] = f

            for idx, future in enumerate(as_completed(futures), start=1):
                f = futures[future]
                if progress_callback:
                    progress_callback(idx, total_files, f"Converting {Path(f).name}")

                try:
                    result = future.result()
                    if result is None:
                        success_count += 1
                    else:
                        failed_files.append((f, result))
                except Exception as e:
                    failed_files.append((f, str(e)))

    # Step 2: Concatenate time series
    if output_callback:
        output_callback(f"\nStep 2/2: Concatenating {total_series} time series...")

    concat_success = 0
    concat_failed = []

    for idx, (base_name, tp_files) in enumerate(groups.items(), start=1):
        if progress_callback:
            progress_callback(idx, total_series, f"Concatenating {base_name}")

        try:
            token = _extract_channel_token(tp_files[0][1], chan_re)
            _concatenate_timepoint_zarrs(
                timepoint_files=tp_files,
                base_name=base_name,
                out_dir=output_dir,
                channel_token=token,
                zarr_format=zarr_format,
                clevel=clevel,
                threads=threads,
                chunk_mode=chunk_mode,
                xy_chunk=xy_chunk,
                z_chunk=z_chunk,
                compression_backend=compression_backend,
            )
            concat_success += 1
            if output_callback:
                output_callback(f"  SUCCESS: {base_name}")
        except Exception as e:
            concat_failed.append((base_name, str(e)))
            if output_callback:
                output_callback(f"  FAILED: {base_name}: {e}")
            logger.error(f"Concat failed {base_name}: {e}")

    summary = {
        "status": "completed",
        "total_files": total_files,
        "success": success_count,
        "failed": len(failed_files),
        "time_series": total_series,
        "concat_success": concat_success,
        "concat_failed": len(concat_failed),
        "output_dir": str(output_dir),
    }

    if output_callback:
        output_callback(f"\nConversion complete: {success_count}/{total_files} files")
        output_callback(f"Concatenation complete: {concat_success}/{total_series} series")

    return summary


def _concatenate_timepoint_zarrs(
    timepoint_files: list[tuple[int, str]],
    base_name: str,
    out_dir: Path,
    channel_token: str | None,
    zarr_format: int | None,
    clevel: int,
    threads: int,
    chunk_mode: str,
    xy_chunk: int,
    z_chunk: int,
    compression_backend: str,
) -> None:
    """
    Concatenate individual timepoint zarrs into single time series.

    Uses Dask for parallel I/O with locking for Windows compatibility.
    """
    # Build paths to zarr files
    zarr_paths = []
    for _t_idx, tiff_path in timepoint_files:
        stem = Path(tiff_path).stem
        zarr_name = f"{stem}.zarr" if not channel_token else f"{stem}_C{channel_token}.zarr"
        zarr_path = out_dir / zarr_name
        if zarr_path.exists():
            zarr_paths.append(zarr_path)

    if not zarr_paths:
        raise ValueError(f"No zarr files found for {base_name}")

    # Load all as dask arrays
    dask_arrays = []
    for zpath in zarr_paths:
        darr = da.from_zarr(str(zpath / "0"))
        if darr.shape[0] == 1:
            darr = darr[0, ...]
        dask_arrays.append(darr)

    # Stack along time axis
    stacked = da.stack(dask_arrays, axis=0)

    # Create combined output
    out_name = f"{base_name}.zarr" if not channel_token else f"{base_name}_C{channel_token}.zarr"
    combined_path = out_dir / out_name

    if len(zarr_paths) == 1:
        source_path = zarr_paths[0]
        if source_path != combined_path:
            if combined_path.exists():
                shutil.rmtree(combined_path)
            shutil.move(str(source_path), str(combined_path))
        return

    if combined_path.exists():
        for _retry in range(3):
            try:
                shutil.rmtree(combined_path)
                break
            except Exception:
                time.sleep(0.5)

    # Create and write
    root = open_zarr_group(str(combined_path), overwrite=False, zarr_format=2)

    chunks = resolve_chunk_shape(
        stacked.shape,
        np.dtype(stacked.dtype),
        chunk_mode=chunk_mode,
        xy_chunk=xy_chunk,
        z_chunk=z_chunk,
    )

    combined_arr = create_zarr_array(
        root, "0",
        shape=stacked.shape,
        chunks=chunks,
        dtype=stacked.dtype,
        clevel=clevel,
        compression_backend=compression_backend,
    )

    _configure_thread_env(blosc_threads=1)
    _store_dask_array(stacked, combined_arr, threads=threads)

    # Add metadata
    root.attrs.update({
        "multiscales": [{
            "version": "0.4",
            "datasets": [{"path": "0"}],
            "axes": [
                {"name": "t", "type": "time"},
                {"name": "c", "type": "channel"},
                {"name": "z", "type": "space"},
                {"name": "y", "type": "space"},
                {"name": "x", "type": "space"},
            ]
        }]
    })

    if channel_token is not None:
        root.attrs["omero"] = {"channels": [{"label": str(channel_token), "active": True}]}

    try:
        zarr.consolidate_metadata(root)
    except Exception:
        pass

    # Cleanup
    del root, combined_arr, stacked, dask_arrays
    gc.collect()
    time.sleep(0.3)

    # Delete individual zarrs
    for zpath in zarr_paths:
        for _retry in range(10):
            try:
                shutil.rmtree(zpath)
                break
            except PermissionError:
                gc.collect()
                time.sleep(0.3)
            except Exception:
                break


# =============================================================================
# CLI ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    from fire import Fire

    def run(
        inp: str,
        out: str,
        patterns: str = "*.tif,*.tiff,*.nd2,*.czi",
        recurse: bool = True,
        channels: str | None = None,
        times: str | None = None,
        channel_regex: str = r"_([^_]+)_T\d+",
        chunk_mode: str = "fixed",
        xy: int = 1024,
        z: int = 64,
        clevel: int = 1,
        compression_backend: str = "blosc",
        threads: int = 8,
        workers: int = 1,
        combine_time: bool = False,
        time_regex: str = r"_T(\d+)",
        dtype: str | None = None,
        overwrite: bool = False,
    ):
        """Convert folder of TIFFs to OME-Zarr."""
        print("=" * 80)
        print("BFS2 OME-Zarr Converter")
        print(f"Input: {inp}")
        print(f"Output: {out}")
        print("=" * 80)

        result = convert_folder(
            input_dir=inp,
            output_dir=out,
            patterns=patterns,
            recurse=recurse,
            channels=channels,
            times=times,
            channel_regex=channel_regex,
            chunk_mode=chunk_mode,
            xy_chunk=xy,
            z_chunk=z,
            clevel=clevel,
            compression_backend=compression_backend,
            threads=threads,
            workers=workers,
            combine_time=combine_time,
            time_regex=time_regex,
            dtype=dtype,
            overwrite=overwrite,
            output_callback=print,
        )

        print("\n" + "=" * 80)
        print(f"Summary: {result}")
        print("=" * 80)

    Fire(run)
