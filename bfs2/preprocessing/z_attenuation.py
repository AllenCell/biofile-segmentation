"""Z-attenuation and photobleaching correction.

This module provides complete z-attenuation and photobleaching correction
for 3D time-series microscopy data.

The z-attenuation correction handles BOTH:
- Z-attenuation correction (depth-dependent signal loss)
- Time-dependent photobleaching correction

Diagnostic outputs are saved to:
- QC_Diagnostics/Normalization_QC.pdf (plots)
- QC_Diagnostics/z_time_gains.csv (per-slice gains)
- QC_Diagnostics/time_model_params.csv (time fit parameters)
- QC_Diagnostics/time_model_series.csv (time series data)
- QC_Diagnostics/z_fit_params.csv (z fit parameters)

Performance Optimization
------------------------
For batch processing with scene subfolders, the module supports nested parallelism:

1. **Subfolder-level parallelism**: `scene_workers` parameter (in z_atten_batch_from_csv)
2. **File-level parallelism**: `workers` parameter (within each subfolder)

**Total concurrent threads** = scene_workers x workers

Recommended Configurations:
- **Small batches (2-4 subfolders)**: scene_workers=2, workers=2 -> 4 threads
- **Many subfolders (>4)**: scene_workers=4, workers=1 -> 4 threads
- **CPU-only processing**: scene_workers=min(subfolders, CPU cores)
- **GPU with limited memory**: Lower scene_workers to avoid OOM errors

Performance Impact:
- Sequential (scene_workers=1): 4 subfolders x 5 min = 20 min total
- Parallel (scene_workers=4): 4 subfolders x 5 min = ~5 min total (4x speedup)

Example (Batch Processing)
---------------------------
>>> from bfs2.preprocessing.z_attenuation import z_atten_batch_from_csv
>>> from pathlib import Path
>>> import pandas as pd
>>>
>>> # Setup dataset paths
>>> dataset_paths = pd.DataFrame({
...     'path': ['data/file1.czi', 'data/file2.czi'],
...     'valid': [True, True],
...     'selected': [True, True]
... })
>>>
>>> # Process with parallel subfolder execution
>>> z_atten_batch_from_csv(
...     dataset_paths=dataset_paths,
...     output_base_dir=Path("output/AttenuationCorrected"),
...     params={'zatt_use_gpu': True, 'cpu_workers': 2},
...     scene_workers=2  # Process 2 subfolders in parallel
... )

Example (Single Dataset)
-------------------------
>>> from bfs2.preprocessing.z_attenuation import run_z_attenuation_correction
>>>
>>> run_z_attenuation_correction(
...     input_dir="BlackRefSubtracted/",
...     output_dir="AttenuationCorrected/",
...     use_gpu=True,
...     z_model="exp",
...     time_model="auto",
...     max_gain=10.0,
...     save_plots=True
... )
"""

from __future__ import annotations

import csv
import gc
import json
import logging
import math
import re
import threading
import time
import warnings
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from tifffile import TiffWriter, imread, imwrite
from tifffile import memmap as tiff_memmap
from tqdm import tqdm

from bfs2.preprocessing.black_reference import plan_inner_workers
from bfs2.utils.channel_naming import parse_channel_index
from bfs2.utils.gpu_scheduler import (
    GPUDeviceScheduler,
    autotune_gpu_slots_per_device,
    bind_gpu_device,
    resolve_gpu_devices,
)
from bfs2.utils.memory import HOST_RAM, host_ram_budget_bytes, planes_per_slab
from bfs2.utils.path_utils import safe_path_exists, win_safe_path
from bfs2.utils.tiff_writer import first_incomplete_tiff, verified_existing_output
from bfs2.utils.xp import HAS_CUPY as _HAVE_CUPY
from bfs2.utils.xp import xp_median, xp_percentile

from ..utils.debug_utils import PerformanceTimer, log_step

logger = logging.getLogger(__name__)


# Default ceiling on the *bytes* held by in-flight async writes. The saver
# queues numpy arrays that the background threads still reference until the
# TIFF write completes, so a pure count-based ``max_pending`` let peak host
# RAM scale with volume size (4 queued 3 GB stacks -> ~12 GB). Bounding the
# queue by total queued bytes keeps the backpressure independent of volume
# size; large volumes simply queue fewer (down to 1) at a time.
_SAVER_MAX_PENDING_BYTES = 2 * 1024**3


class PipelinedTiffSaver:
    """Async saver for z-attenuation output files.

    Writes TIFF files in background threads to overlap I/O with compute,
    improving overall throughput by keeping disk utilization high.

    Backpressure is bounded by BOTH a queue depth (``max_pending``) and a
    total in-flight byte budget (``max_pending_bytes``) so peak host memory
    from queued-but-unwritten arrays does not grow with volume size. The
    written bytes are unaffected — this only throttles how many writes may be
    in flight concurrently.
    """

    def __init__(self, max_pending: int = 4, max_pending_bytes: int = _SAVER_MAX_PENDING_BYTES):
        self.executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="zatt_saver")
        # Track (future, nbytes) so backpressure can reason about queued bytes.
        self.futures: list[tuple[Future, int]] = []
        self.max_pending = max_pending
        self.max_pending_bytes = int(max_pending_bytes)

    def save_async(
        self,
        path: Path,
        data: np.ndarray,
        compress: bool = True,
        compression: str = "zstd",
        photometric: str = "minisblack",
    ):
        """Queue a save operation to run in background."""
        data_bytes = int(getattr(data, "nbytes", 0))
        # Effective depth for THIS array: never queue so many that the queued
        # bytes exceed the budget. Always allow at least one in flight so a
        # single volume larger than the budget still streams through.
        if data_bytes > 0:
            byte_cap = max(1, self.max_pending_bytes // data_bytes)
            effective_pending = min(self.max_pending, byte_cap)
        else:
            effective_pending = self.max_pending

        # Limit queue depth/bytes to avoid memory accumulation
        while True:
            pending = [(f, n) for (f, n) in self.futures if not f.done()]
            pending_bytes = sum(n for _, n in pending)
            if len(pending) < effective_pending and (
                len(pending) == 0 or pending_bytes + data_bytes <= self.max_pending_bytes
            ):
                break
            time.sleep(0.01)

        future = self.executor.submit(self._write_tiff, path, data, compress, compression, photometric)
        self.futures.append((future, data_bytes))

        # Clean up completed futures
        self.futures = [(f, n) for (f, n) in self.futures if not f.done()]

    @staticmethod
    def _write_tiff(path: Path, data: np.ndarray, compress: bool, compression: str, photometric: str):
        path.parent.mkdir(parents=True, exist_ok=True)
        if compress:
            try:
                imwrite(
                    str(path),
                    data,
                    bigtiff=True,
                    photometric=photometric,
                    compression=compression,
                    compressionargs={"level": 3},
                    metadata={"axes": "ZYX"},
                )
            except TypeError:
                # Fallback for older tifffile versions
                imwrite(
                    str(path),
                    data,
                    bigtiff=True,
                    photometric=photometric,
                    compression=compression,
                    metadata={"axes": "ZYX"},
                )
        else:
            imwrite(str(path), data, bigtiff=True, photometric=photometric, metadata={"axes": "ZYX"})

    def wait_all(self):
        """Wait for all pending saves to complete."""
        for future, _ in self.futures:
            try:
                future.result()
            except Exception as e:
                logging.error(f"Error in async save: {e}")
        self.futures.clear()

    def shutdown(self):
        """Shutdown the executor."""
        self.wait_all()
        self.executor.shutdown(wait=True)


# ---------------- GPU (CuPy) ----------------
try:
    import cupy as cp
except Exception:
    cp = None  # type: ignore

# ---------------- Utils ----------------
CHAN_TIME_RE = re.compile(r"_(\d{3,4}|C\d+)_T(\d+)", re.IGNORECASE)


def parse_channel_time(fname: str) -> tuple[str, int]:
    """Parse channel and time index from filename."""
    m = CHAN_TIME_RE.search(fname)
    if not m:
        return ("UNK", 0)
    return m.group(1), int(m.group(2))


def _extract_channel_from_filename(filename: str, channel_names: list[str]) -> str | None:
    """Extract channel name from filename.

    Tries multiple patterns to match filename to channel names:
    1. Channel index pattern (_C0_, _C1_, etc.) -> maps to channel_names[idx]
    2. Direct channel name match (channel name appears in filename)
    3. Wavelength/number pattern (_488_, _640_, etc.)

    Parameters
    ----------
    filename : str
        Filename to parse (e.g., "sample_C0_T001.tif")
    channel_names : List[str]
        List of channel names from metadata (e.g., ['Brightfield', 'mEGFP'])

    Returns
    -------
    Optional[str]
        Matched channel name, or None if no match found

    Examples
    --------
    >>> _extract_channel_from_filename("sample_C0_T001.tif", ['Brightfield', 'mEGFP'])
    'Brightfield'
    >>> _extract_channel_from_filename("sample_mEGFP_T001.tif", ['Brightfield', 'mEGFP'])
    'mEGFP'
    """
    if not channel_names:
        return None

    # Channel index pattern. parse_channel_index skips the plate well name
    # (row-C wells such as _C11_ would otherwise be read as the channel).
    ch_idx = parse_channel_index(filename)
    if ch_idx is not None and 0 <= ch_idx < len(channel_names):
        return channel_names[ch_idx]

    # Try direct channel name match (case-insensitive)
    filename_lower = filename.lower()
    for ch_name in channel_names:
        if ch_name.lower() in filename_lower:
            return ch_name

    # Try numeric pattern (wavelength, etc.)
    # Extract numbers that might be channel indicators
    numbers = re.findall(r"_(\d{3,4})_", filename)
    for num in numbers:
        for ch_name in channel_names:
            if num in ch_name:
                return ch_name

    return None


def _get_channel_names_from_files(files: list[Path], params: dict[str, Any] | None = None) -> list[str]:
    """Extract channel names ONLY from processing_parameters.csv.

    This function exclusively uses ch0_name, ch1_name, ch2_name from params.
    No fallback to metadata extraction or filename patterns.
    LoadData step must extract and save these fields to processing_parameters.csv.

    Parameters
    ----------
    files : List[Path]
        List of file paths (not used, kept for API compatibility)
    params : Optional[Dict[str, Any]]
        Parameters dict from processing_parameters.csv (REQUIRED)

    Returns
    -------
    List[str]
        List of channel names from params (e.g., ['Brightfield', 'mEGFP', 'CollagenIV'])

    Raises
    ------
    ValueError
        If params is None or channel metadata is missing
    """
    if not params:
        raise ValueError(
            "CRITICAL ERROR: No params dict provided. "
            "processing_parameters.csv must be loaded before running z-attenuation correction."
        )

    logging.info(f"DEBUG: params dict has {len(params)} keys")
    channel_count = params.get("channel_count", 0)
    logging.info(f"DEBUG: channel_count = '{channel_count}', type = {type(channel_count)}")

    if not channel_count or int(channel_count) == 0:
        # Auto-detect channel count from TIFF filenames (_C0_, _C1_, etc.)

        detected = set()
        for f in files:
            ch = parse_channel_index(f.name)
            if ch is not None:
                detected.add(ch)
        if detected:
            channel_count = len(detected)
            params["channel_count"] = str(channel_count)
            logging.info(f"Auto-detected channel_count={channel_count} from filenames (channels: {sorted(detected)})")
            # Auto-set channel names as C0, C1, etc. if not already set
            for idx in sorted(detected):
                if not params.get(f"ch{idx}_name"):
                    params[f"ch{idx}_name"] = f"C{idx}"
        else:
            raise ValueError(
                "CRITICAL ERROR: channel_count not found in processing_parameters.csv "
                "and could not be auto-detected from filenames. "
                "Run 'Load Data' and 'Save Data Settings' to populate channel metadata first."
            )

    try:
        channel_count = int(channel_count)
        channel_names = []
        missing_channels = []

        for i in range(channel_count):
            ch_name = params.get(f"ch{i}_name", "")
            if ch_name:
                channel_names.append(ch_name)
                logging.info(f"  Found: ch{i}_name = '{ch_name}'")
            else:
                missing_channels.append(f"ch{i}_name")
                logging.error(f"  MISSING: ch{i}_name not found in params")

        if len(channel_names) == channel_count:
            logging.info(f"Successfully loaded channel names from processing_parameters.csv: {channel_names}")
            return channel_names
        else:
            raise ValueError(
                f"CRITICAL ERROR: Incomplete channel metadata in processing_parameters.csv. "
                f"Found {len(channel_names)}/{channel_count} channel names. "
                f"Missing: {missing_channels}. "
                f"Run 'Load Data' and 'Save Data Settings' to fix this."
            )
    except (ValueError, KeyError) as e:
        raise ValueError(f"CRITICAL ERROR: Failed to parse channel names from params: {e}") from e


#: "auto" reads a stack lazily (a TiffZStack, decoding only the planes used) when its
#: in-RAM working set exceeds the whole host-RAM budget; "always"/"never" force it.
_ZATT_STREAM = "auto"


def _probe_zstack(path: Path):
    """A TiffZStack of ``path`` if it is a one-page-per-plane stack of more than one plane, else None."""
    from bfs2.io.tiff_zstack import TiffZStack

    try:
        stack = TiffZStack(path)
    except Exception:
        return None
    if stack.paged and stack.shape[0] > 1:
        return stack
    stack.close()
    return None


def _zatt_file_plan(path: Path) -> tuple[int, bool]:
    """``(bytes to reserve, read lazily)`` for one file of the apply pass.

    A file whose in-RAM working set fits the host-RAM budget is read whole, as before,
    and reserves that working set; a larger one streams and reserves its slabs.
    """
    stack = _probe_zstack(path) if _ZATT_STREAM != "never" else None
    if stack is None:
        try:
            size = int(Path(path).stat().st_size)
        except OSError:
            size = 0
        return size * _ZATT_INRAM_BYTES_PER_VOXEL // 2, False
    voxels = stack.nbytes // stack.dtype.itemsize
    stack.close()
    need = voxels * _ZATT_INRAM_BYTES_PER_VOXEL
    if _ZATT_STREAM == "always" or need > HOST_RAM.total:
        return max(1, HOST_RAM.total // _ZATT_SLAB_SHARE), True
    return need, False


def _open_stack(path: Path, use_memmap: bool, *, lazy: bool = False):
    """Open a TIFF stack with optional memory mapping, or lazily.

    ``lazy`` returns a :class:`~bfs2.io.tiff_zstack.TiffZStack` for a one-page-per-plane
    stack (the time prepass reads a few planes of each file; a file too large for the
    host-RAM budget streams). Other layouts read as before: memmap or imread.
    """
    if lazy and _ZATT_STREAM != "never":
        stack = _probe_zstack(path)
        if stack is not None:
            return stack
    if use_memmap:
        try:
            return tiff_memmap(str(path))
        except Exception:
            return imread(str(path))
    return imread(str(path))


# ---------------- Percentiles ----------------
def _percentiles_multi_chunked(
    arr3d, qs: list[float], use_gpu: bool, xy_stride: int = 1, z_chunk: int = 8
) -> np.ndarray:
    """Per-slice percentiles for qs (0..100). Returns (len(qs), Z)."""
    if xy_stride < 1:
        xy_stride = 1
    Z = int(arr3d.shape[0])
    out = np.empty((len(qs), Z), np.float32)
    if use_gpu and _HAVE_CUPY:
        # Upload only z_chunk slices at a time so VRAM never holds the full
        # volume (chunking the transfer, not just the percentile working set).
        qs_cp = cp.asarray(qs, dtype=cp.float32)  # pragma: no cover
        for s in range(0, Z, z_chunk):  # pragma: no cover
            e = min(Z, s + z_chunk)
            ge = cp.asarray(arr3d[s:e, ::xy_stride, ::xy_stride], dtype=cp.float32)
            if ge.size == 0:
                break
            flat = ge.reshape(ge.shape[0], -1)
            p = cp.percentile(flat, qs_cp, axis=1, method="linear")
            out[:, s : s + ge.shape[0]] = cp.asnumpy(p).astype(np.float32, copy=False)
            del ge, flat, p
    else:
        # Upcast only z_chunk slices at a time so the full volume is never
        # materialized as float32 (mirrors the GPU chunked path above).
        # Percentiles are per-slice (axis=1), so chunking over z and striding
        # before the upcast selects exactly the same values as upcasting the
        # whole volume first — results are bit-identical.
        for s in range(0, Z, z_chunk):
            e = min(Z, s + z_chunk)
            ae = np.asarray(arr3d[s:e, ::xy_stride, ::xy_stride], dtype=np.float32)
            if ae.size == 0:
                break
            flat = ae.reshape(ae.shape[0], -1)
            p = xp_percentile(flat, qs, axis=1)
            out[:, s : s + ae.shape[0]] = p.astype(np.float32, copy=False)
    return out


def _occupancy_chunked(arr3d, threshold: float, use_gpu: bool, xy_stride: int = 1, z_chunk: int = 8) -> np.ndarray:
    """Per-slice object occupancy: fraction of pixels above ``threshold``.

    Unlike a per-slice percentile (biased low when only a small area carries
    signal — e.g. a single dim nucleus at the top of the stack), an above-noise
    pixel count still registers that object, so it tracks the true z-extent of
    the objects rather than the bulk signal level. Returns (Z,) in [0, 1].
    """
    if xy_stride < 1:
        xy_stride = 1
    Z = int(arr3d.shape[0])
    out = np.empty((Z,), np.float32)
    if use_gpu and _HAVE_CUPY:
        for s in range(0, Z, z_chunk):  # pragma: no cover
            e = min(Z, s + z_chunk)
            ge = cp.asarray(arr3d[s:e, ::xy_stride, ::xy_stride], dtype=cp.float32)
            if ge.size == 0:
                break
            occ = (ge > float(threshold)).reshape(ge.shape[0], -1).mean(axis=1)
            out[s : s + ge.shape[0]] = cp.asnumpy(occ).astype(np.float32, copy=False)
            del ge, occ
    else:
        for s in range(0, Z, z_chunk):
            e = min(Z, s + z_chunk)
            ae = np.asarray(arr3d[s:e, ::xy_stride, ::xy_stride], dtype=np.float32)
            if ae.size == 0:
                break
            out[s : s + ae.shape[0]] = (ae > float(threshold)).reshape(ae.shape[0], -1).mean(axis=1)
    return out


#: Z/XY voxel ratio at or below which a stack is treated as lattice lightsheet.
#: A deskewed LLS volume is resampled to near-isotropic voxels (the 2026-06 AICS61
#: set is 0.145/0.145 = 1.00), while a confocal/epi stack is strongly anisotropic
#: (0.5/0.1625 = 3.08). 1.5 sits in the empty gap between those populations.
LATTICE_ISOTROPY_MAX_RATIO = 1.5

#: The only values every ``dataset_modality`` consumer understands. Anything else
#: is auto-detected with a warning rather than passed through to a silent
#: epifluorescence fallback.
SUPPORTED_DATASET_MODALITIES = frozenset({"epifluorescence", "lattice_lightsheet"})


def resolve_dataset_modality(params: dict) -> tuple[str, str | None]:
    """Resolve ``dataset_modality``, auto-detecting it when set to ``auto``.

    The modality gates the whole oblique-beam-axis path: the LLS branch estimates
    the beam axis from bright-nuclei centroids, fits the gain along it, and writes
    the XZ/YZ MIP validation page to the QC PDF. A project whose CSV simply omits
    ``dataset_modality`` used to default to ``epifluorescence``, so a lattice
    dataset silently got plain per-z gain and no MIP page — with nothing logged.

    Auto-detection uses voxel isotropy, which is the defining geometric property
    of a deskewed lattice volume and is already required to be correct for
    segmentation anisotropy.

    Returns ``(modality, warning)`` — ``warning`` is ``None`` when the answer is
    confident, otherwise a message the caller must surface. It is never silent
    about falling back.
    """
    raw = str(params.get("dataset_modality", "auto") or "auto").strip().lower()
    unsupported = None
    if raw and raw != "auto":
        if raw in SUPPORTED_DATASET_MODALITIES:
            return raw, None
        # An unrecognised value is NOT a passthrough: every consumer tests
        # ``== "lattice_lightsheet"``, so a typo ("lattice", "LLS") lands on the
        # epifluorescence path with no oblique correction and nothing logged.
        # Auto-detect instead, and say what was ignored.
        unsupported = raw

    def _positive(key: str) -> float | None:
        try:
            value = float(str(params.get(key, "")).strip())
        except (TypeError, ValueError):
            return None
        # ``inf > 0`` is True and ``float("inf")`` parses fine, so a junk CSV cell
        # reading "inf" would pass a bare positivity test and poison every ratio
        # computed from it.
        if not math.isfinite(value) or value <= 0:
            return None
        return value

    prefix = (
        f"dataset_modality={unsupported!r} is not one of "
        f"{sorted(SUPPORTED_DATASET_MODALITIES)}, so it was ignored and the modality auto-detected. "
        if unsupported
        else ""
    )

    voxel_xy = _positive("voxel_xy_um")
    voxel_z = _positive("voxel_z_um")
    if voxel_xy is None or voxel_z is None:
        return "epifluorescence", (
            prefix + "dataset_modality=auto but voxel_xy_um/voxel_z_um are not set to a positive "
            "finite value, so the modality could not be detected — falling back to "
            "'epifluorescence'. If this is a lattice lightsheet dataset the oblique beam-axis "
            "correction and its XZ/YZ MIP QC page will be SKIPPED. Set the voxel sizes on "
            "Load Data, or set dataset_modality explicitly."
        )

    ratio = voxel_z / voxel_xy
    # Tolerance so a stack sitting exactly on the threshold cannot be classified by
    # float noise: 0.2 * 1.5 / 0.2 is 1.5000000000000002, not 1.5.
    detected = "lattice_lightsheet" if ratio <= LATTICE_ISOTROPY_MAX_RATIO + 1e-9 else "epifluorescence"
    return detected, (prefix + f"Detected {detected!r} from voxel_z/voxel_xy={ratio:.3f}." if prefix else None)


def _resolved_modality(params: dict) -> str:
    """``resolve_dataset_modality`` + surface the warning exactly once per call site."""
    modality, warning = resolve_dataset_modality(params)
    if warning:
        logging.warning(f"[z-attenuation] {warning}")
    elif str(params.get("dataset_modality", "auto") or "auto").strip().lower() == "auto":
        # A confident auto-detection returns no warning, but it still picks the
        # correction path; say which one and why, so a run can be audited.
        logging.info(
            f"[z-attenuation] dataset_modality=auto: detected {modality!r} from "
            f"voxel_z_um={params.get('voxel_z_um')} / voxel_xy_um={params.get('voxel_xy_um')} "
            f"(ratio <= {LATTICE_ISOTROPY_MAX_RATIO} is lattice). Set dataset_modality to override."
        )
    return modality


def resolve_debris_area_max_px(params: dict, fallback_px: int = 60) -> tuple[int, str | None]:
    """Debris-mask max object area in PIXELS, from a magnification-adaptive um^2.

    The mask drops compact bright components so they cannot bias the z-attenuation
    exp fit. Sizing it in pixels is wrong: the same physical object covers 16x more
    pixels at 0.145 um than at 0.58 um, so a px threshold tuned on one objective
    silently stops working on another. The shipped default of 60 px is 1.26 um^2 at
    0.145 um voxels — far too small to catch calibration beads or bead clusters,
    which then survive into the fit as "interphase nuclei". Denoise's self-calibration
    already sizes the equivalent knob in um^2 (``selfcal_area_max_um2``, 20 um^2);
    this matches it.

    Returns ``(area_px, warning)``. Falls back to the raw px param when the voxel
    size is unknown, and says so rather than silently using a mis-scaled threshold.
    """

    # Both must be positive AND finite. "inf" parses as a float and passes a bare
    # ``> 0`` test: an infinite area then raises OverflowError at int(round(...)),
    # and an infinite voxel size collapses the threshold to 1 px, masking out
    # every object in the volume. Treat either as unset.
    def _finite_positive(key: str) -> float:
        try:
            value = float(str(params.get(key, "")).strip())
        except (TypeError, ValueError):
            return 0.0
        return value if math.isfinite(value) and value > 0 else 0.0

    area_um2 = _finite_positive("zatt_debris_area_max_um2")
    voxel_xy = _finite_positive("voxel_xy_um")

    if area_um2 > 0 and voxel_xy > 0:
        return max(1, int(round(area_um2 / (voxel_xy * voxel_xy)))), None

    try:
        px = int(float(str(params.get("zatt_debris_area_max", fallback_px)).strip()))
    except (TypeError, ValueError):
        px = int(fallback_px)
    warning = None
    if area_um2 > 0 and voxel_xy <= 0:
        warning = (
            f"zatt_debris_area_max_um2={area_um2} is set but voxel_xy_um is not, so the "
            f"debris mask is falling back to {px} px. At a fine voxel size that is far too "
            f"small and bright debris (e.g. calibration beads) will bias the z-attenuation "
            f"fit. Set voxel_xy_um on Load Data."
        )
    return max(1, px), warning


def _debris_area_px(params: dict) -> int:
    """``resolve_debris_area_max_px`` + surface its warning."""
    area_px, warning = resolve_debris_area_max_px(params)
    if warning:
        logging.warning(f"[z-attenuation] {warning}")
    return area_px


#: Cap the per-slice CNR noise at this multiple of the in-range median, so a
#: debris-dominated slice cannot set the denominator (see compute_z_gain).
_DEBRIS_NOISE_CLAMP = 3.0


def _apoptotic_masked_hi(
    arr3d,
    bg: np.ndarray,
    p90: np.ndarray,
    q_hi: float,
    bright_k: float,
    area_max: int,
    hi_fallback: np.ndarray,
) -> np.ndarray:
    """Per-slice ``q_hi`` signal with compact bright apoptotic/mitotic objects masked out.

    Apoptotic bodies / mitotic figures are small, very-bright condensed blobs that
    inflate a slice's ``q_hi`` (p99.5) where they sit, biasing the z-attenuation exp
    fit. They overlap bright interphase nuclei in intensity (so a percentile can't
    separate them) but are morphologically COMPACT. Per slice: threshold bright pixels
    at ``bg + bright_k*(p90-bg)`` (p90 is the interphase-robust anchor — the tiny
    apoptotic fraction can't move it), label 2D connected components, drop those with
    area <= ``area_max`` (compact = apoptotic/mitotic; larger comps are interphase
    nuclei, kept), and take the ``q_hi`` percentile of the surviving pixels. Falls back
    to ``hi_fallback[z]`` for slices with no bright pixels or nothing left after masking.
    Returns (Z,) float32.
    """
    from scipy import ndimage as ndi

    Z = int(arr3d.shape[0])
    sat_thr = saturation_threshold(arr3d)
    out = np.asarray(hi_fallback, dtype=np.float32).copy()
    for z in range(Z):
        thr = float(bg[z]) + float(bright_k) * max(float(p90[z]) - float(bg[z]), 1e-6)
        sl = np.asarray(arr3d[z], dtype=np.float32)
        bright = sl > thr
        if not bright.any():
            continue
        lab, n = ndi.label(bright)
        if n == 0:
            continue
        drop = _components_to_drop(lab, n, sl, int(area_max), sat_thr)
        if not drop:
            continue
        keep = sl[~np.isin(lab, np.fromiter(drop, dtype=np.int64))]
        if keep.size:
            out[z] = np.percentile(keep, float(q_hi))
    return out


def _smooth_1d(x: np.ndarray, model: str, window: int) -> np.ndarray:
    """Smooth 1D array using exponential fit or moving average."""
    x = np.asarray(x, dtype=np.float32)
    n = len(x)
    if n < 3 or model == "none":
        return x
    if model == "exp":
        idx = np.arange(n, dtype=np.float32)
        b, a = np.polyfit(idx, np.log(np.clip(x, 1e-9, None)), 1)
        return np.exp(a + b * idx).astype(np.float32)
    # Moving-average with reflect padding to avoid endpoint artifacts
    w = max(3, min(window, n))
    k = max(1, w // 2)
    ker = np.ones(2 * k + 1, np.float32) / (2 * k + 1)
    x_pad = np.pad(x, (k, k), mode="reflect")
    y = np.convolve(x_pad, ker, mode="valid")
    return y.astype(np.float32)


def _rmse_log(a, b):
    """Compute RMSE in log space."""
    a = np.log(np.clip(np.asarray(a, dtype=np.float32), 1e-9, None))
    b = np.log(np.clip(np.asarray(b, dtype=np.float32), 1e-9, None))
    return float(np.sqrt(np.mean((a - b) ** 2)))


def _resolve_boost_only_t(value, stats_model: np.ndarray, channel_label: str | None = None) -> bool:
    """Resolve a boost_only_t setting into a bool, honouring ``"auto"``.

    ``value`` may be a real bool, the string ``"auto"`` (case-insensitive),
    or the strings ``"True"`` / ``"False"`` (as produced by the selectbox
    widget). ``"auto"`` inspects the sign of the stats_model trend and
    picks True for falling (photobleach) and False for rising/mixed (so
    non-bleaching datasets actually get attenuation correction).
    """
    if isinstance(value, str):
        s = value.strip().lower()
        if s == "auto":
            arr = np.asarray(stats_model, dtype=np.float64)
            if arr.size >= 2:
                trend = float(arr[-1] - arr[0])
                result = trend < 0.0
            else:
                trend = 0.0
                result = True
            if channel_label is not None:
                logging.info(
                    f"  [Ch{channel_label}] boost_only_t='auto' resolved to {result} (stats trend Δ={trend:+.3g})"
                )
            return result
        if s in {"true", "1", "yes"}:
            return True
        if s in {"false", "0", "no"}:
            return False
    return bool(value)


def _parse_optional_int(v) -> int | None:
    """Convert a CSV cell into an int when meaningful, else None.

    Treats empty strings, ``"None"``, ``"null"``, and NaN as None so that
    a blank entry in the parameters CSV means "use the auto-detected
    default" rather than zero.
    """
    if v is None:
        return None
    if isinstance(v, str):
        s = v.strip()
        if s == "" or s.lower() in {"none", "null", "nan"}:
            return None
        try:
            return int(float(s))
        except ValueError:
            return None
    try:
        if isinstance(v, float) and np.isnan(v):
            return None
    except (TypeError, ValueError):
        pass
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def _parse_bool_param(v, default: bool) -> bool:
    """Parse a CSV/string parameter cell into a bool.

    Parameters arrive from the CSV as strings, so ``bool("False")`` would be
    ``True`` -- callers must not use ``bool()`` directly. Treats
    ``"false"/"0"/"no"/"off"`` as False and ``"true"/"1"/"yes"/"on"`` as True
    (case-insensitive); blank or unrecognized values fall back to ``default``.
    """
    if v is None:
        return default
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    if s in {"true", "1", "yes", "on"}:
        return True
    if s in {"false", "0", "no", "off"}:
        return False
    return default


def _trust_crop_z_fit_end(params: dict, z_len: int, manual_index: int | None, nuclei_z_hi: int | None) -> int | None:
    """z_fit_end override that trusts an object-count 3D-bbox crop's Z-extent.

    When the input's Z was cropped with the object-count 3D-bbox detector, the
    cropped stack already ends at the last slice with a compact object
    (+ ``crop_z_obj_pad``), so the whole cropped Z *is* the object extent.
    Re-detecting ``z_fit_end`` via the occupancy (areal-fraction) metric disagrees
    with that compact-object criterion -- a few dim nuclei near the top cover <1%
    of the frame area, so occupancy truncates ``z_fit_end`` early, leaving the dim
    top uncorrected and inflating the target over the truncated bright band.
    Returns ``z_len - 1`` (fit/boost across the full stack) when the crop is
    trusted, else ``None`` (keep auto-detection).

    The crop trims Z only when cropping actually ran (``crop_enabled``), Z was in
    scope (not ``crop_xy_only``), and the object-count method was used
    (``crop_z_obj_count`` -- which alone only selects the *method* if cropping runs,
    so it does not by itself mean Z was cropped). Returns ``None`` -- deferring to
    the occupancy/SNR path -- when any of those is false, when a manual
    ``z_fit_end`` index or nuclei z-range is set, or when ``zatt_trust_crop_extent``
    is disabled.
    """
    if manual_index is not None or nuclei_z_hi is not None:
        return None
    crop_enabled = _parse_bool_param(params.get("crop_enabled"), False)
    z_was_cropped = crop_enabled and not _parse_bool_param(params.get("crop_xy_only"), False)
    obj_count = _parse_bool_param(params.get("crop_z_obj_count"), True)
    if z_was_cropped and obj_count and _parse_bool_param(params.get("zatt_trust_crop_extent"), True):
        return int(z_len) - 1
    return None


def _fixed_noise_floor(noise_sigma) -> float:
    """Median background-noise floor used as the fixed CNR denominator.

    A per-slice multiplicative gain scales signal and noise together, so a CNR
    with a per-slice noise denominator is gain-invariant. Anchoring to a single
    fixed floor (the median over z) instead lets the corrected curve show the
    depth-dependent detectability the gain actually buys. Clips to a small
    positive value so the median is finite and ``> 0``; falls back to ``1.0``
    when the input is empty or all-NaN.
    """
    ref = float(np.nanmedian(np.clip(noise_sigma, 1e-6, None)))
    if not np.isfinite(ref) or ref <= 0:
        return 1.0
    return ref


def detect_nuclei_z_range(
    hi: np.ndarray,
    hi_frac: float = 0.5,
    smooth_w: int = 5,
    ref_pct: float = 95.0,
    bg_pct: float = 5.0,
    narrow_warn_frac: float = 0.05,
) -> tuple[int, int]:
    """Locate the contiguous z-range containing bright signal (nuclei).

    Designed for lattice lightsheet datasets that have been deskewed and
    bounding-box cropped: the lattice zero-fill is already gone, but the
    crop still leaves dim background slabs above/below the nuclei. Fitting
    a z-attenuation exponential across those dim slabs drags the slope
    toward zero and produces a flat fit. Restricting the fit to the
    bright-signal range fixes this.

    Uses the per-z 99.5th percentile (already computed by
    ``_percentiles_multi_chunked``) — nuclei are much brighter than
    background so a simple intensity threshold delineates the active range.

    The threshold is anchored on ROBUST levels, not on min/max. A handful of
    planes carrying a calibration bead saturate their p99.5, so ``h_max`` is a
    bead level and ``h_min + 0.5*(h_max - h_min)`` lands at half a bead -- far
    above every genuine nucleus. On a real 702-plane lattice volume that returned
    z=29..56, a 28-plane slab centred on the bead band, which was then treated as
    authoritative by the tilt fit and by ``z_fit_end``. Percentile anchors make a
    few spiked planes unable to move the scale.

    Returns ``(z_lo, z_hi)`` inclusive. Falls back to ``(0, Z-1)`` when the
    heuristic fails (e.g. uniformly-bright volume). Warns when the surviving run
    is narrower than ``narrow_warn_frac`` of the stack, which in practice means
    the curve is still being driven by something other than nuclei.
    """
    Z = int(len(hi))
    if Z < 3:
        return 0, max(0, Z - 1)
    smooth_w = max(1, min(int(smooth_w), Z))
    if smooth_w >= 3:
        k = max(1, smooth_w // 2)
        ker = np.ones(2 * k + 1, np.float32) / (2 * k + 1)
        h = np.convolve(np.pad(hi.astype(np.float32), (k, k), mode="reflect"), ker, mode="valid")
    else:
        h = hi.astype(np.float32)
    h_ref = float(np.percentile(h, float(ref_pct)))
    h_bg = float(np.percentile(h, float(bg_pct)))
    if h_ref <= 0 or h_ref - h_bg < 1e-6:
        return 0, Z - 1
    thr = h_bg + float(hi_frac) * (h_ref - h_bg)
    above = h > thr
    if not above.any():
        return 0, Z - 1
    # Largest contiguous run above threshold
    idx = np.where(above)[0]
    splits = np.where(np.diff(idx) > 1)[0]
    runs = np.split(idx, splits + 1) if len(splits) else [idx]
    best = max(runs, key=len)
    z_lo, z_hi = int(best[0]), int(best[-1])
    if (z_hi - z_lo + 1) < max(3, int(float(narrow_warn_frac) * Z)):
        logging.warning(
            f"[z-attenuation] Nuclei z-range detected as {z_lo}-{z_hi} "
            f"({z_hi - z_lo + 1} of {Z} planes, < {narrow_warn_frac:.0%}). That is narrow enough "
            f"to suggest the per-z signal curve is still driven by debris (beads/apoptotic bodies) "
            f"rather than nuclei — check zatt_debris_mask and zatt_debris_area_max_um2. The "
            f"z-attenuation fit and, for lattice data, the beam-axis estimate are both built on "
            f"this range."
        )
    return z_lo, z_hi


#: A voxel at or above this fraction of the dtype's full scale is saturated and
#: carries no quantitative information. On the AICS61 lattice series the
#: calibration beads sit at 65000-65327 of uint16's 65535 while the 99.9th
#: percentile of real signal is 616 -- a 100x separation, which makes saturation a
#: far sharper bead discriminator than any area threshold.
SATURATION_FRACTION = 0.9

#: Radius, in microns, that a bead's PSF halo is grown by once its saturated core
#: is found. Measured radially from a real bead core: 65000 at 0.9 um, 9810 at
#: 1.45, 2315 at 2.17, 777 at 2.9 -- which is still comparable to the p99.9 of real
#: signal -- 145 at 4.35 and 38 at 5.8. 4.5 um is where the halo has fallen well
#: under the signal it would otherwise outshine.
BEAD_HALO_DILATE_UM = 4.5


#: Full scale assumed for floating-point volumes. The pipeline casts its uint16
#: TIFFs to float32 long before z-attenuation sees them, so the dtype no longer
#: carries the sensor range.
ASSUMED_FULL_SCALE = 65535.0


def saturation_threshold(arr) -> float:
    """Absolute intensity at or above which a voxel is treated as saturated.

    Saturation is a property of the SENSOR, never of the data's own maximum.
    Scaling to ``0.9 * arr.max()`` would declare the brightest object in every
    volume saturated -- including a perfectly valid bright nucleus -- and a
    bead-rejection rule built on that deletes real signal from any image that
    happens not to contain a bead.

    Integer input uses its dtype's full scale. Floating-point input is assumed to
    be a cast of 16-bit data (which is what this pipeline produces), and only
    counts as saturated if it actually reaches 16-bit full scale; data nowhere
    near it gets ``inf``, i.e. saturation-based rejection switched off.
    """
    # The dtype only: np.asarray of a lazily read stack would decode the whole volume.
    dt = np.dtype(arr.dtype) if hasattr(arr, "dtype") else np.asarray(arr).dtype
    if np.issubdtype(dt, np.integer):
        return float(SATURATION_FRACTION * float(np.iinfo(dt).max))
    # No scan of the data. An earlier version took np.nanmax here to decide
    # whether the volume reached 16-bit scale, which is a full pass over ~690M
    # floats on every call and showed up directly as apply-step slowdown. The
    # check was never needed: a fixed threshold simply matches nothing in data
    # that does not reach it.
    return float(SATURATION_FRACTION * ASSUMED_FULL_SCALE)


#: A saturated component is only treated as a bead while it stays within this
#: multiple of the debris area. Beyond it the saturation is assumed to be a bead
#: EMBEDDED in real signal rather than a free-standing one.
SATURATED_COMPONENT_AREA_FACTOR = 10


def _components_to_drop(labels: np.ndarray, n_comp: int, slice_values: np.ndarray, area_max: int, sat_thr: float):
    """Component ids to mask: compact ones (apoptotic/mitotic) and small saturated ones (beads).

    Area alone does not find a bead. The per-slice bright threshold is
    ``bg + k*(p90-bg)``, which on a mostly-dark lattice slice is a very low
    absolute value, so genuine signal merges into components of 4,000-14,000 px --
    an order of magnitude over the 951 px debris threshold -- and the beads ride
    inside them untouched. Saturation finds them.

    But saturation must NOT drop a component of unbounded size. Inside a spheroid
    the same low threshold merges a bead with the nuclei around it, and dropping
    that whole component deletes a large patch of real tissue -- visible as flat
    holes across the MIP, and as a biased percentile in the fit. Components past
    ``SATURATED_COMPONENT_AREA_FACTOR * area_max`` are therefore left alone here;
    a free-standing bead is removed by the 3D saturation ball instead, which
    excises only the bead and its halo.
    """
    sizes = np.bincount(labels.ravel(), minlength=n_comp + 1)
    compact = set((np.nonzero(sizes[1:] <= int(area_max))[0] + 1).tolist())
    sat_cap = int(area_max) * SATURATED_COMPONENT_AREA_FACTOR
    saturated = {int(c) for c in np.unique(labels[slice_values >= sat_thr]) if c != 0 and sizes[int(c)] <= sat_cap}
    return compact | saturated


def _drop_compact_components(mask: np.ndarray, area_max_px: int, stride: int) -> np.ndarray:
    """Remove connected components at or below ``area_max_px`` from a 2D bool mask.

    ``area_max_px`` is quoted in FULL-RESOLUTION pixels, but the caller may have
    strided the slice, so the area threshold is divided by ``stride**2`` to stay
    in the same physical units. Returns the mask unchanged when masking is off.
    """
    if area_max_px <= 0 or not mask.any():
        return mask
    from scipy import ndimage as ndi

    lab, n_comp = ndi.label(mask)
    if n_comp == 0:
        return mask
    sizes = np.bincount(lab.ravel())
    area_scaled = max(1, int(round(float(area_max_px) / max(1, stride * stride))))
    compact = np.nonzero(sizes[1:] <= area_scaled)[0] + 1
    if compact.size == 0:
        return mask
    return mask & ~np.isin(lab, compact)


#: Light-sheet angle measured from the COVERSLIP PLANE (xy), in degrees. The
#: standard lattice geometry puts the sheet at ~30-32.45 deg above the coverslip,
#: so the beam direction is (cos t, 0, sin t) and dx/dz = 1/tan(t) = 1.73 at 30 deg
#: -- i.e. 60 deg away from the z axis.
DEFAULT_LATTICE_SHEET_ANGLE_DEG = 30.0

#: Reject an estimated tilt whose angle-from-z differs from the expected geometry
#: by more than this. The estimator fits bright-voxel centroids, which measure the
#: SPECIMEN, not the optics, so a wild answer means it locked onto structure (or
#: beads) rather than the beam.
LATTICE_TILT_ANGLE_TOLERANCE_DEG = 15.0


def expected_lattice_slope_magnitude(params: dict) -> float:
    """|dx/dz| in VOXEL-INDEX space for the configured light-sheet angle.

    The angle is quoted from the coverslip plane, so ``dx/dz = 1/tan(angle)`` in
    physical units; index space then scales by ``voxel_z / voxel_xy`` because a
    step of one z index covers ``voxel_z`` um while one x index covers
    ``voxel_xy``. For the isotropic deskewed volumes that auto-detection calls
    lattice, that ratio is 1 and the two coincide.
    """
    try:
        angle = float(str(params.get("zatt_lattice_sheet_angle_deg", "")).strip())
    except (TypeError, ValueError):
        angle = 0.0
    if not math.isfinite(angle) or not (0.0 < angle < 90.0):
        angle = DEFAULT_LATTICE_SHEET_ANGLE_DEG

    def _pos(key: str) -> float:
        try:
            v = float(str(params.get(key, "")).strip())
        except (TypeError, ValueError):
            return 0.0
        return v if math.isfinite(v) and v > 0 else 0.0

    vx, vz = _pos("voxel_xy_um"), _pos("voxel_z_um")
    ratio = (vz / vx) if (vx > 0 and vz > 0) else 1.0
    return float(1.0 / math.tan(math.radians(angle)) * ratio)


def estimate_lattice_tilt(
    arr3d,
    z_lo: int,
    z_hi: int,
    use_gpu: bool = False,
    bright_pct: float = 95.0,
    xy_stride: int = 4,
    min_bright_voxels: int = 50,
    debris_area_max: int = 0,
    expected_slope_mag: float = 0.0,
    angle_tolerance_deg: float = LATTICE_TILT_ANGLE_TOLERANCE_DEG,
) -> tuple[float, float, float]:
    """Estimate the lattice illumination axis tilt from bright-voxel centroids.

    For each z-slice in ``(z_lo, z_hi)``, finds the centroid of voxels above
    the ``bright_pct`` percentile (presumed nuclei) and fits a line through
    those centroids vs z. The slopes ``(m_x, m_y)`` give the lattice beam
    direction in voxel-index coordinates of the deskewed volume.

    Two guards, both learned from a real run that produced ``m_x = -4.928``
    (78.6° from z) on a dataset whose sheet is at 30° from the coverslip, i.e.
    an expected 60°:

    - **Compact bright objects are masked first.** A ``bright_pct`` of 95 does not
      select nuclei on a volume containing calibration beads — beads saturate, so
      the percentile lands on them and the "nuclei centroid" is a bead centroid.
      ``debris_area_max`` drops components at or below that pixel area per slice,
      the same criterion ``_apoptotic_masked_hi`` uses for the z and time fits.
    - **The result is validated against the known optical geometry.** Bright-voxel
      centroid drift measures where the SPECIMEN sits, not where the beam points,
      so this estimator can only ever corroborate the sheet angle. When the fitted
      angle disagrees with ``expected_slope_mag`` by more than
      ``angle_tolerance_deg``, the direction is kept but rescaled to the expected
      magnitude and a warning is logged. Passing ``expected_slope_mag=0`` disables
      the check.

    ``angle_deg`` is the tilt from the z axis in voxel-index space
    (``arctan(sqrt(m_x^2 + m_y^2))``); for isotropic deskewed volumes — which is
    what auto-detection classifies as lattice — index space equals physical space.

    Falls back to ``(0.0, 0.0, 0.0)`` when too few bright voxels are
    available (e.g. sparse or uniform volume).
    """
    Z = int(arr3d.shape[0])
    z_lo = max(0, int(z_lo))
    z_hi = min(Z - 1, int(z_hi))
    if z_hi - z_lo < 3:
        return 0.0, 0.0, 0.0
    stride = max(1, int(xy_stride))
    zs: list[float] = []
    cxs: list[float] = []
    cys: list[float] = []
    for z in range(z_lo, z_hi + 1):
        if use_gpu and _HAVE_CUPY:
            sl_g = cp.asarray(arr3d[z, ::stride, ::stride], dtype=cp.float32)
            thr = float(cp.percentile(sl_g, float(bright_pct)))
            mask_np = cp.asnumpy(sl_g > thr)
        else:
            sl_c = np.asarray(arr3d[z, ::stride, ::stride], dtype=np.float32)
            thr = float(np.percentile(sl_c, float(bright_pct)))
            mask_np = sl_c > thr
        mask_np = _drop_compact_components(mask_np, int(debris_area_max), int(stride))
        if int(mask_np.sum()) < min_bright_voxels:
            continue
        ys, xs = np.where(mask_np)
        cx = float(np.mean(xs)) * stride
        cy = float(np.mean(ys)) * stride
        zs.append(float(z))
        cxs.append(cx)
        cys.append(cy)
    if len(zs) < 3:
        return 0.0, 0.0, 0.0
    zs_a = np.asarray(zs, dtype=np.float64)
    m_x, _ = np.polyfit(zs_a, np.asarray(cxs, dtype=np.float64), 1)
    m_y, _ = np.polyfit(zs_a, np.asarray(cys, dtype=np.float64), 1)
    m_x, m_y = float(m_x), float(m_y)

    mag = float(math.hypot(m_x, m_y))
    angle_deg = float(np.degrees(np.arctan(mag)))
    if expected_slope_mag <= 0:
        return float(m_x), float(m_y), angle_deg

    # The sheet angle is FIXED BY THE HARDWARE (e.g. the Zeiss Lattice
    # Lightsheet 7 sits at 30 deg to the coverslip and does not vary per
    # acquisition), so the magnitude is pinned, not fitted. The centroid fit
    # supplies only the DIRECTION -- which lateral axis the beam leans along and
    # which way -- because bright-voxel centroids track the specimen, not the
    # beam, and a 28-plane bead-contaminated slab once fitted |m|=4.95 (78.6 deg)
    # where the optics say 1.73 (60 deg). That inflated the along-beam coordinate
    # to 82% x / 12% z and blew the gain up to 1e38.
    expected_angle = float(np.degrees(np.arctan(float(expected_slope_mag))))
    if abs(angle_deg - expected_angle) > float(angle_tolerance_deg):
        logging.warning(
            f"[z-attenuation] Lattice tilt estimate {angle_deg:.1f}° from z "
            f"(m_x={m_x:.3f}, m_y={m_y:.3f}) disagrees with the sheet geometry "
            f"({expected_angle:.1f}°, |m|={expected_slope_mag:.3f}) by more than "
            f"{angle_tolerance_deg:.0f}°. Using the optical geometry and keeping only the "
            f"fitted direction. If this system's sheet is not at "
            f"zatt_lattice_sheet_angle_deg, correct that parameter."
        )
    if mag > 1e-9:
        scale = float(expected_slope_mag) / mag
        m_x, m_y = m_x * scale, m_y * scale
    else:
        m_x, m_y = float(expected_slope_mag), 0.0
    return float(m_x), float(m_y), expected_angle


def _oblique_t_coords(Z: int, H: int, W: int, m_x: float, m_y: float) -> tuple[np.ndarray, float, float]:
    """Min/max of t = m_x*x + m_y*y + z across a (Z,H,W) volume; return bounds + range."""
    t_min = min(0.0, m_x * (W - 1)) + min(0.0, m_y * (H - 1))
    t_max = max(0.0, m_x * (W - 1)) + max(0.0, m_y * (H - 1)) + (Z - 1)
    return np.asarray([t_min, t_max]), float(t_min), float(t_max)


#: In-RAM host bytes per input voxel of one z-attenuation file: the volume itself
#: plus the oblique fit's strided float32 copy, its t grid and bin indices.
_ZATT_INRAM_BYTES_PER_VOXEL = 6
#: Share of the host-RAM budget one streamed file's slabs may use (the default cpu_workers).
_ZATT_SLAB_SHARE = 8
#: > 0 forces the planes per streamed slab (tests); 0 sizes slabs from the budget.
_ZATT_STREAM_SLAB_PLANES = 0


def _zatt_slab_planes(plane_bytes: int, bytes_per_plane_byte: float = 4.0) -> int:
    """Planes per z-slab of a streamed file: its share of the host-RAM budget, in bytes."""
    if _ZATT_STREAM_SLAB_PLANES > 0:
        return int(_ZATT_STREAM_SLAB_PLANES)
    return planes_per_slab(
        plane_bytes, host_ram_budget_bytes() // _ZATT_SLAB_SHARE, bytes_per_plane_byte=bytes_per_plane_byte
    )


def _apply_chunk_planes(z_apply_chunk: int, plane_bytes: int, bytes_per_plane_byte: float) -> int:
    """Planes per apply chunk: the configured ``z_apply_chunk``, unless that many planes do not
    fit the whole host-RAM budget (such a volume never fit in RAM either); then sized in bytes.

    The chunk is also the TIFF write unit, and tifffile lays out a file differently for a
    different unit, so keeping the configured chunk wherever it fits keeps the written bytes.
    """
    chunk = max(1, int(z_apply_chunk))
    if chunk * plane_bytes * bytes_per_plane_byte <= host_ram_budget_bytes():
        return chunk
    return _zatt_slab_planes(plane_bytes, bytes_per_plane_byte)


def _is_lazy(arr3d) -> bool:
    """Whether ``arr3d`` is read on demand (a TiffZStack) rather than held in memory."""
    return not isinstance(arr3d, np.ndarray) and hasattr(arr3d, "read_planes")


def _oblique_bin_stats(arr3d, m_x: float, m_y: float, stride: int, n_t_bins: int, qs: list[float], use_gpu: bool):
    """Per-t-bin (bg, hi, q_lo, q_hi) percentiles of the xy-strided volume along ``t = m_x*x + m_y*y + z``.

    Returns ``(bg, hi, qlo, qhi, centers, counts, t_min, t_max)``; bins with fewer than 32 voxels are NaN.
    """
    # t at every voxel of the (sub-sampled) grid
    if use_gpu and _HAVE_CUPY:
        xp_mod = cp
        a = cp.asarray(arr3d[:, ::stride, ::stride], dtype=cp.float32)
    else:
        xp_mod = np
        a = np.asarray(arr3d[:, ::stride, ::stride], dtype=np.float32)
    Zs, Hs, Ws = a.shape
    zz = xp_mod.arange(Zs, dtype=xp_mod.float32)
    yy = xp_mod.arange(Hs, dtype=xp_mod.float32) * stride
    xx = xp_mod.arange(Ws, dtype=xp_mod.float32) * stride
    # broadcast t = m_x*x + m_y*y + z (z in original voxel units, i.e. row index)
    t = m_x * xx[None, None, :] + m_y * yy[None, :, None] + zz[:, None, None]
    t_min = float(t.min())
    t_max = float(t.max())
    if t_max - t_min < 1e-6:
        t_max = t_min + 1.0
    edges = xp_mod.linspace(t_min, t_max, int(n_t_bins) + 1, dtype=xp_mod.float32)
    centers = (0.5 * (edges[:-1] + edges[1:])).astype(xp_mod.float32)
    # Vectorised per-bin percentile via bin assignment + argsort would be heavy.
    # Use a simple loop over bins on the flat arrays — n_t_bins is small (~64).
    t_flat = t.reshape(-1)
    a_flat = a.reshape(-1)
    bin_idx = xp_mod.clip(
        ((t_flat - t_min) / (t_max - t_min) * int(n_t_bins)).astype(xp_mod.int32), 0, int(n_t_bins) - 1
    )
    bg_b = xp_mod.zeros(int(n_t_bins), dtype=xp_mod.float32)
    hi_b = xp_mod.zeros(int(n_t_bins), dtype=xp_mod.float32)
    qlo_b = xp_mod.zeros(int(n_t_bins), dtype=xp_mod.float32)
    qhi_b = xp_mod.zeros(int(n_t_bins), dtype=xp_mod.float32)
    counts = xp_mod.zeros(int(n_t_bins), dtype=xp_mod.int64)
    for b in range(int(n_t_bins)):
        sel = a_flat[bin_idx == b]
        c = int(sel.size)
        counts[b] = c
        if c < 32:
            bg_b[b] = xp_mod.nan if hasattr(xp_mod, "nan") else 0.0
            hi_b[b] = xp_mod.nan if hasattr(xp_mod, "nan") else 0.0
            qlo_b[b] = xp_mod.nan if hasattr(xp_mod, "nan") else 0.0
            qhi_b[b] = xp_mod.nan if hasattr(xp_mod, "nan") else 0.0
            continue
        qs_arr = xp_mod.asarray(qs, dtype=xp_mod.float32)
        try:
            pp = xp_mod.percentile(sel, qs_arr)
        except TypeError:
            pp = xp_mod.percentile(sel, list(qs))
        bg_b[b] = pp[0]
        hi_b[b] = pp[1]
        qlo_b[b] = pp[2]
        qhi_b[b] = pp[3]

    # bring back to numpy
    if use_gpu and _HAVE_CUPY:
        bg = cp.asnumpy(bg_b).astype(np.float32)
        hi = cp.asnumpy(hi_b).astype(np.float32)
        qlo = cp.asnumpy(qlo_b).astype(np.float32)
        qhi = cp.asnumpy(qhi_b).astype(np.float32)
        centers_np = cp.asnumpy(centers).astype(np.float32)
        counts_np = cp.asnumpy(counts).astype(np.int64)
        # All per-bin stats now live on the host; drop the references to the
        # full-volume GPU working set (the upsampled volume, the per-voxel
        # t-coordinate grid and their flattened views + bin index) before the
        # remaining host-side fitting. Otherwise these full-volume arrays stayed
        # live until function return, multiplying peak VRAM across timepoints.
        # NOTE: deliberately NO ``free_all_blocks()`` here — dropping the
        # references returns the blocks to CuPy's pool for reuse by the next
        # allocation in THIS worker, which is what bounds peak VRAM. A
        # per-worker pool free is the exact race that produced
        # cudaErrorIllegalAddress with concurrent slots-per-device; the single
        # post-loop ``_release_gpu_pools`` cleanup remains the only pool free.
        del a, t, t_flat, a_flat, bin_idx, bg_b, hi_b, qlo_b, qhi_b, counts, centers
    else:
        bg = np.asarray(bg_b, dtype=np.float32)
        hi = np.asarray(hi_b, dtype=np.float32)
        qlo = np.asarray(qlo_b, dtype=np.float32)
        qhi = np.asarray(qhi_b, dtype=np.float32)
        centers_np = np.asarray(centers, dtype=np.float32)
        counts_np = np.asarray(counts, dtype=np.int64)

    return bg, hi, qlo, qhi, centers_np, counts_np, t_min, t_max


def _oblique_t_grid(n_z: int, height: int, width: int, m_x: float, m_y: float, stride: int):
    """The float32 ``t`` terms of the strided grid: ``(m_x*x + m_y*y)`` per (y, x) and ``z`` per plane, so
    ``base + zz[z0:z1, None, None]`` is exactly the slab of ``_oblique_bin_stats``'s ``t``."""
    zz = np.arange(n_z, dtype=np.float32)
    yy = np.arange(len(range(0, height, stride)), dtype=np.float32) * stride
    xx = np.arange(len(range(0, width, stride)), dtype=np.float32) * stride
    base = m_x * xx[None, None, :] + m_y * yy[None, :, None]
    return base, zz


def _oblique_bin_stats_streamed(arr3d, m_x: float, m_y: float, stride: int, n_t_bins: int, qs: list[float]):
    """:func:`_oblique_bin_stats` (CPU) of a lazily read uint8/uint16 stack, in z-slabs.

    The t range is one arithmetic pass (no reads); then each slab's (bin, value) pairs
    are counted exactly, and every bin's percentiles come from those counts with
    NumPy's own interpolation (float32 ``q``, as the in-RAM call passes). With
    ``use_gpu`` the in-RAM path interpolates with ``cupy.percentile`` instead; this
    reproduces the CPU path.
    """
    from bfs2.utils.exact_quantiles import CountSelect, percentile_of_order_statistics

    n_z, height, width = (int(d) for d in arr3d.shape)
    base, zz = _oblique_t_grid(n_z, height, width, m_x, m_y, stride)
    planes = _zatt_slab_planes(base.size * 4, bytes_per_plane_byte=6.0)
    t_min = t_max = None
    for z0 in range(0, n_z, planes):
        t = base + zz[z0 : z0 + planes, None, None]
        lo, hi_t = float(t.min()), float(t.max())
        t_min = lo if t_min is None else min(t_min, lo)
        t_max = hi_t if t_max is None else max(t_max, hi_t)
    if t_max - t_min < 1e-6:
        t_max = t_min + 1.0
    edges = np.linspace(t_min, t_max, int(n_t_bins) + 1, dtype=np.float32)
    centers = (0.5 * (edges[:-1] + edges[1:])).astype(np.float32)
    levels = 1 << (8 * arr3d.dtype.itemsize)
    table = np.zeros(int(n_t_bins) * levels, dtype=np.int64)
    for z0 in range(0, n_z, planes):
        t = base + zz[z0 : z0 + planes, None, None]
        bin_idx = np.clip(((t - t_min) / (t_max - t_min) * int(n_t_bins)).astype(np.int32), 0, int(n_t_bins) - 1)
        raw = np.asarray(arr3d[z0 : z0 + planes, ::stride, ::stride])
        table += np.bincount((bin_idx.astype(np.int64) * levels + raw).ravel(), minlength=table.size)
        del t, bin_idx, raw
    table = table.reshape(int(n_t_bins), levels)
    counts = table.sum(axis=1).astype(np.int64)
    out = np.full((4, int(n_t_bins)), np.nan, dtype=np.float32)
    qs_arr = np.asarray(qs, dtype=np.float32)
    for b in range(int(n_t_bins)):
        if counts[b] < 32:
            continue
        sel = CountSelect(arr3d.dtype)
        sel.add_counts(table[b])
        out[:, b] = percentile_of_order_statistics(int(counts[b]), qs_arr, sel.kth, np.float32)
    return out[0], out[1], out[2], out[3], centers, counts, float(t_min), float(t_max)


def compute_oblique_z_gain(
    arr3d,
    q_bg: float,
    q_hi: float,
    max_gain: float,
    use_gpu: bool,
    m_x: float,
    m_y: float,
    boost_only_z: bool = True,
    target_percentile: float = 60.0,
    n_t_bins: int = 64,
    xy_stride: int = 1,
    nuclei_hi_frac: float = 0.5,
    snr_lo_q: float = 16.0,
    snr_hi_q: float = 84.0,
) -> tuple[dict[str, np.ndarray], float]:
    """Lattice-aware z-attenuation fit and gain field along the oblique beam axis.

    Builds a 1D intensity profile vs the oblique coordinate
    ``t(x, y, z) = m_x*x + m_y*y + z`` by binning voxels into ``n_t_bins``
    along ``t`` and computing percentiles per bin, then fits an exponential
    on the bright (nuclei) portion of the profile.

    Returns ``info`` dict with the same keys the z-axis path uses
    (``bg``, ``hi``, ``stat``, ``stat_model``, ``noise_sigma``, ``snr_pre``)
    re-indexed over ``t`` bins, plus oblique-specific fields
    (``oblique_alpha``, ``oblique_beta``, ``oblique_m_x``, ``oblique_m_y``,
    ``t_centers``, ``t_lo``, ``t_hi``).

    Gain at apply time: ``gain(x, y, z) = clip(exp(α·t + β), 1.0|1/max, max)``
    which is **separable** into three 1D exponentials over x, y, z — apply
    is a fast outer-product broadcast.
    """
    Z = int(arr3d.shape[0])
    H = int(arr3d.shape[1])
    W = int(arr3d.shape[2])
    stride = max(1, int(xy_stride))
    qs_bins = [float(q_bg), float(q_hi), float(snr_lo_q), float(snr_hi_q)]
    if _is_lazy(arr3d) and np.issubdtype(arr3d.dtype, np.unsignedinteger) and arr3d.dtype.itemsize <= 2:
        bins = _oblique_bin_stats_streamed(arr3d, m_x, m_y, stride, int(n_t_bins), qs_bins)
    else:
        bins = _oblique_bin_stats(arr3d, m_x, m_y, stride, int(n_t_bins), qs_bins, use_gpu)
    bg, hi, qlo, qhi, centers_np, counts_np, t_min, t_max = bins

    # Replace NaN with neighbour values so we keep arrays uniform shape
    valid = np.isfinite(hi) & (counts_np >= 32)
    if not valid.any():
        # Degenerate — no valid bins; fall back to identity gain.
        # Downstream code in _run_z_normalization indexes these arrays per-z
        # (info["bg"][zi] for zi in range(Z)), so they must be Z-sized — not
        # n_t_bins-sized — even when the fit failed.
        z_size = int(Z)
        ones_z = np.ones(z_size, dtype=np.float32)
        zeros_z = np.zeros(z_size, dtype=np.float32)
        info = {
            "bg": zeros_z.copy(),
            "hi": ones_z.copy(),
            "stat": ones_z.copy(),
            "stat_model": ones_z.copy(),
            "gain_z_raw": ones_z.copy(),
            "gain_z": ones_z.copy(),
            "noise_sigma": ones_z.copy(),
            "snr_pre": ones_z.copy(),
            "z_fit_start": 0,
            "z_exp_a": float("nan"),
            "z_exp_b": float("nan"),
            "z_model_used": "oblique_none",
            "oblique_alpha": 0.0,
            "oblique_beta": 0.0,
            "oblique_m_x": float(m_x),
            "oblique_m_y": float(m_y),
            "oblique_target": 1.0,
            "oblique_max_gain": float(max_gain),
            "oblique_boost_only_z": bool(boost_only_z),
            # Per-t-bin diagnostics still preserved for the QC PDF.
            "t_centers": centers_np,
            "t_lo": float(t_min),
            "t_hi": float(t_max),
            "t_counts": counts_np,
        }
        return info, 1.0
    stat = np.clip(hi - bg, 1e-6, None).astype(np.float32)
    noise_sigma = 0.5 * np.clip(qhi - qlo, 1e-6, None).astype(np.float32)
    snr_pre = (stat / noise_sigma).astype(np.float32)
    # Find bright (nuclei) t-range
    t_lo_bin, t_hi_bin = detect_nuclei_z_range(hi, hi_frac=nuclei_hi_frac, smooth_w=5)
    # Fit exp on bright range
    fit_idx = np.arange(t_lo_bin, t_hi_bin + 1, dtype=np.float32)
    if len(fit_idx) >= 3:
        # t in original coords for the fit:
        t_fit = centers_np[t_lo_bin : t_hi_bin + 1]
        y_fit = np.log(np.clip(stat[t_lo_bin : t_hi_bin + 1], 1e-9, None))
        oblique_alpha, oblique_beta = np.polyfit(t_fit, y_fit, 1)
        stat_model = np.exp(oblique_beta + oblique_alpha * centers_np).astype(np.float32)
    else:
        oblique_alpha = 0.0
        oblique_beta = float(np.log(np.clip(np.median(stat), 1e-9, None)))
        stat_model = np.full_like(stat, np.exp(oblique_beta), dtype=np.float32)
    target = float(np.percentile(stat[t_lo_bin : t_hi_bin + 1], float(target_percentile)))
    if not np.isfinite(target) or target <= 0:
        target = float(np.median(stat))
    gain_raw = target / np.clip(stat_model, 1e-6, None)
    gain = np.clip(gain_raw, (1.0 if boost_only_z else 1.0 / max_gain), max_gain).astype(np.float32)
    # Provide a per-z proxy of the analytical gain field (averaged over
    # x, y at frame centre) so downstream CSV/QC code that expects
    # ``info["gain_z"]`` indexed by z still works.
    z_idx_full = np.arange(Z, dtype=np.float32)
    x_centre = float(W) / 2.0
    y_centre = float(H) / 2.0
    t_centre_line = float(m_x) * x_centre + float(m_y) * y_centre + z_idx_full
    # Clamp to the fitted t band before exponentiating. The exponential is only
    # evidence inside the range it was fitted on; evaluated outside it, a decay
    # constant of -0.028 over a t-span of several thousand voxels reaches e^169.
    # A real lattice run put the frame-centre line entirely outside the nuclei t
    # band and produced a 1e38 gain axis. Outside the band the gain now holds flat
    # at the nearest fitted value, which is the honest extrapolation.
    t_fit_lo: float | None = None
    t_fit_hi: float | None = None
    if np.isfinite(oblique_alpha) and len(fit_idx) >= 3:
        t_fit_lo, t_fit_hi = float(np.min(t_fit)), float(np.max(t_fit))
        t_eval = np.clip(t_centre_line, t_fit_lo, t_fit_hi)
    else:
        t_eval = t_centre_line
    g_per_z_raw = target * np.exp(-(float(oblique_alpha) * t_eval + float(oblique_beta))).astype(np.float32)
    g_per_z = np.clip(g_per_z_raw, (1.0 if boost_only_z else 1.0 / max_gain), max_gain).astype(np.float32)
    bg_per_z = np.full_like(g_per_z, float(np.nanmedian(bg[np.isfinite(bg)])) if np.any(np.isfinite(bg)) else 0.0)
    hi_per_z = np.full_like(g_per_z, float(np.nanmedian(hi[np.isfinite(hi)])) if np.any(np.isfinite(hi)) else 0.0)
    stat_per_z = np.maximum(hi_per_z - bg_per_z, 1e-6).astype(np.float32)
    stat_model_per_z = target / np.clip(g_per_z_raw, 1e-6, None)
    info = {
        # Per-z arrays for compatibility with the existing CSV writers
        # and apply paths. The QC PDF reads the oblique_* keys for the
        # axis-overlay and beam-tilt panels.
        "bg": bg_per_z.astype(np.float32),
        "hi": hi_per_z.astype(np.float32),
        "stat": stat_per_z,
        "stat_model": stat_model_per_z.astype(np.float32),
        "gain_z_raw": g_per_z_raw.astype(np.float32),
        "gain_z": g_per_z,
        "noise_sigma": np.full_like(g_per_z, float(np.nanmedian(noise_sigma)) if noise_sigma.size else 1.0),
        "snr_pre": np.full_like(g_per_z, float(np.nanmedian(snr_pre)) if snr_pre.size else 1.0),
        "z_fit_start": int(t_lo_bin),
        "z_exp_a": float(oblique_beta),
        "z_exp_b": float(oblique_alpha),
        "z_model_used": "oblique_exp",
        # Oblique-specific fields used by apply_and_write_oblique_full
        "oblique_alpha": float(oblique_alpha),
        "oblique_beta": float(oblique_beta),
        "oblique_m_x": float(m_x),
        "oblique_m_y": float(m_y),
        "oblique_target": float(target),
        "oblique_max_gain": float(max_gain),
        "oblique_boost_only_z": bool(boost_only_z),
        # Fitted t band; the per-voxel apply clamps t to it (see _oblique_gain_fields).
        "oblique_t_fit_lo": t_fit_lo,
        "oblique_t_fit_hi": t_fit_hi,
        # Per-t-bin profile for QC plotting
        "t_centers": centers_np,
        "t_lo": float(t_min),
        "t_hi": float(t_max),
        "t_counts": counts_np,
        "t_lo_bin": int(t_lo_bin),
        "t_hi_bin": int(t_hi_bin),
        "t_bg": bg,
        "t_hi_profile": hi,
        "t_stat": stat,
        "t_stat_model": stat_model,
        "t_gain": gain,
        "t_gain_raw": gain_raw.astype(np.float32),
    }
    return info, target


def apply_oblique_gain(
    vol3d: np.ndarray,
    info: dict,
    t_gain: float,
    max_gain: float,
    safety_headroom: float = 0.98,
    boost_only_z: bool = True,
) -> np.ndarray:
    """Apply an oblique exponential gain field to a 3D volume.

    The gain is ``exp(α·t + β)`` where ``t = m_x·x + m_y·y + z`` — separable
    into three 1D exponentials, so we compute G_x[W], G_y[H], G_z[Z] once
    and broadcast.
    """
    Z, H, W = vol3d.shape
    alpha = float(info["oblique_alpha"])
    beta = float(info["oblique_beta"])
    m_x = float(info["oblique_m_x"])
    m_y = float(info["oblique_m_y"])
    target = float(np.percentile(info["stat"], 60.0)) if "stat" in info else 1.0
    if alpha == 0.0 and beta == 0.0:
        return vol3d.astype(np.float32, copy=False)
    # gain(t) = clip(target / stat_model, ...). stat_model(t) = exp(beta + alpha*t).
    # So gain(t) = clip(target * exp(-(beta + alpha*t)), lower, max).
    # Decompose into separable factors and CLIP at the end after broadcast.
    z_idx = np.arange(Z, dtype=np.float32)
    y_idx = np.arange(H, dtype=np.float32)
    x_idx = np.arange(W, dtype=np.float32)
    g_z = np.exp(-alpha * z_idx - beta) * float(target)
    g_y = np.exp(-alpha * m_y * y_idx)
    g_x = np.exp(-alpha * m_x * x_idx)
    # Outer product to full 3D gain — could be chunked but for typical sizes this is fine
    gain_3d = g_z[:, None, None] * g_y[None, :, None] * g_x[None, None, :]
    lower = 1.0 if boost_only_z else 1.0 / float(max_gain)
    gain_3d = np.clip(gain_3d, lower, float(max_gain)).astype(np.float32)
    out = (vol3d.astype(np.float32, copy=False) * gain_3d * float(t_gain) * float(safety_headroom)).astype(np.float32)
    return out


# ---------------- Z gain (fit OR reuse) ----------------
def compute_z_fit_end(
    stat: np.ndarray,
    snr: np.ndarray,
    z_fit_start: int,
    z_peak: int,
    *,
    method: str = "occupancy",
    occupancy: np.ndarray | None = None,
    occ_floor: float = 0.01,
    snr_end: float = 2.0,
    frac: float = 0.1,
    debounce: int = 3,
) -> int:
    """Deepest z-slice that still contains objects (the object z-extent).

    Walks up from the signal peak and stops at the first run of ``debounce``
    consecutive slices whose metric has fallen below its floor:

    * ``method='occupancy'`` (default, most robust): the metric is the fraction
      of above-noise pixels ``occupancy`` and the floor is ``occ_floor``. A single
      dim nucleus at the top still registers a few above-noise pixels, so this
      tracks the true object extent and does NOT cut into the dim-but-populated
      slices the way a percentile/SNR level does (a small bright area barely
      moves p99, biasing an SNR floor to trip early — inside the objects).
    * ``method='snr'`` — floor ``snr_end`` on the smoothed per-slice SNR.
    * ``method='frac'`` — floor ``frac``·peak on the smoothed per-slice signal.

    Above the returned index the volume is out-of-focus / noise, so the exp fit
    stops there and the gain is pinned to 1 (the exponential would otherwise
    extrapolate a large boost onto noise). Returns ``Z-1`` when nothing falls
    below the floor.
    """
    Z = int(stat.shape[0])
    last = Z - 1
    if method == "none":
        return last
    if method == "occupancy" and occupancy is not None:
        metric = _smooth_1d(np.asarray(occupancy, np.float32), model="ma", window=5)
        floor = float(occ_floor)
    elif method == "frac":
        metric = _smooth_1d(np.asarray(stat, np.float32), model="ma", window=5)
        peak_val = float(np.max(stat[z_fit_start:])) if z_fit_start < Z else float(np.max(stat))
        floor = float(frac) * peak_val
    else:  # 'snr' (or 'occupancy' without an occupancy profile)
        metric = _smooth_1d(np.asarray(snr, np.float32), model="ma", window=5)
        floor = float(snr_end)
    start = max(int(z_peak), int(z_fit_start)) + 1
    run = 0
    for zi in range(start, Z):
        if float(metric[zi]) < floor:
            run += 1
            if run >= max(1, int(debounce)):
                last = zi - run + 1  # first slice of the below-floor run
                break
        else:
            run = 0
    return int(np.clip(last, z_fit_start + 2, Z - 1))


def apply_boundary_taper(
    gain_z: np.ndarray,
    z_fit_end: int,
    *,
    width: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Soft-roll the z-gain to 1 only in the last ``width`` slices below the
    object boundary ``z_fit_end`` (gain is already pinned to 1 above it).

    This is a POSITIONAL taper anchored at the object extent, NOT a signal-level
    taper: full boost is preserved through the entire object range — including
    the dim, sparsely-populated upper slices that need gain normalisation for
    stable segmentation — and only the 2-4 planes straddling the out-of-focus
    boundary are eased so there is no hard seam. Returns ``(gain_eff, w)`` with
    ``w`` the per-slice weight (1 = full boost, 0 = identity). Gain stays ≥ 1.
    """
    Z = int(gain_z.shape[0])
    w = np.ones((Z,), np.float32)
    width = max(0, int(width))
    # Only taper when there is an out-of-focus region ABOVE the objects to ease
    # into (z_fit_end < Z-1). When the objects extend to the volume edge
    # (z_fit_end == Z-1) there is no boundary — keep full gain to the last slice.
    if width > 0 and z_fit_end < Z - 1:
        z = np.arange(Z, dtype=np.float32)
        # ramp from 1 at (z_fit_end - width) to 0 at z_fit_end, smoothstepped
        t = np.clip((float(z_fit_end) - z) / float(width), 0.0, 1.0)
        w = (t * t * (3.0 - 2.0 * t)).astype(np.float32)
        w[z_fit_end + 1 :] = 0.0
    gain_eff = (1.0 + (np.asarray(gain_z, np.float32) - 1.0) * w).astype(np.float32)
    return gain_eff, w


def compute_z_gain(
    arr3d,
    q_bg: float,
    q_hi: float,
    z_model: str,
    max_gain: float,
    use_gpu: bool,
    xy_stride: int = 1,
    z_chunk: int = 8,
    boost_only_z: bool = False,
    target_percentile: float = 50.0,
    # Z threshold boosting
    z_boost_min_index: int | None = None,
    z_boost_min_frac: float | None = None,
    z_boost_min_auto: str = "none",  # 'none'|'max_hi'|'max_stat'|'fit_start'
    # Z exp fit start
    z_fit_auto: str = "none",
    z_fit_min_index: int | None = None,
    # REUSE Z
    reuse_params: dict | None = None,
    # SNR
    snr_lo_q: float = 16.0,
    snr_hi_q: float = 84.0,
    # Restrict the exp fit to the bright-nuclei z-range to avoid the
    # dim-background slabs dragging the slope toward zero (deskewed LLS data
    # has wide dim regions outside the imaging wedge — fitting through them
    # produces a near-flat exp). z_lo, z_hi are inclusive; defaults to the
    # full range.
    nuclei_z_lo: int | None = None,
    nuclei_z_hi: int | None = None,
    # ---- Auto z_fit_end + boundary taper (stop boosting the out-of-focus slices
    # ABOVE the object layer, while keeping full gain through the entire object
    # z-extent — including its dim, sparsely-populated upper slices, which still
    # need normalisation for stable segmentation). z_fit_end is the object extent;
    # it bounds the exp fit and pins gain=1 above it. Default detection is
    # 'occupancy' (above-noise pixel fraction) because a percentile/SNR level is
    # biased low when only a small area carries signal (one dim nucleus barely
    # moves p99), which would trip the cut early — inside the objects. The taper
    # is POSITIONAL (only the last gain_taper_width slices below z_fit_end), not a
    # signal-level roll-off, so it never eats into dim object slices. ----
    z_fit_end_auto: str = "occupancy",  # 'none'|'occupancy'|'snr'|'frac'
    z_fit_end_index: int | None = None,
    occ_k: float = 4.0,  # object threshold = global_bg + occ_k * global_noise
    occ_floor: float = 0.01,  # min above-noise pixel fraction to still count as "objects present"
    snr_relative: bool = True,  # (snr method) interpret snr_end as a fraction of peak SNR
    snr_end: float = 0.30,  # (snr method) z_fit_end SNR floor
    z_fit_end_frac: float = 0.1,  # (frac method) fraction-of-peak-signal floor
    z_fit_end_debounce: int = 3,  # consecutive below-floor slices to confirm the end
    gain_taper: bool = True,  # positional boundary taper of the z-gain toward 1
    gain_taper_width: int = 4,  # number of slices below z_fit_end eased to 1 (0 = hard cut)
    # ---- Per-slice apoptotic/mitotic OBJECT masking for the fit signal. Bright
    # apoptotic bodies / mitotic figures are small, very-bright condensed blobs that
    # inflate a slice's q_hi (p99.5) signal where they sit, tilting the exp fit (deep
    # slices, where interphase signal is dim, are hit hardest -> the tail flattens ->
    # deep gain drops -> the top of the stack is under-boosted / too dim). They are
    # NOT separable from bright interphase nuclei by intensity percentile alone (they
    # overlap in the p99-p99.9 band), but they ARE morphologically distinct: COMPACT.
    # So per slice, threshold bright pixels (anchored on the interphase-robust p90,
    # which the tiny apoptotic fraction can't move), label 2D connected components,
    # and drop the compact ones (area <= debris_area_max) before computing q_hi. The
    # larger interphase nuclei are kept. Nuclei-specific by nature (membrane channels
    # have no such outliers). ----
    debris_mask: bool = True,  # mask compact bright apoptotic/mitotic objects from the fit signal
    debris_bright_k: float = 2.0,  # bright threshold = bg + k x (p90 - bg)
    debris_area_max: int = 60,  # max component area (px) to treat as apoptotic/mitotic (compact)
    debris_clamp_fit_end: bool = True,  # clamp z_fit_end to the debris-masked object extent
    debris_clamp_frac: float = 0.1,  # masked-signal floor (fraction of peak) for that clamp
) -> tuple[dict[str, np.ndarray], float]:
    """
    Compute per-slice stats and gains.
    If reuse_params is provided, we do NOT fit; instead we reconstruct stat_model from (a,b,z_fit_start)
    and compute bg + noise percentiles only. hi for logging is estimated as bg + stat_model.
    """
    Z = arr3d.shape[0]

    # ---------- REUSE PATH ----------
    if reuse_params is not None:
        z_fit_start = int(reuse_params.get("z_fit_start", 0))
        a = float(reuse_params.get("z_exp_a", 0.0))
        b = float(reuse_params.get("z_exp_b", 0.0))
        target = float(reuse_params.get("target_value", 1.0))

        idx_tail = np.arange(z_fit_start, Z, dtype=np.float32)
        tail = np.exp(a + b * (idx_tail - float(z_fit_start))).astype(np.float32)
        stat_model = np.empty((Z,), np.float32)
        stat_model[z_fit_start:] = tail
        stat_model[:z_fit_start] = float(tail[0]) if len(tail) else 1.0

        qs = [q_bg, snr_lo_q, snr_hi_q]
        P = _percentiles_multi_chunked(arr3d, qs, use_gpu, xy_stride=xy_stride, z_chunk=z_chunk)
        bg, qlo, qhi = P[0], P[1], P[2]
        noise_sigma = 0.5 * np.clip(qhi - qlo, 1e-6, None).astype(np.float32)
        snr_pre = (stat_model / noise_sigma).astype(np.float32)

        # AUTO boost threshold on reuse
        thr_auto = 0
        if z_boost_min_auto == "fit_start":
            thr_auto = z_fit_start
        elif z_boost_min_auto == "max_stat":
            thr_auto = int(np.argmax(stat_model))
        elif z_boost_min_auto == "max_hi":
            hi_est = bg + stat_model
            thr_auto = int(np.argmax(hi_est))

        thr = thr_auto
        if z_boost_min_frac is not None:
            thr = max(thr, int(np.floor(float(z_boost_min_frac) * Z)))
        if z_boost_min_index is not None:
            thr = max(thr, int(z_boost_min_index))

        gain_z_raw = target / np.clip(stat_model, 1e-6, None)
        gain_z = np.clip(gain_z_raw, (1.0 if boost_only_z else 1.0 / max_gain), max_gain).astype(np.float32)
        if thr > 0:
            if boost_only_z:
                gain_z[:thr] = 1.0
            else:
                gain_z[:thr] = np.minimum(gain_z[:thr], 1.0)

        z_fit_end = int(reuse_params.get("z_fit_end", Z - 1))
        info = {
            "bg": bg.astype(np.float32),
            "hi": (bg + stat_model).astype(np.float32),
            "stat": stat_model.copy(),
            "stat_model": stat_model.astype(np.float32),
            "gain_z_raw": gain_z_raw.astype(np.float32),
            "gain_z": gain_z,
            "taper_w": np.ones_like(gain_z, dtype=np.float32),
            "noise_sigma": noise_sigma,
            "snr_pre": snr_pre,
            "z_fit_start": int(z_fit_start),
            "z_fit_end": int(z_fit_end),
            "z_taper_start": int(z_fit_end),
            "z_last_boost": int(z_fit_end),
            "gain_last_boost": float(gain_z[min(z_fit_end, Z - 1)]),
            "gain_at_taper_start": float(gain_z[min(z_fit_end, Z - 1)]),
            "gain_taper": False,
            "z_exp_a": float(a),
            "z_exp_b": float(b),
            "z_model_used": "exp",
        }
        return info, target

    # ---------- FIT PATH ----------
    qs = [q_bg, q_hi, snr_lo_q, snr_hi_q, 50.0, 90.0]
    P = _percentiles_multi_chunked(arr3d, qs, use_gpu, xy_stride=xy_stride, z_chunk=z_chunk)
    bg, hi, qlo, qhi, med, p90 = P[0], P[1], P[2], P[3], P[4], P[5]
    # Pre-mask per-slice signal, kept for the QC overlay so the effect of the
    # apoptotic/mitotic object masking is visible (raw vs masked delta_z).
    stat_raw = np.clip(hi - bg, 1e-6, None).astype(np.float32)
    if debris_mask:
        # Recompute the per-slice q_hi signal with compact bright apoptotic/mitotic
        # objects masked out, so the exp fit tracks the interphase-nucleus attenuation
        # (see the debris_mask docstring). Falls back to the plain percentile per slice
        # where nothing qualifies.
        hi = _apoptotic_masked_hi(
            arr3d, bg, p90, float(q_hi), float(debris_bright_k), int(debris_area_max), hi_fallback=hi
        )
    stat = np.clip(hi - bg, 1e-6, None).astype(np.float32)
    # Noise for the CNR denominator. qlo/qhi are RAW percentiles, so on a slice
    # whose bright pixels are debris (a bead-only plane below the nuclei) the
    # spread is set by objects the fit signal has already excluded — the CNR curve
    # then reports detectability for something the correction never acts on, which
    # is why it appeared to "start at the beads". Cap a slice's noise at a small
    # multiple of the median so one debris-dominated plane cannot set it.
    noise_sigma = 0.5 * np.clip(qhi - qlo, 1e-6, None).astype(np.float32)
    if debris_mask:
        ref = float(np.nanmedian(noise_sigma))
        if np.isfinite(ref) and ref > 0:
            noise_sigma = np.minimum(noise_sigma, ref * _DEBRIS_NOISE_CLAMP).astype(np.float32)
    snr_pre = (stat / noise_sigma).astype(np.float32)

    # z_fit_start selection
    z_fit_start = 0
    if z_fit_min_index is not None:
        z_fit_start = int(np.clip(int(z_fit_min_index), 0, max(0, Z - 3)))
    elif z_fit_auto == "max_hi":
        z_fit_start = int(np.argmax(hi))
        z_fit_start = int(np.clip(z_fit_start, 0, max(0, Z - 3)))
    elif z_fit_auto == "max_stat":
        z_fit_start = int(np.argmax(stat))
        z_fit_start = int(np.clip(z_fit_start, 0, max(0, Z - 3)))

    # Restrict the fit to the bright-nuclei z-range when provided. This is
    # how lattice lightsheet datasets avoid the dim background slabs above
    # and below the nuclei dragging the exp slope toward zero.
    eff_z_lo = max(0, int(nuclei_z_lo)) if nuclei_z_lo is not None else 0
    eff_z_hi = min(Z - 1, int(nuclei_z_hi)) if nuclei_z_hi is not None else (Z - 1)

    # Auto z_fit_end: bound the exp fit at the object z-extent. Without this the fit
    # spans the out-of-focus slices above the objects, which (a) drags the exp slope
    # toward zero and (b) makes gain=target/exp(...) extrapolate a large boost onto
    # noise. Pinning eff_z_hi to z_fit_end reuses the existing "gain=1 above eff_z_hi"
    # path. Detection defaults to 'occupancy' (above-noise pixel fraction), which
    # tracks the true object extent without cutting into dim, sparsely-populated
    # object slices the way a percentile/SNR level does.
    z_peak = int(np.argmax(stat))
    occupancy = None
    # Peak SNR sets the reference for the relative snr floor (snr method only).
    snr_smooth = _smooth_1d(np.asarray(snr_pre, np.float32), model="ma", window=5)
    snr_peak = float(np.nanmax(snr_smooth[z_fit_start:])) if z_fit_start < Z else float(np.nanmax(snr_smooth))
    snr_peak = max(snr_peak, 1e-6)
    snr_end_abs = float(snr_end) * snr_peak if snr_relative else float(snr_end)
    # True when z_fit_end comes from an extent that bypassed the object-extent
    # detector (nuclei range, or a manual / trusted-crop index) -- the only case
    # the debris clamp below is for.
    extent_authoritative = nuclei_z_hi is not None or z_fit_end_index is not None
    if nuclei_z_hi is not None:
        # A manually-specified nuclei z-range (LLS) is authoritative — it already
        # bounds the object extent, so skip the auto object-extent detection.
        z_fit_end = eff_z_hi
    elif z_fit_end_index is not None:
        z_fit_end = int(np.clip(int(z_fit_end_index), z_fit_start + 2, Z - 1))
    else:
        if str(z_fit_end_auto) == "occupancy":
            # Background-robust noise for the object-presence threshold: (median - p16)
            # stays inside the background lobe until a slice is >~50% signal, whereas
            # (p84-p16)/2 (the SNR noise) inflates once a slice is signal-dense (a
            # dense object slab) and would push the threshold above dim-but-real object
            # signal, making z_fit_end cut into the objects. Equal to the SNR noise for
            # sparse slices, so sparse-nuclei behavior is unchanged.
            bg_noise = np.clip(med - qlo, 1e-6, None)
            occ_thr = float(np.median(bg)) + float(occ_k) * float(np.median(bg_noise))
            occupancy = _occupancy_chunked(arr3d, occ_thr, use_gpu, xy_stride=xy_stride, z_chunk=z_chunk)
        z_fit_end = compute_z_fit_end(
            stat,
            snr_pre,
            z_fit_start,
            z_peak,
            method=str(z_fit_end_auto),
            occupancy=occupancy,
            occ_floor=float(occ_floor),
            snr_end=snr_end_abs,
            frac=float(z_fit_end_frac),
            debounce=int(z_fit_end_debounce),
        )
    # Clamp to the deepest slice that still carries NON-DEBRIS signal. Both
    # authoritative branches above bypass the object-extent detector -- a manual /
    # LLS nuclei range pins z_fit_end to eff_z_hi, and `zatt_trust_crop_extent`
    # pins it to Z-1 on the premise that the crop already trimmed to the last
    # object slice. That premise fails when the crop's own object counter counted
    # DEBRIS: calibration beads are compact and bright, pass the crop's area
    # window, and so extend the cropped Z past the last nucleus. z_fit_end then
    # runs to the end of the stack and the exponential extrapolates a large boost
    # onto bead-and-noise planes (observed: gain 11.89 at z=701).
    #
    # `stat` is the debris-masked signal, so its own object extent is bead-free.
    # Clamping to it is a no-op whenever the trusted extent was right, and only
    # bites when the deep slices have no real signal left after masking.
    #
    # NOT applied to the auto-detected extent: that detector already measured the
    # object extent, and a frac-of-peak floor cuts into dim-but-populated deep
    # slices (a 10x attenuation is exactly what the correction exists for).
    #
    # The same holds INSIDE an authoritative extent, so the frac floor alone is not
    # the criterion: a Z-cropped stack with >10x attenuation has its deepest nuclei
    # below 10% of peak. The clamp only goes as deep as the occupancy detector's
    # object extent too, i.e. it removes slices with neither masked signal above the
    # floor NOR above-noise objects. Occupancy is computed only when the frac floor
    # would bite, so an extent that was right costs no extra pass.
    if extent_authoritative and debris_mask and debris_clamp_fit_end and z_fit_end > z_fit_start + 2:
        masked_end = compute_z_fit_end(
            stat,
            snr_pre,
            z_fit_start,
            z_peak,
            method="frac",
            frac=float(debris_clamp_frac),
            debounce=int(z_fit_end_debounce),
        )
        if masked_end < z_fit_end:
            bg_noise = np.clip(med - qlo, 1e-6, None)
            occ_thr = float(np.median(bg)) + float(occ_k) * float(np.median(bg_noise))
            occupied_end = compute_z_fit_end(
                stat,
                snr_pre,
                z_fit_start,
                z_peak,
                method="occupancy",
                occupancy=_occupancy_chunked(arr3d, occ_thr, use_gpu, xy_stride=xy_stride, z_chunk=z_chunk),
                occ_floor=float(occ_floor),
                debounce=int(z_fit_end_debounce),
            )
            masked_end = max(masked_end, occupied_end)
        # Never clamp the fit below three slices: a two-slice "fit" is not a fit.
        if masked_end < z_fit_end and masked_end >= max(eff_z_lo, z_fit_start) + 2:
            logging.warning(
                f"[z-attenuation] z_fit_end {z_fit_end} -> {masked_end}: the debris-masked "
                f"signal falls below {debris_clamp_frac:.0%} of peak and no above-noise objects "
                f"remain above z={masked_end}, so the slices above it carry no non-debris signal. The larger extent came from "
                f"a trusted crop or a manual/LLS nuclei range; boosting through it would "
                f"amplify noise. Set zatt_debris_clamp_fit_end=False to keep the larger extent."
            )
            z_fit_end = masked_end

    eff_z_hi = min(eff_z_hi, z_fit_end)

    fit_lo = max(z_fit_start, eff_z_lo)
    fit_hi = eff_z_hi

    # model along z
    if z_model == "exp":
        idx_tail = np.arange(fit_lo, fit_hi + 1, dtype=np.float32)
        y_tail = np.log(np.clip(stat[fit_lo : fit_hi + 1], 1e-9, None))
        if len(idx_tail) < 3:
            stat_model = _smooth_1d(stat, model="ma", window=5)
            z_exp_a = np.nan
            z_exp_b = np.nan
            z_model_used = "ma"
        else:
            z_exp_b, z_exp_a = np.polyfit(idx_tail - float(fit_lo), y_tail, 1)
            stat_model = np.empty_like(stat, dtype=np.float32)
            full_idx = np.arange(Z, dtype=np.float32)
            stat_model[:] = np.exp(z_exp_a + z_exp_b * (full_idx - float(fit_lo))).astype(np.float32)
            # Pin background slabs outside the nuclei z-range to the model
            # value at the edge so the gain is identity there.
            if eff_z_lo > 0:
                stat_model[:eff_z_lo] = float(stat_model[eff_z_lo])
            if eff_z_hi < Z - 1:
                stat_model[eff_z_hi + 1 :] = float(stat_model[eff_z_hi])
            z_model_used = "exp"
    else:
        stat_model = _smooth_1d(stat, model=z_model, window=9)
        z_exp_a = np.nan
        z_exp_b = np.nan
        z_model_used = z_model

    # Target percentile computed on the bright-nuclei range only when it
    # was restricted — using the full stack would average background in.
    target_src = stat[eff_z_lo : eff_z_hi + 1] if (eff_z_lo > 0 or eff_z_hi < Z - 1) else stat
    target = float(xp_percentile(target_src, float(target_percentile)))
    gain_z_raw = target / np.clip(stat_model, 1e-6, None)
    gain_z = np.clip(gain_z_raw, (1.0 if boost_only_z else 1.0 / max_gain), max_gain).astype(np.float32)

    # AUTO boost threshold on fit path
    thr_auto = 0
    if z_boost_min_auto == "fit_start":
        thr_auto = z_fit_start
    elif z_boost_min_auto == "max_stat":
        thr_auto = int(np.argmax(stat))
    elif z_boost_min_auto == "max_hi":
        thr_auto = int(np.argmax(hi))

    thr = thr_auto
    if z_boost_min_frac is not None:
        thr = max(thr, int(np.floor(float(z_boost_min_frac) * Z)))
    if z_boost_min_index is not None:
        thr = max(thr, int(z_boost_min_index))
    if thr > 0:
        if boost_only_z:
            gain_z[:thr] = 1.0
        else:
            gain_z[:thr] = np.minimum(gain_z[:thr], 1.0)

    # Positional boundary taper: ease the gain to 1 only in the last
    # gain_taper_width slices below the object boundary z_fit_end (gain is pinned
    # to 1 above it anyway). Full boost is kept through the whole object range —
    # including the dim, sparsely-populated upper slices — so we do NOT taper on
    # signal level. `taper_w` is the per-slice weight (1 = full boost, 0 = identity).
    taper_w = np.ones_like(gain_z, dtype=np.float32)
    if gain_taper:
        gain_z, taper_w = apply_boundary_taper(gain_z, int(eff_z_hi), width=int(gain_taper_width))

    # Outside the nuclei z-range, pin gain to identity so we don't try to
    # amplify the dim background slabs of an LLS deskewed volume or the
    # out-of-focus slices above z_fit_end.
    if eff_z_lo > 0:
        gain_z[:eff_z_lo] = 1.0
    if eff_z_hi < Z - 1:
        gain_z[eff_z_hi + 1 :] = 1.0

    # Inspection anchors for the QC plot / CSV: where the boundary taper begins and
    # the last slice that still receives a real boost (and its gain value).
    taper_below = np.where((np.arange(Z) >= z_peak) & (taper_w < 0.999))[0]
    z_taper_start = int(taper_below[0]) if taper_below.size else int(eff_z_hi)
    boosted = np.where(gain_z > 1.0 + 1e-3)[0]
    z_last_boost = int(boosted[-1]) if boosted.size else int(z_fit_start)
    gain_last_boost = float(gain_z[z_last_boost])
    gain_at_taper_start = float(gain_z[min(z_taper_start, Z - 1)])

    info = {
        "bg": bg.astype(np.float32),
        "hi": hi.astype(np.float32),
        "stat": stat,
        "stat_raw": stat_raw,
        "stat_model": stat_model.astype(np.float32),
        "gain_z_raw": gain_z_raw.astype(np.float32),
        "gain_z": gain_z,
        "taper_w": taper_w,
        "noise_sigma": noise_sigma,
        "snr_pre": snr_pre,
        "z_fit_start": int(z_fit_start),
        "z_fit_end": int(z_fit_end),
        "z_taper_start": int(z_taper_start),
        "z_last_boost": int(z_last_boost),
        "gain_last_boost": float(gain_last_boost),
        "gain_at_taper_start": float(gain_at_taper_start),
        "gain_taper": bool(gain_taper),
        "z_exp_a": float(z_exp_a),
        "z_exp_b": float(z_exp_b),
        "z_model_used": z_model_used,
        "nuclei_z_lo": int(eff_z_lo),
        "nuclei_z_hi": int(eff_z_hi),
    }
    return info, target


# Volumes whose float32 working set (input upcast + output) would exceed this
# many bytes are routed through the streaming writer instead of materializing
# the full float32 volume on GPU+host. ~3GB input -> ~12GB working set is the
# documented OOM regime for z_attenuation (see CLAUDE.md "Known Issues").
_FULL_APPLY_BYTE_BUDGET = 3 * 1024**3
# Default z-chunk for auto-delegated streaming (matches the apply-step default).
_STREAM_FALLBACK_Z_CHUNK = 64


def _should_stream_apply(vol3d) -> bool:
    """True when the float32 working set (~4x input bytes) exceeds the budget, or the input is
    read lazily (a TiffZStack: the whole-volume apply would decode it all at once)."""
    return not isinstance(vol3d, np.ndarray) or int(vol3d.nbytes) * 4 > _FULL_APPLY_BYTE_BUDGET


# ---------------- apply (STREAMING), original dtype, uniform scale_factor ----------------
def apply_and_write_full(
    vol3d,
    info,
    t_gain: float,
    use_gpu: bool,
    scale_factor: float,
    out_path: Path,
    compress: bool,
    photometric="minisblack",
    z_apply_chunk: int = _STREAM_FALLBACK_Z_CHUNK,
):
    """Apply gains to full volume and write once via imwrite after squeezing axes.

    Large volumes (float32 working set over ``_FULL_APPLY_BYTE_BUDGET``) are
    transparently delegated to :func:`apply_and_write_streaming`, which never
    holds the full float32 volume in memory and so avoids the documented OOM.
    The caller's configured ``z_apply_chunk`` is honored for that fallback.
    """
    if _should_stream_apply(vol3d):
        apply_and_write_streaming(
            vol3d,
            info,
            t_gain,
            use_gpu,
            z_apply_chunk,
            scale_factor,
            out_path,
            compress,
            photometric=photometric,
        )
        return
    dtype = vol3d.dtype
    dtype_max_val = np.iinfo(dtype).max if np.issubdtype(dtype, np.integer) else None
    if use_gpu and _HAVE_CUPY:
        g = cp.asarray(vol3d, dtype=cp.float32)
        bg = cp.asarray(info["bg"], dtype=cp.float32)[:, None, None]
        gz = cp.asarray(info["gain_z"], dtype=cp.float32)[:, None, None]
        out = (g - bg) * (gz * float(t_gain)) * float(scale_factor)
        if dtype_max_val is not None:
            out = cp.clip(out, 0, float(dtype_max_val)).astype(dtype, copy=False)
        else:
            out = cp.maximum(out, 0).astype(dtype, copy=False)
        out_np = cp.asnumpy(out)
        del g, bg, gz, out
    else:
        a = vol3d.astype(np.float32, copy=False)
        bg = info["bg"][:, None, None]
        gz = info["gain_z"][:, None, None]
        tmp = (a - bg) * (gz * float(t_gain)) * float(scale_factor)
        if dtype_max_val is not None:
            out_np = np.clip(tmp, 0, dtype_max_val).astype(dtype, copy=False)
        else:
            out_np = np.maximum(tmp, 0).astype(dtype, copy=False)

    out_np = np.squeeze(out_np)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if compress:
        try:
            # Use zstd for faster compression with similar ratio (releases GIL)
            imwrite(
                str(out_path),
                out_np,
                photometric=photometric,
                compression="zstd",
                compressionargs={"level": 3},
                metadata={"axes": "ZYX"},
            )
        except TypeError:
            imwrite(str(out_path), out_np, photometric=photometric, compression="zstd", metadata={"axes": "ZYX"})
    else:
        imwrite(str(out_path), out_np, photometric=photometric, metadata={"axes": "ZYX"})


def apply_and_write_streaming(
    vol3d,
    info,
    t_gain: float,
    use_gpu: bool,
    z_apply_chunk: int,
    scale_factor: float,
    out_path: Path,
    compress: bool,
    photometric="minisblack",
):
    """Apply in z-chunks and write each page directly; avoids allocating a full output array."""
    dtype = vol3d.dtype
    Z = int(vol3d.shape[0])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # float32 chunk + float32 result + uint16 output beside the input chunk.
    plane_bytes = int(vol3d.shape[1]) * int(vol3d.shape[2]) * np.dtype(dtype).itemsize
    z_apply_chunk = _apply_chunk_planes(z_apply_chunk, plane_bytes, 6.0)

    with TiffWriter(str(out_path), bigtiff=True) as tw:
        _height, _width = int(vol3d.shape[1]), int(vol3d.shape[2])
        dtype_max_val = np.iinfo(dtype).max if np.issubdtype(dtype, np.integer) else None
        page_num = 0
        for s in range(0, Z, z_apply_chunk):
            e = min(Z, s + z_apply_chunk)
            if use_gpu and _HAVE_CUPY:
                g = cp.asarray(vol3d[s:e], dtype=cp.float32)
                bg = cp.asarray(info["bg"][s:e], dtype=cp.float32)[:, None, None]
                gz = cp.asarray(info["gain_z"][s:e], dtype=cp.float32)[:, None, None]
                chunk = (g - bg) * (gz * float(t_gain)) * float(scale_factor)
                if dtype_max_val is not None:
                    chunk = cp.clip(chunk, 0, float(dtype_max_val)).astype(dtype, copy=False)
                else:
                    chunk = cp.maximum(chunk, 0).astype(dtype, copy=False)
                buf = cp.asnumpy(chunk)
                del g, bg, gz, chunk
            else:
                a = vol3d[s:e].astype(np.float32, copy=False)
                bg = info["bg"][s:e][:, None, None]
                gz = info["gain_z"][s:e][:, None, None]
                tmp = (a - bg) * (gz * float(t_gain)) * float(scale_factor)
                if dtype_max_val is not None:
                    buf = np.clip(tmp, 0, dtype_max_val).astype(dtype, copy=False)
                else:
                    buf = np.maximum(tmp, 0).astype(dtype, copy=False)

            page_num += buf.shape[0]

            # metadata=None keeps tifffile from emitting per-write shaped
            # series metadata; without it every chunk became its own series
            # and imread() silently returned only the first z_apply_chunk
            # slices. With it all chunks land in one uniform series and
            # read-back yields the full (Z, H, W) volume.
            if compress:
                try:
                    tw.write(
                        buf,
                        photometric=photometric,
                        compression="zstd",
                        compressionargs={"level": 3},
                        metadata=None,
                    )
                except TypeError:
                    tw.write(buf, photometric=photometric, compression="zstd", metadata=None)
            else:
                tw.write(buf, photometric=photometric, metadata=None)
            del buf


def apply_and_write_full_async(
    vol3d,
    info,
    t_gain: float,
    use_gpu: bool,
    scale_factor: float,
    out_path: Path,
    compress: bool,
    saver: PipelinedTiffSaver,
    photometric="minisblack",
    z_apply_chunk: int = _STREAM_FALLBACK_Z_CHUNK,
):
    """Apply gains to full volume and queue async write via PipelinedTiffSaver.

    This variant returns immediately after queuing the write, allowing the caller
    to continue processing while I/O happens in the background.

    Large volumes (float32 working set over ``_FULL_APPLY_BYTE_BUDGET``) are
    delegated to the synchronous streaming writer to avoid the documented OOM;
    the async fast-path is reserved for volumes small enough to materialize
    safely. The caller's configured ``z_apply_chunk`` is honored for that
    fallback.
    """
    if _should_stream_apply(vol3d):
        apply_and_write_streaming(
            vol3d,
            info,
            t_gain,
            use_gpu,
            z_apply_chunk,
            scale_factor,
            out_path,
            compress,
            photometric=photometric,
        )
        return
    dtype = vol3d.dtype
    dtype_max_val = np.iinfo(dtype).max if np.issubdtype(dtype, np.integer) else None
    if use_gpu and _HAVE_CUPY:
        g = cp.asarray(vol3d, dtype=cp.float32)
        bg = cp.asarray(info["bg"], dtype=cp.float32)[:, None, None]
        gz = cp.asarray(info["gain_z"], dtype=cp.float32)[:, None, None]
        out = (g - bg) * (gz * float(t_gain)) * float(scale_factor)
        if dtype_max_val is not None:
            out = cp.clip(out, 0, float(dtype_max_val)).astype(dtype, copy=False)
        else:
            out = cp.maximum(out, 0).astype(dtype, copy=False)
        out_np = cp.asnumpy(out)
        del g, bg, gz, out
    else:
        a = vol3d.astype(np.float32, copy=False)
        bg = info["bg"][:, None, None]
        gz = info["gain_z"][:, None, None]
        tmp = (a - bg) * (gz * float(t_gain)) * float(scale_factor)
        if dtype_max_val is not None:
            out_np = np.clip(tmp, 0, dtype_max_val).astype(dtype, copy=False)
        else:
            out_np = np.maximum(tmp, 0).astype(dtype, copy=False)

    out_np = np.squeeze(out_np)
    # Queue async write - returns immediately
    saver.save_async(out_path, out_np, compress, photometric=photometric)


def _oblique_gain_fields(info, Z: int, H: int, W: int) -> tuple[Callable[[int], np.ndarray], float, float, float]:
    """Precompute the oblique gain field shared by the full and streaming apply paths.

    Returns ``(slice_gain, lower, max_gain, bg_scalar)`` where ``slice_gain(z)``
    is the unclipped ``(H, W)`` gain for slice ``z``.

    When the fit recorded its t band (``oblique_t_fit_lo/hi``), the per-voxel
    ``t = z + m_y*y + m_x*x`` is clamped to it before the exponential, exactly as
    the per-z summary is: the exponential is only evidence inside the band it was
    fitted on, and extrapolating past it boosted voxels beyond the band by more
    than the fitted gain at the band edge.
    """
    alpha = float(info["oblique_alpha"])
    beta = float(info["oblique_beta"])
    m_x = float(info["oblique_m_x"])
    m_y = float(info["oblique_m_y"])
    target = float(info.get("oblique_target", 1.0))
    max_gain = float(info.get("oblique_max_gain", 10.0))
    boost_only_z = bool(info.get("oblique_boost_only_z", True))
    bg_arr = np.asarray(info["bg"], dtype=np.float64)
    bg_scalar = float(np.nanmedian(bg_arr[np.isfinite(bg_arr)])) if np.any(np.isfinite(bg_arr)) else 0.0
    lower = 1.0 if boost_only_z else 1.0 / float(max_gain)

    y_idx = np.arange(H, dtype=np.float32)
    x_idx = np.arange(W, dtype=np.float32)
    t_lo, t_hi = info.get("oblique_t_fit_lo"), info.get("oblique_t_fit_hi")
    if t_lo is not None and t_hi is not None and np.isfinite(alpha) and np.isfinite(beta):
        t_yx = (m_y * y_idx[:, None] + m_x * x_idx[None, :]).astype(np.float32)
        lo_f, hi_f = float(t_lo), float(t_hi)

        def clamped_slice_gain(z: int) -> np.ndarray:
            t = np.clip(t_yx + np.float32(z), lo_f, hi_f)
            return (float(target) * np.exp(-(alpha * t + beta))).astype(np.float32)

        return clamped_slice_gain, lower, max_gain, bg_scalar

    z_idx = np.arange(Z, dtype=np.float32)
    g_z_factor = (float(target) * np.exp(-(alpha * z_idx + beta))).astype(np.float32)
    g_y = np.exp(-alpha * m_y * y_idx).astype(np.float32)
    g_x = np.exp(-alpha * m_x * x_idx).astype(np.float32)
    yx_gain = (g_y[:, None] * g_x[None, :]).astype(np.float32)
    # NaN/inf in the fit (degenerate volume) becomes identity gain so the
    # apply step can't poison the output with NaNs propagated through clip.
    if not np.isfinite(g_z_factor).all():
        g_z_factor = np.where(np.isfinite(g_z_factor), g_z_factor, 1.0).astype(np.float32)
    if not np.isfinite(yx_gain).all():
        yx_gain = np.where(np.isfinite(yx_gain), yx_gain, 1.0).astype(np.float32)

    def separable_slice_gain(z: int) -> np.ndarray:
        return g_z_factor[z] * yx_gain

    return separable_slice_gain, lower, max_gain, bg_scalar


def _apply_oblique_slice(
    vol_z,
    slice_gain: np.ndarray,
    lower: float,
    max_gain: float,
    bg_scalar: float,
    t_gain: float,
    scale_factor: float,
    dtype,
    dtype_max_val,
) -> np.ndarray:
    """Apply the oblique gain to one z-slice; upcasts only that slice to f32."""
    np.clip(slice_gain, lower, float(max_gain), out=slice_gain)
    a_z = vol_z.astype(np.float32, copy=False)
    tmp = (a_z - bg_scalar) * slice_gain * float(t_gain) * float(scale_factor)
    if dtype_max_val is not None:
        return np.clip(tmp, 0, dtype_max_val).astype(dtype, copy=False)
    return np.maximum(tmp, 0).astype(dtype, copy=False)


def apply_and_write_oblique_streaming(
    vol3d,
    info,
    t_gain: float,
    scale_factor: float,
    out_path: Path,
    compress: bool,
    photometric: str = "minisblack",
    z_apply_chunk: int = _STREAM_FALLBACK_Z_CHUNK,
):
    """Oblique-gain apply in z-chunks, writing each chunk directly to the TIFF.

    Mirrors :func:`apply_and_write_streaming`: only one z-chunk (plus the
    precomputed 2D gain field) is ever resident in float32, so neither the
    full float32 input nor a full output array is materialized. Per-voxel
    values are computed by the same :func:`_apply_oblique_slice` used by the
    full path and are therefore identical.
    """
    dtype = vol3d.dtype
    dtype_max_val = np.iinfo(dtype).max if np.issubdtype(dtype, np.integer) else None
    Z, H, W = vol3d.shape
    slice_gain_at, lower, max_gain, bg_scalar = _oblique_gain_fields(info, Z, H, W)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    z_apply_chunk = _apply_chunk_planes(z_apply_chunk, int(H) * int(W) * np.dtype(dtype).itemsize, 2.0)

    with TiffWriter(str(out_path), bigtiff=True) as tw:
        for s in range(0, Z, z_apply_chunk):
            e = min(Z, s + z_apply_chunk)
            buf = np.empty((e - s, H, W), dtype=dtype)
            for z in range(s, e):
                buf[z - s] = _apply_oblique_slice(
                    vol3d[z],
                    slice_gain_at(z),
                    lower,
                    max_gain,
                    bg_scalar,
                    t_gain,
                    scale_factor,
                    dtype,
                    dtype_max_val,
                )
            # metadata=None keeps tifffile from emitting per-write shaped
            # series metadata, so every chunk lands in one uniform series and
            # imread() returns the full (Z, H, W) volume on read-back.
            if compress:
                try:
                    tw.write(
                        buf,
                        photometric=photometric,
                        compression="zstd",
                        compressionargs={"level": 3},
                        metadata=None,
                    )
                except TypeError:
                    tw.write(buf, photometric=photometric, compression="zstd", metadata=None)
            else:
                tw.write(buf, photometric=photometric, metadata=None)
            del buf


def apply_and_write_oblique_full(
    vol3d,
    info,
    t_gain: float,
    scale_factor: float,
    out_path: Path,
    compress: bool,
    photometric: str = "minisblack",
):
    """Apply a per-voxel oblique-axis gain field and write the volume.

    Used for lattice lightsheet datasets where the illumination axis is
    tilted relative to the deskewed z-axis. The gain is
    ``g(x, y, z) = clip(target * exp(-(α·(m_x·x + m_y·y + z) + β)), lower, max)``
    which is separable into three 1D exponentials over x, y, z so we
    compute G_x[W], G_y[H], G_z[Z] once and apply z-slice by z-slice.

    Large volumes (float32 working set over ``_FULL_APPLY_BYTE_BUDGET``) are
    transparently delegated to :func:`apply_and_write_oblique_streaming`,
    which computes the same per-voxel values but never holds a full output
    array (mirroring the :func:`apply_and_write_full` delegation). The
    non-streamed path below also upcasts only one z-slice to float32 at a
    time, so the full float32 input copy of the previous implementation is
    gone in both regimes.
    """
    if _should_stream_apply(vol3d):
        apply_and_write_oblique_streaming(
            vol3d,
            info,
            t_gain,
            scale_factor,
            out_path,
            compress,
            photometric=photometric,
        )
        return
    dtype = vol3d.dtype
    dtype_max_val = np.iinfo(dtype).max if np.issubdtype(dtype, np.integer) else None
    Z, H, W = vol3d.shape
    slice_gain_at, lower, max_gain, bg_scalar = _oblique_gain_fields(info, Z, H, W)

    out_np = np.empty(vol3d.shape, dtype=dtype)
    for z in range(Z):
        out_np[z] = _apply_oblique_slice(
            vol3d[z],
            slice_gain_at(z),
            lower,
            max_gain,
            bg_scalar,
            t_gain,
            scale_factor,
            dtype,
            dtype_max_val,
        )

    out_np = np.squeeze(out_np)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if compress:
        try:
            imwrite(
                str(out_path),
                out_np,
                photometric=photometric,
                compression="zstd",
                compressionargs={"level": 3},
                metadata={"axes": "ZYX"},
            )
        except TypeError:
            imwrite(str(out_path), out_np, photometric=photometric, compression="zstd", metadata={"axes": "ZYX"})
    else:
        imwrite(str(out_path), out_np, photometric=photometric, metadata={"axes": "ZYX"})


# ---------------- time stat & model chooser ----------------
def _bead_halos_sparse(vol3d, sat_thr: float, step: int, r_z: int, r_xy: int, voxel_xy_um: float, voxel_z_um: float):
    """The ``(z, y, x, halo)`` exclusions ``_debris_suppressed_mips`` builds, from the saturated voxels alone.

    Same components (``ndi.label``'s face connectivity), same per-bead padded boxes and
    seeds (every saturated voxel inside the box), same distance transform -- but read
    one z-chunk at a time and labelled from the voxel list, so no mask of the bounding
    box of all beads is ever built.
    """
    from scipy import ndimage as ndi
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n_z, n_y, n_x = (int(d) for d in vol3d.shape)
    coords = []
    for z0 in range(0, n_z, step):
        zz, yy, xx = np.nonzero(np.asarray(vol3d[z0 : z0 + step]) >= sat_thr)
        if zz.size:
            coords.append(np.stack([zz + z0, yy, xx], axis=1))
    if not coords:
        return []
    pts = np.concatenate(coords).astype(np.int64)
    flat = np.ravel_multi_index((pts[:, 0], pts[:, 1], pts[:, 2]), (n_z, n_y, n_x))
    order = np.argsort(flat)
    pts, flat = pts[order], flat[order]
    rows, cols = [], []
    for axis, stride_ in enumerate((n_y * n_x, n_x, 1)):
        nb = flat + stride_
        ok = pts[:, axis] + 1 < (n_z, n_y, n_x)[axis]
        hit = np.searchsorted(flat, nb[ok])
        hit = np.minimum(hit, flat.size - 1)
        same = flat[hit] == nb[ok]
        rows.append(np.flatnonzero(ok)[same])
        cols.append(hit[same])
    r = np.concatenate(rows)
    c = np.concatenate(cols)
    graph = coo_matrix((np.ones(r.size, dtype=np.int8), (r, c)), shape=(flat.size, flat.size))
    n_comp, label = connected_components(graph, directed=False)
    exclusions = []
    # One grouping pass, and each box's candidates from a z range of pts (sorted by flat
    # index, so by z): a scan of every point per component cost beads x saturated voxels.
    by_label = np.argsort(label, kind="stable")
    members = np.split(pts[by_label], np.cumsum(np.bincount(label, minlength=n_comp))[:-1])
    zcol = pts[:, 0]
    for member in members:
        z_lo_b, z_hi_b = max(0, int(member[:, 0].min()) - r_z), min(n_z, int(member[:, 0].max()) + 1 + r_z)
        y_lo_b, y_hi_b = max(0, int(member[:, 1].min()) - r_xy), min(n_y, int(member[:, 1].max()) + 1 + r_xy)
        x_lo_b, x_hi_b = max(0, int(member[:, 2].min()) - r_xy), min(n_x, int(member[:, 2].max()) + 1 + r_xy)
        cand = pts[np.searchsorted(zcol, z_lo_b) : np.searchsorted(zcol, z_hi_b)]
        inside = (cand[:, 1] >= y_lo_b) & (cand[:, 1] < y_hi_b) & (cand[:, 2] >= x_lo_b) & (cand[:, 2] < x_hi_b)
        seed = np.zeros((z_hi_b - z_lo_b, y_hi_b - y_lo_b, x_hi_b - x_lo_b), dtype=bool)
        sp = cand[inside]
        seed[sp[:, 0] - z_lo_b, sp[:, 1] - y_lo_b, sp[:, 2] - x_lo_b] = True
        dist = ndi.distance_transform_edt(
            ~seed, sampling=(float(voxel_z_um or voxel_xy_um), float(voxel_xy_um), float(voxel_xy_um))
        )
        exclusions.append((z_lo_b, y_lo_b, x_lo_b, dist <= float(BEAD_HALO_DILATE_UM)))
    return exclusions


def _debris_suppressed_mips(
    vol3d,
    q_bg: float,
    bright_k: float,
    area_max: int,
    nz_lo: int,
    nz_hi: int,
    use_gpu: bool,
    xy_stride: int,
    z_chunk: int,
    voxel_xy_um: float = 0.145,
    voxel_z_um: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """XZ/YZ max-projections with compact bright debris removed, plus a display vmax.

    A calibration bead saturates its voxels, so on a raw MIP it is the brightest
    thing in the frame and ``percentile(mip, 99.5)`` is set by beads. Every nucleus
    then renders near-black and the tilt-validation page shows a field of dots with
    no visible cells -- the panel cannot validate a beam axis fitted to nuclei when
    the nuclei are invisible.

    Removes beads ONLY, by saturation, and leaves everything else alone. The
    per-slice component criterion the fit uses is deliberately not applied here:
    on a real volume it rewrote 30% of the projection -- every noise component in
    the background, plus large patches of spheroid wherever a bead had merged into
    the surrounding tissue -- and left flat holes across the image. The saturation
    ball touches 5%, all of it bead.

    ``vmax`` comes from the masked projection inside the nuclei z-range, which is
    the population the contrast should serve.
    """
    from scipy import ndimage as ndi

    bg = _percentiles_multi_chunked(vol3d, [q_bg], use_gpu, xy_stride=xy_stride, z_chunk=z_chunk)[0]

    sat_thr = saturation_threshold(vol3d)
    n_z, n_y, n_x = (int(d) for d in np.shape(vol3d))
    # Bead-halo exclusions as (z, y, x) box origin + boolean mask, applied per z-chunk
    # below. A float32 copy of the whole volume (2.8 GB on a 690M-voxel lattice stack)
    # plus nanmax's own NaN-filled copy of it was the peak of this QC-only path.
    exclusions: list[tuple[int, int, int, np.ndarray]] = []

    # Beads first, by saturation. Their SATURATED CORE is only ~1-1.5 um across,
    # but the PSF halo around it stays above the level of real signal out to about
    # 3 um, so seeding on saturation and growing by BEAD_HALO_DILATE_UM removes the
    # whole object. Doing this by area instead does not work: the per-slice bright
    # threshold is low enough that beads sit inside 4,000-14,000 px components.
    #
    # The growth is a 3D BALL, not a per-slice disk. A bead spans many z-planes but
    # only saturates near its centre, so a 2D dilation clears a disk on the
    # saturated slices and leaves the halo on the slices above and below -- which
    # renders as a bright cap over and under a dark bar through every bead.
    r_xy = max(1, int(round(float(BEAD_HALO_DILATE_UM) / max(float(voxel_xy_um), 1e-6))))
    r_z = max(1, int(round(float(BEAD_HALO_DILATE_UM) / max(float(voxel_z_um or voxel_xy_um), 1e-6))))
    step = max(1, int(z_chunk))
    # Locate the saturated voxels one z-chunk at a time, so the mask and its labels
    # only ever cover their (halo-padded) bounding box, not the whole volume.
    sat_box: list[int] | None = None  # [z_lo, z_hi, y_lo, y_hi, x_lo, x_hi]
    for z0 in range(0, n_z, step):
        z1 = min(n_z, z0 + step)
        sat_chunk = np.asarray(vol3d[z0:z1]) >= sat_thr
        if not sat_chunk.any():
            continue
        zz = np.flatnonzero(sat_chunk.any(axis=(1, 2)))
        yy = np.flatnonzero(sat_chunk.any(axis=(0, 2)))
        xx = np.flatnonzero(sat_chunk.any(axis=(0, 1)))
        found = [z0 + zz[0], z0 + zz[-1] + 1, yy[0], yy[-1] + 1, xx[0], xx[-1] + 1]
        if sat_box is None:
            sat_box = [int(v) for v in found]
        else:
            sat_box = [
                int(min(a, b)) if k % 2 == 0 else int(max(a, b))
                for k, (a, b) in enumerate(zip(sat_box, found, strict=True))
            ]
    if sat_box is not None:
        # Pad by the halo radius so every bead's dilated box below lies inside it.
        oz, oy, ox = max(0, sat_box[0] - r_z), max(0, sat_box[2] - r_xy), max(0, sat_box[4] - r_xy)
        ez, ey, ex = min(n_z, sat_box[1] + r_z), min(n_y, sat_box[3] + r_xy), min(n_x, sat_box[5] + r_xy)
        if _is_lazy(vol3d):
            # Beads spread over a large stack make that box most of the volume: build the
            # same per-bead halos from the sparse saturated voxels instead.
            exclusions = _bead_halos_sparse(vol3d, sat_thr, step, r_z, r_xy, voxel_xy_um, voxel_z_um)
            sat_box = None
    if sat_box is not None:
        sat = np.asarray(vol3d[oz:ez, oy:ey, ox:ex]) >= sat_thr
        # Only a handful of beads exist (16 on a real 702-plane volume, ~6000
        # saturated voxels), so work in a padded box per bead rather than running a
        # distance transform over 690M voxels.
        lab_sat, n_sat = ndi.label(sat)
        for comp_slice in ndi.find_objects(lab_sat):
            if comp_slice is None:
                continue
            zs, ys, xs = comp_slice
            z_lo_b, z_hi_b = max(0, oz + zs.start - r_z), min(n_z, oz + zs.stop + r_z)
            y_lo_b, y_hi_b = max(0, oy + ys.start - r_xy), min(n_y, oy + ys.stop + r_xy)
            x_lo_b, x_hi_b = max(0, ox + xs.start - r_xy), min(n_x, ox + xs.stop + r_xy)
            seed = sat[z_lo_b - oz : z_hi_b - oz, y_lo_b - oy : y_hi_b - oy, x_lo_b - ox : x_hi_b - ox]
            if not seed.any():
                continue
            # Anisotropy-aware distance: sampling scales each axis into microns.
            dist = ndi.distance_transform_edt(
                ~seed, sampling=(float(voxel_z_um or voxel_xy_um), float(voxel_xy_um), float(voxel_xy_um))
            )
            # EXCLUDE from the projection rather than overwrite. The halo reaches
            # ~4.5 um, which is a 9 um ball -- nucleus-sized -- so writing the slice
            # background into it punches a flat patch of dead tissue into the MIP
            # (verified against the unmasked projection at the same vmax, which has
            # no such patches). NaN drops these voxels out of the nanmax below, so
            # the ray still reports whatever real signal lies in front of or behind
            # the bead.
            exclusions.append((z_lo_b, y_lo_b, x_lo_b, dist <= float(BEAD_HALO_DILATE_UM)))
        del lab_sat, sat

    # Both projections are per z-plane, so building them one z-chunk at a time is
    # exact and holds only one chunk as float32.
    xz = np.empty((n_z, n_x), dtype=np.float32)
    yz = np.empty((n_z, n_y), dtype=np.float32)
    for z0 in range(0, n_z, step):
        z1 = min(n_z, z0 + step)
        chunk = np.array(vol3d[z0:z1], dtype=np.float32)  # always a copy: NaN is written in
        for bz, by, bx, halo in exclusions:
            lo, hi = max(z0, bz), min(z1, bz + halo.shape[0])
            if lo < hi:
                chunk[lo - z0 : hi - z0, by : by + halo.shape[1], bx : bx + halo.shape[2]][halo[lo - bz : hi - bz]] = (
                    np.nan
                )
        with warnings.catch_warnings():
            # An all-NaN ray is legitimate (a bead against empty background) and comes
            # back as NaN, which is filled with the slice background just below.
            warnings.simplefilter("ignore", category=RuntimeWarning)
            xz[z0:z1] = np.nanmax(chunk, axis=1)
            yz[z0:z1] = np.nanmax(chunk, axis=2)
    bg_col = np.asarray(bg, dtype=np.float32)
    xz = np.where(np.isfinite(xz), xz, bg_col[:, None])
    yz = np.where(np.isfinite(yz), yz, bg_col[:, None])

    # Scale from the MIPs, not the volume: a percentile over the volume is
    # background, because nuclei occupy well under 1% of voxels, and it renders
    # every nucleus blown out. The projection is what the page displays and is
    # where the nuclei actually dominate. Restrict to the nuclei z-band when that
    # band is a plausible one -- a band covering a tiny slice of the stack is the
    # signature of a z-range that locked onto debris, and scaling to it would hide
    # exactly the failure this page exists to show.
    lo = max(0, min(int(nz_lo), n_z - 1))
    hi = max(lo + 1, min(int(nz_hi) + 1, n_z))
    use_band = (hi - lo) >= max(3, int(0.05 * n_z))
    ref = (
        np.concatenate([xz[lo:hi].ravel(), yz[lo:hi].ravel()]) if use_band else np.concatenate([xz.ravel(), yz.ravel()])
    )
    vmax = float(np.percentile(ref, 99.5)) if ref.size else 1.0
    if not np.isfinite(vmax) or vmax <= 0:
        vmax = float(max(xz.max(), yz.max())) if xz.size else 1.0
    return xz, yz, float(vmax)


def _draw_beam_axis_arrow(ax, slope: float, n_lat: int, n_z: int, arrow_sign: float) -> None:
    """Draw a fixed-length beam-axis arrow centred in an MIP panel.

    The beam axis is ``lateral(z) = centre + slope * (z - z_centre)``. Drawing it
    by its two endpoints at z=0 and z=Z-1 puts the arrow head at
    ``centre + slope * Z/2`` laterally, which leaves the panel entirely once
    |slope| exceeds ``n_lat / n_z``: a real m_x of -4.928 over 702 z-planes lands
    at x=-1225 and x=+2230 on a panel spanning x=[0, 1000]. The arrow is then
    invisible AND its label -- matplotlib does not clip text to the axes -- is
    drawn far outside, which is what tight_layout was reserving half the figure
    width for.

    So take the *direction* from the slope and the *length* from the panel: two
    points either side of centre are mapped through ``transLimits`` (which honours
    the inverted y of ``origin="upper"``), normalised, and redrawn as a fixed
    fraction of the panel. The arrow then always renders, at a readable size, and
    still points the right way.
    """
    z_centre, lat_centre = n_z / 2.0, n_lat / 2.0
    dz = max(n_z / 4.0, 1.0)
    lo = ax.transLimits.transform((lat_centre - slope * dz, z_centre - dz))
    hi = ax.transLimits.transform((lat_centre + slope * dz, z_centre + dz))

    dx, dy = (hi[0] - lo[0]), (hi[1] - lo[1])
    if arrow_sign <= 0:
        dx, dy = -dx, -dy
    norm = float(np.hypot(dx, dy))
    if not np.isfinite(norm) or norm <= 0:
        return
    half = 0.17  # half the arrow length, in axes-fraction units
    ux, uy = dx / norm * half, dy / norm * half

    ax.annotate(
        "",
        xy=(0.5 + ux, 0.5 + uy),
        xytext=(0.5 - ux, 0.5 - uy),
        xycoords="axes fraction",
        textcoords="axes fraction",
        arrowprops={"arrowstyle": "-|>", "color": "red", "lw": 2.0, "mutation_scale": 20},
    )
    # Anchored to the panel, not to the arrow head: the head moves with the slope
    # and collided with both the image and the nuclei-range legend (lower right).
    ax.text(
        0.03,
        0.03,
        "beam axis →\n(gain ↑ this way)",
        transform=ax.transAxes,
        color="red",
        fontsize=8,
        va="bottom",
        ha="left",
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.8, "edgecolor": "red"},
    )


def _draw_nuclei_z_band(ax, nz_lo: int, nz_hi: int) -> None:
    """Mark the detected nuclei z-range with two labelled lines.

    Two unexplained cyan dashes read as "what are the blue lines?", so the pair
    carries ONE legend entry naming the range. Deliberately not a shaded span:
    once the range detection was fixed the band covers most of the stack (46-545
    of 702 on real data), and a fill over 70% of the panel tints the image it is
    supposed to annotate.
    """
    ax.axhline(nz_lo, color="cyan", linestyle="--", linewidth=0.9, label=f"nuclei z-range {nz_lo}-{nz_hi}")
    ax.axhline(nz_hi, color="cyan", linestyle="--", linewidth=0.9)


def _time_stat_quantile(params: dict, q_hi_default: float) -> float:
    """Signal percentile for the TIME curve (see ``zatt_time_hi_pct``)."""
    try:
        q = float(str(params.get("zatt_time_hi_pct", "")).strip())
    except (TypeError, ValueError):
        return float(q_hi_default)
    if not math.isfinite(q) or not (0.0 < q <= 100.0):
        return float(q_hi_default)
    return q


def _masked_hi_for_time(vol3d, P, q_hi: float, debris_mask: bool, bright_k: float, area_max: int):
    """Per-slice q_hi for the TIME curve, with compact bright debris removed.

    The time curve is ``median_z(hi - bg)`` per timepoint. Computed on raw
    percentiles it tracks apoptotic bodies and calibration beads as well as the
    interphase nuclei it is meant to follow — and apoptotic load grows over a long
    series, so the curve can rise at the tail and drag the photobleach fit with it.
    The z-gain path already masks this signal; the time path did not, so the two
    fits were built on different data from the same volume.

    Returns ``P[1]`` unchanged when masking is off, so the old behaviour is exactly
    recoverable.
    """
    if not debris_mask:
        return P[1]
    return _apoptotic_masked_hi(vol3d, P[0], P[4], float(q_hi), float(bright_k), int(area_max), hi_fallback=P[1])


def estimate_time_stat(
    arr,
    q_bg: float,
    q_hi: float,
    z_model: str,
    use_gpu: bool,
    prepass_fast: bool,
    xy_stride: int,
    nz_samples: int,
    z_chunk: int,
    snr_lo_q: float,
    snr_hi_q: float,
    z_indices: np.ndarray | None = None,
    debris_mask: bool = False,
    debris_bright_k: float = 2.0,
    debris_area_max: int = 951,
) -> tuple[float, float, np.ndarray | None, float]:
    r"""Return (median_z(\hat{Δ}_z), median_z SNR, z_indices_used) for the file.

    Parameters
    ----------
    z_indices : np.ndarray | None
        If provided, use these z-plane indices for all calculations instead of
        computing them fresh. This ensures consistent z-plane sampling across
        all timepoints for accurate time curve comparison.

    Returns
    -------
    tuple[float, float, np.ndarray | None]
        (stat, snr, z_indices_used) where z_indices_used is the z-planes that were
        actually sampled (either the provided z_indices or newly computed ones).
    """
    z_indices_used = None

    def _one(vol3d) -> tuple[float, float, float]:
        nonlocal z_indices_used
        Z = vol3d.shape[0]
        if prepass_fast:
            # Use cached z_indices if provided, otherwise compute fresh
            if z_indices is not None:
                z_idx = z_indices
            else:
                z_idx = (
                    np.arange(Z, dtype=int)
                    if nz_samples >= Z
                    else np.linspace(0, Z - 1, nz_samples).round().astype(int)
                )
            z_indices_used = z_idx  # Record which z-planes were used
            sub = vol3d[z_idx]
            P = _percentiles_multi_chunked(
                sub, [q_bg, q_hi, snr_lo_q, snr_hi_q, 90.0], use_gpu, xy_stride=xy_stride, z_chunk=z_chunk
            )
            hi_t = _masked_hi_for_time(sub, P, q_hi, debris_mask, debris_bright_k, debris_area_max)
            stat = (hi_t - P[0]).astype(np.float32)
            noise_sigma = 0.5 * np.clip(P[3] - P[2], 1e-6, None).astype(np.float32)
            stat_model = _smooth_1d(stat, model=z_model, window=5)
            snr_z = stat / np.clip(noise_sigma, 1e-6, None)
            return float(xp_median(stat_model)), float(xp_median(snr_z)), float(xp_median(noise_sigma))
        # Full z-stack mode (no subsampling)
        z_indices_used = np.arange(Z, dtype=int)
        P = _percentiles_multi_chunked(
            vol3d, [q_bg, q_hi, snr_lo_q, snr_hi_q, 90.0], use_gpu, xy_stride=1, z_chunk=z_chunk
        )
        hi_t = _masked_hi_for_time(vol3d, P, q_hi, debris_mask, debris_bright_k, debris_area_max)
        stat = (hi_t - P[0]).astype(np.float32)
        noise_sigma = 0.5 * np.clip(P[3] - P[2], 1e-6, None).astype(np.float32)
        stat_model = _smooth_1d(stat, model=z_model, window=9)
        snr_z = stat / np.clip(noise_sigma, 1e-6, None)
        return float(xp_median(stat_model)), float(xp_median(snr_z)), float(xp_median(noise_sigma))

    if arr.ndim == 4:
        vals = [_one(arr[c]) for c in range(arr.shape[0])]
        return (
            float(np.median([v[0] for v in vals])),
            float(np.median([v[1] for v in vals])),
            z_indices_used,
            float(np.median([v[2] for v in vals])),
        )
    stat, snr, noise = _one(arr)
    return stat, snr, z_indices_used, noise


def choose_time_model(
    stats_t: np.ndarray,
    time_window: int,
    time_edge_trim: int = 3,
    auto_exp_margin: float = 0.98,
    time_fit_auto: str = "max",
    phase_covariate: np.ndarray | None = None,
) -> tuple[str, np.ndarray, np.ndarray, float, float, float, float, int]:
    """Return (model_name, model_exp, model_ma, rmse_exp, rmse_ma, exp_a, exp_b, t_peak).

    - When ``time_fit_auto == "max"`` the exp is fit on the decay tail
      starting from the smoothed-series peak. For ``t < t_peak`` the exp
      model is held constant at the peak value (so gain ~ 1 during a
      rising ramp). This mirrors the existing ``z_fit_auto="max_hi"``
      behaviour for the z-axis and is the right thing to do for series
      that start flat then ramp up before decaying.
    - When ``time_fit_auto == "none"`` the exp is fit over the full series
      (minus edge trim) — the legacy behaviour.
    - The monotonicity reject that previously forced "ma" on rising
      exponentials is dropped — once the fit is constrained to the decay
      tail, the exp is monotonic by construction (and if not, the RMSE
      comparison alone still picks "ma" for noisy tails).
    - ``phase_covariate`` separates photobleaching from CELL-CYCLE periodicity.
      In a proliferating spheroid H2B mean intensity roughly doubles from G1 to
      G2 as DNA replicates, and condensed mitotic chromatin is brighter again, so
      a population that cycles in step imposes a slow oscillation on top of the
      bleaching decay. When the record is only about one cycle long the two are
      not separable in frequency space — the cycle fundamental lands in the first
      non-DC bin, exactly where a finite-window exponential puts its own power —
      so filtering cannot recover the decay. Supplying a MEASURED per-timepoint
      phase proxy instead turns it into ordinary least squares with a nuisance
      regressor:

          log stat(t) = a + b*t + c*phase(t)

      ``b`` is then the bleaching rate with the cycle's contribution absorbed by
      ``c``, and the returned exp model is evaluated at ``c=0`` — i.e. the decay
      with the cycle projected out. This needs no periodicity assumption, no
      estimate of the period, and is unaffected by the series starting at an
      arbitrary phase. Pass ``None`` to keep the plain two-parameter fit.

      **The covariate MUST NOT be derived from intensity.** The whole correction
      to ``b`` comes from the covariate's linear-in-``t`` projection, so any
      OTHER monotonic content in it is charged to the cycle and stolen from the
      bleaching estimate. An intensity-derived proxy always carries such content,
      because the thing being measured is itself bleaching: calibration beads
      bleach, so a bead-contaminated brightness ratio drifts with time, and
      apoptotic load accumulates over a long series. Use a COUNT — nuclei per
      timepoint, or division events per timepoint from tracking. A count does not
      bleach, so its only trend is the biology. Detrending the covariate to
      sanitise it does not work: it makes the regressor orthogonal to ``t`` and
      the fit reduces exactly to the two-parameter case.
    """
    n = len(stats_t)
    idx_full = np.arange(n, dtype=np.float32)
    # Smooth series for robust exponential fitting
    smooth_w = max(3, min(time_window, max(3, n // 3)))
    s_for_fit = _smooth_1d(stats_t, model="ma", window=int(smooth_w))

    if time_fit_auto == "max" and n >= 5:
        t_peak = int(np.argmax(s_for_fit))
        # If peak is too close to the end, fall back to full-series fit
        # (insufficient decay points to be meaningful).
        if (n - t_peak) < 4:
            t_peak = 0
    else:
        t_peak = 0

    et = int(max(0, min(time_edge_trim, max(0, (n - 3) // 2))))
    if t_peak > 0:
        # Fit on the decay tail only; ignore edge_trim on the start side.
        fit_lo, fit_hi = t_peak, n - et if (n - et - t_peak) >= 3 else n
    else:
        if n - 2 * et < 3:
            et = 0
        fit_lo, fit_hi = et, n - et
    # Match the z implementation: fit the OBSERVED series over the restricted
    # range, with the index centred at fit_lo. Fitting the MA-smoothed series
    # instead (as this did) makes the exponential chase the smoother's own output
    # rather than the data, and leaves `a` anchored at t=0 — far outside the fit
    # window — which conditions the intercept badly on a long series.
    idx = np.arange(fit_lo, fit_hi, dtype=np.float32)
    y = np.log(np.clip(stats_t[fit_lo:fit_hi], 1e-9, None))
    if len(idx) == 0:
        idx = idx_full
        y = np.log(np.clip(stats_t, 1e-9, None))
        fit_lo = 0
    x_centred = idx - float(fit_lo)
    ph_fit = None
    if phase_covariate is not None:
        ph_all = np.asarray(phase_covariate, dtype=np.float64)
        if ph_all.shape == (n,) and np.all(np.isfinite(ph_all)):
            seg = ph_all[int(idx[0]) : int(idx[-1]) + 1]
            # A covariate with no variation over the fit window carries no
            # information and makes the design matrix rank-deficient.
            if seg.size == len(idx) and float(np.ptp(seg)) > 1e-12:
                # Centre only -- deliberately NOT detrended. The correction to b
                # comes entirely from the covariate's linear-in-t projection, so
                # removing that projection makes the regressor orthogonal to t and
                # the estimate of b provably identical to the plain fit. (Verified:
                # a detrended covariate reproduces the two-parameter result to
                # every digit.) The covariate has to carry the trend to be useful,
                # which is exactly why it must not carry anything ELSE that trends
                # -- see the caller contract in the docstring.
                ph_fit = seg - float(np.mean(seg))
    if ph_fit is not None:
        design = np.column_stack([np.ones_like(x_centred, dtype=np.float64), x_centred.astype(np.float64), ph_fit])
        coef, *_ = np.linalg.lstsq(design, y.astype(np.float64), rcond=None)
        a, b = float(coef[0]), float(coef[1])
    else:
        b, a = np.polyfit(x_centred, y, 1)
    # The fit is centred at fit_lo; every consumer of exp_a (the reuse path's
    # exp(a + b*t), the plot label) evaluates at absolute t, so return the
    # intercept at t=0.
    a = float(a) - float(b) * float(fit_lo)
    # Evaluated with the phase term at its mean (zero after centring), so the
    # curve shown and scored is the bleaching decay with the cycle projected out.
    model_exp = np.exp(a + b * idx_full).astype(np.float32)
    if t_peak > 0:
        # Hold the exp model constant at the peak value for t < t_peak so
        # the rising ramp doesn't get a spurious upward extrapolation.
        model_exp[:t_peak] = float(model_exp[t_peak])
    model_ma = _smooth_1d(stats_t, model="ma", window=time_window)
    # RMSE calculation: Use smoothed data for exp (since fit was on smoothed data)
    # This ensures RMSE reflects actual fit quality, not mismatch with noisy raw data.
    # For MA, use raw data since MA inherently handles noise.
    # Score BOTH models against the same observed series. Comparing the exp to the
    # smoothed data while comparing the MA to the raw data is apples-to-oranges:
    # the MA is scored on how well it smooths (it reproduces its own input nearly
    # exactly) and the exp on how well it models, so the selector was structurally
    # biased toward "ma" regardless of which described the decay better.
    rmse_exp = _rmse_log(stats_t, model_exp)
    rmse_ma = _rmse_log(stats_t, model_ma)
    use_exp = rmse_exp <= float(auto_exp_margin) * rmse_ma
    return (
        "exp" if use_exp else "ma",
        model_exp,
        model_ma,
        rmse_exp,
        rmse_ma,
        float(a),
        float(b),
        int(t_peak),
    )


def _release_gpu_pools(devices):
    """Drain CuPy memory pools on each device after worker pool shutdown.

    Safe to call from a single thread once all GPU workers have completed —
    this is what replaces the racy per-worker ``free_all_blocks()`` calls.
    """
    if not devices or not _HAVE_CUPY:
        return
    for dev in devices:
        with bind_gpu_device(dev):
            try:
                cp.get_default_memory_pool().free_all_blocks()
                cp.get_default_pinned_memory_pool().free_all_blocks()
            except Exception:
                pass


def _dispatch_apply_loop(
    files,
    process_file,
    consume,
    workers: int,
    use_gpu: bool,
    gpu_devices,
    slots_per_gpu,
    vram_per_slot_gb: float,
):
    """Run ``process_file`` over ``files`` and feed results to ``consume``.

    Three modes:
    - ``workers <= 1``: serial loop.
    - GPU available: one ``ThreadPoolExecutor`` of size
      ``n_gpus * slots_per_gpu`` with each task pinned via
      ``GPUDeviceScheduler.acquire_any()`` for round-robin device binding
      with per-device concurrency.
    - CPU fallback: original ``ThreadPoolExecutor(workers)``.

    Returns the list of devices the scheduler was constructed with (empty in
    CPU/serial modes) so the caller can release the matching CuPy pools.
    """
    scheduler_devices: list[int] = []

    if workers <= 1:
        for p in tqdm(files, desc="[Process] Apply Z+Time gains"):
            r, it = process_file(p)
            consume(r, it)
        return scheduler_devices

    scheduler_devices = resolve_gpu_devices(gpu_devices, fallback=0, use_gpu=True) if (use_gpu and _HAVE_CUPY) else []

    if scheduler_devices:
        if slots_per_gpu is None:
            tuned = [
                autotune_gpu_slots_per_device(
                    requested_slots=None,
                    n_workers=int(workers),
                    device=dev,
                    vram_per_slot_gb=float(vram_per_slot_gb),
                )
                for dev in scheduler_devices
            ]
            spd = max(1, min(tuned)) if tuned else 1
        else:
            spd = max(1, int(slots_per_gpu))

        scheduler = GPUDeviceScheduler(
            devices=scheduler_devices,
            slots_per_device=spd,
            use_gpu=True,
            label="z_attenuation",
        )
        logging.info(
            f"Multi-GPU z-attenuation: devices={scheduler_devices} x {spd} "
            f"slot(s)/device = {scheduler.total_slots} concurrent file(s) "
            f"across {len(files)} file(s)"
        )

        def _submit(p):
            with scheduler.acquire_any():
                return process_file(p)

        pool_size = scheduler.total_slots
    else:

        def _submit(p):
            return process_file(p)

        pool_size = int(workers)

    with ThreadPoolExecutor(max_workers=pool_size) as ex:
        futs = {ex.submit(_submit, p): p for p in files}
        for fut in tqdm(as_completed(futs), total=len(futs), desc="[Process] Apply Z+Time gains"):
            r, it = fut.result()
            consume(r, it)

    return scheduler_devices


_DIAG_ARRAY_REF = "__ndarray__"
_DIAG_META_KEY = "__meta__"


def _encode_diag(obj: Any, arrays: dict[str, np.ndarray]) -> Any:
    """Turn the diagnostic dump into JSON values, moving every ndarray into ``arrays``."""
    if isinstance(obj, np.ndarray):
        if obj.dtype.hasobject:
            raise TypeError(f"Cannot save an object-dtype array ({obj.shape}) in the z-attenuation diagnostics")
        key = f"a{len(arrays)}"
        arrays[key] = obj
        return {_DIAG_ARRAY_REF: key}
    if isinstance(obj, np.generic):
        return obj.item()
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, dict):
        bad = [k for k in obj if not isinstance(k, str) or k == _DIAG_ARRAY_REF]
        if bad:
            raise TypeError(f"Cannot save z-attenuation diagnostics with dict keys {bad!r}")
        return {k: _encode_diag(v, arrays) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_encode_diag(v, arrays) for v in obj]
    raise TypeError(f"Cannot save a {type(obj).__name__} in the z-attenuation diagnostics")


def _save_diag_data(path: Path, diag_data: dict[str, Any]) -> None:
    """Write the plot-regeneration dump as an ``.npz``: plain arrays plus one JSON document.

    Not a pickle: :func:`_load_diag_data` reads it with ``allow_pickle=False``,
    so a planted file can at worst hold wrong numbers, never run code.
    """
    arrays: dict[str, np.ndarray] = {}
    meta = json.dumps(_encode_diag(diag_data, arrays))
    with open(win_safe_path(path), "wb") as fh:
        np.savez(fh, **{_DIAG_META_KEY: np.array(meta)}, **arrays)


def _load_diag_data(path: Path) -> dict[str, Any]:
    """Read a dump written by :func:`_save_diag_data`, refusing anything pickled."""
    with np.load(win_safe_path(path), allow_pickle=False) as npz:
        arrays = {k: npz[k] for k in npz.files}
    meta = str(arrays.pop(_DIAG_META_KEY))

    def _hook(d: dict[str, Any]) -> Any:
        if len(d) == 1 and _DIAG_ARRAY_REF in d:
            return arrays[d[_DIAG_ARRAY_REF]]
        return d

    return json.loads(meta, object_hook=_hook)


def _regenerate_plots_from_diag(
    out_dir: Path,
    diag_data_file: str,
    plots_pdf_name: str,
    save_plots: bool,
    time_window: int,
) -> None:
    """Rebuild the QC PDF from a previously saved diagnostic dump.

    The ``regenerate_plots_only`` path of :func:`_run_z_normalization`. It is a
    separate function because it shares no state with the normal path -- it
    reloads ``diag``/``z_overlays``/``rows``/``by_chan`` from the dump and
    returns -- and inlining it shadowed six of that function's locals with
    differently-typed ones.
    """
    diag_path = out_dir / diag_data_file
    if not safe_path_exists(diag_path):
        logging.error(f"Cannot regenerate plots: diagnostic data file not found at {diag_path}")
        logging.error("Run z-attenuation with save_plots=True first to generate this file.")
        return

    logging.info(f"Loading diagnostic data from {diag_path} for plot regeneration...")
    diag_data = _load_diag_data(diag_path)

    diag = diag_data["diag"]
    z_overlays = {(str(ch), int(t)): v for ch, t, v in diag_data["z_overlays"]}
    rows = diag_data["rows"]
    by_chan_keys = diag_data["by_chan_keys"]
    time_window = diag_data.get("time_window", time_window)

    # Create minimal by_chan dict for iteration
    by_chan: dict[str, list[Any]] = {ch: [] for ch in by_chan_keys}

    logging.info(f"Loaded: {len(diag)} channel(s), {len(z_overlays)} z_overlay entries, {len(rows)} rows")

    # Jump directly to plot generation
    if save_plots:
        pdf_path = out_dir / plots_pdf_name
        with PdfPages(pdf_path) as pdf:
            # Time curves per channel
            for ch in by_chan.keys():
                d = diag[ch]
                stats_t = d["stats_t"]
                mexp, mma = d["model_exp"], d["model_ma"]
                rmse_exp, rmse_ma, chosen = d["rmse_exp"], d["rmse_ma"], d["chosen"]
                a = float(d.get("exp_a", np.nan))
                b = float(d.get("exp_b", np.nan))
                t = np.arange(len(stats_t))
                fig, ax1 = plt.subplots(figsize=(7.2, 4.5))
                # Add z-plane info to title if available
                z_idx = d.get("z_indices")
                z_info = ""
                if z_idx is not None:
                    if len(z_idx) <= 5:
                        z_info = f" | z-planes: {z_idx.tolist()}"
                    else:
                        z_info = f" | z-planes: [{z_idx[0]}..{z_idx[-1]}] (n={len(z_idx)})"
                ax1.set_title(f"Time curve (ch {ch}) — chosen: {chosen}{z_info}")
                ax1.plot(t, stats_t, marker="o", linestyle="", label="M_t data")
                ax1.plot(t, mexp, label="exp fit")
                ax1.plot(t, mma, label="MA fit")
                ax1.set_xlabel("time index")
                ax1.set_ylabel("median_z(Δ̂_z)")
                # Right axis for SNR if available
                # Prefer the fixed-floor CNR so this axis means the same thing as
                # the z page's "CNR (vs fixed noise floor)". Falls back to the old
                # per-timepoint SNR for diagnostics written before cnr_t existed.
                snr_t = d.get("cnr_t", None)
                cnr_axis = snr_t is not None
                if snr_t is None:
                    snr_t = d.get("snr_t", None)
                ax2 = ax1.twinx()
                if snr_t is not None and not (isinstance(snr_t, float) and np.isnan(snr_t)):
                    ax2.plot(t, snr_t, color="purple", linestyle="--", label="CNR pre" if cnr_axis else "SNR")
                    ax2.set_ylabel("CNR (vs fixed noise floor)" if cnr_axis else "SNR (median_z)")
                # Compose equation text
                exp_txt = (
                    f"exp: y = exp({a:.3g} + {b:.3g}·t)  |  RMSE={rmse_exp:.4g}"
                    if np.isfinite(a) and np.isfinite(b)
                    else f"exp fit  |  RMSE={rmse_exp:.4g}"
                )
                ma_txt = f"MA(window={time_window}, reflect)  |  RMSE={rmse_ma:.4g}"
                ax1.text(
                    0.99,
                    0.12,
                    exp_txt,
                    transform=ax1.transAxes,
                    va="bottom",
                    ha="right",
                    fontsize=8,
                    bbox={"boxstyle": "round", "facecolor": "#fff", "alpha": 0.6},
                )
                ax1.text(
                    0.99,
                    0.02,
                    ma_txt,
                    transform=ax1.transAxes,
                    va="bottom",
                    ha="right",
                    fontsize=8,
                    bbox={"boxstyle": "round", "facecolor": "#fff", "alpha": 0.6},
                )
                # Unified legend
                lines1, labels1 = ax1.get_legend_handles_labels()
                lines2, labels2 = ax2.get_legend_handles_labels()
                ax1.legend(lines1 + lines2, labels1 + labels2, loc="best")
                fig.tight_layout()
                pdf.savefig(fig)
                plt.close(fig)

            # Z overlays (Δ_z raw + fitted + post) for first/last time of each channel
            df = pd.DataFrame(rows)
            if df.empty or "channel" not in df.columns:
                logging.warning("Skipping Z overlay plots: DataFrame missing 'channel' column")
            else:
                for ch in df["channel"].unique():
                    sub = df[df["channel"] == ch]
                    for t_pick in [sub["time_index"].min(), sub["time_index"].max()]:
                        zz = z_overlays.get((ch, t_pick))
                        if zz is None:
                            continue
                        z = np.arange(len(zz["stat_model"]))
                        fig, ax = plt.subplots(figsize=(7.2, 4.5))
                        zz_raw = zz.get("stat_raw")
                        if zz_raw is not None:
                            ax.plot(
                                z, zz_raw, ".", markersize=3, color="tab:red", alpha=0.5, label="Δ_z raw (pre-mask)"
                            )
                        ax.plot(z, zz["stat"], "o", markersize=3, label="Δ_z (apoptotic-masked)")
                        ax.plot(z, zz["stat_model"], "-", label="Δ_z model")
                        ax.plot(z, zz["post"], "--", label="Δ_z post")
                        target_val = zz.get("target_val")
                        if target_val is not None:
                            ax.axhline(target_val, color="gray", linestyle=":", label=f"target={target_val:.1f}")
                        ax.set_xlabel("z index")
                        ax.set_ylabel("Δ̂_z")
                        ax.set_title(f"Z profile (ch {ch}, T={t_pick})")
                        ax.legend(loc="best")
                        fig.tight_layout()
                        pdf.savefig(fig)
                        plt.close(fig)
                        # CNR plot (detectability vs fixed noise floor). Only CNR
                        # pre is shown — a valid corrected CNR needs per-object
                        # local noise from the segmentation masks (not available
                        # here), so the old "post" curve was a misleading proxy.
                        fig2, ax2 = plt.subplots(figsize=(7.2, 4.5))
                        if "cnr_pre_z" in zz:
                            ax2.plot(z, zz["cnr_pre_z"], "o", markersize=3, label="CNR pre")
                        ax2.set_xlabel("z index")
                        ax2.set_ylabel("CNR (vs fixed noise floor)")
                        ax2.set_title(f"CNR (ch {ch}, T={t_pick})")
                        ax2.legend(loc="best")
                        fig2.tight_layout()
                        pdf.savefig(fig2)
                        plt.close(fig2)

        logging.info(f"Regenerated PDF -> {pdf_path}")


# ---------------- main internal run function ----------------
def _run_z_normalization(
    input_dir: str | Path,
    output_dir: str,
    pattern: str = "*_T*.tif",
    recursive: bool = False,
    use_gpu: bool = True,
    apply_gain: bool = True,
    write_images: bool = True,
    suffix: str = "",
    q_bg: float = 10.0,
    q_hi: float = 99.5,
    z_model: str = "exp",  # 'exp' | 'ma' | 'none'
    time_model: str = "auto",  # 'exp' | 'ma' | 'auto' | 'none'
    time_window: int = 7,
    time_edge_trim: int = 3,
    time_auto_exp_margin: float = 0.98,
    max_gain: float = 10.0,
    overwrite: bool = True,
    csv_name: str = "z_time_gains.csv",
    # GPU/memory knobs
    z_chunk: int = 32,
    # FAST prepass
    prepass_fast: bool = True,
    xy_stride: int = 16,
    nz_samples: int = 5,
    # Full pass stats stride (apply is full-res)
    full_xy_stride: int = 2,
    # Boost & targets
    boost_only_z: bool = True,
    # Accept "auto" sentinel — see _run_z_normalization body for the
    # detection rule (falling stats_model -> True, rising/mixed -> False).
    boost_only_t: bool | str = "auto",
    target_percentile: float = 60.0,
    # Time-axis exp fit window: "max" restricts the fit to the decay tail
    # starting at the smoothed peak; "none" fits the full series.
    time_fit_auto: str = "max",
    # Nuclei z-range detection for restricting the z-axis exp fit.
    # When auto, computes a bright-signal range from the per-z hi profile.
    # When manual, both z_lo and z_hi must be provided.
    nuclei_zrange_auto: bool = True,
    nuclei_hi_frac: float = 0.5,
    nuclei_z_lo: int | None = None,
    nuclei_z_hi: int | None = None,
    # Lattice lightsheet oblique-axis correction. When dataset_modality
    # is "lattice_lightsheet" the attenuation is fit and applied along the
    # auto-estimated oblique beam axis instead of the z-axis.
    dataset_modality: str = "epifluorescence",
    lattice_n_t_bins: int = 64,
    # Z threshold boosting
    z_boost_min_index: int | None = None,
    z_boost_min_frac: float | None = None,
    z_boost_min_auto: str = "none",  # 'none'|'max_hi'|'max_stat'|'fit_start'
    # Z exponential fit start
    z_fit_auto: str = "max_hi",  # 'none'|'max_hi'|'max_stat'
    z_fit_min_index: int | None = None,
    # Time anchoring
    time_anchor_avg_n: int = 1,
    time_anchor_index: int | None = None,
    # Apply chunk size & anti-clip scale
    z_apply_chunk: int = 64,  # Increased from 16 for better I/O batching
    safety_headroom: float = 0.98,
    # SNR quantiles
    snr_lo_q: float = 16.0,
    snr_hi_q: float = 84.0,
    # I/O & memory
    stream_write: bool = False,
    read_memmap: bool = True,
    async_write: bool = True,  # Enable pipelined async writes for better throughput
    # Parallelism, plots, compression
    workers: int = 2,
    save_plots: bool = True,
    plots_pdf_name: str = "Normalization_QC.pdf",
    tiff_compress: bool = True,
    # Export / reuse time fits
    save_fits: bool = True,
    time_params_csv: str = "time_model_params.csv",
    time_series_csv: str = "time_model_series.csv",
    reuse_time_params: str | None = None,
    reuse_time_series: str | None = None,
    # Export / reuse Z fits
    save_z_fits: bool = True,
    z_fits_csv: str = "z_fit_params.csv",
    reuse_z_fits: str | None = None,
    skip_if_exists: bool = False,
    channels_to_process: list[str] | None = None,
    params_dict: dict[str, Any] | None = None,
    regenerate_plots_only: bool = False,
    diag_data_file: str = "z_attenuation_diag.npz",
    gpu_devices: list[int] | str | None = "auto",
    slots_per_gpu: int | None = None,
    vram_per_slot_gb: float = 3.0,
):
    """Internal function that performs z-attenuation and photobleaching correction.

    If channels_to_process is provided, only files matching those channel names
    will be processed. Channel matching is done via filename pattern matching.

    params_dict contains parameters from processing_parameters.csv, used as source
    of truth for channel names (ch0_name, ch1_name, etc.).
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    if use_gpu and not _HAVE_CUPY:
        logging.warning("CuPy not available; falling back to NumPy (CPU).")
        use_gpu = False

    in_dir, out_dir = Path(input_dir), Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted([p for p in (in_dir.rglob(pattern) if recursive else in_dir.glob(pattern)) if p.is_file()])
    if not files:
        logging.error("No files matched pattern.")
        return

    # Early exit: Check if ALL output files already exist
    # Skip if: (a) all outputs exist AND (b) either plots not requested or plots already exist
    if skip_if_exists:
        outputs = [out_dir / (p.stem + suffix + p.suffix) for p in files]
        all_outputs_exist = all(o.exists() for o in outputs) and first_incomplete_tiff(outputs) is None
        if all_outputs_exist:
            # Check if plots exist when save_plots is True
            plots_exist = not save_plots or Path(plots_pdf_name).exists()
            if plots_exist:
                logging.info(
                    f"All {len(files)} output files already exist. Skipping z-attenuation (including prepass)."
                )
                return

    # ---------- Regenerate plots only mode ----------
    # Load saved diagnostic data and skip all processing
    if regenerate_plots_only:
        _regenerate_plots_from_diag(
            out_dir=out_dir,
            diag_data_file=diag_data_file,
            plots_pdf_name=plots_pdf_name,
            save_plots=save_plots,
            time_window=time_window,
        )
        return

    # Get full channel list from metadata (prioritizes processing_parameters.csv)
    # Always retrieve channel names for both filtering and C0->name mapping
    logging.info(
        f"DEBUG: About to call _get_channel_names_from_files with params_dict={'present' if params_dict else 'None'}"
    )
    if params_dict:
        logging.info(f"DEBUG: params_dict keys (first 10): {list(params_dict.keys())[:10]}")
    all_channel_names = _get_channel_names_from_files(files, params_dict)

    # Filter files by channel if channels_to_process is specified
    if channels_to_process:
        logging.info(f"Filtering files by channels: {channels_to_process}")
        logging.info(f"Available channels from files: {all_channel_names}")

        # Build expanded filter list that includes both actual names and file codes
        # This handles the case where user selects 'eGFP' but files use 'C1'
        expanded_channels = set(channels_to_process)
        mapped_count = 0

        # If params has channel names, create reverse mapping to file codes
        if params_dict:
            channel_count = params_dict.get("channel_count", 0)
            if channel_count:
                try:
                    channel_count = int(channel_count)
                    for i in range(channel_count):
                        ch_name = params_dict.get(f"ch{i}_name", "")
                        if ch_name and ch_name in channels_to_process:
                            # Add the file code (C0, C1, etc.) to the filter list
                            expanded_channels.add(f"C{i}")
                            logging.info(f"  Mapped '{ch_name}' -> 'C{i}'")
                            mapped_count += 1
                except (ValueError, KeyError):
                    pass

        # If no mappings found, try to infer from all_channel_names
        if mapped_count == 0 and all_channel_names:
            for idx, ch_name in enumerate(all_channel_names):
                if ch_name in channels_to_process:
                    expanded_channels.add(f"C{idx}")
                    logging.info(f"  Inferred mapping '{ch_name}' -> 'C{idx}' from file list")
                    mapped_count += 1

        # If still no mappings, warn and process all (fallback)
        if mapped_count == 0:
            logging.warning(
                f"Could not map selected channels {channels_to_process} to file codes. Processing all channels as fallback."
            )
            expanded_channels = None  # Signal to process all
        else:
            logging.info(f"  Expanded filter (includes file codes): {expanded_channels}")

        if expanded_channels is not None:
            filtered_files = []
            for p in files:
                # Extract channel using FULL channel list
                channel = _extract_channel_from_filename(p.name, all_channel_names)
                if channel and channel in expanded_channels:
                    filtered_files.append(p)
                    logging.debug(f"  Including {p.name} (matched channel: {channel})")
                else:
                    logging.debug(f"  Skipping {p.name} (channel: {channel}, not in selection)")

            if not filtered_files:
                raise ValueError(
                    f"Z-attenuation channel filter matched none of the {len(files)} input file(s). "
                    f"Requested channels: {channels_to_process}; expanded filter: {sorted(expanded_channels)}; "
                    f"channel names from processing_parameters.csv: {all_channel_names}; "
                    f"sample files: {[p.name for p in files[:5]]}. "
                    f"Check that ch0_name..ch{len(all_channel_names) - 1}_name in processing_parameters.csv "
                    f"match the channels selected for z-attenuation, and that the input TIFFs use the "
                    f"canonical _C<idx>_T<tp>.tif naming."
                )

            files = filtered_files
            logging.info(f"After filtering: {len(files)} files to process")
        else:
            logging.info(f"No channel mapping available - processing all {len(files)} files")

    # group by channel, sort by time
    by_chan: dict[str, list[Path]] = {}
    for p in files:
        ch, _t = parse_channel_time(p.name)
        # Map C0, C1 etc. to actual channel names if available
        if all_channel_names and ch.startswith("C") and ch[1:].isdigit():
            ch_idx = int(ch[1:])
            if 0 <= ch_idx < len(all_channel_names):
                ch = all_channel_names[ch_idx]
        by_chan.setdefault(ch, []).append(p)
    for ch in by_chan:
        by_chan[ch].sort(key=lambda p: parse_channel_time(p.name)[1])

    # Build reverse mapping for _process_file lookups (C0 -> Brightfield, C1 -> mEGFP, etc.)
    ch_code_to_name = {}
    if all_channel_names:
        for idx, name in enumerate(all_channel_names):
            ch_code_to_name[f"C{idx}"] = name
        logging.info(f"Channel code mapping: {ch_code_to_name}")

    # Log channel groups
    logging.info(f"Grouped into {len(by_chan)} channel(s): {list(by_chan.keys())}")

    # ---------- TIME fits: reuse or compute ----------
    time_gain_by_file: dict[Path, float] = {}
    time_gain_raw_by_file: dict[Path, float] = {}
    boost_only_t_by_ch: dict[str, bool] = {}
    diag: dict = {}  # per-channel diagnostics

    if reuse_time_params or reuse_time_series:
        params_df = pd.read_csv(reuse_time_params) if reuse_time_params else None
        series_df = pd.read_csv(reuse_time_series) if reuse_time_series else None
        for ch, lst in by_chan.items():
            if params_df is None and series_df is None:
                raise ValueError("No reusable time fits provided.")
            # The exponential coefficients live only in a params CSV, but the
            # diagnostics dict below reads them unconditionally -- so series-only
            # reuse raised UnboundLocalError before reaching any real work.
            a = b = 0.0
            if params_df is not None:
                psub = params_df[params_df["channel"].astype(str) == str(ch)]
                if psub.empty:
                    raise ValueError(f"No params for channel {ch} in {reuse_time_params}")
                model_used = str(psub["time_model_used"].iloc[0])
                baseline = float(psub["baseline"].iloc[0])
                a = float(psub.get("exp_a", pd.Series([0])).iloc[0])
                b = float(psub.get("exp_b", pd.Series([0])).iloc[0])
                tlen = int(psub.get("n_timepoints", pd.Series([len(lst)])).iloc[0])
                if model_used == "exp":
                    idx = np.arange(tlen, dtype=np.float32)
                    stats_model = np.exp(a + b * idx).astype(np.float32)
                elif model_used == "ma":
                    if series_df is None:
                        raise ValueError("MA model selected but no time series CSV provided.")
                    ssub = series_df[series_df["channel"].astype(str) == str(ch)].sort_values("time_index")
                    stats_model = ssub["stats_model"].to_numpy(dtype=np.float32)
                    if len(stats_model) != tlen:
                        logging.warning(f"Channel {ch}: series length {len(stats_model)} != expected {tlen}")
                else:
                    stats_model = np.ones(len(lst), np.float32)
            else:
                ssub = series_df[series_df["channel"].astype(str) == str(ch)].sort_values("time_index")
                stats_model = ssub["stats_model"].to_numpy(dtype=np.float32)
                model_used = ssub["time_model_used"].iloc[0] if "time_model_used" in ssub else "ma"
                baseline = float(ssub["baseline"].iloc[0]) if "baseline" in ssub else float(stats_model[0])

            gains_t_raw = baseline / np.clip(stats_model, 1e-6, None)
            # Resolve boost_only_t for the REUSE path the same way as the
            # compute path (auto -> direction of stats_model).
            effective_boost_only_t = _resolve_boost_only_t(boost_only_t, stats_model)
            boost_only_t_by_ch[ch] = effective_boost_only_t
            # Time gains are not independently clamped to max_gain; the total
            # product (z × t) is clamped in the per-file processing step.
            gains_t = (
                np.clip(gains_t_raw, 1.0, None).astype(np.float32)
                if effective_boost_only_t
                else gains_t_raw.astype(np.float32)
            )
            # The explicit check below is the real guard: it rejects a mismatched
            # cached fit before the zip runs, and names the channel. strict=True is
            # the backstop, so a future edit that drops the check still cannot
            # silently truncate -- which would leave later files on the fallback
            # gain of 1.0 (uncorrected) while reporting success.
            if len(gains_t_raw) != len(lst):
                raise ValueError(
                    f"Time-gain fit produced {len(gains_t_raw)} values for {len(lst)} files in "
                    f"channel {ch}. Re-run the fit for this channel, or clear the cached fit."
                )
            for pth, g_raw, g in zip(lst, gains_t_raw, gains_t, strict=True):
                time_gain_raw_by_file[pth] = float(g_raw)
                time_gain_by_file[pth] = float(g)
            diag[ch] = {
                "stats_t": stats_model,
                "model_exp": (stats_model if model_used == "exp" else _smooth_1d(stats_model, "exp", time_window)),
                "model_ma": (stats_model if model_used == "ma" else _smooth_1d(stats_model, "ma", time_window)),
                "chosen": model_used,
                "rmse_exp": np.nan,
                "rmse_ma": np.nan,
                "stats_model": stats_model,
                "baseline": baseline,
                "gains_t": gains_t,
                "gains_t_raw": gains_t_raw.astype(np.float32),
                "exp_a": float(a),
                "exp_b": float(b),
                "snr_t": None,
                "t_peak": 0,
                "time_model_requested": model_used,
                "fallback_reason": "reused",
                "effective_boost_only_t": bool(effective_boost_only_t),
            }
        logging.info("Reused TIME fits from CSV; skipped time prepass.")
    else:
        logging.info("Prepass: estimating TIME bleaching curves (per channel)…")
        for ch, lst in by_chan.items():
            # Single timepoint: no temporal bleaching to fit — set time gain to 1.0
            # and skip directly to z-correction
            if len(lst) < 2:
                logging.info(f"  [Ch{ch}] Single timepoint — skipping time fitting (gain=1.0)")
                for pth in lst:
                    time_gain_raw_by_file[pth] = 1.0
                    time_gain_by_file[pth] = 1.0
                boost_only_t_by_ch[ch] = True
                diag[ch] = {
                    "stats_t": np.ones(1, dtype=np.float32),
                    "model_exp": np.ones(1, dtype=np.float32),
                    "model_ma": np.ones(1, dtype=np.float32),
                    "chosen": "none",
                    "rmse_exp": 0.0,
                    "rmse_ma": 0.0,
                    "stats_model": np.ones(1, dtype=np.float32),
                    "baseline": 1.0,
                    "gains_t": np.ones(1, dtype=np.float32),
                    "gains_t_raw": np.ones(1, dtype=np.float32),
                    "exp_a": 0.0,
                    "exp_b": 0.0,
                    "snr_t": np.ones(1, dtype=np.float32),
                    "z_indices": None,
                    "t_peak": 0,
                    "time_model_requested": time_model,
                    "fallback_reason": "single timepoint",
                    "effective_boost_only_t": True,
                }
                continue

            stats_t: list[float] = []
            snr_t: list[float] = []
            noise_t: list[float] = []
            z_indices_cache: np.ndarray | None = None  # Cache z-plane indices for consistency
            for p in tqdm(lst, desc=f"[Prepass] {ch}"):
                # Lazily: the fast prepass reads only its sampled planes of each file.
                arr = _open_stack(p, read_memmap, lazy=bool(prepass_fast) or _zatt_file_plan(p)[1])
                # (d) Cycle-robust signal quantile for the TIME curve. q_hi is p99.5,
                # which rides the brightest voxels in the volume — and in a
                # proliferating spheroid those are the cell-cycle-driven ones: H2B
                # roughly doubles from G1 to G2 as DNA replicates, and condensed
                # mitotic chromatin is 2-4x an interphase nucleus. A lower quantile
                # tracks the G1/interphase population instead, so the curve carries
                # far less of the oscillation the bleaching fit has to compete with.
                # The z-gain path keeps q_hi: there the top of the distribution is
                # what the correction has to preserve.
                _tq = _time_stat_quantile(params_dict or {}, float(q_hi))
                s, snr, z_idx_used, noise_med = estimate_time_stat(
                    arr,
                    q_bg,
                    _tq,
                    z_model,
                    use_gpu,
                    prepass_fast,
                    xy_stride,
                    nz_samples,
                    z_chunk,
                    snr_lo_q,
                    snr_hi_q,
                    z_indices=z_indices_cache,
                    # Same debris settings the z-gain path uses, so the time fit
                    # and the z fit are built on the same signal from one volume.
                    debris_mask=_parse_bool_param((params_dict or {}).get("zatt_debris_mask"), True),
                    debris_bright_k=float((params_dict or {}).get("zatt_debris_bright_k", 2.0) or 2.0),
                    debris_area_max=_debris_area_px(params_dict or {}),
                )
                # Cache z_indices from first file for consistent sampling across all timepoints
                if z_indices_cache is None and z_idx_used is not None:
                    z_indices_cache = z_idx_used
                    logging.info(f"  [Ch{ch}] Using z-planes: {z_indices_cache.tolist()} (cached for all timepoints)")
                stats_t.append(s)
                snr_t.append(snr)
                noise_t.append(noise_med)
                if _is_lazy(arr):
                    arr.close()
                del arr
            stats_t = np.asarray(stats_t, dtype=np.float32)
            # No phase covariate is passed here. The only proxy computable at
            # preprocessing time is a ratio of intensity percentiles, and this
            # stack contains calibration beads, which bleach -- so its trend is
            # part photobleaching and feeding it would charge real bleaching to
            # the cycle term. A valid covariate must be count-based; see the
            # contract in choose_time_model's docstring.
            snr_t = np.asarray(snr_t, dtype=np.float32)
            # Detectability CNR on the SAME definition the z overlay uses: the
            # signal over a single FIXED noise floor (see _fixed_noise_floor).
            # The per-timepoint SNR plotted before divided by that timepoint's own
            # noise, which makes it invariant to exactly the change the time gain
            # applies — so the axis could not show what the correction bought.
            # np.asarray on BOTH sides: `stats_t` is first bound as list[float] and
            # rebound to an ndarray above, and mypy keeps the first binding — the
            # "one name, two types" trap. Converting explicitly here keeps this line
            # honest without renaming a variable used throughout the function.
            cnr_t = (
                np.asarray(stats_t, dtype=np.float32) / _fixed_noise_floor(np.asarray(noise_t, dtype=np.float32))
            ).astype(np.float32)
            fallback_reason = ""
            if time_model == "auto":
                (
                    chosen,
                    model_exp,
                    model_ma,
                    rmse_exp,
                    rmse_ma,
                    exp_a,
                    exp_b,
                    t_peak,
                ) = choose_time_model(
                    stats_t,
                    time_window,
                    time_edge_trim,
                    time_auto_exp_margin,
                    time_fit_auto=time_fit_auto,
                )
                stats_model = model_exp if chosen == "exp" else model_ma
                if chosen == "ma":
                    fallback_reason = "auto: ma beat exp on RMSE"
            elif time_model in ("exp", "ma", "none"):
                chosen = time_model
                # Always compute both for plotting
                (
                    _,
                    model_exp,
                    model_ma,
                    rmse_exp,
                    rmse_ma,
                    exp_a,
                    exp_b,
                    t_peak,
                ) = choose_time_model(
                    stats_t,
                    time_window,
                    time_edge_trim,
                    time_auto_exp_margin,
                    time_fit_auto=time_fit_auto,
                )
                rmse_exp = _rmse_log(stats_t, model_exp)
                rmse_ma = _rmse_log(stats_t, model_ma)
                stats_model = model_exp if chosen == "exp" else model_ma
            else:
                raise ValueError("--time_model must be 'exp'|'ma'|'auto'|'none'")
            logging.info(
                f"  [Ch{ch}] time_model requested={time_model!r} -> used={chosen!r}; "
                f"time_fit_auto={time_fit_auto!r}, t_peak={t_peak} (n={len(stats_t)})"
            )

            if time_anchor_index is not None:
                time_indices = [parse_channel_time(pp.name)[1] for pp in lst]
                try:
                    pos = time_indices.index(int(time_anchor_index))
                except ValueError:
                    pos = 0
                baseline = float(stats_model[max(0, min(pos, len(stats_model) - 1))])
            elif time_anchor_avg_n and time_anchor_avg_n > 1:
                k = int(time_anchor_avg_n)
                baseline = float(np.mean(stats_model[: max(1, min(k, len(stats_model)))]))
            elif len(stats_model):
                # Anchor the photobleach correction to the brightness PEAK, not
                # the first timepoint. choose_time_model already detects t_peak
                # (and holds the model flat before it) when time_fit_auto="max";
                # the baseline must follow it. For a monotonic decay t_peak==0,
                # so this is exactly stats_model[0] (unchanged). But for a series
                # that ramps up before bleaching, the first timepoint is dim, so
                # anchoring there made gains_t_raw = baseline/stats_model <= 1
                # across the whole decay tail — boost_only_t then clamped it all
                # to 1.0 and the photobleaching went uncorrected. Anchoring at
                # the peak boosts the decay tail up to the peak level so signal
                # is held constant in t.
                baseline = float(stats_model[max(0, min(int(t_peak), len(stats_model) - 1))])
            else:
                baseline = 1.0

            gains_t_raw = baseline / np.clip(stats_model, 1e-6, None)
            effective_boost_only_t = _resolve_boost_only_t(boost_only_t, stats_model, channel_label=ch)
            boost_only_t_by_ch[ch] = effective_boost_only_t
            # Time gains are not independently clamped to max_gain; the total
            # product (z × t) is clamped in the per-file processing step.
            gains_t = (
                np.clip(gains_t_raw, 1.0, None).astype(np.float32)
                if effective_boost_only_t
                else gains_t_raw.astype(np.float32)
            )
            for pth, g_raw, g in zip(lst, gains_t_raw, gains_t, strict=False):
                time_gain_raw_by_file[pth] = float(g_raw)
                time_gain_by_file[pth] = float(g)
            diag[ch] = {
                "stats_t": stats_t,
                "model_exp": model_exp,
                "model_ma": model_ma,
                "chosen": chosen,
                "rmse_exp": rmse_exp,
                "rmse_ma": rmse_ma,
                "stats_model": stats_model,
                "baseline": baseline,
                "gains_t": gains_t,
                "gains_t_raw": gains_t_raw.astype(np.float32),
                "exp_a": float(exp_a),
                "exp_b": float(exp_b),
                "snr_t": snr_t,
                "cnr_t": cnr_t,
                "z_indices": z_indices_cache,
                "t_peak": int(t_peak),
                "time_model_requested": time_model,
                "fallback_reason": fallback_reason,
                "effective_boost_only_t": bool(effective_boost_only_t),
            }
        if save_fits:
            params_rows, series_rows = [], []
            for ch, _lst in by_chan.items():
                d = diag[ch]
                hl = (
                    (np.log(2) / abs(d.get("exp_b", np.nan)))
                    if (d["chosen"] == "exp" and d.get("exp_b") not in (None, 0))
                    else np.nan
                )
                params_rows.append(
                    {
                        "channel": ch,
                        "time_model_used": d["chosen"],
                        "time_model_requested": d.get("time_model_requested", ""),
                        "fallback_reason": d.get("fallback_reason", ""),
                        "t_peak": int(d.get("t_peak", 0)),
                        "effective_boost_only_t": bool(d.get("effective_boost_only_t", False)),
                        "exp_a": d.get("exp_a", np.nan),
                        "exp_b": d.get("exp_b", np.nan),
                        "half_life_frames": hl,
                        "baseline": d["baseline"],
                        "time_window": time_window,
                        "n_timepoints": len(d["stats_model"]),
                    }
                )
                for i, sm in enumerate(d["stats_model"]):
                    series_rows.append(
                        {
                            "channel": ch,
                            "time_index": i,
                            "stats_model": float(sm),
                            "time_gain_raw": float(d["baseline"] / max(sm, 1e-6)),
                            "time_gain": float(d["gains_t"][i]),
                            "time_model_used": d["chosen"],
                            "baseline": d["baseline"],
                        }
                    )
            pd.DataFrame(params_rows).to_csv(win_safe_path(out_dir / time_params_csv), index=False)
            pd.DataFrame(series_rows).to_csv(win_safe_path(out_dir / time_series_csv), index=False)
            logging.info(f"Saved TIME fits -> {out_dir / time_params_csv}, {out_dir / time_series_csv}")

    # ---------- Z fits REUSE (load if provided) ----------
    z_reuse_map: dict[tuple[str, int], dict] = {}
    if reuse_z_fits:
        zdf = pd.read_csv(reuse_z_fits)
        if "channel" in zdf.columns and "time_index" in zdf.columns:
            for _, r in zdf.iterrows():
                z_reuse_map[(str(r["channel"]), int(r["time_index"]))] = {
                    "z_fit_start": int(r["z_fit_start"]),
                    "z_exp_a": float(r["z_exp_a"]),
                    "z_exp_b": float(r["z_exp_b"]),
                    "target_value": float(r["target_value"]),
                    "z_len": int(r.get("z_len", -1)),
                }
        logging.info(f"Loaded Z fits for {len(z_reuse_map)} (channel,time) pairs from {reuse_z_fits}")

    # ---------- per-file processing (optionally parallel) ----------
    rows: list[dict[str, object]] = []
    z_overlays: dict[tuple[str, int], dict[str, np.ndarray]] = {}
    z_fit_rows: list[dict[str, object]] = []
    # Lattice-lightsheet tilt caches (only populated when dataset_modality
    # is "lattice_lightsheet"). The illumination axis is fixed for a
    # timelapse so we estimate once per channel from the first volume and
    # reuse the (m_x, m_y) slopes for all timepoints.
    lattice_tilt_cache: dict[str, tuple[float, float, float, int, int]] = {}
    lattice_first_arr_cache: dict[str, dict[str, np.ndarray | float | int]] = {}
    is_lattice_global = str(dataset_modality).lower() == "lattice_lightsheet"

    # Initialize async saver for pipelined I/O (overlaps writes with compute)
    saver: PipelinedTiffSaver | None = None
    if async_write and write_images and not stream_write and not is_lattice_global:
        saver = PipelinedTiffSaver(max_pending=4)
        logging.info("Using pipelined async writes for improved throughput")
    elif is_lattice_global:
        logging.info("Lattice modality detected — using synchronous writes for oblique-axis apply")

    def _process_file(p: Path):
        # Reserve this file's working set from the one host-RAM budget before reading it, so
        # the workers never hold more than the budget at once; a file too large to hold whole
        # is read lazily in z-slabs and reserves only its slabs.
        need, lazy = _zatt_file_plan(p)
        with HOST_RAM.reserve(need):
            arr = _open_stack(p, read_memmap, lazy=lazy)
            try:
                return _process_opened(p, arr)
            finally:
                if _is_lazy(arr):
                    arr.close()

    def _process_opened(p: Path, arr):
        ch, t = parse_channel_time(p.name)
        # Map channel code (e.g., 'C1') to name (e.g., 'mEGFP') for diag lookup
        ch_name = ch_code_to_name.get(ch, ch)
        t_gain = time_gain_by_file.get(p, 1.0)
        t_gain_raw = time_gain_raw_by_file.get(p, float(t_gain))
        out_path = out_dir / (p.stem + suffix + p.suffix)
        skip_write = skip_if_exists and write_images and verified_existing_output(out_path, tuple(arr.shape))

        def _handle(vol3d, c_label: str):
            # Z fits are keyed by the same per-plane label the rows and
            # z_overlays use, so each internal plane of a 4D file reuses its own.
            rparams = None
            if (c_label, t) in z_reuse_map:
                R = z_reuse_map[(c_label, t)]
                if (R.get("z_len", vol3d.shape[0]) == vol3d.shape[0]) or (R.get("z_len", -1) < 0):
                    rparams = R
                else:
                    logging.warning(
                        f"{p.name} [{c_label}]: Z length mismatch "
                        f"(file {vol3d.shape[0]} vs reuse {R.get('z_len')}); refitting."
                    )

            # Lattice lightsheet path: estimate the oblique beam axis from
            # bright-nuclei centroids and fit/apply the gain along that axis.
            # Reuses the previously-detected angle so all timepoints share
            # the same axis (axis is fixed for a timelapse).
            is_lattice = str(dataset_modality).lower() == "lattice_lightsheet"
            if is_lattice and rparams is None:
                # First need a coarse nuclei z-range to seed tilt estimation.
                qs_seed = [q_hi]
                P_seed = _percentiles_multi_chunked(vol3d, qs_seed, use_gpu, xy_stride=full_xy_stride, z_chunk=z_chunk)
                hi_seed = P_seed[0]
                if nuclei_zrange_auto and (nuclei_z_lo is None or nuclei_z_hi is None):
                    # Mask compact bright debris BEFORE locating the nuclei z-range.
                    # detect_nuclei_z_range thresholds the per-z p99.5 curve, and a
                    # calibration bead is a p99.5-saturating object, so raw seed
                    # percentiles keep bead-only planes above the threshold and the
                    # range runs to the end of the stack. That range is then treated
                    # as authoritative (z_fit_end = eff_z_hi), which is how a ~12x
                    # gain ended up extrapolated onto bead-and-noise planes.
                    _seed_params = params_dict or {}
                    if _parse_bool_param(_seed_params.get("zatt_debris_mask"), True):
                        P_bg = _percentiles_multi_chunked(
                            vol3d, [q_bg, 90.0], use_gpu, xy_stride=full_xy_stride, z_chunk=z_chunk
                        )
                        hi_seed = _apoptotic_masked_hi(
                            vol3d,
                            P_bg[0],
                            P_bg[1],
                            float(q_hi),
                            float(_seed_params.get("zatt_debris_bright_k", 2.0) or 2.0),
                            _debris_area_px(_seed_params),
                            hi_fallback=hi_seed,
                        )
                    nz_lo, nz_hi = detect_nuclei_z_range(hi_seed, hi_frac=float(nuclei_hi_frac))
                else:
                    nz_lo = int(nuclei_z_lo) if nuclei_z_lo is not None else 0
                    nz_hi = int(nuclei_z_hi) if nuclei_z_hi is not None else int(vol3d.shape[0]) - 1
                # Reuse pre-detected tilt for this channel when available.
                tilt = lattice_tilt_cache.get(c_label)
                if tilt is None:
                    _tilt_params = params_dict or {}
                    m_x, m_y, angle_deg = estimate_lattice_tilt(
                        vol3d,
                        nz_lo,
                        nz_hi,
                        use_gpu=use_gpu,
                        xy_stride=max(2, full_xy_stride),
                        debris_area_max=(
                            _debris_area_px(_tilt_params)
                            if _parse_bool_param(_tilt_params.get("zatt_debris_mask"), True)
                            else 0
                        ),
                        expected_slope_mag=expected_lattice_slope_magnitude(_tilt_params),
                    )
                    lattice_tilt_cache[c_label] = (m_x, m_y, angle_deg, nz_lo, nz_hi)
                    if c_label not in lattice_first_arr_cache:
                        # Keep a single z-projection (max along y) of the first
                        # volume per channel for the QC PDF axis overlay, with
                        # beads/debris suppressed so the display contrast is set by
                        # the nuclei rather than by saturated beads.
                        _mip_params = params_dict or {}
                        _xz, _yz, _vmax = _debris_suppressed_mips(
                            vol3d,
                            float(q_bg),
                            float(_mip_params.get("zatt_debris_bright_k", 2.0) or 2.0),
                            _debris_area_px(_mip_params),
                            int(nz_lo),
                            int(nz_hi),
                            use_gpu,
                            full_xy_stride,
                            z_chunk,
                            voxel_xy_um=float(_mip_params.get("voxel_xy_um", 0.145) or 0.145),
                            voxel_z_um=float(_mip_params.get("voxel_z_um", 0.0) or 0.0),
                        )
                        lattice_first_arr_cache[c_label] = {
                            "xz_mip": _xz,
                            "yz_mip": _yz,
                            "mip_vmax": float(_vmax),
                            "m_x": float(m_x),
                            "m_y": float(m_y),
                            "angle_deg": float(angle_deg),
                            "nz_lo": int(nz_lo),
                            "nz_hi": int(nz_hi),
                        }
                    logging.info(
                        f"  [{c_label}] LLS tilt estimate: m_x={m_x:.3f} m_y={m_y:.3f} "
                        f"angle={angle_deg:.2f}° (z range {nz_lo}-{nz_hi})"
                    )
                else:
                    m_x, m_y, angle_deg, nz_lo, nz_hi = tilt
                info, target_val = compute_oblique_z_gain(
                    vol3d,
                    q_bg,
                    q_hi,
                    max_gain,
                    use_gpu,
                    m_x=float(m_x),
                    m_y=float(m_y),
                    boost_only_z=boost_only_z,
                    target_percentile=target_percentile,
                    n_t_bins=int(lattice_n_t_bins),
                    xy_stride=max(2, full_xy_stride),
                    nuclei_hi_frac=float(nuclei_hi_frac),
                    snr_lo_q=snr_lo_q,
                    snr_hi_q=snr_hi_q,
                )
                info["nuclei_z_lo"] = int(nz_lo)
                info["nuclei_z_hi"] = int(nz_hi)
                # Stash the per-channel angle on info so QC can label plots.
                info["lattice_angle_deg"] = float(angle_deg)
                # Backfill the cache (used by the tilt-validation PDF page)
                # with the fitted oblique alpha so the QC arrow can point in
                # the direction of *increasing* gain (sign(-alpha) along +t).
                if c_label in lattice_first_arr_cache and "oblique_alpha" not in lattice_first_arr_cache[c_label]:
                    lattice_first_arr_cache[c_label]["oblique_alpha"] = float(info.get("oblique_alpha", 0.0))
            else:
                # Epifluorescence (or LLS reuse): fit and apply the
                # z-attenuation exponential across the FULL stack so the gain
                # is the continuous inverse of the depth decay (monotonically
                # increasing with depth, clipped only by max_gain).
                #
                # The bright-nuclei z-range restriction is a deskewed-lattice
                # feature: it exists to keep the dim background slabs above and
                # below the imaging wedge from flattening the exp fit, and it
                # pins the gain to identity outside that band. True LLS data is
                # handled in the oblique path above (which has its own nuclei
                # detection), so auto-detecting a range here only ever fired on
                # epifluorescence stacks — where the signal decays monotonically
                # with no dim slabs — and pinned the deepest, most-attenuated
                # slices to gain=1.0. That produced a flat "step" in the gain
                # curve instead of correcting attenuation. Honor only an
                # explicit manual range here; ignore nuclei_zrange_auto.
                eff_nz_lo: int | None = None
                eff_nz_hi: int | None = None
                if nuclei_z_lo is not None and nuclei_z_hi is not None:
                    eff_nz_lo = int(nuclei_z_lo)
                    eff_nz_hi = int(nuclei_z_hi)
                _zpd = params_dict or {}
                # Trust the object-count 3D-bbox crop's Z-extent: force z_fit_end to
                # the top of the cropped stack so the gain fits/boosts across the full
                # object range (target then spans the full range; the boundary taper
                # still eases the top). Falls back to the manual override / occupancy
                # auto-detection otherwise. See _trust_crop_z_fit_end.
                _zfe_index = _parse_optional_int(_zpd.get("zatt_z_fit_end_index"))
                _zfe_index = (
                    _zfe_index
                    if _zfe_index is not None
                    else _trust_crop_z_fit_end(_zpd, int(vol3d.shape[0]), _zfe_index, eff_nz_hi)
                )
                info, target_val = compute_z_gain(
                    vol3d,
                    q_bg,
                    q_hi,
                    z_model,
                    max_gain,
                    use_gpu,
                    xy_stride=full_xy_stride,
                    z_chunk=z_chunk,
                    boost_only_z=boost_only_z,
                    target_percentile=target_percentile,
                    z_boost_min_index=z_boost_min_index,
                    z_boost_min_frac=z_boost_min_frac,
                    z_boost_min_auto=z_boost_min_auto,
                    z_fit_auto=z_fit_auto,
                    z_fit_min_index=z_fit_min_index,
                    reuse_params=rparams,
                    snr_lo_q=snr_lo_q,
                    snr_hi_q=snr_hi_q,
                    nuclei_z_lo=eff_nz_lo,
                    nuclei_z_hi=eff_nz_hi,
                    # Auto z_fit_end (object extent) + positional boundary taper
                    # (read from config; defaults enable the fix so the out-of-focus
                    # slices above the objects aren't boosted, while dim object slices
                    # keep full gain).
                    z_fit_end_auto=str(_zpd.get("zatt_z_fit_end_auto", "occupancy")),
                    z_fit_end_index=_zfe_index,
                    occ_k=float(_zpd.get("zatt_occ_k", 4.0)),
                    occ_floor=float(_zpd.get("zatt_occ_floor", 0.01)),
                    snr_relative=_parse_bool_param(_zpd.get("zatt_snr_relative"), True),
                    snr_end=float(_zpd.get("zatt_snr_end", 0.30)),
                    z_fit_end_frac=float(_zpd.get("zatt_z_fit_end_frac", 0.1)),
                    z_fit_end_debounce=int(_zpd.get("zatt_z_fit_end_debounce", 3)),
                    gain_taper=_parse_bool_param(_zpd.get("zatt_gain_taper"), True),
                    gain_taper_width=int(_zpd.get("zatt_gain_taper_width", 4)),
                    # Per-slice apoptotic/mitotic object masking from the fit signal.
                    debris_mask=_parse_bool_param(_zpd.get("zatt_debris_mask"), True),
                    debris_clamp_fit_end=_parse_bool_param(_zpd.get("zatt_debris_clamp_fit_end"), True),
                    debris_clamp_frac=float(_zpd.get("zatt_debris_clamp_frac", 0.1) or 0.1),
                    debris_bright_k=float(_zpd.get("zatt_debris_bright_k", 2.0) or 2.0),
                    debris_area_max=_debris_area_px(_zpd),
                )

            # Clamp total gain (z × t) to max_gain so the widget controls the
            # actual maximum multiplicative correction applied to any pixel.
            # For oblique mode the clamp is baked into the per-voxel apply
            # so skip the proxy-array rescale here (would also be incorrect
            # because gain_z is a per-z proxy of an x,y,z field).
            if not is_lattice:
                total_gain = info["gain_z"] * float(t_gain)
                if float(t_gain) > 1.0:
                    clamped_total = np.clip(total_gain, None, max_gain)
                    info["gain_z"] = (clamped_total / float(t_gain)).astype(np.float32)

            # Uniform anti-clip scale factor from modeled Δ
            dtype = vol3d.dtype
            dtype_max = np.iinfo(dtype).max if np.issubdtype(dtype, np.integer) else 65535.0
            est_hi = info["stat_model"] * info["gain_z"] * float(t_gain)
            est_hi_max = float(np.max(est_hi))
            scale_factor = 1.0 if est_hi_max <= 0 else min(1.0, float(safety_headroom) * float(dtype_max) / est_hi_max)

            # Write output image unless skip_write is set (output already exists)
            if write_images and not skip_write:
                if is_lattice:
                    # Oblique path is synchronous-only in this PR.
                    apply_and_write_oblique_full(vol3d, info, t_gain, scale_factor, out_path, tiff_compress)
                elif stream_write:
                    apply_and_write_streaming(
                        vol3d, info, t_gain, use_gpu, z_apply_chunk, scale_factor, out_path, tiff_compress
                    )
                elif saver is not None:
                    # Use async write for pipelined I/O (returns immediately)
                    apply_and_write_full_async(
                        vol3d,
                        info,
                        t_gain,
                        use_gpu,
                        scale_factor,
                        out_path,
                        tiff_compress,
                        saver,
                        z_apply_chunk=z_apply_chunk,
                    )
                else:
                    apply_and_write_full(
                        vol3d,
                        info,
                        t_gain,
                        use_gpu,
                        scale_factor,
                        out_path,
                        tiff_compress,
                        z_apply_chunk=z_apply_chunk,
                    )

            # Per-slice rows
            Z = vol3d.shape[0]
            stat_z_post = info["stat_model"] * info["gain_z"]
            stat_zt_post = stat_z_post * float(t_gain) * float(scale_factor)
            # Detectability CNR against a FIXED background-noise floor (median
            # over z). A per-slice multiplicative gain scales signal and noise
            # together, so a CNR with a per-slice noise denominator is
            # gain-invariant and pre/post overlap exactly. Holding the floor
            # constant (the level a global normalization imposes downstream)
            # makes the post curve show the depth-dependent detectability the
            # correction buys: pre decays with depth, post is lifted flat.
            noise_ref = _fixed_noise_floor(info["noise_sigma"])
            cnr_pre = (info["stat_model"] / noise_ref).astype(np.float32)
            cnr_post = (stat_z_post / noise_ref).astype(np.float32)
            my_rows = []
            for zi in range(Z):
                my_rows.append(
                    {
                        "filename": p.name,
                        "out_filename": out_path.name,
                        "channel": c_label,
                        "time_index": t,
                        "z_index": zi,
                        "bg": float(info["bg"][zi]),
                        "hi": float(info["hi"][zi]),
                        "stat": float(info["stat"][zi]),
                        "z_gain_raw": float(info["gain_z_raw"][zi]),
                        "z_gain": float(info["gain_z"][zi]),
                        "time_gain_raw": float(t_gain_raw),
                        "time_gain": float(t_gain),
                        "total_gain": float(info["gain_z"][zi] * t_gain),
                        "stat_z_post": float(stat_z_post[zi]),
                        "stat_zt_post": float(stat_zt_post[zi]),
                        "cnr_pre": float(cnr_pre[zi]),
                        "cnr_post": float(cnr_post[zi]),
                        "scale_factor": float(scale_factor),
                        "z_fit_start": int(info["z_fit_start"]),
                        "applied": int(bool(apply_gain)),
                        "boost_only_z": int(bool(boost_only_z)),
                        "boost_only_t": int(bool(boost_only_t_by_ch.get(ch_name, boost_only_t))),
                        "time_model_used": diag[ch_name]["chosen"],
                    }
                )
            return my_rows, (c_label, t, info, bool(rparams is not None), target_val)

        # One (label, t, info, reused_z, target_val) entry per processed plane:
        # a 4D file yields one per internal channel, labelled like its rows.
        if arr.ndim == 3:
            r, entry = _handle(arr, ch)
            del arr
            gc.collect()
            return r, [entry]
        elif arr.ndim == 4:
            all_rows = []
            entries = []
            for c in range(arr.shape[0]):
                r, entry = _handle(arr[c], f"{ch}|C{c}")
                all_rows.extend(r)
                entries.append(entry)
            del arr
            gc.collect()
            return all_rows, entries
        else:
            # Read the shape BEFORE the del: reading it after raised
            # UnboundLocalError instead of this ValueError, so the operator saw
            # "cannot access local variable 'arr'" and never learned which file
            # had the unsupported shape.
            bad_shape = arr.shape
            del arr
            raise ValueError(f"Unsupported shape {bad_shape} for {p}")

    def _consume(r, entries):
        rows.extend(r)
        for ch, t, info, reused_z, target_val in entries:
            stat = info["stat_model"]
            # Detectability CNR against a fixed background-noise floor (see
            # _fixed_noise_floor): pre decays with depth, post is lifted flat.
            noise_ref = _fixed_noise_floor(info["noise_sigma"])
            cnr_pre_z = (stat / noise_ref).astype(np.float32)
            cnr_post_z = (stat * info["gain_z"] / noise_ref).astype(np.float32)
            z_overlays[(ch, t)] = {
                "stat": (info["stat"] if not reused_z else None),
                "stat_raw": (info.get("stat_raw") if not reused_z else None),
                "stat_model": info["stat_model"],
                "post": info["stat_model"] * info["gain_z"],
                "target_val": target_val,
                "z_fit_start": info["z_fit_start"],
                "reused": reused_z,
                "cnr_pre_z": cnr_pre_z,
                "cnr_post_z": cnr_post_z,
                "noise_ref": noise_ref,
                # Surface the gain clamp in the PDF: gain_z_raw vs gain_z lets
                # the user see immediately when max_gain (or boost_only) is
                # clipping the correction.
                "gain_z_raw": info.get("gain_z_raw"),
                "gain_z": info["gain_z"],
                "max_gain_used": float(max_gain),
                # Nuclei range so the QC PDF can show the fit-window bounds.
                "nuclei_z_lo": int(info.get("nuclei_z_lo", 0)),
                "nuclei_z_hi": int(info.get("nuclei_z_hi", len(info["stat_model"]) - 1)),
                # z_fit_end + SNR-taper anchors for the QC gain panel.
                "z_fit_end": int(info.get("z_fit_end", len(info["stat_model"]) - 1)),
                "z_taper_start": int(info.get("z_taper_start", len(info["stat_model"]) - 1)),
                "z_last_boost": int(info.get("z_last_boost", int(info["z_fit_start"]))),
                "gain_last_boost": float(info.get("gain_last_boost", 1.0)),
                "gain_at_taper_start": float(info.get("gain_at_taper_start", 1.0)),
                "gain_taper": bool(info.get("gain_taper", False)),
                # Oblique-axis fields (None when not lattice).
                "is_oblique": bool(info.get("z_model_used", "") == "oblique_exp"),
                "t_centers": info.get("t_centers"),
                "t_stat": info.get("t_stat"),
                "t_stat_model": info.get("t_stat_model"),
                "t_gain": info.get("t_gain"),
                "t_gain_raw": info.get("t_gain_raw"),
                "t_lo_bin": info.get("t_lo_bin"),
                "t_hi_bin": info.get("t_hi_bin"),
                "lattice_angle_deg": info.get("lattice_angle_deg"),
                "oblique_m_x": info.get("oblique_m_x"),
                "oblique_m_y": info.get("oblique_m_y"),
            }
            if (not reused_z) and save_z_fits and info.get("z_model_used", "exp") == "exp":
                z_fit_rows.append(
                    {
                        "channel": ch,
                        "time_index": t,
                        "z_len": len(info["stat_model"]),
                        "z_fit_start": int(info["z_fit_start"]),
                        "z_fit_end": int(info.get("z_fit_end", len(info["stat_model"]) - 1)),
                        "z_taper_start": int(info.get("z_taper_start", len(info["stat_model"]) - 1)),
                        "z_last_boost": int(info.get("z_last_boost", int(info["z_fit_start"]))),
                        "gain_last_boost": float(info.get("gain_last_boost", 1.0)),
                        "z_exp_a": float(info.get("z_exp_a", np.nan)),
                        "z_exp_b": float(info.get("z_exp_b", np.nan)),
                        "target_value": float(target_val),
                        "target_percentile": float(target_percentile),
                        "z_fit_end_method": str((params_dict or {}).get("zatt_z_fit_end_auto", "occupancy")),
                        "gain_taper": int(bool(info.get("gain_taper", False))),
                        "z_model_used": info.get("z_model_used", "exp"),
                        "boost_only_z": int(bool(boost_only_z)),
                        "z_boost_min_index": int(z_boost_min_index) if z_boost_min_index is not None else -1,
                        "z_boost_min_frac": float(z_boost_min_frac) if z_boost_min_frac is not None else np.nan,
                    }
                )

    # run (optionally parallel)
    scheduler_devices = _dispatch_apply_loop(
        files=files,
        process_file=_process_file,
        consume=_consume,
        workers=int(workers),
        use_gpu=bool(use_gpu),
        gpu_devices=gpu_devices,
        slots_per_gpu=slots_per_gpu,
        vram_per_slot_gb=float(vram_per_slot_gb),
    )
    _release_gpu_pools(scheduler_devices)

    # Wait for all async writes to complete before writing CSVs
    if saver is not None:
        logging.info("Waiting for async writes to complete...")
        saver.wait_all()
        saver.shutdown()
        logging.info("All async writes completed")

    # ---------- CSV (per-slice) ----------
    csv_path = out_dir / csv_name
    with open(win_safe_path(csv_path), "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "filename",
                "out_filename",
                "channel",
                "time_index",
                "z_index",
                "bg",
                "hi",
                "stat",
                "z_gain_raw",
                "z_gain",
                "time_gain_raw",
                "time_gain",
                "total_gain",
                "stat_z_post",
                "stat_zt_post",
                "cnr_pre",
                "cnr_post",
                "scale_factor",
                "z_fit_start",
                "applied",
                "boost_only_z",
                "boost_only_t",
                "time_model_used",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)
    logging.info(f"Images -> {out_dir}")
    logging.info(f"Gains CSV -> {csv_path}")

    # ---------- Z fits CSV (per-file) ----------
    if save_z_fits and len(z_fit_rows):
        zfits_path = out_dir / z_fits_csv
        pd.DataFrame(z_fit_rows).to_csv(win_safe_path(zfits_path), index=False)
        logging.info(f"Saved Z fits -> {zfits_path}")

    # ---------- Save diagnostic data for plot regeneration ----------
    if save_plots:
        diag_path = out_dir / diag_data_file
        diag_data = {
            "diag": diag,
            "z_overlays": [[ch, t, v] for (ch, t), v in z_overlays.items()],
            "rows": rows,
            "by_chan_keys": list(by_chan.keys()),  # Just the channel names
            "time_window": time_window,
        }
        _save_diag_data(diag_path, diag_data)
        logging.info(
            f"Saved diagnostic data -> {diag_path} (use regenerate_plots_only=True to regenerate PDF without reprocessing)"
        )

    # ---------- QC plots ----------
    if save_plots:
        pdf_path = out_dir / plots_pdf_name
        with PdfPages(pdf_path) as pdf:
            # ---- Time curves per channel (2-panel: stats + time-gain) ----
            for ch, _lst in by_chan.items():
                d = diag[ch]
                stats_t = d["stats_t"]
                mexp, mma = d["model_exp"], d["model_ma"]
                rmse_exp, rmse_ma, chosen = d["rmse_exp"], d["rmse_ma"], d["chosen"]
                a = float(d.get("exp_a", np.nan))
                b = float(d.get("exp_b", np.nan))
                t_peak = int(d.get("t_peak", 0))
                fallback_reason = str(d.get("fallback_reason", ""))
                t_requested = str(d.get("time_model_requested", "")) or "?"
                eff_bt = bool(d.get("effective_boost_only_t", False))
                gains_t = d.get("gains_t", np.ones(len(stats_t), np.float32))
                gains_t_raw = d.get("gains_t_raw", gains_t)
                t = np.arange(len(stats_t))
                z_idx = d.get("z_indices")
                z_info = ""
                if z_idx is not None:
                    if len(z_idx) <= 5:
                        z_info = f" | z-planes: {z_idx.tolist()}"
                    else:
                        z_info = f" | z-planes: [{z_idx[0]}..{z_idx[-1]}] (n={len(z_idx)})"
                title_extra = f" | requested={t_requested}"
                if fallback_reason:
                    title_extra += f" | {fallback_reason}"
                fig, (ax1, axg) = plt.subplots(
                    2, 1, figsize=(7.2, 6.0), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
                )
                ax1.set_title(f"Time curve (ch {ch}) — chosen: {chosen}{title_extra}{z_info}")
                ax1.plot(t, stats_t, marker="o", linestyle="", label="M_t data", markersize=3)
                ax1.plot(t, mexp, label="exp fit")
                ax1.plot(t, mma, label="MA fit")
                # t_peak marker — shows the decay-tail start used by time_fit_auto="max"
                if 0 < t_peak < len(stats_t) - 1:
                    ax1.axvline(t_peak, color="k", linestyle=":", linewidth=1, label=f"t_peak={t_peak}")
                ax1.set_ylabel("median_z(Δ̂_z)")
                # Prefer the fixed-floor CNR so this axis means the same thing as
                # the z page's "CNR (vs fixed noise floor)" and as the sibling
                # time-curve plot. Falls back to the old per-timepoint SNR for
                # diagnostics written before cnr_t existed.
                snr_t = d.get("cnr_t", None)
                cnr_axis = snr_t is not None
                if snr_t is None:
                    snr_t = d.get("snr_t", None)
                ax2 = ax1.twinx()
                if snr_t is not None and not (isinstance(snr_t, float) and np.isnan(snr_t)):
                    ax2.plot(
                        t, snr_t, color="purple", linestyle="--", alpha=0.8, label="CNR pre" if cnr_axis else "SNR"
                    )
                    ax2.set_ylabel("CNR (vs fixed noise floor)" if cnr_axis else "SNR (median_z)")
                exp_txt = (
                    f"exp: y = exp({a:.3g} + {b:.3g}·t)  |  RMSE={rmse_exp:.4g}"
                    if np.isfinite(a) and np.isfinite(b)
                    else f"exp fit  |  RMSE={rmse_exp:.4g}"
                )
                ma_txt = f"MA(window={time_window}, reflect)  |  RMSE={rmse_ma:.4g}"
                ax1.text(
                    0.99,
                    0.12,
                    exp_txt,
                    transform=ax1.transAxes,
                    va="bottom",
                    ha="right",
                    fontsize=8,
                    bbox={"boxstyle": "round", "facecolor": "#fff", "alpha": 0.6},
                )
                ax1.text(
                    0.99,
                    0.02,
                    ma_txt,
                    transform=ax1.transAxes,
                    va="bottom",
                    ha="right",
                    fontsize=8,
                    bbox={"boxstyle": "round", "facecolor": "#fff", "alpha": 0.6},
                )
                lines1, labels1 = ax1.get_legend_handles_labels()
                lines2, labels2 = ax2.get_legend_handles_labels()
                ax1.legend(lines1 + lines2, labels1 + labels2, loc="best", fontsize=8)

                # Bottom panel: time_gain_raw vs clamped time_gain
                axg.plot(t, np.asarray(gains_t_raw, dtype=np.float32), label="time_gain_raw", color="#888")
                axg.plot(t, np.asarray(gains_t, dtype=np.float32), label="time_gain (applied)", color="#1f77b4")
                axg.axhline(1.0, color="k", linestyle=":", linewidth=0.8)
                if 0 < t_peak < len(stats_t) - 1:
                    axg.axvline(t_peak, color="k", linestyle=":", linewidth=1)
                axg.set_xlabel("time index")
                axg.set_ylabel("gain")
                axg.set_title(f"boost_only_t={eff_bt}", fontsize=9)
                axg.legend(loc="best", fontsize=8)
                fig.tight_layout()
                pdf.savefig(fig)
                plt.close(fig)

            # ---- Lattice tilt overlay (one page per channel, first timepoint only) ----
            if lattice_first_arr_cache:
                for ch_lab, cache in lattice_first_arr_cache.items():
                    xz = np.asarray(cache["xz_mip"], dtype=np.float32)
                    yz = np.asarray(cache["yz_mip"], dtype=np.float32)
                    m_x = float(cache["m_x"])
                    m_y = float(cache["m_y"])
                    angle_deg = float(cache["angle_deg"])
                    nz_lo = int(cache["nz_lo"])
                    nz_hi = int(cache["nz_hi"])
                    Zc, Wc = xz.shape
                    Zc2, Hc = yz.shape
                    # The arrow points along the +t direction (beam axis)
                    # if and only if alpha < 0 (the typical decay case where
                    # gain grows along +t). For a rising signal (alpha > 0)
                    # the gain falls along +t, so we flip the arrow to point
                    # toward the high-gain end.
                    alpha = float(cache.get("oblique_alpha", -1.0))
                    arrow_sign = -1.0 if alpha > 0 else 1.0  # +1 = head at high-z end
                    vmax_disp = float(cache.get("mip_vmax", 0.0)) or None
                    fig3, (axxz, axyz) = plt.subplots(1, 2, figsize=(11.0, 5.2))
                    for ax_panel, mip, slope, lat_label, slope_label, n_lat in (
                        (axxz, xz, m_x, "x", "m_x", Wc),
                        (axyz, yz, m_y, "y", "m_y", Hc),
                    ):
                        vmax_panel = vmax_disp
                        if vmax_panel is None:
                            vmax_panel = float(np.percentile(mip, 99.5)) if mip.size else 1.0
                        ax_panel.imshow(mip, cmap="gray", origin="upper", aspect="auto", vmax=vmax_panel)
                        ax_panel.set_title(
                            f"{lat_label.upper()}Z MIP (max along {'y' if lat_label == 'x' else 'x'})\n"
                            f"{slope_label}={slope:.3f}",
                            fontsize=9,
                        )
                        ax_panel.set_xlabel(lat_label)
                        ax_panel.set_ylabel("z")
                        _draw_beam_axis_arrow(ax_panel, slope, n_lat, Zc, arrow_sign)
                        _draw_nuclei_z_band(ax_panel, nz_lo, nz_hi)
                        ax_panel.legend(loc="upper right", fontsize=8, framealpha=0.85)
                    fig3.suptitle(
                        (
                            f"Lattice tilt validation (ch {ch_lab}) — angle≈{angle_deg:.1f}° "
                            f"(voxel-index)  |  α={alpha:+.3g}\n"
                            "red arrow → direction of increasing z-attenuation gain; "
                            "beads/debris masked so contrast is set by the nuclei"
                        ),
                        fontsize=9,
                    )
                    # Leave room for the two-line suptitle; a bare tight_layout()
                    # runs the panel titles into it.
                    fig3.tight_layout(rect=(0.0, 0.0, 1.0, 0.90))
                    pdf.savefig(fig3)
                    # Also export the tilt-axis overlay as a standalone PNG so the
                    # detected beam axis can be verified without opening the QC PDF.
                    try:
                        safe_ch = re.sub(r"[^A-Za-z0-9._-]+", "_", str(ch_lab)).strip("_") or "ch"
                        tilt_png_path = pdf_path.parent / f"TiltAxis_Detected_{safe_ch}.png"
                        fig3.savefig(win_safe_path(tilt_png_path), dpi=150, bbox_inches="tight")
                        logging.info(f"Saved tilt-axis verification PNG -> {tilt_png_path}")
                    except Exception as e:
                        logging.warning(f"Failed to save standalone tilt-axis PNG for ch {ch_lab}: {e}")
                    plt.close(fig3)

            # ---- Z overlays (Δ_z raw + fitted + post + gain_z) for first/last time ----
            df = pd.DataFrame(rows)
            if df.empty or "channel" not in df.columns:
                logging.warning("Skipping Z overlay plots: DataFrame missing 'channel' column")
            else:
                for ch in df["channel"].unique():
                    sub = df[df["channel"] == ch]
                    for t_pick in [sub["time_index"].min(), sub["time_index"].max()]:
                        zz = z_overlays.get((ch, t_pick))
                        if zz is None:
                            continue
                        is_obl = bool(zz.get("is_oblique", False))
                        z = np.arange(len(zz["stat_model"]))
                        max_gain_used = float(zz.get("max_gain_used", max_gain))
                        nz_lo = int(zz.get("nuclei_z_lo", 0))
                        nz_hi = int(zz.get("nuclei_z_hi", len(z) - 1))
                        # Two-panel: stats + gain
                        fig2, (axz, axgz) = plt.subplots(
                            2, 1, figsize=(7.2, 6.0), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
                        )
                        # In oblique mode the fit lives on t = m_x*x + m_y*y + z, and
                        # these per-z arrays are a frame-centre CUT through that field,
                        # not the fitted curve. Saying so stops the z page and the
                        # along-beam page from looking like they disagree.
                        tag = " [oblique: frame-centre cut, fit is along-beam]" if is_obl else ""
                        title = f"Z overlays (ch {ch}, T{t_pick:02d}){tag} — fit_start={int(zz['z_fit_start'])}"
                        if zz.get("reused"):
                            title += " (reuse)"
                        axz.set_title(title)
                        if zz["stat"] is not None:
                            zz_raw = zz.get("stat_raw")
                            if zz_raw is not None:
                                axz.plot(z, zz_raw, color="tab:red", alpha=0.5, label="Δ_z (raw, pre-mask)")
                            axz.plot(z, zz["stat"], label="Δ_z (apoptotic-masked)")
                        else:
                            axz.plot([], [], label="Δ_z [omitted; reuse]")
                        axz.plot(z, zz["stat_model"], label="Δ̂_z (fit)")
                        axz.plot(z, zz["post"], label="Δ̂_z * z_gain (post)")
                        axz.axvline(int(zz["z_fit_start"]), color="k", linestyle=":", linewidth=1)
                        if nz_lo > 0:
                            axz.axvline(
                                nz_lo, color="cyan", linestyle="--", linewidth=0.8, label=f"nuclei z_lo={nz_lo}"
                            )
                        if nz_hi < len(z) - 1:
                            axz.axvline(
                                nz_hi, color="cyan", linestyle="--", linewidth=0.8, label=f"nuclei z_hi={nz_hi}"
                            )
                        axz.set_ylabel("Δ")
                        axsnr = axz.twinx()
                        if "cnr_pre_z" in zz:
                            # Only CNR pre is shown. CNR post is NOT plotted: a valid
                            # corrected CNR needs per-object local noise from the
                            # segmentation masks, which don't exist at this stage — the
                            # old "post" curve was a gain-scaled proxy that overlapped
                            # CNR pre and misled users.
                            axsnr.plot(z, zz["cnr_pre_z"], color="purple", linestyle="--", alpha=0.8, label="CNR pre")
                            axsnr.set_ylabel("CNR (vs fixed noise floor)")
                            lines1, labels1 = axz.get_legend_handles_labels()
                            lines2, labels2 = axsnr.get_legend_handles_labels()
                            axz.legend(lines1 + lines2, labels1 + labels2, loc="best", fontsize=8)
                        else:
                            axz.legend(loc="best", fontsize=8)

                        # Bottom panel: gain_z_raw vs applied gain_z. The max_gain
                        # cap is kept in the legend (empty handle) but NOT drawn as a
                        # horizontal line — it flattened the y-scale and hid the blue
                        # applied-gain curve. Instead mark the taper start and the last
                        # boosted slice (with its gain) so the roll-off is inspectable.
                        g_raw = zz.get("gain_z_raw")
                        g_clamp = zz.get("gain_z")
                        if g_raw is not None and g_clamp is not None:
                            g_raw_a = np.asarray(g_raw, dtype=np.float64)
                            g_clamp_a = np.asarray(g_clamp, dtype=np.float64)
                            axgz.plot(z, g_raw_a, color="#888", label="gain_z_raw")
                            axgz.plot(z, g_clamp_a, color="#1f77b4", label="gain_z (applied)")
                            axgz.axhline(1.0, color="k", linestyle=":", linewidth=0.6)
                            # Scale to the APPLIED curve. gain_z_raw is the uncapped
                            # analytic gain; extrapolated off the fitted range it reaches
                            # 1e38, and letting it drive the y-axis compressed the capped
                            # curve -- the one that is actually applied -- onto the zero
                            # line. Observed on a real lattice QC page: a "1e38" axis with
                            # nothing else legible on it.
                            _finite = g_clamp_a[np.isfinite(g_clamp_a)]
                            if _finite.size:
                                _lo, _hi_g = float(_finite.min()), float(_finite.max())
                                _pad = max(0.05 * max(_hi_g - _lo, 1e-6), 0.02)
                                axgz.set_ylim(min(_lo, 1.0) - _pad, max(_hi_g, 1.0) + _pad)
                                _off = int(np.sum(np.isfinite(g_raw_a) & (g_raw_a > _hi_g + _pad)))
                                if _off:
                                    axgz.plot(
                                        [],
                                        [],
                                        color="#888",
                                        label=f"({_off} raw pts above axis — capped)",
                                    )
                            # max_gain: legend-only proxy (no line across the axes)
                            axgz.plot(
                                [],
                                [],
                                color="r",
                                linestyle=":",
                                linewidth=0.8,
                                label=f"max_gain={max_gain_used:.1f} (cap)",
                            )
                            z_taper = int(zz.get("z_taper_start", len(z) - 1))
                            z_end = int(zz.get("z_fit_end", len(z) - 1))
                            z_lastb = int(zz.get("z_last_boost", z_end))
                            g_lastb = float(zz.get("gain_last_boost", 1.0))
                            g_taper = float(zz.get("gain_at_taper_start", 1.0))
                            if zz.get("gain_taper") and z_taper < len(z) - 1:
                                axgz.axvline(
                                    z_taper,
                                    color="orange",
                                    linestyle="--",
                                    linewidth=0.9,
                                    label=f"taper start z={z_taper} (gain={g_taper:.2f})",
                                )
                            if z_end < len(z) - 1:
                                axgz.axvline(
                                    z_end,
                                    color="magenta",
                                    linestyle="--",
                                    linewidth=0.9,
                                    label=f"z_fit_end={z_end} (gain→1 above)",
                                )
                            axgz.set_title(
                                f"z-gain: last boost z={z_lastb} gain={g_lastb:.2f} | max_gain cap={max_gain_used:.1f}",
                                fontsize=9,
                            )
                        axgz.set_xlabel("z index")
                        axgz.set_ylabel("gain")
                        axgz.legend(loc="best", fontsize=7)
                        fig2.tight_layout()
                        pdf.savefig(fig2)
                        plt.close(fig2)

                        # If oblique, also show the t-axis (along-beam) profile
                        if is_obl and zz.get("t_centers") is not None:
                            tc = np.asarray(zz["t_centers"], dtype=np.float32)
                            ts = np.asarray(zz.get("t_stat", np.zeros_like(tc)), dtype=np.float32)
                            tm = np.asarray(zz.get("t_stat_model", np.zeros_like(tc)), dtype=np.float32)
                            tg = np.asarray(zz.get("t_gain", np.zeros_like(tc)), dtype=np.float32)
                            tgr = np.asarray(zz.get("t_gain_raw", np.zeros_like(tc)), dtype=np.float32)
                            t_lo_bin = int(zz.get("t_lo_bin", 0))
                            t_hi_bin = int(zz.get("t_hi_bin", len(tc) - 1))
                            angle = zz.get("lattice_angle_deg")
                            fig4, (axt, axtg) = plt.subplots(
                                2, 1, figsize=(7.2, 6.0), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
                            )
                            ttl = f"Along-beam profile (ch {ch}, T{t_pick:02d})"
                            if angle is not None:
                                ttl += f" — tilt≈{float(angle):.1f}°"
                            axt.set_title(ttl)
                            axt.plot(tc, ts, marker=".", linestyle="", label="Δ_t (raw bin)")
                            axt.plot(tc, tm, label="Δ̂_t (fit)")
                            if 0 <= t_lo_bin < len(tc):
                                axt.axvline(
                                    float(tc[t_lo_bin]),
                                    color="cyan",
                                    linestyle="--",
                                    linewidth=0.8,
                                    label="nuclei t_lo",
                                )
                            if 0 <= t_hi_bin < len(tc):
                                axt.axvline(
                                    float(tc[t_hi_bin]),
                                    color="cyan",
                                    linestyle="--",
                                    linewidth=0.8,
                                    label="nuclei t_hi",
                                )
                            axt.set_ylabel("Δ along beam")
                            axt.legend(loc="best", fontsize=8)
                            axtg.plot(tc, tgr, color="#888", label="gain_raw")
                            axtg.plot(tc, tg, color="#1f77b4", label="gain (applied)")
                            axtg.axhline(1.0, color="k", linestyle=":", linewidth=0.6)
                            # max_gain: legend-only proxy (no line across the axes)
                            axtg.plot(
                                [],
                                [],
                                color="r",
                                linestyle=":",
                                linewidth=0.8,
                                label=f"max_gain={max_gain_used:.1f} (cap)",
                            )
                            axtg.set_xlabel("t (along beam, voxel units)")
                            axtg.set_ylabel("gain")
                            axtg.legend(loc="best", fontsize=8)
                            fig4.tight_layout()
                            pdf.savefig(fig4)
                            plt.close(fig4)
        logging.info(f"QC plots -> {pdf_path}")


# ---------------- Public API wrapper ----------------
def run_z_attenuation_correction(
    input_dir: str | Path,
    output_dir: str | Path,
    pattern: str = "*_T*.tif",
    use_gpu: bool = True,
    apply_gain: bool = True,
    z_model: str = "exp",
    z_fit_auto: str = "max_hi",
    z_boost_min_auto: str = "fit_start",
    time_model: str = "auto",
    time_window: int = 7,
    time_edge_trim: int = 3,
    time_auto_exp_margin: float = 0.98,
    max_gain: float = 10.0,
    boost_only_z: bool = True,
    boost_only_t: bool | str = "auto",
    target_percentile: float = 60.0,
    workers: int = 2,
    z_chunk: int = 32,
    prepass_fast: bool = True,
    xy_stride: int = 16,
    save_plots: bool = True,
    save_fits: bool = True,
    save_z_fits: bool = True,
    skip_if_exists: bool = False,
    channels_to_process: list[str] | None = None,
    params_dict: dict[str, Any] | None = None,
    debug_mode: bool = False,
    regenerate_plots_only: bool = False,
    gpu_devices: list[int] | str | None = "auto",
    slots_per_gpu: int | None = None,
    vram_per_slot_gb: float = 3.0,
    # LLS/oblique and fit-window controls
    time_fit_auto: str = "max",
    nuclei_zrange_auto: bool = True,
    nuclei_hi_frac: float = 0.5,
    nuclei_z_lo: int | None = None,
    nuclei_z_hi: int | None = None,
    dataset_modality: str | None = None,
    lattice_n_t_bins: int = 64,
    **kwargs,
) -> str:
    """Run z-attenuation and photobleaching correction.

    This function performs complete z-attenuation and photobleaching correction
    and routes diagnostics to QC_Diagnostics/ subfolder within output_dir.

    Parameters
    ----------
    input_dir : str
        Input directory containing TIFF stacks (timepoints)
    output_dir : str
        Output directory for corrected files
    pattern : str, optional
        File glob pattern, by default "*_T*.tif"
    use_gpu : bool, optional
        Use GPU acceleration (CuPy), by default True
    apply_gain : bool, optional
        Apply gain corrections, by default True
    z_model : str, optional
        Z-attenuation model: "exp"|"ma"|"none", by default "exp"
    z_fit_auto : str, optional
        Z fit start detection: "none"|"max_hi"|"max_stat", by default "max_hi"
    z_boost_min_auto : str, optional
        Z boost region: "none"|"max_hi"|"max_stat"|"fit_start", by default "fit_start"
    time_model : str, optional
        Time model: "auto"|"exp"|"ma"|"none", by default "auto"
    time_window : int, optional
        Moving average window for time smoothing, by default 7
    time_edge_trim : int, optional
        Frames to trim from start/end for robust fitting, by default 3
    time_auto_exp_margin : float, optional
        Auto-selection margin for exponential vs MA (0.98 = exp must be 2% better), by default 0.98
    max_gain : float, optional
        Maximum allowed gain factor, by default 10.0
    boost_only_z : bool, optional
        Only boost (never attenuate) along Z, by default True
    boost_only_t : bool, optional
        Only boost (never attenuate) over time, by default True
    target_percentile : float, optional
        Target percentile for normalization, by default 60.0
    workers : int, optional
        Number of parallel workers, by default 2
    z_chunk : int, optional
        Z-chunk size for memory efficiency, by default 32
    prepass_fast : bool, optional
        Use fast prepass with spatial subsampling, by default True
    xy_stride : int, optional
        XY subsampling stride for prepass, by default 16
    save_plots : bool, optional
        Save diagnostic plots to PDF, by default True
    save_fits : bool, optional
        Save time fit parameters to CSV, by default True
    save_z_fits : bool, optional
        Save Z fit parameters to CSV, by default True
    skip_if_exists : bool, optional
        Skip if output file already exists, by default False
    channels_to_process : Optional[List[str]], optional
        List of channel names to process. If None, all channels are processed.
        Use to exclude brightfield or process only specific fluorescence channels.
        Channel names should match metadata (e.g., ['mEGFP', 'CollagenIV']), by default None
    debug_mode : bool, optional
        Enable verbose debug logging with wall-clock timestamps, by default False
    regenerate_plots_only : bool, optional
        If True, skip all processing and regenerate PDF from saved diagnostic data.
        Requires a prior run with save_plots=True to have created the diagnostic file.
        This is nearly instant compared to full reprocessing, by default False
    **kwargs
        Additional parameters passed to internal run function (see full docs)

    Returns
    -------
    str
        Output directory path

    Raises
    ------
    RuntimeError
        If correction fails

    Notes
    -----
    This script handles BOTH z-attenuation and photobleaching in a single pass.
    The time_model parameter controls photobleaching correction:
    - "auto": Auto-select exponential or moving average based on fit quality
    - "exp": Force exponential decay model
    - "ma": Force moving average smoothing
    - "none": Skip photobleaching correction

    Diagnostic outputs:
    - QC_Diagnostics/Normalization_QC.pdf: Plots showing fits and quality
    - QC_Diagnostics/z_time_gains.csv: Per-slice gain factors
    - QC_Diagnostics/time_model_params.csv: Time fit parameters
    - QC_Diagnostics/z_fit_params.csv: Z fit parameters

    Examples
    --------
    >>> # Standard usage with auto time model selection
    >>> run_z_attenuation_correction(
    ...     input_dir="BlackRefSubtracted/",
    ...     output_dir="AttenuationCorrected/",
    ...     use_gpu=True,
    ...     z_model="exp",
    ...     time_model="auto"
    ... )
    >>>
    >>> # Force exponential photobleach correction
    >>> run_z_attenuation_correction(
    ...     input_dir="data/",
    ...     output_dir="corrected/",
    ...     time_model="exp",
    ...     max_gain=10.0
    ... )
    """
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    if not input_dir.is_absolute() or not output_dir.is_absolute():
        raise ValueError(
            f"run_z_attenuation_correction received relative paths "
            f"(input_dir={input_dir!r}, output_dir={output_dir!r}). "
            f"Callers must pass absolute paths (resolve against project_root before dispatch)."
        )
    # Normalize (symlinks, Windows 8.3 short names) so downstream path joins
    # are consistent regardless of how the caller formatted the path.
    input_dir = input_dir.resolve()
    output_dir = output_dir.resolve()

    # EARLY EXIT: Check skip-if-exists before log_step, mkdir, or any other setup work.
    # Mirrors the skip-first pattern in raw_extraction and denoise so re-runs with existing
    # outputs don't spam logs or create directories unnecessarily.
    qc_dir = output_dir / "QC_Diagnostics"
    if skip_if_exists and not regenerate_plots_only:
        # Compute effective output names respecting any kwargs overrides so the skip check
        # matches the actual files that would have been written on a previous run.
        effective_suffix = str(kwargs.get("suffix", ""))
        effective_plots_pdf = Path(str(kwargs.get("plots_pdf_name", str(qc_dir / "Normalization_QC.pdf"))))
        input_files = sorted(input_dir.glob(pattern))
        if input_files:
            outputs = [output_dir / f"{p.stem}{effective_suffix}{p.suffix}" for p in input_files]
            all_outputs_exist = all(o.exists() for o in outputs) and first_incomplete_tiff(outputs) is None
            if all_outputs_exist:
                # Also check if plots exist when save_plots is requested
                plots_exist = not save_plots or effective_plots_pdf.exists()
                if plots_exist:
                    logger.info(f"[SKIP] All {len(input_files)} output files already exist (skip_if_exists=True)")
                    return str(output_dir)

    log_step("Starting z-attenuation correction", debug_mode)

    # Create QC_Diagnostics subfolder for diagnostic outputs (post-skip).
    qc_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Z-attenuation correction: {input_dir} -> {output_dir}")
    logger.info(f"Diagnostics will be saved to: {qc_dir}")
    logger.info(f"Z-model: {z_model}, Time-model: {time_model}, GPU: {use_gpu}, Workers: {workers}")
    if channels_to_process:
        logger.info(f"Channel filtering enabled: {channels_to_process}")
    else:
        logger.info("Processing all channels (no filter)")

    log_step(
        f"Configuration: z_model={z_model}, time_model={time_model}, use_gpu={use_gpu}, workers={workers}", debug_mode
    )

    # Prepare parameters for the internal run function
    # Route diagnostic outputs to QC_Diagnostics/
    log_step("Preparing parameters for z-normalization", debug_mode)
    # dict[str, Any]: splatted into _run_z_normalization's ~40 parameters,
    # and a joined value union matches none of them.
    params: dict[str, Any] = {
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "pattern": pattern,
        "use_gpu": use_gpu,
        "apply_gain": apply_gain,
        "z_model": z_model,
        "z_fit_auto": z_fit_auto,
        "z_boost_min_auto": z_boost_min_auto,
        "time_model": time_model,
        "time_window": time_window,
        "time_edge_trim": time_edge_trim,
        "time_auto_exp_margin": time_auto_exp_margin,
        "max_gain": max_gain,
        "boost_only_z": boost_only_z,
        "boost_only_t": boost_only_t,
        "target_percentile": target_percentile,
        "time_fit_auto": time_fit_auto,
        "nuclei_zrange_auto": nuclei_zrange_auto,
        "nuclei_hi_frac": nuclei_hi_frac,
        "nuclei_z_lo": nuclei_z_lo,
        "nuclei_z_hi": nuclei_z_hi,
        # ALWAYS route through resolution. EVERY orchestrator path reaches
        # z-attenuation through this function WITHOUT passing dataset_modality,
        # so a hardcoded "epifluorescence" default silently disabled the lattice
        # oblique-axis correction and its XZ/YZ MIP QC page for the GUI and CLI
        # alike. An explicit argument overrides the project param but is still
        # resolved: ``or``-ing it in would pass a literal "auto" (or a typo)
        # straight to consumers that only test == "lattice_lightsheet", which is
        # the same silent epifluorescence fallback by another route.
        "dataset_modality": _resolved_modality(
            {**(params_dict or {}), "dataset_modality": dataset_modality} if dataset_modality else (params_dict or {})
        ),
        "lattice_n_t_bins": lattice_n_t_bins,
        "workers": workers,
        "z_chunk": z_chunk,
        "prepass_fast": prepass_fast,
        "xy_stride": xy_stride,
        "skip_if_exists": skip_if_exists,
        "overwrite": not skip_if_exists,
        "channels_to_process": channels_to_process,
        "params_dict": params_dict,
        # Diagnostic outputs -> QC_Diagnostics/
        "save_plots": save_plots,
        "plots_pdf_name": str(qc_dir / "Normalization_QC.pdf"),
        "save_fits": save_fits,
        "time_params_csv": str(qc_dir / "time_model_params.csv"),
        "time_series_csv": str(qc_dir / "time_model_series.csv"),
        "save_z_fits": save_z_fits,
        "z_fits_csv": str(qc_dir / "z_fit_params.csv"),
        "csv_name": str(qc_dir / "z_time_gains.csv"),
        "regenerate_plots_only": regenerate_plots_only,
        "diag_data_file": str(qc_dir / "z_attenuation_diag.npz"),
        "gpu_devices": gpu_devices,
        "slots_per_gpu": slots_per_gpu,
        "vram_per_slot_gb": vram_per_slot_gb,
    }

    # Merge in any additional kwargs
    params.update(kwargs)

    log_step(f"Parameter summary: {len(params)} parameters prepared", debug_mode)

    # Call the internal run function
    try:
        logger.info("Running z-attenuation correction...")
        log_step("Executing z-normalization function", debug_mode)

        with PerformanceTimer("Z-attenuation correction execution", debug_mode):
            _run_z_normalization(**params)

        logger.info("[OK] Z-attenuation correction complete")
        logger.info(f"  Corrected files: {output_dir}")
        logger.info(f"  Diagnostics: {qc_dir}")
        log_step("Z-attenuation correction completed successfully", debug_mode)
        return str(output_dir)

    except Exception as e:
        logger.error(f"Z-attenuation correction failed: {e}")
        raise RuntimeError(f"Z-attenuation correction failed: {e}") from e


def detect_scene_subfolders(parent_dir: Path, base_name: str) -> list[str]:
    """Detect scene subfolders matching base_name_S* pattern.

    Parameters
    ----------
    parent_dir : Path
        Parent directory to search for scene subfolders
    base_name : str
        Base filename without scene suffix (e.g., "3500006256_19_raw_converted")

    Returns
    -------
    List[str]
        List of subfolder names (e.g., ['filename_S0', 'filename_S1'])
        or empty list if none found.
    """
    pattern = f"{base_name}_S*"
    scene_dirs = sorted([d.name for d in parent_dir.glob(pattern) if d.is_dir()])
    return scene_dirs


def _extract_scene_number(subfolder_name: str) -> int | None:
    """Extract scene number from subfolder name like 'filename_S0' -> 0."""
    match = re.search(r"_[Ss](\d+)$", subfolder_name)
    return int(match.group(1)) if match else None


class ThreadSafeCallbacks:
    """Thread-safe wrapper for progress and output callbacks.

    Ensures atomic updates when multiple threads call callbacks simultaneously.
    """

    def __init__(self, progress_callback: Callable | None = None, output_callback: Callable | None = None):
        """Initialize thread-safe callback wrappers.

        Parameters
        ----------
        progress_callback : callable, optional
            Progress callback function: callback(current, total, filename)
        output_callback : callable, optional
            Output callback function: callback(message)
        """
        self.progress_callback = progress_callback
        self.output_callback = output_callback
        self.progress_lock = threading.Lock()
        self.output_lock = threading.Lock()

    def report_progress(self, current: int, total: int, filename: str):
        """Thread-safe progress reporting."""
        if self.progress_callback:
            with self.progress_lock:
                self.progress_callback(current, total, filename)

    def report_output(self, message: str):
        """Thread-safe output reporting."""
        if self.output_callback:
            with self.output_lock:
                self.output_callback(message)


def z_atten_batch_from_csv(
    dataset_paths,
    output_base_dir: Path,
    params: dict[str, Any],
    progress_callback=None,
    output_callback=None,
    scene_workers: int = 1,
):
    """Batch z-attenuation correction for multiple datasets from CSV.

    For each source file in the CSV, this function looks for the corresponding
    preprocessed directory and runs z-attenuation correction.

    Parameters
    ----------
    dataset_paths : pd.DataFrame
        DataFrame with 'path' and 'valid' columns (from parse_csv_file_paths)
    output_base_dir : Path
        Base output directory (e.g., project/AttenuationCorrected/)
        Each file will use input from prior preprocessing step
        and create output: output_base_dir/filename/
    params : Dict[str, Any]
        Z-attenuation parameters
    progress_callback : callable, optional
        Callback for progress updates: callback(current, total, filename)
    output_callback : callable, optional
        Callback for log messages: callback(message)
    scene_workers : int, optional
        Number of parallel workers for processing scene subfolders, by default 1.
        Set to >1 to process multiple scene subfolders in parallel.
        Total threads = scene_workers x workers (from params).
        Recommended: For 4 subfolders with GPU, use scene_workers=2, workers=2.

    Returns
    -------
    BatchProcessingLogger
        Logger object with processing records and summary

    Notes
    -----
    Performance considerations:
    - scene_workers controls parallelism at the subfolder level
    - Each subfolder runs z-normalization with its own 'workers' parameter
    - Total concurrent threads = scene_workers x workers
    - GPU memory limits may require lower scene_workers
    - Optimal configurations:
        * Small batches (2-4 subfolders): scene_workers=2, workers=2
        * Many subfolders (>4): scene_workers=4, workers=1
        * CPU-only: scene_workers=min(subfolders, CPU cores)
    """
    from bfs2.utils import BatchProcessingLogger

    def sanitize_dirname(filepath: str) -> str:
        """Local copy of sanitize_output_dirname helper."""
        path_obj = Path(filepath)
        filename = path_obj.name
        while "." in filename:
            filename, _ = filename.rsplit(".", 1)
        return re.sub(r'[<>:"/\\|?*]', "_", filename)

    # Initialize batch logger with thread-safe lock
    logger_obj = BatchProcessingLogger(log_dir=str(output_base_dir.parent / "logs"))
    logger_lock = threading.Lock()

    # Wrap callbacks in thread-safe wrappers
    safe_callbacks = ThreadSafeCallbacks(progress_callback, output_callback)

    # Filter to valid and selected paths only
    if "selected" in dataset_paths.columns:
        valid_paths = dataset_paths[(dataset_paths["valid"]) & (dataset_paths["selected"])]
    else:
        # Fallback to old behavior if 'selected' column doesn't exist
        valid_paths = dataset_paths[dataset_paths["valid"]]
    total_files = len(valid_paths)

    safe_callbacks.report_output(f"[Batch Z-Atten] Starting batch z-attenuation correction of {total_files} files")
    if scene_workers > 1:
        safe_callbacks.report_output(f"  Parallel scene processing enabled: {scene_workers} workers")

    # Determine input directory based on prior preprocessing
    # Check if black reference / fixed offset correction was enabled
    br_enabled = params.get("blackref_enabled", "False")
    br_enabled = str(br_enabled).lower() in ("true", "1", "yes")

    if br_enabled:
        # Check correction mode to determine folder name
        blackref_mode = params.get("blackref_mode", "image")
        if blackref_mode == "offset":
            input_folder = "FixedOffsetCorrected"
        else:  # image mode
            input_folder = "BROffsetCorrected"
        input_base = output_base_dir.parent / input_folder
    else:
        # No correction - use raw
        input_base = output_base_dir.parent / "Raw"

    # Parse channel selection
    zatt_channels_str = params.get("zatt_channels", "")
    channels_to_process = [c.strip() for c in zatt_channels_str.split(",") if c.strip()] if zatt_channels_str else None

    if channels_to_process:
        safe_callbacks.report_output(f"  Processing selected channels: {channels_to_process}")
    else:
        safe_callbacks.report_output("  Processing all channels (no filter)")

    def process_scene_subfolder(scene_subfolder: str) -> tuple[str, str]:
        """Process a single scene subfolder. Returns (scene_subfolder, output_dir)."""
        scene_input_dir = input_base / scene_subfolder
        scene_output_dir = output_base_dir / scene_subfolder
        scene_output_dir.mkdir(parents=True, exist_ok=True)

        if not scene_input_dir.exists():
            raise FileNotFoundError(f"Input directory not found: {scene_input_dir}")

        safe_callbacks.report_output(f"  Processing scene: {scene_subfolder}")
        safe_callbacks.report_output(f"    Input: {scene_input_dir}")
        safe_callbacks.report_output(f"    Output: {scene_output_dir}")

        # Run z-attenuation correction for this scene
        run_z_attenuation_correction(
            input_dir=str(scene_input_dir),
            output_dir=str(scene_output_dir),
            pattern="*_T*.tif",  # Standard timepoint pattern generated by extraction
            use_gpu=params.get("zatt_use_gpu", True),
            apply_gain=params.get("zatt_apply_gain", True),
            z_model=params.get("zatt_z_model", "exp"),
            z_fit_auto=params.get("zatt_z_fit_auto", "max_hi"),
            z_boost_min_auto=params.get("zatt_z_boost_min_auto", "fit_start"),
            time_model=params.get("zatt_time_model", "auto"),
            time_window=int(params.get("zatt_time_window", 7)),
            time_edge_trim=int(params.get("zatt_time_edge_trim", 3)),
            time_auto_exp_margin=float(params.get("zatt_time_auto_exp_margin", 0.98)),
            max_gain=float(params.get("zatt_max_gain", 10.0)),
            boost_only_z=params.get("zatt_boost_only_z", True),
            boost_only_t=params.get("zatt_boost_only_t", "auto"),
            target_percentile=float(params.get("zatt_target_percentile", 60.0)),
            # Scenes run in an outer pool of ``scene_workers``; split the cpu_workers
            # budget across it so total live threads stay ~= cpu_workers.
            workers=plan_inner_workers(scene_workers, int(params.get("cpu_workers", 8))),
            z_chunk=int(params.get("zatt_z_chunk", 32)),
            prepass_fast=params.get("zatt_prepass_fast", True),
            xy_stride=int(params.get("zatt_xy_stride", 16)),
            save_plots=params.get("zatt_save_plots", True),
            save_fits=params.get("zatt_save_fits", True),
            save_z_fits=params.get("zatt_save_z_fits", True),
            time_fit_auto=str(params.get("zatt_time_fit_auto", "max")),
            nuclei_zrange_auto=_parse_bool_param(params.get("zatt_nuclei_zrange_auto"), True),
            nuclei_hi_frac=float(params.get("zatt_nuclei_hi_frac", 0.5)),
            nuclei_z_lo=_parse_optional_int(params.get("zatt_nuclei_z_lo")),
            nuclei_z_hi=_parse_optional_int(params.get("zatt_nuclei_z_hi")),
            dataset_modality=_resolved_modality(params),
            lattice_n_t_bins=int(params.get("zatt_lattice_n_t_bins", 64)),
            channels_to_process=channels_to_process,
            params_dict=params,
        )
        return scene_subfolder, str(scene_output_dir)

    # Process each file
    for idx, row in enumerate(valid_paths.itertuples(), start=1):
        filepath = row.path

        safe_callbacks.report_progress(idx, total_files, filepath)
        safe_callbacks.report_output(f"\n[{idx}/{total_files}] Processing: {Path(filepath).name}")

        try:
            # Generate directory names
            file_dirname = sanitize_dirname(filepath)

            # Detect scene subfolders (e.g., filename_S0, filename_S1)
            scene_subfolders = detect_scene_subfolders(input_base, file_dirname)

            # Filter to only the scene specified in this row (if row.scene exists)
            row_scene = getattr(row, "scene", None)
            if row_scene is not None and scene_subfolders:
                try:
                    # Handle both numeric and string scene values, and NaN
                    if not (isinstance(row_scene, float) and np.isnan(row_scene)):
                        scene_num = int(row_scene)
                        filtered = [sf for sf in scene_subfolders if _extract_scene_number(sf) == scene_num]
                        if filtered:
                            scene_subfolders = filtered
                            safe_callbacks.report_output(f"  Filtering to scene {scene_num}: {scene_subfolders}")
                except (ValueError, TypeError):
                    pass  # Fall back to processing all scenes if scene value is invalid

            if scene_subfolders:
                # Process each scene independently
                safe_callbacks.report_output(
                    f"  Detected {len(scene_subfolders)} scene subfolder(s): {scene_subfolders}"
                )

                output_dirs = []

                # Choose sequential or parallel processing based on scene_workers
                if scene_workers <= 1:
                    # Sequential processing
                    for scene_subfolder in scene_subfolders:
                        _, output_dir = process_scene_subfolder(scene_subfolder)
                        output_dirs.append(output_dir)
                else:
                    # Parallel processing with ThreadPoolExecutor
                    with ThreadPoolExecutor(max_workers=scene_workers) as executor:
                        futures = {executor.submit(process_scene_subfolder, sf): sf for sf in scene_subfolders}
                        for future in as_completed(futures):
                            scene_name = futures[future]
                            try:
                                _, output_dir = future.result()
                                output_dirs.append(output_dir)
                            except Exception as e:
                                safe_callbacks.report_output(f"  [X] Error processing scene {scene_name}: {e}")
                                raise

                # Thread-safe logger update
                with logger_lock:
                    logger_obj.add_record(
                        filepath=filepath, status="success", step="z_attenuation", output_dir=", ".join(output_dirs)
                    )
                safe_callbacks.report_output("  [OK] Success: Z-attenuation correction complete for all scenes")

            else:
                # Fallback: no scene subfolders detected (backward compatibility)
                safe_callbacks.report_output("  No scene subfolders detected, using direct path")

                # Input: prior preprocessing output
                input_dir = input_base / file_dirname

                # Output: AttenuationCorrected/filename/
                atten_output_dir = output_base_dir / file_dirname
                atten_output_dir.mkdir(parents=True, exist_ok=True)

                if not input_dir.exists():
                    raise FileNotFoundError(f"Input directory not found: {input_dir}")

                safe_callbacks.report_output(f"  Input: {input_dir}")
                safe_callbacks.report_output(f"  Output: {atten_output_dir}")

                # Run z-attenuation correction
                run_z_attenuation_correction(
                    input_dir=str(input_dir),
                    output_dir=str(atten_output_dir),
                    pattern="*_T*.tif",  # Standard timepoint pattern generated by extraction
                    use_gpu=params.get("zatt_use_gpu", True),
                    apply_gain=params.get("zatt_apply_gain", True),
                    z_model=params.get("zatt_z_model", "exp"),
                    z_fit_auto=params.get("zatt_z_fit_auto", "max_hi"),
                    z_boost_min_auto=params.get("zatt_z_boost_min_auto", "fit_start"),
                    time_model=params.get("zatt_time_model", "auto"),
                    time_window=int(params.get("zatt_time_window", 7)),
                    time_edge_trim=int(params.get("zatt_time_edge_trim", 3)),
                    time_auto_exp_margin=float(params.get("zatt_time_auto_exp_margin", 0.98)),
                    max_gain=float(params.get("zatt_max_gain", 10.0)),
                    boost_only_z=params.get("zatt_boost_only_z", True),
                    boost_only_t=params.get("zatt_boost_only_t", "auto"),
                    target_percentile=float(params.get("zatt_target_percentile", 60.0)),
                    workers=int(params.get("cpu_workers", 8)),
                    z_chunk=int(params.get("zatt_z_chunk", 32)),
                    prepass_fast=params.get("zatt_prepass_fast", True),
                    xy_stride=int(params.get("zatt_xy_stride", 16)),
                    save_plots=params.get("zatt_save_plots", True),
                    save_fits=params.get("zatt_save_fits", True),
                    save_z_fits=params.get("zatt_save_z_fits", True),
                    time_fit_auto=str(params.get("zatt_time_fit_auto", "max")),
                    nuclei_zrange_auto=_parse_bool_param(params.get("zatt_nuclei_zrange_auto"), True),
                    nuclei_hi_frac=float(params.get("zatt_nuclei_hi_frac", 0.5)),
                    nuclei_z_lo=_parse_optional_int(params.get("zatt_nuclei_z_lo")),
                    nuclei_z_hi=_parse_optional_int(params.get("zatt_nuclei_z_hi")),
                    dataset_modality=_resolved_modality(params),
                    lattice_n_t_bins=int(params.get("zatt_lattice_n_t_bins", 64)),
                    channels_to_process=channels_to_process,
                    params_dict=params,
                )

                # Thread-safe logger update
                with logger_lock:
                    logger_obj.add_record(
                        filepath=filepath, status="success", step="z_attenuation", output_dir=str(atten_output_dir)
                    )
                safe_callbacks.report_output("  [OK] Success: Z-attenuation correction complete")

        except Exception as e:
            # Thread-safe logger update
            with logger_lock:
                logger_obj.add_record(filepath=filepath, status="failed", step="z_attenuation", error_message=str(e))
            safe_callbacks.report_output(f"  [X] Error: {e}")

    # Save batch processing log
    logger_obj.save_to_csv()

    safe_callbacks.report_output(f"\n{logger_obj.get_summary()}")

    return logger_obj
