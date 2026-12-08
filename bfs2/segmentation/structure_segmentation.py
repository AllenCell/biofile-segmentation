"""Batched structure segmentation (Nellie / MegaSeg / SubCellSeg) for BFS2.

Runs structure segmentation for one or more **real FL channels** over all
timepoints in a scene, writing masks that follow the BFS segmentation
convention — ``segmented/<preprocessing folder>_<method>/<scene>/``, named
``<scene>_C<flch>_T<tp>_<method>_masks.tif`` (see :func:`structure_output_dir`).

MegaSeg and SubCellSeg inference use a multi-GPU predictor pool with round-robin device
scheduling (the same pattern as label-free and Cellpose), so it scales across
all selected GPUs instead of pinning to one device.
"""

from __future__ import annotations

import contextlib
import logging
import math
import multiprocessing as mp
import os
import re
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

from bfs2.utils.channel_naming import parse_channel_index

logger = logging.getLogger(__name__)


def structure_mask_filename(input_stem: str, method: str) -> str:
    """Build a structure-mask filename following the BFS segmentation convention.

    The real FL input channel (and timepoint) are already encoded in
    ``input_stem`` (e.g. ``Scene01_C2_T0001``); we only append the method
    suffix::

        Scene01_C2_T0001  ->  Scene01_C2_T0001_megaseg_masks.tif
    """
    return f"{input_stem}_{method}_masks.tif"


# Engine -> the mask kinds it writes, each to segmented/<input folder>_<kind>/.
STRUCTURE_OUTPUTS = {
    "megaseg": ("megaseg",),
    "subcellseg": ("subcellseg",),
    "nellie": ("nellie_organelle", "nellie_branch"),
}
# Engines that run a DynUNet and write one binary semantic mask per timepoint.
SEMANTIC_ENGINES = ("megaseg", "subcellseg")
# Nellie organelles under this survive its own min radius (applied before its final smoothing): on Tom20
# 10-13% of objects, ~0.1% of the volume. Same as the tracking floor, so tracked objects = saved objects.
DEFAULT_NELLIE_MIN_VOLUME_UM3 = 0.1
# Volume floor (<engine>_min_volume_um3) per semantic engine. MegaSeg objects under 0.1 um3 are 1-25 voxel
# specks: on Tom20 23-54% of objects, <0.25% of the volume. SubCellSeg keeps everything by default, so its
# masks equal `subcellseg predict` (small real objects such as nuclear pores are a few voxels).
DEFAULT_MIN_VOLUME_UM3 = {"megaseg": 0.1, "subcellseg": 0.0}
# Nellie's feature tables, written as <series>_nellie_features_<level>.csv in the organelle folder.
NELLIE_FEATURE_LEVELS = ("organelles", "branches", "image")


def structure_output_dir(structure_input_dir: Path, method: str) -> Path:
    """Output folder for structure masks made from ``structure_input_dir``.

    Follows the segmentation convention ``segmented/{preproc}_{method}/{scene}``,
    where ``{preproc}`` is the preprocessing folder the structure channel was read
    from, so the folder name says which input and which engine made the masks::

        <root>/preprocessed/BROffsetCorrected_Denoised_Crop/S0
            -> <root>/segmented/BROffsetCorrected_Denoised_Crop_megaseg/S0
        <root>/preprocessed/Raw   (no scene folders)
            -> <root>/segmented/Raw_nellie
    """
    structure_input_dir = Path(structure_input_dir)
    parts = structure_input_dir.parts
    if "preprocessed" not in parts:
        raise ValueError(
            f"Structure input {structure_input_dir} is not under a 'preprocessed' folder; "
            "cannot derive segmented/<preprocessing folder>_<method>/ for the masks."
        )
    i = len(parts) - 1 - parts[::-1].index("preprocessed")
    if i + 1 >= len(parts):
        raise ValueError(f"Structure input {structure_input_dir} names no preprocessing folder under 'preprocessed'.")
    root = Path(*parts[:i])
    out = root / "segmented" / f"{parts[i + 1]}_{method.strip().lower()}"
    return out.joinpath(*parts[i + 2 :])


def structure_tracked_dir(mask_dir: Path, channel: int) -> Path:
    """Tracking output folder for one channel of a structure mask folder, as nuclei tracking lays it out.

    ``<root>/segmented/<masks>/<scene>`` -> ``<root>/tracked/<masks>_tracked/<scene>_C<ch>``
    (``<masks>_tracked/C<ch>`` without scene folders). The channel is always in the
    name: one structure folder holds a mask per segmented channel.
    """
    mask_dir = Path(mask_dir)
    parts = mask_dir.parts
    if "segmented" not in parts:
        raise ValueError(f"Structure masks {mask_dir} are not under a 'segmented' folder.")
    i = len(parts) - 1 - parts[::-1].index("segmented")
    if i + 1 >= len(parts):
        raise ValueError(f"Structure masks {mask_dir} name no mask folder under 'segmented'.")
    root = Path(*parts[:i])
    scene = parts[i + 2] if i + 2 < len(parts) else None
    leaf = f"{scene}_C{channel}" if scene else f"C{channel}"
    return root / "tracked" / f"{parts[i + 1]}_tracked" / leaf


def is_structure_tracked_path(path: Path) -> bool:
    """True for anything under a structure tracking folder (``tracked/<...>_<kind>_tracked/``).

    Structure lookup tables share ``(scene_id, timepoint, object_id)`` with the nuclei
    ones, so readers that scan ``tracked/`` for nuclei tracks must skip these.
    """
    kinds = {kind for kinds in STRUCTURE_OUTPUTS.values() for kind in kinds}
    return any(part.endswith(f"_{kind}_tracked") for part in Path(path).parts for kind in kinds)


def structure_output_dirs(structure_input_dir: Path, method: str) -> dict[str, Path]:
    """Every output folder ``method`` writes for this input: {kind: folder}.

    MegaSeg and SubCellSeg write one (``..._megaseg``, ``..._subcellseg``); Nellie writes its organelle instance
    labels and branch skeleton labels to ``..._nellie_organelle`` and
    ``..._nellie_branch``.
    """
    method = method.strip().lower()
    if method not in STRUCTURE_OUTPUTS:
        raise ValueError(
            f"Unknown structure segmentation method: {method!r} (expected one of {list(STRUCTURE_OUTPUTS)})"
        )
    return {kind: structure_output_dir(structure_input_dir, kind) for kind in STRUCTURE_OUTPUTS[method]}


def _resolve_torch_device(device: str | int) -> str:
    """Map BFS device strings ('auto'/'gpu'/'cuda'/'cpu'/int) to a torch device string.

    Torch is imported lazily and falls back to ``"cpu"`` when unavailable, so this
    helper (and the modules importing it) stay usable in torch-free environments.
    """
    if isinstance(device, int):
        try:
            import torch

            return f"cuda:{device}" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"
    dev = (device or "auto").strip().lower()
    if dev == "cpu":
        return "cpu"
    if dev in ("auto", "gpu", "cuda"):
        try:
            import torch

            return "cuda:0" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"
    # Already a concrete spec like "cuda:1".
    return device


def _channel_files(structure_dir: Path, channel: int) -> list[Path]:
    """All TIFFs in ``structure_dir`` whose channel marker equals ``channel``."""
    out = []
    for f in sorted(structure_dir.glob("*.tif")) + sorted(structure_dir.glob("*.tiff")):
        if parse_channel_index(f.name) == channel:
            out.append(f)
    return out


def structure_masks_missing(structure_input_dir: Path, method: str, channels: Sequence[int]) -> int:
    """How many of the masks :func:`run_structure_segmentation_batch` writes for a scene are not on disk.

    One mask per input file of each channel and per kind the engine writes (``STRUCTURE_OUTPUTS``).
    Structure segmentation has no skip check of its own and runs after the Cellpose files of a
    segmentation run; this is what tells a run with every Cellpose file skipped that it still has
    structure masks to make.
    """
    structure_input_dir = Path(structure_input_dir)
    output_dirs = structure_output_dirs(structure_input_dir, method)
    return sum(
        not (folder / structure_mask_filename(source.stem, kind)).exists()
        for channel in channels
        for source in _channel_files(structure_input_dir, channel)
        for kind, folder in output_dirs.items()
    )


def objects_to_drop(labels: np.ndarray, min_voxels: int = 0, inside: np.ndarray | None = None) -> np.ndarray:
    """Per label id, whether a structure object goes: fewer than ``min_voxels`` voxels, or touching no ``inside`` voxel.

    ``inside`` is the compartment (nuclei or cell) foreground: an object with no voxel in it lies outside every
    compartment object and is treated as debris. Label 0 is never dropped.
    """
    counts = np.bincount(labels.ravel())
    drop = counts < min_voxels if min_voxels > 1 else np.zeros(counts.size, bool)
    if inside is not None:
        touching = np.zeros(counts.size, bool)
        touching[np.unique(labels[inside])] = True
        drop |= ~touching
    drop[0] = False
    return drop


def drop_objects(mask: np.ndarray, min_voxels: int = 0, inside: np.ndarray | None = None) -> np.ndarray:
    """``mask`` without its connected objects (face connectivity) that :func:`objects_to_drop` rejects."""
    from scipy import ndimage as ndi

    labels, _ = ndi.label(mask > 0)
    return np.where(objects_to_drop(labels, min_voxels, inside)[labels], 0, mask).astype(mask.dtype, copy=False)


DEBRIS_FILTER_CHOICES = ("none", "nuclei", "cell")
# Structure objects touching no cell are debris (Tom20: ~8% of Nellie organelles, 3.5% of the volume).
DEFAULT_DEBRIS_FILTER = "cell"
_TP_TOKEN = re.compile(r"_T(\d+)")


def _compartment_channel(params: dict, compartment: str, label_free: bool) -> int | None:
    keys = {
        ("nuclei", True): "lf_nuclei_channel_index",
        ("cell", True): "lf_cell_channel_index",
        ("nuclei", False): "nuclei_channel_index",
        ("cell", False): "cyto_channel_index",
    }
    try:
        return int(float(params.get(keys[(compartment, label_free)]) or ""))
    except (TypeError, ValueError):
        return None


class CompartmentForeground:
    """The debris filter's compartment masks for one scene: the mask path, and its foreground, per timepoint."""

    def __init__(self, scene_dir: Path, channel: int, compartment: str) -> None:
        self.scene_dir = scene_dir
        self.channel = channel
        self.compartment = compartment
        self._warned = False

    def path_for(self, structure_file: Path) -> Path | None:
        """The compartment mask of ``structure_file``'s timepoint, or ``None`` (its objects are then kept)."""
        m = _TP_TOKEN.search(Path(structure_file).stem)
        found = sorted(self.scene_dir.glob(f"*_C{self.channel}_T{int(m.group(1)):04d}_cp_masks*.tif")) if m else []
        if not found:
            if not self._warned:
                logger.warning(
                    "No %s mask for %s: its structure objects are kept unfiltered", self.compartment, structure_file
                )
                self._warned = True
            return None
        return found[0]

    def __call__(self, structure_file: Path) -> np.ndarray | None:
        path = self.path_for(structure_file)
        return None if path is None else read_foreground(path)


def read_foreground(path: Path) -> np.ndarray:
    import tifffile

    comp = np.asarray(tifffile.imread(str(path)))
    while comp.ndim > 3 and comp.shape[0] == 1:
        comp = comp[0]
    return comp > 0


def debris_compartment_loader(structure_input_dir: Path, params: dict) -> CompartmentForeground | None:
    """For ``seg_structure_debris_filter`` = nuclei / cell: that compartment's masks for the scene.

    Called with a structure input file, the result returns the boolean foreground of
    the compartment masks of the same timepoint, or ``None`` when that timepoint has
    no mask (its objects are then kept). The masks are the project's Cellpose masks
    for the scene, found as the Features page finds them: ``segmented/<folder>/<scene>/``
    holding ``*_C<ch>_*_cp_masks*.tif``, with the label-free channels for a label-free
    folder. Returns ``None`` (no filtering, with a warning) when the choice is ``none``,
    or when not exactly one folder holds those masks: never guess between runs.
    """
    choice = str(params.get("seg_structure_debris_filter", DEFAULT_DEBRIS_FILTER) or "none").strip().lower()
    if choice == "none":
        return None
    if choice not in DEBRIS_FILTER_CHOICES:
        logger.warning(
            "seg_structure_debris_filter=%r is not one of %s; no debris filter", choice, DEBRIS_FILTER_CHOICES
        )
        return None
    structure_input_dir = Path(structure_input_dir)
    in_scene = structure_input_dir.parent.parent.name == "preprocessed"
    scene = structure_input_dir.name if in_scene else None
    root = (structure_input_dir.parent if in_scene else structure_input_dir).parent.parent
    candidates: list[tuple[Path, int]] = []
    seg_root = root / "segmented"
    for folder in sorted(seg_root.iterdir()) if seg_root.is_dir() else []:
        if not folder.is_dir() or not ("_2d_stitched" in folder.name or "_3d" in folder.name):
            continue
        ch = _compartment_channel(params, choice, "labelfree" in folder.name.lower())
        scene_dir = folder / scene if scene else folder
        if ch is not None and any(scene_dir.glob(f"*_C{ch}_*_cp_masks*.tif")):
            candidates.append((scene_dir, ch))
    if len(candidates) != 1:
        reason = (
            f"no {choice} masks found"
            if not candidates
            else f"several folders hold {choice} masks: " + ", ".join(str(d) for d, _ in candidates)
        )
        logger.warning(
            "Structure debris filter (%s) skipped for %s: %s. Run Cellpose segmentation first, keep one %s "
            "segmentation for the scene, or set seg_structure_debris_filter=none.",
            choice,
            structure_input_dir.name,
            reason,
            choice,
        )
        return None
    scene_dir, ch = candidates[0]
    logger.info("Structure debris filter: dropping objects that touch no %s in %s (C%d)", choice, scene_dir, ch)
    return CompartmentForeground(scene_dir, ch, choice)


# Nellie is CPU-bound per timepoint (its organelle solidity alone is ~20 s on a 71x741x701 Tom20 frame)
# and timepoints are independent, so it runs several at once. ~6 GB of RAM per worker at that size.
NELLIE_MAX_AUTO_WORKERS = 8
# On a GPU the remaining Nellie steps queue on the device: 8 workers ran no faster than 1 (Tom20, two GPUs).
DEFAULT_NELLIE_WORKERS = "1"
NELLIE_WORKER_RAM_GB = 8.0


def nellie_worker_count(params: dict, n_work: int) -> int:
    """``seg_nellie_workers`` as a count: an integer, or ``auto`` (by CPU cores and available RAM)."""
    raw = str(params.get("seg_nellie_workers", DEFAULT_NELLIE_WORKERS) or DEFAULT_NELLIE_WORKERS).strip().lower()
    if raw != "auto":
        try:
            return max(1, min(int(float(raw)), max(1, n_work)))
        except ValueError:
            logger.warning("seg_nellie_workers=%r is not a number or 'auto'; using auto", raw)
    from bfs2.utils.memory import available_ram_bytes

    by_cpu = max(1, (os.cpu_count() or 1) // 4)
    by_ram = max(1, int(available_ram_bytes() / 2**30 // NELLIE_WORKER_RAM_GB))
    return max(1, min(NELLIE_MAX_AUTO_WORKERS, by_cpu, by_ram, n_work))


_THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS")


@contextlib.contextmanager
def _worker_threads(n_workers: int):
    """Give each spawn worker its share of the cores, restoring the environment afterwards.

    Every worker's numpy/OpenMP pools otherwise size themselves to all cores: 8 Nellie
    workers on 32 cores ran at load average 214 and slower than one worker (Tom20).
    Spawned processes read these at their first numpy import, so they are set before
    the pool starts and kept while it runs.
    """
    threads = str(max(1, (os.cpu_count() or 1) // max(1, n_workers)))
    saved = {k: os.environ.get(k) for k in _THREAD_ENV}
    os.environ.update(dict.fromkeys(_THREAD_ENV, threads))
    try:
        yield threads
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _nellie_one_timepoint(
    f: Path,
    organelle_dir: Path,
    branch_dir: Path,
    inside_path: Path | None,
    gpu_device: int | None,
    nkw: dict,
) -> dict[str, list[Path]]:
    """One Nellie timepoint in a worker process (module level, so a spawn worker can import it)."""
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if gpu_device is not None:
        try:
            import cupy

            cupy.cuda.Device(gpu_device).use()
        except Exception as e:  # noqa: BLE001 - no CuPy/GPU here: Nellie picks its own backend
            logger.debug("Nellie worker could not select GPU %s: %s", gpu_device, e)
    from bfs2.segmentation.nellie_wrapper import run_nellie_segmentation

    inside = read_foreground(inside_path) if inside_path is not None else None
    return run_nellie_segmentation(f, organelle_dir, branch_dir, inside=inside, **nkw)


def _float_param(params: dict, key: str, default: float) -> float:
    """``params[key]`` as a float; ``default`` when it is missing, blank or not a number (0 is a value)."""
    value = params.get(key)
    if value in (None, ""):
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        logger.warning("%s=%r is not a number; using %s", key, value, default)
        return default


def _min_volume_voxels(params: dict, engine: str) -> int:
    """``<engine>_min_volume_um3`` as a voxel count; 0 (keep everything) when it or the voxel size is unset."""
    default = DEFAULT_MIN_VOLUME_UM3[engine]
    try:
        floor = float(params.get(f"{engine}_min_volume_um3", default))
    except (TypeError, ValueError):
        floor = default
    if floor <= 0:
        return 0
    try:
        voxel_um3 = float(params.get("voxel_xy_um") or 0) ** 2 * float(params.get("voxel_z_um") or 0)
    except (TypeError, ValueError):
        voxel_um3 = 0.0
    if voxel_um3 <= 0:
        logger.warning(
            "%s volume floor (%s um3) skipped: voxel_xy_um / voxel_z_um are not set. Load Data fills them "
            "from the file metadata.",
            engine,
            floor,
        )
        return 0
    return math.ceil(floor / voxel_um3)


def _nellie_kwargs_from_params(params: dict) -> dict:
    """Resolve Nellie runtime kwargs from the persisted params dict."""
    from bfs2.segmentation.structure_tracking import (
        DEFAULT_MAX_GAP,
        DEFAULT_MAX_SPEED_UM_MIN,
        DEFAULT_MIN_OVERLAP_FRAC,
        DEFAULT_MIN_VOLUME_UM3,
    )

    def _f(key, default=None):
        v = params.get(key)
        if v in (None, ""):
            return default
        try:
            return float(v)
        except (TypeError, ValueError):
            return default

    def _i(key, default=None):
        v = params.get(key)
        if v in (None, ""):
            return default
        try:
            return int(float(v))
        except (TypeError, ValueError):
            return default

    def _b(key, default=False):
        return str(params.get(key, default)).strip().lower() in ("true", "1", "yes", "on")

    voxel_xy = _f("voxel_xy_um") or _f("pixel_size_xy") or _f("voxel_size_xy_um")
    voxel_z = _f("voxel_z_um") or _f("pixel_size_z") or _f("voxel_size_z_um")
    frame_min = _f("frame_interval_min")
    device = str(params.get("seg_nellie_device", "auto") or "auto").strip().lower()
    if device not in ("auto", "cpu", "gpu", "cuda"):
        device = "auto"
    return {
        "voxel_xy_um": voxel_xy,
        "time_increment_s": (frame_min * 60.0) if frame_min else None,
        "track": _b("seg_nellie_track", False),
        "track_min_volume_um3": _f("seg_nellie_track_min_volume_um3", DEFAULT_MIN_VOLUME_UM3),
        "frame_interval_min": frame_min,
        # 0 is meaningful (overlap-only linking), so fall back only when the value is missing.
        "track_max_speed_um_min": max(0.0, _f("seg_nellie_track_max_speed_um_min", DEFAULT_MAX_SPEED_UM_MIN)),
        "track_max_gap": _i("seg_nellie_track_max_gap", DEFAULT_MAX_GAP),
        "track_min_overlap_frac": min(1.0, max(0.0, _f("seg_nellie_track_min_overlap_frac", DEFAULT_MIN_OVERLAP_FRAC))),
        "extract_features": _b("seg_nellie_features", False),
        "voxel_z_um": voxel_z,
        "device": device,
        "low_memory": _b("seg_nellie_low_memory", False),
        "max_chunk_voxels": _i("seg_nellie_max_chunk_voxels", int(1e6)) or int(1e6),
        "filter_remove_edges": _b("seg_nellie_filter_remove_edges", False),
        "filter_min_radius_um": _f("seg_nellie_filter_min_radius_um", 0.25) or 0.25,
        "filter_max_radius_um": _f("seg_nellie_filter_max_radius_um", 1.75) or 1.75,
        "filter_alpha_sq": _f("seg_nellie_filter_alpha_sq", 0.5) or 0.5,
        "filter_beta_sq": _f("seg_nellie_filter_beta_sq", 0.5) or 0.5,
        "filter_frob_thresh": _f("seg_nellie_filter_frob_thresh"),
        # 0 turns Nellie's Frobenius threshold off: only a missing value takes the default.
        "filter_frob_thresh_division": max(0.0, _f("seg_nellie_filter_frob_thresh_division", 4.0)),
        "filter_max_threshold_samples": _i("seg_nellie_filter_max_threshold_samples", int(1e6)) or int(1e6),
        "label_threshold": _f("seg_nellie_label_threshold"),
        "label_otsu_thresh_intensity": _b("seg_nellie_label_otsu_thresh_intensity", False),
        "label_chunk_z": _i("seg_nellie_label_chunk_z"),
        "label_flush_interval": _i("seg_nellie_label_flush_interval", 1) or 1,
        "min_volume_um3": max(0.0, _f("seg_nellie_min_volume_um3", DEFAULT_NELLIE_MIN_VOLUME_UM3)),
        "label_min_radius_um": _f("seg_nellie_label_min_radius_um", 0.25) or 0.25,
        "label_threshold_sampling_pixels": _i("seg_nellie_label_threshold_sampling_pixels", 1_000_000) or 1_000_000,
        "label_histogram_nbins": _i("seg_nellie_label_histogram_nbins", 256) or 256,
        "network_min_radius_um": _f("seg_nellie_network_min_radius_um", 0.20) or 0.20,
        "network_max_radius_um": _f("seg_nellie_network_max_radius_um", 1.0) or 1.0,
    }


def channel_name_maps(params: dict) -> tuple[dict[int, str], dict[str, int]]:
    """Build ``{index: name}`` and ``{name_lower: index}`` from the params dict.

    Names come from ``ch<i>_name`` for the real channels (``channel_count``),
    plus any label-free virtual channels.
    """
    idx_to_name: dict[int, str] = {}
    try:
        n = int(params.get("channel_count", 0) or 0)
    except (TypeError, ValueError):
        n = 0
    for i in range(max(0, n)):
        nm = str(params.get(f"ch{i}_name", "") or "").strip()
        idx_to_name[i] = nm or f"C{i}"
    for key, default_name in (("lf_nuclei_channel_index", "LF Nuclei"), ("lf_cell_channel_index", "LF Cell")):
        v = params.get(key)
        if v not in (None, ""):
            try:
                idx_to_name.setdefault(int(v), default_name)
            except (TypeError, ValueError):
                continue
    name_to_idx = {nm.strip().lower(): i for i, nm in idx_to_name.items()}
    return idx_to_name, name_to_idx


def parse_structure_channels(params: dict) -> list[int]:
    """Parse the selected structure FL channels (multiselect) to channel indices.

    Accepts ``seg_structure_channels`` as channel **names** (the UI stores names),
    bare indices, a bracketed/quoted list, or a Python list; falls back to the
    legacy single ``seg_structure_channel_index``. Names are resolved via
    :func:`channel_name_maps`; a ``"... (C<idx>)"`` suffix (used to disambiguate
    duplicate names) is also honored.
    """
    raw = params.get("seg_structure_channels")
    # The legacy key and integer list items are indices; strings are UI names.
    by_index = raw in (None, "")
    if by_index:
        raw = params.get("seg_structure_channel_index", "")
    if isinstance(raw, (list, tuple)):
        tokens = [(str(x), by_index or isinstance(x, int)) for x in raw]
    else:
        tokens = [(t, by_index) for t in str(raw).strip().strip("[]").split(",")]

    _, name_to_idx = channel_name_maps(params)
    channels: list[int] = []
    for tok, is_index in tokens:
        tok = tok.strip().strip("'\"")
        if not tok:
            continue
        # Names first: a channel named after its wavelength ("488") is all digits.
        ch = None if is_index else name_to_idx.get(tok.lower())
        if ch is None:
            m = re.search(r"\(C(\d+)\)\s*$", tok)  # disambiguated "Name (C2)"
            if m:
                ch = int(m.group(1))
            elif re.fullmatch(r"-?\d+", tok):
                ch = int(tok)
        if ch is not None and ch not in channels:
            channels.append(ch)
    return channels


def _remove_nellie_derived(
    output_dirs: dict[str, Path],
    channel: int,
    *,
    features: bool = True,
    kinds: tuple[str, ...] = ("nellie_organelle", "nellie_branch"),
) -> None:
    """Delete ``channel``'s tracking outputs and (``features``) Nellie feature tables for ``kinds``.

    Tracking outputs live in :func:`structure_tracked_dir`; ``*_tracks.tif`` /
    ``*_track_events.csv`` beside the masks are what earlier builds wrote there.
    """
    for kind in kinds:
        folder = output_dirs[kind]
        tracked = structure_tracked_dir(folder, channel)
        if tracked.is_dir():
            for path in tracked.iterdir():
                if path.is_file():
                    path.unlink(missing_ok=True)
        patterns = ["*_tracks.tif", "*_track_events.csv"] + (["*_nellie_features_*.csv"] if features else [])
        for pattern in patterns:
            for path in folder.glob(pattern):
                if parse_channel_index(path.name) == channel:
                    path.unlink(missing_ok=True)


def run_structure_segmentation_batch(
    structure_input_dir: Path,
    method: str,
    channels: list[int],
    params: dict,
    *,
    gpu_devices: list[int] | None = None,
    slots_per_device: int = 1,
    use_gpu: bool = True,
    megaseg_model_path: str | Path = "models/megaseg",
    megaseg_pool: dict[int, Any] | None = None,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """Run structure segmentation for ``channels`` over all timepoints in a scene.

    Masks go to :func:`structure_output_dirs` — ``segmented/<input folder>_<kind>/<scene>/``
    — as ``<input_stem>_<kind>_masks.tif``. Nellie segments every timepoint on its own;
    with ``seg_nellie_track`` BFS2's :func:`~bfs2.segmentation.structure_tracking.track_structure_series`
    then links each channel's organelle and branch masks over time (stable lineage ids).
    Motility is computed from those links by the features step, not by Nellie.

    Returns a summary dict with ``processed``, ``failed``, ``mask_paths`` and ``output_dirs``.
    """
    structure_input_dir = Path(structure_input_dir)
    method = method.strip().lower()
    output_dirs = structure_output_dirs(structure_input_dir, method)
    for d in output_dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    # Enumerate (channel, file) work items.
    work: list[tuple[int, Path]] = []
    for ch in channels:
        files = _channel_files(structure_input_dir, ch)
        if not files:
            logger.warning("Structure seg: no files for channel C%s in %s", ch, structure_input_dir)
            continue
        for f in files:
            work.append((ch, f))

    if not work:
        logger.warning(
            "Structure segmentation: no input files found for channels %s in %s", channels, structure_input_dir
        )
        return {"processed": 0, "failed": 0, "mask_paths": [], "output_dirs": output_dirs}

    mask_paths: list[Path] = []
    failed = 0

    if method in SEMANTIC_ENGINES:
        from bfs2.segmentation.megaseg_prediction import (
            borrow_megaseg_model,
            close_megaseg_pool,
            return_megaseg_model,
            run_megaseg_segmentation,
        )
        from bfs2.utils.gpu_scheduler import GPUDeviceScheduler, resolve_gpu_devices

        devices = resolve_gpu_devices(gpu_devices if gpu_devices is not None else "auto", fallback=0, use_gpu=use_gpu)
        label = "MegaSeg" if method == "megaseg" else "SubCellSeg"
        if method == "megaseg":
            from bfs2.segmentation.megaseg_prediction import preload_megaseg_models

            threshold = float(params.get("megaseg_threshold", 0.5) or 0.5)
            overlap = float(params.get("megaseg_overlap", 0.25) or 0.25)
            sw_batch = int(params.get("megaseg_sw_batch_size", 1) or 1)
            roi_raw = str(params.get("megaseg_roi_size", "") or "").strip()
            roi = [int(x) for x in re.split(r"[ ,]+", roi_raw) if x] if roi_raw else None

            def _preload() -> dict[int, Any]:
                return preload_megaseg_models(
                    megaseg_model_path,
                    devices if use_gpu else None,
                    slots_per_device=slots_per_device,
                    threshold=threshold,
                    overlap=overlap,
                    sw_batch_size=sw_batch,
                    roi_size_override=roi,
                    use_amp=use_gpu,
                )
        else:
            from bfs2.segmentation.subcellseg_prediction import (
                DEFAULT_SUBCELLSEG_OVERLAP,
                DEFAULT_SUBCELLSEG_SW_BATCH_SIZE,
                DEFAULT_SUBCELLSEG_THRESHOLD,
                preload_subcellseg_models,
            )

            threshold = _float_param(params, "subcellseg_threshold", DEFAULT_SUBCELLSEG_THRESHOLD)
            overlap = _float_param(params, "subcellseg_overlap", DEFAULT_SUBCELLSEG_OVERLAP)
            sw_batch = int(_float_param(params, "subcellseg_sw_batch_size", DEFAULT_SUBCELLSEG_SW_BATCH_SIZE))
            model_path = str(params.get("subcellseg_model_path") or "").strip() or "models/subcellseg"

            def _preload() -> dict[int, Any]:
                return preload_subcellseg_models(
                    model_path,
                    devices if use_gpu else None,
                    slots_per_device=slots_per_device,
                    threshold=threshold,
                    overlap=overlap,
                    sw_batch_size=sw_batch,
                    use_amp=use_gpu,
                )

        min_voxels = _min_volume_voxels(params, method)
        inside_of = debris_compartment_loader(structure_input_dir, params)

        owns_pool = megaseg_pool is None
        pool = megaseg_pool
        try:
            if pool is None:
                pool = _preload()
            if use_gpu and pool:
                # Schedule only devices that hold a model: a GPU whose load failed is not in the
                # pool, and work sent there would wait out the borrow timeout and then fail.
                loaded = [d for d in devices if d in pool]
                if loaded and len(loaded) < len(devices):
                    logger.warning(
                        "%s: no model on GPU(s) %s; running on %s", label, sorted(set(devices) - set(loaded)), loaded
                    )
                    devices = loaded
            # A GPU on which only some model copies loaded gets that many slots, so no item waits
            # on it for a predictor that was never built. A pool passed in without a record of
            # what loaded keeps the uniform slots_per_device.
            capacity: dict[int, int] = dict(getattr(pool, "capacity", None) or {})
            scheduler = GPUDeviceScheduler(
                devices=devices,
                slots_per_device=slots_per_device,
                use_gpu=use_gpu,
                label=method,
                device_slots={d: capacity[d] for d in devices if d in capacity} or None,
            )

            def _run_one(idx_item: tuple[int, tuple[int, Path]]):
                idx, (ch, f) = idx_item
                dev = scheduler.next_device() if use_gpu else None
                with scheduler.acquire(dev):
                    predictor = borrow_megaseg_model(pool, dev)
                    if predictor is None:
                        raise RuntimeError(f"Could not borrow {label} predictor for device {dev}")
                    try:
                        res = run_megaseg_segmentation(
                            intensity_tiff_path=f,
                            output_dir=output_dirs[method],
                            model_path=megaseg_model_path,
                            threshold=threshold,
                            predictor=predictor,
                            min_volume_voxels=min_voxels,
                            inside=inside_of(f) if inside_of else None,
                            kind=method,
                        )
                    finally:
                        return_megaseg_model(pool, predictor)
                return res["structure"]

            n_workers = max(1, scheduler.total_slots) if use_gpu else 1
            if n_workers > 1 and len(work) > 1:
                with ThreadPoolExecutor(max_workers=n_workers) as ex:
                    futures = {ex.submit(_run_one, (i, item)): item for i, item in enumerate(work)}
                    done = 0
                    for fut in as_completed(futures):
                        ch, f = futures[fut]
                        try:
                            mask_paths.append(fut.result())
                        except Exception as e:
                            failed += 1
                            logger.error("%s failed for %s (C%s): %s", label, f.name, ch, e)
                        done += 1
                        if progress_callback:
                            progress_callback(done, len(work), f"{method} {done}/{len(work)}")
            else:
                for i, item in enumerate(work):
                    ch, f = item
                    try:
                        mask_paths.append(_run_one((i, item)))
                    except Exception as e:
                        failed += 1
                        logger.error("%s failed for %s (C%s): %s", label, f.name, ch, e)
                    if progress_callback:
                        progress_callback(i + 1, len(work), f"{method} {i + 1}/{len(work)}")
        finally:
            if owns_pool:
                close_megaseg_pool(pool)

    elif method == "nellie":
        from bfs2.segmentation.nellie_wrapper import run_nellie_segmentation

        nkw = _nellie_kwargs_from_params(params)
        inside_of = debris_compartment_loader(structure_input_dir, params)
        track = nkw.pop("track")
        track_kw = {
            "frame_interval_min": nkw.pop("frame_interval_min"),
            "min_volume_um3": nkw.pop("track_min_volume_um3"),
            "max_speed_um_min": nkw.pop("track_max_speed_um_min"),
            "max_gap": nkw.pop("track_max_gap"),
            "min_overlap_frac": nkw.pop("track_min_overlap_frac"),
        }
        # Tracks, track events and Nellie feature tables are derived from one run's masks.
        # Nellie numbers objects per frame, so an earlier run's files would join onto the
        # new masks with wrong ids and no warning: clear them for every channel about to run.
        for ch in dict.fromkeys(ch for ch, _ in work):
            _remove_nellie_derived(output_dirs, ch)
        written: dict[str, dict[int, list[Path]]] = {"organelle": {}, "branch": {}}

        def _collect(ch: int, res: dict[str, list[Path]]) -> None:
            mask_paths.extend(res["organelle"])
            for kind, by_ch in written.items():
                by_ch.setdefault(ch, []).extend(res[kind])

        n_workers = nellie_worker_count(params, len(work))
        if n_workers == 1:
            for i, (ch, f) in enumerate(work):
                try:
                    _collect(
                        ch,
                        run_nellie_segmentation(
                            f,
                            output_dirs["nellie_organelle"],
                            output_dirs["nellie_branch"],
                            inside=inside_of(f) if inside_of else None,
                            **nkw,
                        ),
                    )
                except Exception as e:
                    failed += 1
                    logger.warning("Nellie failed for %s (C%s): %s", f.name, ch, e)
                if progress_callback:
                    progress_callback(i + 1, len(work), f"nellie {i + 1}/{len(work)}")
        else:
            from bfs2.utils.gpu_scheduler import resolve_gpu_devices

            devices = (
                resolve_gpu_devices(gpu_devices if gpu_devices is not None else "auto", fallback=0, use_gpu=use_gpu)
                if use_gpu and nkw.get("device") != "cpu"
                else []
            )
            # spawn, as the features step: fork would copy CUDA state, and a GUI run's __main__ is Streamlit's.
            with (
                _worker_threads(n_workers) as threads,
                ProcessPoolExecutor(max_workers=n_workers, mp_context=mp.get_context("spawn")) as nellie_pool,
            ):
                logger.info(
                    "Nellie: %d timepoint(s) with %d worker process(es) x %s thread(s), GPUs %s",
                    len(work),
                    n_workers,
                    threads,
                    devices,
                )
                futures = {
                    nellie_pool.submit(
                        _nellie_one_timepoint,
                        f,
                        output_dirs["nellie_organelle"],
                        output_dirs["nellie_branch"],
                        inside_of.path_for(f) if inside_of else None,
                        devices[i % len(devices)] if devices else None,
                        nkw,
                    ): (ch, f)
                    for i, (ch, f) in enumerate(work)
                }
                for done, fut in enumerate(as_completed(futures), start=1):
                    ch, f = futures[fut]
                    try:
                        _collect(ch, fut.result())
                    except Exception as e:
                        failed += 1
                        logger.warning("Nellie failed for %s (C%s): %s", f.name, ch, e)
                    if progress_callback:
                        progress_callback(done, len(work), f"nellie {done}/{len(work)}")
        missing = [k for k in ("voxel_xy_um", "voxel_z_um") if not nkw[k]]
        if not track_kw["frame_interval_min"]:
            missing.append("frame_interval_min")
        if track and missing:
            # The tracker's thresholds are in um, um3 and um/min; without these they would
            # silently mean pixels and frames.
            logger.warning(
                "Nellie tracking skipped: %s not set in the project parameters. Load Data fills them from the "
                "file metadata; set them by hand for files that carry none, then rerun.",
                " / ".join(missing),
            )
        elif track:
            # Link the per-timepoint masks over time (two frames in memory at a time).
            from bfs2.segmentation.structure_tracking import track_structure_series

            for kind, by_ch in written.items():
                for ch, paths in by_ch.items():
                    try:
                        mask_dir = output_dirs[f"nellie_{kind}"]
                        # Features name a scene-less layout "default"; the LUT must match to join.
                        scene_id = mask_dir.name if mask_dir.parent.name != "segmented" else "default"
                        tracked = track_structure_series(
                            paths,
                            structure_tracked_dir(mask_dir, ch),
                            scene_id=scene_id,
                            voxel_xy_um=nkw["voxel_xy_um"],
                            voxel_z_um=nkw["voxel_z_um"],
                            **track_kw,
                        )
                    except Exception as e:
                        logger.warning("Tracking Nellie %s masks failed for C%s: %s", kind, ch, e)
                        # No partial tracks, and only this level's: the other may have tracked fine.
                        _remove_nellie_derived(output_dirs, ch, features=False, kinds=(f"nellie_{kind}",))
                        continue
                    if not tracked["lut"]:
                        continue
                    # Feature tables written before this run still point at the old tracks.
                    from bfs2.features.structure_features import relink_structure_tracks

                    segmented = mask_dir.parent.parent if scene_id != "default" else mask_dir.parent
                    try:
                        relink_structure_tracks(segmented.parent, f"nellie_{kind}", ch, scene_id, tracked["lut"][0])
                    except Exception as e:  # noqa: BLE001 - the tracks are good; only the relink failed
                        logger.warning(
                            "Relinking feature tables to the new Nellie %s tracks failed for C%s: %s. "
                            "Re-run features to pick them up.",
                            kind,
                            ch,
                            e,
                        )
    else:
        raise ValueError(
            f"Unknown structure segmentation method: {method!r} (expected one of {list(STRUCTURE_OUTPUTS)})"
        )

    logger.info(
        "Structure segmentation (%s) complete: %s mask(s) written, %s failed, into %s",
        method,
        len(mask_paths),
        failed,
        [str(d) for d in output_dirs.values()],
    )
    return {"processed": len(mask_paths), "failed": failed, "mask_paths": mask_paths, "output_dirs": output_dirs}
