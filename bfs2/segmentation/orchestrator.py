"""
Segmentation orchestrator for BFS 2.0 pipeline.

Coordinates segmentation execution with smart input selection and
composite image generation for multi-channel workflows.
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import re
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path, PureWindowsPath
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from bioio import BioImage

from bfs2.utils.gpu_scheduler import (
    GPUDeviceScheduler,
    autotune_gpu_slots_per_device,
    bind_gpu_device,
    format_gpu_runtime_summary,
    make_torch_device,
    resolve_gpu_devices,
    set_gpu_device,
    warmup_torch_device,
)
from bfs2.utils.tiff_writer import mask_rowsperstrip, narrow_label_dtype, needs_bigtiff, tiff_plane_count

from ..utils.debug_utils import PerformanceTimer, log_array_operation, log_step

if TYPE_CHECKING:
    from bfs2.utils.batch_logger import BatchProcessingLogger

from bfs2.config.param_resolution import plane_count_method_updates
from bfs2.config.params_io import get_param
from bfs2.types.requests import BOUNDARY_MODES, as_literal
from bfs2.utils.folder_naming import resolve_seg_input_source
from bfs2.utils.order_stats import exact_percentiles
from bfs2.utils.path_utils import safe_path_exists, win_safe_path
from bfs2.utils.timer import performance_timer
from bfs2.utils.torch_memory import ensure_expandable_segments
from bfs2.utils.trt_build_policy import SEG_BATCH_ATTR, fit_seg_batch_size
from bfs2.utils.trt_cache import shared_trt_cache_dir
from bfs2.utils.xp import free_gpu_memory

from . import band_run3d, memfix, network_progress, ooc
from .cellpose_wrapper import eval_2d_stitched, eval_3d_flows
from .channel_utils import (
    create_composite_image,
    nuclei_mask_stem,
    resolve_roi_detection_volume,
    select_segmentation_input_path,
    sibling_channel_index,
)
from .model_urls import ModelURLError, fetch_model_url, is_model_url, model_url_problem
from .percentile_stretch import compute_background_noise_floor, preprocess_flow_volume, preprocess_stitched_volume
from .postprocessing import filter_single_slice_objects, fix_plane_disconnected_fragments
from .roi_detection import detect_multi_roi_smart, detect_roi_smart, roi_time_budget

logger = logging.getLogger(__name__)


def _canonical_stretch_method(raw) -> str:
    """Map the UI's display strings onto the dispatch values.

    The radio stores "Percentile Stretch"/"Min/Max Stretch" while
    normalize_then_filter dispatches on "minmax"; anything unrecognized
    falls back to percentile (the historical behavior).
    """
    s = str(raw or "").strip().lower()
    if s in ("minmax", "min/max", "min/max stretch"):
        return "minmax"
    return "percentile"


def _stretch_extra_kwargs(params: dict, prefix: str, fallback_prefix: str | None = None) -> dict:
    """Min/max + tile-norm kwargs for one preproc prefix.

    Cell prefixes fall back to the matching nuclei value (H4 convention);
    blank or unparsable CSV cells fall back rather than raise. Auto min/max
    is computed per volume, i.e. per timepoint — the fixed bounds are the
    held-constant-across-the-timelapse alternative.
    """

    def raw(suffix):
        v = params.get(f"{prefix}{suffix}")
        if v is not None and str(v).strip() != "":
            return v
        if fallback_prefix is not None:
            v = params.get(f"{fallback_prefix}{suffix}")
            if v is not None and str(v).strip() != "":
                return v
        return None

    def fnum(suffix, default):
        v = raw(suffix)
        if v is None:
            return default
        try:
            out = float(v)
        except (TypeError, ValueError):
            return default
        # float("nan")/float("inf") parse fine but would poison the stretch
        # (a nan bound turns the whole normalized volume into NaN).
        return out if math.isfinite(out) else default

    auto_raw = raw("minmax_auto")
    return {
        "minmax_auto": True if auto_raw is None else str(auto_raw).strip().lower() in ("true", "1", "yes"),
        "minmax_min": fnum("minmax_min", 0.0),
        "minmax_max": fnum("minmax_max", 65535.0),
        "tile_norm_blocksize": fnum("tile_norm_blocksize", 0.0),
        "tile_norm_smooth3D": fnum("tile_norm_smooth3d", 0.0),
    }


def select_compartment_preproc_prefix(params: dict[str, Any], compartment: str) -> tuple[str, str]:
    """Select the segmentation method and preprocessing key prefix for a compartment.

    The UI writes per-compartment preprocessing parameters under method-specific
    prefixes (see ``_render_compartment_preprocessing`` in the segment page):

    - nuclei + ``2d_stitched`` -> ``seg_stitch_``
    - nuclei + ``3d_flows``     -> ``seg_flow_``
    - cell   + ``2d_stitched`` -> ``seg_cell_stitch_``
    - cell   + ``3d_flows``     -> ``seg_cell_flow_``

    The cyto/cell compartment's method comes from ``seg_cell_method`` (independent of
    the nuclei ``seg_method``), so the cyto path must NOT silently reuse the nuclei
    method/prefix. Reads are empty-safe via :func:`get_param` (blank value -> default).

    Parameters
    ----------
    params : dict
        Parameters dictionary.
    compartment : str
        Either ``"nuclei"`` or ``"cell"`` (``"cyto"`` is accepted as an alias of
        ``"cell"``).

    Returns
    -------
    tuple of (str, str)
        ``(method, prefix)`` where ``method`` is ``"2d_stitched"`` or ``"3d_flows"``
        and ``prefix`` is the parameter-key prefix for that compartment+method.
    """
    if compartment in ("cell", "cyto"):
        method = str(get_param(params, "seg_cell_method", "2d_stitched"))
    else:
        # seg_method is a migrate-deleted duplicate of seg_nuclei_method, so a
        # migrated CSV only carries the canonical key — read it first.
        method = str(get_param(params, "seg_nuclei_method", get_param(params, "seg_method", "2d_stitched")))

    method_suffix = "stitch" if method == "2d_stitched" else "flow"
    if compartment in ("cell", "cyto"):
        prefix = f"seg_cell_{method_suffix}_"
    else:
        prefix = f"seg_{method_suffix}_"
    return method, prefix


def single_plane_method_updates(params: dict[str, Any], input_path: str | Path | None) -> dict[str, str]:
    """The method switches a segmentation input needs: both to 2d_stitched for a single-plane TIFF.

    Read from the TIFF header, so it holds for inputs no metadata describes (a plate's
    per-site files, an API caller). See :func:`plane_count_method_updates` for the rule.
    """
    updates = plane_count_method_updates(tiff_plane_count(input_path), params)
    if updates:
        logger.info(
            "%s has one Z plane: segmenting with 2D+stitching (was %s); 3-D flows finds nothing on a single plane.",
            Path(str(input_path)).name,
            ", ".join(f"{key}={params.get(key) or 'unset'}" for key in updates),
        )
    return updates


def _union_roi(
    rois: list[tuple[int, int, int, int, int, int]],
) -> tuple[int, int, int, int, int, int] | None:
    """Return the single ROI that encloses every ROI in ``rois``.

    Each ROI is ``(z_min, z_max, y_min, y_max, x_min, x_max)``. The union takes the
    min of all lower bounds and the max of all upper bounds so a multi-colony crop
    contains all detected colonies (H5). Returns ``None`` for an empty list.
    """
    if not rois:
        return None
    z_min = min(r[0] for r in rois)
    z_max = max(r[1] for r in rois)
    y_min = min(r[2] for r in rois)
    y_max = max(r[3] for r in rois)
    x_min = min(r[4] for r in rois)
    x_max = max(r[5] for r in rois)
    return (z_min, z_max, y_min, y_max, x_min, x_max)


def roi_manual_threshold_from_params(params: dict[str, Any], roi_method: str) -> float | None:
    """The fixed ROI intensity threshold for ``seg_roi_threshold_method=manual``, else None.

    Without it "manual" had no threshold to apply and fell through to an automatic one, so choosing it
    changed nothing. Blank, non-positive or non-finite under "manual" raises instead of guessing.
    """
    if str(roi_method).strip().lower() != "manual":
        return None
    raw = str(params.get("seg_roi_manual_threshold", "") or "").strip()
    try:
        value = float(raw)
    except ValueError:
        value = 0.0
    if not math.isfinite(value) or value <= 0:
        raise ValueError(
            f"seg_roi_threshold_method=manual needs seg_roi_manual_threshold, a positive intensity in the "
            f"segmentation input's units (got {raw!r}). Voxels above it count as tissue; e.g. 50 for a "
            f"black-reference-corrected stack whose background is ~0. Or choose robust, otsu or percentile."
        )
    return value


def _resolve_optional_positive_float(
    params: dict[str, Any],
    *keys: str,
) -> tuple[float | None, str | None]:
    """Return the first positive finite float found among the provided parameter keys."""
    for key in keys:
        raw_value = params.get(key)
        if raw_value in (None, ""):
            continue
        try:
            value = float(raw_value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(value) and value > 0:
            return value, key
    return None, None


def _resolve_optional_float(params: dict[str, Any], *keys: str) -> tuple[float | None, str | None]:
    """Return the first finite float found among the provided parameter keys."""
    for key in keys:
        raw_value = params.get(key)
        if raw_value in (None, ""):
            continue
        try:
            value = float(raw_value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(value):
            return value, key
    return None, None


def _resolve_optional_int(params: dict[str, Any], *keys: str) -> tuple[int | None, str | None]:
    """Return the first integer found among the provided parameter keys."""
    for key in keys:
        raw_value = params.get(key)
        if raw_value in (None, ""):
            continue
        try:
            return int(raw_value), key
        except (TypeError, ValueError):
            continue
    return None, None


def _resolve_bool(params: dict[str, Any], *keys: str, default: bool = False) -> tuple[bool, str | None]:
    """Return the first parseable boolean among the provided parameter keys."""
    truthy = {"1", "true", "yes", "on"}
    falsy = {"0", "false", "no", "off"}
    for key in keys:
        raw_value = params.get(key)
        if raw_value in (None, ""):
            continue
        if isinstance(raw_value, bool):
            return raw_value, key
        text = str(raw_value).strip().lower()
        if text in truthy:
            return True, key
        if text in falsy:
            return False, key
    return default, None


def _resolve_choice(
    params: dict[str, Any],
    *keys: str,
    default: str,
    allowed: set[str],
) -> tuple[str, str | None]:
    """Return the first allowed string choice among the provided parameter keys."""
    for key in keys:
        raw_value = params.get(key)
        if raw_value in (None, ""):
            continue
        value = str(raw_value).strip().lower()
        if value in allowed:
            return value, key
    return default, None


def _model_or_builtin(model: str, channel_label: str) -> str:
    """Return ``model`` if non-empty, else the built-in ``"cpsam"`` fallback.

    Issue #238: an empty ``seg_model_nuc`` / ``seg_model_cyto`` means
    "use the built-in default", matching the batch wrappers
    (``run_segmentation_batch``, ``segment_batch_from_csv``) and the CSV /
    ``_default_params`` docs. Falls back to the Cellpose 4 default ``"cpsam"``.
    """
    model = str(model).strip()
    if model:
        return model
    logger.warning(f"seg_model_{channel_label} empty/whitespace; falling back to built-in cpsam")
    return "cpsam"


# Built-in Cellpose models whose backbone code lives in Meta's ``dinov3`` package.
# ``cpdino`` and ``cpdino-vitb`` both match this prefix.
_DINO_MODEL_PREFIX = "cpdino"


class ModelDependencyError(RuntimeError):
    """An explicitly selected built-in model's runtime dependency is missing.

    Raised instead of letting Cellpose silently substitute a different model
    (e.g. ``cpsam_v2`` for ``cpdino`` when ``dinov3`` is absent), which would
    mislabel the run and corrupt model comparisons. Also raised when weights
    named by URL cannot be fetched or verified: retrying per file would only
    download them again.
    """


def _assert_builtin_model_available(role: str, model_name: str, is_custom: bool) -> None:
    """Fail fast when an explicitly selected built-in ``cpdino*`` model can't load.

    When ``pretrained_model="cpdino"`` is requested but Meta's ``dinov3`` package
    (which supplies the DINO backbone code) is not importable, Cellpose logs a
    warning and silently downloads/runs ``cpsam_v2`` in its place. The run is
    then recorded as cpdino but actually executed a different model — worse than
    a crash because it produces plausible-but-wrong metrics. Raise before any
    compute or long I/O so the mismatch surfaces immediately.

    Only fires for BUILT-IN ``cpdino*`` selections (``is_custom=False``). An
    empty model resolves to ``cpsam`` upstream, so there is no "auto" path that
    lands on cpdino — reaching here with a cpdino name means it was explicitly
    selected. Custom weights paths are left to Cellpose's own file-not-found
    handling.
    """
    name = str(model_name).strip().lower()
    if is_custom or not name.startswith(_DINO_MODEL_PREFIX):
        return
    import importlib.util

    if importlib.util.find_spec("dinov3") is None:
        raise ModelDependencyError(
            f"Selected built-in {role} model '{model_name}' requires Meta's "
            f"'dinov3' package, which is not installed. Cellpose would silently "
            f"fall back to 'cpsam_v2' and mislabel the run. Install it with:\n"
            f'    pip install "https://github.com/facebookresearch/dinov3/archive/refs/heads/main.zip"\n'
            f"or select a different model (e.g. cpsam, cpsam_v2)."
        )


def _assert_loaded_model_matches(role: str, requested: str, model: Any) -> None:
    """Verify Cellpose loaded the model that was requested.

    ``CellposeModel.__init__`` resolves ``pretrained_model`` against
    ``MODEL_NAMES + get_user_models()`` and, for anything it does not recognize,
    logs a warning and loads ``cpsam_v2`` instead. The run would then be
    recorded as (say) cpdino while actually executing cpsam_v2 — plausible but
    wrong metrics. Compare what Cellpose ended up with against what was asked
    for and raise instead.

    A built-in name resolves to ``<MODEL_DIR>/<name>``, so the file *name* is
    compared; a custom weights path is kept verbatim, so the path is compared.
    Skipped when ``pretrained_model`` is not a string (test doubles).
    """
    loaded = getattr(model, "pretrained_model", None)
    if not isinstance(loaded, str) or not requested:
        return
    if Path(loaded).name == requested or os.path.abspath(loaded) == os.path.abspath(requested):
        return
    from bfs2.training.trainer import builtin_cellpose_model_names

    raise ModelDependencyError(
        f"Requested {role} model '{requested}' but Cellpose loaded '{loaded}'. "
        f"Cellpose silently substitutes its default model for names it does not "
        f"recognize, which would mislabel the run. Check the spelling of "
        f"seg_model_{'nuc' if role == 'nuclei' else 'cyto'} — valid built-ins are "
        f"{sorted(builtin_cellpose_model_names())} — or pass an absolute path to a "
        f"custom weights file."
    )


def _extract_model_name(model_path_or_type: str) -> str:
    """Extract model name for TRT engine cache key.

    '/models/cpsam_20250926_160202' → 'cpsam_20250926_160202'
    'cpsam' → 'cpsam'
    """
    if Path(model_path_or_type).exists():
        return Path(model_path_or_type).name
    return model_path_or_type


def _resolve_model_path(model_path_or_type: str) -> tuple[str, bool]:
    """Return ``(resolved_path_or_type, is_custom)``.

    - ``https://`` / ``http://`` / ``s3://`` URL → the verified local copy
      (downloaded once, see :mod:`bfs2.segmentation.model_urls`), ``is_custom=True``.
    - File path → absolute path, ``is_custom=True``.
    - Directory path (legacy CSVs from pre-fix UI) → resolve to the single
      weights file whose stem matches the folder name, or the sole file if
      the folder contains exactly one. Ambiguous folders raise ``ValueError``
      rather than silently picking a sidecar (README, config.json, …).
    - An absolute path or a relative path containing a separator that does
      not exist on disk is kept as a custom entry: classifying a stale
      user-supplied path as ``built-in`` would produce misleading
      ``built-in …`` log lines instead of surfacing the missing file.
    - Bare strings (built-in ids like ``"nuclei"`` / ``"cpsam"``, empty
      string) → returned unchanged, ``is_custom=False``.
    """
    # Empty string collapses to ``Path(".")`` which would spuriously look
    # like a custom model; treat it as a built-in sentinel instead.
    if not model_path_or_type:
        return model_path_or_type, False
    if is_model_url(model_path_or_type):
        try:
            return str(fetch_model_url(model_path_or_type)), True
        except ModelURLError as exc:
            raise ModelDependencyError(str(exc)) from None
    p = Path(model_path_or_type)
    if p.is_file():
        return str(p.resolve()), True
    if p.is_dir():
        try:
            children = [c for c in p.iterdir() if c.is_file() and not c.name.startswith(".")]
        except PermissionError:
            return str(p.resolve()), True
        if not children:
            return str(p.resolve()), True
        stem_match = [c for c in children if c.stem == p.name]
        if len(stem_match) == 1:
            return str(stem_match[0].resolve()), True
        if len(children) == 1:
            return str(children[0].resolve()), True
        raise ValueError(
            f"Custom model directory '{p}' is ambiguous: expected exactly one "
            f"weights file, or one whose stem matches '{p.name}'. "
            f"Found: {sorted(c.name for c in children)}. "
            f"Rename the weights file to '{p.name}' or remove sidecar files."
        )
    # Bare built-in id (no separator and no extension) — return unchanged.
    has_separator = os.sep in model_path_or_type or (os.altsep is not None and os.altsep in model_path_or_type)
    if not has_separator and not p.suffix:
        return model_path_or_type, False
    # A stale custom path (absolute or relative with separator) — preserve
    # so the log and ``CellposeModel`` surface "file not found" instead of
    # silently falling back to a built-in model.
    return str(p.resolve()) if p.is_absolute() else model_path_or_type, True


def _trt_cache_for(
    resolved_model: str,
    is_custom: bool,
    project_root: str | Path,
) -> Path:
    """Return the TensorRT engine-cache directory for a resolved model.

    Custom models cache next to their weights file (so bundled model
    directories stay self-contained); built-in models cache under
    ``<project_root>/.trt_cache``. Per-model derivation prevents cache
    collisions when nuclei is built-in and cell is custom (or vice versa).
    ``$BFS2_TRT_CACHE_DIR`` (set in the Docker image) replaces both, with a
    folder per custom weights file.
    """
    shared = shared_trt_cache_dir("segmentation", resolved_model if is_custom else None)
    if shared is not None:
        return shared
    if is_custom:
        return Path(resolved_model).parent / ".trt_cache"
    # Built-ins cache under the project. An empty/relative project_root would
    # make this CWD-relative, so the same model re-builds its engine (~40-60s)
    # whenever the process is launched from a different directory — and the
    # .plan files land wherever that was. Anchor to an absolute path.
    root = Path(project_root)
    if not root.is_absolute():
        root = (Path.cwd() / root).resolve()
    return root / ".trt_cache"


def _format_model_source(role: str, model_path_or_type: str) -> str:
    """Describe a model as ``built-in`` or ``custom`` with its resolved path/id."""
    resolved, is_custom = _resolve_model_path(model_path_or_type)
    kind = "custom" if is_custom else "built-in"
    return f"{kind} {role} model: {resolved}"


def _trt_in_channels(compartment: str) -> int:
    """Engine input channels for a segmentation compartment: 2 for cyto, 1 otherwise.

    Every BFS eval reaches the net through Cellpose 4.2's ``_convert_image_3d``:
    ``3d_flows`` sets ``do_3D`` and ``2d_stitched`` passes ``stitch_threshold=0.5``,
    which Cellpose also routes there, on one slice or many. That function truncates
    past 3 channels but never pads (its docstring says otherwise), so on every
    backbone the net sees the input's own channel count: 1 for a nuclei volume, 2
    for the cyto (nuclei, cyto) composite (``create_composite_image``).

    The old rule assumed cpsam always sees 3 channels and let the backbone decide.
    Each method/compartment pair it got wrong failed every batch under TensorRT
    while eager cpsam segmented the same input: 3d_flows nuclei and 2D+stitch nuclei
    ([32,1,256,256] vs [-1,3,256,256]), 3d_flows cyto ("negative dimension -1:
    [-1, 3, 256, 256]") and 2D+stitch cyto ([32,2,256,256] vs [-1,3,256,256]).
    """
    return 2 if compartment == "cyto" else 1


SPLIT_FLAG = "_seg_allow_compartment_split"


def compartment_split_policy(*, n_workers: int) -> str:
    """SPLIT_FLAG value for a dispatcher running ``n_workers`` timepoint workers.

    THE RULE LIVES HERE, and every batch dispatcher must stamp its params with
    it: run_segmentation_batch, the headless CLI loop (cli.py) and the Streamlit
    loop (pages/segment.py) each have their OWN worker pool — fixing only one
    leaves the others oversubscribing the GPUs (which is exactly what happened:
    the orchestrator was fixed first and the CLI path was unaffected).
    """
    return "true" if int(n_workers) <= 1 else "false"


def compartment_split_allowed(params: dict[str, Any]) -> bool:
    """Whether nuclei/cyto may be split across two GPUs for this timepoint.

    Internal plumbing set by ``run_segmentation_batch``: it is False whenever
    more than one timepoint worker is running, because the scheduler has already
    pinned each worker to its own device. Two layers both claiming the same GPUs
    put 4 concurrent inferences on 2 devices and degraded per-compartment
    inference from 17.2 s to 64.1 s (docs/performance-benchmark.md).

    Defaults True so direct callers (``run_segmentation_pipeline``, tests) keep
    the single-worker behaviour.
    """
    return str(params.get(SPLIT_FLAG, "true")).strip().lower() in ("true", "1", "yes")


def _maybe_compile_model(
    model: Any,
    params: dict[str, Any],
    device_id: int | None = None,
    cache_dir: Path | None = None,
    model_name: str = "cpsam",
    compartment: str = "nuclei",
) -> Any:
    """Apply TensorRT to a Cellpose model if ``seg_use_tensorrt`` is set.

    Falls back gracefully to the unmodified model if compilation fails.

    torch.compile was removed as an option: Inductor cannot lower Cellpose's
    ViT patch-embed (a dynamic weight slice) and falls back to eager, so it
    only ever added warmup cost — 129.4s vs 105.8s for plain PyTorch at
    otherwise identical settings (docs/performance-benchmark.md).
    """
    use_tensorrt = str(params.get("seg_use_tensorrt", "True")).lower() == "true"
    use_bfloat16 = str(params.get("seg_use_bfloat16", "False")).lower() == "true"
    tensorrt_exact = str(params.get("seg_tensorrt_exact", "False")).lower() == "true"
    device_type = getattr(getattr(model, "device", None), "type", None)
    in_channels = _trt_in_channels(compartment)
    batch_size = int(params.get("seg_batch_size", "64"))
    if device_type == "cuda":
        # Every load passes here, so the engine and every eval of this model use the fitted batch.
        batch_size = _fit_batch_to_device(model, batch_size, in_channels, model_name, engine=use_tensorrt)
        setattr(model, SEG_BATCH_ATTR, batch_size)

    if not use_tensorrt:
        return model
    if device_type is not None and device_type != "cuda":
        # TensorRT is on by default. A CPU run on a machine that also has a GPU would
        # otherwise build a CUDA engine for a model whose inputs stay on the CPU.
        logger.info("%s runs on %s: TensorRT needs a CUDA device; using PyTorch.", model_name, device_type)
        return model

    from bfs2.segmentation.trt_compile import compile_model_trt

    if cache_dir is None:
        # Every in-tree caller passes cache_dir (derived per model via
        # _trt_cache_for). A CWD fallback silently rebuilds engines when the
        # process starts elsewhere, so make the degrade visible.
        cache_dir = Path.cwd() / ".trt_cache"
        logger.warning(
            "No TensorRT cache dir supplied for %s — using %s. Engines will rebuild "
            "if the pipeline is next launched from a different directory.",
            model_name,
            cache_dir,
        )
    trt_cache = cache_dir
    with performance_timer("model_compilation", model=model_name, backend="tensorrt"):
        return compile_model_trt(
            model,
            cache_dir=trt_cache,
            device_id=device_id if device_id is not None else 0,
            use_bfloat16=use_bfloat16,
            batch_size=batch_size,
            model_name=model_name,
            in_channels=in_channels,
            exact=tensorrt_exact,
        )


#: How much faster a TensorRT segmentation's GPU peak grows per tile than the eager forward's (whole-run
#: monitor, batch 8 vs 32 on 48 GB cards: cpsam 187 vs 116 MB per tile, cpdino 125 vs 81).
TRT_TILE_COST_FACTOR = 1.6


def _fit_batch_to_device(
    model: Any, requested: int, in_channels: int | None, model_name: str, *, engine: bool
) -> int:  # pragma: no cover - needs a CUDA device
    """``seg_batch_size``, lowered to what ``model``'s GPU holds (:func:`fit_seg_batch_size`).

    Measures the eager forward's peak at batch 2 and 4 on zero tiles: the difference is one tile's
    cost (batch 1 to 2 undercounts it; 2 to 4 held to batch 32: cpsam 116 MB, cpdino 81 MB per
    tile). Through TensorRT the whole segmentation grows ``TRT_TILE_COST_FACTOR`` times faster
    per tile, and the engine adds its own copy of the weights, which ``engine`` reserves.
    """
    net = getattr(model, "net", None)
    if requested <= 1 or net is None:
        return requested
    import torch

    from bfs2.segmentation.trt_compile import _trt_shapes_for_backbone

    device = model.device
    bsize, auto_channels = _trt_shapes_for_backbone(getattr(model, "backbone", None))
    params_list = list(net.parameters())
    dtype = params_list[0].dtype if params_list else torch.float32

    def forward_peak_mb(n: int) -> float:
        x = torch.zeros((n, in_channels or auto_channels, bsize, bsize), device=device, dtype=dtype)
        torch.cuda.synchronize(device)
        base = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        with torch.no_grad():
            net(x)
        torch.cuda.synchronize(device)
        return (torch.cuda.max_memory_allocated(device) - base) / 2**20

    try:
        two, four = forward_peak_mb(2), forward_peak_mb(4)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        logger.warning(f"{model_name}: a 4-tile forward ran out of GPU memory on {device}; running batch 1.")
        return 1
    except Exception as exc:  # noqa: BLE001 - the measurement must never block a model load
        torch.cuda.empty_cache()
        logger.warning(
            f"{model_name}: could not measure the per-tile GPU cost on {device} ({type(exc).__name__}: {exc}); "
            f"keeping seg_batch_size={requested}."
        )
        return requested
    torch.cuda.empty_cache()
    per_tile = (four - two) / 2
    fixed = max(0.0, two - 2 * per_tile)
    if engine:
        per_tile *= TRT_TILE_COST_FACTOR
        fixed += sum(p.numel() * p.element_size() for p in params_list) / 2**20
    free, _total = torch.cuda.mem_get_info(device)
    usable = (free + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)) / 2**20
    batch = fit_seg_batch_size(requested, per_tile, fixed, usable)
    detail = f"{usable:.0f} MB usable, {per_tile:.0f} MB per {bsize}x{bsize} tile, {fixed:.0f} MB fixed"
    if batch < requested:
        logger.warning(
            f"{model_name}: seg_batch_size={requested} does not fit {device} ({detail}); running batch {batch}. "
            f"The batch changes the network's rounding, so masks differ slightly from a batch-{requested} run; "
            f"set seg_batch_size={batch} on every machine for identical results."
        )
    else:
        logger.info(f"{model_name}: seg_batch_size={requested} fits {device} ({detail})")
    return batch


# ============================================================================
# Async Post-Processing Pipeline
# ============================================================================
# Allows boundary mode and other post-processing to run in background
# while GPU continues with next segmentation, maximizing GPU utilization.

_postprocess_executor: ThreadPoolExecutor | None = None
_pending_postprocess_futures: list = []
_postprocess_lock = threading.RLock()


def _get_postprocess_executor() -> ThreadPoolExecutor:
    """Get or create the post-processing executor (thread-safe)."""
    global _postprocess_executor
    if _postprocess_executor is None:
        with _postprocess_lock:
            if _postprocess_executor is None:
                # Use 2 workers: one for current task, one for overlap
                _postprocess_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="postprocess")
    return _postprocess_executor


def submit_async_postprocess(func, *args, critical: bool = False, label: str = "", **kwargs):
    """
    Submit a post-processing task to run asynchronously.

    This allows CPU-bound post-processing (like boundary mode) or output I/O to
    run in a background thread while GPU segmentation continues.

    Parameters
    ----------
    critical : bool
        When True, a failure in this task fails the run:
        ``wait_for_pending_postprocess`` raises instead of only logging. Use it
        for anything that produces required output (mask writes) — a swallowed
        write error would otherwise report success with no file on disk.
        Best-effort work (debug crops) leaves this False.
    label : str
        Human-readable name used in the failure message.

    Returns
    -------
    Future
        A Future object that can be used to get the result later.
    """
    executor = _get_postprocess_executor()
    future = executor.submit(func, *args, **kwargs)
    with _postprocess_lock:
        _pending_postprocess_futures.append((future, critical, label or getattr(func, "__name__", "task")))
    return future


def wait_for_pending_postprocess(timeout: float | None = None):
    """
    Wait for all pending post-processing tasks to complete.

    Call this at the end of batch processing to ensure all tasks finish.
    """
    global _pending_postprocess_futures
    with _postprocess_lock:
        pending = list(_pending_postprocess_futures)
        _pending_postprocess_futures = []

    if not pending:
        return

    logger.info(f"Waiting for {len(pending)} pending post-processing tasks...")
    by_future = {entry[0]: entry for entry in pending}
    critical_failures: list[str] = []
    for future in as_completed(by_future, timeout=timeout):
        _, critical, label = by_future[future]
        try:
            future.result()  # Raise any exceptions
        except Exception as e:
            logger.error(f"Post-processing task '{label}' failed: {e}")
            if critical:
                critical_failures.append(f"{label}: {e}")
    if critical_failures:
        raise RuntimeError("Required segmentation output failed to write: " + "; ".join(critical_failures))


def shutdown_postprocess_executor():
    """Shutdown the post-processing executor."""
    global _postprocess_executor, _pending_postprocess_futures
    with _postprocess_lock:
        if _postprocess_executor is not None:
            wait_for_pending_postprocess()
            _postprocess_executor.shutdown(wait=True)
            _postprocess_executor = None
            _pending_postprocess_futures = []


def _borrow_model_from_pool(
    model_cache: tuple | None,
    device_id: int | None,
    compartment: str,
    timeout: float = 600,
    poll_interval: float = 30,
) -> Any:
    """Borrow a pre-loaded model from the pool for a specific device.

    Retries with ``poll_interval`` until ``timeout`` total seconds have elapsed.
    Large 3D volumes can take several minutes per segmentation, so the default
    total timeout is generous (600 s) while still logging progress.

    Parameters
    ----------
    model_cache : tuple of (nuclei_pool, cyto_pool) dicts, or None
    device_id : GPU device ID (int) or None for CPU
    compartment : 'nuclei' or 'cyto'
    timeout : total seconds to wait before giving up
    poll_interval : seconds per attempt before retrying

    Returns None if model_cache is None or no model for this device.
    """
    if model_cache is None:
        return None
    nuclei_pool, cyto_pool = model_cache
    pool = nuclei_pool if compartment == "nuclei" else cyto_pool
    key = -1 if device_id is None else int(device_id)
    if key not in pool:
        return None

    import time

    deadline = time.monotonic() + timeout
    attempt = 0
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        wait = min(poll_interval, remaining)
        try:
            model = pool[key].get(timeout=wait)
            if attempt > 0:
                logger.info(
                    f"_borrow_model_from_pool: got {compartment} model for device {key} after {attempt} retries"
                )
            else:
                logger.debug(f"_borrow_model_from_pool: got {compartment} model for device {key}")
            return model
        except Exception:
            attempt += 1
            elapsed = timeout - remaining + wait
            logger.info(
                f"_borrow_model_from_pool: waiting for {compartment} model on device {key} "
                f"(attempt {attempt}, {elapsed:.0f}/{timeout:.0f}s elapsed)"
            )

    logger.error(
        f"_borrow_model_from_pool: timed out waiting for {compartment} model on device {key} "
        f"after {timeout:.0f}s — another worker may be stuck"
    )
    return None


def _return_model_to_pool(
    model_cache: tuple | None,
    device_id: int | None,
    compartment: str,
    model: Any,
) -> None:
    """Return a borrowed model to the pool."""
    if model_cache is None or model is None:
        return
    nuclei_pool, cyto_pool = model_cache
    pool = nuclei_pool if compartment == "nuclei" else cyto_pool
    key = -1 if device_id is None else int(device_id)
    if key in pool:
        pool[key].put(model)
        logger.debug(f"_return_model_to_pool: returned {compartment} model to device {key}")


def save_preprocess_crop(volume: np.ndarray, output_dir: Path, base_name: str, suffix: str = "") -> None:
    """
    Save preprocessed volume crop for debugging.

    Parameters
    ----------
    volume : np.ndarray
        Preprocessed volume (float32 [0,1] or original dtype)
        Can be 3D (Z, Y, X) or 4D (Z, C, Y, X) for composite images
    output_dir : Path
        Output directory (PreprocessCrops subfolder will be created)
    base_name : str
        Base filename for the output
    suffix : str, optional
        Suffix to add (e.g., "_nuclei", "_cyto", "_composite")
    """
    try:
        import tifffile

        # Create PreprocessCrops subfolder
        preprocess_dir = output_dir / "PreprocessCrops"
        preprocess_dir.mkdir(parents=True, exist_ok=True)

        # Convert float32 [0,1] to uint16 for better compatibility
        if volume.dtype == np.float32 or volume.dtype == np.float64:
            # Scale to uint16 range
            vol_scaled = np.clip(volume * 65535, 0, 65535).astype(np.uint16)
        else:
            vol_scaled = volume

        # Save with compression and proper metadata for ImageJ
        output_path = preprocess_dir / f"{base_name}{suffix}_preprocessed.tif"

        # Determine metadata based on dimensionality
        if vol_scaled.ndim == 4:
            # 4D: (Z, C, Y, X) - composite image
            # ImageJ expects ZCYX order with proper metadata
            metadata = {"axes": "ZCYX"}
            logger.info(
                f"Saving 4D composite: shape={vol_scaled.shape}, dtype={vol_scaled.dtype}, "
                f"min={vol_scaled.min()}, max={vol_scaled.max()}, axes=ZCYX"
            )
        elif vol_scaled.ndim == 3:
            # 3D: (Z, Y, X)
            metadata = {"axes": "ZYX"}
            logger.info(
                f"Saving 3D volume: shape={vol_scaled.shape}, dtype={vol_scaled.dtype}, "
                f"min={vol_scaled.min()}, max={vol_scaled.max()}, axes=ZYX"
            )
        else:
            metadata = {}
            logger.warning(f"Unexpected ndim={vol_scaled.ndim}, shape={vol_scaled.shape}")

        # Use zlib compression for ImageJ compatibility (zstd is not supported by ImageJ)
        # Write to path string directly when possible — tifffile's imagej=True mode
        # needs seekable output to write correct metadata headers. File handles can
        # corrupt ImageJ metadata for multi-channel (4D) TIFFs.
        # Only fall back to file handle for Windows long paths (>250 chars).
        safe_path = win_safe_path(output_path)
        if safe_path != str(output_path):
            # Long path: must use file handle
            with open(safe_path, "wb") as fh:
                tifffile.imwrite(fh, vol_scaled, imagej=True, metadata=metadata, compression="zlib")
        else:
            tifffile.imwrite(str(output_path), vol_scaled, imagej=True, metadata=metadata, compression="zlib")

        file_size_mb = os.path.getsize(safe_path) / (1024**2)
        logger.info(f"Saved preprocessed crop: {output_path} ({file_size_mb:.2f} MB)")

    except Exception as e:
        logger.warning(f"Failed to save preprocessed crop: {e}")


def load_preprocess_crop(output_dir: Path, base_name: str, suffix: str = "") -> np.ndarray | None:
    """
    Load preprocessed volume crop if it exists.

    Parameters
    ----------
    output_dir : Path
        Output directory (PreprocessCrops subfolder will be searched)
    base_name : str
        Base filename to look for
    suffix : str, optional
        Suffix that was added (e.g., "_nuclei_2d_stitched_masks")

    Returns
    -------
    volume : np.ndarray or None
        Loaded volume, or None if file doesn't exist
    """
    try:
        import tifffile

        preprocess_dir = output_dir / "PreprocessCrops"
        input_path = preprocess_dir / f"{base_name}{suffix}_preprocessed.tif"

        logger.info(f"Looking for preprocessed crop: {input_path}")

        if input_path.exists():
            safe_path = win_safe_path(input_path)
            with open(safe_path, "rb") as fh:
                volume = tifffile.imread(fh)
            logger.info(f"Loaded preprocessed crop: {input_path} (shape={volume.shape}, dtype={volume.dtype})")
            return volume
        else:
            logger.warning(f"Preprocessed crop not found: {input_path}")
            # List contents of PreprocessCrops dir if it exists
            if preprocess_dir.exists():
                files = list(preprocess_dir.glob("*_masks_preprocessed.tif"))
                logger.info(f"Available mask files in {preprocess_dir}: {[f.name for f in files[:5]]}")
            return None

    except Exception as e:
        logger.warning(f"Failed to load preprocessed crop: {e}")
        return None


def save_segmentation_metadata(
    output_dir: Path,
    base_name: str,
    suffix: str,
    original_shape: tuple,
    downsample: int,
    roi: tuple | None,
) -> None:
    """Save metadata JSON sidecar alongside mask files for later reconstruction."""
    try:
        preprocess_dir = output_dir / "PreprocessCrops"
        preprocess_dir.mkdir(parents=True, exist_ok=True)

        metadata = {
            "original_shape": [int(x) for x in original_shape],
            "downsample": int(downsample),
            "roi": [int(x) for x in roi] if roi is not None else None,
        }

        metadata_path = preprocess_dir / f"{base_name}{suffix}_metadata.json"
        safe_path = win_safe_path(metadata_path)
        with open(safe_path, "w") as f:
            f.write(json.dumps(metadata, indent=2))
        logger.info(f"Saved segmentation metadata: {metadata_path}")
    except Exception as e:
        logger.error(
            f"Failed to save segmentation metadata for {base_name}{suffix}: {e}",
            exc_info=True,
        )


def load_segmentation_metadata(output_dir: Path, base_name: str, suffix: str) -> dict | None:
    """Load metadata JSON sidecar if it exists."""
    try:
        metadata_path = output_dir / "PreprocessCrops" / f"{base_name}{suffix}_metadata.json"
        safe_path = win_safe_path(metadata_path)
        if metadata_path.exists():
            with open(safe_path) as f:
                metadata = json.loads(f.read())
            logger.info(f"Loaded segmentation metadata: {metadata_path}")
            return metadata
        logger.info(f"No metadata file found at: {metadata_path}")
        return None
    except Exception as e:
        logger.warning(f"Failed to load segmentation metadata: {e}")
        return None


def read_volume_shape(file_path: Path) -> tuple | None:
    """Read volume shape from TIFF header without loading pixel data."""
    try:
        import tifffile

        with tifffile.TiffFile(str(file_path)) as tif:
            series = tif.series[0]
            shape = series.shape
            logger.info(f"Read volume shape from header: {file_path} -> {shape}")
            return shape
    except Exception as e:
        logger.warning(f"Failed to read volume shape from {file_path}: {e}")
        return None


def uncrop_and_upsample_masks(
    masks: np.ndarray,
    original_shape: tuple,
    downsample: int,
    roi: tuple | None,
) -> np.ndarray:
    """Un-crop and upsample masks to match original volume dimensions.

    Mirrors the inline logic from the normal Cellpose path:
    1. If ROI was used, place masks back into full downsampled volume
    2. If downsampled, upsample to original dimensions
    """
    if roi is not None:
        z_min, z_max, y_min, y_max, x_min, x_max = roi
        if downsample > 1:
            ds_shape = (
                math.ceil(original_shape[0] / downsample),
                math.ceil(original_shape[1] / downsample),
                math.ceil(original_shape[2] / downsample),
            )
        else:
            ds_shape = original_shape

        full_masks = np.zeros(ds_shape, dtype=masks.dtype)
        full_masks[z_min:z_max, y_min:y_max, x_min:x_max] = masks
        masks = full_masks
        logger.info(f"Un-cropped masks to downsampled volume shape: {masks.shape}")

    if downsample > 1:
        logger.info(f"Upsampling masks by {downsample}x to original size...")
        masks = upsample_masks(masks, original_shape, downsample)

    return masks


def find_all_input_files(
    raw_path: str,
    project_root: str | Path,
    use_denoised: bool,
    use_raw: bool,
    channel_index: int,
    input_source: str = "",
    use_cropped: bool = True,
    scene: str | None = None,
) -> list[Path]:
    """
    Find ALL input files for batch processing.

    Returns list of ALL TIFF files matching the channel pattern in the selected directory.
    """
    # Debug logging
    logger.info(f"[find_all_input_files] raw_path={raw_path}")
    logger.info(f"[find_all_input_files] project_root={project_root}")
    logger.info(f"[find_all_input_files] use_denoised={use_denoised}, use_raw={use_raw}")

    # Priority 0: the modern preprocessed layout, resolved exactly as the CLI
    # batch loop and the GUI resolve it. The branches below look for a top-level
    # ``Denoised/`` and ``Raw/``, which the TIFF-folder pipeline never writes --
    # it produces ``preprocessed/<chain>_Crop/<scene>/`` -- so a headless run
    # fell through to the raw acquisition folder and died with "no _T timepoint
    # token", while the GUI resolved the same project without trouble.
    if input_source:
        from bfs2.utils.folder_naming import resolve_stage_input_dir

        stage_dir = resolve_stage_input_dir(Path(project_root), input_source, use_cropped=use_cropped, scene=scene)
        if stage_dir is not None:
            files = sorted(
                set(
                    list(stage_dir.glob(f"*_C{channel_index}_*.tif"))
                    + list(stage_dir.glob(f"*_C{channel_index}_*.tiff"))
                )
            )
            if files:
                logger.info(f"[find_all_input_files] Priority 0 ({input_source!r}) -> {stage_dir} ({len(files)} files)")
                return files
            logger.warning(
                f"[find_all_input_files] {input_source!r} resolved to {stage_dir} but it holds no "
                f"*_C{channel_index}_* TIFFs; falling through to the legacy layout search."
            )
    logger.info(f"[find_all_input_files] channel_index={channel_index}")

    project_root = Path(project_root)

    # Priority 1: Denoised
    if use_denoised:
        denoised_dir = project_root / "Denoised"
        if denoised_dir.exists() and denoised_dir.is_dir():
            # Search recursively to find files in scene subfolders (e.g., filename_S0/)
            # Use set() to deduplicate (Windows case-insensitive filesystem can match same file multiple times)
            files = sorted(
                set(
                    list(denoised_dir.rglob(f"*_C{channel_index}_*.tif"))
                    + list(denoised_dir.rglob(f"*_C{channel_index}_*.tiff"))
                )
            )
            if files:
                logger.info(f"Found {len(files)} denoised files for channel {channel_index}")
                return files
            # Fallback to all tiffs
            files = sorted(set(list(denoised_dir.rglob("*.tif")) + list(denoised_dir.rglob("*.tiff"))))
            if files:
                logger.warning(f"No channel-specific files found, using {len(files)} generic TIFF files")
                return files

    # Priority 2: Raw
    if use_raw:
        raw_dir = project_root / "Raw"
        if raw_dir.exists() and raw_dir.is_dir():
            # Search recursively to find files in scene subfolders (e.g., filename_S0/)
            # Use set() to deduplicate (Windows case-insensitive filesystem can match same file multiple times)
            files = sorted(
                set(
                    list(raw_dir.rglob(f"*_C{channel_index}_*.tif")) + list(raw_dir.rglob(f"*_C{channel_index}_*.tiff"))
                )
            )
            if files:
                logger.info(f"Found {len(files)} raw files for channel {channel_index}")
                return files
            # Fallback to all tiffs
            files = sorted(set(list(raw_dir.rglob("*.tif")) + list(raw_dir.rglob("*.tiff"))))
            if files:
                logger.warning(f"No channel-specific files found, using {len(files)} generic TIFF files")
                return files

    # Priority 3: Original raw path
    logger.info("[find_all_input_files] Trying Priority 3: raw_path")
    # Bind to a new name: rebinding the str-annotated parameter to a Path hides
    # the real type, so `return [raw_path]` looked like list[str].
    raw_dir = Path(raw_path)
    logger.info(f"[find_all_input_files] raw_dir.exists() = {raw_dir.exists()}")
    if raw_dir.exists():
        logger.info(f"[find_all_input_files] raw_dir.is_dir() = {raw_dir.is_dir()}")
        if raw_dir.is_file():
            return [raw_dir]
        elif raw_dir.is_dir():
            # Try channel-specific pattern first (non-recursive)
            # Use set() to deduplicate (Windows case-insensitive filesystem can match same file multiple times)
            files = sorted(
                set(
                    list(raw_dir.glob(f"*_C{channel_index}_*.tif"))
                    + list(raw_dir.glob(f"*_C{channel_index}_*.tiff"))
                    + list(raw_dir.glob(f"*_C{channel_index}_*.TIF"))
                    + list(raw_dir.glob(f"*_C{channel_index}_*.TIFF"))
                )
            )
            logger.info(f"[find_all_input_files] Found {len(files)} channel-specific files via glob (non-recursive)")

            # If no files found, try recursive search with channel pattern
            if not files:
                files = sorted(
                    set(
                        list(raw_dir.rglob(f"*_C{channel_index}_*.tif"))
                        + list(raw_dir.rglob(f"*_C{channel_index}_*.tiff"))
                        + list(raw_dir.rglob(f"*_C{channel_index}_*.TIF"))
                        + list(raw_dir.rglob(f"*_C{channel_index}_*.TIFF"))
                    )
                )
                logger.info(f"[find_all_input_files] Found {len(files)} channel-specific files via rglob (recursive)")

            # Fallback: if still no files, try all TIF files (legacy behavior)
            if not files:
                files = sorted(
                    set(
                        list(raw_dir.glob("*.tif"))
                        + list(raw_dir.glob("*.tiff"))
                        + list(raw_dir.glob("*.TIF"))
                        + list(raw_dir.glob("*.TIFF"))
                    )
                )
                logger.info(f"[find_all_input_files] Found {len(files)} generic TIF files via glob (fallback)")

                if not files:
                    files = sorted(
                        set(
                            list(raw_dir.rglob("*.tif"))
                            + list(raw_dir.rglob("*.tiff"))
                            + list(raw_dir.rglob("*.TIF"))
                            + list(raw_dir.rglob("*.TIFF"))
                        )
                    )
                    logger.info(f"[find_all_input_files] Found {len(files)} generic TIF files via rglob (fallback)")

            if files:
                logger.info(f"[find_all_input_files] First few files: {[f.name for f in files[:3]]}")
            return files if files else []

    logger.warning("[find_all_input_files] No input files found - raw_dir doesn't exist or no files")
    return []


def _resize_volume_padded(volume: np.ndarray, factor: int) -> np.ndarray:
    """resize_volume without seg_memfix ``input``: edge-pad to multiples of ``factor``, then slice."""
    # For single Z-slice (2D promoted to 3D), only downsample Y,X
    if volume.shape[0] == 1:
        y_target = math.ceil(volume.shape[1] / factor) * factor
        x_target = math.ceil(volume.shape[2] / factor) * factor
        pad_y = y_target - volume.shape[1]
        pad_x = x_target - volume.shape[2]
        if pad_y or pad_x:
            v = np.pad(volume, ((0, 0), (0, pad_y), (0, pad_x)), mode="edge")
        else:
            v = volume
        resized = v[:, ::factor, ::factor]
        if resized.dtype != volume.dtype:
            resized = resized.astype(volume.dtype)
        logger.info(f"Downsampled 2D volume by {factor}x (YX only): {volume.shape} -> {resized.shape}")
        return resized

    # Pad to multiples of factor
    z_target = math.ceil(volume.shape[0] / factor) * factor
    y_target = math.ceil(volume.shape[1] / factor) * factor
    x_target = math.ceil(volume.shape[2] / factor) * factor

    pad_z = z_target - volume.shape[0]
    pad_y = y_target - volume.shape[1]
    pad_x = x_target - volume.shape[2]

    if pad_z or pad_y or pad_x:
        v = np.pad(volume, ((0, pad_z), (0, pad_y), (0, pad_x)), mode="edge")
        logger.debug(f"Padded volume to multiples of {factor}: {volume.shape} -> {v.shape}")
    else:
        v = volume

    # Downsample by slicing
    resized = v[::factor, ::factor, ::factor]

    if resized.dtype != volume.dtype:
        resized = resized.astype(volume.dtype)

    logger.info(f"Downsampled volume by {factor}x: {volume.shape} -> {resized.shape} ({resized.nbytes / 1e6:.1f}MB)")
    return resized


def _stretch_percentiles(
    volume: np.ndarray, p_low: float, p_high: float, plane_mask: np.ndarray | None = None
) -> tuple[float, float]:
    """``np.percentile`` of ``volume`` (or of its ``plane_mask`` pixels in every plane) at both ends.

    With seg_memfix ``pct`` the same values come from exact streaming order statistics,
    without gathering the pixels or copying them again per percentile.
    """
    if memfix.enabled("pct"):
        low, high = exact_percentiles(volume, (p_low, p_high), plane_mask=plane_mask)
        return float(low), float(high)
    data = volume if plane_mask is None else volume[:, plane_mask]
    return float(np.percentile(data, p_low)), float(np.percentile(data, p_high))


def resize_volume(volume: np.ndarray, factor: int) -> np.ndarray:
    """
    Downsample volume by integer factor using simple slicing.

    This matches the v18 implementation for perfect reversibility.

    Parameters
    ----------
    volume : np.ndarray
        Input 3D volume (Z, Y, X)
    factor : int
        Downsampling factor (e.g., 2 for 2x downsampling)

    Returns
    -------
    resized : np.ndarray
        Downsampled volume

    Notes
    -----
    - Downsamples by slicing: volume[::factor, ::factor, ::factor], giving
      ceil(n / factor) samples per axis
    - Preserves dtype for perfect upsampling later

    By default every axis is edge-padded to a multiple of ``factor`` first and the result
    is a view of that array. With seg_memfix ``input`` the input is sliced directly into
    a C-contiguous copy: the samples are taken at ``0, factor, ..., (ceil(n / factor) - 1)
    * factor``, all below ``n``, so the padding was never sampled. That gives the same
    array without copying the whole volume, and the full-resolution input can be freed
    once the caller drops it.
    """
    if factor == 1:
        return volume
    if not memfix.enabled("input"):
        return _resize_volume_padded(volume, factor)

    # For single Z-slice (2D promoted to 3D), only downsample Y,X
    if volume.shape[0] == 1:
        resized = volume[:, ::factor, ::factor].copy()
        logger.info(f"Downsampled 2D volume by {factor}x (YX only): {volume.shape} -> {resized.shape}")
        return resized

    resized = volume[::factor, ::factor, ::factor].copy()
    logger.info(f"Downsampled volume by {factor}x: {volume.shape} -> {resized.shape} ({resized.nbytes / 1e6:.1f}MB)")
    return resized


def _load_volume_3d(path: str | Path) -> np.ndarray:
    """Load a single-channel image file as a 3D (Z, Y, X) numpy volume.

    Tries BioImage first, falls back to tifffile for plain TIFFs, squeezes
    singleton T/C dims, and promotes 2D (Y, X) to (1, Y, X). Used for the
    nuclei/cyto channels and for ROI sibling-channel loads.
    """
    try:
        from bfs2.io.remote_file_utils import get_file_extension

        if get_file_extension(str(path)) == "nd2":
            # RemoteND2Reader, not BioImage: bioio routes ND2 through the `nd2`
            # package, which raises NotImplementedError on a file whose
            # experiment record never finalized. The tifffile fallback below
            # cannot read an ND2 either, so this would fail the file outright.
            from bfs2.io.remote_file_utils import RemoteND2Reader

            with RemoteND2Reader(str(path)) as reader:
                volume = reader.read_zstack(t=0, c=0, s=0)
        elif Path(path).suffix.lower() in (".tif", ".tiff"):
            if memfix.enabled("read"):
                # read_tiff_volume is tifffile.imread for this file (series 0), read by several
                # threads when the planes are strip-stored; BioImage(reader=bioio_tifffile) gives
                # the same array through one handle.
                from bfs2.tracking.file_utils import read_tiff_volume

                volume = read_tiff_volume(path)
            else:
                # Force the tifffile reader for plain TIFFs so bioio does not first
                # probe bioio-ome-tiff, which fails to XML-parse tifffile's shaped-JSON
                # ImageDescription and logs a noisy per-file warning before falling back.
                import bioio_tifffile

                volume = BioImage(str(path), reader=bioio_tifffile.Reader).data
        else:
            volume = BioImage(str(path)).data
    except Exception as bio_error:
        logger.info(f"BioImage failed, trying tifffile: {bio_error}")
        import tifffile

        volume = tifffile.imread(str(path))

    volume = np.squeeze(volume)

    if volume.ndim == 2:  # pragma: no cover — requires real 2D TIFF I/O
        volume = volume[np.newaxis, :, :]
        logger.info(f"2D image detected, promoted to 3D: {volume.shape}")
    elif volume.ndim != 3:
        raise ValueError(
            f"Expected 2D (Y,X) or 3D (Z,Y,X) volume after squeezing singleton T/C dims, "
            f"got shape {volume.shape} (ndim={volume.ndim}) from '{path}'. "
            "Fix: provide a single-scene/single-channel stack."
        )

    return volume


#: Source z-planes per slab on the CPU (the output slab is ``factor**3`` times one source slab).
_UPSAMPLE_CPU_SLAB_PLANES = 16
#: Bytes one GPU slab may hold, relative to its output: the source slab and the z-, y- and x-repeats
#: (1/f**3 + 1/f**2 + 1/f + 1) plus the contiguous copy taken for the host transfer.
_UPSAMPLE_GPU_SLAB_COST = 3.0
#: Share of the free device memory (driver free + CuPy pool free blocks) a slab may use.
_UPSAMPLE_GPU_FREE_FRACTION = 0.5


def _upsample_into(xp, masks: np.ndarray, target_shape: tuple, factor: int, slab_planes: int, to_host) -> np.ndarray:
    """``upsample_masks``' repeat-and-crop, one z-slab of the output at a time, into one host array.

    Output plane ``z`` takes source plane ``z // factor`` (and y, x alike), so the planes of a slab
    that starts at a multiple of ``factor`` are exactly the repeat of the source planes
    ``z0 // factor`` up to ``ceil(z1 / factor)``, cropped to the slab. ``slab_planes`` is a multiple
    of ``factor``. The output shape is the whole-volume result's: ``min(target, source * factor)``.
    """
    shape = tuple(min(int(t), int(m) * factor) for t, m in zip(target_shape, masks.shape, strict=True))
    out = np.empty(shape, dtype=masks.dtype)
    for z0 in range(0, shape[0], slab_planes):
        z1 = min(shape[0], z0 + slab_planes)
        src = xp.asarray(masks[z0 // factor : -(-z1 // factor)])
        up = xp.repeat(xp.repeat(xp.repeat(src, factor, axis=0), factor, axis=1), factor, axis=2)
        out[z0:z1] = to_host(up[: z1 - z0, : shape[1], : shape[2]])
        del src, up
    return out


def _upsample_masks_gpu_slabs(cp, masks: np.ndarray, target_shape: tuple, factor: int) -> np.ndarray:
    """seg_memfix ``upsample``: the GPU upsample in z-slabs sized from free device memory.

    The device holds one slab (its source planes and their repeats), never the whole output, so the
    stage no longer fails on volumes whose upsampled mask exceeds the GPU. Values are those of the
    whole-volume repeat. Raises ``MemoryError`` when not even ``factor`` output planes fit, which
    sends ``upsample_masks`` to its CPU fallback.
    """
    pool = cp.get_default_memory_pool()
    free = cp.cuda.Device().mem_info[0] + pool.free_bytes()
    if limit := pool.get_limit():  # CUPY_GPU_MEMORY_LIMIT / set_limit caps the pool below the device
        free = min(free, limit - pool.used_bytes())
    plane = min(int(target_shape[1]), masks.shape[1] * factor) * min(int(target_shape[2]), masks.shape[2] * factor)
    plane_bytes = plane * masks.dtype.itemsize
    planes = int(_UPSAMPLE_GPU_FREE_FRACTION * free // (_UPSAMPLE_GPU_SLAB_COST * plane_bytes)) // factor * factor
    if planes < factor:
        raise MemoryError(
            f"GPU upsample: {free / 2**30:.1f} GiB free cannot hold {factor} output planes "
            f"({_UPSAMPLE_GPU_SLAB_COST * factor * plane_bytes / 2**30:.1f} GiB)"
        )
    try:
        out = _upsample_into(cp, masks, target_shape, factor, planes, cp.asnumpy)
    finally:
        pool.free_all_blocks()
    logger.info(
        f"Upsampled masks by {factor}x on the GPU in {-(-out.shape[0] // planes)} slab(s) of {planes} planes: "
        f"{masks.shape} -> {out.shape}"
    )
    return out


def upsample_masks(masks: np.ndarray, target_shape: tuple, factor: int) -> np.ndarray:
    """
    Upsample segmentation masks to original volume size.

    Parameters
    ----------
    masks : np.ndarray
        Downsampled masks
    target_shape : tuple
        Target shape (Z, Y, X) of original volume
    factor : int
        Upsampling factor (must match downsample factor)

    Returns
    -------
    upsampled : np.ndarray
        Masks upsampled to target_shape

    Notes
    -----
    Uses nearest-neighbor interpolation to preserve label IDs.
    """
    if factor == 1:
        return masks
    slabbed = memfix.enabled("upsample")

    # GPU-accelerated upsampling when CuPy is available (large O(8V) operation)
    try:
        from bfs2.utils.xp import HAS_CUPY

        if HAS_CUPY:
            import cupy as cp

            if slabbed:
                return _upsample_masks_gpu_slabs(cp, masks, target_shape, factor)
            masks_gpu = None  # pragma: no cover
            upsampled = None  # pragma: no cover
            try:  # pragma: no cover
                masks_gpu = cp.asarray(masks)
                upsampled = cp.repeat(cp.repeat(cp.repeat(masks_gpu, factor, axis=0), factor, axis=1), factor, axis=2)
                upsampled = upsampled[: target_shape[0], : target_shape[1], : target_shape[2]]
                result = cp.asnumpy(upsampled)
                logger.info(f"Upsampled masks by {factor}x: {masks.shape} -> {result.shape}")
                return result
            finally:  # pragma: no cover
                # Issue #235: free CuPy buffers even if a runtime error fires
                # mid-allocation, so repeated failures don't ratchet up VRAM.
                # Best-effort: on a truly broken runtime the pool call may also
                # fail, and it must not mask the original error / CPU fallback.
                del masks_gpu, upsampled
                try:
                    cp.get_default_memory_pool().free_all_blocks()
                except Exception:
                    logger.debug("CuPy memory-pool free skipped (runtime unavailable)")
    except ImportError:
        pass
    except Exception as _e:
        # Issue #235: a CuPy RUNTIME error (e.g. "Failed to auto-detect CUDA root
        # directory") must not abort segmentation — fall through to the CPU branch.
        logger.warning(f"GPU upsample failed ({_e}); falling back to CPU")

    # CPU fallback
    if slabbed:
        out = _upsample_into(np, masks, target_shape, factor, _UPSAMPLE_CPU_SLAB_PLANES * factor, np.asarray)
        logger.info(f"Upsampled masks by {factor}x slab-wise on the CPU: {masks.shape} -> {out.shape}")
        return out
    upsampled = np.repeat(np.repeat(np.repeat(masks, factor, axis=0), factor, axis=1), factor, axis=2)
    upsampled = upsampled[: target_shape[0], : target_shape[1], : target_shape[2]]

    logger.info(f"Upsampled masks by {factor}x: {masks.shape} -> {upsampled.shape}")
    return upsampled


def compute_overlap_matrix_gpu(
    nuclei_masks: np.ndarray,
    cyto_masks: np.ndarray,
    use_gpu: bool = True,
) -> tuple[dict, dict, dict]:
    """
    Compute overlap statistics between nuclei and cytoplasm masks in a single pass.

    This is O(V) instead of O(N × M × V), providing massive speedup for large volumes.
    Uses GPU acceleration when available.

    Parameters
    ----------
    nuclei_masks : np.ndarray
        Nuclei segmentation masks (Z, Y, X)
    cyto_masks : np.ndarray
        Cytoplasm segmentation masks (Z, Y, X)
    use_gpu : bool
        Whether to use GPU acceleration if available

    Returns
    -------
    overlap_counts : dict
        Dict mapping (nuc_id, cyto_id) -> overlap count
    nuc_sizes : dict
        Dict mapping nuc_id -> total voxel count
    cyto_sizes : dict
        Dict mapping cyto_id -> total voxel count
    """
    try:
        from bfs2.utils.xp import HAS_CUPY

        gpu_available = HAS_CUPY and use_gpu
    except ImportError:
        gpu_available = False

    start_time = time.time()

    def _compute_on_cpu() -> tuple:
        logger.info("Computing overlap matrix on CPU...")

        # Get unique IDs
        nuc_ids = np.unique(nuclei_masks)
        nuc_ids = nuc_ids[nuc_ids > 0]
        cyto_ids = np.unique(cyto_masks)
        cyto_ids = cyto_ids[cyto_ids > 0]

        max_nuc = int(nuclei_masks.max()) + 1
        max_cyto = int(cyto_masks.max()) + 1

        # Compute sizes using bincount
        nuc_sizes_arr = np.bincount(nuclei_masks.ravel(), minlength=max_nuc)
        cyto_sizes_arr = np.bincount(cyto_masks.ravel(), minlength=max_cyto)

        # Compute overlap matrix
        mask = (nuclei_masks > 0) & (cyto_masks > 0)
        nuc_at_overlap = nuclei_masks[mask]
        cyto_at_overlap = cyto_masks[mask]

        combined_keys = nuc_at_overlap.astype(np.int64) * max_cyto + cyto_at_overlap.astype(np.int64)
        unique_keys, counts = np.unique(combined_keys, return_counts=True)
        return unique_keys, counts, nuc_sizes_arr, cyto_sizes_arr, nuc_ids, cyto_ids, max_cyto

    if gpu_available:
        import cupy as cp  # pragma: no cover

        # Issue #235: pre-init GPU temporaries so the finally can always free them.
        nuc_gpu = cyto_gpu = mask = nuc_at_overlap = cyto_at_overlap = combined_keys = None  # pragma: no cover
        try:  # pragma: no cover
            logger.info("Computing overlap matrix on GPU...")
            nuc_gpu = cp.asarray(nuclei_masks)
            cyto_gpu = cp.asarray(cyto_masks)

            nuc_ids = cp.unique(nuc_gpu)
            nuc_ids = nuc_ids[nuc_ids > 0]
            cyto_ids = cp.unique(cyto_gpu)
            cyto_ids = cyto_ids[cyto_ids > 0]

            max_nuc = int(nuc_gpu.max()) + 1
            max_cyto = int(cyto_gpu.max()) + 1
            nuc_sizes_arr = cp.bincount(nuc_gpu.ravel(), minlength=max_nuc)
            cyto_sizes_arr = cp.bincount(cyto_gpu.ravel(), minlength=max_cyto)

            # Combined key nuc_id * max_cyto + cyto_id over voxels in both masks.
            mask = (nuc_gpu > 0) & (cyto_gpu > 0)
            nuc_at_overlap = nuc_gpu[mask]
            cyto_at_overlap = cyto_gpu[mask]
            combined_keys = nuc_at_overlap.astype(cp.int64) * max_cyto + cyto_at_overlap.astype(cp.int64)
            unique_keys, counts = cp.unique(combined_keys, return_counts=True)

            # Transfer results back to CPU.
            unique_keys = cp.asnumpy(unique_keys)
            counts = cp.asnumpy(counts)
            nuc_sizes_arr = cp.asnumpy(nuc_sizes_arr)
            cyto_sizes_arr = cp.asnumpy(cyto_sizes_arr)
            nuc_ids = cp.asnumpy(nuc_ids)
            cyto_ids = cp.asnumpy(cyto_ids)
        except Exception as _e:  # pragma: no cover
            # Issue #235: a CuPy RUNTIME error (e.g. "Failed to auto-detect CUDA
            # root directory") must not abort segmentation — fall back to CPU.
            logger.warning(f"GPU overlap matrix failed ({_e}); falling back to CPU")
            unique_keys, counts, nuc_sizes_arr, cyto_sizes_arr, nuc_ids, cyto_ids, max_cyto = _compute_on_cpu()
        finally:  # pragma: no cover
            # Free GPU temporaries even on mid-computation failure so repeated
            # runtime errors don't ratchet up VRAM. Best-effort: a broken runtime
            # may also fail the pool call, which must not mask the CPU fallback.
            del nuc_gpu, cyto_gpu, mask, nuc_at_overlap, cyto_at_overlap, combined_keys
            try:
                cp.get_default_memory_pool().free_all_blocks()
            except Exception:
                logger.debug("CuPy memory-pool free skipped (runtime unavailable)")
    else:
        unique_keys, counts, nuc_sizes_arr, cyto_sizes_arr, nuc_ids, cyto_ids, max_cyto = _compute_on_cpu()

    # Convert to dictionaries
    overlap_counts = {}
    for key, count in zip(unique_keys, counts, strict=False):
        nuc_id = int(key // max_cyto)
        cyto_id = int(key % max_cyto)
        overlap_counts[(nuc_id, cyto_id)] = int(count)

    nuc_sizes = {int(i): int(nuc_sizes_arr[i]) for i in nuc_ids}
    cyto_sizes = {int(i): int(cyto_sizes_arr[i]) for i in cyto_ids}

    elapsed = time.time() - start_time
    logger.info(
        f"Overlap matrix computed in {elapsed:.2f}s: {len(nuc_ids)} nuclei, {len(cyto_ids)} cells, {len(overlap_counts)} overlaps"
    )

    return overlap_counts, nuc_sizes, cyto_sizes


def harmonize_nuclei_cell_masks_fast(
    nuclei_masks: np.ndarray,
    cyto_masks: np.ndarray,
    relabel_mode: str = "cell_by_nuclei",
    boundary_mode: str = "none",
    keep_unmatched: bool = False,
    ensure_sequential: bool = True,
    use_gpu: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """
    GPU-accelerated mask harmonization using single-pass overlap matrix.

    Computes overlaps in O(V) instead of O(N × M × V). All voxel-level
    operations run on GPU when available (LUT indexing, boolean masking,
    copy+assign).

    Parameters
    ----------
    nuclei_masks : np.ndarray
        Nuclei segmentation masks (Z, Y, X)
    cyto_masks : np.ndarray
        Cytoplasm segmentation masks (Z, Y, X)
    relabel_mode : str, optional
        How to match masks: "cell_by_nuclei" or "nuclei_by_cell"
    boundary_mode : str, optional
        One of ``BOUNDARY_MODES``: "none", "shave" or "reassign" (trim or move nuclear
        voxels outside their cell), or "expand_cells" (grow each matched cell over its
        nucleus; nuclei are unchanged). Anything else raises ``ValueError``.
    keep_unmatched : bool, optional
        If True, keep cells without nuclei overlap
    ensure_sequential : bool, optional
        If True, relabel all objects to sequential IDs after matching
    use_gpu : bool, optional
        Whether to use GPU acceleration if available

    Returns
    -------
    nuclei_masks : np.ndarray
        Harmonized nuclei masks
    cyto_masks : np.ndarray
        Harmonized cytoplasm masks
    """
    as_literal(boundary_mode, BOUNDARY_MODES, field="boundary_mode")
    if relabel_mode == "none":
        logger.info("Mask harmonization disabled (relabel_mode=none)")
        return nuclei_masks, cyto_masks

    start_time = time.time()

    # Detect GPU availability
    try:
        from bfs2.utils.xp import HAS_CUPY

        gpu_available = HAS_CUPY and use_gpu
    except ImportError:
        gpu_available = False

    if gpu_available:
        import cupy as cp

    # Compute overlap matrix in single pass (GPU-accelerated)
    overlap_counts, nuc_sizes, cyto_sizes = compute_overlap_matrix_gpu(nuclei_masks, cyto_masks, use_gpu=use_gpu)
    n_nuclei_in = len(nuc_sizes)

    if relabel_mode == "cell_by_nuclei":
        # Assign each cytoplasm to its single best nucleus (reverse mapping).
        #
        # The previous approach iterated per nucleus, picked that nucleus's best
        # cyto, and wrote ``cyto_to_nuc_lut[best_cyto] = nuc_id``. That is
        # last-writer-wins: when two nuclei share the same best cytoplasm, the
        # cyto was relabeled to whichever nucleus happened to be processed last
        # (dict insertion order) rather than the nucleus it actually overlaps
        # most. Build the LUT keyed by cytoplasm and keep, for each cyto, the
        # nucleus with the highest IoU so the assignment is unambiguous.
        cyto_best_match: dict[int, tuple[float, int]] = {}  # cyto_id -> (best_iou, nuc_id)
        for (nuc_id, cyto_id), overlap in overlap_counts.items():
            nuc_size = nuc_sizes.get(nuc_id, 0)
            cyto_size = cyto_sizes.get(cyto_id, 0)
            union = nuc_size + cyto_size - overlap
            if union <= 0:
                continue
            iou = overlap / union
            if iou <= 0:
                continue
            prev = cyto_best_match.get(cyto_id)
            # Tie-break on the smaller nucleus ID for deterministic output.
            if prev is None or iou > prev[0] or (iou == prev[0] and nuc_id < prev[1]):
                cyto_best_match[cyto_id] = (iou, nuc_id)

        cyto_to_nuc_lut: dict[int, int] = {}  # cyto_id -> nuc_id
        used_cyto_ids = set()
        for cyto_id, (_iou, nuc_id) in cyto_best_match.items():
            cyto_to_nuc_lut[cyto_id] = nuc_id
            used_cyto_ids.add(cyto_id)
        matched_count = len(cyto_to_nuc_lut)

        # Handle unmatched cells
        if keep_unmatched:
            all_cyto_ids = set(cyto_sizes.keys())
            unmatched_cyto_ids = all_cyto_ids - used_cyto_ids
            next_id = int(nuclei_masks.max()) + 1
            for cyto_id in sorted(unmatched_cyto_ids):
                cyto_to_nuc_lut[cyto_id] = next_id
                next_id += 1
            unmatched_count = len(unmatched_cyto_ids)
        else:
            unmatched_count = len(set(cyto_sizes.keys()) - used_cyto_ids)

        # Single-pass vectorized remap using LUT array (GPU or CPU). The LUT holds
        # nucleus IDs, so size its dtype to both masks -- cyto_masks.dtype alone can
        # be too narrow and large nucleus IDs would wrap when written. keep_unmatched
        # allocates IDs ABOVE the largest nucleus ID, which the input dtypes need not
        # represent at all (nuclei 255 + one unmatched cell = 256 in uint8), so widen
        # only when the largest ID actually written does not fit. Folding
        # min_scalar_type in unconditionally would widen signed masks that never
        # overflow (it is always unsigned: int16 -> int32, int64 -> float64).
        max_lut_id = max(cyto_to_nuc_lut.values(), default=0)
        lut_dtype = np.result_type(nuclei_masks.dtype, cyto_masks.dtype)
        if max_lut_id > np.iinfo(lut_dtype).max:
            lut_dtype = np.result_type(lut_dtype, np.min_scalar_type(max_lut_id))
        max_cyto_id = int(cyto_masks.max())
        lut = np.zeros(max_cyto_id + 1, dtype=lut_dtype)
        for cyto_id, nuc_id in cyto_to_nuc_lut.items():
            if cyto_id <= max_cyto_id:
                lut[cyto_id] = nuc_id

        if gpu_available:
            lut_gpu = cp.asarray(lut)
            cyto_gpu = cp.asarray(cyto_masks)
            cyto_masks = cp.asnumpy(lut_gpu[cyto_gpu])
            del lut_gpu, cyto_gpu
        else:
            cyto_masks = lut[cyto_masks]

        elapsed = time.time() - start_time
        logger.info(
            f"Mask harmonization (cell_by_nuclei): matched {matched_count} pairs, "
            f"{unmatched_count} unmatched cells {'kept' if keep_unmatched else 'removed'} [{elapsed:.2f}s]"
        )

    elif relabel_mode == "nuclei_by_cell":
        # Merge nuclei fragments that share a cell by relabeling each nucleus to its
        # PRIMARY (max-overlap) cell. Assignment is argmax over overlap -- NOT
        # last-writer-wins -- so a nucleus straddling several cells is given to the
        # cell it overlaps most, not whichever cell happened to be iterated last
        # (which clipped the body away and silently deleted nuclei).
        #
        # The FULL nucleus is relabeled here (no clipping to cell bounds). Voxels
        # extending past the assigned cell are handled afterwards by ``boundary_mode``
        # (none = keep all, shave = trim to cell, reassign = donate to neighbor), so
        # boundary_mode="none" loses zero voxels.

        # Determine the primary (max-overlap) cell for each nucleus -- O(overlaps).
        nuc_to_primary_cell: dict[int, tuple[int, int]] = {}  # nuc_id -> (cell_id, overlap)
        for (nuc_id, cyto_id), overlap in overlap_counts.items():
            cur = nuc_to_primary_cell.get(nuc_id)
            # Tie-break on the smaller cell ID for deterministic output.
            if cur is None or overlap > cur[1] or (overlap == cur[1] and cyto_id < cur[0]):
                nuc_to_primary_cell[nuc_id] = (cyto_id, overlap)

        # Count merged fragments: nuclei sharing a primary cell beyond the first.
        primary_cell_to_nuclei: dict[int, list[int]] = {}
        for nuc_id, (cell_id, _overlap) in nuc_to_primary_cell.items():
            primary_cell_to_nuclei.setdefault(cell_id, []).append(nuc_id)
        merged_count = sum(len(ids) - 1 for ids in primary_cell_to_nuclei.values() if len(ids) > 1)

        # Nuclei with no overlapping cell have no cell to merge into; they map to 0
        # (dropped) -- the long-standing behavior of this mode. Surface the count so
        # it is never silent.
        dropped_count = n_nuclei_in - len(nuc_to_primary_cell)

        # Build nuc_id -> primary cell_id LUT. The LUT must hold cell (cyto) IDs,
        # so size its dtype to both masks -- nuclei_masks.dtype alone can be too
        # narrow (the masks are dtype-narrowed independently elsewhere) and large
        # cell IDs would wrap when written into the LUT.
        lut_dtype = np.result_type(nuclei_masks.dtype, cyto_masks.dtype)
        max_nuc_id = int(nuclei_masks.max())
        nuc_lut = np.zeros(max_nuc_id + 1, dtype=lut_dtype)
        for nuc_id, (cell_id, _overlap) in nuc_to_primary_cell.items():
            if nuc_id <= max_nuc_id:
                nuc_lut[nuc_id] = cell_id

        # Relabel the FULL nucleus to its primary cell (single pass, GPU or CPU).
        if gpu_available:
            nuc_lut_gpu = nuc_gpu = None
            try:
                nuc_lut_gpu = cp.asarray(nuc_lut)
                nuc_gpu = cp.asarray(nuclei_masks)
                nuclei_masks = cp.asnumpy(nuc_lut_gpu[nuc_gpu])
            except Exception as exc:  # pragma: no cover - GPU runtime fallback
                logger.warning(f"GPU nuclei_by_cell remap failed ({exc}); falling back to CPU")
                nuclei_masks = nuc_lut[nuclei_masks]
            finally:
                del nuc_lut_gpu, nuc_gpu
        else:
            nuclei_masks = nuc_lut[nuclei_masks]

        elapsed = time.time() - start_time
        logger.info(
            f"Mask harmonization (nuclei_by_cell): merged {merged_count} nuclei fragments, "
            f"{dropped_count} nuclei dropped (no overlapping cell) [{elapsed:.2f}s]"
        )

    elif relabel_mode == "nuclei_by_cell_expand":
        # Merge nuclei fragments AND expand cells to fully contain nuclei
        # Unlike "nuclei_by_cell", this preserves ALL nucleus voxels and grows cells to match
        # Each nucleus is assigned to its PRIMARY cell (max overlap), not every overlapping cell

        # Step 1: Determine PRIMARY cell for each nucleus (max overlap) — O(N) over labels
        nuc_to_primary_cell = {}  # nuc_id -> (cell_id, overlap)
        for (nuc_id, cyto_id), overlap in overlap_counts.items():
            if nuc_id not in nuc_to_primary_cell:
                nuc_to_primary_cell[nuc_id] = (cyto_id, overlap)
            else:
                current_cell, current_overlap = nuc_to_primary_cell[nuc_id]
                if overlap > current_overlap or (overlap == current_overlap and cyto_id < current_cell):
                    nuc_to_primary_cell[nuc_id] = (cyto_id, overlap)

        # Step 2: Count merged fragments — O(N) over labels
        primary_cell_to_nuclei = {}
        for nuc_id, (cell_id, _) in nuc_to_primary_cell.items():
            if cell_id not in primary_cell_to_nuclei:
                primary_cell_to_nuclei[cell_id] = []
            primary_cell_to_nuclei[cell_id].append(nuc_id)
        merged_count = sum(len(ids) - 1 for ids in primary_cell_to_nuclei.values() if len(ids) > 1)

        # Step 3: Build LUT on CPU (tiny — just N labels), apply on GPU (huge — V voxels).
        # Size the LUT dtype to both masks so large cell IDs cannot wrap (nuclei_masks
        # alone can be a narrower dtype than the cyto IDs being written).
        lut_dtype = np.result_type(nuclei_masks.dtype, cyto_masks.dtype)
        max_nuc_id = int(nuclei_masks.max())
        nuc_lut = np.zeros(max_nuc_id + 1, dtype=lut_dtype)
        for nuc_id, (cell_id, _) in nuc_to_primary_cell.items():
            if nuc_id <= max_nuc_id:
                nuc_lut[nuc_id] = cell_id

        if gpu_available:
            nuc_lut_gpu = cp.asarray(nuc_lut)
            nuc_gpu = cp.asarray(nuclei_masks)
            cyto_gpu = cp.asarray(cyto_masks)

            relabeled_nuclei_gpu = nuc_lut_gpu[nuc_gpu]
            expand_mask = (relabeled_nuclei_gpu > 0) & (cyto_gpu != relabeled_nuclei_gpu)
            expanded_voxels = int(expand_mask.sum())
            cyto_gpu[expand_mask] = relabeled_nuclei_gpu[expand_mask]

            nuclei_masks = cp.asnumpy(relabeled_nuclei_gpu)
            cyto_masks = cp.asnumpy(cyto_gpu)
            del nuc_lut_gpu, nuc_gpu, cyto_gpu, relabeled_nuclei_gpu, expand_mask
        else:
            relabeled_nuclei = nuc_lut[nuclei_masks]
            nuc_has_label = relabeled_nuclei > 0
            cyto_mismatch = cyto_masks != relabeled_nuclei
            expand_mask = nuc_has_label & cyto_mismatch
            expanded_voxels = int(expand_mask.sum())
            modified_cyto = cyto_masks.copy()
            modified_cyto[expand_mask] = relabeled_nuclei[expand_mask]
            nuclei_masks = relabeled_nuclei
            cyto_masks = modified_cyto

        elapsed = time.time() - start_time
        logger.info(
            f"Mask harmonization (nuclei_by_cell_expand): merged {merged_count} nuclei fragments, "
            f"expanded cells by {expanded_voxels} voxels [{elapsed:.2f}s]"
        )

    if gpu_available:
        cp.get_default_memory_pool().free_all_blocks()

    # Handle boundary modes - use GPU-accelerated version if available
    if boundary_mode in ("shave", "reassign"):
        logger.info(f"Applying boundary mode '{boundary_mode}' (GPU)...")
        nuclei_masks, cyto_masks = _apply_boundary_mode_gpu(nuclei_masks, cyto_masks, boundary_mode)

    elif boundary_mode == "expand_cells":
        cyto_masks, expansion = expand_cells_to_nuclei(nuclei_masks, cyto_masks)
        logger.info(f"Cell boundary expansion: {expansion}")

    # Compact labels to a contiguous 1..N range when requested (default). Both masks
    # are remapped through ONE shared LUT so matched nuclei/cyto IDs stay aligned.
    if ensure_sequential:
        labels = np.union1d(np.unique(nuclei_masks), np.unique(cyto_masks))
        labels = labels[labels > 0]
        if labels.size:
            seq_dtype = np.result_type(nuclei_masks.dtype, cyto_masks.dtype, np.int32)
            seq_lut = np.zeros(int(labels.max()) + 1, dtype=seq_dtype)
            seq_lut[labels.astype(np.int64)] = np.arange(1, labels.size + 1, dtype=seq_dtype)
            nuclei_masks = seq_lut[nuclei_masks]
            cyto_masks = seq_lut[cyto_masks]
            logger.info(f"Relabeled masks to sequential IDs: 1-{labels.size}")

    # Observability: report nuclei surviving harmonization so a drop is never silent.
    # Output labels are cell IDs for the nuclei_by_cell* modes, so the distinct-label
    # count reflects post-merge identities; n_nuclei_in is the pre-harmonize count.
    n_nuclei_out = int((np.unique(nuclei_masks) > 0).sum())
    logger.info(
        f"Harmonization nuclei accounting ({relabel_mode}): "
        f"{n_nuclei_in} input nuclei -> {n_nuclei_out} distinct output labels"
    )

    return nuclei_masks, cyto_masks


def expand_cells_to_nuclei(nuclei_masks: np.ndarray, cyto_masks: np.ndarray) -> tuple[np.ndarray, dict[str, int]]:
    """Contain matched nuclei without modifying them or inventing cells for unmatched nuclei.

    Inputs already share label IDs. Only nuclear voxels outside their assigned
    cell change. Neighbor-cell transfers are counted separately from growth into
    background so expansion cannot hide a boundary conflict in an evaluation.
    """
    if nuclei_masks.shape != cyto_masks.shape:
        raise ValueError("Nuclear and cell masks must share a registered grid")
    cells = cyto_masks.astype(np.result_type(nuclei_masks.dtype, cyto_masks.dtype), copy=True)
    present = np.zeros(max(int(nuclei_masks.max()), int(cells.max())) + 1, dtype=bool)
    present[np.unique(cells)] = True
    present[0] = False
    changed_ids: set[int] = set()
    audit = {"added_background_voxels": 0, "reassigned_neighbor_voxels": 0, "unmatched_nuclear_voxels": 0}
    for start in range(0, len(cells), 8):
        n, c = nuclei_masks[start : start + 8], cells[start : start + 8]
        matched = present[n]
        changed = matched & (n != c)
        audit["added_background_voxels"] += int(np.count_nonzero(changed & (c == 0)))
        audit["reassigned_neighbor_voxels"] += int(np.count_nonzero(changed & (c > 0)))
        audit["unmatched_nuclear_voxels"] += int(np.count_nonzero((n > 0) & ~matched))
        changed_ids.update(int(i) for i in np.unique(n[changed]))
        c[changed] = n[changed]
    audit["adjusted_cells"] = len(changed_ids)
    return cells, audit


def _apply_boundary_mode(
    nuclei_masks: np.ndarray,
    cyto_masks: np.ndarray,
    boundary_mode: str,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Apply boundary handling for nuclei that extend outside their matched cells.

    This is the CPU fallback for boundary handling.
    """
    modified_nuclei = nuclei_masks.copy()
    reassigned_count = 0
    removed_count = 0

    nuc_ids = np.unique(nuclei_masks)
    nuc_ids = nuc_ids[nuc_ids > 0]

    for nuc_id in nuc_ids:
        nuc_region = modified_nuclei == nuc_id
        cell_region = cyto_masks == nuc_id

        if cell_region.sum() == 0:
            outside_voxels = nuc_region
        else:
            outside_voxels = nuc_region & ~cell_region

        if outside_voxels.sum() == 0:
            continue

        if boundary_mode == "shave":
            modified_nuclei[outside_voxels] = 0
            removed_count += outside_voxels.sum()
        elif boundary_mode == "reassign":
            # Find neighboring cells and assign to the most common one
            from scipy import ndimage

            dilated = ndimage.binary_dilation(outside_voxels, iterations=1)
            neighbor_mask = dilated & ~outside_voxels & (cyto_masks > 0)

            if neighbor_mask.sum() > 0:
                neighbor_ids = cyto_masks[neighbor_mask]
                unique_neighbors, counts = np.unique(neighbor_ids, return_counts=True)
                best_neighbor = unique_neighbors[counts.argmax()]
                modified_nuclei[outside_voxels] = best_neighbor
                reassigned_count += outside_voxels.sum()
            else:
                modified_nuclei[outside_voxels] = 0
                removed_count += outside_voxels.sum()

    if reassigned_count > 0 or removed_count > 0:
        logger.info(f"Boundary handling: reassigned {reassigned_count}, removed {removed_count} voxels")

    return modified_nuclei, cyto_masks


def _apply_boundary_mode_gpu(
    nuclei_masks: np.ndarray,
    cyto_masks: np.ndarray,
    boundary_mode: str,
) -> tuple[np.ndarray, np.ndarray]:
    """
    GPU-accelerated boundary handling for nuclei extending outside their matched cells.

    This vectorized implementation processes ALL nuclei in parallel instead of
    iterating per-object, providing 10-100x speedup over the CPU version.

    Parameters
    ----------
    nuclei_masks : np.ndarray
        Nuclei segmentation masks (Z, Y, X), already harmonized with cyto_masks
    cyto_masks : np.ndarray
        Cytoplasm segmentation masks (Z, Y, X), with matching IDs
    boundary_mode : str
        Either "shave" (remove outside voxels) or "reassign" (assign to neighbors)

    Returns
    -------
    modified_nuclei : np.ndarray
        Nuclei masks with boundary handling applied
    cyto_masks : np.ndarray
        Unchanged cytoplasm masks
    """
    try:
        import cupy as cp
        import cupyx.scipy.ndimage as cp_ndimage
    except ImportError:
        logger.warning("CuPy not available, falling back to CPU boundary mode")
        return _apply_boundary_mode(nuclei_masks, cyto_masks, boundary_mode)

    start_time = time.time()

    # Transfer to GPU
    nuclei_gpu = cp.asarray(nuclei_masks)
    cyto_gpu = cp.asarray(cyto_masks)

    # Find ALL outside voxels in one operation:
    # A voxel is "outside" if it has a nucleus label but either:
    # - No matching cyto label (cyto == 0 where nucleus > 0), OR
    # - Different cyto label (nucleus_id != cyto_id where both > 0)
    has_nucleus = nuclei_gpu > 0
    has_cyto = cyto_gpu > 0

    # Outside = nucleus exists AND (no cyto OR different cyto ID)
    outside_voxels = has_nucleus & ((~has_cyto) | (nuclei_gpu != cyto_gpu))

    outside_count = int(cp.sum(outside_voxels).get())
    if outside_count == 0:
        logger.info("Boundary handling (GPU): no outside voxels found")
        return nuclei_masks, cyto_masks

    # Initialize counts
    reassigned_count = 0
    removed_count = 0

    if boundary_mode == "shave":
        # Simple: just zero out all outside voxels
        nuclei_gpu[outside_voxels] = 0
        removed_count = outside_count
        reassigned_count = 0

    elif boundary_mode == "reassign":
        # Vectorized neighbor reassignment:
        # 1. Dilate outside voxels to find neighbors
        # 2. For each outside voxel, find the most common neighbor cyto ID
        # 3. Assign outside voxels to their best neighbor

        # Dilate outside region to find potential neighbors
        dilated = cp_ndimage.binary_dilation(outside_voxels, iterations=1)

        # Neighbor region = dilated but not outside, and has cyto
        neighbor_region = dilated & ~outside_voxels & has_cyto

        if cp.sum(neighbor_region).get() == 0:
            # No neighbors found, just shave
            nuclei_gpu[outside_voxels] = 0
            removed_count = outside_count
            reassigned_count = 0
        else:
            # For reassignment, we need to find the best neighbor for each CONNECTED
            # component of outside voxels. This is still somewhat complex, but we can
            # use a simpler heuristic: assign each outside voxel to the nearest cyto ID.

            # Label connected components of outside voxels
            outside_labels, num_components = cp_ndimage.label(outside_voxels)

            if num_components == 0:
                nuclei_gpu[outside_voxels] = 0
                removed_count = outside_count
                reassigned_count = 0
            else:
                # For each component, find the most common neighboring cyto ID
                # using the (component, cyto_id) pair encoding trick

                # Get coordinates and labels for outside voxels
                outside_coords = cp.nonzero(outside_voxels)
                outside_labels[outside_coords]

                # Dilate each outside voxel individually and check cyto neighbors
                # More efficient: use distance transform or iterative dilation

                # Simpler approach: for each outside voxel, sample cyto in 6-neighborhood
                z_idx, y_idx, x_idx = outside_coords
                Z, Y, X = nuclei_gpu.shape

                # Check 6-connected neighbors for cyto values
                neighbor_cyto_values = []

                for dz, dy, dx in [(0, 0, 1), (0, 0, -1), (0, 1, 0), (0, -1, 0), (1, 0, 0), (-1, 0, 0)]:
                    nz = cp.clip(z_idx + dz, 0, Z - 1)
                    ny = cp.clip(y_idx + dy, 0, Y - 1)
                    nx = cp.clip(x_idx + dx, 0, X - 1)
                    neighbor_cyto = cyto_gpu[nz, ny, nx]
                    neighbor_cyto_values.append(neighbor_cyto)

                # Stack and find most common non-zero neighbor for each voxel
                neighbor_stack = cp.stack(neighbor_cyto_values, axis=0)  # (6, N)

                # For each outside voxel, find the mode of its neighbors
                # Use bincount per voxel - but this is still per-voxel
                # Optimization: assign to ANY valid neighbor (simpler, faster)
                # Take the first non-zero neighbor found

                best_neighbor = cp.zeros(len(z_idx), dtype=nuclei_gpu.dtype)
                for i in range(6):
                    # Where we haven't assigned yet and this neighbor is valid
                    unassigned = best_neighbor == 0
                    valid_neighbor = neighbor_stack[i] > 0
                    assign_mask = unassigned & valid_neighbor
                    best_neighbor[assign_mask] = neighbor_stack[i][assign_mask]

                # Apply reassignment
                has_neighbor = best_neighbor > 0
                reassigned_count = int(cp.sum(has_neighbor).get())
                removed_count = outside_count - reassigned_count

                # Create output: start with original, then update
                nuclei_gpu[outside_voxels] = 0  # Clear all outside first

                # Assign those with neighbors
                if reassigned_count > 0:
                    reassign_z = z_idx[has_neighbor]
                    reassign_y = y_idx[has_neighbor]
                    reassign_x = x_idx[has_neighbor]
                    nuclei_gpu[reassign_z, reassign_y, reassign_x] = best_neighbor[has_neighbor]

    # Transfer back to CPU
    modified_nuclei = cp.asnumpy(nuclei_gpu)

    # Clean up GPU memory
    try:
        cp.get_default_memory_pool().free_all_blocks()
    except Exception:
        pass

    elapsed = time.time() - start_time
    logger.info(
        f"Boundary handling (GPU): reassigned {reassigned_count}, removed {removed_count} voxels [{elapsed:.2f}s]"
    )

    return modified_nuclei, cyto_masks


def visualize_roi(
    volume: np.ndarray,
    roi: tuple,
    base_name: str,
    output_dir: Path,
    downsample_factor: int = 1,
    save_binary_mask: bool = False,
    anisotropy_ratio: float = 3.125,
    percentile_low: float = 1.0,
    percentile_high: float = 99.0,
    roi_subvolume: np.ndarray | None = None,
) -> None:
    """
    Create 3-panel visualization of ROI clipping planes.

    Saves PNG image showing Z, Y, and X clipping planes with ROI boundaries
    highlighted in red rectangles. Optionally saves binary mask.

    Parameters
    ----------
    volume : np.ndarray
        Input volume (Z, Y, X) - should be downsampled volume if downsampling used
    roi : tuple
        ROI coordinates (z_min, z_max, y_min, y_max, x_min, x_max) in current volume coordinates
    base_name : str
        Base name for output file
    output_dir : Path
        Output directory (roi_viz subfolder will be created here)
    downsample_factor : int, optional
        Downsample factor for coordinate display (default: 1)
    save_binary_mask : bool, optional
        Whether to save ROI binary mask as TIFF (default: False)
    anisotropy_ratio : float, optional
        Z/XY pixel size ratio for aspect ratio correction (default: 3.125)
    percentile_low : float, optional
        Low percentile for intensity display range (default: 1.0)
    percentile_high : float, optional
        High percentile for intensity display range (default: 99.0)
    roi_subvolume : np.ndarray, optional
        ROI crop subvolume for computing percentile statistics (default: None uses full volume)
        When provided, percentiles are computed on this subvolume for better contrast in ROI region.

    Notes
    -----
    Based on v18 implementation (lines 2502-2680), simplified version with anisotropy support.
    """
    try:
        import matplotlib

        matplotlib.use("Agg")  # Non-interactive backend
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle

        # Create roi_viz subfolder. Use win_safe_path so the mkdir succeeds on
        # Windows when the full path exceeds MAX_PATH (260 chars).
        roi_viz_dir = output_dir / "roi_viz"
        os.makedirs(win_safe_path(roi_viz_dir), exist_ok=True)

        z_min, z_max, y_min, y_max, x_min, x_max = roi

        # Clamp to valid bounds
        z_min = max(0, min(z_min, volume.shape[0] - 1))
        z_max = max(z_min + 1, min(z_max, volume.shape[0]))
        y_min = max(0, min(y_min, volume.shape[1] - 1))
        y_max = max(y_min + 1, min(y_max, volume.shape[1]))
        x_min = max(0, min(x_min, volume.shape[2] - 1))
        x_max = max(x_min + 1, min(x_max, volume.shape[2]))

        # Find mid-planes within ROI
        z_mid = (z_min + z_max) // 2
        y_mid = (y_min + y_max) // 2
        x_mid = (x_min + x_max) // 2

        # Calculate intensity percentiles for better contrast using provided values
        # Use roi_subvolume for percentile calculation if provided (better contrast for nucleus region)
        stats_volume = roi_subvolume if roi_subvolume is not None else volume
        stats_source = "ROI subvolume" if roi_subvolume is not None else "full volume"

        volume_p_low, volume_p_high = _stretch_percentiles(stats_volume, percentile_low, percentile_high)

        # Ensure reasonable range
        if volume_p_high <= volume_p_low:
            volume_p_low = float(stats_volume.min())
            volume_p_high = float(stats_volume.max())

        logger.info(
            f"ROI viz intensity range: [{volume.min()}, {volume.max()}], "
            f"display range (from {stats_source}): percentile=[{percentile_low}, {percentile_high}] -> "
            f"pixel_values=[{volume_p_low:.1f}, {volume_p_high:.1f}]"
        )

        # Create figure
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        # Add title with original coordinates if downsampled
        if downsample_factor > 1:
            fig.suptitle(f"ROI Visualization: {base_name} (downsampled {downsample_factor}x)", fontsize=16)
        else:
            fig.suptitle(f"ROI Visualization: {base_name}", fontsize=16)

        # Z-plane (XY view) - with percentile stretch
        axes[0].imshow(volume[z_mid, :, :], cmap="gray", vmin=volume_p_low, vmax=volume_p_high, aspect="auto")
        axes[0].add_patch(
            Rectangle((x_min, y_min), x_max - x_min, y_max - y_min, fill=False, edgecolor="red", linewidth=2)
        )
        axes[0].set_title(f"Z-plane (z={z_mid * downsample_factor})")
        axes[0].set_xlabel("X")
        axes[0].set_ylabel("Y")

        # Y-plane (XZ view) - with percentile stretch and anisotropy correction
        axes[1].imshow(volume[:, y_mid, :], cmap="gray", vmin=volume_p_low, vmax=volume_p_high, aspect=anisotropy_ratio)
        axes[1].add_patch(
            Rectangle((x_min, z_min), x_max - x_min, z_max - z_min, fill=False, edgecolor="red", linewidth=2)
        )
        axes[1].set_title(f"Y-plane (y={y_mid * downsample_factor})")
        axes[1].set_xlabel("X")
        axes[1].set_ylabel("Z")

        # X-plane (YZ view) - with percentile stretch and anisotropy correction
        axes[2].imshow(volume[:, :, x_mid], cmap="gray", vmin=volume_p_low, vmax=volume_p_high, aspect=anisotropy_ratio)
        axes[2].add_patch(
            Rectangle((y_min, z_min), y_max - y_min, z_max - z_min, fill=False, edgecolor="red", linewidth=2)
        )
        axes[2].set_title(f"X-plane (x={x_mid * downsample_factor})")
        axes[2].set_xlabel("Y")
        axes[2].set_ylabel("Z")

        # Adjust layout and save. matplotlib/Pillow call builtin ``open()``
        # under the hood, which raises ENOENT on Windows for paths over
        # MAX_PATH; route through win_safe_path so CreateFileW gets the
        # extended-length form.
        fig.tight_layout()
        output_path = roi_viz_dir / f"{base_name}_roi_visualization.png"
        fig.savefig(win_safe_path(output_path), dpi=150, bbox_inches="tight", facecolor="white")
        plt.close(fig)

        # Verify file was created
        if safe_path_exists(output_path):
            file_size = os.path.getsize(win_safe_path(output_path))
            if file_size > 1000:  # At least 1KB
                logger.info(f"ROI visualization saved: {output_path} ({file_size} bytes)")
            else:
                logger.warning(f"ROI visualization file too small: {output_path} ({file_size} bytes)")
        else:
            logger.error(f"ROI visualization file not created: {output_path}")

        # Save binary mask if requested
        if save_binary_mask:
            try:
                import tifffile

                binary_mask = np.zeros(volume.shape, dtype=np.uint8)
                binary_mask[z_min:z_max, y_min:y_max, x_min:x_max] = 255
                mask_path = roi_viz_dir / f"{base_name}_roi_binary_mask.tif"
                tifffile.imwrite(win_safe_path(mask_path), binary_mask, compression="zlib", metadata={"axes": "ZYX"})
                logger.info(f"ROI binary mask saved: {mask_path}")
            except Exception as mask_e:
                logger.warning(f"Failed to save ROI binary mask: {mask_e}")

    except Exception as e:
        logger.warning(f"ROI visualization failed: {e}")
        import traceback

        logger.debug(traceback.format_exc())


def _run_merge_detection_and_resegmentation(
    nuclei_masks: np.ndarray,
    volume: np.ndarray,
    *,
    model: Any | None,
    model_cache: tuple | None,
    gpu_device: int | None,
    anisotropy: float,
    output_dir: Path,
    base_name: str,
    merged_volume_threshold: float,
    merged_z_peak_threshold: int,
    merged_score_threshold: float,
    merged_smoothing_sigma: float,
    merged_peak_height_ratio: float,
    merged_peak_prominence_ratio: float,
    merged_peak_distance: int,
    merged_padding: tuple[int, int, int],
    merged_min_overlap_ratio: float,
    reseg_batch_size: int,
    save_analysis: bool,
    save_crops: bool,
    crop_preprocess_kwargs: dict | None = None,
    reseg_eval_kwargs: dict | None = None,
) -> np.ndarray:
    """Detect merged nuclei and split them via targeted 3D-flow re-segmentation (S1).

    Operates on the cropped/preprocessed nuclei ``volume`` and its matching
    (filtered) ``nuclei_masks`` — i.e. before un-cropping/upsampling so that the
    crop coordinates line up. Returns the (possibly updated) mask. All steps are
    GPU-only; on a system without CuPy the detector returns no candidates and
    the mask is returned unchanged.
    """
    from .cellpose_wrapper import eval_3d_flows_for_resegmentation
    from .merge_detection import detect_merged_nuclei_gpu, save_merged_analysis
    from .merge_resegmentation import (
        create_merged_nucleus_crop_gpu,
        integrate_resegmented_results_gpu,
        save_merged_nucleus_crops,
    )
    from .percentile_stretch import preprocess_merged_nucleus_crop

    merged_nuclei = detect_merged_nuclei_gpu(
        volume,
        nuclei_masks,
        merged_volume_threshold=merged_volume_threshold,
        merged_z_peak_threshold=merged_z_peak_threshold,
        merged_score_threshold=merged_score_threshold,
        merged_smoothing_sigma=merged_smoothing_sigma,
        merged_peak_height_ratio=merged_peak_height_ratio,
        merged_peak_prominence_ratio=merged_peak_prominence_ratio,
        merged_peak_distance=merged_peak_distance,
    )
    if not merged_nuclei:
        logger.info("Merge detection: no merged nuclei found; skipping re-segmentation")
        return nuclei_masks

    logger.info(f"Merge detection: found {len(merged_nuclei)} merged nuclei -> re-segmenting")

    # Re-segmentation needs a nuclei model. Primary inference already returned
    # its borrowed model to the pool, so re-borrow one here unless the caller
    # still holds a directly-supplied model.
    reseg_model = model if model is not None else _borrow_model_from_pool(model_cache, gpu_device, "nuclei")
    if reseg_model is None:
        logger.warning("Merge re-segmentation skipped: no nuclei model available to re-segment crops")
        return nuclei_masks
    borrowed = reseg_model is not model

    n_split = n_no_fragments = n_eval_failed = n_crop_failed = 0
    try:
        new_id_start = int(nuclei_masks.max()) + 1
        for merged_info in merged_nuclei:
            volume_crop, binary_mask_crop, crop_coords = create_merged_nucleus_crop_gpu(
                volume, nuclei_masks, merged_info, padding=merged_padding
            )
            if volume_crop is None or crop_coords is None:
                # create_merged_nucleus_crop_gpu returns (None, None, None) from
                # a bare except that also catches a missing CuPy, so this is
                # counted rather than skipped in silence.
                n_crop_failed += 1
                continue

            crop_preprocessed = preprocess_merged_nucleus_crop(
                volume_crop,
                gpu_device=gpu_device,
                **(crop_preprocess_kwargs or {}),
            )

            try:
                split_masks, _flows, _styles = eval_3d_flows_for_resegmentation(
                    reseg_model,
                    crop_preprocessed,
                    batch_size=reseg_batch_size,
                    anisotropy=anisotropy,
                    gpu_device=gpu_device,
                    # The seg_reseg_* settings. Without these the pipeline ran
                    # the eval function's own defaults, so a reviewer who found
                    # values that split an object and wrote them to the CSV got
                    # nothing here -- the settings existed and were ignored.
                    **(reseg_eval_kwargs or {}),
                )
                del _flows, _styles
            except Exception as reseg_e:
                logger.warning(f"Re-segmentation of object {merged_info.get('obj_id')} failed: {reseg_e}")
                n_eval_failed += 1
                continue

            nuclei_masks, new_ids = integrate_resegmented_results_gpu(
                nuclei_masks,
                split_masks,
                crop_coords,
                merged_info["obj_id"],
                new_id_start,
                merged_min_overlap_ratio=merged_min_overlap_ratio,
            )
            merged_info["new_object_ids"] = new_ids
            if new_ids:
                n_split += 1
            else:
                # Not an error, and not nothing: the object was flagged as
                # merged and came back whole. Counted so a run cannot report
                # "found N merged nuclei" and quietly split none of them.
                n_no_fragments += 1
            new_id_start = int(nuclei_masks.max()) + 1

            if save_crops:
                save_merged_nucleus_crops(
                    volume_crop,
                    binary_mask_crop,
                    merged_info,
                    base_name,
                    str(output_dir),
                    split_mask=split_masks,
                    final_object_ids=new_ids,
                    preprocessed_crop=crop_preprocessed,
                    save_merged_crops=True,
                    merged_volume_threshold=merged_volume_threshold,
                    merged_z_peak_threshold=merged_z_peak_threshold,
                    merged_score_threshold=merged_score_threshold,
                    merged_smoothing_sigma=merged_smoothing_sigma,
                    merged_padding=merged_padding,
                )
    finally:
        if borrowed:
            _return_model_to_pool(model_cache, gpu_device, "nuclei", reseg_model)

    summary = (
        f"Merge re-segmentation: {n_split} of {len(merged_nuclei)} detected object(s) split "
        f"(no fragments: {n_no_fragments}, crop failed: {n_crop_failed}, eval failed: {n_eval_failed})"
    )
    if n_split:
        logger.info(summary)
    else:
        # Every layer below returns an empty result from an except that also
        # catches a missing CuPy, so "detected N, split none" is indistinguishable
        # from "the GPU stack is absent" unless it is said out loud.
        logger.warning(
            f"{summary}. Merge detection flagged objects but none were split -- check that cupy and "
            f"cellpose are installed and that seg_reseg_* settings are permissive enough "
            f"(eval settings used: {reseg_eval_kwargs or 'defaults'})"
        )

    if save_analysis:
        save_merged_analysis(merged_nuclei, str(output_dir), base_name, save_merged_analysis=True)

    return nuclei_masks


def _output_stems(
    raw_path: str | Path, nuclei_input_path: Path, cyto_input_path: Path | None
) -> tuple[str, str | None]:
    """Mask filename stems: each input's stem with the scene of a scene folder, channel and timepoint kept."""
    raw_path_obj = Path(raw_path)
    scene_folder_name = raw_path_obj.name if raw_path_obj.is_dir() else raw_path_obj.stem
    scene_match = re.search(r"_[Ss](\d+)$", scene_folder_name)

    def stem_of(path: Path) -> str:
        stem_raw = path.stem
        channel_match = re.search(r"(_C\d+)(?:_T\d+)?$", stem_raw)
        channel_suffix = channel_match.group(1) if channel_match else ""
        tp_match = re.search(r"(_T\d+)$", stem_raw)
        timepoint_suffix = tp_match.group(1) if tp_match else ""
        stem = re.sub(r"(_C\d+(_T\d+)?|_T\d+)$", "", stem_raw)
        if scene_match and not re.search(r"_[Ss]\d+", stem):
            stem = stem + scene_match.group(0)
        return stem + channel_suffix + timepoint_suffix

    return stem_of(nuclei_input_path), (stem_of(cyto_input_path) if cyto_input_path is not None else None)


def _mask_metadata_name(raw_path: str | Path, source_path: Path | None) -> tuple[Path, str]:
    """The (scene folder, base name) run_segmentation saves a compartment's mask metadata under."""
    raw_path_obj = Path(raw_path)
    scene_folder_name = raw_path_obj.name if raw_path_obj.is_dir() else raw_path_obj.stem
    if source_path:
        raw_stem = source_path.stem
        channel_match = re.search(r"(_C\d+)(?:_T\d+)?$", raw_stem)
        channel_suffix = channel_match.group(1) if channel_match else ""
        tp_match = re.search(r"(_T\d+)$", raw_stem)
        timepoint_suffix = tp_match.group(1) if tp_match else ""
        base_name = re.sub(r"_C\d+(_T\d+)?$", "", raw_stem)
    else:
        base_name = Path(raw_path).stem
        channel_suffix = timepoint_suffix = ""
    scene_match = re.search(r"_[Ss](\d+)$", scene_folder_name)
    if scene_match and not re.search(r"_[Ss]\d+", base_name):
        base_name = base_name + scene_match.group(0)
    return Path(scene_folder_name), base_name + channel_suffix + timepoint_suffix


def _roi_viz_every_n(params: dict[str, Any]) -> int:
    """seg_roi_viz_every_n, with a blank or non-numeric cell meaning the registered default (10).

    The in-RAM ROI step read it with a bare int() AFTER the ROI was set, so a blank cell raised inside the
    step's try: its except skipped the preprocessing and crop, while the paste-back still used the ROI.
    """
    return int(get_param(params, "seg_roi_viz_every_n", 10))


def _ooc_config(
    params: dict[str, Any],
    *,
    nuclei: ooc.Compartment,
    run_nuclei: bool,
    cell: ooc.Compartment | None,
    merge_fragments: bool,
    model_cache: tuple | None,
    gpu_device: int | None,
    **settings: Any,
) -> ooc.Config:
    """The out-of-core run's settings, from the values run_segmentation has parsed."""
    # fragment merge / hot-speck rejection only act when their own parameters are on (apply_fragment_merge)
    merge_active = bool(merge_fragments) and bool(get_param(params, "seg_merge_fragments", False))
    reject_hot_specks = bool(merge_fragments) and bool(get_param(params, "seg_reject_hot_specks", False))
    # run_segmentation's two-GPU split builds the cell composite before the nuclei eval normalises the nuclei input
    split = (
        compartment_split_allowed(params)
        and cell is not None
        and model_cache is not None
        and gpu_device is not None
        and any(k >= 0 and k != gpu_device for k in model_cache[1])
    )
    # The in-RAM ROI step reads the channel index with int() inside its try block. One that is not an integer
    # (a blank CSV cell) fails the step, and the run proceeds without an ROI. Reproduce that instead of failing.
    try:
        roi_channel = int(params.get("seg_roi_source_channel_index", "0"))
    except ValueError as e:
        roi_channel = 0
        if settings.get("roi_enable"):
            logger.warning(f"ROI detection failed: {e}; proceeding without ROI")
            settings["roi_enable"] = False
    roi_viz_every_n = _roi_viz_every_n(params)
    return ooc.Config(
        tile_grid=band_run3d.tile_grid_of(params),
        tile_grid_halo=band_run3d.tile_grid_halo_of(params),
        nuclei_stretch=nuclei.stretch,
        nuclei=nuclei if run_nuclei else None,
        cell=cell,
        merge_fragments=merge_active,
        reject_hot_specks=reject_hot_specks,
        fix_plane_bleed=bool(get_param(params, "seg_fix_plane_bleed", False)),
        mitotic_correction=bool(get_param(params, "seg_mitotic_correction", False)),
        roi_source=params.get("seg_roi_source", "channel"),
        roi_source_channel_index=roi_channel,
        roi_viz_every_n=roi_viz_every_n,
        composite_before_nuclei_eval=bool(split),
        nuclei_method=nuclei.method,
        roi_extend_dim_edges=bool(get_param(params, "seg_roi_extend_dim_edges", True)),
        **settings,
    )


def _run_segmentation_ooc(
    *,
    params: dict[str, Any],
    raw_path: str,
    project_root: Path,
    output_dir_override: str | None,
    nuclei_input_path: Path,
    nuclei_override_path: Path | None,
    cyto_input_path: Path | None,
    cyto_override_path: Path | None,
    nuclei_channel: int,
    cyto_channel: int,
    nuclei_cp_model: Any,
    cyto_cp_model: Any,
    model_cache: tuple | None,
    gpu_device: int | None,
    is_single_z: bool,
    merge_fragments: bool,
    config: ooc.Config,
    perf_tags: dict[str, str] | None = None,
) -> tuple[Any, Any, str, str | None]:
    """run_segmentation with seg_memfix ``ooc``: the same masks, as :class:`ooc.OocMasks` (see bfs2/segmentation/ooc.py)."""
    if is_single_z:
        raise ooc.OocNotSupported("seg_memfix ooc segments 3-D stacks; this input has a single z plane. Drop ooc.")
    ooc.check_supported(config)

    def _channel_from_path(p: Path | None, default: int) -> int:
        if p is None:
            return default
        m = re.search(r"_C(\d+)(?:_T\d+)?$", Path(p).stem)
        return int(m.group(1)) if m else default

    nuc_ch_idx = _channel_from_path(nuclei_override_path, nuclei_channel)
    cyto_ch_idx = _channel_from_path(cyto_override_path, cyto_channel) if config.cell is not None else None
    roi_parent = nuclei_override_path.parent if nuclei_override_path else None
    ref_stem = nuclei_override_path.stem if nuclei_override_path else ""
    tp_match = re.search(r"(_T\d+)$", ref_stem)
    tp_token = tp_match.group(1) if tp_match else ""
    ref_base = re.sub(r"_C\d+(?:_T\d+)?$", "", ref_stem)

    def roi_volume_for(raw_n: Any, raw_c: Any, load_sibling: Any) -> tuple[Any, list[Any] | None]:
        """run_segmentation's resolve_roi_detection_volume call, on the scratch copies."""

        def discover() -> list[int]:
            if roi_parent is None or not roi_parent.is_dir():
                return sorted({nuc_ch_idx} | ({cyto_ch_idx} if cyto_ch_idx is not None else set()))
            found = set()
            for f in roi_parent.iterdir():
                if f.suffix.lower() in (".tif", ".tiff"):
                    c = sibling_channel_index(f.stem, ref_base, tp_token)
                    if c is not None:
                        found.add(c)
            return sorted(found)

        def load(idx: int) -> Any:
            if roi_parent is None or not roi_parent.is_dir():
                return None
            for f in roi_parent.iterdir():
                if f.suffix.lower() in (".tif", ".tiff") and sibling_channel_index(f.stem, ref_base, tp_token) == idx:
                    return load_sibling(f)
            return None

        vol, _suffix, z_extra = resolve_roi_detection_volume(
            roi_source=config.roi_source,
            roi_source_channel_index=config.roi_source_channel_index,
            brightfield_channel=int(params.get("seg_brightfield_channel", "0")),
            nuclei_ch_idx=nuc_ch_idx,
            nuclei_vol=raw_n,
            cyto_ch_idx=cyto_ch_idx,
            cyto_vol=raw_c,
            load_channel_volume=load,
            discover_channel_indices=discover,
        )
        return vol, z_extra

    # run_segmentation's two-GPU split runs the cell eval on the first other device with a cyto model
    cyto_device = gpu_device
    if config.composite_before_nuclei_eval and model_cache is not None:
        cyto_device = sorted(k for k in model_cache[1] if k >= 0 and k != gpu_device)[0]

    @contextlib.contextmanager
    def lease(role: str) -> Iterator[Any]:
        """One compartment's model, borrowed from the pool for its eval only (as run_segmentation does)."""
        device = cyto_device if role == "cyto" else gpu_device
        given = cyto_cp_model if role == "cyto" else nuclei_cp_model
        model = given
        if model is None and model_cache is not None:
            model = _borrow_model_from_pool(model_cache, device, role)
        if model is None:
            raise RuntimeError(f"No {role} Cellpose model available for device {device} (seg_memfix ooc)")
        try:
            with bind_gpu_device(device), network_progress.scope("cells" if role == "cyto" else "nuclei"):
                yield model
        finally:
            if given is None:
                _return_model_to_pool(model_cache, device, role, model)

    tags: dict[str, Any] = perf_tags or {}  # performance_timer's scene / timepoint metadata
    prefer = Path(output_dir_override) if output_dir_override else project_root
    with bind_gpu_device(gpu_device):
        nuclei_masks, cyto_masks, info = ooc.run(
            config,
            nuclei_path=nuclei_input_path,
            cyto_path=cyto_input_path,
            models=lease,
            roi_volume_for=roi_volume_for,
            prefer_dir=prefer,
            timer=lambda stage, **kw: performance_timer(stage, **tags, **kw),
            merge_nuclei=(lambda m: apply_fragment_merge(m, params, "nuclei")) if config.merge_fragments else None,
        )
    roi = tuple(info["roi"]) if info.get("roi") is not None else None
    for role, masks, source in (
        ("nuclei", nuclei_masks, nuclei_override_path),
        ("cyto", cyto_masks, cyto_override_path or nuclei_override_path),
    ):
        if masks is not None:
            folder, base_name = _mask_metadata_name(raw_path, source)
            save_segmentation_metadata(
                project_root / folder,
                base_name,
                f"_{role}_3d_flows_masks",
                original_shape=masks.shape,
                downsample=config.downsample,
                roi=roi,
            )
    nuclei_stem, cyto_stem = _output_stems(raw_path, nuclei_input_path, cyto_input_path)
    return nuclei_masks, cyto_masks, nuclei_stem, cyto_stem


def _stitch_threshold_param(params: dict[str, str], key: str) -> float:
    """``seg_*_stitch_threshold`` as a float: blank keeps Cellpose's 0.5, anything unparseable raises.

    ``get_param`` would turn ``"0,25"`` into the default without a word, and a batch would then
    finish with masks the CSV does not describe; a blank cell is the only silent fall-back here.
    """
    raw = str(params.get(key, "")).strip()
    if raw == "":
        return 0.5
    try:
        return float(raw)
    except ValueError:
        raise ValueError(
            f"{key}={raw!r} is not a number. Use a value between 0 and 1 (Cellpose's default is 0.5) "
            f"or leave the cell blank."
        ) from None


def run_segmentation(
    raw_path: str,
    project_root: str | Path,
    params: dict[str, str],
    nuclei_channel: int = 0,
    cyto_channel: int = 1,
    scene_idx: int | None = None,
    nuclei_input_override: str | Path | None = None,
    cyto_input_override: str | Path | None = None,
    debug_mode: bool = False,
    nuclei_cp_model: Any | None = None,
    cyto_cp_model: Any | None = None,
    gpu_device: int | None = None,
    output_dir_override: str | None = None,
    model_cache: tuple | None = None,
    merge_fragments: bool = False,
    fragment_merge_intensity_path: str | Path | None = None,
) -> tuple[np.ndarray | None, np.ndarray | None, str, str | None]:
    """
    Execute segmentation with smart input selection.

    Parameters
    ----------
    raw_path : str
        Path to raw image file or directory
    project_root : str
        Project root directory
    params : Dict[str, str]
        Segmentation parameters from CSV
    nuclei_channel : int, optional
        Nuclei channel index (default: 0)
    cyto_channel : int, optional
        Cytoplasm channel index (default: 1)
    scene_idx : int, optional
        Scene index to process (if None, uses first scene)
    nuclei_input_override : str or Path, optional
        Explicit path to nuclei input volume. When provided, bypasses auto-selection.
    cyto_input_override : str or Path, optional
        Explicit path to cytoplasm input volume. When provided, bypasses auto-selection.
    nuclei_cp_model : CellposeModel, optional
        Pre-loaded nuclei Cellpose model. If provided, skips model loading.
        Use for batch processing to avoid reloading model for each file.
    cyto_cp_model : CellposeModel, optional
        Pre-loaded cytoplasm Cellpose model. If provided, skips model loading.
        Use for batch processing to avoid reloading model for each file.
    output_dir_override : str, optional
        Explicit output directory. When provided, used instead of computing
        from project_root/scene_folder_name. Ensures intermediate files
        (PreprocessCrops, roi_viz) go to the same directory as final masks.
    merge_fragments : bool, optional
        Run :func:`apply_fragment_merge` on the nuclei masks BEFORE nuclei/cyto
        harmonization, so harmonization pairs the final nuclei. Without a cyto
        channel it runs just before returning, where callers used to run it.
    fragment_merge_intensity_path : str or Path, optional
        Intensity image for the merge's hot-speck filter.

    Returns
    -------
    nuclei_masks : np.ndarray or None
        Segmented nuclei (Z, Y, X), or None if seg_run_nuclei=False
    cyto_masks : np.ndarray or None
        Segmented cytoplasm (Z, Y, X), or None if seg_run_cyto=False
    nuclei_stem : str
        Filename stem for nuclei output (e.g., "image_S0_C1_T0001")
    cyto_stem : str or None
        Filename stem for cytoplasm output (e.g., "image_S0_C0_T0001"), or None if cyto not run

    Raises
    ------
    FileNotFoundError
        If input path doesn't exist
    ValueError
        If parameters are invalid
    """
    memfix.configure(params)
    if memfix.enabled("alloc"):
        ensure_expandable_segments()
    # seg_memfix "ooc": every volume-sized array on a scratch disk (bfs2/segmentation/ooc.py); the masks come back
    # as OocMasks, which save_segmentation_results streams to the TIFF page by page.
    ooc_mode = memfix.enabled("ooc")
    # seg_tile_grid "anchored": Cellpose's 3-D flows tiles on a lattice at absolute coordinates (band_run3d);
    # seg_tile_grid_halo: the output region grows by the dynamics halo, over real context from the whole volume
    tile_grid = band_run3d.tile_grid_of(params)
    n_planes = tiff_plane_count(nuclei_input_override)
    params = {**params, **single_plane_method_updates(params, nuclei_input_override)}
    tile_grid_halo = band_run3d.tile_grid_halo_of(params)
    project_root = Path(project_root)

    nuclei_merge_done = False

    def _merge_nuclei(masks):
        # Runs at most once: before harmonization when that runs, else before return. The plane-bleed fix goes
        # first, so the fragment merge and harmonization judge nuclei that own their voxels.
        nonlocal nuclei_merge_done
        if nuclei_merge_done:
            return masks
        nuclei_merge_done = True
        if get_param(params, "seg_mitotic_correction", False):  # includes the plane-bleed fix
            masks = apply_mitotic_correction(masks, params, "nuclei", intensity_path=fragment_merge_intensity_path)
        else:
            masks = apply_plane_bleed_fix(masks, params, "nuclei")
        if not merge_fragments:
            return masks
        return apply_fragment_merge(masks, params, "nuclei", intensity_path=fragment_merge_intensity_path)

    # Parse parameters
    use_denoised = params.get("seg_use_denoised", "True").lower() == "true"
    use_raw = params.get("seg_use_raw", "False").lower() == "true"
    nuclei_model = params.get("seg_model_nuc", "")
    cyto_model = params.get("seg_model_cyto", "")
    run_nuclei = params.get("seg_run_nuclei", "True").lower() == "true"
    run_cyto = params.get("seg_run_cyto", "True").lower() == "true"
    # `seg_method` is a migrate-DELETED duplicate of `seg_nuclei_method`, so a
    # migrated project CSV carries only the canonical key. Reading `seg_method`
    # alone therefore fell through to the "2d_stitched" default and ran 2D+
    # stitching for every project configured as 3d_flows -- silently, and with
    # different object counts (150 vs 168 on one real lattice timepoint).
    # `select_compartment_preproc_prefix` already encodes this precedence; use it.
    seg_method, _ = select_compartment_preproc_prefix(params, "nuclei")
    downsample = int(params.get("seg_downsample", "2"))

    # ROI parameters
    roi_enable = params.get("seg_roi_enable", "True").lower() == "true"
    roi_method = params.get("seg_roi_threshold_method", "percentile")
    roi_percentile = float(params.get("seg_roi_percentile_value", "95.0"))
    roi_padding_str = params.get("seg_roi_padding", "5,8,8")
    _padding_parts = tuple(int(x.strip()) for x in roi_padding_str.split(","))
    if len(_padding_parts) != 3 or any(v < 0 for v in _padding_parts):
        raise ValueError(
            f"seg_roi_padding must be three non-negative comma-separated integers (z,y,x); got "
            f"{roi_padding_str!r}, which parsed to {list(_padding_parts)}. Example: 5,8,8. "
            f"A negative component can invert an ROI range, and the ROI block's except would then "
            f"quietly fall back to processing the full volume."
        )
    # Rebuilt element-wise so the length is part of the type: a generator gives
    # tuple[int, ...], and detect_roi_smart's padding is a 3-tuple. Before this
    # check a malformed CSV value reached ROI detection unnoticed.
    roi_padding: tuple[int, int, int] = (_padding_parts[0], _padding_parts[1], _padding_parts[2])
    roi_min_component_size = int(params.get("seg_roi_min_size", "5000"))
    roi_top_z_include_margin = int(params.get("seg_roi_top_z_include_margin", "2"))
    # Multi-ROI (H5): when enabled, detect all spatially-separated colonies and crop
    # to the union ROI that encloses them, so every colony is segmented rather than
    # only the single dominant component detect_roi_smart would return. Empty-safe.
    multi_roi_enable = get_param(params, "seg_multi_roi_enable", False)
    multi_roi_max_components = get_param(params, "seg_multi_roi_max_components", 4)
    multi_roi_open_radius = get_param(params, "seg_multi_roi_open_radius", 1)
    # WPS-M-SEG1: GPU toggle for ROI detection. detect_roi_smart /
    # detect_multi_roi_smart both accept gpu_roi_detection (default True), so this
    # is a no-op at the current default and only disables the GPU path when set
    # False. Empty-safe via get_param.
    gpu_roi_detection = get_param(params, "seg_gpu_roi", True)
    # seg_roi_timeout seconds (0 = no limit) for ROI detection; past it, seg_skip_roi_if_slow segments the whole
    # volume instead of waiting for the remaining stages (the CPU 3-D components can take over an hour).
    roi_timeout = float(get_param(params, "seg_roi_timeout", 0.0))
    if not math.isfinite(roi_timeout):
        raise ValueError(
            f"seg_roi_timeout must be a finite number of seconds (0 = no limit); got {params.get('seg_roi_timeout')!r}"
        )
    skip_roi_if_slow = bool(get_param(params, "seg_skip_roi_if_slow", True))
    roi_extend_dim_edges = bool(get_param(params, "seg_roi_extend_dim_edges", True))

    # Filtering parameters
    enable_filtering = params.get("seg_obj_filtering", "False").lower() == "true"
    min_z_slices = int(params.get("seg_min_z_slices", "4"))
    min_volume = int(params.get("seg_min_object_volume", "5000"))
    # WPS-M-SEG1: GPU toggle for object filtering. filter_single_slice_objects
    # accepts use_gpu (default True); no-op at the current default, only disables
    # the GPU path when set False. Empty-safe via get_param.
    use_gpu_filtering = get_param(params, "seg_use_gpu_filtering", True)

    # Cellpose parameters - Nuclei-specific
    nuclei_flow_threshold = float(params.get("seg_nuclei_flow_threshold", "0.0"))
    nuclei_cellprob_threshold = float(params.get("seg_nuclei_cellprob_threshold", "0.0"))
    # Anisotropic flow smoothing: separate Z and XY sigmas to fix ring artifacts
    # Use list for anisotropic, scalar for isotropic, 0 for no smoothing
    nuclei_flow3D_smooth_z = float(params.get("seg_nuclei_flow3d_smooth_z", "3.0"))
    nuclei_flow3D_smooth_xy = float(params.get("seg_nuclei_flow3d_smooth_xy", "0.0"))
    if nuclei_flow3D_smooth_z == 0 and nuclei_flow3D_smooth_xy == 0:
        # Scalar 0 / isotropic value OR a per-axis [z, y, x] list.
        nuclei_flow3D_smooth: float | list[float] = 0  # No smoothing
    elif nuclei_flow3D_smooth_z == nuclei_flow3D_smooth_xy:
        nuclei_flow3D_smooth = nuclei_flow3D_smooth_z  # Isotropic (scalar)
    else:
        nuclei_flow3D_smooth = [
            nuclei_flow3D_smooth_z,
            nuclei_flow3D_smooth_xy,
            nuclei_flow3D_smooth_xy,
        ]  # Anisotropic [z, y, x]
    nuclei_min_size = int(params.get("seg_nuclei_min_size", "1000"))
    nuclei_stitch_threshold = _stitch_threshold_param(params, "seg_nuclei_stitch_threshold")

    # Cellpose parameters - Cell/Cyto-specific
    cell_flow_threshold = float(params.get("seg_cell_flow_threshold", "0.0"))
    cell_cellprob_threshold = float(params.get("seg_cell_cellprob_threshold", "0.0"))
    # Anisotropic flow smoothing: separate Z and XY sigmas to fix ring artifacts
    # Use list for anisotropic, scalar for isotropic, 0 for no smoothing
    cell_flow3D_smooth_z = float(params.get("seg_cell_flow3d_smooth_z", "3.0"))
    cell_flow3D_smooth_xy = float(params.get("seg_cell_flow3d_smooth_xy", "0.0"))
    if cell_flow3D_smooth_z == 0 and cell_flow3D_smooth_xy == 0:
        # Scalar 0 / isotropic value OR a per-axis [z, y, x] list.
        cell_flow3D_smooth: float | list[float] = 0  # No smoothing
    elif cell_flow3D_smooth_z == cell_flow3D_smooth_xy:
        cell_flow3D_smooth = cell_flow3D_smooth_z  # Isotropic (scalar)
    else:
        cell_flow3D_smooth = [
            cell_flow3D_smooth_z,
            cell_flow3D_smooth_xy,
            cell_flow3D_smooth_xy,
        ]  # Anisotropic [z, y, x]
    cell_min_size = int(params.get("seg_cell_min_size", "2000"))
    cell_stitch_threshold = _stitch_threshold_param(params, "seg_cell_stitch_threshold")

    # Cellpose advanced parameters - Nuclei-specific (normalize and niter)
    nuclei_normalize = params.get("seg_nuclei_normalize", "True").lower() == "true"
    nuclei_niter = int(params.get("seg_nuclei_niter", "0"))

    # Cellpose advanced parameters - Cell/Cyto-specific (normalize and niter)
    cell_normalize = params.get("seg_cell_normalize", "True").lower() == "true"
    cell_niter = int(params.get("seg_cell_niter", "0"))

    # Shared Cellpose parameters
    batch_size = int(params.get("seg_batch_size", "32"))
    # Check for anisotropy override
    anisotropy_override_raw = params.get("seg_anisotropy_override", "false")
    anisotropy_override = anisotropy_override_raw.lower() == "true"
    logger.info(f"Anisotropy override check: raw='{anisotropy_override_raw}', parsed={anisotropy_override}")
    if anisotropy_override:
        anisotropy = float(params.get("seg_anisotropy_override_value", "1.0"))
        logger.info(f"Using explicit anisotropy override: {anisotropy}")
    else:
        # Hard-require anisotropy_ratio — wrong values silently corrupt Cellpose
        # 3D segmentation. Centralized resolver raises ValueError with an
        # actionable error message when the pipeline can't determine sampling.
        from bfs2.config.voxel_sampling import resolve_anisotropy_ratio

        anisotropy = resolve_anisotropy_ratio(params, n_planes=n_planes)
        single = " (single plane: no Z spacing to apply)" if n_planes == 1 else ""
        logger.info(f"Using metadata anisotropy ratio: {anisotropy}{single}")

    # Preprocessing parameters - 3D Flows
    flow_preprocess_enable = params.get("seg_flow_enable_percentile_stretch", "True").lower() == "true"
    flow_stretch_method = params.get("seg_flow_stretch_method", "percentile")
    flow_percentile_low = float(params.get("seg_flow_percentile_low", "1.0"))
    flow_percentile_high = float(params.get("seg_flow_percentile_high", "90.0"))
    flow_norm3d = params.get("seg_flow_norm3d", "True").lower() == "true"
    flow_invert = params.get("seg_flow_invert", "False").lower() == "true"
    flow_smooth_radius = float(params.get("seg_flow_smooth_radius", "0"))
    flow_sharpen_radius = float(params.get("seg_flow_sharpen_radius", "0"))
    flow_noise_floor_enable = params.get("seg_flow_noise_floor_enable", "False").lower() == "true"
    flow_noise_floor_scale = float(params.get("seg_flow_noise_floor_scale", "2.0"))
    flow_noise_floor_min = float(params.get("seg_flow_noise_floor_min", "0"))

    # Preprocessing parameters - 2D Stitched
    stitch_preprocess_enable = params.get("seg_stitch_enable_percentile_stretch", "True").lower() == "true"
    stitch_stretch_method = params.get("seg_stitch_stretch_method", "percentile")
    stitch_percentile_low = float(params.get("seg_stitch_percentile_low", "1.0"))
    stitch_percentile_high = float(params.get("seg_stitch_percentile_high", "90.0"))
    stitch_norm3d = params.get("seg_stitch_norm3d", "True").lower() == "true"
    stitch_invert = params.get("seg_stitch_invert", "False").lower() == "true"
    stitch_smooth_radius = float(params.get("seg_stitch_smooth_radius", "0"))
    stitch_sharpen_radius = float(params.get("seg_stitch_sharpen_radius", "0"))
    stitch_noise_floor_enable = params.get("seg_stitch_noise_floor_enable", "False").lower() == "true"
    stitch_noise_floor_scale = float(params.get("seg_stitch_noise_floor_scale", "2.0"))
    stitch_noise_floor_min = float(params.get("seg_stitch_noise_floor_min", "0"))

    # Cell/Cyto preprocessing parameters (H4). The cyto channel has its own
    # segmentation method (seg_cell_method) and its own preprocessing prefix
    # (seg_cell_stitch_* / seg_cell_flow_*); it must NOT silently reuse the nuclei
    # seg_method / seg_stitch_* / seg_flow_* values. Reads fall back to the matching
    # nuclei-prefix value so behavior is unchanged for CSVs that don't carry the
    # cell-preprocessing keys yet (those keys are registered separately).
    cell_method, _cell_prefix = select_compartment_preproc_prefix(params, "cell")
    cell_preprocess_enable = (
        str(params.get(f"{_cell_prefix}enable_percentile_stretch", "")).lower() == "true"
        if f"{_cell_prefix}enable_percentile_stretch" in params
        and params.get(f"{_cell_prefix}enable_percentile_stretch", "") != ""
        else (stitch_preprocess_enable if cell_method == "2d_stitched" else flow_preprocess_enable)
    )
    _nuc_fallback = stitch_stretch_method if cell_method == "2d_stitched" else flow_stretch_method
    cell_stretch_method = params.get(f"{_cell_prefix}stretch_method", _nuc_fallback) or _nuc_fallback
    cell_percentile_low = float(
        get_param(
            params,
            f"{_cell_prefix}percentile_low",
            stitch_percentile_low if cell_method == "2d_stitched" else flow_percentile_low,
        )
    )
    cell_percentile_high = float(
        get_param(
            params,
            f"{_cell_prefix}percentile_high",
            stitch_percentile_high if cell_method == "2d_stitched" else flow_percentile_high,
        )
    )
    cell_norm3d = get_param(
        params, f"{_cell_prefix}norm3d", stitch_norm3d if cell_method == "2d_stitched" else flow_norm3d
    )
    cell_invert = get_param(
        params, f"{_cell_prefix}invert", stitch_invert if cell_method == "2d_stitched" else flow_invert
    )
    cell_smooth_radius = float(
        get_param(
            params,
            f"{_cell_prefix}smooth_radius",
            stitch_smooth_radius if cell_method == "2d_stitched" else flow_smooth_radius,
        )
    )
    cell_sharpen_radius = float(
        get_param(
            params,
            f"{_cell_prefix}sharpen_radius",
            stitch_sharpen_radius if cell_method == "2d_stitched" else flow_sharpen_radius,
        )
    )
    cell_noise_floor_enable = get_param(
        params,
        f"{_cell_prefix}noise_floor_enable",
        stitch_noise_floor_enable if cell_method == "2d_stitched" else flow_noise_floor_enable,
    )
    nuclei_noise_floor = stitch_noise_floor_enable if seg_method == "2d_stitched" else flow_noise_floor_enable
    if tile_grid == "anchored" and ((run_nuclei and nuclei_noise_floor) or (run_cyto and cell_noise_floor_enable)):
        raise ValueError(
            "seg_tile_grid=anchored makes every input statistic independent of the ROI box, and the noise floor is "
            "measured outside the box. Turn the noise floor off (seg_*_noise_floor_enable), or set seg_tile_grid=cellpose."
        )
    cell_noise_floor_scale = float(
        get_param(
            params,
            f"{_cell_prefix}noise_floor_scale",
            stitch_noise_floor_scale if cell_method == "2d_stitched" else flow_noise_floor_scale,
        )
    )
    cell_noise_floor_min = float(
        get_param(
            params,
            f"{_cell_prefix}noise_floor_min",
            stitch_noise_floor_min if cell_method == "2d_stitched" else flow_noise_floor_min,
        )
    )

    # Debug output parameters
    save_preprocess_crops = params.get("seg_save_preprocess_crops", "False").lower() == "true"
    save_preprocess_seg_crops = params.get("seg_save_preprocess_seg_crops", "False").lower() == "true"
    # Empty-safe read (H3): a present-but-empty "" must not crash/disable; get_param
    # returns the default when the key is missing OR the value is blank.
    load_from_seg_crops = get_param(params, "seg_load_from_seg_crops", False)
    logger.info(f"seg_load_from_seg_crops param: parsed={load_from_seg_crops}")

    # Mask harmonization parameters
    # Canonicalize the stretch-method display strings and gather the min/max +
    # tile-norm kwargs per prefix (cell falls back to the matching nuclei value).
    stitch_stretch_method = _canonical_stretch_method(stitch_stretch_method)
    flow_stretch_method = _canonical_stretch_method(flow_stretch_method)
    cell_stretch_method = _canonical_stretch_method(cell_stretch_method)
    stitch_extra = _stretch_extra_kwargs(params, "seg_stitch_")
    flow_extra = _stretch_extra_kwargs(params, "seg_flow_")
    cell_extra = _stretch_extra_kwargs(
        params, _cell_prefix, "seg_stitch_" if cell_method == "2d_stitched" else "seg_flow_"
    )

    relabel_mode = params.get("seg_relabel_mode", "cell_by_nuclei")
    # Validated, not read raw: harmonization used to skip any mode it did not know, so a
    # typo or a mode this build lacks ran as "none". Blank means "none", as in the CLI.
    boundary_mode = as_literal(
        str(params.get("seg_boundary_mode") or "").strip() or "none", BOUNDARY_MODES, field="boundary_mode"
    )
    keep_unmatched = params.get("seg_keep_unmatched", "False").lower() == "true"
    ensure_sequential = params.get("seg_ensure_sequential", "True").lower() == "true"
    filter_cyto_by_nuclei_enabled = params.get("seg_filter_cyto_by_nuclei", "False").lower() == "true"

    # Merged-nuclei detection + re-segmentation parameters (S1). These flow in
    # from the UI/CLI/API but were never consumed; run_segmentation now invokes
    # the detect -> crop -> re-segment -> integrate pipeline when enabled.
    enable_merged = params.get("seg_enable_merged", "False").lower() == "true"
    # Only parse the merged-only settings when the feature is enabled. These keys
    # may already exist (blank or legacy) in params CSVs; parsing them
    # unconditionally would abort segmentation on float()/int() even though the
    # feature is off by default.
    merged_volume_threshold = 2.0
    merged_z_peak_threshold = 2
    merged_score_threshold = 0.4
    merged_smoothing_sigma = 1.0
    merged_peak_height_ratio = 0.15
    merged_peak_prominence_ratio = 0.1
    merged_peak_distance = 4
    merged_padding: tuple[int, int, int] = (1, 1, 1)
    merged_min_overlap_ratio = 0.5
    save_merged_analysis_enabled = True
    save_merged_crops_enabled = True
    reseg_batch_size = 16
    # WPS-M-SEG1: crop-preprocessing knobs for the merged-nucleus reseg path.
    # Default {} so the call-site name always exists (mirrors merged_* defaults).
    crop_preprocess_kwargs: dict[str, Any] = {}
    if enable_merged:
        merged_volume_threshold = float(params.get("seg_merged_volume_threshold", "2.0"))
        merged_z_peak_threshold = int(params.get("seg_merged_z_peak_threshold", "2"))
        merged_score_threshold = float(params.get("seg_merged_score_threshold", "0.4"))
        merged_smoothing_sigma = float(params.get("seg_merged_smoothing_sigma", "1.0"))
        merged_peak_height_ratio = float(params.get("seg_merged_peak_height_ratio", "0.15"))
        merged_peak_prominence_ratio = float(params.get("seg_merged_peak_prominence_ratio", "0.1"))
        merged_peak_distance = int(params.get("seg_merged_peak_distance", "4"))
        _merged_pad_parts = tuple(int(x.strip()) for x in params.get("seg_merged_padding", "1,1,1").split(","))
        if len(_merged_pad_parts) != 3:
            raise ValueError(
                f"seg_merged_padding must be three comma-separated integers (z,y,x); got "
                f"{params.get('seg_merged_padding', '1,1,1')!r}, which parsed to "
                f"{len(_merged_pad_parts)} value(s). Example: 1,1,1"
            )
        merged_padding = (_merged_pad_parts[0], _merged_pad_parts[1], _merged_pad_parts[2])
        merged_min_overlap_ratio = float(params.get("seg_merged_min_overlap_ratio", "0.5"))
        save_merged_analysis_enabled = params.get("seg_save_merged_analysis", "True").lower() == "true"
        save_merged_crops_enabled = params.get("seg_save_merged_crops", "True").lower() == "true"
        reseg_batch_size = int(params.get("seg_reseg_batch_size", "16"))
        # WPS-M-SEG1: thread the 8 GUI-exposed crop-preprocessing knobs into the
        # reseg crop step. Function defaults equal CSV defaults, so this is a
        # no-op at defaults EXCEPT smooth_radius: the call previously hardcoded
        # smooth_radius=merged_smoothing_sigma (default 1.0), so we keep that as
        # the fallback (option A) to preserve current reseg output at defaults.
        #
        # The shipped CSV row is ``seg_crop_smooth_radius="0"`` (a PRESENT value),
        # so a plain ``get_param(..., merged_smoothing_sigma)`` returns 0.0 — the
        # fallback only fires when the key is missing/blank, not when it is 0.
        # That silently dropped the default smoothing and regressed reseg output.
        # Treat 0/blank as "unset": fall back to merged_smoothing_sigma, and only
        # honor an explicit POSITIVE value as a deliberate override.
        crop_smooth_radius = get_param(params, "seg_crop_smooth_radius", merged_smoothing_sigma)
        if crop_smooth_radius <= 0:
            crop_smooth_radius = merged_smoothing_sigma
        crop_preprocess_kwargs = {
            "enable": get_param(params, "seg_enable_crop_preprocessing", True),
            "normalize": get_param(params, "seg_crop_normalize", True),
            "norm3D": get_param(params, "seg_crop_norm3d", True),
            "invert": get_param(params, "seg_crop_invert", False),
            "percentile": (
                get_param(params, "seg_crop_percentile_low", 1.0),
                get_param(params, "seg_crop_percentile_high", 90.0),
            ),
            "smooth_radius": crop_smooth_radius,
            "sharpen_radius": get_param(params, "seg_crop_sharpen_radius", 0.0),
            "tile_norm_blocksize": get_param(params, "seg_crop_tile_norm_blocksize", 0.0),
        }

    # Fragment fixing parameters (corrects Cellpose flow artifacts).
    # Empty-safe reads (H3): a present-but-empty "seg_fragment_max_pct" would crash
    # float(""); get_param falls back to the default for missing/blank values.
    fix_fragments_before = get_param(params, "seg_fix_fragments_before", False)
    fix_fragments_after = get_param(params, "seg_fix_fragments_after", False)
    fragment_max_pct = get_param(params, "seg_fragment_max_pct", 10.0) / 100.0  # Convert percentage to fraction

    # Derive scene/timepoint for performance tracking
    _perf_scene = Path(raw_path).name if Path(raw_path).is_dir() else ""
    _perf_tp = ""
    if nuclei_input_override:
        _tp_m = re.search(r"_T(\d+)", str(nuclei_input_override))
        if _tp_m:
            _perf_tp = f"T{_tp_m.group(1)}"

    log_step("Starting segmentation pipeline", debug_mode)
    logger.info(f"Starting segmentation: nuclei={run_nuclei}, cyto={run_cyto}, filtering={enable_filtering}")
    if run_nuclei:
        logger.info(
            f"Nuclei Cellpose parameters: flow_threshold={nuclei_flow_threshold}, cellprob_threshold={nuclei_cellprob_threshold}, "
            f"flow3D_smooth={nuclei_flow3D_smooth}, min_size={nuclei_min_size}, batch_size={batch_size}, anisotropy={anisotropy}, "
            f"normalize={nuclei_normalize}, niter={nuclei_niter}"
        )
    if run_cyto:
        logger.info(
            f"Cell Cellpose parameters: flow_threshold={cell_flow_threshold}, cellprob_threshold={cell_cellprob_threshold}, "
            f"flow3D_smooth={cell_flow3D_smooth}, min_size={cell_min_size}, batch_size={batch_size}, anisotropy={anisotropy}, "
            f"normalize={cell_normalize}, niter={cell_niter}"
        )

    log_step(
        f"Configuration: method={seg_method}, downsample={downsample}, roi_enable={roi_enable}, filtering={enable_filtering}",
        debug_mode,
    )

    # ==========================================================================
    # EARLY: Detect single-Z (2D) input from file header and adjust settings
    # ==========================================================================
    is_single_z = False
    _probe_path = Path(nuclei_input_override) if nuclei_input_override else None
    if _probe_path is None:  # pragma: no cover
        # Use the same input-resolution logic as the normal segmentation flow
        try:
            _probe_path = select_segmentation_input_path(
                raw_path=raw_path,
                project_root=project_root,
                use_denoised=use_denoised,
                use_raw=use_raw,
                channel_index=nuclei_channel,
            )
        except Exception:
            _probe_path = None

    if _probe_path is not None and Path(_probe_path).exists():  # pragma: no cover — requires real TIFF
        _probe_shape = read_volume_shape(Path(_probe_path))
        if _probe_shape is not None:
            # Determine squeezed dimensionality without allocating an array
            _squeezed_shape = tuple(d for d in _probe_shape if d != 1)
            if len(_squeezed_shape) <= 2:
                is_single_z = True

    if is_single_z:  # pragma: no cover
        if seg_method in ("3d_flows", "both"):
            seg_method = "2d_stitched"
            logger.info("Single Z-slice detected (early probe): overriding seg_method to 2d_stitched")
        roi_enable = False
        enable_filtering = False
        fix_fragments_before = False
        fix_fragments_after = False
        logger.info("Single Z-slice detected (early probe): disabled ROI, z-filtering, fragment fixing")

    # ==========================================================================
    # EARLY EXIT: Load from saved masks if enabled (skip ALL Cellpose steps)
    # ==========================================================================
    if load_from_seg_crops and ooc_mode:
        from bfs2.segmentation.ooc import OocNotSupported

        raise OocNotSupported("seg_memfix ooc does not reproduce seg_load_from_seg_crops. Turn it off, or drop ooc.")
    if load_from_seg_crops:
        logger.info("=== LOAD FROM SAVED MASKS MODE ===")
        logger.info("Skipping Cellpose segmentation - loading masks from PreprocessCrops...")

        # Compute paths - project_root is the output directory (e.g., segmented/{method}/)
        # The PreprocessCrops folder is inside project_root/<scene_folder_name>/

        # Derive base_name from input file
        nuclei_override_path_early = Path(nuclei_input_override) if nuclei_input_override else None
        if nuclei_override_path_early:
            raw_stem = nuclei_override_path_early.stem
            # Extract channel and timepoint suffixes
            channel_match = re.search(r"(_C\d+)(?:_T\d+)?$", raw_stem)
            channel_suffix = channel_match.group(1) if channel_match else ""
            tp_match = re.search(r"(_T\d+)$", raw_stem)
            timepoint_suffix = tp_match.group(1) if tp_match else ""
            # Strip channel and timepoint to get base
            base_name = re.sub(r"(_C\d+(_T\d+)?|_T\d+)$", "", raw_stem)
        else:
            base_name = Path(raw_path).stem
            channel_suffix = ""
            timepoint_suffix = ""

        # Add scene suffix if needed and compute output_dir with scene subfolder
        raw_path_obj = Path(raw_path)
        scene_folder_name = raw_path_obj.name if raw_path_obj.is_dir() else raw_path_obj.stem
        if output_dir_override:
            output_dir = Path(output_dir_override)
        else:
            output_dir = Path(project_root) / scene_folder_name
        scene_match = re.search(r"_[Ss](\d+)$", scene_folder_name)
        if scene_match and not re.search(r"_[Ss]\d+", base_name):
            base_name = base_name + scene_match.group(0)
        base_name = base_name + channel_suffix + timepoint_suffix

        method_suffix = "_2d_stitched" if seg_method == "2d_stitched" else "_3d_flows"

        # Try to load nuclei masks
        logger.info(f"Looking for nuclei masks in: {output_dir / 'PreprocessCrops'}")
        nuclei_masks = load_preprocess_crop(output_dir, base_name, f"_nuclei{method_suffix}_masks")

        if nuclei_masks is None:
            logger.error(
                f"Failed to load nuclei masks from {output_dir}/PreprocessCrops/{base_name}_nuclei{method_suffix}_masks_preprocessed.tif"
            )
            logger.error("Run segmentation with 'Save Preprocessed Segmentation Crops' enabled first.")
            raise FileNotFoundError(
                f"Cannot load saved masks. Expected file: "
                f"{output_dir}/PreprocessCrops/{base_name}_nuclei{method_suffix}_masks_preprocessed.tif"
            )

        logger.info(f"Loaded nuclei masks: shape={nuclei_masks.shape}, objects={int(nuclei_masks.max())}")

        # Load cyto masks if needed
        cyto_masks = None
        if run_cyto:
            # For cyto, derive the base_name from cyto input
            cyto_override_path_early = Path(cyto_input_override) if cyto_input_override else None
            if cyto_override_path_early:
                cyto_raw_stem = cyto_override_path_early.stem
                cyto_channel_match = re.search(r"(_C\d+)(?:_T\d+)?$", cyto_raw_stem)
                cyto_channel_suffix = cyto_channel_match.group(1) if cyto_channel_match else ""
                cyto_tp_match = re.search(r"(_T\d+)$", cyto_raw_stem)
                cyto_timepoint_suffix = cyto_tp_match.group(1) if cyto_tp_match else ""
                cyto_base_name = re.sub(r"_C\d+(_T\d+)?$", "", cyto_raw_stem)
            else:
                cyto_base_name = Path(raw_path).stem
                cyto_channel_suffix = ""
                cyto_timepoint_suffix = ""

            if scene_match and not re.search(r"_[Ss]\d+", cyto_base_name):
                cyto_base_name = cyto_base_name + scene_match.group(0)
            cyto_base_name = cyto_base_name + cyto_channel_suffix + cyto_timepoint_suffix

            logger.info(f"Looking for cyto masks in: {output_dir / 'PreprocessCrops'}")
            cyto_masks = load_preprocess_crop(output_dir, cyto_base_name, f"_cyto{method_suffix}_masks")

            if cyto_masks is None:
                logger.error(
                    f"Failed to load cyto masks from {output_dir}/PreprocessCrops/{cyto_base_name}_cyto{method_suffix}_masks_preprocessed.tif"
                )
                raise FileNotFoundError(
                    f"Cannot load saved cyto masks. Expected file: "
                    f"{output_dir}/PreprocessCrops/{cyto_base_name}_cyto{method_suffix}_masks_preprocessed.tif"
                )

            logger.info(f"Loaded cyto masks: shape={cyto_masks.shape}, objects={int(cyto_masks.max())}")

        # ------------------------------------------------------------------
        # Un-crop and upsample loaded masks to original volume dimensions
        # ------------------------------------------------------------------
        # Try metadata JSON first; fall back to reading shape from input TIFF
        nuc_meta = load_segmentation_metadata(output_dir, base_name, f"_nuclei{method_suffix}_masks")
        if nuc_meta is not None:
            nuc_original_shape = tuple(nuc_meta["original_shape"])
            nuc_downsample = nuc_meta["downsample"]
            nuc_roi = tuple(nuc_meta["roi"]) if nuc_meta["roi"] is not None else None
        else:
            # Fallback: try to read shape from the input file header
            nuc_input_path = Path(nuclei_input_override) if nuclei_input_override else Path(raw_path)
            fallback_shape = read_volume_shape(nuc_input_path)
            if fallback_shape is not None:
                nuc_original_shape = fallback_shape[-3:]  # last 3 dims (Z, Y, X)
                if len(nuc_original_shape) == 2:  # pragma: no cover
                    nuc_original_shape = (1, *nuc_original_shape)  # promote 2D to (1, Y, X)
                nuc_downsample = downsample
                nuc_roi = None  # cannot recover ROI without metadata
                logger.warning(
                    "No metadata JSON found for nuclei masks — ROI un-crop "
                    "will be skipped and masks may be misaligned with the "
                    "input volume. Re-run segmentation (without 'Load from "
                    "Saved Masks') to generate the metadata JSON with ROI "
                    "bounding box coordinates."
                )
            else:
                nuc_original_shape = None
                nuc_downsample = 1
                nuc_roi = None
                logger.warning(
                    "No metadata and could not read input shape. Returning nuclei masks at loaded resolution."
                )

        if nuc_original_shape is not None:
            nuclei_masks = uncrop_and_upsample_masks(nuclei_masks, nuc_original_shape, nuc_downsample, nuc_roi)

        if cyto_masks is not None:
            cyto_meta = load_segmentation_metadata(output_dir, cyto_base_name, f"_cyto{method_suffix}_masks")
            if cyto_meta is not None:
                cyto_original_shape = tuple(cyto_meta["original_shape"])
                cyto_downsample = cyto_meta["downsample"]
                cyto_roi = tuple(cyto_meta["roi"]) if cyto_meta["roi"] is not None else None
            else:
                cyto_input_path = Path(cyto_input_override) if cyto_input_override else Path(raw_path)
                fallback_shape = read_volume_shape(cyto_input_path)
                if fallback_shape is not None:
                    cyto_original_shape = fallback_shape[-3:]
                    if len(cyto_original_shape) == 2:  # pragma: no cover
                        cyto_original_shape = (1, *cyto_original_shape)  # promote 2D to (1, Y, X)
                    cyto_downsample = downsample
                    cyto_roi = None
                    logger.warning(
                        "No metadata JSON found for cyto masks — ROI un-crop "
                        "will be skipped and masks may be misaligned with the "
                        "input volume. Re-run segmentation (without 'Load from "
                        "Saved Masks') to generate the metadata JSON with ROI "
                        "bounding box coordinates."
                    )
                else:
                    cyto_original_shape = None
                    cyto_downsample = 1
                    cyto_roi = None
                    logger.warning(
                        "No metadata and could not read input shape. Returning cyto masks at loaded resolution."
                    )

            if cyto_original_shape is not None:
                cyto_masks = uncrop_and_upsample_masks(cyto_masks, cyto_original_shape, cyto_downsample, cyto_roi)

        # Apply fragment fixing BEFORE harmonization (if enabled)
        if fix_fragments_before:
            logger.info("Applying fragment fixing BEFORE harmonization...")

            if nuclei_masks is not None:
                nuclei_masks, nuc_reassigned = fix_plane_disconnected_fragments(
                    nuclei_masks, fragment_max_pct=fragment_max_pct, use_gpu=True
                )
                logger.info(f"Nuclei fragment fixing (before): reassigned {nuc_reassigned} voxels")

            if cyto_masks is not None:
                cyto_masks, cyto_reassigned = fix_plane_disconnected_fragments(
                    cyto_masks, fragment_max_pct=fragment_max_pct, use_gpu=True
                )
                logger.info(f"Cyto fragment fixing (before): reassigned {cyto_reassigned} voxels")

        # Apply mask harmonization (if both masks present)
        if nuclei_masks is not None and cyto_masks is not None and relabel_mode != "none":
            logger.info(f"Applying mask harmonization: mode={relabel_mode}")
            nuclei_masks = _merge_nuclei(nuclei_masks)
            nuclei_masks, cyto_masks = harmonize_nuclei_cell_masks_fast(
                nuclei_masks,
                cyto_masks,
                relabel_mode=relabel_mode,
                boundary_mode=boundary_mode,
                keep_unmatched=keep_unmatched,
                ensure_sequential=ensure_sequential,
                use_gpu=True,
            )

        # Apply fragment fixing AFTER harmonization (if enabled)
        if fix_fragments_after:
            logger.info("Applying fragment fixing AFTER harmonization...")

            if nuclei_masks is not None:
                nuclei_masks, nuc_reassigned = fix_plane_disconnected_fragments(
                    nuclei_masks, fragment_max_pct=fragment_max_pct, use_gpu=True
                )
                logger.info(f"Nuclei fragment fixing (after): reassigned {nuc_reassigned} voxels")

            if cyto_masks is not None:
                cyto_masks, cyto_reassigned = fix_plane_disconnected_fragments(
                    cyto_masks, fragment_max_pct=fragment_max_pct, use_gpu=True
                )
                logger.info(f"Cyto fragment fixing (after): reassigned {cyto_reassigned} voxels")

        # Derive stems for output naming
        nuclei_stem = base_name
        cyto_stem = cyto_base_name if run_cyto else None

        nuclei_masks = _merge_nuclei(nuclei_masks)
        logger.info("=== LOAD FROM SAVED MASKS COMPLETE ===")
        logger.info(
            f"Returning: nuclei={nuclei_masks.shape if nuclei_masks is not None else None}, "
            f"cyto={cyto_masks.shape if cyto_masks is not None else None}"
        )

        return nuclei_masks, cyto_masks, nuclei_stem, cyto_stem
    # ==========================================================================
    # END EARLY EXIT
    # ==========================================================================

    # Normalize override paths if supplied
    nuclei_override_path = Path(nuclei_input_override) if nuclei_input_override else None
    cyto_override_path = Path(cyto_input_override) if cyto_input_override else None

    if nuclei_override_path and not nuclei_override_path.exists():
        raise FileNotFoundError(f"Nuclei override path does not exist: {nuclei_override_path}")
    if cyto_override_path and not cyto_override_path.exists():
        raise FileNotFoundError(f"Cytoplasm override path does not exist: {cyto_override_path}")

    if nuclei_override_path and nuclei_override_path.is_dir():
        raise ValueError(f"Nuclei override must be a file, got directory: {nuclei_override_path}")
    if cyto_override_path and cyto_override_path.is_dir():
        raise ValueError(f"Cytoplasm override must be a file, got directory: {cyto_override_path}")

    # 1. Load nuclei channel
    log_step("Loading nuclei channel", debug_mode)
    if nuclei_override_path:
        nuclei_input_path = nuclei_override_path
        logger.info(f"Loading nuclei channel from override: {nuclei_input_path}")
    else:
        nuclei_input_path = select_segmentation_input_path(
            raw_path=raw_path,
            project_root=project_root,
            use_denoised=use_denoised,
            use_raw=use_raw,
            channel_index=nuclei_channel,
        )
        logger.info(f"Loading nuclei channel from: {nuclei_input_path}")

    if ooc_mode:  # read strip by strip into scratch by the out-of-core path, after the models are loaded
        nuclei_vol = np.empty((0, 0, 0), np.uint16)
    else:
        with performance_timer("load_nuclei_volume", scene=_perf_scene, timepoint=_perf_tp):
            try:
                nuclei_vol = _load_volume_3d(nuclei_input_path)
                logger.info(f"Loaded nuclei volume: {nuclei_vol.shape} (Z, Y, X)")
            except Exception as e:
                logger.error(f"Failed to load nuclei volume: {e}")
                raise

    # 2. Load cytoplasm channel (if needed)
    cyto_vol = None
    cyto_input_path = None  # Initialize to None; will be set if run_cyto is True
    if run_cyto:
        log_step("Loading cytoplasm channel", debug_mode)
        if cyto_override_path:
            cyto_input_path = cyto_override_path
            logger.info(f"Loading cytoplasm channel from override: {cyto_input_path}")
        else:
            cyto_input_path = select_segmentation_input_path(
                raw_path=raw_path,
                project_root=project_root,
                use_denoised=use_denoised,
                use_raw=use_raw,
                channel_index=cyto_channel,
            )
            logger.info(f"Loading cytoplasm channel from: {cyto_input_path}")

        if not ooc_mode:
            with performance_timer("load_cyto_volume", scene=_perf_scene, timepoint=_perf_tp):
                try:
                    cyto_vol = _load_volume_3d(cyto_input_path)
                    logger.info(f"Loaded cytoplasm volume: {cyto_vol.shape} (Z, Y, X)")
                except Exception as e:
                    logger.error(f"Failed to load cytoplasm volume: {e}")
                    raise

    # 4. Load Cellpose models
    # Issue #238: empty seg_model_nuc/seg_model_cyto means "use built-in".
    if run_nuclei:
        nuclei_model = _model_or_builtin(nuclei_model, "nuc")
    if run_cyto:
        cyto_model = _model_or_builtin(cyto_model, "cyto")

    # Import cellpose here to avoid issues if not installed
    try:
        from cellpose import models
    except ImportError as e:
        if "cellpose" in str(e).lower():
            raise ImportError("Cellpose not installed. Please install cellpose>=4.0") from e
        raise ImportError(
            f"Cellpose import failed due to a dependency error: {e}. Check Pillow/torchvision version compatibility."
        ) from e

    # Enable verbose Cellpose logging (only once, not for each file in batch).
    # Gated on the persisted seg_verbose_logging flag (empty-safe; default on)
    # so disabling it in the UI actually suppresses Cellpose's verbose logger.
    from bfs2.segmentation.cellpose_wrapper import enable_cellpose_verbose_logging

    verbose_logging = get_param(params, "seg_verbose_logging", True)
    if verbose_logging and nuclei_cp_model is None and cyto_cp_model is None:
        enable_cellpose_verbose_logging()

    # Load models (skip if already provided - for batch processing efficiency)
    gpu = params.get("seg_use_gpu", "True").lower() == "true"
    use_bfloat16 = params.get("seg_use_bfloat16", "False").lower() == "true"
    if gpu and gpu_device is None:
        parsed_devices = resolve_gpu_devices(
            params.get("seg_gpu_devices", params.get("seg_gpu_device", "auto")),
            fallback=0,
            use_gpu=True,
        )
        gpu_device = parsed_devices[0] if parsed_devices else 0
    if not gpu:
        gpu_device = None
    if gpu_device is not None:
        logger.info(f"Segmentation GPU device: {gpu_device}")

    # Pin CuPy + PyTorch to the assigned device for this thread so that
    # ALL GPU operations (ROI detection, contrast stretch, mask upsampling,
    # filtering) target the correct device — not just the Cellpose eval call.
    set_gpu_device(gpu_device)

    # Cellpose ignores torch.cuda.set_device(); pass torch.device explicitly
    cp_device = make_torch_device(gpu_device, use_gpu=gpu)

    # Model loading: skip if model_cache provided (will borrow just-in-time before eval)
    _nuc_borrowed = False
    _cyto_borrowed = False

    if run_nuclei and nuclei_cp_model is None and model_cache is None:
        log_step("Loading Cellpose models", debug_mode)
        nuclei_resolved, nuclei_is_custom = _resolve_model_path(nuclei_model)
        _assert_builtin_model_available("nuclei", nuclei_model, nuclei_is_custom)
        nuclei_trt_cache = _trt_cache_for(nuclei_resolved, nuclei_is_custom, project_root)
        logger.info(f"Loading {_format_model_source('nuclei', nuclei_model)}")
        logger.info(f"Using GPU: {gpu}, device: {cp_device}")
        with PerformanceTimer(f"Loading nuclei model ({nuclei_resolved})", debug_mode):
            with bind_gpu_device(gpu_device):
                nuclei_cp_model = models.CellposeModel(
                    gpu=gpu,
                    pretrained_model=nuclei_resolved,
                    device=cp_device,
                    use_bfloat16=use_bfloat16,
                )
                _assert_loaded_model_matches("nuclei", nuclei_resolved, nuclei_cp_model)
                nuclei_cp_model = _maybe_compile_model(
                    nuclei_cp_model,
                    params,
                    device_id=gpu_device,
                    cache_dir=nuclei_trt_cache,
                    model_name=_extract_model_name(nuclei_resolved),
                )
    elif run_nuclei and nuclei_cp_model is not None:
        logger.info("Using pre-loaded nuclei model (batch mode)")
    elif run_nuclei and model_cache is not None:
        logger.debug("Will borrow nuclei model from pool before eval")

    if run_cyto and cyto_cp_model is None and model_cache is None:
        cyto_resolved, cyto_is_custom = _resolve_model_path(cyto_model)
        _assert_builtin_model_available("cell", cyto_model, cyto_is_custom)
        cyto_trt_cache = _trt_cache_for(cyto_resolved, cyto_is_custom, project_root)
        logger.info(f"Loading {_format_model_source('cell', cyto_model)}")
        with PerformanceTimer(f"Loading cytoplasm model ({cyto_resolved})", debug_mode):
            with bind_gpu_device(gpu_device):
                cyto_cp_model = models.CellposeModel(
                    gpu=gpu,
                    pretrained_model=cyto_resolved,
                    device=cp_device,
                    use_bfloat16=use_bfloat16,
                )
                _assert_loaded_model_matches("cell", cyto_resolved, cyto_cp_model)
                cyto_cp_model = _maybe_compile_model(
                    cyto_cp_model,
                    params,
                    device_id=gpu_device,
                    cache_dir=cyto_trt_cache,
                    model_name=_extract_model_name(cyto_resolved),
                    compartment="cyto",
                )
    elif run_cyto and cyto_cp_model is not None:
        logger.info("Using pre-loaded cytoplasm model (batch mode)")
    elif run_cyto and model_cache is not None:
        logger.debug("Will borrow cyto model from pool before eval")

    nuclei_masks = None
    cyto_masks = None

    if ooc_mode:
        return _run_segmentation_ooc(
            params=params,
            raw_path=raw_path,
            project_root=project_root,
            output_dir_override=output_dir_override,
            nuclei_input_path=nuclei_input_path,
            nuclei_override_path=nuclei_override_path,
            cyto_input_path=cyto_input_path,
            cyto_override_path=cyto_override_path,
            nuclei_channel=nuclei_channel,
            cyto_channel=cyto_channel,
            nuclei_cp_model=nuclei_cp_model,
            cyto_cp_model=cyto_cp_model,
            model_cache=model_cache,
            gpu_device=gpu_device,
            is_single_z=is_single_z,
            merge_fragments=merge_fragments,
            perf_tags={"scene": _perf_scene, "timepoint": _perf_tp},
            config=_ooc_config(
                params,
                downsample=downsample,
                anisotropy=anisotropy,
                batch_size=batch_size,
                nuclei=(
                    ooc.Compartment(
                        method=seg_method,
                        flow_threshold=nuclei_flow_threshold,
                        cellprob_threshold=nuclei_cellprob_threshold,
                        flow3D_smooth=nuclei_flow3D_smooth,
                        min_size=nuclei_min_size,
                        normalize=nuclei_normalize,
                        niter=nuclei_niter,
                        stretch=ooc.Stretch(
                            enable=flow_preprocess_enable,
                            method=flow_stretch_method,
                            norm3d=flow_norm3d,
                            percentile=(flow_percentile_low, flow_percentile_high),
                            invert=flow_invert,
                            smooth_radius=flow_smooth_radius,
                            sharpen_radius=flow_sharpen_radius,
                            noise_floor_enable=flow_noise_floor_enable,
                            extra=flow_extra,
                        ),
                    )
                ),
                run_nuclei=run_nuclei,
                cell=(
                    ooc.Compartment(
                        method=cell_method,
                        flow_threshold=cell_flow_threshold,
                        cellprob_threshold=cell_cellprob_threshold,
                        flow3D_smooth=cell_flow3D_smooth,
                        min_size=cell_min_size,
                        normalize=cell_normalize,
                        niter=cell_niter,
                        stretch=ooc.Stretch(
                            enable=cell_preprocess_enable,
                            method=cell_stretch_method,
                            norm3d=bool(cell_norm3d),
                            percentile=(cell_percentile_low, cell_percentile_high),
                            invert=bool(cell_invert),
                            smooth_radius=cell_smooth_radius,
                            sharpen_radius=cell_sharpen_radius,
                            noise_floor_enable=bool(cell_noise_floor_enable),
                            extra=cell_extra,
                        ),
                    )
                    if run_cyto
                    else None
                ),
                roi_enable=roi_enable and not is_single_z,
                roi_method=roi_method,
                roi_percentile=roi_percentile,
                roi_padding=roi_padding,
                roi_top_z_include_margin=roi_top_z_include_margin,
                multi_roi_enable=bool(multi_roi_enable),
                gpu_roi_detection=bool(gpu_roi_detection),
                roi_timeout=roi_timeout,
                skip_roi_if_slow=skip_roi_if_slow,
                relabel_mode=relabel_mode,
                boundary_mode=boundary_mode,
                keep_unmatched=keep_unmatched,
                ensure_sequential=ensure_sequential,
                filter_cyto_by_nuclei=filter_cyto_by_nuclei_enabled,
                enable_filtering=enable_filtering,
                enable_merged=enable_merged,
                fix_fragments_before=bool(fix_fragments_before),
                fix_fragments_after=bool(fix_fragments_after),
                merge_fragments=merge_fragments,
                save_preprocess_crops=save_preprocess_crops,
                save_preprocess_seg_crops=save_preprocess_seg_crops,
                model_cache=model_cache,
                gpu_device=gpu_device,
            ),
        )

    # 4.6. Confirm single-Z detection from loaded volume (backup for early probe)
    if not is_single_z and nuclei_vol.shape[0] == 1:  # pragma: no cover
        is_single_z = True
        if seg_method in ("3d_flows", "both"):
            seg_method = "2d_stitched"
            logger.info("Single Z-slice confirmed from volume: overriding seg_method to 2d_stitched")
        roi_enable = False
        enable_filtering = False
        fix_fragments_before = False
        fix_fragments_after = False
        logger.info("Single Z-slice confirmed: disabled ROI, z-filtering, fragment fixing")

    # 4.5. Downsample volumes (optional)
    # Only the shapes are needed later (un-crop/upsample, metadata). Without seg_memfix
    # "input" the full-resolution arrays stay referenced for the rest of the run, as before.
    original_nuclei_shape = nuclei_vol.shape
    original_cyto_shape = cyto_vol.shape if cyto_vol is not None else None
    _held_input = None if memfix.enabled("input") else (nuclei_vol, cyto_vol)

    if downsample > 1:
        log_step(f"Downsampling volumes by {downsample}x", debug_mode)
        logger.info(f"Downsampling volumes by factor {downsample}x...")
        t_start = time.time()
        nuclei_vol = resize_volume(nuclei_vol, downsample)

        if cyto_vol is not None:
            cyto_vol = resize_volume(cyto_vol, downsample)

        log_array_operation(
            f"Downsampled volume by {downsample}x",
            nuclei_vol.shape,
            str(nuclei_vol.dtype),
            time.time() - t_start,
            debug_mode,
        )
    else:
        logger.info("No downsampling (factor=1)")

    # 5. ROI detection (optional, on downsampled volume)
    roi = None
    # seg_tile_grid=anchored: the whole preprocessed volumes, kept for whole-volume normalisation (and, with
    # seg_tile_grid_halo, the network's real context beyond the ROI), and the output region the working crop is cut
    # to (the ROI, grown by the dynamics halo with seg_tile_grid_halo)
    anch_nuc_full: np.ndarray | None = None
    anch_cyto_full: np.ndarray | None = None
    anch_box: tuple[int, int, int, int, int, int] | None = None
    # 2D foreground mask returned by detect_roi_smart (S4): received explicitly
    # rather than read from a thread-unsafe module-level global, so concurrent
    # batch workers can't clobber each other's masks.
    roi_mask_2d = None
    precomputed_noise_floor = None  # Will be computed from background outside ROI if enabled

    if roi_enable:
        log_step(f"ROI detection using method={roi_method}", debug_mode)
        # Validated here, outside the try: only a run that detects an ROI needs it, and the except
        # below would turn a missing threshold into a silent whole-volume run.
        roi_manual_threshold = roi_manual_threshold_from_params(params, roi_method)
        try:
            with (
                performance_timer("roi_detection", scene=_perf_scene, timepoint=_perf_tp, method=roi_method),
                roi_time_budget(roi_timeout, skip_roi_if_slow),
            ):
                # Select the correct volume for ROI detection based on GUI setting.
                # Volumes are loaded as separate 3D arrays (nuclei_vol, cyto_vol),
                # so we pick the one matching seg_roi_source_channel_index.
                _roi_source = params.get("seg_roi_source", "channel")
                _roi_ch_idx = int(params.get("seg_roi_source_channel_index", "0"))

                # Determine the ACTUAL channel index for each loaded volume.
                # The function arguments nuclei_channel / cyto_channel are
                # unreliable here: the api.run_segmentation bridge hardcodes
                # nuclei_channel=0 and relies on nuclei_input_override /
                # cyto_input_override to dictate the real channel, and
                # seg_nuclei_channel_index / seg_cyto_channel_index are
                # removed as "legacy duplicates" by the UI migration.
                # The override TIFF filenames are the source of truth —
                # they carry _C<n>_ tokens written by raw extraction and
                # label-free prediction. Parse those first; fall back to
                # the function arguments only when no override is set.
                def _channel_from_path(p, default: int) -> int:
                    if p is None:
                        return default
                    # End-anchored to match the trailing channel token right
                    # before ``_T<n>`` or end-of-stem, not the first ``_C<n>``
                    # that may appear inside dataset metadata (e.g. ``_C2-1_``).
                    m = re.search(r"_C(\d+)(?:_T\d+)?$", Path(p).stem)
                    return int(m.group(1)) if m else default

                _nuc_ch_idx = _channel_from_path(nuclei_override_path, nuclei_channel)
                _cyto_ch_idx = _channel_from_path(cyto_override_path, cyto_channel) if cyto_vol is not None else None

                # Resolve the volume ROI detection actually runs on. The nuclei
                # and cyto volumes are already loaded, but the user may pick a
                # channel that wasn't loaded (BUG 1) or a max projection over the
                # fluorescent channels (BUG 2). Both require reading the sibling
                # per-channel TIFFs written for this timepoint. Sibling files live
                # next to the nuclei override and carry _C<n>[_T<n>] tokens; we
                # match the nuclei override's timepoint so multi-timepoint folders
                # don't cross-contaminate.
                _roi_parent = nuclei_override_path.parent if nuclei_override_path else None
                _ref_stem = nuclei_override_path.stem if nuclei_override_path else ""
                _tp_match = re.search(r"(_T\d+)$", _ref_stem)
                _tp_token = _tp_match.group(1) if _tp_match else ""
                # Base prefix = the nuclei stem with its trailing _C<n>[_T<n>]
                # stripped (e.g. "fused.ome_S0"). Sibling matching anchors on this
                # so a flat, multi-scene parent folder can't cross-contaminate
                # channels between scenes at the same timepoint.
                _ref_base = re.sub(r"_C\d+(?:_T\d+)?$", "", _ref_stem)

                def _discover_channels() -> list[int]:
                    if _roi_parent is None or not _roi_parent.is_dir():
                        base = {_nuc_ch_idx}
                        if _cyto_ch_idx is not None:
                            base.add(_cyto_ch_idx)
                        return sorted(base)
                    found: set[int] = set()
                    for f in _roi_parent.iterdir():
                        if f.suffix.lower() not in (".tif", ".tiff"):
                            continue
                        c = sibling_channel_index(f.stem, _ref_base, _tp_token)
                        if c is not None:
                            found.add(c)
                    return sorted(found)

                def _load_roi_sibling(idx: int) -> np.ndarray | None:
                    if _roi_parent is None or not _roi_parent.is_dir():
                        return None
                    for f in _roi_parent.iterdir():
                        if f.suffix.lower() not in (".tif", ".tiff"):
                            continue
                        if sibling_channel_index(f.stem, _ref_base, _tp_token) == idx:
                            vol = _load_volume_3d(f)
                            if downsample > 1:
                                vol = resize_volume(vol, downsample)
                            return vol
                    return None

                roi_vol, _roi_channel_suffix, z_extra_vols = resolve_roi_detection_volume(
                    roi_source=_roi_source,
                    roi_source_channel_index=_roi_ch_idx,
                    brightfield_channel=int(params.get("seg_brightfield_channel", "0")),
                    nuclei_ch_idx=_nuc_ch_idx,
                    nuclei_vol=nuclei_vol,
                    cyto_ch_idx=_cyto_ch_idx,
                    cyto_vol=cyto_vol,
                    load_channel_volume=_load_roi_sibling,
                    discover_channel_indices=_discover_channels,
                )
                logger.info(f"ROI detection with padding (z,y,x)={roi_padding}")
                if multi_roi_enable:
                    # H5: detect every colony and crop to the union ROI enclosing them
                    # all, so multiple spatially-separated colonies are segmented rather
                    # than only the dominant component. The multi-ROI detector does not
                    # return a 2D foreground mask; downstream percentile computation
                    # falls back to whole-subvolume percentiles when roi_mask_2d is None.
                    multi_rois = detect_multi_roi_smart(
                        roi_vol,
                        threshold=roi_manual_threshold,
                        method=roi_method,
                        roi_percentile_value=roi_percentile,
                        padding=roi_padding,
                        min_size=roi_min_component_size,
                        max_components=int(multi_roi_max_components),
                        multi_roi_open_radius=int(multi_roi_open_radius),
                        roi_top_z_include_margin=roi_top_z_include_margin,
                        gpu_roi_detection=gpu_roi_detection,
                    )
                    roi = _union_roi(multi_rois)
                    roi_mask_2d = None
                    logger.info(
                        f"Multi-ROI detection (max_components={int(multi_roi_max_components)}): "
                        f"found {len(multi_rois)} colonies -> union ROI {roi}"
                    )
                else:
                    roi, roi_mask_2d = detect_roi_smart(
                        roi_vol,
                        threshold=roi_manual_threshold,
                        method=roi_method,
                        roi_percentile_value=roi_percentile,
                        padding=roi_padding,
                        roi_min_component_size=roi_min_component_size,
                        roi_top_z_include_margin=roi_top_z_include_margin,
                        z_extra_volumes=z_extra_vols,
                        gpu_roi_detection=gpu_roi_detection,
                        return_mask=True,
                        extend_dim_edges=roi_extend_dim_edges,
                    )
            if roi is not None:
                z_min, z_max, y_min, y_max, x_min, x_max = roi
                roi_volume_percent = ((z_max - z_min) * (y_max - y_min) * (x_max - x_min)) / nuclei_vol.size * 100
                logger.info(f"ROI detected: {roi} ({roi_volume_percent:.1f}% of volume)")

                # Save ROI visualization
                roi_viz_every_n = _roi_viz_every_n(params)
                if roi_viz_every_n > 0:
                    try:
                        # Derive base_name from the input, including scene, channel, and timepoint
                        from pathlib import Path as P

                        # Derive scene folder name from raw_path for scene-specific output
                        raw_path_obj = P(raw_path)
                        scene_folder_name = raw_path_obj.name if raw_path_obj.is_dir() else raw_path_obj.stem
                        # Output to scene-specific folder
                        if output_dir_override:
                            output_dir = Path(output_dir_override)
                        else:
                            output_dir = Path(project_root) / scene_folder_name

                        # First, try to get base_name from nuclei input file
                        if nuclei_override_path:
                            raw_stem = nuclei_override_path.stem
                            # Extract timepoint suffix if present
                            tp_match = re.search(r"(_T\d+)$", raw_stem)
                            timepoint_suffix = tp_match.group(1) if tp_match else ""
                            # Strip channel and timepoint to get base
                            base_name = re.sub(r"(_C\d+(_T\d+)?|_T\d+)$", "", raw_stem)
                        else:
                            base_name = P(raw_path).stem
                            timepoint_suffix = ""

                        # Use the suffix returned by resolve_roi_detection_volume so
                        # the filename reflects the channel actually rendered — a
                        # concrete "_C<n>" for a single channel, or "_Cmax" for a
                        # fluorescent max projection.
                        channel_suffix = _roi_channel_suffix

                        # Check if raw_path (input folder) has scene suffix - if so, ensure base_name includes it
                        scene_match = re.search(r"_[Ss](\d+)$", scene_folder_name)
                        if scene_match:
                            scene_suffix = scene_match.group(0)  # e.g., "_S1"
                            if not re.search(r"_[Ss]\d+", base_name):
                                # base_name doesn't have scene suffix, add it
                                base_name = base_name + scene_suffix

                        # Add channel and timepoint back
                        base_name = base_name + channel_suffix + timepoint_suffix
                        output_dir.mkdir(parents=True, exist_ok=True)

                        # Get parameters for ROI visualization
                        save_binary = params.get("seg_save_roi_binary_mask", "True").lower() == "true"
                        # Check for anisotropy override (for ROI visualization).
                        # No silent default for the non-override branch — see
                        # bfs2.config.voxel_sampling for the rationale.
                        anisotropy_override = params.get("seg_anisotropy_override", "false").lower() == "true"
                        if anisotropy_override:
                            anisotropy = float(params.get("seg_anisotropy_override_value", "1.0"))
                        else:
                            from bfs2.config.voxel_sampling import resolve_anisotropy_ratio

                            anisotropy = resolve_anisotropy_ratio(params, n_planes=n_planes)

                        # Get percentile parameters based on segmentation method for consistent visualization
                        # Use the same percentile range as the preprocessing step
                        if seg_method == "2d_stitched":
                            viz_percentile_low = float(params.get("seg_stitch_percentile_low", "1.0"))
                            viz_percentile_high = float(params.get("seg_stitch_percentile_high", "90.0"))
                        else:  # 3d_flows or both
                            viz_percentile_low = float(params.get("seg_flow_percentile_low", "1.0"))
                            viz_percentile_high = float(params.get("seg_flow_percentile_high", "90.0"))

                        # Extract ROI subvolume from the SAME volume that was used
                        # for ROI detection, so the visualization overlay reflects
                        # what the detector actually saw (the loaded channel or the
                        # fluorescent max projection).
                        roi_subvol = roi_vol[z_min:z_max, y_min:y_max, x_min:x_max]

                        logger.info(f"Generating ROI visualization ({channel_suffix.lstrip('_')})...")
                        visualize_roi(
                            volume=roi_vol,
                            roi=roi,
                            base_name=base_name,
                            output_dir=output_dir,
                            downsample_factor=downsample,
                            save_binary_mask=save_binary,
                            anisotropy_ratio=anisotropy,
                            percentile_low=viz_percentile_low,
                            percentile_high=viz_percentile_high,
                            roi_subvolume=roi_subvol,
                        )
                    except Exception as e:
                        logger.warning(f"ROI visualization failed: {e}")

                # Compute noise floor from background OUTSIDE the ROI (before cropping)
                # This gives accurate background statistics from true background regions
                precomputed_noise_floor = None
                noise_floor_enabled = (seg_method == "2d_stitched" and stitch_noise_floor_enable) or (
                    seg_method != "2d_stitched" and flow_noise_floor_enable
                )
                if noise_floor_enabled:
                    noise_scale = stitch_noise_floor_scale if seg_method == "2d_stitched" else flow_noise_floor_scale
                    roi_bounds = (z_min, z_max, y_min, y_max, x_min, x_max)
                    precomputed_noise_floor, bg_median, bg_mad = compute_background_noise_floor(
                        nuclei_vol, noise_scale, roi_bounds=roi_bounds
                    )
                    logger.info(
                        f"Background noise floor (from regions OUTSIDE ROI): "
                        f"bg_median={bg_median:.1f}, MAD={bg_mad:.1f}, "
                        f"noise_floor={precomputed_noise_floor:.1f} ({noise_scale}x median)"
                    )

                # Compute percentile VALUES from ROI subvolume for use in preprocessing
                # This ensures the stretch uses nucleus-appropriate intensity range, not background-dominated
                roi_subvol = nuclei_vol[z_min:z_max, y_min:y_max, x_min:x_max]
                if tile_grid == "anchored":  # percentiles of the whole volume (tissue mask, every plane): crop-free
                    roi_subvol = nuclei_vol
                if seg_method == "2d_stitched":
                    p_low, p_high = stitch_percentile_low, stitch_percentile_high
                else:
                    p_low, p_high = flow_percentile_low, flow_percentile_high

                # Use 2D foreground mask for tissue-only percentiles (avoids ring hollow center).
                # ``roi_mask_2d`` was returned by detect_roi_smart (S4) instead of a global.
                mask_cropped = None
                if roi_mask_2d is not None:
                    mask_cropped = roi_mask_2d if tile_grid == "anchored" else roi_mask_2d[y_min:y_max, x_min:x_max]
                    if roi_subvol.shape[0] and mask_cropped.any():
                        roi_pix_low, roi_pix_high = _stretch_percentiles(roi_subvol, p_low, p_high, mask_cropped)
                        logger.info(
                            f"ROI percentiles (mask-aware, {int(mask_cropped.sum()):,} tissue pixels): "
                            f"percentile=[{p_low}, {p_high}] -> pixel_values=[{roi_pix_low:.1f}, {roi_pix_high:.1f}]"
                        )
                    else:
                        roi_pix_low, roi_pix_high = _stretch_percentiles(roi_subvol, p_low, p_high)
                        logger.info(
                            f"ROI percentile values for preprocessing: percentile=[{p_low}, {p_high}] -> "
                            f"pixel_values=[{roi_pix_low:.1f}, {roi_pix_high:.1f}]"
                        )
                else:
                    roi_pix_low, roi_pix_high = _stretch_percentiles(roi_subvol, p_low, p_high)
                    logger.info(
                        f"ROI percentile values for preprocessing: percentile=[{p_low}, {p_high}] -> "
                        f"pixel_values=[{roi_pix_low:.1f}, {roi_pix_high:.1f}]"
                    )

                # Apply preprocessing to FULL volume BEFORE cropping using ROI-derived percentile values
                # This prevents edge artifacts at ROI crop boundaries (FFT/GPU artifacts stay at full volume edges)
                if run_nuclei:
                    if seg_method == "2d_stitched":
                        if stitch_preprocess_enable:
                            logger.info("Applying 2D stitched preprocessing to FULL nuclei volume (before ROI crop)...")
                            nuclei_vol = preprocess_stitched_volume(
                                nuclei_vol,
                                enable=True,
                                stretch_method=stitch_stretch_method,
                                norm3D=stitch_norm3d,
                                percentile=(stitch_percentile_low, stitch_percentile_high),
                                percentile_values=(roi_pix_low, roi_pix_high),
                                invert=stitch_invert,
                                smooth_radius=stitch_smooth_radius,
                                sharpen_radius=stitch_sharpen_radius,
                                noise_floor_enable=stitch_noise_floor_enable,
                                noise_floor_scale=stitch_noise_floor_scale,
                                noise_floor_min=stitch_noise_floor_min,
                                precomputed_noise_floor=precomputed_noise_floor,
                                **stitch_extra,
                                gpu_device=gpu_device,
                            )
                    else:  # 3d_flows or both
                        if flow_preprocess_enable:
                            logger.info("Applying 3D flows preprocessing to FULL nuclei volume (before ROI crop)...")
                            nuclei_vol = preprocess_flow_volume(
                                nuclei_vol,
                                enable=True,
                                stretch_method=flow_stretch_method,
                                norm3D=flow_norm3d,
                                percentile=(flow_percentile_low, flow_percentile_high),
                                percentile_values=(roi_pix_low, roi_pix_high),
                                invert=flow_invert,
                                smooth_radius=flow_smooth_radius,
                                sharpen_radius=flow_sharpen_radius,
                                noise_floor_enable=flow_noise_floor_enable,
                                noise_floor_scale=flow_noise_floor_scale,
                                noise_floor_min=flow_noise_floor_min,
                                precomputed_noise_floor=precomputed_noise_floor,
                                **flow_extra,
                                gpu_device=gpu_device,
                            )

                if run_cyto and cyto_vol is not None:
                    # Compute cyto ROI percentiles separately (cyto channel may have different intensities)
                    cyto_roi_subvol = (
                        cyto_vol if tile_grid == "anchored" else cyto_vol[z_min:z_max, y_min:y_max, x_min:x_max]
                    )
                    if roi_mask_2d is not None and mask_cropped is not None:
                        if cyto_roi_subvol.shape[0] and mask_cropped.any():
                            cyto_roi_pix_low, cyto_roi_pix_high = _stretch_percentiles(
                                cyto_roi_subvol, p_low, p_high, mask_cropped
                            )
                            logger.info(
                                f"Cyto ROI percentiles (mask-aware): [{cyto_roi_pix_low:.1f}, {cyto_roi_pix_high:.1f}]"
                            )
                        else:
                            cyto_roi_pix_low, cyto_roi_pix_high = _stretch_percentiles(cyto_roi_subvol, p_low, p_high)
                            logger.info(
                                f"Cyto ROI percentile values: [{cyto_roi_pix_low:.1f}, {cyto_roi_pix_high:.1f}]"
                            )
                    else:
                        cyto_roi_pix_low, cyto_roi_pix_high = _stretch_percentiles(cyto_roi_subvol, p_low, p_high)
                        logger.info(f"Cyto ROI percentile values: [{cyto_roi_pix_low:.1f}, {cyto_roi_pix_high:.1f}]")

                    # H4: cyto uses its OWN method (cell_method from seg_cell_method) and its
                    # OWN preprocessing values (cell_* from the seg_cell_* prefix) instead of
                    # silently reusing the nuclei seg_method / seg_stitch_* / seg_flow_* values.
                    if cell_method == "2d_stitched":
                        if cell_preprocess_enable:
                            logger.info(
                                "Applying 2D stitched preprocessing to FULL cytoplasm volume (before ROI crop)..."
                            )
                            cyto_vol = preprocess_stitched_volume(
                                cyto_vol,
                                enable=True,
                                stretch_method=cell_stretch_method,
                                norm3D=cell_norm3d,
                                percentile=(cell_percentile_low, cell_percentile_high),
                                percentile_values=(cyto_roi_pix_low, cyto_roi_pix_high),
                                invert=cell_invert,
                                smooth_radius=cell_smooth_radius,
                                sharpen_radius=cell_sharpen_radius,
                                noise_floor_enable=cell_noise_floor_enable,
                                noise_floor_scale=cell_noise_floor_scale,
                                noise_floor_min=cell_noise_floor_min,
                                precomputed_noise_floor=precomputed_noise_floor,
                                **cell_extra,
                                gpu_device=gpu_device,
                            )
                    else:  # 3d_flows or both
                        if cell_preprocess_enable:
                            logger.info("Applying 3D flows preprocessing to FULL cytoplasm volume (before ROI crop)...")
                            cyto_vol = preprocess_flow_volume(
                                cyto_vol,
                                enable=True,
                                stretch_method=cell_stretch_method,
                                norm3D=cell_norm3d,
                                percentile=(cell_percentile_low, cell_percentile_high),
                                percentile_values=(cyto_roi_pix_low, cyto_roi_pix_high),
                                invert=cell_invert,
                                smooth_radius=cell_smooth_radius,
                                sharpen_radius=cell_sharpen_radius,
                                noise_floor_enable=cell_noise_floor_enable,
                                noise_floor_scale=cell_noise_floor_scale,
                                noise_floor_min=cell_noise_floor_min,
                                precomputed_noise_floor=precomputed_noise_floor,
                                **cell_extra,
                                gpu_device=gpu_device,
                            )

                # Crop preprocessed volumes to ROI for faster segmentation
                # Edge artifacts from preprocessing are at full volume boundaries, not here
                logger.info(
                    f"Cropping preprocessed volumes to ROI: Z[{z_min}:{z_max}], Y[{y_min}:{y_max}], X[{x_min}:{x_max}]"
                )
                if tile_grid == "anchored":  # work on the ROI (grown by the halo when on); keep the whole volumes
                    anch_nuc_full, anch_cyto_full = nuclei_vol, cyto_vol
                    anch_box = band_run3d.anchored_box(
                        roi, nuclei_vol.shape, anisotropy, band_run3d.DYNAMICS_HALO if tile_grid_halo else 0
                    )
                    bz0, bz1, by0, by1, bx0, bx1 = anch_box
                    nuclei_vol = nuclei_vol[bz0:bz1, by0:by1, bx0:bx1]
                    if cyto_vol is not None:
                        cyto_vol = cyto_vol[bz0:bz1, by0:by1, bx0:bx1]
                    logger.info(f"seg_tile_grid=anchored: ROI {roi} segmented over {anch_box} of {anch_nuc_full.shape}")
                else:
                    nuclei_vol = nuclei_vol[z_min:z_max, y_min:y_max, x_min:x_max].copy()
                logger.info(f"Nuclei volume cropped: {original_nuclei_shape} -> {nuclei_vol.shape}")

                if cyto_vol is not None and tile_grid != "anchored":
                    cyto_vol = cyto_vol[z_min:z_max, y_min:y_max, x_min:x_max].copy()
                    logger.info(f"Cytoplasm volume cropped: {original_cyto_shape} -> {cyto_vol.shape}")
            else:
                logger.warning("ROI detection returned None; using full volume")
                precomputed_noise_floor = None
        except Exception as e:
            logger.warning(f"ROI detection failed: {e}; proceeding without ROI")
            precomputed_noise_floor = None
        if memfix.enabled("input"):
            # These reference the downsampled input (at downsample 1, the full-resolution input),
            # which preprocessing and the ROI crop have replaced; dropping them lets it be freed.
            roi_vol = roi_subvol = cyto_roi_subvol = z_extra_vols = None
        if memfix.enabled("alloc"):
            # Return ROI detection's CuPy blocks to the driver before Cellpose allocates with torch.
            # Best-effort, as in upsample_masks: a broken runtime must not fail the run here.
            try:
                free_gpu_memory(full=True)
            except Exception:
                logger.debug("CuPy memory-pool free skipped (runtime unavailable)")

    if tile_grid == "anchored" and anch_box is None:  # no ROI crop: the output region is the whole volume
        anch_box = (0, nuclei_vol.shape[0], 0, nuclei_vol.shape[1], 0, nuclei_vol.shape[2])
    anchor: band_run3d.Anchor | None = None
    if tile_grid == "anchored" and anch_box is not None:
        whole = anch_nuc_full if anch_nuc_full is not None else nuclei_vol  # the downsampled volume
        anchor = band_run3d.Anchor(
            (0, 0, 0), anch_box, (int(whole.shape[0]), int(whole.shape[1]), int(whole.shape[2])), tile_grid_halo
        )

    anch_composite: np.ndarray | None = None

    def _eval_volume(cropped: Any, full: Any) -> Any:
        """The array an eval segments: the whole volume when anchored (the anchor names the region), else the crop."""
        return full if anchor is not None and full is not None else cropped

    def _to_roi(masks: Any) -> Any:
        """Anchored masks of the output region, cut back to the ROI (unchanged without an ROI crop)."""
        if anchor is None or roi is None or anch_box is None:
            return masks
        oz, oy, ox = anch_box[0], anch_box[2], anch_box[4]
        z_0, z_1, y_0, y_1, x_0, x_1 = roi
        return np.ascontiguousarray(masks[z_0 - oz : z_1 - oz, y_0 - oy : y_1 - oy, x_0 - ox : x_1 - ox])

    # 6. Nuclei segmentation
    _parallel_inference_completed = False
    if run_nuclei:
        log_step(f"Running nuclei segmentation (method={seg_method})", debug_mode)
        logger.info("Running nuclei segmentation...")

        # Apply preprocessing only if ROI was NOT used (preprocessing was already applied before ROI crop)
        # This handles the case when roi_enable=False or ROI detection returned None
        if not roi_enable or roi is None:
            if seg_method == "2d_stitched":
                if stitch_preprocess_enable:
                    logger.info("Applying 2D stitched preprocessing to nuclei volume (no ROI)...")
                    nuclei_vol = preprocess_stitched_volume(
                        nuclei_vol,
                        enable=True,
                        stretch_method=stitch_stretch_method,
                        norm3D=stitch_norm3d,
                        percentile=(stitch_percentile_low, stitch_percentile_high),
                        invert=stitch_invert,
                        smooth_radius=stitch_smooth_radius,
                        sharpen_radius=stitch_sharpen_radius,
                        noise_floor_enable=stitch_noise_floor_enable,
                        noise_floor_scale=stitch_noise_floor_scale,
                        noise_floor_min=stitch_noise_floor_min,
                        precomputed_noise_floor=None,
                        **stitch_extra,
                        gpu_device=gpu_device,
                    )
            else:  # 3d_flows or both
                if flow_preprocess_enable:
                    logger.info("Applying 3D flows preprocessing to nuclei volume (no ROI)...")
                    nuclei_vol = preprocess_flow_volume(
                        nuclei_vol,
                        enable=True,
                        stretch_method=flow_stretch_method,
                        norm3D=flow_norm3d,
                        percentile=(flow_percentile_low, flow_percentile_high),
                        invert=flow_invert,
                        smooth_radius=flow_smooth_radius,
                        sharpen_radius=flow_sharpen_radius,
                        noise_floor_enable=flow_noise_floor_enable,
                        noise_floor_scale=flow_noise_floor_scale,
                        noise_floor_min=flow_noise_floor_min,
                        precomputed_noise_floor=None,
                        **flow_extra,
                        gpu_device=gpu_device,
                    )

        # Save preprocessed nuclei crop for debugging if enabled
        if save_preprocess_crops:
            # Derive scene folder name from raw_path for scene-specific output
            raw_path_obj = Path(raw_path)
            scene_folder_name = raw_path_obj.name if raw_path_obj.is_dir() else raw_path_obj.stem
            # Output to scene-specific subfolder: project_root/scene_folder/PreprocessCrops/
            if output_dir_override:
                output_dir = Path(output_dir_override)
            else:
                output_dir = Path(project_root) / scene_folder_name

            # Derive base_name from nuclei input file, including scene, channel, and timepoint
            if nuclei_override_path:
                raw_stem = nuclei_override_path.stem
                # Extract channel and timepoint suffixes if present
                channel_match = re.search(r"(_C\d+)(?:_T\d+)?$", raw_stem)
                channel_suffix = channel_match.group(1) if channel_match else ""
                tp_match = re.search(r"(_T\d+)$", raw_stem)
                timepoint_suffix = tp_match.group(1) if tp_match else ""
                # Strip channel and timepoint to get base
                base_name = re.sub(r"(_C\d+(_T\d+)?|_T\d+)$", "", raw_stem)
            else:
                base_name = Path(raw_path).stem
                channel_suffix = ""
                timepoint_suffix = ""
            # Add scene suffix if raw_path is a scene folder (insert before channel)
            scene_match = re.search(r"_[Ss](\d+)$", scene_folder_name)
            if scene_match and not re.search(r"_[Ss]\d+", base_name):
                base_name = base_name + scene_match.group(0)
            # Add channel and timepoint back
            base_name = base_name + channel_suffix + timepoint_suffix
            method_suffix = "_2d_stitched" if seg_method == "2d_stitched" else "_3d_flows"
            save_preprocess_crop(nuclei_vol, output_dir, base_name, f"_nuclei{method_suffix}")

        # === Parallel nuclei/cyto inference on separate GPUs ===
        # When both channels are requested and model_cache has models on 2+ GPU devices,
        # run nuclei (single-channel) and cyto (multichannel composite) inference concurrently.
        _parallel_inference_completed = False
        cyto_future = None
        _inference_executor = None
        _split_allowed = compartment_split_allowed(params)
        if _split_allowed and run_cyto and cyto_vol is not None and model_cache is not None and gpu_device is not None:
            nuclei_pool_map, cyto_pool_map = model_cache
            alt_cyto_devices = sorted(k for k in cyto_pool_map if k >= 0 and k != gpu_device)
            if alt_cyto_devices:
                _cyto_device = alt_cyto_devices[0]
                logger.info(f"Parallel inference enabled: nuclei->GPU {gpu_device}, cyto->GPU {_cyto_device}")

                # Create composite early (both volumes are already preprocessed when ROI is enabled)
                if not roi_enable or roi is None:
                    # Cyto preprocessing for no-ROI case
                    # H4: cyto uses its OWN method/preprocessing (seg_cell_method / seg_cell_* prefix)
                    if cell_method == "2d_stitched":
                        if cell_preprocess_enable:
                            cyto_vol = preprocess_stitched_volume(
                                cyto_vol,
                                enable=True,
                                stretch_method=cell_stretch_method,
                                norm3D=cell_norm3d,
                                percentile=(cell_percentile_low, cell_percentile_high),
                                invert=cell_invert,
                                smooth_radius=cell_smooth_radius,
                                sharpen_radius=cell_sharpen_radius,
                                noise_floor_enable=cell_noise_floor_enable,
                                noise_floor_scale=cell_noise_floor_scale,
                                noise_floor_min=cell_noise_floor_min,
                                precomputed_noise_floor=None,
                                **cell_extra,
                                gpu_device=_cyto_device,
                            )
                    elif cell_preprocess_enable:
                        cyto_vol = preprocess_flow_volume(
                            cyto_vol,
                            enable=True,
                            stretch_method=cell_stretch_method,
                            norm3D=cell_norm3d,
                            percentile=(cell_percentile_low, cell_percentile_high),
                            invert=cell_invert,
                            smooth_radius=cell_smooth_radius,
                            sharpen_radius=cell_sharpen_radius,
                            noise_floor_enable=cell_noise_floor_enable,
                            noise_floor_scale=cell_noise_floor_scale,
                            noise_floor_min=cell_noise_floor_min,
                            precomputed_noise_floor=None,
                            **cell_extra,
                            gpu_device=_cyto_device,
                        )

                composite = create_composite_image(nuclei_vol, cyto_vol)

                anch_composite = (
                    create_composite_image(anch_nuc_full, anch_cyto_full)
                    if anchor is not None and anch_nuc_full is not None
                    else None
                )
                logger.info(f"Created composite for parallel inference: {composite.shape} (Z, C, Y, X)")

                def _infer_nuclei():
                    nuc_model = nuclei_cp_model or _borrow_model_from_pool(model_cache, gpu_device, "nuclei")
                    _borrowed = nuc_model is not nuclei_cp_model
                    if nuc_model is None:
                        raise RuntimeError(f"No nuclei model for device {gpu_device}")
                    try:
                        with (
                            performance_timer(
                                "nuclei_cellpose_inference", scene=_perf_scene, timepoint=_perf_tp, method=seg_method
                            ),
                            network_progress.scope("nuclei"),
                        ):
                            if seg_method == "2d_stitched":
                                masks, _, _ = eval_2d_stitched(
                                    model=nuc_model,
                                    volume=_eval_volume(nuclei_vol, anch_nuc_full),
                                    stitch_threshold=nuclei_stitch_threshold,
                                    flow_threshold=nuclei_flow_threshold,
                                    cellprob_threshold=nuclei_cellprob_threshold,
                                    batch_size=batch_size,
                                    anisotropy=anisotropy,
                                    min_size=nuclei_min_size,
                                    channel_axis=None,
                                    normalize=nuclei_normalize,
                                    niter=nuclei_niter,
                                    gpu_device=gpu_device,
                                    return_flows=False,
                                    anchor=anchor,
                                )
                            else:
                                masks, _, _ = eval_3d_flows(
                                    model=nuc_model,
                                    volume=_eval_volume(nuclei_vol, anch_nuc_full),
                                    flow_threshold=nuclei_flow_threshold,
                                    cellprob_threshold=nuclei_cellprob_threshold,
                                    batch_size=batch_size,
                                    flow3D_smooth=nuclei_flow3D_smooth,
                                    anisotropy=anisotropy,
                                    min_size=nuclei_min_size,
                                    channel_axis=None,
                                    normalize=nuclei_normalize,
                                    niter=nuclei_niter,
                                    gpu_device=gpu_device,
                                    return_flows=False,
                                    anchor=anchor,
                                )
                        return masks
                    finally:
                        if _borrowed:
                            _return_model_to_pool(model_cache, gpu_device, "nuclei", nuc_model)

                def _infer_cyto():
                    cyt_model = cyto_cp_model or _borrow_model_from_pool(model_cache, _cyto_device, "cyto")
                    _borrowed = cyt_model is not cyto_cp_model
                    if cyt_model is None:
                        raise RuntimeError(f"No cyto model for device {_cyto_device}")
                    try:
                        # H4: cyto inference method follows seg_cell_method (cell_method),
                        # not the nuclei seg_method.
                        with (
                            performance_timer(
                                "cyto_cellpose_inference", scene=_perf_scene, timepoint=_perf_tp, method=cell_method
                            ),
                            network_progress.scope("cells"),
                        ):
                            if cell_method == "2d_stitched":
                                masks, _, _ = eval_2d_stitched(
                                    model=cyt_model,
                                    volume=_eval_volume(composite, anch_composite),
                                    stitch_threshold=cell_stitch_threshold,
                                    flow_threshold=cell_flow_threshold,
                                    cellprob_threshold=cell_cellprob_threshold,
                                    batch_size=batch_size,
                                    anisotropy=anisotropy,
                                    min_size=cell_min_size,
                                    channel_axis=1,
                                    normalize=cell_normalize,
                                    niter=cell_niter,
                                    gpu_device=_cyto_device,
                                    return_flows=False,
                                    anchor=anchor,
                                )
                            else:
                                masks, _, _ = eval_3d_flows(
                                    model=cyt_model,
                                    volume=_eval_volume(composite, anch_composite),
                                    flow_threshold=cell_flow_threshold,
                                    cellprob_threshold=cell_cellprob_threshold,
                                    batch_size=batch_size,
                                    flow3D_smooth=cell_flow3D_smooth,
                                    anisotropy=anisotropy,
                                    min_size=cell_min_size,
                                    channel_axis=1,
                                    normalize=cell_normalize,
                                    niter=cell_niter,
                                    gpu_device=_cyto_device,
                                    return_flows=False,
                                    anchor=anchor,
                                )
                        return masks
                    finally:
                        if _borrowed:
                            _return_model_to_pool(model_cache, _cyto_device, "cyto", cyt_model)

                try:
                    _inference_executor = ThreadPoolExecutor(max_workers=2)
                    nuc_future = _inference_executor.submit(_infer_nuclei)
                    cyto_future = _inference_executor.submit(_infer_cyto)
                    # Get nuclei masks immediately — cyto continues in background.
                    # This lets nuclei post-processing (filtering, uncrop, upsample)
                    # overlap with cyto inference + mask dynamics.
                    nuclei_masks = nuc_future.result()
                    _parallel_inference_completed = True
                    logger.info("Nuclei inference complete (cyto still running in background)")
                except Exception as e:
                    logger.warning(f"Parallel inference failed, falling back to sequential: {e}")
                    _parallel_inference_completed = False
                    nuclei_masks = None
                    cyto_masks = None
                    cyto_future = None
                    try:
                        _inference_executor.shutdown(wait=False)
                    except Exception:
                        pass

        # Borrow nuclei model from pool just before GPU eval (tight scope)
        if not _parallel_inference_completed and nuclei_cp_model is None and model_cache is not None:
            nuclei_cp_model = _borrow_model_from_pool(model_cache, gpu_device, "nuclei")
            _nuc_borrowed = nuclei_cp_model is not None

        if not _parallel_inference_completed and nuclei_cp_model is None:
            raise RuntimeError(
                f"No nuclei model available for device {gpu_device}. "
                f"Model pool may be exhausted or all models stuck in use."
            )

        # Run Cellpose segmentation (skip if parallel inference already completed)
        if not _parallel_inference_completed:
            try:
                with (
                    performance_timer(
                        "nuclei_cellpose_inference", scene=_perf_scene, timepoint=_perf_tp, method=seg_method
                    ),
                    network_progress.scope("nuclei"),
                ):
                    if seg_method == "2d_stitched":
                        nuclei_masks, _, _ = eval_2d_stitched(
                            model=nuclei_cp_model,
                            volume=_eval_volume(nuclei_vol, anch_nuc_full),
                            stitch_threshold=nuclei_stitch_threshold,
                            flow_threshold=nuclei_flow_threshold,
                            cellprob_threshold=nuclei_cellprob_threshold,
                            batch_size=batch_size,
                            anisotropy=anisotropy,
                            min_size=nuclei_min_size,
                            channel_axis=None,
                            normalize=nuclei_normalize,
                            niter=nuclei_niter,
                            gpu_device=gpu_device,
                            return_flows=False,
                            anchor=anchor,
                        )
                    else:
                        nuclei_masks, _, _ = eval_3d_flows(
                            model=nuclei_cp_model,
                            volume=_eval_volume(nuclei_vol, anch_nuc_full),
                            flow_threshold=nuclei_flow_threshold,
                            cellprob_threshold=nuclei_cellprob_threshold,
                            batch_size=batch_size,
                            flow3D_smooth=nuclei_flow3D_smooth,
                            anisotropy=anisotropy,
                            min_size=nuclei_min_size,
                            channel_axis=None,
                            normalize=nuclei_normalize,
                            niter=nuclei_niter,
                            gpu_device=gpu_device,
                            return_flows=False,
                            anchor=anchor,
                        )
            except Exception as e:
                logger.error(f"Nuclei Cellpose segmentation failed: {e}")
                raise
            finally:
                if _nuc_borrowed:
                    _return_model_to_pool(model_cache, gpu_device, "nuclei", nuclei_cp_model)
                    nuclei_cp_model = None
                    _nuc_borrowed = False

        # Apply filtering (if enabled) - done regardless of whether masks were loaded or from Cellpose
        try:
            filtered_count = nuclei_masks.max()
            if enable_filtering:
                log_step(f"Filtering nuclei objects (min_z_slices={min_z_slices}, min_volume={min_volume})", debug_mode)
                logger.info(f"Filtering nuclei objects (min_z_slices={min_z_slices}, min_volume={min_volume})...")
                t_start = time.time()
                unfiltered_count = nuclei_masks.max()
                nuclei_masks = filter_single_slice_objects(
                    nuclei_masks,
                    min_z_slices=min_z_slices,
                    min_volume=min_volume,
                    use_gpu=use_gpu_filtering,
                )
                filtered_count = nuclei_masks.max()
                logger.info(
                    f"Nuclei filtering: {unfiltered_count} -> {filtered_count} objects (removed {unfiltered_count - filtered_count})"
                )
                log_step(
                    f"Filtered {unfiltered_count - filtered_count} objects in {time.time() - t_start:.2f}s", debug_mode
                )
            else:
                logger.info(f"Object filtering disabled - skipping nuclei filtering (objects={filtered_count})")

            # Derive scene folder name and base_name for output (needed for metadata and optional crops)
            raw_path_obj = Path(raw_path)
            scene_folder_name = raw_path_obj.name if raw_path_obj.is_dir() else raw_path_obj.stem
            output_dir = Path(project_root) / scene_folder_name

            if nuclei_override_path:
                raw_stem = nuclei_override_path.stem
                channel_match = re.search(r"(_C\d+)(?:_T\d+)?$", raw_stem)
                channel_suffix = channel_match.group(1) if channel_match else ""
                tp_match = re.search(r"(_T\d+)$", raw_stem)
                timepoint_suffix = tp_match.group(1) if tp_match else ""
                base_name = re.sub(r"_C\d+(_T\d+)?$", "", raw_stem)
            else:
                base_name = Path(raw_path).stem
                channel_suffix = ""
                timepoint_suffix = ""
            scene_match = re.search(r"_[Ss](\d+)$", scene_folder_name)
            if scene_match and not re.search(r"_[Ss]\d+", base_name):
                base_name = base_name + scene_match.group(0)
            base_name = base_name + channel_suffix + timepoint_suffix
            method_suffix = "_2d_stitched" if seg_method == "2d_stitched" else "_3d_flows"

            # Merged-nuclei detection + re-segmentation (S1). Runs on the cropped,
            # preprocessed nuclei volume/mask BEFORE un-cropping so crop coords
            # line up. Previously fully plumbed but never invoked.
            if enable_merged:
                from .reseg_settings import ResegSettings

                try:
                    with performance_timer(
                        "nuclei_merge_resegmentation", scene=_perf_scene, timepoint=_perf_tp, method=seg_method
                    ):
                        nuclei_masks = _run_merge_detection_and_resegmentation(
                            nuclei_masks,
                            nuclei_vol,
                            model=nuclei_cp_model,
                            model_cache=model_cache,
                            gpu_device=gpu_device,
                            anisotropy=anisotropy,
                            output_dir=output_dir,
                            base_name=base_name,
                            merged_volume_threshold=merged_volume_threshold,
                            merged_z_peak_threshold=merged_z_peak_threshold,
                            merged_score_threshold=merged_score_threshold,
                            merged_smoothing_sigma=merged_smoothing_sigma,
                            merged_peak_height_ratio=merged_peak_height_ratio,
                            merged_peak_prominence_ratio=merged_peak_prominence_ratio,
                            merged_peak_distance=merged_peak_distance,
                            merged_padding=merged_padding,
                            merged_min_overlap_ratio=merged_min_overlap_ratio,
                            reseg_batch_size=reseg_batch_size,
                            save_analysis=save_merged_analysis_enabled,
                            save_crops=save_merged_crops_enabled,
                            crop_preprocess_kwargs=crop_preprocess_kwargs,
                            # Read through ResegSettings so the pipeline and the
                            # review GUI resolve the seg_reseg_* keys with one
                            # set of rules and cannot disagree about them.
                            reseg_eval_kwargs=ResegSettings.from_params(params).eval_kwargs(),
                        )
                except Exception as merge_e:
                    # Merge re-segmentation is an enhancement; never fail the
                    # whole segmentation run if it errors.
                    logger.warning(f"Merged-nuclei re-segmentation failed: {merge_e}")

            nuclei_masks = _to_roi(nuclei_masks)  # anchored: the halo was context; the ROI is the output

            # Save preprocessed segmentation crops for debugging if enabled (before un-cropping/upsampling)
            if save_preprocess_seg_crops:
                submit_async_postprocess(
                    save_preprocess_crop,
                    narrow_label_dtype(nuclei_masks),
                    output_dir,
                    base_name,
                    f"_nuclei{method_suffix}_masks",
                )

            # Always save metadata (ROI bounding box, downsample, original shape) so
            # "Load from Saved Masks" can correctly un-crop and upsample later.
            save_segmentation_metadata(
                output_dir,
                base_name,
                f"_nuclei{method_suffix}_masks",
                original_shape=original_nuclei_shape,
                downsample=downsample,
                roi=roi,
            )

            # Un-crop and upsample masks to original volume dimensions
            nuclei_masks = uncrop_and_upsample_masks(nuclei_masks, original_nuclei_shape, downsample, roi)

            logger.info(f"[OK] Nuclei segmentation complete: {filtered_count} objects")

        except Exception as e:
            logger.error(f"Nuclei segmentation failed: {e}")
            raise

    # 7. Cytoplasm segmentation (composite if both channels)
    if run_cyto:
        if cyto_vol is None:
            logger.error("Cytoplasm segmentation requested but cyto_vol is None. Skipping.")
        else:
            # If parallel inference is running, wait for cyto result now.
            # Nuclei post-processing above already overlapped with cyto inference.
            if _parallel_inference_completed and cyto_future is not None:
                cyto_masks = cyto_future.result()
                _inference_executor.shutdown(wait=False)
                logger.info("Parallel nuclei/cyto inference complete")

            log_step(f"Running cytoplasm segmentation (method={seg_method})", debug_mode)
            logger.info("Running cytoplasm segmentation...")
            try:
                # Apply preprocessing only if ROI was NOT used (preprocessing was already applied before ROI crop).
                # H4: the cyto channel uses its OWN method (cell_method from seg_cell_method)
                # and its OWN preprocessing values (cell_* from the seg_cell_* prefix) instead of
                # silently reusing the nuclei seg_method / seg_stitch_* / seg_flow_* values.
                if not roi_enable or roi is None:
                    if cell_method == "2d_stitched":
                        if cell_preprocess_enable:
                            logger.info("Applying 2D stitched preprocessing to cytoplasm volume (no ROI)...")
                            cyto_vol = preprocess_stitched_volume(
                                cyto_vol,
                                enable=True,
                                stretch_method=cell_stretch_method,
                                norm3D=cell_norm3d,
                                percentile=(cell_percentile_low, cell_percentile_high),
                                invert=cell_invert,
                                smooth_radius=cell_smooth_radius,
                                sharpen_radius=cell_sharpen_radius,
                                noise_floor_enable=cell_noise_floor_enable,
                                noise_floor_scale=cell_noise_floor_scale,
                                noise_floor_min=cell_noise_floor_min,
                                precomputed_noise_floor=None,
                                **cell_extra,
                                gpu_device=gpu_device,
                            )
                    else:  # 3d_flows or both
                        if cell_preprocess_enable:
                            logger.info("Applying 3D flows preprocessing to cytoplasm volume (no ROI)...")
                            cyto_vol = preprocess_flow_volume(
                                cyto_vol,
                                enable=True,
                                stretch_method=cell_stretch_method,
                                norm3D=cell_norm3d,
                                percentile=(cell_percentile_low, cell_percentile_high),
                                invert=cell_invert,
                                smooth_radius=cell_smooth_radius,
                                sharpen_radius=cell_sharpen_radius,
                                noise_floor_enable=cell_noise_floor_enable,
                                noise_floor_scale=cell_noise_floor_scale,
                                noise_floor_min=cell_noise_floor_min,
                                precomputed_noise_floor=None,
                                **cell_extra,
                                gpu_device=gpu_device,
                            )

                # Save preprocessed cyto crop for debugging if enabled
                if save_preprocess_crops:
                    # Derive scene folder name from raw_path for scene-specific output
                    raw_path_obj = Path(raw_path)
                    scene_folder_name = raw_path_obj.name if raw_path_obj.is_dir() else raw_path_obj.stem
                    # Output to scene-specific subfolder: project_root/scene_folder/PreprocessCrops/
                    output_dir = Path(project_root) / scene_folder_name

                    # Derive base_name from cyto input file (or nuclei if no cyto override)
                    source_path = cyto_override_path if cyto_override_path else nuclei_override_path
                    if source_path:
                        raw_stem = source_path.stem
                        # Extract channel and timepoint suffixes if present
                        channel_match = re.search(r"(_C\d+)(?:_T\d+)?$", raw_stem)
                        channel_suffix = channel_match.group(1) if channel_match else ""
                        tp_match = re.search(r"(_T\d+)$", raw_stem)
                        timepoint_suffix = tp_match.group(1) if tp_match else ""
                        # Strip channel and timepoint to get base
                        base_name = re.sub(r"_C\d+(_T\d+)?$", "", raw_stem)
                    else:
                        base_name = Path(raw_path).stem
                        channel_suffix = ""
                        timepoint_suffix = ""
                    # Add scene suffix if raw_path is a scene folder (insert before channel)
                    scene_match = re.search(r"_[Ss](\d+)$", scene_folder_name)
                    if scene_match and not re.search(r"_[Ss]\d+", base_name):
                        base_name = base_name + scene_match.group(0)
                    # Add channel and timepoint back
                    base_name = base_name + channel_suffix + timepoint_suffix
                    method_suffix = "_2d_stitched" if seg_method == "2d_stitched" else "_3d_flows"
                    submit_async_postprocess(
                        save_preprocess_crop, cyto_vol, output_dir, base_name, f"_cyto{method_suffix}"
                    )

                # Preprocess nuclei channel for composite if not already done
                # (nuclei preprocessing is skipped when run_nuclei=False, but we need it for composite)
                anch_whole = not run_nuclei and anchor is not None and anch_nuc_full is not None
                if anch_whole:  # anchored: stretch the whole volume (crop-free percentiles), then cut the region
                    nuclei_vol = anch_nuc_full
                if not run_nuclei:
                    if seg_method == "2d_stitched":
                        if stitch_preprocess_enable:
                            logger.info("Applying 2D stitched preprocessing to nuclei volume for composite...")
                            nuclei_vol = preprocess_stitched_volume(
                                nuclei_vol,
                                enable=True,
                                stretch_method=stitch_stretch_method,
                                norm3D=stitch_norm3d,
                                percentile=(stitch_percentile_low, stitch_percentile_high),
                                invert=stitch_invert,
                                smooth_radius=stitch_smooth_radius,
                                sharpen_radius=stitch_sharpen_radius,
                                noise_floor_enable=stitch_noise_floor_enable,
                                noise_floor_scale=stitch_noise_floor_scale,
                                noise_floor_min=stitch_noise_floor_min,
                                precomputed_noise_floor=None,
                                **stitch_extra,
                                gpu_device=gpu_device,
                            )
                    else:  # 3d_flows
                        if flow_preprocess_enable:
                            logger.info("Applying 3D flows preprocessing to nuclei volume for composite...")
                            nuclei_vol = preprocess_flow_volume(
                                nuclei_vol,
                                enable=True,
                                stretch_method=flow_stretch_method,
                                norm3D=flow_norm3d,
                                percentile=(flow_percentile_low, flow_percentile_high),
                                invert=flow_invert,
                                smooth_radius=flow_smooth_radius,
                                sharpen_radius=flow_sharpen_radius,
                                noise_floor_enable=flow_noise_floor_enable,
                                noise_floor_scale=flow_noise_floor_scale,
                                noise_floor_min=flow_noise_floor_min,
                                precomputed_noise_floor=None,
                                **flow_extra,
                                gpu_device=gpu_device,
                            )

                if anch_whole and anch_box is not None:
                    anch_nuc_full = nuclei_vol
                    nuclei_vol = nuclei_vol[
                        anch_box[0] : anch_box[1], anch_box[2] : anch_box[3], anch_box[4] : anch_box[5]
                    ]

                # Create composite (nuclei + cyto) - results in 4D (Z, 2, Y, X)
                # Both nuclei_vol and cyto_vol should now be preprocessed (float32 [0,1])
                t_start = time.time()
                composite = create_composite_image(nuclei_vol, cyto_vol)
                anch_composite = (
                    create_composite_image(anch_nuc_full, anch_cyto_full)
                    if anchor is not None and anch_nuc_full is not None
                    else None
                )
                logger.info(f"Created composite: {composite.shape} (Z, C, Y, X)")
                log_array_operation(
                    "Created composite image", composite.shape, str(composite.dtype), time.time() - t_start, debug_mode
                )

                # Save composite for debugging if enabled
                if save_preprocess_crops:
                    # Derive scene folder name from raw_path for scene-specific output
                    raw_path_obj = Path(raw_path)
                    scene_folder_name = raw_path_obj.name if raw_path_obj.is_dir() else raw_path_obj.stem
                    # Output to scene-specific subfolder: project_root/scene_folder/PreprocessCrops/
                    output_dir = Path(project_root) / scene_folder_name

                    # Derive base_name from nuclei input file, including scene and timepoint
                    # (composite uses both channels, so we use nuclei for base naming)
                    if nuclei_override_path:
                        raw_stem = nuclei_override_path.stem
                        # Extract timepoint suffix if present (no channel for composite)
                        tp_match = re.search(r"(_T\d+)$", raw_stem)
                        timepoint_suffix = tp_match.group(1) if tp_match else ""
                        # Strip channel and timepoint to get base
                        base_name = re.sub(r"_C\d+(_T\d+)?$", "", raw_stem)
                    else:
                        base_name = Path(raw_path).stem
                        timepoint_suffix = ""
                    # Add scene suffix if raw_path is a scene folder
                    scene_match = re.search(r"_[Ss](\d+)$", scene_folder_name)
                    if scene_match and not re.search(r"_[Ss]\d+", base_name):
                        base_name = base_name + scene_match.group(0)
                    # Add timepoint back (no channel for composite - it's multi-channel)
                    base_name = base_name + timepoint_suffix
                    method_suffix = "_2d_stitched" if seg_method == "2d_stitched" else "_3d_flows"
                    submit_async_postprocess(
                        save_preprocess_crop, composite, output_dir, base_name, f"_composite{method_suffix}_raw"
                    )

                # Borrow cyto model and run inference (skip if parallel already completed)
                if not _parallel_inference_completed:
                    if cyto_cp_model is None and model_cache is not None:
                        cyto_cp_model = _borrow_model_from_pool(model_cache, gpu_device, "cyto")
                        _cyto_borrowed = cyto_cp_model is not None

                    if cyto_cp_model is None:
                        raise RuntimeError(
                            f"No cytoplasm model available for device {gpu_device}. "
                            f"Model pool may be exhausted or all models stuck in use."
                        )

                    try:
                        # H4: cyto inference method follows seg_cell_method (cell_method),
                        # not the nuclei seg_method.
                        with (
                            performance_timer(
                                "cyto_cellpose_inference", scene=_perf_scene, timepoint=_perf_tp, method=cell_method
                            ),
                            network_progress.scope("cells"),
                        ):
                            if cell_method == "2d_stitched":
                                cyto_masks, _, _ = eval_2d_stitched(
                                    model=cyto_cp_model,
                                    volume=_eval_volume(composite, anch_composite),
                                    stitch_threshold=cell_stitch_threshold,
                                    flow_threshold=cell_flow_threshold,
                                    cellprob_threshold=cell_cellprob_threshold,
                                    batch_size=batch_size,
                                    anisotropy=anisotropy,
                                    min_size=cell_min_size,
                                    channel_axis=1,
                                    normalize=cell_normalize,
                                    niter=cell_niter,
                                    gpu_device=gpu_device,
                                    return_flows=False,
                                    anchor=anchor,
                                )
                            else:
                                cyto_masks, _, _ = eval_3d_flows(
                                    model=cyto_cp_model,
                                    volume=_eval_volume(composite, anch_composite),
                                    flow_threshold=cell_flow_threshold,
                                    cellprob_threshold=cell_cellprob_threshold,
                                    batch_size=batch_size,
                                    flow3D_smooth=cell_flow3D_smooth,
                                    anisotropy=anisotropy,
                                    min_size=cell_min_size,
                                    channel_axis=1,
                                    normalize=cell_normalize,
                                    niter=cell_niter,
                                    gpu_device=gpu_device,
                                    return_flows=False,
                                    anchor=anchor,
                                )
                    finally:
                        if _cyto_borrowed:
                            _return_model_to_pool(model_cache, gpu_device, "cyto", cyto_cp_model)
                            cyto_cp_model = None
                            _cyto_borrowed = False

                # Apply filtering (if enabled)
                if enable_filtering:
                    logger.info(
                        f"Filtering cytoplasm objects (min_z_slices={min_z_slices}, min_volume={min_volume})..."
                    )
                    unfiltered_count = cyto_masks.max()
                    cyto_masks = filter_single_slice_objects(
                        cyto_masks,
                        min_z_slices=min_z_slices,
                        min_volume=min_volume,
                        use_gpu=use_gpu_filtering,
                    )
                    filtered_count = cyto_masks.max()
                    logger.info(
                        f"Cytoplasm filtering: {unfiltered_count} -> {filtered_count} objects (removed {unfiltered_count - filtered_count})"
                    )
                else:
                    logger.info("Object filtering disabled - skipping cytoplasm filtering")

                # NOTE: Filter by nuclei is done AFTER un-cropping and upsampling below
                # to ensure both masks are in the same coordinate space

                # Derive scene folder name and base_name for cyto output
                raw_path_obj = Path(raw_path)
                scene_folder_name = raw_path_obj.name if raw_path_obj.is_dir() else raw_path_obj.stem
                output_dir = Path(project_root) / scene_folder_name

                source_path = cyto_override_path if cyto_override_path else nuclei_override_path
                if source_path:
                    raw_stem = source_path.stem
                    channel_match = re.search(r"(_C\d+)(?:_T\d+)?$", raw_stem)
                    channel_suffix = channel_match.group(1) if channel_match else ""
                    tp_match = re.search(r"(_T\d+)$", raw_stem)
                    timepoint_suffix = tp_match.group(1) if tp_match else ""
                    base_name = re.sub(r"_C\d+(_T\d+)?$", "", raw_stem)
                else:
                    base_name = Path(raw_path).stem
                    channel_suffix = ""
                    timepoint_suffix = ""
                scene_match = re.search(r"_[Ss](\d+)$", scene_folder_name)
                if scene_match and not re.search(r"_[Ss]\d+", base_name):
                    base_name = base_name + scene_match.group(0)
                base_name = base_name + channel_suffix + timepoint_suffix
                method_suffix = "_2d_stitched" if seg_method == "2d_stitched" else "_3d_flows"

                cyto_masks = _to_roi(cyto_masks)  # anchored: the halo was context; the ROI is the output

                # Save preprocessed segmentation crops for debugging if enabled (before un-cropping/upsampling)
                if save_preprocess_seg_crops:
                    submit_async_postprocess(
                        save_preprocess_crop,
                        narrow_label_dtype(cyto_masks),
                        output_dir,
                        base_name,
                        f"_cyto{method_suffix}_masks",
                    )

                # Always save metadata (ROI bounding box, downsample, original shape) so
                # "Load from Saved Masks" can correctly un-crop and upsample later.
                save_segmentation_metadata(
                    output_dir,
                    base_name,
                    f"_cyto{method_suffix}_masks",
                    original_shape=original_cyto_shape,
                    downsample=downsample,
                    roi=roi,
                )

                # Un-crop and upsample masks to original volume dimensions
                cyto_masks = uncrop_and_upsample_masks(cyto_masks, original_cyto_shape, downsample, roi)

                # Fix disconnected fragments BEFORE harmonization (if enabled)
                if fix_fragments_before:
                    logger.info(
                        f"Fixing disconnected fragments BEFORE harmonization (max_pct={fragment_max_pct:.1%})..."
                    )
                    with bind_gpu_device(gpu_device):
                        if nuclei_masks is not None:
                            nuclei_masks, nuc_reassigned = fix_plane_disconnected_fragments(
                                nuclei_masks, fragment_max_pct=fragment_max_pct, use_gpu=True
                            )
                            if nuc_reassigned > 0:
                                logger.info(f"Fixed {nuc_reassigned} nuclei voxels before harmonization")
                        if cyto_masks is not None:
                            cyto_masks, cyto_reassigned = fix_plane_disconnected_fragments(
                                cyto_masks, fragment_max_pct=fragment_max_pct, use_gpu=True
                            )
                            if cyto_reassigned > 0:
                                logger.info(f"Fixed {cyto_reassigned} cytoplasm voxels before harmonization")

                # Harmonize nuclei and cytoplasm masks (match IDs, filter, handle boundaries)
                # This is done AFTER un-cropping and upsampling to ensure both masks are in same coordinate space
                if nuclei_masks is not None and relabel_mode != "none":
                    if cyto_masks.shape != nuclei_masks.shape:
                        logger.warning(
                            f"Shape mismatch: cyto_masks {cyto_masks.shape} vs nuclei_masks {nuclei_masks.shape}. Skipping mask harmonization."
                        )
                    else:
                        nuclei_masks = _merge_nuclei(nuclei_masks)
                        before_harmonize = cyto_masks.max()
                        with performance_timer(
                            "mask_harmonization", scene=_perf_scene, timepoint=_perf_tp, mode=relabel_mode
                        ):
                            with bind_gpu_device(gpu_device):
                                nuclei_masks, cyto_masks = harmonize_nuclei_cell_masks_fast(
                                    nuclei_masks=nuclei_masks,
                                    cyto_masks=cyto_masks,
                                    relabel_mode=relabel_mode,
                                    boundary_mode=boundary_mode,
                                    keep_unmatched=keep_unmatched,
                                    ensure_sequential=ensure_sequential,
                                    use_gpu=True,  # Use GPU acceleration
                                )
                        after_harmonize = cyto_masks.max()
                        logger.info(
                            f"Mask harmonization complete: {before_harmonize} -> {after_harmonize} matched cell objects"
                        )

                        # Fix disconnected fragments AFTER harmonization (if enabled)
                        if fix_fragments_after:
                            logger.info(
                                f"Fixing disconnected fragments AFTER harmonization (max_pct={fragment_max_pct:.1%})..."
                            )
                            with bind_gpu_device(gpu_device):
                                nuclei_masks, nuc_reassigned = fix_plane_disconnected_fragments(
                                    nuclei_masks, fragment_max_pct=fragment_max_pct, use_gpu=True
                                )
                                if nuc_reassigned > 0:
                                    logger.info(f"Fixed {nuc_reassigned} nuclei voxels after harmonization")
                                cyto_masks, cyto_reassigned = fix_plane_disconnected_fragments(
                                    cyto_masks, fragment_max_pct=fragment_max_pct, use_gpu=True
                                )
                                if cyto_reassigned > 0:
                                    logger.info(f"Fixed {cyto_reassigned} cytoplasm voxels after harmonization")
                elif filter_cyto_by_nuclei_enabled and nuclei_masks is not None:
                    # Legacy fallback: just filter without ID matching
                    logger.info("Using legacy filter (relabel_mode=none but filter enabled)")
                    if cyto_masks.shape == nuclei_masks.shape:
                        cyto_masks = filter_cyto_by_nuclei(cyto_masks, nuclei_masks)

                logger.info(f"[OK] Cytoplasm segmentation complete: {cyto_masks.max()} objects")

            except Exception as e:
                logger.error(f"Cytoplasm segmentation failed: {e}")
                raise

    # Return masks and input filenames for proper output naming
    log_step("Segmentation pipeline complete", debug_mode)

    nuclei_stem, cyto_stem = _output_stems(raw_path, nuclei_input_path, cyto_input_path)

    nuclei_masks = _merge_nuclei(nuclei_masks)
    return nuclei_masks, cyto_masks, nuclei_stem, cyto_stem


def filter_cyto_by_nuclei(
    cyto_masks: np.ndarray,
    nuclei_masks: np.ndarray,
) -> np.ndarray:
    """
    Filter cytoplasm masks to keep only regions overlapping with nuclei.

    Parameters
    ----------
    cyto_masks : np.ndarray
        Cytoplasm segmentation masks (Z, Y, X)
    nuclei_masks : np.ndarray
        Nuclei segmentation masks (Z, Y, X)

    Returns
    -------
    filtered_masks : np.ndarray
        Cytoplasm masks filtered by nuclei overlap
    """
    filtered = np.zeros_like(cyto_masks)
    nuclei_binary = nuclei_masks > 0

    # For each cyto object, check if it overlaps with nuclei
    cyto_ids = np.unique(cyto_masks)
    new_id = 1

    for cyto_id in cyto_ids[cyto_ids > 0]:
        cyto_mask = cyto_masks == cyto_id
        overlap = np.logical_and(cyto_mask, nuclei_binary)

        if overlap.sum() > 0:  # Has nuclei overlap
            filtered[cyto_mask] = new_id
            new_id += 1

    logger.info(f"Filtered cytoplasm: {cyto_ids.max()} -> {new_id - 1} objects")
    return filtered


def extract_timepoint_from_filename(filename: str) -> int | None:
    """
    Extract timepoint number from filename pattern like 'data_S0_S0_C0_T0055.tif'.

    Returns the timepoint number directly from the filename.
    T0001 = timepoint 1, T0002 = timepoint 2, etc.
    Returns None if no timepoint pattern is found.
    """
    # Match pattern like _T0055 or _T55 at end of filename (before extension)
    match = re.search(r"_T(\d+)(?:\.[^.]+)?$", filename, re.IGNORECASE)
    if match:
        # Return timepoint number directly (T0001 = 1, T0002 = 2, etc.)
        return int(match.group(1))
    return None


def staged_segmentation_window(raw_path: str | Path, params: dict[str, Any]) -> tuple[int, int] | None:
    """The staged ``T`` numbers a segmentation run selects, or ``None`` for all.

    The window is the file list's ``tp_start``/``tp_end`` when both are set (the preprocess
    stage's ``PreprocessRequest.timepoints``), else ``tp_range``; ``params["scene"]`` names
    the scene. Preprocessing applies it once, where the source is read; segmentation reads
    the staged copy, so it selects by the numbers the staged files carry
    (``staged_timepoint_window``) and a timepoint staged by an earlier, wider run is not
    segmented again. ``bfs batch`` and the GUI Segment page both select through this.
    """
    from bfs2.preprocessing.denoise import parse_timepoint_range
    from bfs2.preprocessing.raw_extraction import staged_timepoint_window

    tp_start, tp_end = params.get("tp_start"), params.get("tp_end")
    window = f"{int(float(tp_start))}-{int(float(tp_end))}" if tp_start and tp_end else params.get("tp_range")
    if not window:
        return None
    if not str(raw_path).strip():
        # No source to map through (a GUI project with no raw path): the window as written.
        return parse_timepoint_range(window)
    return staged_timepoint_window(raw_path, {**params, "tp_range": window}, params.get("scene"))


def files_in_timepoint_window(files: list[Path], window: tuple[int, int] | None) -> list[Path]:
    """``files`` whose ``T`` lies in ``window``; a file with no ``T`` in its name is kept."""
    if window is None:
        return list(files)
    kept = []
    for f in files:
        t = extract_timepoint_from_filename(f.name)
        if t is None or window[0] <= t <= window[1]:
            kept.append(f)
    return kept


def _scene_from_filename(name: str) -> str:
    """Return the '_S<n>' scene token (uppercased) from a filename, or ''.

    Case-insensitive so filenames like ``..._s0_C0_T0001.tif`` tokenize
    the same as ``..._S0_C0_T0001.tif`` — the rest of the batch code
    already accepts lowercase ``_s<n>``, and returning ``''`` for those
    would let unrelated scenes collide on the empty-string scene key in
    :func:`_index_by_timepoint`.
    """
    m = re.search(r"(_S\d+)(?:_|$)", name, re.IGNORECASE)
    return m.group(1).upper() if m else ""


def _scene_from_path(path: Path) -> str:
    """Return the scene token for ``path``, falling back to the parent dir.

    Prefers the ``_S<n>`` token in the filename but accepts it in the parent
    directory name when the basename doesn't carry one. Without the fallback,
    files discovered from per-scene subfolders (``.../scene_S0/x.tif``,
    ``.../scene_S1/x.tif``) that lack a scene token in the basename would
    collide on the empty-string key in :func:`_index_by_timepoint` and
    falsely raise "duplicate timepoint" across unrelated scenes. Matching
    is case-insensitive; the returned token is always uppercase so the
    ``(scene, tp)`` keys stay canonical.
    """
    name_scene = _scene_from_filename(path.name)
    if name_scene:
        return name_scene
    parent_match = re.search(r"(_S\d+)$", path.parent.name, re.IGNORECASE)
    return parent_match.group(1).upper() if parent_match else ""


def _index_by_timepoint(files: list[Path], label: str) -> dict[tuple[str, int], Path]:
    """
    Build a {(scene, timepoint): path} map from a list of channel-specific input files.

    Every file must carry a ``_T<n>`` token parseable by
    :func:`extract_timepoint_from_filename`; duplicates for the same
    (scene, timepoint) pair are a hard error. The scene token (``_S<n>``) is
    extracted from the filename — or, as a fallback, from the parent
    directory name — so that files from different scenes with the same
    timepoint number do not collide when a multi-scene batch is submitted
    as a flat queue or discovered from per-scene subfolders.

    Raises
    ------
    ValueError
        If any file lacks a ``_T`` token, or two files share the same
        (scene, timepoint) key.
    """
    indexed: dict[tuple[str, int], Path] = {}
    for f in files:
        tp = extract_timepoint_from_filename(f.name)
        if tp is None:
            raise ValueError(
                f"{label} file has no _T<n> timepoint token: {f.name}. "
                f"Segmentation requires every input file to have a _T suffix for pairing."
            )
        scene = _scene_from_path(f)
        key = (scene, tp)
        if key in indexed:
            raise ValueError(
                f"Duplicate {label} files for timepoint T{tp} scene {scene!r}: "
                f"{indexed[key].name} and {f.name}. Clean up the input directory."
            )
        indexed[key] = f
    return indexed


def _filter_skip_if_exists(
    nuclei_files: list[Path],
    cyto_files: list[Path],
    output_dir: Path,
    run_cyto: bool,
    params: dict[str, Any] | None = None,
) -> tuple[list[Path], list[Path], list[tuple[str, int]]]:
    """Filter input files whose mask outputs already exist on disk.

    Groups both sides by ``(scene, timepoint)`` and walks the union of keys.
    A key is dropped only when every required side has exactly one input
    with a matching ``{stem}_cp_masks.tif`` already on disk. Unmatched
    keys (nuclei-only, cyto-only) and duplicates are preserved so the
    pairing validator in :func:`_index_by_timepoint` can still surface
    them with specific error messages — this helper intentionally does
    not enforce pairing itself.

    Files without a parseable ``_T<n>`` token are carried through
    untouched; the pairing validator is the one responsible for flagging
    them.

    Returns
    -------
    (nuclei_out, cyto_out, skipped_keys)
        ``nuclei_out`` / ``cyto_out`` are the post-filter lists.
        ``skipped_keys`` is the sorted list of ``(scene, tp)`` tuples
        that were dropped because every required mask already exists.
    """
    bucketed_nuc: dict[tuple[str, int], list[Path]] = {}
    unindexed_nuc: list[Path] = []
    for f in nuclei_files:
        tp = extract_timepoint_from_filename(f.name)
        if tp is None:
            unindexed_nuc.append(f)
            continue
        bucketed_nuc.setdefault((_scene_from_path(f), tp), []).append(f)

    bucketed_cyto: dict[tuple[str, int], list[Path]] = {}
    unindexed_cyto: list[Path] = []
    for f in cyto_files:
        tp = extract_timepoint_from_filename(f.name)
        if tp is None:
            unindexed_cyto.append(f)
            continue
        bucketed_cyto.setdefault((_scene_from_path(f), tp), []).append(f)

    nuclei_out: list[Path] = list(unindexed_nuc)
    cyto_out: list[Path] = list(unindexed_cyto)
    skipped_keys: list[tuple[str, int]] = []

    def _scene_output_dir_for(p: Path) -> Path:
        """Mirror the scene-scoping logic used at save-time.

        In a flat multi-scene queue, masks are written to
        ``<output_dir>/<scene>/{stem}_cp_masks.tif`` — resolving the
        existence check against the bare ``output_dir`` would let
        scene A's finished mask falsely skip scene B's pending work
        when the stems collide on filename only.
        """
        scene_name = _scene_from_path(p) or p.parent.name
        if output_dir.name == scene_name:
            return output_dir
        return output_dir / scene_name

    def _mask_exists(p: Path) -> bool:
        # Must mirror save-time naming, which renames a merged-channel nuclei
        # stem to the primary nuclei channel in dual nuclei mode — otherwise
        # every timepoint looks unsegmented and gets redone on each run.
        stem = nuclei_mask_stem(p.stem, params) if params else p.stem
        return (_scene_output_dir_for(p) / f"{stem}_cp_masks.tif").exists()

    for key in sorted(bucketed_nuc.keys() | bucketed_cyto.keys()):
        nuc_entries = bucketed_nuc.get(key, [])
        cyto_entries = bucketed_cyto.get(key, [])

        nuc_done = len(nuc_entries) == 1 and _mask_exists(nuc_entries[0])
        if run_cyto:
            cyto_done = len(cyto_entries) == 1 and _mask_exists(cyto_entries[0])
        else:
            cyto_done = True

        if nuc_done and cyto_done:
            skipped_keys.append(key)
            continue

        nuclei_out.extend(nuc_entries)
        cyto_out.extend(cyto_entries)

    return nuclei_out, cyto_out, skipped_keys


def run_segmentation_batch(
    raw_path: str,
    project_root: str,
    params: dict[str, str],
    nuclei_channel: int = 0,
    cyto_channel: int = 1,
    tp_start: int | None = None,
    tp_end: int | None = None,
    preloaded_nuclei_pool: dict | None = None,
    preloaded_cyto_pool: dict | None = None,
    preloaded_scheduler: Any | None = None,
) -> int:
    """
    Run segmentation on timepoints in the input directory.

    This is the main entry point for batch processing multiple files.

    Parameters
    ----------
    raw_path : str
        Path to raw image file or directory
    project_root : str
        Project root directory
    params : Dict[str, str]
        Segmentation parameters from CSV
    nuclei_channel : int
        Nuclei channel index
    cyto_channel : int
        Cytoplasm channel index
    tp_start : int, optional
        Start timepoint (1-based, inclusive). None = no filtering.
    tp_end : int, optional
        End timepoint (1-based, inclusive). None = no filtering.
    preloaded_nuclei_pool : dict, optional
        Pre-loaded nuclei model pool (device_key -> Queue). Skips internal loading.
    preloaded_cyto_pool : dict, optional
        Pre-loaded cyto model pool (device_key -> Queue). Skips internal loading.
    preloaded_scheduler : GPUDeviceScheduler, optional
        Pre-loaded GPU scheduler. Skips internal scheduler creation.

    Returns
    -------
    num_processed : int
        Number of files successfully processed
    """
    memfix.configure(params)
    if memfix.enabled("alloc"):
        ensure_expandable_segments()
    # project_root now IS the final output directory (no need to append "segment")
    output_dir = Path(project_root)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Parse input selection parameters
    use_denoised = params.get("seg_use_denoised", "True").lower() == "true"
    use_raw = params.get("seg_use_raw", "False").lower() == "true"
    run_nuclei = params.get("seg_run_nuclei", "True").lower() == "true"
    run_cyto = params.get("seg_run_cyto", "True").lower() == "true"

    # Same three inputs the CLI batch loop and the GUI resolve with, so the headless
    # path cannot pick a different folder than the GUI does. Shared by the nuclei and
    # cyto lookups: both channels live in the same stage folder.
    input_source = resolve_seg_input_source(params)
    use_cropped = (
        str(params.get("crop_enabled", "False")).lower() == "true"
        or str(params.get("seg_use_cropped", "False")).lower() == "true"
    )
    scene = str(params.get("scene", "") or "") or None

    # Find ALL input files for nuclei channel
    nuclei_files = find_all_input_files(
        raw_path=raw_path,
        project_root=str(project_root),
        use_denoised=use_denoised,
        use_raw=use_raw,
        channel_index=nuclei_channel,
        input_source=input_source,
        use_cropped=use_cropped,
        scene=scene,
    )

    if not nuclei_files:
        logger.error("No input files found for segmentation")
        return 0

    logger.info(f"Found {len(nuclei_files)} files total for nuclei channel {nuclei_channel}")

    # Apply timepoint filtering if specified
    if tp_start is not None or tp_end is not None:
        original_count = len(nuclei_files)
        filtered_nuclei_files = []

        for f in nuclei_files:
            tp = extract_timepoint_from_filename(f.name)
            if tp is None:
                # If we can't extract timepoint, include the file (conservative)
                filtered_nuclei_files.append(f)
                continue

            # Check if within range
            if tp_start is not None and tp < tp_start:
                continue
            if tp_end is not None and tp > tp_end:
                continue
            filtered_nuclei_files.append(f)

        nuclei_files = filtered_nuclei_files
        logger.info(
            f"Timepoint filter (TP {tp_start or 1} to {tp_end or 'end'}): {original_count} -> {len(nuclei_files)} files"
        )

        if not nuclei_files:
            logger.warning("No files remain after timepoint filtering")
            return 0

    logger.info(f"Processing {len(nuclei_files)} files for nuclei channel {nuclei_channel}")

    # Find cytoplasm files if needed
    cyto_files = []
    if run_cyto:
        cyto_files = find_all_input_files(
            raw_path=raw_path,
            project_root=str(project_root),
            use_denoised=use_denoised,
            use_raw=use_raw,
            channel_index=cyto_channel,
            input_source=input_source,
            use_cropped=use_cropped,
            scene=scene,
        )

        # Apply same timepoint filtering to cyto files
        if tp_start is not None or tp_end is not None:
            filtered_cyto_files = []
            for f in cyto_files:
                tp = extract_timepoint_from_filename(f.name)
                if tp is None:
                    filtered_cyto_files.append(f)
                    continue
                if tp_start is not None and tp < tp_start:
                    continue
                if tp_end is not None and tp > tp_end:
                    continue
                filtered_cyto_files.append(f)
            cyto_files = filtered_cyto_files

    # Skip-if-exists pre-filtering: drop (scene, timepoint) keys whose masks
    # are already on disk. See _filter_skip_if_exists for the invariant that
    # unmatched / duplicate entries are preserved so the pairing validator
    # further below can still surface them.
    skip_if_exists = str(params.get("seg_skip_if_exists", "False")).lower() in ("true", "1", "yes")
    if skip_if_exists:
        original_nuc_count = len(nuclei_files)
        original_cyto_count = len(cyto_files)
        nuclei_files, cyto_files, skipped_keys = _filter_skip_if_exists(
            nuclei_files=nuclei_files,
            cyto_files=cyto_files,
            output_dir=output_dir,
            run_cyto=run_cyto,
            params=params,
        )

        if skipped_keys:
            logger.info(
                f"[SKIP] Pre-filtered {len(skipped_keys)} (scene, tp) key(s) "
                f"(both mask sides already on disk). "
                f"Nuclei {original_nuc_count} -> {len(nuclei_files)}, "
                f"cyto {original_cyto_count} -> {len(cyto_files)}."
            )

        if not nuclei_files and (not run_cyto or not cyto_files):
            logger.info(f"[COMPLETE] All {original_nuc_count} mask outputs already exist - nothing to segment")
            return 0

    # Length-mismatch is now caught by _index_by_timepoint with a specific list
    # of missing timepoints — see the pairing block further below.

    # Pre-load Cellpose models per assigned device.
    # This avoids model reload for each timepoint and guarantees each model is tied
    # to the device where it will execute.
    try:
        from cellpose import models
    except ImportError as e:
        if "cellpose" in str(e).lower():
            raise ImportError("Cellpose not installed. Please install cellpose>=4.0") from e
        raise ImportError(
            f"Cellpose import failed due to a dependency error: {e}. Check Pillow/torchvision version compatibility."
        ) from e

    from bfs2.segmentation.cellpose_wrapper import enable_cellpose_verbose_logging

    # Gated on the persisted seg_verbose_logging flag (empty-safe; default on) so
    # disabling it in the UI/CLI also suppresses Cellpose logging in batch flows.
    if get_param(params, "seg_verbose_logging", True):
        enable_cellpose_verbose_logging()

    gpu = params.get("seg_use_gpu", "True").lower() == "true"
    use_bfloat16 = params.get("seg_use_bfloat16", "False").lower() == "true"
    batch_workers = max(1, int(params.get("seg_batch_workers", "1")))

    # Use same parameter names as UI (seg_model_nuc, seg_model_cyto)
    # Empty string means use default model type (cpsam is the Cellpose 4 default for both)
    nuclei_model = params.get("seg_model_nuc", "").strip() or "cpsam"
    cyto_model = params.get("seg_model_cyto", "").strip() or "cpsam"

    raw_devices = params.get("seg_gpu_devices", params.get("seg_gpu_device", "auto"))
    gpu_devices = resolve_gpu_devices(raw_devices, fallback=0, use_gpu=gpu)

    # Auto-scale workers to GPU count when left at default (1). NOT driven by
    # the preprocessing `parallel_scenes` slider: segmentation workers are
    # GPU-model-bound (~11 GB each for a 3D volume), so sizing them from an
    # I/O knob saturates VRAM.
    if batch_workers == 1 and gpu and len(gpu_devices) > 1:
        batch_workers = len(gpu_devices)
        logger.info(f"Auto-scaled batch_workers to {batch_workers} (matching {len(gpu_devices)} GPUs)")
    auto_tune = str(params.get("seg_gpu_auto_tune", "True")).lower() in ("true", "1", "yes")
    requested_slots_raw = params.get("seg_gpu_slots_per_device", "1")
    try:
        requested_slots = max(1, int(requested_slots_raw))
    except (TypeError, ValueError):
        requested_slots = 1

    # Each slot gets its own CellposeModel instance (no shared-object concern).
    # Autotune caps by free VRAM / 8GB to prevent OOM.
    slots_per_device = requested_slots
    if gpu and auto_tune:
        tuned = [
            autotune_gpu_slots_per_device(
                requested_slots=requested_slots,
                n_workers=batch_workers,
                device=dev,
            )
            for dev in gpu_devices
        ]
        if tuned:
            slots_per_device = max(1, min(tuned))

    # Use preloaded scheduler if provided, otherwise create a new one
    if preloaded_scheduler is not None:
        scheduler = preloaded_scheduler
        logger.info("Using preloaded GPU scheduler (models shared across scenes)")
    else:
        scheduler = GPUDeviceScheduler(
            devices=gpu_devices,
            slots_per_device=slots_per_device,
            use_gpu=gpu,
            label="segmentation",
        )
        logger.info(
            format_gpu_runtime_summary(
                use_gpu=gpu,
                devices=scheduler.devices,
                slots_per_device=scheduler.slots_per_device if scheduler.enabled else None,
                auto_tune=auto_tune,
            )
        )
    # Cap batch_workers to total available model slots
    total_slots = slots_per_device * len(gpu_devices) if gpu else 1
    batch_workers = min(batch_workers, total_slots)

    # Two independent parallelism layers exist and they must not both claim the
    # same GPUs:
    #   * timepoint level — batch_workers, one timepoint per worker, each pinned
    #     to a scheduler-assigned device;
    #   * compartment level — _process_single_timepoint runs nuclei and cyto
    #     concurrently on two DIFFERENT devices.
    # With batch_workers > 1 the scheduler has already handed each worker its own
    # device, but the compartment split only checked "is there another device in
    # the cyto pool" and grabbed it — so on 2 GPUs, 2 workers each split across
    # both, giving 4 concurrent inferences on 2 devices. Measured on 4 timepoints
    # / 2x RTX PRO 5000: per-compartment inference degraded 17.2s -> 28.4s -> 64.1s
    # and per-timepoint latency went 38.8s -> 27.9s only because throughput
    # partly hid it; either layer ALONE delivers ~2x, the combination 1.39x.
    # Throughput wins by default (batch runs are the common case), so the
    # compartment split is allowed only when it is the sole layer.
    allow_compartment_split = compartment_split_policy(n_workers=batch_workers) == "true"
    if gpu and len(gpu_devices) > 1:
        logger.info(
            "GPU parallelism: %d timepoint worker(s) over %d device(s); nuclei/cyto compartment split %s",
            batch_workers,
            len(gpu_devices),
            "ENABLED (single worker owns all devices)"
            if allow_compartment_split
            else "disabled (each worker owns one device)",
        )

    model_devices: list[int | None] = scheduler.devices if scheduler.enabled else [None]

    def _model_key(device: int | None) -> int:
        return -1 if device is None else int(device)

    # Use preloaded model pools if provided, otherwise create Queue-based pools.
    # Each slot gets its own CellposeModel instance (thread-safe borrow/return).
    from queue import Queue

    nuclei_model_pool: dict[int, Queue]
    if preloaded_nuclei_pool is not None:
        nuclei_model_pool = preloaded_nuclei_pool
        logger.info("Using preloaded nuclei model pool")
    else:
        nuclei_model_pool = {}
        if run_nuclei:
            nuclei_resolved, nuclei_is_custom = _resolve_model_path(nuclei_model)
            _assert_builtin_model_available("nuclei", nuclei_model, nuclei_is_custom)
            _trt_cache = _trt_cache_for(nuclei_resolved, nuclei_is_custom, project_root)

            logger.info(
                f"Pre-loading nuclei model pool — {_format_model_source('nuclei', nuclei_model)} "
                f"({slots_per_device} per device)"
            )
            for dev in model_devices:
                key = _model_key(dev)
                cp_device = make_torch_device(dev, use_gpu=gpu)
                q: Queue = Queue()
                for _ in range(slots_per_device):
                    with bind_gpu_device(dev):
                        m = models.CellposeModel(
                            gpu=gpu,
                            pretrained_model=nuclei_resolved,
                            device=cp_device,
                            use_bfloat16=use_bfloat16,
                        )
                        _assert_loaded_model_matches("nuclei", nuclei_resolved, m)
                        m = _maybe_compile_model(
                            m,
                            params,
                            device_id=dev,
                            cache_dir=_trt_cache,
                            model_name=_extract_model_name(nuclei_resolved),
                        )
                    q.put(m)
                nuclei_model_pool[key] = q
            logger.info("Nuclei model pool loaded")

    cyto_model_pool: dict[int, Queue]
    if preloaded_cyto_pool is not None:
        cyto_model_pool = preloaded_cyto_pool
        logger.info("Using preloaded cyto model pool")
    else:
        cyto_model_pool = {}
        if run_cyto:
            cyto_resolved, cyto_is_custom = _resolve_model_path(cyto_model)
            _assert_builtin_model_available("cell", cyto_model, cyto_is_custom)
            _trt_cache_cyto = _trt_cache_for(cyto_resolved, cyto_is_custom, project_root)

            logger.info(
                f"Pre-loading cell model pool — {_format_model_source('cell', cyto_model)} "
                f"({slots_per_device} per device)"
            )
            for dev in model_devices:
                key = _model_key(dev)
                cp_device = make_torch_device(dev, use_gpu=gpu)
                q = Queue()
                for _ in range(slots_per_device):
                    with bind_gpu_device(dev):
                        m = models.CellposeModel(
                            gpu=gpu,
                            pretrained_model=cyto_resolved,
                            device=cp_device,
                            use_bfloat16=use_bfloat16,
                        )
                        _assert_loaded_model_matches("cell", cyto_resolved, m)
                        m = _maybe_compile_model(
                            m,
                            params,
                            device_id=dev,
                            cache_dir=_trt_cache_cyto,
                            model_name=_extract_model_name(cyto_resolved),
                            compartment="cyto",
                        )
                    q.put(m)
                cyto_model_pool[key] = q
            logger.info("Cell model pool loaded")

    def _process_single_timepoint(
        timepoint: int, nuclei_file: Path, cyto_file: Path | None
    ) -> tuple[bool, str, str | None]:
        assigned_device = scheduler.next_device() if scheduler.enabled else None
        model_key = _model_key(assigned_device)

        # Derive scene/timepoint label for performance tracking. Pairing already
        # guarantees the timepoint, but fall back to the filename regex if the
        # caller passed a negative sentinel (untagged single-file mode).
        _tp_scene = Path(raw_path).name
        if timepoint >= 0:
            _tp_name = f"T{timepoint:04d}"
        else:
            _tp_match = re.search(r"_T(\d+)", nuclei_file.name)
            _tp_name = f"T{_tp_match.group(1)}" if _tp_match else nuclei_file.stem

        nuc_model = None
        cyt_model = None
        try:
            with performance_timer("segmentation_timepoint", scene=_tp_scene, timepoint=_tp_name):
                with scheduler.acquire(assigned_device):
                    logger.info(f"Processing {_tp_name}: {nuclei_file.name} (gpu_device={assigned_device})")

                    # Borrow models from pool (blocks until available)
                    if model_key in nuclei_model_pool:
                        nuc_model = nuclei_model_pool[model_key].get()
                    if model_key in cyto_model_pool:
                        cyt_model = cyto_model_pool[model_key].get()

                    temp_params = params.copy()
                    temp_params["seg_use_denoised"] = "False"
                    temp_params["seg_use_raw"] = "False"
                    if assigned_device is not None:
                        temp_params["seg_gpu_device"] = str(assigned_device)
                    # Internal plumbing (not a user parameter): tells the
                    # compartment-level split whether it may use a second device.
                    # See allow_compartment_split above.
                    temp_params[SPLIT_FLAG] = "true" if allow_compartment_split else "false"

                    # Pairing is enforced upstream: if run_cyto was requested,
                    # cyto_file is always present here. A None cyto_file only
                    # reaches this function when run_cyto was False to begin with.
                    if cyto_file is None:
                        temp_params["seg_run_cyto"] = "False"

                    file_run_nuclei = temp_params.get("seg_run_nuclei", "True").lower() == "true"
                    file_run_cyto = temp_params.get("seg_run_cyto", "True").lower() == "true"
                    if file_run_cyto and not file_run_nuclei and cyto_file:
                        primary_file = cyto_file
                    else:
                        primary_file = nuclei_file

                    # Determine scene folder for PreprocessCrops/roi_viz output.
                    # All timepoints for a scene go into one folder (e.g., STEM_S0/).
                    # Uses the same scene-extraction helper as
                    # _filter_skip_if_exists so the skip check and the final
                    # write always agree — otherwise multi-scene batches can
                    # either write outside the scene dir or skip the wrong
                    # file.
                    _scene_name = _scene_from_path(primary_file) or primary_file.parent.name
                    # Avoid double-nesting when output_dir is already scene-scoped
                    _scene_output_dir = output_dir if output_dir.name == _scene_name else output_dir / _scene_name

                    nuclei_masks, cyto_masks, _, _ = run_segmentation(
                        raw_path=str(primary_file),
                        project_root=str(project_root),
                        params=temp_params,
                        nuclei_channel=nuclei_channel,
                        cyto_channel=cyto_channel,
                        nuclei_input_override=nuclei_file,
                        cyto_input_override=cyto_file,
                        nuclei_cp_model=nuc_model,
                        cyto_cp_model=cyt_model,
                        gpu_device=assigned_device,
                        output_dir_override=str(_scene_output_dir),
                        merge_fragments=True,
                        fragment_merge_intensity_path=nuclei_file,
                    )

                    # In dual nuclei mode the merged channel is segmented but the
                    # mask is named after the primary nuclei channel, so tracking
                    # and features resolve it through nuclei_channel_index.
                    nuclei_stem = nuclei_mask_stem(nuclei_file.stem, temp_params)
                    cyto_stem = cyto_file.stem if cyto_file else nuclei_stem
                    save_segmentation_results(
                        nuclei_masks=nuclei_masks,
                        cyto_masks=cyto_masks,
                        # Write into the scene-scoped dir so two scenes
                        # sharing the same stem don't overwrite each other,
                        # and so seg_skip_if_exists can find the mask again
                        # next run.
                        output_dir=str(_scene_output_dir),
                        nuclei_filename=nuclei_stem,
                        cyto_filename=cyto_stem,
                    )
            return True, nuclei_file.name, None
        except Exception as e:
            import traceback

            logger.error(f"Failed to process {nuclei_file.name}: {e}")
            logger.error(traceback.format_exc())
            return False, nuclei_file.name, str(e)
        finally:
            # Always return models to pool (even on exception)
            if nuc_model is not None and model_key in nuclei_model_pool:
                nuclei_model_pool[model_key].put(nuc_model)
            if cyt_model is not None and model_key in cyto_model_pool:
                cyto_model_pool[model_key].put(cyt_model)

    # Build timepoint-keyed (timepoint, nuclei_file, cyto_file) tuples.
    # Index-based pairing is unsafe because skip-if-exists filtering or partial
    # LF prediction failures can desync the two lists, which would stitch
    # nuclei and cyto volumes from different timepoints into a single composite.
    nuclei_by_tp = _index_by_timepoint(nuclei_files, "nuclei")
    if run_cyto:
        cyto_by_tp = _index_by_timepoint(cyto_files, "cyto")
        missing_cyto = sorted(set(nuclei_by_tp) - set(cyto_by_tp))
        missing_nuclei = sorted(set(cyto_by_tp) - set(nuclei_by_tp))
        if missing_cyto or missing_nuclei:
            raise RuntimeError(
                "Cell segmentation requires a 1:1 pairing of nuclei and cyto inputs per timepoint. "
                f"Got {len(nuclei_by_tp)} nuclei, {len(cyto_by_tp)} cyto. "
                f"Scene/timepoints with nuclei but no cyto: {missing_cyto[:10]}"
                f"{' …' if len(missing_cyto) > 10 else ''}. "
                f"Scene/timepoints with cyto but no nuclei: {missing_nuclei[:10]}"
                f"{' …' if len(missing_nuclei) > 10 else ''}. "
                "If label-free prediction was used, re-run it for the missing timepoints."
            )
        paired_items = [(key, nuclei_by_tp[key], cyto_by_tp[key]) for key in sorted(nuclei_by_tp)]
    else:
        paired_items = [(key, nuclei_by_tp[key], None) for key in sorted(nuclei_by_tp)]

    total_tps = len(paired_items)

    processed_count = 0
    failed_count = 0

    from bfs2.utils.stop_flag import StopProcessing, is_stop_requested

    if batch_workers > 1 and total_tps > 1:
        logger.info(f"Running segmentation timepoints in parallel: workers={batch_workers}, files={total_tps}")
        with ThreadPoolExecutor(max_workers=batch_workers) as executor:
            futures = {
                executor.submit(_process_single_timepoint, key[1], nuc, cyt): nuc.name for key, nuc, cyt in paired_items
            }
            for future in as_completed(futures):
                success, filename, error_msg = future.result()
                if success:
                    processed_count += 1
                    logger.info(f"[{processed_count}/{total_tps}] Successfully processed: {filename}")
                else:
                    failed_count += 1
                    logger.error(f"[{failed_count}] Failed: {filename} ({error_msg})")
                if is_stop_requested():
                    logger.info("[STOP] Stop requested — cancelling remaining timepoints")
                    # `fut`, not `f`: this function already iterates nuclei_files
                    # and cyto_files with `f` bound to a Path.
                    for fut in futures:
                        fut.cancel()
                    raise StopProcessing("Processing stopped by user request")
    else:
        # tp_key, not key: `key` already holds the int model-pool key from the
        # _model_key(dev) loops above, while these are (scene, timepoint) pairs.
        for tp_key, nuc, cyt in paired_items:
            if is_stop_requested():
                logger.info("[STOP] Stop requested — stopping after current timepoint")
                raise StopProcessing("Processing stopped by user request")
            success, filename, error_msg = _process_single_timepoint(tp_key[1], nuc, cyt)
            if success:
                processed_count += 1
                logger.info(f"[{processed_count}/{total_tps}] Successfully processed: {filename}")
            else:
                failed_count += 1
                logger.error(f"[{failed_count}] Failed: {filename} ({error_msg})")

    # Wait for any pending async post-processing tasks before returning
    wait_for_pending_postprocess()

    logger.info(f"Batch processing complete: {processed_count} succeeded, {failed_count} failed")
    return processed_count


def _reject_hot_specks(masks, params: dict, label: str, intensity_path):
    """Erase fiducial beads before anything downstream can inherit them.

    A phagocytosed bead segments as a small near-point-source object far brighter
    than any nucleus (measured on this series: p99 53899 against a population
    median of 9645, at 218 um3 against 839). Left in, it survives the merge rules,
    becomes a track, and can be absorbed INTO a real nucleus's mask -- corrupting
    that nucleus's volume as well as adding a spurious track.

    This runs BEFORE the merge rules for exactly that reason: Rule A would
    otherwise be free to glue the bead onto its nearest neighbour.

    Gated on ``seg_reject_hot_specks``. Needs the intensity image; when the
    caller cannot supply one this logs and returns the masks untouched rather
    than silently doing nothing.
    """
    if not get_param(params, "seg_reject_hot_specks", False):
        return masks

    # No `or <default>`: get_param already fills a blank cell, and an explicit 0 is
    # the documented way to switch the brightness test off.
    factor = float(get_param(params, "seg_hot_speck_brightness_factor", 3.0))
    max_um3 = float(get_param(params, "seg_hot_speck_max_um3", 600.0))
    if factor <= 0:
        return masks

    if intensity_path is None:
        logger.warning(
            "seg_reject_hot_specks is on but no intensity image was supplied for %s; "
            "the bead filter needs one and is being skipped",
            label,
        )
        return masks

    try:
        import tifffile as _tiff

        from bfs2.config.voxel_sampling import resolve_voxel_sampling
        from bfs2.segmentation.hot_speck import remove_hot_specks

        voxel_xy_um, voxel_z_um, _ = resolve_voxel_sampling(params)
        image = _tiff.imread(win_safe_path(str(intensity_path)))
        if image.ndim != 3:
            # A multi-channel file's C axis position and order are not known here, and
            # nuclei_channel_index is the acquisition's channel, not this file's -- so
            # any pick could compare brightness against the wrong channel.
            logger.warning(
                "seg_reject_hot_specks: intensity image %s for %s has shape %s, not a single "
                "(Z, Y, X) channel; the bead filter is being skipped",
                intensity_path,
                label,
                image.shape,
            )
            return masks
        out, removed = remove_hot_specks(
            masks,
            image,
            voxel_xy_um * voxel_xy_um * voxel_z_um,
            brightness_factor=factor,
            max_volume_um3=max_um3,
        )
        if removed:
            logger.info("[%s] removed %d fiducial bead(s): %s", label, len(removed), removed[:20])
        return out
    except Exception as exc:
        # A bead filter failing must not take the whole segmentation with it, but
        # it must say so -- a silent pass-through here looks like "no beads".
        logger.warning("Hot-speck rejection failed for %s (%s); masks left untouched", label, exc)
        return masks


def apply_plane_bleed_fix(masks, params: dict, label: str = "nuclei"):
    """Give back voxels Cellpose's 3-D flows carried into a neighbour (``seg_fix_plane_bleed``), plane by plane.

    Returns ``masks`` untouched when the option is off, so existing projects stay bit-identical.
    """
    if masks is None or not get_param(params, "seg_fix_plane_bleed", False):
        return masks
    from bfs2.utils.xp import HAS_CUPY

    from .plane_bleed import fix_plane_bleed

    fixed, audit = fix_plane_bleed(np.asarray(masks), use_gpu=HAS_CUPY)
    logger.info(f"[plane-bleed] {label}: {audit.as_dict()}")
    return fixed


def membrane_file_for(intensity_path, params: dict) -> Path | None:
    """The membrane volume ``seg_mitotic_correction_membrane_dir`` holds for this nuclei file: the same file name with
    its trailing channel token (``_C<n>`` just before ``_T<n>`` or the end of the stem, as ``_channel_from_path``
    reads it) replaced by ``_C<cyto_channel_index>``. The token comes from the file, not ``nuclei_channel_index``:
    label-free and dual-nuclei inputs carry another channel number. A relative folder is read from the nuclei file's
    own folder, so ``.`` is the run's own preprocessed channels and a project CSV needs no absolute output path.
    None when no folder is set. Raises when the name carries no such token or no cell channel is configured, since
    guessing would pair a frame with another frame's membrane."""
    folder = str(get_param(params, "seg_mitotic_correction_membrane_dir", "") or "").strip()
    if not folder:
        return None
    cyto = int(float(get_param(params, "cyto_channel_index", -1.0)))
    if cyto < 0:
        raise ValueError(
            "seg_mitotic_correction_membrane_dir is set but cyto_channel_index is not: set it to the membrane "
            "channel (Load Data) so each nuclei file can be paired with its membrane file"
        )
    path = Path(str(intensity_path))
    m = re.search(r"_C(\d+)(?=(?:_T\d+)?$)", path.stem)
    if not m:
        raise ValueError(f"Cannot pair {path.name} with a membrane file: its name has no trailing _C<n> channel token")
    channel = f"_C{cyto:0{len(m.group(1))}d}"  # keep the token's zero padding (_C01 -> _C02)
    # A drive-letter or UNC folder is absolute even when read on Linux, where Path calls it relative.
    absolute = Path(folder).is_absolute() or bool(PureWindowsPath(folder).drive)
    membrane_dir = Path(folder) if absolute else path.parent / folder
    return membrane_dir / f"{path.stem[: m.start()]}{channel}{path.stem[m.end() :]}{path.suffix}"


def apply_mitotic_correction(masks, params: dict, label: str = "nuclei", intensity_path=None):
    """Repair mitotic and anisotropic-flow mask errors (``seg_mitotic_correction``; see mitotic_correction.py).

    Returns ``masks`` untouched when the option is off. When it is on, a missing or mismatched intensity image
    raises rather than skipping, because the run would otherwise be reported as corrected when it was not. A missing
    membrane file runs the steps that need no membrane and says so.
    """
    if masks is None or not get_param(params, "seg_mitotic_correction", False):
        return masks
    import tifffile as _tiff

    from bfs2.config.voxel_sampling import resolve_voxel_sampling

    from .mitotic_correction import correct_mitotic_masks

    if intensity_path is None:
        raise ValueError(f"seg_mitotic_correction needs the {label} intensity image, and none was supplied")
    image = _tiff.imread(win_safe_path(str(intensity_path)))
    if image.ndim != 3 or image.shape != np.shape(masks):
        raise ValueError(
            f"seg_mitotic_correction: intensity image {intensity_path} has shape {image.shape}, but the {label} "
            f"masks are {np.shape(masks)}; it needs the single-channel volume the masks were segmented from"
        )
    membrane = None
    membrane_path = membrane_file_for(intensity_path, params)
    if membrane_path is not None:
        if membrane_path.exists():
            membrane = _tiff.imread(win_safe_path(str(membrane_path)))
        else:
            logger.warning(
                f"[mitotic-correction] {label}: no membrane file {membrane_path}; the membrane steps are skipped "
                "for this frame"
            )
    voxel_xy_um, voxel_z_um, _ = resolve_voxel_sampling(params)
    fixed, audit = correct_mitotic_masks(np.asarray(masks), image, membrane, (voxel_z_um, voxel_xy_um, voxel_xy_um))
    logger.info(f"[mitotic-correction] {label}: voxels changed per step {audit.as_dict()}")
    return fixed


def apply_fragment_merge(masks, params: dict, label: str = "nuclei", intensity_path=None):
    """Merge over-segmented nucleus fragments before the mask is written.

    Gated on ``seg_merge_fragments``. Returns ``masks`` untouched when the toggle
    is off, so an existing project's output is bit-identical until the user opts in.

    ``seg_merge_min_volume_um3`` is converted to voxels here rather than stored in
    voxels, so one CSV value carries across datasets with different sampling. When
    a floor is requested but the voxel sampling cannot be resolved this RAISES --
    silently skipping the filter would publish debris as nuclei and the caller
    would have no way to tell.
    """
    if masks is None:
        return masks

    masks = _reject_hot_specks(masks, params, label, intensity_path)

    if not get_param(params, "seg_merge_fragments", False):
        return masks

    from bfs2.config.voxel_sampling import resolve_voxel_sampling
    from bfs2.utils.xp import HAS_CUPY

    from .fragment_merge import merge_oversegmented_nuclei

    raw_floor = get_param(params, "seg_merge_min_volume_um3", "")
    try:
        min_volume_um3 = float(str(raw_floor).strip()) if str(raw_floor).strip() else 0.0
    except ValueError:
        min_volume_um3 = 0.0

    raw_ceiling = get_param(params, "seg_merge_union_max_um3", "")
    try:
        union_max_um3 = float(str(raw_ceiling).strip()) if str(raw_ceiling).strip() else 0.0
    except ValueError:
        union_max_um3 = 0.0

    min_volume_abs = 0
    union_volume_max = 0
    if min_volume_um3 > 0 or union_max_um3 > 0:
        voxel_xy_um, voxel_z_um, _ = resolve_voxel_sampling(params)
        voxel_volume_um3 = voxel_xy_um * voxel_xy_um * voxel_z_um
        min_volume_abs = int(round(min_volume_um3 / voxel_volume_um3)) if min_volume_um3 > 0 else 0
        union_volume_max = int(round(union_max_um3 / voxel_volume_um3)) if union_max_um3 > 0 else 0

    merged, audit = merge_oversegmented_nuclei(
        masks,
        min_volume_abs=min_volume_abs,
        union_volume_max=union_volume_max,
        # GPU when a CUDA device is usable, NumPy otherwise (same labels either way).
        # Hard-coding True raised cudaErrorNoDevice on a CPU-only host with cupy installed.
        use_gpu=HAS_CUPY,
        max_rounds=max(1, int(get_param(params, "seg_merge_rounds", 1) or 1)),
    )
    info = audit.as_dict()
    logger.info(
        f"[fragment-merge] {label} on {'GPU' if HAS_CUPY else 'CPU'}: "
        f"{info['labels_in']} -> {info['labels_out']} labels "
        f"(A={info['rule_a_merges']} B={info['rule_b_merges']} C={info['rule_c_merges']} "
        f"D={info['rule_d_merges']}, below {min_volume_um3:g} um3 dropped={info['labels_filtered']})"
    )
    return merged


def save_segmentation_results(
    nuclei_masks: np.ndarray | None,
    cyto_masks: np.ndarray | None,
    output_dir: str | Path,
    nuclei_filename: str = "scene_001",
    cyto_filename: str | None = None,
) -> None:
    """
    Save segmentation results to output directory.

    Uses v18-style naming: {input_stem}_cp_masks.tif

    Parameters
    ----------
    nuclei_masks : np.ndarray or None
        Nuclei segmentation masks
    cyto_masks : np.ndarray or None
        Cytoplasm segmentation masks
    output_dir : str
        Output directory path
    nuclei_filename : str, optional
        Nuclei input filename (stem without extension) for output naming
        Example: "20250904_2d_1min_0.5zstep_caxx_h2b_C3-1_S0_C1_T0001"
        Output: "20250904_2d_1min_0.5zstep_caxx_h2b_C3-1_S0_C1_T0001_cp_masks.tif"
    cyto_filename : str, optional
        Cytoplasm input filename (stem without extension) for output naming
        If None, uses nuclei_filename
        Example: "20250904_2d_1min_0.5zstep_caax_h2b_C3-1_S0_C0_T0001"
        Output: "20250904_2d_1min_0.5zstep_caax_h2b_C3-1_S0_C0_T0001_cp_masks.tif"
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        import tifffile
    except ImportError:
        logger.warning("tifffile not available; skipping file output")
        return

    # Use the provided stems (already extracted by caller)
    nuclei_stem = nuclei_filename if isinstance(nuclei_filename, str) else "scene_001"
    cyto_stem = cyto_filename if cyto_filename else nuclei_stem

    def _save_mask(masks, stem, label):
        """Save a single mask file with zstd compression (zlib fallback)."""
        out_file = output_dir / f"{stem}_cp_masks.tif"
        if isinstance(masks, ooc.OocMasks):  # seg_memfix ooc: the same file, written a page at a time
            masks.write_tiff(out_file)
            file_size_mb = os.path.getsize(win_safe_path(out_file)) / (1024**2)
            logger.info(f"Saved {label} masks ({masks.narrowed_dtype()}): {out_file} ({file_size_mb:.2f} MB, streamed)")
            return
        masks = narrow_label_dtype(masks)

        safe_path = win_safe_path(out_file)
        layout = {
            "bigtiff": needs_bigtiff(masks.nbytes),  # tifffile only switches on its own for uncompressed data
            "rowsperstrip": mask_rowsperstrip(masks.shape[-1], masks.itemsize),
        }
        try:
            with open(safe_path, "wb") as fh:
                tifffile.imwrite(fh, masks, compression="zstd", compressionargs={"level": 3}, predictor=True, **layout)
        except Exception:
            with open(safe_path, "wb") as fh:
                tifffile.imwrite(fh, masks, compression="zlib", predictor=True, **layout)
        file_size_mb = os.path.getsize(safe_path) / (1024**2)
        logger.info(f"Saved {label} masks ({masks.dtype}): {out_file} ({file_size_mb:.2f} MB)")

    # Save nuclei and cyto masks in parallel (independent I/O operations)
    # Use a dedicated local executor to avoid contention with _postprocess_executor
    #
    # These writes stay BLOCKING on purpose. Handing them to the async
    # post-processing executor was measured on the headless CLI path (4 timepoints,
    # harmonization + boundary reassign, RTX PRO 5000): masks came out
    # byte-identical but every timepoint was ~0.2 s SLOWER — both writes together
    # take only 0.43-0.48 s of a 38 s timepoint and already run on two threads, so
    # the ceiling was ~1.2%, not the 11% a mis-attributed log window suggested.
    # Going async would also turn "the mask file exists once this returns" from an
    # invariant into something every caller must remember to drain
    # (wait_for_pending_postprocess) — one such path was already missing it. Not
    # worth it. The per-timepoint overhead that IS real lives elsewhere:
    # harmonization ~1.7 s and ROI detection ~5 s (docs/performance-benchmark.md).
    if nuclei_masks is not None and cyto_masks is not None:
        with ThreadPoolExecutor(max_workers=2, thread_name_prefix="mask_save") as save_executor:
            nuc_future = save_executor.submit(_save_mask, nuclei_masks, nuclei_stem, "nuclei")
            cyto_future = save_executor.submit(_save_mask, cyto_masks, cyto_stem, "cytoplasm")
            nuc_future.result()
            cyto_future.result()
    elif nuclei_masks is not None:
        _save_mask(nuclei_masks, nuclei_stem, "nuclei")
    elif cyto_masks is not None:
        _save_mask(cyto_masks, cyto_stem, "cytoplasm")


def segment_batch_from_csv(
    dataset_paths: pd.DataFrame,
    output_base_dir: Path,
    input_base_dir: Path,
    params: dict[str, str],
    nuclei_channel: int = 0,
    cyto_channel: int = 1,
    progress_callback=None,
    output_callback=None,
) -> BatchProcessingLogger:
    """
    Run batch segmentation on multiple preprocessed output directories from CSV dataset.

    For each source file in the CSV, this function looks for the corresponding
    preprocessed output directory and runs segmentation on all timepoints.

    Parameters
    ----------
    dataset_paths : pd.DataFrame
        DataFrame with 'path' and 'valid' columns (from parse_csv_file_paths)
    output_base_dir : Path
        Base output directory (e.g., project/segment/)
        Each file will create output: output_base_dir/filename/
    input_base_dir : Path
        Base input directory for preprocessing outputs
        (e.g., project/BROffsetCorrected_AttenuationCorrected_Denoised/)
        Each file will use: input_base_dir/filename/ as input
    params : Dict[str, str]
        Segmentation parameters
    nuclei_channel : int
        Nuclei channel index
    cyto_channel : int
        Cytoplasm channel index
    progress_callback : callable, optional
        Callback for progress updates: callback(current, total, filename)
    output_callback : callable, optional
        Callback for log messages: callback(message)

    Returns
    -------
    BatchProcessingLogger
        Logger object with processing records and summary
    """
    from bfs2.utils import BatchProcessingLogger

    def sanitize_dirname(filepath: str) -> str:
        """Local copy of sanitize_output_dirname helper."""
        path_obj = Path(filepath)
        filename = path_obj.name
        while "." in filename:
            filename, _ = filename.rsplit(".", 1)
        return re.sub(r'[<>:"/\\|?*]', "_", filename)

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
        if not parent_dir.exists():
            return []

        # Look for scene subfolders matching pattern: base_name_S# (case-insensitive)
        base_name_lower = base_name.lower()
        scene_folders = sorted(
            [
                d.name
                for d in parent_dir.iterdir()
                if d.is_dir() and d.name.lower().startswith(f"{base_name_lower}_s") and re.search(r"_[Ss]\d+$", d.name)
            ]
        )

        return scene_folders

    def _extract_scene_number(subfolder_name: str) -> int | None:
        """Extract scene number from subfolder name like 'filename_S0' -> 0."""
        match = re.search(r"_[Ss](\d+)$", subfolder_name)
        return int(match.group(1)) if match else None

    # Initialize batch logger
    logger_obj = BatchProcessingLogger(log_dir=str(output_base_dir.parent / "logs"))

    # Filter to valid and selected paths only
    if "selected" in dataset_paths.columns:
        valid_paths = dataset_paths[(dataset_paths["valid"]) & (dataset_paths["selected"])]
    else:
        # Fallback to old behavior if 'selected' column doesn't exist
        valid_paths = dataset_paths[dataset_paths["valid"]]
    total_files = len(valid_paths)

    if output_callback:
        output_callback(f"[Batch Segment] Starting batch segmentation of {total_files} files")

    # Get batch worker count from params (default: 1 for sequential processing)
    batch_workers = int(params.get("seg_batch_workers", 1))

    # Pre-load models and scheduler ONCE for reuse across all scenes/files
    use_gpu = params.get("seg_use_gpu", "True").lower() == "true"
    raw_devices = params.get("seg_gpu_devices", params.get("seg_gpu_device", "auto"))
    csv_gpu_devices = resolve_gpu_devices(raw_devices, fallback=0, use_gpu=use_gpu)

    # Auto-scale workers to GPU count when left at default (1). NOT driven by
    # the preprocessing `parallel_scenes` slider: segmentation workers are
    # GPU-model-bound (~11 GB each for a 3D volume), so sizing them from an
    # I/O knob saturates VRAM.
    if batch_workers == 1 and use_gpu and len(csv_gpu_devices) > 1:
        batch_workers = len(csv_gpu_devices)
        logger.info(f"Auto-scaled batch_workers to {batch_workers} (matching {len(csv_gpu_devices)} GPUs)")
    requested_slots = max(1, int(params.get("seg_gpu_slots_per_device", "1")))
    auto_tune = str(params.get("seg_gpu_auto_tune", "True")).lower() in ("true", "1", "yes")

    csv_slots_per_device = requested_slots
    if use_gpu and auto_tune and csv_gpu_devices:
        tuned = [
            autotune_gpu_slots_per_device(
                requested_slots=requested_slots,
                n_workers=batch_workers,
                device=dev,
            )
            for dev in csv_gpu_devices
        ]
        if tuned:
            csv_slots_per_device = max(1, min(tuned))

    shared_scheduler = GPUDeviceScheduler(
        devices=csv_gpu_devices,
        slots_per_device=csv_slots_per_device,
        use_gpu=use_gpu,
        label="csv_batch_segmentation",
    )

    shared_nuclei_pool = None
    shared_cyto_pool = None
    try:
        nuclei_pool, cyto_pool = preload_segmentation_models(
            params=params,
            devices=csv_gpu_devices,
            use_gpu=use_gpu,
            slots_per_device=csv_slots_per_device,
        )
        shared_nuclei_pool = nuclei_pool
        shared_cyto_pool = cyto_pool
        logger.info(f"Shared model pool ready: {csv_slots_per_device} slot(s)/device, devices={csv_gpu_devices}")
    except Exception as pool_err:
        # A ModelDependencyError here (a wrong or missing model, a cache that cannot be written) is
        # not raised yet: an input whose masks all exist needs no model. The first input that does
        # load one raises it again, and the per-input handler below stops the run on it.
        logger.warning(f"Model pool pre-load failed, will load per-batch: {pool_err}")

    if output_callback:
        output_callback(
            f"[Batch Segment] Using {batch_workers} parallel workers, {csv_slots_per_device} model slot(s)/device"
        )

    from bfs2.utils.stop_flag import StopProcessing

    # Helper function to process a single file
    def _process_single_file(idx: int, row) -> tuple[int, str, bool, str, int | None]:
        """
        Process a single file. Returns (idx, filepath, success, message, num_processed).
        """
        filepath = row.path

        # Extract tp_start and tp_end from row (per-file setting from datatable)
        # Row values override global params
        row_tp_start = getattr(row, "tp_start", None)
        row_tp_end = getattr(row, "tp_end", None)

        # Convert row values to int if they are non-empty strings
        # Note: tp_start/tp_end should be 1-based (1 = first timepoint)
        if isinstance(row_tp_start, str) and row_tp_start.strip():
            row_tp_start = int(row_tp_start)
        elif not isinstance(row_tp_start, (int, float)) or (isinstance(row_tp_start, float) and np.isnan(row_tp_start)):
            row_tp_start = None
        else:
            # Use 'is not None' to handle 0 correctly (0 is a valid value that should convert to 1)
            row_tp_start = int(row_tp_start) if row_tp_start is not None else None

        if isinstance(row_tp_end, str) and row_tp_end.strip():
            row_tp_end = int(row_tp_end)
        elif not isinstance(row_tp_end, (int, float)) or (isinstance(row_tp_end, float) and np.isnan(row_tp_end)):
            row_tp_end = None
        else:
            # Use 'is not None' to handle 0 correctly
            row_tp_end = int(row_tp_end) if row_tp_end is not None else None

        # Auto-convert 0-based to 1-based with warning
        if row_tp_start is not None and row_tp_start == 0:
            logger.warning(
                "tp_start=0 detected - converting to 1-based indexing. "
                "Timepoints should be 1-based (1 = first timepoint)."
            )
            row_tp_start = 1
            if row_tp_end is not None:
                row_tp_end = row_tp_end + 1

        if progress_callback:
            progress_callback(idx, total_files, filepath)

        if output_callback:
            output_callback(f"\n[{idx}/{total_files}] Processing: {Path(filepath).name}")
            if row_tp_start is not None or row_tp_end is not None:
                output_callback(f"  Timepoint range: {row_tp_start or 1} to {row_tp_end or 'end'}")

        try:
            # Generate directory names
            file_dirname = sanitize_dirname(filepath)

            # Detect scene subfolders (e.g., filename_S0, filename_S1)
            scene_subfolders = detect_scene_subfolders(input_base_dir, file_dirname)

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
                            if output_callback:
                                output_callback(f"  Filtering to scene {scene_num}: {scene_subfolders}")
                except (ValueError, TypeError):
                    pass  # Fall back to processing all scenes if scene value is invalid

            if scene_subfolders:
                # Process each scene independently
                if output_callback:
                    output_callback(f"  Detected {len(scene_subfolders)} scene subfolder(s): {scene_subfolders}")

                # Extract preprocessing folder name from input_base_dir
                preproc_name = input_base_dir.name  # e.g., "FixedOffsetCorrected_AttenuationCorrected_Denoised"

                # Canonical key is seg_nuclei_method; `seg_method` is its
                # migrate-deleted duplicate and is absent from migrated CSVs.
                seg_method, _ = select_compartment_preproc_prefix(params, "nuclei")

                # Create output root directory: project/{preproc}_{method}/
                output_root = output_base_dir.parent / f"{preproc_name}_{seg_method}"

                # What was ASKED for. The backend actually used is read off the loaded
                # models below: a CPU run, or any model whose engine failed to build, runs
                # PyTorch, and labelling those timings "tensorrt" mis-attributed them.
                _use_trt = str(params.get("seg_use_tensorrt", "True")).lower() == "true"
                _requested_backend = "tensorrt" if _use_trt else "pytorch"
                _nuc_model_name = params.get("seg_model_nuc", "cpsam")
                _cyto_model_name = params.get("seg_model_cyto", "cpsam")

                # Submit ALL scenes' timepoints into one flat queue — same as
                # timelapse submits all timepoints at once.  find_all_input_files
                # uses rglob so passing the parent dir discovers files across all
                # scene subdirs.  _process_single_timepoint already derives the
                # correct per-scene output dir from the filename.
                #
                # Create output dirs upfront (they're needed by _process_single_timepoint)
                for sf in scene_subfolders:
                    (output_root / sf).mkdir(parents=True, exist_ok=True)

                if output_callback:
                    output_callback(
                        f"  Processing {len(scene_subfolders)} scene(s) as flat queue from {input_base_dir}"
                    )

                temp_params = params.copy()

                with performance_timer(
                    "segmentation_all_scenes",
                    scenes=len(scene_subfolders),
                    nuclei_model=_nuc_model_name,
                    cyto_model=_cyto_model_name,
                    backend=_pools_backend(shared_nuclei_pool, shared_cyto_pool),
                    requested_backend=_requested_backend,
                    method=seg_method,
                    tp_start=row_tp_start,
                    tp_end=row_tp_end,
                ):
                    total_processed = run_segmentation_batch(
                        raw_path=str(input_base_dir),
                        project_root=str(output_root),
                        params=temp_params,
                        nuclei_channel=nuclei_channel,
                        cyto_channel=cyto_channel,
                        tp_start=row_tp_start,
                        tp_end=row_tp_end,
                        preloaded_nuclei_pool=shared_nuclei_pool,
                        preloaded_cyto_pool=shared_cyto_pool,
                        preloaded_scheduler=shared_scheduler,
                    )

                if output_callback:
                    output_callback(f"    Processed {total_processed} timepoints across {len(scene_subfolders)} scenes")

                if total_processed > 0:
                    if output_callback:
                        output_callback(
                            f"  OK:: Processed {total_processed} total timepoints across {len(scene_subfolders)} scenes"
                        )
                    return (
                        idx,
                        filepath,
                        True,
                        f"Processed {total_processed} timepoints across {len(scene_subfolders)} scenes",
                        total_processed,
                    )
                else:
                    if output_callback:
                        output_callback("  FAIL:: No timepoints processed")
                    return (idx, filepath, False, "No timepoints were processed (0 output files)", 0)

            else:
                # No scene subfolders - process base directory directly
                input_dir = input_base_dir / file_dirname

                # Extract preprocessing folder name from input_base_dir
                preproc_name = input_base_dir.name  # e.g., "FixedOffsetCorrected_AttenuationCorrected_Denoised"

                # Canonical key is seg_nuclei_method; `seg_method` is its
                # migrate-deleted duplicate and is absent from migrated CSVs.
                seg_method, _ = select_compartment_preproc_prefix(params, "nuclei")

                # Create output root directory: project/{preproc}_{method}/
                output_root = output_base_dir.parent / f"{preproc_name}_{seg_method}"
                segment_output_dir = output_root / file_dirname
                segment_output_dir.mkdir(parents=True, exist_ok=True)

                if not input_dir.exists():
                    raise FileNotFoundError(f"Preprocessing output directory not found: {input_dir}")

                if output_callback:
                    output_callback(f"  Input: {input_dir}")
                    output_callback(f"  Output: {segment_output_dir}")

                # Temporarily override output directory in params
                temp_params = params.copy()

                # Run batch segmentation on timepoints in this preprocessing directory
                # Pass segment_output_dir as project_root (it IS the final output directory)
                # Use row-level tp_start/tp_end (from datatable) which override globals
                num_processed = run_segmentation_batch(
                    raw_path=str(input_dir),
                    project_root=str(segment_output_dir),
                    params=temp_params,
                    nuclei_channel=nuclei_channel,
                    cyto_channel=cyto_channel,
                    tp_start=row_tp_start,
                    tp_end=row_tp_end,
                    preloaded_nuclei_pool=shared_nuclei_pool,
                    preloaded_cyto_pool=shared_cyto_pool,
                    preloaded_scheduler=shared_scheduler,
                )

                if num_processed > 0:
                    if output_callback:
                        output_callback(f"  OK:: Processed {num_processed} timepoints")
                    return (idx, filepath, True, f"Processed {num_processed} timepoints", num_processed)
                else:
                    if output_callback:
                        output_callback("  FAIL:: No timepoints processed")
                    return (idx, filepath, False, "No timepoints were processed (0 output files)", 0)

        except (StopProcessing, ModelDependencyError):
            raise
        except Exception as e:
            if output_callback:
                output_callback(f"  ERROR:: {e}")
            return (idx, filepath, False, str(e), None)

    # Process files (parallel or sequential based on batch_workers)
    if batch_workers > 1:
        # Parallel processing with ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=batch_workers) as executor:
            # Submit all tasks
            futures = {
                executor.submit(_process_single_file, idx, row): (idx, row)
                for idx, row in enumerate(valid_paths.itertuples(), start=1)
            }

            # Collect results as they complete
            for future in as_completed(futures):
                try:
                    idx, filepath, success, message, num_processed = future.result()
                except ModelDependencyError:
                    # Queued inputs would fail the same way; leaving the block waits for running ones.
                    executor.shutdown(wait=False, cancel_futures=True)
                    raise

                if success:
                    logger_obj.add_record(
                        filepath=filepath,
                        status="success",
                        step="segment",
                        output_dir=str(output_base_dir / sanitize_dirname(filepath)),
                    )
                else:
                    logger_obj.add_record(filepath=filepath, status="failed", step="segment", error_message=message)
    else:
        # Sequential processing (original behavior when batch_workers=1)
        for idx, row in enumerate(valid_paths.itertuples(), start=1):
            idx, filepath, success, message, num_processed = _process_single_file(idx, row)

            if success:
                logger_obj.add_record(
                    filepath=filepath,
                    status="success",
                    step="segment",
                    output_dir=str(output_base_dir / sanitize_dirname(filepath)),
                )
            else:
                logger_obj.add_record(filepath=filepath, status="failed", step="segment", error_message=message)

    # Save batch processing log
    logger_obj.save_to_csv()

    if output_callback:
        output_callback(f"\n{logger_obj.get_summary()}")

    return logger_obj


# ==================== STATIC CONFIG VALIDATION ====================

# Built-in Cellpose model ids that are valid without a path on disk.
_BUILTIN_SEG_MODELS = frozenset({"cpsam", "nuclei", "cyto", "cyto2", "cyto3"})


def _validate_seg_model(role: str, model: str, problems: list[str]) -> None:
    """Append a problem string if ``model`` is neither a built-in id nor an
    existing path, nor a weights URL that is cached or answers (checked without
    downloading it). Empty collapses to ``cpsam`` (built-in) per the
    ``preload_segmentation_models`` convention, so it is always valid.
    """
    resolved = (model or "").strip() or "cpsam"
    # A bare built-in id (no separator, no suffix) is accepted as-is.
    if resolved.lower() in _BUILTIN_SEG_MODELS:
        return
    if is_model_url(resolved):
        problem = model_url_problem(resolved)
        if problem:
            problems.append(f"{role} model: {problem}")
        return
    p = Path(resolved)
    has_separator = os.sep in resolved or (os.altsep is not None and os.altsep in resolved)
    if not has_separator and not p.suffix:
        # Unknown bare id — Cellpose treats it as a built-in name; let it
        # through here (resolution happens at load) but flag obviously wrong
        # entries only when they look like a path.
        return
    if not safe_path_exists(p):
        problems.append(
            f"{role} model not found: '{resolved}'. "
            f"Provide an existing .pth/.pt weights file (or directory), or a "
            f"built-in name ({', '.join(sorted(_BUILTIN_SEG_MODELS))}); leave blank for cpsam."
        )
        return
    # The path exists but may still be an ambiguous custom dir that only fails at
    # load — resolve it now so the error is aggregated here, not raised per-timepoint.
    try:
        _resolve_model_path(resolved)
    except ValueError as e:
        problems.append(f"{role} model configuration is invalid: {e}")


def validate_segmentation_config(params: dict[str, Any], input_dir: str | Path | None) -> None:
    """Validate static segmentation config ONCE before the per-timepoint loop.

    Aggregates all configuration problems and raises a single ``ValueError``
    so a misconfigured run fails fast with one clear message instead of
    re-raising the same error on every timepoint (Issue #241).

    Validates:

    - ``seg_run_nuclei`` + ``seg_model_nuc`` resolvable (existing path,
      built-in id, or a weights URL that is cached or answers; empty -> ``cpsam``).
    - ``seg_run_cyto`` + ``seg_model_cyto`` likewise.
    - ``input_dir`` exists and contains at least one TIFF.
    - ROI source channel index is a plausible (non-negative) integer when
      channel-based ROI detection is enabled.
    - Label-free model dir/variant exist when label-free input is used.
    - ``seg_boundary_mode`` is one of ``BOUNDARY_MODES``.

    Raises
    ------
    ValueError
        If any problem is found. The message lists every problem.
    """
    problems: list[str] = []

    run_nuclei = str(params.get("seg_run_nuclei", "True")).lower() == "true"
    # Default matches runtime parsing (seg_run_cyto defaults True), so a missing
    # cyto config is validated here rather than failing later per-timepoint.
    run_cyto = str(params.get("seg_run_cyto", "True")).lower() == "true"

    if not run_nuclei and not run_cyto:
        problems.append("No segmentation target enabled: set seg_run_nuclei and/or seg_run_cyto to True.")

    if run_nuclei:
        _validate_seg_model("nuclei", str(params.get("seg_model_nuc", "")), problems)
    if run_cyto:
        _validate_seg_model("cell", str(params.get("seg_model_cyto", "")), problems)

    # Input directory must exist and hold at least one TIFF.
    if input_dir is None:
        problems.append("Input directory not provided for segmentation.")
    else:
        in_path = Path(input_dir)
        if not safe_path_exists(in_path):
            problems.append(
                f"Input directory not found: '{in_path}'. Ensure preprocessing has completed and produced output."
            )
        elif not in_path.is_dir():
            problems.append(f"Input path is not a directory: '{in_path}'.")
        elif not any(p.suffix.lower() in (".tif", ".tiff") for p in in_path.rglob("*")):
            # Recursive + case-insensitive: TIFFs may live in scene subfolders
            # and on case-sensitive filesystems may use uppercase extensions.
            problems.append(
                f"No TIFF images found in input directory: '{in_path}'. Expected .tif/.tiff files from preprocessing."
            )

    # ROI source channel index plausibility (channel-based ROI only).
    if (
        str(params.get("seg_roi_enable", "True")).lower() == "true"
        and str(params.get("seg_roi_source", "channel")).lower() == "channel"
    ):
        raw_idx = params.get("seg_roi_source_channel_index", "0")
        try:
            roi_idx = int(raw_idx)
        except (TypeError, ValueError):
            problems.append(f"ROI source channel index must be an integer, got '{raw_idx}'.")
        else:
            if roi_idx < 0:
                problems.append(f"ROI source channel index must be >= 0, got {roi_idx}.")

    # Label-free model dir/variant must exist when label-free is in use.
    lf_enabled = str(params.get("label_free_enabled", "False")).lower() == "true"
    if lf_enabled:
        lf_dir = str(params.get("label_free_model_dir", "")).strip()
        if not lf_dir:
            problems.append(
                "Label-free enabled but label_free_model_dir is empty. "
                "Set it to the directory containing the label-free model."
            )
        elif not safe_path_exists(Path(lf_dir)):
            problems.append(
                f"Label-free model directory not found: '{lf_dir}'. Set label_free_model_dir to an existing directory."
            )
        else:
            # CSV carries lf_model_variant; label_free_model_variant is the
            # request-path name — read both or the preflight never fires from CSV.
            variant = str(params.get("lf_model_variant") or params.get("label_free_model_variant") or "").strip()
            if variant and not safe_path_exists(Path(lf_dir) / variant):
                problems.append(f"Label-free model variant '{variant}' not found under '{lf_dir}'.")

    boundary_mode = str(params.get("seg_boundary_mode") or "").strip() or "none"
    if boundary_mode not in BOUNDARY_MODES:
        problems.append(
            f"seg_boundary_mode={boundary_mode!r} is not a recognised value. Expected one of: {', '.join(BOUNDARY_MODES)}."
        )

    if problems:
        raise ValueError(
            "Segmentation configuration is invalid (fix these before running):\n  - " + "\n  - ".join(problems)
        )


# ==================== MODEL POOL ====================


def model_backend(model: Any) -> str:
    """The backend a loaded Cellpose model runs: ``tensorrt`` once its net is the engine module."""
    return "tensorrt" if type(getattr(model, "net", None)).__name__ == "TRTEngineModule" else "pytorch"


def _pools_backend(*pools: dict[int, Any] | None) -> str:
    """The backend the pooled models actually run, for performance records.

    ``mixed`` when some engines built and others fell back; ``unknown`` when no pool was
    pre-loaded (each batch then loads its own models, which this cannot see).
    """
    backends = {
        model_backend(model) for pool in pools if pool for q in pool.values() for model in list(getattr(q, "queue", ()))
    }
    if not backends:
        return "unknown"
    return backends.pop() if len(backends) == 1 else "mixed"


def preload_segmentation_models(
    params: dict[str, Any],
    devices: list[int],
    use_gpu: bool,
    slots_per_device: int = 1,
) -> tuple[dict[int, Any], dict[int, Any]]:
    """Pre-load Cellpose model pool for concurrent segmentation.

    Creates ``slots_per_device`` model instances per device, stored in
    thread-safe ``queue.Queue`` objects.  After a thread acquires a GPU
    slot from the scheduler semaphore it can immediately ``.get()`` a
    model from the corresponding queue, use it, then ``.put()`` it back.

    Parameters
    ----------
    params : dict
        Segmentation parameters.  Reads ``seg_model_nuc``,
        ``seg_model_cyto``, ``seg_run_nuclei``, ``seg_run_cyto``.
    devices : list[int]
        GPU device IDs (e.g. ``[0, 1]``).  Pass ``[]`` for CPU-only.
    use_gpu : bool
        Whether to create GPU-enabled models.
    slots_per_device : int
        Number of model instances to create per device (matches the
        scheduler's semaphore capacity).

    Returns
    -------
    nuclei_pool : dict[int, queue.Queue]
        ``{device_key: Queue[CellposeModel]}``.  Device key is ``-1``
        for CPU.
    cyto_pool : dict[int, queue.Queue]
        Same structure for the cytoplasm model.
    """
    from queue import Queue

    memfix.configure(params)
    if memfix.enabled("alloc"):
        ensure_expandable_segments()
    try:
        from cellpose import models
    except ImportError as e:
        if "cellpose" in str(e).lower():
            raise ImportError("Cellpose not installed. Please install cellpose>=4.0") from e
        raise ImportError(
            f"Cellpose import failed due to a dependency error: {e}. Check Pillow/torchvision version compatibility."
        ) from e

    run_nuclei = str(params.get("seg_run_nuclei", "True")).lower() == "true"
    run_cyto = str(params.get("seg_run_cyto", "False")).lower() == "true"
    nuclei_model = str(params.get("seg_model_nuc", "")).strip() or "cpsam"
    cyto_model = str(params.get("seg_model_cyto", "")).strip() or "cpsam"
    use_bfloat16 = str(params.get("seg_use_bfloat16", "False")).lower() == "true"

    nuclei_resolved, nuclei_is_custom = _resolve_model_path(nuclei_model) if run_nuclei else ("", False)
    cyto_resolved, cyto_is_custom = _resolve_model_path(cyto_model) if run_cyto else ("", False)
    if run_nuclei:
        _assert_builtin_model_available("nuclei", nuclei_model, nuclei_is_custom)
    if run_cyto:
        _assert_builtin_model_available("cell", cyto_model, cyto_is_custom)
    # params carries project_root; falling back to the CWD here made built-in
    # models cache their engines wherever the process happened to start, so a
    # run from another directory silently rebuilt them.
    _pool_root = str(params.get("project_root") or "").strip()
    if not _pool_root:
        _pool_root = str(Path.cwd())
        logger.warning(
            "project_root missing from params — caching built-in TensorRT engines under the "
            "current directory (%s). Engines will rebuild if the pipeline is next launched "
            "from elsewhere.",
            _pool_root,
        )
    nuclei_trt_cache = _trt_cache_for(nuclei_resolved, nuclei_is_custom, _pool_root)
    cyto_trt_cache = _trt_cache_for(cyto_resolved, cyto_is_custom, _pool_root)

    model_devices: list[int | None] = list(devices) if devices else [None]

    def _key(dev: int | None) -> int:
        return -1 if dev is None else int(dev)

    nuclei_pool: dict[int, Queue] = {}
    cyto_pool: dict[int, Queue] = {}

    if run_nuclei:
        logger.info(
            f"Pre-loading nuclei model pool — {_format_model_source('nuclei', nuclei_model)} "
            f"({slots_per_device} per device)"
        )
        for dev in model_devices:
            key = _key(dev)
            cp_device = make_torch_device(dev, use_gpu=use_gpu)
            warmup_torch_device(dev, use_bfloat16=use_bfloat16)
            q: Queue = Queue()
            for _ in range(slots_per_device):
                with bind_gpu_device(dev):
                    m = models.CellposeModel(
                        gpu=use_gpu,
                        pretrained_model=nuclei_resolved,
                        device=cp_device,
                        use_bfloat16=use_bfloat16,
                    )
                    _assert_loaded_model_matches("nuclei", nuclei_resolved, m)
                    m = _maybe_compile_model(
                        m,
                        params,
                        device_id=dev,
                        cache_dir=nuclei_trt_cache,
                        model_name=_extract_model_name(nuclei_resolved),
                    )
                q.put(m)
            nuclei_pool[key] = q
        logger.info("Nuclei model pool loaded")

    if run_cyto:
        logger.info(
            f"Pre-loading cell model pool — {_format_model_source('cell', cyto_model)} ({slots_per_device} per device)"
        )
        for dev in model_devices:
            key = _key(dev)
            cp_device = make_torch_device(dev, use_gpu=use_gpu)
            warmup_torch_device(dev, use_bfloat16=use_bfloat16)
            q = Queue()
            for _ in range(slots_per_device):
                with bind_gpu_device(dev):
                    m = models.CellposeModel(
                        gpu=use_gpu,
                        pretrained_model=cyto_resolved,
                        device=cp_device,
                        use_bfloat16=use_bfloat16,
                    )
                    _assert_loaded_model_matches("cell", cyto_resolved, m)
                    m = _maybe_compile_model(
                        m,
                        params,
                        device_id=dev,
                        cache_dir=cyto_trt_cache,
                        model_name=_extract_model_name(cyto_resolved),
                        compartment="cyto",
                    )
                q.put(m)
            cyto_pool[key] = q
        logger.info("Cell model pool loaded")

    return nuclei_pool, cyto_pool


# ==================== NEW API BRIDGE ====================


def run_segmentation_pipeline(
    input_path: Path,
    output_dir: Path,
    channel: str,
    model_type: str = "cpsam",
    diameter: float | None = None,
    flow_threshold: float = 0.0,
    cellprob_threshold: float = 0.0,
    min_size: int = 100,
    use_gpu: bool = True,
    use_3d: bool = True,
    progress_callback=None,
    params: dict[str, Any] | None = None,
    nuclei_input_override: str | Path | None = None,
    cyto_input_override: str | Path | None = None,
    gpu_scheduler=None,
    model_cache=None,
) -> dict[str, Any]:
    """
    Bridge function for the new typed API.

    This function adapts the existing run_segmentation function to work with
    the new bfs2.api interface.

    Parameters
    ----------
    input_path : Path
        Input file or directory path
    output_dir : Path
        Output directory for masks
    channel : str
        Channel name for segmentation
    model_type : str
        Cellpose model type (cpsam, nuclei, etc.) - default: cpsam for Cellpose 4
    diameter : float, optional
        Expected object diameter
    flow_threshold : float
        Flow error threshold
    cellprob_threshold : float
        Cell probability threshold
    min_size : int
        Minimum object size in voxels
    use_gpu : bool
        Use GPU acceleration
    use_3d : bool
        Use 3D segmentation vs 2D stitched
    progress_callback : callable, optional
        Progress callback(current, total, message)
    params : dict, optional
        Additional parameters dict to merge (overrides defaults)

    Returns
    -------
    dict
        Result dictionary with:
        - total_objects: int
        - num_timepoints: int
        - objects_per_timepoint: dict
        - output_dir: Path
    """
    # Build default params dict for legacy function
    default_params = {
        "seg_model_nuc": model_type,
        "seg_method": "3d_flows" if use_3d else "2d_stitched",
        # Nuclei-specific parameters (since default is nuclei=True, cyto=False)
        "seg_nuclei_flow_threshold": str(flow_threshold),
        "seg_nuclei_cellprob_threshold": str(cellprob_threshold),
        "seg_nuclei_min_size": str(min_size),
        # Cell-specific parameters (for when cyto is enabled)
        "seg_cell_flow_threshold": str(flow_threshold),
        "seg_cell_cellprob_threshold": str(cellprob_threshold),
        "seg_cell_min_size": str(min_size),
        "seg_use_denoised": "True",
        "seg_use_raw": "False",
        "seg_run_nuclei": "True",
        "seg_run_cyto": "False",
        "seg_downsample": "2",
        "seg_roi_enable": "True",
        "seg_obj_filtering": "False",
        "seg_min_z_slices": "4",
        "seg_min_object_volume": "5000",
        "seg_use_gpu": str(use_gpu),
        "seg_use_bfloat16": "True",
    }

    if diameter:
        default_params["seg_diameter"] = str(diameter)

    # Merge with provided params (overrides defaults)
    if params:
        default_params.update(params)

    params = default_params

    gpu_devices = resolve_gpu_devices(
        params.get("seg_gpu_devices", params.get("seg_gpu_device", "auto")),
        fallback=0,
        use_gpu=use_gpu,
    )
    gpu_device = gpu_devices[0] if use_gpu and gpu_devices else None

    # Determine channel index from channel name (Issue #239).
    # Tolerant of bare integers ("2") and "C"-prefixed names ("C2"); falls
    # back to 0 when channel is empty or unparseable.
    m = re.fullmatch(r"[Cc]?(\d+)", channel.strip()) if channel else None
    channel_idx = int(m.group(1)) if m else 0

    try:
        # Device assignment: use scheduler for round-robin, no semaphore hold.
        # GPU serialization is handled by the model pool inside run_segmentation()
        # — only one worker can borrow a model per device at a time.
        if gpu_scheduler is not None:
            assigned_device = gpu_scheduler.next_device()
            if assigned_device is not None:
                gpu_device = assigned_device
                params["seg_gpu_device"] = str(assigned_device)

        # Pass model_cache through — run_segmentation() borrows/returns models
        # with tight scope (only during Cellpose eval), so other workers can
        # do CPU preprocessing while waiting for the GPU.
        nuclei_masks, cyto_masks, nuclei_stem, cyto_stem = run_segmentation(
            raw_path=str(input_path),
            project_root=str(output_dir.parent),
            params=params,
            nuclei_channel=channel_idx,
            # Forward the persisted seg_debug_mode flag to run_segmentation's
            # existing debug_mode consumer (log_step / PerformanceTimer gating)
            # instead of hardcoding False, which silently dropped the toggle.
            debug_mode=get_param(params, "seg_debug_mode", False),
            nuclei_input_override=nuclei_input_override,
            cyto_input_override=cyto_input_override,
            gpu_device=gpu_device,
            model_cache=model_cache,
            output_dir_override=str(output_dir),
            merge_fragments=True,
            fragment_merge_intensity_path=nuclei_input_override or input_path,
        )

        # Save results OUTSIDE the acquire block so GPU slot is released during I/O
        # Dual nuclei mode names the mask after the primary nuclei channel — see
        # nuclei_mask_stem.
        nuclei_stem = nuclei_mask_stem(nuclei_stem, params)
        save_segmentation_results(
            nuclei_masks=nuclei_masks,
            cyto_masks=cyto_masks,
            output_dir=str(output_dir),
            nuclei_filename=nuclei_stem,
            cyto_filename=cyto_stem if cyto_stem else nuclei_stem,
        )

        # Count objects
        total_objects = 0
        if nuclei_masks is not None:
            # seg_memfix ooc: the labels come from the masks' label table, never a full-resolution array
            labels = nuclei_masks.unique() if isinstance(nuclei_masks, ooc.OocMasks) else np.unique(nuclei_masks)
            total_objects = len(labels) - 1  # Exclude background

        result = {
            "total_objects": total_objects,
            "num_timepoints": 1,
            "objects_per_timepoint": {0: total_objects},
            "output_dir": output_dir,
        }

        # Structure segmentation (Nellie / MegaSeg) now runs as a per-scene BATCH
        # step from the segment-stage callers (CLI/UI) via
        # bfs2.segmentation.structure_segmentation.run_structure_segmentation_batch.
        # That writes structure masks to segmented/<input folder>_<engine>/, supports
        # multiple FL channels, and uses round-robin multi-GPU scheduling — so it
        # is intentionally NOT invoked here in the per-timepoint Cellpose path.

        # Debug-crop saves and other best-effort work may still be in flight on
        # the post-processing executor. Drain before returning: the caller — a
        # pipeline run's features stage, for instance — reads this scene's
        # outputs immediately, and any critical task failure must surface here
        # rather than as a missing file later. run_segmentation_batch already
        # drains; this path did not.
        wait_for_pending_postprocess()

        return result

    except Exception as e:
        logger.error(f"Segmentation pipeline failed: {e}")
        raise
