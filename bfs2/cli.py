"""
BFS2 Command Line Interface.

This module provides a comprehensive CLI for running BFS2 pipelines
in headless mode, suitable for batch processing and automation.

Usage:
    bfs batch project/configs/processing_parameters.csv project/paths_csv/file_list.csv --stages preprocess,segment,features,track,postprocess --output-dir project --gpu
    bfs segment --input-path data/image.nd2 --channel DAPI
    bfs track --masks-dir project/masks/DAPI
    bfs features --masks-dir project/masks --raw-dir project/raw --channels DAPI,GFP
    bfs pipeline --input-path data/image.nd2 --stages segment,track,features

For help:
    bfs --help
    bfs batch --help
    bfs segment --help
"""

from __future__ import annotations

import dataclasses
import re
import signal
import sys
import threading
import time
from collections.abc import Collection, Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from typing import Literal

    from bfs2.plugins.base import BFS2Plugin
    from bfs2.training.labelfree_noise_aug import Camera

# ONE definition of stage-input resolution, shared with the segmentation
# orchestrator so the CLI and the GUI cannot resolve a project differently.
from bfs2.utils.folder_naming import folder_present as _folder_present
from bfs2.utils.folder_naming import resolve_seg_input_source
from bfs2.utils.folder_naming import sole_denoised_folder as _sole_denoised_folder

from .adapters import (
    params_to_feature_request,
    params_to_preprocess_request,
    params_to_tracking_request,
)
from .api import (
    load_params_csv,
    run_classification,
    run_features,
    run_labelfree_selection,
    run_labelfree_training,
    run_pipeline,
    run_preprocessing,
    run_segmentation,
    run_tracking,
    run_training,
)
from .config.params_io import deserialize_mask_sets
from .config.stages import (
    DEFAULT_BATCH_STAGES,
    DEFAULT_WORKFLOW_STAGES,
    PIPELINE_STAGES,
    PROJECT_CHECKPOINT_STEM,
    PROJECT_SCOPED_STAGES,
)
from .types import (
    BOUNDARY_MODES,
    ClassificationRequest,
    FeatureRequest,
    LabelFreeTrainingRequest,
    PipelineRequest,
    PreprocessRequest,
    SegmentationRequest,
    TrackingRequest,
    TrainingRequest,
    as_literal,
)


def _print_result(result, verbose: bool = False):
    """Print result summary to console."""
    if result.success:
        print(f"\n{'=' * 60}")
        print(f"SUCCESS: {result.__class__.__name__.replace('Result', '')}")
        print(f"{'=' * 60}")
        print(f"Run ID: {result.run_id}")
        print(f"Duration: {result.duration_seconds:.2f}s")

        if result.manifest_path:
            print(f"Manifest: {result.manifest_path}")

        # Print stage-specific info
        if hasattr(result, "masks_dir") and result.masks_dir:
            print(f"Masks: {result.masks_dir}")
        if hasattr(result, "num_objects"):
            print(f"Objects: {result.num_objects}")
        if hasattr(result, "num_tracks"):
            print(f"Tracks: {result.num_tracks}")
        if hasattr(result, "features_path") and result.features_path:
            print(f"Features: {result.features_path}")
        if hasattr(result, "model_path") and result.model_path:
            print(f"Model: {result.model_path}")
        if getattr(result, "loss_curve_path", None):
            print(f"Loss curve: {result.loss_curve_path}")
        if getattr(result, "eval_metrics", None):
            print("Eval AP@IoU:")
            for mode, by_threshold in result.eval_metrics.items():
                if isinstance(by_threshold, dict):
                    aps = ", ".join(f"IoU {thr}: {ap:.4f}" for thr, ap in by_threshold.items())
                    print(f"  [{mode}] {aps}")
                else:  # flat fallback
                    print(f"  IoU {mode}: {by_threshold:.4f}")

        if verbose and hasattr(result, "summary_metrics") and result.summary_metrics:
            print("\nMetrics:")
            for key, value in result.summary_metrics.items():
                print(f"  {key}: {value}")
    else:
        print(f"\n{'=' * 60}")
        print(f"FAILED: {result.__class__.__name__.replace('Result', '')}")
        print(f"{'=' * 60}")
        print(f"Error: {result.error_message}")
        sys.exit(1)


def _progress_callback(stage: str, current: int, total: int, message: str = ""):
    """Simple progress callback for CLI."""
    if total > 0:
        pct = current / total * 100
        bar_width = 40
        filled = int(bar_width * current / total)
        bar = "=" * filled + "-" * (bar_width - filled)
        print(f"\r[{bar}] {pct:5.1f}% {stage}: {message[:30]:<30}", end="", flush=True)
        if current >= total:
            print()  # Newline when done


def _parse_gpu_devices_param_raw(raw: str | None) -> list[int] | None:
    """Parse a raw GPU devices CSV value. Returns None if unset.

    Accepts comma-separated integers (``"0,1"``) or the literal ``"auto"``,
    which expands to all currently-available GPUs (or ``[0]`` if none are
    visible). Raises ``ValueError`` on any other non-numeric value.

    Python Fire parses ``--gpu-devices 0,1`` into a tuple ``(0, 1)`` and a single
    ``--gpu-devices 0`` into an int, so normalize non-string inputs to a CSV string.
    """
    if raw is None:
        return None
    if isinstance(raw, (tuple, list)):
        raw = ",".join(str(x) for x in raw)
    elif not isinstance(raw, str):
        raw = str(raw)
    if not raw.strip():
        return None
    if raw.strip().lower() == "auto":
        from bfs2.utils.gpu_scheduler import detect_available_gpu_count

        n = detect_available_gpu_count()
        return list(range(n)) if n > 0 else [0]
    try:
        parsed = [int(x.strip()) for x in raw.split(",") if x.strip()]
    except ValueError as exc:
        raise ValueError(f"Invalid GPU device value: {raw!r} (expected comma-separated integers or 'auto')") from exc
    devices: list[int] = []
    seen: set[int] = set()
    for device in parsed:
        if device < 0:
            raise ValueError(f"Invalid GPU device value: {raw!r} (device ids must be >= 0)")
        if device in seen:
            continue
        seen.add(device)
        devices.append(device)
    return devices or None


def _parse_gpu_devices(gpu_devices, fallback: int = 0) -> list[int]:
    """Parse GPU IDs with fallback.

    Accepts a comma-separated string ("0,1") OR an already-parsed sequence — Fire turns
    a ``--gpu-devices 0,1`` value into a tuple ``(0, 1)``, so handle both.
    """
    items = gpu_devices if isinstance(gpu_devices, (list, tuple)) else str(gpu_devices).split(",")
    out: list[int] = []
    seen: set[int] = set()
    for part in items:
        try:
            gpu_id = int(str(part).strip())
        except ValueError:
            continue
        if gpu_id < 0 or gpu_id in seen:
            continue
        seen.add(gpu_id)
        out.append(gpu_id)
    return out or [int(fallback)]


def _resolve_labelfree_output_dir(
    output_dir: str, projects: list[Path], dirs: list[Path], training_csv: str | Path | None = None
) -> Path:
    """Resolve the label-free training output directory.

    The CLI default is the literal ``"project"`` sentinel; ``Path("project").resolve()``
    would create a stray ``<cwd>/project`` folder. When the sentinel is seen, anchor the
    output at the first project dir (project mode), else the first project listed in
    ``training_csv`` (training_csv-only mode), else the first dataset dir, else the
    current working directory. An explicit path is resolved unchanged.
    """
    if str(output_dir) == "project":
        if projects:
            return projects[0].resolve()
        if training_csv:
            from bfs2.training.labelfree_project import read_training_csv

            csv_projects = read_training_csv(Path(training_csv))
            if csv_projects:
                return csv_projects[0].resolve()
        if dirs:
            return dirs[0].resolve()
        return Path.cwd().resolve()
    return Path(output_dir).resolve()


def _comma_items(value) -> list[str]:
    """Split a ``lo,hi`` / ``z,y,x`` CLI value into its parts.

    Fire turns a bare ``--roi-size 64,160,160`` or ``--aug-gamma 0.9,1.5`` into a tuple before
    the command sees it, so ``str(value).split(",")`` would yield ``"(64"``. Accept both forms.
    """
    items = value if isinstance(value, (list, tuple)) else str(value).split(",")
    return [str(v).strip() for v in items if str(v).strip()]


def _camera_option(camera: Any) -> Camera | None:
    """A camera option ``offset,gain,read_noise`` as the camera; blank is ``None``.

    Raises:
        ValueError: If it is not three numbers in range.
    """
    from .training.labelfree_noise_aug import parse_camera

    try:
        values = [float(v) for v in _comma_items(camera)]
    except ValueError:
        raise ValueError(f"camera must be 'offset,gain,read_noise' numbers, got {camera!r}.") from None
    return parse_camera(values) if values else None


def _f_range_option(f_range: Any) -> tuple[float, float]:
    """``--noise-aug-f-range lo,hi`` as two numbers.

    Raises:
        ValueError: If it is not two numbers.
    """
    try:
        values = [float(v) for v in _comma_items(f_range)]
    except ValueError:
        values = []
    if len(values) != 2:
        raise ValueError(f"noise_aug_f_range must be two numbers 'lo,hi' (e.g. '0.025,1.0'), got {f_range!r}.")
    return values[0], values[1]


def _fire_text(value: Any) -> str:
    """A text option as typed: Fire turns ``--control_label 0`` into the int ``0`` and ``a,b`` into a tuple.

    A label compared with a table's text column must stay text, or ``0`` matches no row. ``None`` is ``""``.
    """
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return ",".join(map(str, value))
    return str(value)


def _project_roots_arg(value: str | Sequence[str]) -> list[Path]:
    """``"A;B;C"`` (the ``--project_roots`` convention) as paths; Fire may already hand back a tuple."""
    items = value if isinstance(value, (list, tuple)) else str(value).split(";")
    return [Path(str(v).strip()) for v in items if str(v).strip()]


def _data_viewer_argv(
    project: str,
    project_roots: str | Sequence[str],
    workspace: str,
    *,
    chain: str = "",
    mode: str = "auto",
    session_id: str,
    port: int = 0,
    debug: bool = False,
) -> list[str]:
    """``bfs2.ui.dashboard.launch`` arguments for ``bfs data_viewer`` (pure).

    Exactly one of ``project``, ``project_roots`` (``"A;B"``) or ``workspace``;
    a single ``project_roots`` entry opens that one project.
    """
    roots = [p.as_posix() for p in _project_roots_arg(project_roots)]
    given = [bool(project), bool(roots), bool(workspace)]
    if sum(given) != 1:
        raise ValueError(
            'Give exactly one of a project folder, --project_roots "A;B;..." (projects to compare) or '
            "--workspace <saved workspace name>."
        )
    argv = ["--session-id", session_id, "--mode", mode or "auto"]
    if chain:
        argv += ["--chain", chain]
    if port:
        argv += ["--port", str(int(port))]
    if debug:
        argv.append("--debug")
    if workspace:
        return [*argv, "--workspace", workspace]
    if project or len(roots) == 1:
        return [*argv, "--project-root", Path(project).as_posix() if project else roots[0]]
    # The nargs list goes last so argparse cannot swallow a scalar flag into it.
    return [*argv, "--project-roots", *roots]


def _parse_base_models(base_models: str) -> list[str]:
    """Parse the ``--base-models`` value into a list of base-model names.

    Empty string -> ``[]`` (single-model mode). The sentinel ``"all"`` expands to all
    of cellpose's built-in models. Otherwise a comma-separated list is split and
    trimmed.
    """
    raw = str(base_models).strip()
    if not raw:
        return []
    if raw.lower() == "all":
        from .training.trainer import builtin_cellpose_model_names

        return builtin_cellpose_model_names()
    return [m.strip() for m in raw.split(",") if m.strip()]


def _is_loopback_host(host: str) -> bool:
    """Return True when binding to ``host`` keeps the socket on this machine.

    Delegates to :func:`bfs2.service.app.is_loopback_host` so there is ONE
    loopback predicate. This module had its own copy, which recognised fewer
    spellings than the service's (it missed the IPv4-mapped
    ``::ffff:127.0.0.1`` a dual-stack socket reports); two predicates
    disagreeing about what "local" means is how a bind gets judged one way and
    an incoming peer the other. Imported lazily: this module must stay usable
    without the optional FastAPI extra.
    """
    from bfs2.service.app import is_loopback_host

    return is_loopback_host(host.strip().strip("[]"))


def _looks_like_absolute_path(path_str: str) -> bool:
    """Return True for POSIX, UNC, or Windows drive-qualified absolute paths."""
    path = Path(path_str)
    if path.is_absolute():
        return True
    if len(path_str) >= 3 and path_str[1] == ":" and path_str[2] in ("\\", "/"):
        return True
    if path_str.startswith("\\\\"):
        return True
    return False


def _coerce_input_path(input_path: str) -> str | Path:
    """Return a remote URL unchanged (as a string) or a local path as a ``Path``.

    ``PreprocessRequest.input_path`` is typed ``Path | str`` so cloud inputs can
    pass through verbatim. Wrapping a URL in ``Path()`` collapses the ``//``
    (``https://…`` → ``https:/…``), which then fails ``is_url_path`` and the
    downstream existence check — silently breaking every http/https/s3/gs input
    in batch mode.
    """
    from .utils.path_utils import is_url_path

    return input_path if is_url_path(input_path) else Path(input_path)


def _scene_file_stem(path: str) -> str:
    """File stem matching the preprocessing scene-dir naming.

    Delegates to the shared :func:`bfs2.utils.path_utils.scene_stem` namer so
    ``bfs batch`` segment/features derive scene-folder names identically to the
    extractor. LOCAL OME-Zarr/OME-TIFF inputs keep the ``.ome`` infix
    (``foo.ome.zarr`` → ``foo.ome_S0``); URL inputs strip it. Deriving the stem
    any other way drops the extracted ``{stem}_S{n}`` folders and segmentation
    can't find the preprocessed TIFFs.
    """
    from .utils.path_utils import scene_stem

    return scene_stem(path)


#: Process-level cache of the segmentation GPU scheduler + Cellpose model pool, keyed by
#: everything that defines them. ``batch`` calls ``_run_batch_pipeline`` once per file,
#: and ``preload_segmentation_models`` has no cache of its own, so without this every
#: scene paid a fresh model load + ``.to(device)`` (+ any torch.compile / TensorRT build)
#: — the GUI builds both ONCE for all scenes (pages/segment.py). It also stabilises the
#: slot autotune, which reads live free VRAM: re-running it per file, with the previous
#: pool still resident in torch's caching allocator, ratcheted the slot count down as the
#: run progressed.
_SEG_RUNTIME_CACHE: dict[tuple, tuple[Any, Any]] = {}


def _segmentation_runtime_key(
    params: dict, devices: list[int], slots: int, use_gpu: bool, trt_cache_root: str
) -> tuple:
    """Cache key for the segmentation scheduler + model pool.

    The scheduler axes (devices, slots, GPU on/off) plus every param baked into the
    pooled models, so a run whose models, precision or compilation differ never reuses
    another's pool. That is what ``preload_segmentation_models`` reads directly
    (``seg_run_nuclei``, ``seg_run_cyto``, ``seg_model_nuc``, ``seg_model_cyto``) AND
    what it passes on to ``_maybe_compile_model`` (``seg_use_bfloat16``,
    ``seg_use_tensorrt``, ``seg_tensorrt_exact``, ``seg_batch_size``) — a TensorRT engine is built into the
    pooled instance, not chosen per call.

    ``trt_cache_root`` is where that build saves a built-in model's engine: the output
    directory's ``.trt_cache`` unless ``$BFS2_TRT_CACHE_DIR`` is set. With TensorRT on,
    reusing a pool across roots would leave the second root without a saved engine, so
    its next cold start rebuilds it. Without TensorRT nothing is saved and it is ignored.
    """
    use_tensorrt = str(params.get("seg_use_tensorrt", "True")).lower()
    return (
        tuple(devices),
        int(slots),
        bool(use_gpu),
        str(params.get("seg_run_nuclei", "True")).lower(),
        str(params.get("seg_run_cyto", "False")).lower(),
        str(params.get("seg_model_nuc", "")).strip(),
        str(params.get("seg_model_cyto", "")).strip(),
        str(params.get("seg_use_bfloat16", "False")).lower(),
        use_tensorrt,
        str(params.get("seg_tensorrt_exact", "False")).lower(),
        str(params.get("seg_batch_size", "64")).strip(),
        trt_cache_root if use_tensorrt == "true" else "",
    )


def _release_segmentation_runtime() -> None:
    """Drop the cached Cellpose pools and return their VRAM to the driver.

    The cache is a module-level strong reference, so without this the model weights stay
    resident for the process lifetime and the postprocess stage's
    ``free_all_blocks()`` / ``empty_cache()`` (omezarr_converter) cannot reclaim them —
    nvcomp/CuPy then compress with less VRAM than before the cache existed. Same rule as
    CLAUDE.md's "free full-volume GPU temporaries BEFORE free_all_blocks()": a
    still-referenced allocation is "in use" and can't be returned.
    """
    if not _SEG_RUNTIME_CACHE:
        return
    _SEG_RUNTIME_CACHE.clear()
    try:  # pragma: no cover - requires a CUDA build
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001 - best-effort reclaim
        pass


# Stages whose per-file work is I/O- and subprocess-bound, so running several
# files at once is cheap. Everything else keeps its own concurrency control.
#
# `parallel_scenes` is a PREPROCESSING knob. Applying it to every stage sized
# GPU-model-bound work from an I/O knob: segmentation holds a ~1.2 GB Cellpose
# model plus multi-GB 3D flow tensors per worker, so eight concurrent files
# pinned two 48 GB GPUs at 47 GiB and lost 13 of 25 files to CUDA OOM.
# Segmentation has its own performance controls (seg_batch_workers,
# seg_gpu_slots_per_device); they, not this slider, size it.
_FILE_PARALLEL_STAGES = frozenset({"preprocess"})


def _batch_parallel_scenes(params: dict | None, stage: str) -> int:
    """Worker width for the headless batch loop, for one stage.

    Returns 1 for any stage outside :data:`_FILE_PARALLEL_STAGES`, preserving
    that stage's existing serial-per-file behaviour and its own tuning knobs.

    CSV params are strings, so ``get_param`` performs the documented coercion
    rather than ``int(params.get(...))`` tripping over an empty value.
    """
    from .config.params_io import get_param

    if not params or stage not in _FILE_PARALLEL_STAGES:
        return 1
    try:
        return max(1, int(get_param(params, "parallel_scenes", 1) or 1))
    except (TypeError, ValueError):
        return 1


def _segmentation_batch_workers(seg_batch_workers: int, n_gpus: int, use_gpu: bool) -> int:
    """Worker count for segmentation, auto-scaled to the GPU count at the default.

    Mirrors the GUI (``pages/segment.py``): left at the default 1 on a multi-GPU box, a
    single worker leaves every other GPU idle.

    Deliberately NOT driven by the preprocessing ``parallel_scenes`` slider. Segmentation
    has its own performance controls, and its workers are GPU-model-bound (~11 GB each for
    a 3D Cellpose volume) rather than I/O-bound, so sizing them from a preprocessing knob
    saturated two 48 GB GPUs and lost 13 of 25 files to OOM.
    """
    if seg_batch_workers == 1 and use_gpu and n_gpus > 1:
        return n_gpus
    return max(1, seg_batch_workers)


def _segmentation_worker_count(batch_workers: int, slots_per_device: int, n_gpus: int, use_gpu: bool) -> int:
    """Thread count for the segmentation executor, capped to the total GPU slots.

    Each worker must borrow a model from the pool, so workers beyond the pool size just
    block in ``_borrow_model_from_pool`` — which POLLS every 30 s, so a thread that
    misses the queue idles well past the model becoming free. Headless previously used a
    flat ``3 * n_gpus`` and ignored ``seg_batch_workers`` altogether.
    """
    total_gpu_slots = slots_per_device * n_gpus if use_gpu else 1
    return max(1, min(batch_workers, total_gpu_slots))


#: Which ``Stage`` values in ``DEFAULT_PARAMS`` feed each pipeline stage. The CSV's
#: vocabulary is finer than ``PIPELINE_STAGES`` (denoise and preprocessing both feed
#: preprocess), so map explicitly rather than assume the names line up.
_STAGE_PARAM_GROUPS: dict[str, frozenset[str]] = {
    "preprocess": frozenset({"preprocessing", "denoise"}),
    "segment": frozenset({"segment"}),
    "features": frozenset({"features"}),
    "classify": frozenset({"classification"}),
    "profiling": frozenset({"profiling"}),
    "track": frozenset({"track"}),
    "plugins": frozenset({"plugins"}),
    "postprocess": frozenset({"postprocess"}),
}

#: Params that identify the inputs rather than one stage's behaviour, so a change to
#: them invalidates every stage. ``visualization``/``debug``/``analytics`` are absent
#: on purpose: they cannot change what a stage writes.
_SHARED_PARAM_STAGES = frozenset({"io", "load_data", "metadata", "general", "state", "pipeline"})


@lru_cache(maxsize=1)
def _param_stage_index() -> dict[str, str]:
    """``{parameter_name: declared Stage}`` from the packaged parameter registry."""
    from .config._default_params import DEFAULT_PARAMS

    return {str(row["Parameter"]): str(row.get("Stage", "")) for row in DEFAULT_PARAMS if row.get("Parameter")}


def _stage_scoped_params(params: dict, stage: str) -> dict[str, str]:
    """The entries of ``params`` that ``stage``'s checkpoint depends on."""
    index = _param_stage_index()
    own = _STAGE_PARAM_GROUPS.get(stage, frozenset())
    relevant: dict[str, str] = {}
    for key, value in params.items():
        name = str(key)
        declared = index.get(name)
        if declared is None:
            # Unregistered: dynamic plugin_<id>_<key> rows belong to plugins, anything
            # else is of unknown provenance and is treated as shared (conservative).
            declared = "plugins" if name.startswith("plugin_") else "io"
        if declared in own or declared in _SHARED_PARAM_STAGES:
            relevant[name] = str(value)
    return relevant


def _params_config_hash(params: dict, stage: str) -> str:
    """Hash the params ``stage`` reads, so edited parameters invalidate its checkpoint.

    Without this a stage that once completed is skipped on every re-run no matter what
    the CSV now says, and the only recovery is deleting ``.checkpoints/`` by hand.

    Scoped per stage: hashing the whole dict would make an edit to one stage's
    parameter re-run every OTHER stage too, so tweaking a tracking value would discard
    finished preprocessing and segmentation on a resume.
    """
    from .io.manifest import hash_dict

    return hash_dict(_stage_scoped_params(params, stage))


def _project_config_hash(params: dict, file_infos: list[dict], stage: str) -> str:
    """Config hash for a project-scoped stage: the global params plus each row's selection.

    The per-file stages hash each row's own params (global + per-row columns), so a
    row's ``tp_start``/``tp_end``, ``channels``, ``crop_*`` and ``br_path`` are in their
    keys. A project-scoped stage runs once with the GLOBAL params, but what it measures
    or tracks is whatever those per-file stages produced for each row, so the row
    selection belongs in its key too. Hashing only the global params meant that widening
    a file list's row from T1-T30 to T1-T300 (same file, scene and list path, as when a
    recipe's one-scene test list is widened for the full run) re-ran preprocess and
    segment on all 300 timepoints while features and track reported "SKIPPED
    (checkpointed)" and kept the 30-frame results: their stems and global params had
    not changed. Two differently named lists escaped it only because ``batch()`` puts the
    list's path in ``file_list_csv``, which every stage hashes.

    Each row's overrides are scoped by ``_stage_scoped_params``, the rule the per-file
    stages use, so a per-row value counts for a stage exactly when the same value in the
    CSV would. The scene is not repeated here: it is already in each row's stem. A file
    list whose rows override nothing keeps the hash it had before this was added, so
    upgrading does not re-run finished stages.
    """
    import json

    from .io.manifest import hash_dict

    base = _params_config_hash(params, stage)
    rows = sorted(
        json.dumps([str(info.get("checkpoint_stem", "")), scoped], sort_keys=True)
        for info in file_infos
        if (scoped := _stage_scoped_params(info.get("row_overrides", {}), stage))
    )
    return hash_dict({"params": base, "rows": rows}) if rows else base


def _project_checkpoint_stem(file_infos: list[dict]) -> str:
    """Checkpoint key for a project-scoped stage, qualified by the files it covered.

    These stages have no per-file identity, but a bare per-stage marker would make an
    incremental rerun — same output dir, more positions appended to the file list —
    report "SKIPPED (checkpointed)" and silently leave the new positions unprocessed.
    Hashing the covered stems invalidates the marker whenever the run's scope changes.
    """
    import hashlib

    stems = sorted(str(info.get("checkpoint_stem", "")) for info in file_infos)
    digest = hashlib.sha256("\n".join(stems).encode("utf-8")).hexdigest()[:12]
    return f"{PROJECT_CHECKPOINT_STEM}_{digest}"


def _batch_checkpoint_stem(file_stem: str, scene: str | None) -> str:
    """Checkpoint key for one file-list row, qualified by scene when there is one.

    ``_scene_file_stem`` deliberately omits the ``_S{n}`` suffix because it names the
    *scene folder's* prefix. Real file lists carry one row per scene with a shared
    ``path`` (plus ``scene_index``), so keying checkpoints on the bare stem makes every
    scene of a multi-scene ND2 collide: row 0 writes the marker and rows 1..N are then
    skipped for every stage. Qualify with the scene so the key matches the
    ``{stem}_S{n}`` convention used for the on-disk folders.
    """
    if scene is None or not str(scene).strip():
        return file_stem
    return f"{file_stem}_S{str(scene).strip()}"


def _batch_selected_scene_keys(file_infos: list[dict]) -> list[str] | None:
    """Scene-folder keys (``{stem}_S{n}``) for the rows this batch run will process.

    The project-scoped stages see every scene present under ``segmented/``, so they
    need the same file-list scene filter the GUI passes. ``file_infos`` is the
    authoritative post-filter list: it already reflects the ``selected`` column and
    ``--shard-index``/``--num-shards``, and its stem/scene values come from the same
    namers that produced the on-disk folders.

    Derived here rather than via ``get_selected_scene_keys`` because that helper
    requires a column literally named ``path``, while ``batch()`` also accepts
    ``scene_path``/``file_path``/``input_path`` — it would silently return ``None`` on
    most real file lists.

    Returns ``None`` (no filter, process every scene) when any row lacks a resolvable
    integer scene, matching ``get_selected_scene_keys``' contract. An empty
    ``file_infos`` yields ``None`` for the same reason; ``batch()`` already errors out
    before that point when the filters leave no rows.
    """
    keys: list[str] = []
    for info in file_infos:
        scene = info.get("params", {}).get("scene")
        if scene is None or not str(scene).strip():
            return None
        try:
            scene_index = int(float(str(scene).strip()))
        except (TypeError, ValueError):
            return None
        keys.append(f"{info['stem']}_S{scene_index}")
    return sorted(set(keys)) or None


def _batch_scene_selection(row) -> str | None:
    """Resolve the per-row ``scene`` selection for ``bfs batch`` from a file-list row.

    Batch scene selection reads the ``scene`` param, but GUI-generated file lists
    carry a per-scene ``scene_index`` column (one row per scene) and no ``scene``
    column. Prefer an explicit ``scene`` column, otherwise derive it from
    ``scene_index`` (formatting an integer-valued float like ``0.0`` as ``"0"``),
    so a one-scene GUI file list limits batch to that scene instead of extracting
    every scene in a multi-scene file. Returns ``None`` when neither is present.
    """
    import pandas as pd

    for col in ("scene", "scene_index"):
        if col in row.index and bool(pd.notna(row.get(col))):
            value = row[col]
            if isinstance(value, float) and value.is_integer():
                return str(int(value))
            return str(value)
    return None


def _per_row_const_ch_columns(columns) -> list[str]:
    """File-list columns carrying a PER-ROW denoise recast: ``const_ch{ch}_out_min/out_max/raw_max``
    (written by ``optimize-contrast --scope position``). ``bfs batch`` forwards these through its
    per-row override path so each position denoises with its own recast — including on the parallel
    denoiser, which reads ``const_ch`` straight from ``params``. Excludes unrelated ``const_ch*`` keys.
    """
    return [c for c in columns if re.fullmatch(r"const_ch\d+_(out_min|out_max|raw_max)", str(c))]


def _write_processed_filelist(
    output_dir: str | Path,
    dataset_path: Path,
    dataset_df: Any,
    path_column: str,
) -> Path | None:
    """Write the processed file list (with detected crop dims) to the project root.

    The single source of truth for the FL-processing record: the rows actually processed
    (after ``selected`` filtering / sharding), with each position's auto-detected crop box
    merged in from ``configs/detected_crops.csv``. The input file list leaves ``crop_*``
    blank (batch auto-computes per position), so this captures the box actually used next to
    ``configs/processing_parameters.csv``. Best-effort — never fails the batch run.
    """
    import csv as _csv

    import pandas as pd

    try:
        root = Path(output_dir)
        df = dataset_df.copy()

        crop_keys = ("crop_z_min", "crop_z_max", "crop_y_min", "crop_y_max", "crop_x_min", "crop_x_max")
        crops_csv = root / "configs" / "detected_crops.csv"
        detected: dict[str, dict[str, str]] = {}
        if crops_csv.exists():
            with open(crops_csv, newline="") as fh:
                for rec in _csv.DictReader(fh):
                    stem = rec.get("file_stem")
                    if stem:
                        detected[stem] = rec

        if detected:
            for key in crop_keys:
                # Coerce to object dtype: the input list ships crop_* as all-NaN float64,
                # and assigning a detected string ("3") into a float64 column raises.
                df[key] = df[key].astype("object") if key in df.columns else pd.NA
            for idx, row in df.iterrows():
                rec = detected.get(_scene_file_stem(str(row[path_column])))
                if not rec:
                    continue
                for key in crop_keys:
                    # Only fill blanks — an explicit per-row crop in the input list wins.
                    if pd.isna(df.at[idx, key]) or str(df.at[idx, key]).strip() == "":
                        df.at[idx, key] = rec.get(key)

        out_path = root / f"{dataset_path.stem}.processed.csv"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, index=False)
        return out_path
    except Exception as exc:  # noqa: BLE001 — provenance record is best-effort
        print(f"  Note: could not write processed file list: {exc}")
        return None


def _write_crops_to_source_filelist(output_dir: str | Path, path_column: str) -> Path | None:
    """Merge the per-position APPLIED crop box (``configs/detected_crops.csv``) back into the
    SOURCE ``paths_csv/file_list.csv``, filling only blank ``crop_*`` cells.

    Freezes the auto-detected box into the file list the GUI/pipeline reloads, so a rerun reuses
    the exact same crop (the apply path already PREFERS saved per-scene coords over recomputing).
    Without this the source list stays blank and every run re-detects — which lets the Z-extent
    drift run-to-run. Edits at the CSV-cell level (only the six crop columns) to preserve every
    other field verbatim, LF line endings, and only fills blanks (an explicit crop wins).
    Best-effort — never fails the batch run. Returns the source path if any cell was filled.
    """
    import csv as _csv

    try:
        d = Path(output_dir)
        project = d.parent if d.name == "preprocessed" else d
        src = project / "paths_csv" / "file_list.csv"
        crops_csv = project / "configs" / "detected_crops.csv"
        if not src.exists() or not crops_csv.exists():
            return None

        crop_keys = ("crop_z_min", "crop_z_max", "crop_y_min", "crop_y_max", "crop_x_min", "crop_x_max")
        detected: dict[str, dict[str, str]] = {}
        with open(crops_csv, newline="") as fh:
            for rec in _csv.DictReader(fh):
                stem = rec.get("file_stem")
                if stem:
                    detected[stem] = rec  # last row per stem wins (latest run)
        if not detected:
            return None

        with open(src, newline="") as fh:
            rows = list(_csv.reader(fh))
        if not rows:
            return None
        hdr = rows[0]
        pcol = hdr.index(path_column) if path_column in hdr else (hdr.index("path") if "path" in hdr else None)
        if pcol is None:
            return None
        for k in crop_keys:  # ensure the crop columns exist
            if k not in hdr:
                hdr.append(k)
                for r in rows[1:]:
                    r.append("")
        cidx = {k: hdr.index(k) for k in crop_keys}

        filled = 0
        for r in rows[1:]:
            if pcol >= len(r):
                continue
            rec = detected.get(_scene_file_stem(r[pcol]))
            if not rec:
                continue
            for k, ci in cidx.items():
                if not str(r[ci]).strip() and rec.get(k) not in (None, ""):
                    r[ci] = str(rec[k])
                    filled += 1
        if not filled:
            return None
        with open(src, "w", newline="") as fh:
            _csv.writer(fh, lineterminator="\n").writerows(rows)
        return src
    except Exception as exc:  # noqa: BLE001 — freezing the crop box is best-effort
        print(f"  Note: could not write crops to source file list: {exc}")
        return None


def _resolve_tracking_masks_dir(
    project_root: Path,
    params: dict[str, Any],
    masks_path_from_run: str | Path | None = None,
) -> Path:
    """Resolve the tracking masks directory using the same preference order as the GUI."""
    if masks_path_from_run:
        return Path(masks_path_from_run)

    def _resolve_saved_folder(raw_value: Any) -> Path | None:
        value = str(raw_value or "").strip()
        if not value:
            return None
        normalized = value.replace("\\", "/")
        if normalized in {"segmented/LabelFree", "segmented/nuclei", "segmented/cell"}:
            return None
        if _looks_like_absolute_path(value):
            return Path(value)
        if normalized.startswith("segmented/"):
            rel = normalized[len("segmented/") :]
            return project_root / "segmented" / Path(rel)
        return project_root / "segmented" / Path(value)

    for key in ("track_masks_folder", "seg_output_folder", "track_input_source"):
        resolved = _resolve_saved_folder(params.get(key))
        if resolved is not None:
            return resolved

    # Auto-discover the segmentation variant, the same fallback feature extraction uses.
    # Without it, `bfs batch --stages track` on a project whose CSV never recorded a
    # segmentation folder resolves to a bare `masks/` that no stage writes, and fails.
    seg_dir = project_root / "segmented"
    if seg_dir.is_dir():
        for subdir in sorted(seg_dir.iterdir()):
            if subdir.is_dir() and any(subdir.rglob("*_cp_masks*.tif")):
                return subdir

    return project_root / "masks"


def _resolve_predictions_path(
    project_root: Path,
    params: dict[str, Any],
    predictions_artifact: Path | None = None,
) -> str | None:
    """Auto-discover classification predictions CSV for phenotype splitting.

    Priority order:
    1. Explicit ``phenotype_split_predictions`` param (resolved against project_root if relative)
    2. predictions_artifact: path returned by the classify stage for *this* file (batch-safe)
    3. Auto-detect newest predictions*.csv in <project_root>/classification/ (single-file fallback only)
    """
    # Explicit param takes precedence; resolve against project_root when relative
    explicit = str(params.get("phenotype_split_predictions", "") or "").strip()
    if explicit:
        p = Path(explicit)
        if not p.is_absolute():
            p = project_root / p
        if p.exists():
            return str(p)

    # Artifact produced by the classify stage for this specific file (batch-safe)
    if predictions_artifact is not None and predictions_artifact.exists():
        return str(predictions_artifact)

    # Auto-detect from classify stage output – only safe for single-file runs
    cls_dir = project_root / "classification"
    if cls_dir.exists():
        candidates = sorted(cls_dir.glob("predictions*.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
        if candidates:
            return str(candidates[0])
    return None


def _resolve_tracking_output_dir(project_root: Path, masks_dir: Path) -> Path:
    """Resolve the tracking output directory using the same layout as the GUI."""
    from .utils.folder_naming import get_track_folder_name

    try:
        rel_parts = masks_dir.relative_to(project_root).parts
    except ValueError:
        rel_parts = ()

    seg_folder_name = masks_dir.name
    if len(rel_parts) >= 2 and rel_parts[0] == "segmented":
        seg_folder_name = rel_parts[1]
    elif masks_dir.parent.name == "segmented":
        seg_folder_name = masks_dir.name
    elif masks_dir.parent.parent.name == "segmented":
        seg_folder_name = masks_dir.parent.name

    return project_root / "tracked" / get_track_folder_name(seg_folder_name)


def _find_existing_features_output(
    project_root: Path,
    input_source: str,
    output_format: str,
) -> Path | None:
    """Find an existing feature output matching the configured source and format."""
    features_dir = project_root / "features"
    if not features_dir.exists():
        return None

    source_name = Path(str(input_source or "")).name
    prefix = f"{source_name}_features" if source_name else "features"
    ext_candidates = {
        "parquet": ["parquet"],
        "csv": ["csv"],
        "hdf5": ["h5", "hdf5"],
    }.get(str(output_format).lower(), [str(output_format).lower()])

    for ext in ext_candidates:
        matches = sorted(features_dir.glob(f"{prefix}*.{ext}"))
        if matches:
            return matches[-1]
    return None


def _segmentation_variant_dir(project_root: Path, masks_dir: Path) -> Path:
    """Return the segmentation VARIANT dir (``{project}/segmented/{seg_folder}``).

    The segment stage hands downstream stages a PER-SCENE dir
    (``{project}/segmented/{seg_folder}/{STEM_S0}``) because tracking runs per scene.
    Project-scoped consumers need the variant dir instead: feature extraction's
    ``_detect_scenes`` intersects SUBDIRECTORY names under masks_dir and raw_dir, so a
    flat per-scene masks dir against a nested ``preprocessed/{variant}`` raw dir yields
    zero scenes and features silently measures nothing; tracking handed a scene dir
    would track that one position only.

    Returns ``masks_dir`` unchanged when it isn't under ``segmented/`` (tracked masks,
    absolute user paths).
    """
    try:
        variant = masks_dir.resolve().relative_to((project_root / "segmented").resolve()).parts[0]
    except (ValueError, IndexError, OSError):
        return masks_dir
    return project_root / "segmented" / variant


def _feature_compartments(
    project_root: Path,
    masks_dir: Path,
    mask_sets: list[tuple[str, str, str]],
) -> list[dict[str, str]] | None:
    """Build the ``compartments`` list for a FeatureRequest from configured mask sets.

    Mirrors the GUI's ``run_features_action``: every selected mask set is measured, not
    just the primary one. ``None`` (no mask sets configured) lets the adapter apply its
    nuclei-only default, ``params_adapter.default_feature_compartments``.

    The FIRST entry must be the project-relative form of ``masks_dir``:
    ``batch_processor._resolve_comp_masks_dir_for`` infers the project root by walking
    ``masks_dir`` up ``len(Path(compartments[0]["dir"]).parts)`` levels, so a primary
    entry that disagrees with the dir actually passed resolves every secondary
    compartment to a nonexistent path.

    ``masks_dir`` is chosen upstream (usually the segmentation artifact) and need not be
    ``mask_sets[0]``, so the primary's pattern/label are taken from whichever configured
    set POINTS AT it, falling back to ``mask_sets[0]`` when none does. Always reusing
    ``mask_sets[0]``'s would mislabel the primary and drop the set it actually named —
    e.g. a nuclei-only segment run against ``[cell, nuclei]`` measured nuclei twice, one
    of them labelled "cell".
    """
    if not mask_sets:
        return None
    try:
        primary_rel = masks_dir.resolve().relative_to(project_root.resolve()).as_posix()
    except (ValueError, OSError):
        primary_rel = masks_dir.name

    def _same_dir(dir_name: str) -> bool:
        return str(dir_name).replace("\\", "/").strip("/") == primary_rel

    # No configured set names masks_dir (a stale CSV dir, or an auto-discovered hint):
    # fall back to the CSV's own primary, whose pattern/label still describe the masks
    # being measured. Only its dir is replaced — re-adding it as a secondary would
    # measure a path that is not where the masks actually are.
    primary_idx = next((i for i, (d, _p, _l) in enumerate(mask_sets) if _same_dir(d)), 0)
    _d, primary_pattern, primary_label = mask_sets[primary_idx]
    remainder = [ms for i, ms in enumerate(mask_sets) if i != primary_idx]

    compartments = [{"dir": primary_rel, "pattern": primary_pattern, "label": primary_label or "nuclei"}]
    compartments += [{"dir": d, "pattern": p, "label": label or "nuclei"} for d, p, label in remainder]
    return compartments


def _resolve_features_raw_dir(
    output_path: Path,
    feat_input_source: str,
    masks_dir: Path | None = None,
    crop_enabled: bool | None = None,
) -> Path:
    """Resolve the preprocessed input dir for feature extraction.

    Feature extraction measures raw intensities under the *same* preprocessing
    variant that was segmented — otherwise the raw images and masks don't align and
    features finds 0 objects. So when ``masks_dir`` is known, prefer the preprocessed
    dir matching its variant (segmentation dir names carry a ``_3d_flows`` /
    ``_2d_stitched`` / ``_masks`` seg suffix; strip it to recover the preprocessing variant, e.g.
    ``…_Denoised_Crop``).

    Otherwise fall back to ``feat_input_source`` — which may be a ``|``-separated
    candidate list (the GUI format), and the actual dirs carry a ``_Crop`` suffix
    when 3D cropping is enabled. ``crop_enabled`` makes the suffix choice
    deterministic: ``True`` prefers ``…_Crop``, ``False`` prefers the plain dir
    (so a reused output dir can't route a non-cropped run to stale ``_Crop`` data),
    and ``None`` keeps the legacy "whichever exists, crop first" behavior. Falls
    back to the first candidate so a not-found error still names a real directory.
    """
    if masks_dir is not None:
        # masks_dir may be the seg variant dir OR a per-scene subdir under it
        # (segmentation passes the scene dir; the features-only fallback passes the
        # variant dir). Take the variant = first path component under segmented/.
        variant = _segmentation_variant_dir(output_path, masks_dir).name
        # get_seg_folder_name appends the method: "_3d_flows" or "_2d_stitched".
        variant = re.sub(r"_(3d|2d)_flows$|_2d_stitched$|_flows$|_masks$", "", variant)
        matched = output_path / "preprocessed" / variant
        if matched.is_dir():
            return matched

    candidates = [c.strip() for c in str(feat_input_source).split("|") if c.strip()] or [str(feat_input_source)]
    for cand in candidates:
        # Order the suffixes by the run's crop config so we don't silently reuse a
        # stale *_Crop dir for a non-cropped run (or vice versa).
        if crop_enabled is False:
            names = (cand, f"{cand}_Crop")
        else:
            names = (f"{cand}_Crop", cand)
        for name in names:
            if (output_path / name).is_dir():
                return output_path / name
    return output_path / candidates[0]


def _extract_plugin_params(
    plugin: BFS2Plugin,
    params: dict,
    project_root: Path | None = None,
) -> dict[str, Any]:
    """Convert CSV string values to correct Python types using widget definitions.

    Reads ``plugin_<id>_<key>`` entries from the params dict and converts them
    to the types the GUI hands the plugin, implied by each widget's type and
    the declared default's type.
    Falls back to widget defaults for missing keys. ``project_root`` is passed to
    ``get_widgets_for_render`` so context-aware defaults (e.g. voxel spacing
    seeded from the CSV, auto-detected tracking JSON) match the GUI exactly.
    """

    widget_params: dict[str, Any] = {}
    for widget in plugin.get_widgets_for_render(project_root):
        csv_key = plugin.csv_key(widget.key)
        raw = str(params.get(csv_key, "")).strip() if csv_key in params else ""

        if not raw:
            widget_params[widget.key] = widget.default
            continue

        if widget.widget_type == "checkbox":
            widget_params[widget.key] = raw.lower() in ("true", "1", "yes")
        elif widget.widget_type == "multiselect":
            # GUI hands the plugin a list; the CSV stores it comma-joined.
            widget_params[widget.key] = [v.strip() for v in raw.split(",") if v.strip()]
        elif widget.widget_type == "range_slider":
            # GUI hands the plugin an int (lo, hi) tuple; the CSV stores "lo,hi".
            bounds: list[int] = []
            for piece in raw.split(","):
                try:
                    bounds.append(int(float(piece)))
                except ValueError:
                    continue
            widget_params[widget.key] = tuple(bounds[:2]) if len(bounds) >= 2 else widget.default
        elif widget.widget_type in ("number_input", "slider"):
            # Same int-vs-float rule as the GUI's _coerce_numeric_widget_args
            # (ui/streamlit_app/pages/plugins.py): a float anywhere among
            # default/min/max/step makes the widget float. Keying on `step` alone
            # truncated 1.0-step micron params (47.35 -> 47); keying on `default`
            # alone diverged from the GUI for an int default with a float step.
            is_float = any(
                isinstance(v, float) for v in (widget.default, widget.min_value, widget.max_value, widget.step)
            )
            try:
                val = float(raw)
            except ValueError:
                widget_params[widget.key] = widget.default
            else:
                widget_params[widget.key] = val if is_float else int(val)
        else:
            # selectbox, text_input, file_path, gpu_multiselect (GUI stores a
            # comma-joined device-id string too)
            widget_params[widget.key] = raw

    return widget_params


def _collect_input_images_headless(project_root: Path) -> dict[str, Path]:
    """Collect available pipeline output directories, mirroring the GUI logic."""
    images: dict[str, Path] = {}

    known_dirs = {
        "raw": project_root / "raw",
        "preprocessed": project_root / "preprocessed",
        "segmented": project_root / "segmented",
        "tracked": project_root / "tracked",
        "features": project_root / "FEATURES",
    }
    for name, path in known_dirs.items():
        if path.exists():
            images[name] = path

    skip_dirs = {
        "configs",
        "plugins",
        "manifest_logs",
        "ZarrOut",
        "logs",
        "plugin_output",
        ".git",
        "__pycache__",
    }
    if project_root.is_dir():
        for subdir in project_root.iterdir():
            if subdir.is_dir() and subdir.name not in skip_dirs and subdir.name not in images:
                images[subdir.name] = subdir

    return images


def _merge_fragments_worker(
    in_path_str: str,
    out_path_str: str,
    params: dict,
    audit_csv: bool,
    gpu_device_id: int | None,
    output_dtype: str = "",
    compression: str = "",
    compression_level: int = 3,
) -> tuple[str, dict, float, int | None, str | None]:
    """Module-level worker for parallel merge-fragments execution.

    Lives at module scope so ``ProcessPoolExecutor`` can pickle it. When
    ``gpu_device_id`` is non-None and ``params['use_gpu']`` is True, the
    CuPy work is scoped to that device via ``cp.cuda.Device(N)`` so each
    process pins itself to its assigned GPU regardless of the default
    device order. ``output_dtype`` is a numpy dtype string ("uint16",
    "uint32", ...); empty preserves the input dtype (merging only ever
    reduces the label count, so an in-range input dtype always survives).
    ``compression`` is a tifffile codec name ("zstd", "zlib", "lzw") or
    empty for uncompressed; ``compression_level`` only applies to codecs
    that accept a level (zstd, zlib). Returns ``(in_path_str, audit_dict,
    elapsed_seconds, gpu_device_id, error_or_none)``.
    """
    import csv

    import numpy as np
    import tifffile

    from bfs2.segmentation.fragment_merge import merge_oversegmented_nuclei

    in_p = Path(in_path_str)
    out_p = Path(out_path_str)
    t0 = time.perf_counter()
    try:
        masks = tifffile.imread(str(in_p))
    except Exception as exc:
        return in_path_str, {}, 0.0, gpu_device_id, f"read failed: {exc}"

    try:
        if params.get("use_gpu") and gpu_device_id is not None:
            import cupy as cp

            with cp.cuda.Device(gpu_device_id):
                merged, audit = merge_oversegmented_nuclei(masks, **params)
        else:
            merged, audit = merge_oversegmented_nuclei(masks, **params)
    except Exception as exc:
        return in_path_str, {}, 0.0, gpu_device_id, f"merge failed: {exc}"

    try:
        out_arr = merged if not output_dtype else merged.astype(np.dtype(output_dtype))
        write_kwargs: dict[str, Any] = {}
        if compression:
            write_kwargs["compression"] = compression
            if compression in ("zstd", "zlib", "deflate"):
                write_kwargs["compressionargs"] = {"level": compression_level}
        tifffile.imwrite(str(out_p), out_arr, **write_kwargs)
    except Exception as exc:
        return in_path_str, {}, 0.0, gpu_device_id, f"write failed: {exc}"
    if audit_csv and audit.pairs:
        audit_p = out_p.with_name(f"{out_p.stem}_audit.csv")
        with audit_p.open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(audit.pairs[0].keys()))
            writer.writeheader()
            writer.writerows(audit.pairs)
    return in_path_str, audit.as_dict(), time.perf_counter() - t0, gpu_device_id, None


class BFS2CLI:
    """
    BFS2 Analysis Pipeline CLI.

    Run 3D cell segmentation, tracking, and feature extraction from the command line.

    Headless batch example:
        bfs batch F:\\Project\\configs\\processing_parameters.csv F:\\Project\\paths_csv\\file_list.csv --stages preprocess,segment,features,track,postprocess --output-dir F:\\Project --gpu

    For a full description of the batch/headless workflow:
        bfs batch --help

    Beaker (AI2 cluster) commands:
        bfs beaker spec params.csv dataset.csv --gpu-count 8 --num-nodes 4
        bfs beaker submit beaker-spec.yaml
        bfs beaker status 01HXYZ123
    """

    def __init__(self):
        self.beaker = BeakerCommands()
        self.analytics = AnalyticsCommands()
        self.tune = TuneCommands()
        self.recipes = RecipeCommands()
        self.memory = MemoryCommands()
        self.models = ModelCommands()
        from .training.examples import TrainingExampleCommands

        self.examples = TrainingExampleCommands()

    @staticmethod
    def _write_simple_processing_log(
        output_dir: Path,
        stage: str,
        stage_params: dict,
        extra_params: dict | None = None,
    ) -> Path | None:
        """Write a processing log for stages that don't use a Request dataclass."""
        try:
            from datetime import datetime

            timestamp = datetime.now().strftime("%Y%m%dT%H%M%S")
            log_dir = Path(output_dir) / "performance_reports" / "ProcessingLogs"
            log_dir.mkdir(parents=True, exist_ok=True)
            log_path = log_dir / f"{stage}_{timestamp}.log"

            lines: list[str] = []
            sep = "=" * 60
            lines.append(sep)
            lines.append(f"BFS2 Processing Log - {stage.upper()}")
            lines.append(sep)
            lines.append(f"Timestamp: {datetime.now().isoformat()}")
            lines.append("Mode:      CLI (headless)")
            lines.append(f"Stage:     {stage}")
            lines.append("")
            lines.append(f"--- Stage Parameters ({len(stage_params)} params) ---")
            for name, value in sorted(stage_params.items()):
                lines.append(f"{name} = {value}")
            lines.append("")

            if extra_params:
                lines.append(f"--- Extra Parameters from CSV ({len(extra_params)} params) ---")
                for name, value in sorted(extra_params.items()):
                    lines.append(f"{name} = {value}")
                lines.append("")

            log_path.write_text("\n".join(lines), encoding="utf-8")
            print(f"[ProcessingLog] {stage.upper()} | {len(stage_params)} params -> ProcessingLogs/{log_path.name}")
            return log_path
        except Exception as e:
            print(f"[ProcessingLog] Warning: failed to write {stage} log: {e}")
            return None

    @staticmethod
    def _resolve_path(path_str: str, base_dir: Path) -> str:
        """Resolve a path relative to base_dir or CWD if not already absolute."""
        p = Path(path_str)
        if p.is_absolute() and p.exists():
            return path_str
        # Try relative to project output dir first
        resolved = base_dir / p
        if resolved.exists():
            return str(resolved)
        # Try relative to CWD (repo root where models/ typically lives)
        cwd_resolved = Path.cwd() / p
        if cwd_resolved.exists():
            return str(cwd_resolved)
        # Try relative to this file's package root (bfs2 repo)
        pkg_root = Path(__file__).resolve().parent.parent
        pkg_resolved = pkg_root / p
        if pkg_resolved.exists():
            return str(pkg_resolved)
        return path_str

    @staticmethod
    def _parse_scene_indices(scene_value: str | None) -> list[int] | None:
        """Parse a scene selector like '0', '0,1', or 'all'."""
        if scene_value is None:
            return None
        raw = str(scene_value).strip()
        if not raw or raw.lower() == "all":
            return None
        try:
            return [int(part.strip()) for part in raw.split(",") if part.strip()]
        except ValueError:
            return None

    @classmethod
    def _resolve_batch_scene_inputs(
        cls,
        scene_parent: Path,
        file_stem: str,
        scene_value: str | None,
    ) -> list[Path]:
        """Resolve scene directories for one source file inside a shared preprocessed folder."""
        if not scene_parent.exists():
            return []

        candidate_dirs = sorted(d for d in scene_parent.iterdir() if d.is_dir() and d.name.startswith(f"{file_stem}_S"))

        # Flat layout: some preprocessing chains (notably the TIFF-folder + crop
        # path) write straight into the stage folder with the scene folded into
        # the filename, and the denoise stage renames the stem to its INPUT
        # folder, so neither `{file_stem}_S*` subdirectories nor the original
        # stem survive. Treat the folder itself as the one scene when it holds
        # TIFFs directly -- otherwise the caller sees zero scenes and aborts with
        # "Could not resolve segmentation input source" on data that is present.
        requested_scene_indices = cls._parse_scene_indices(scene_value)
        if not candidate_dirs and any(
            f.is_file() and f.suffix.lower() in (".tif", ".tiff") for f in scene_parent.iterdir()
        ):
            from bfs2.utils.folder_naming import scenes_in_filenames

            # Segmentation reads the whole folder, so a folder mixing scenes would be
            # segmented as one, and a `scene` selector could not narrow it.
            scenes = scenes_in_filenames(scene_parent)
            if len(scenes) > 1:
                raise ValueError(
                    f"{scene_parent} holds {len(scenes)} scenes in one flat folder ({', '.join(sorted(scenes))}); "
                    "segmenting it would merge them. Move each scene's TIFFs into its own "
                    f"'<name>_S<n>' subfolder of {scene_parent.name}."
                )
            if requested_scene_indices is not None and scenes:
                (scene,) = scenes
                if not any(scene.endswith(f"_S{idx}") for idx in requested_scene_indices):
                    return []
            return [scene_parent]

        if requested_scene_indices is None:
            return candidate_dirs

        resolved: list[Path] = []
        for scene_idx in requested_scene_indices:
            suffix = f"_S{scene_idx}"
            resolved.extend(d for d in candidate_dirs if d.name.endswith(suffix))
        return resolved

    @classmethod
    def _scene_dirs_named_by_input(
        cls,
        input_path: Path,
        stage_dir: Path,
        scene_value: str | None,
    ) -> list[Path] | None:
        """Scene folders of ``stage_dir`` that an ``--input_path`` pointing INTO it names (#906).

        ``bfs segment --input_path <preprocessed stage folder>`` passes a directory, and
        its name is not a source-file stem, so ``_resolve_batch_scene_inputs`` finds no
        ``{stem}_S*`` subfolder. When the path is the stage folder itself, its scene
        subfolders are the input. When it is one scene folder inside it, that folder is
        the input.

        Returns ``None`` when the path does not name this folder or a scene in it, and the
        source-stem lookup decides. Otherwise the scenes are returned, and ``[]`` means
        nothing matched. Callers must not fall back to the stem lookup on ``[]``, which
        could pick a scene the path did not name. A stage folder with no scene
        subfolders (the flat layout) also returns ``None``, because the stem lookup
        already reads TIFFs held directly in the folder.
        """

        def holds_tiffs(d: Path) -> bool:
            return any(f.is_file() and f.suffix.lower() in (".tif", ".tiff") for f in d.iterdir())

        if not input_path.is_dir() or not stage_dir.is_dir():
            return None
        target, stage = input_path.resolve(), stage_dir.resolve()
        if target.parent == stage:
            return [stage_dir / target.name] if holds_tiffs(target) else []
        if target != stage:
            return None

        scenes = sorted(
            d for d in stage_dir.iterdir() if d.is_dir() and re.search(r"_S\d+$", d.name) and holds_tiffs(d)
        )
        if not scenes:
            return None
        requested = cls._parse_scene_indices(scene_value)
        if requested is not None:
            scenes = [d for d in scenes if any(d.name.endswith(f"_S{idx}") for idx in requested)]
        elif len(scenes) > 1:
            # One run segments one scene folder, so taking the first would silently drop the rest.
            raise ValueError(
                f"{stage_dir} holds {len(scenes)} scene folders ({', '.join(d.name for d in scenes)}). "
                "Pass one of them as --input_path, set 'scene' in the params CSV, or use "
                "`bfs batch --dataset_csv` to segment them all."
            )
        return scenes

    def preprocess(
        self,
        input_path: str,
        output_dir: str = "project",
        channels: str = "",
        denoise: bool = True,
        black_reference: bool = True,
        z_attenuation: bool = True,
        gpu_device: int = 0,
        gpu_devices: str = "",
        gpu_slots_per_device: int = 1,
        gpu_auto_tune: bool = True,
        verbose: bool = False,
    ) -> int:
        """
        Run preprocessing on input file.

        Args:
            input_path: Path to input file (ND2, CZI, TIFF)
            output_dir: Output directory (default: project)
            channels: Comma-separated list of channels to process
            denoise: Enable Cellpose 3 denoising
            black_reference: Enable black reference subtraction
            z_attenuation: Enable z-attenuation correction
            verbose: Show detailed output

        Returns:
            Exit code (0 = success, 1 = failure)
        """
        request = PreprocessRequest(
            input_path=Path(input_path),
            output_dir=Path(output_dir),
            channels=channels.split(",") if channels else [],
            denoise=denoise,
            black_reference=black_reference,
            z_attenuation=z_attenuation,
            gpu_device=gpu_device,
            gpu_devices=_parse_gpu_devices(gpu_devices, fallback=gpu_device),
            gpu_slots_per_device=gpu_slots_per_device,
            gpu_auto_tune=gpu_auto_tune,
        )

        print(f"Preprocessing: {input_path}")
        result = run_preprocessing(request, progress_callback=_progress_callback)
        _print_result(result, verbose)

        return 0 if result.success else 1

    def segment(
        self,
        input_path: str,
        channel: str,
        output_dir: str = "project",
        model: str = "cpsam",
        diameter: float | None = None,
        flow_threshold: float = 0.0,
        cellprob_threshold: float = 0.0,
        min_size: int = 100,
        gpu: bool = True,
        gpu_device: int = 0,
        gpu_devices: str = "",
        gpu_slots_per_device: int = 1,
        gpu_auto_tune: bool = True,
        use_3d: bool = True,
        verbose: bool = False,
    ) -> int:
        """
        Run segmentation on input file.

        Args:
            input_path: Path to input file or preprocessed directory
            channel: Channel name for segmentation
            output_dir: Output directory (default: project)
            model: Cellpose model type (for example `cpsam` or a custom model path)
            diameter: Expected nucleus diameter (None = auto)
            flow_threshold: Flow error threshold (0-1)
            cellprob_threshold: Cell probability threshold (-6 to 6)
            min_size: Minimum object size in voxels
            gpu: Use GPU acceleration
            use_3d: Use 3D segmentation (vs 2D stitched)
            verbose: Show detailed output

        Returns:
            Exit code (0 = success, 1 = failure)
        """
        # Validate required inputs
        if not input_path:
            print("Error: input_path is required")
            sys.exit(1)
        if not channel:
            print("Error: channel is required")
            sys.exit(1)

        request = SegmentationRequest(
            input_path=Path(input_path),
            channel=channel,
            output_dir=Path(output_dir),
            model_type=model,
            diameter=diameter,
            flow_threshold=flow_threshold,
            cellprob_threshold=cellprob_threshold,
            min_size=min_size,
            use_gpu=gpu,
            gpu_device=gpu_device,
            gpu_devices=_parse_gpu_devices(gpu_devices, fallback=gpu_device),
            gpu_slots_per_device=gpu_slots_per_device,
            gpu_auto_tune=gpu_auto_tune,
            # nuclei_method, not seg_method: __post_init__ derives seg_method (and use_3d)
            # from nuclei_method, so a seg_method passed here was overwritten with 2d_stitched.
            nuclei_method="3d_flows" if use_3d else "2d_stitched",
        )

        print(f"Segmenting: {input_path} [{channel}]")
        result = run_segmentation(request, progress_callback=_progress_callback)
        _print_result(result, verbose)

        return 0 if result.success else 1

    def train(
        self,
        dataset_dirs: str,
        output_dir: str = "project",
        masks_dir: str = "",
        compartment: str = "nuclei",
        base_model: str = "cpsam",
        base_models: str = "",
        model_name: str = "bfs_custom_model",
        mask_suffix: str = "_masks.tif",
        image_suffix: str = ".tif",
        nuclei_suffix: str = "_nuclei.tif",
        cell_suffix: str = "_cell.tif",
        anisotropy: float = 1.0,
        planes: str = "YX,YZ,XZ",
        crop_size: int = 0,
        min_objects_per_slice: int = 2,
        max_objects_per_slice: int = 0,
        nimg_per_volume: int = 0,
        total_slices: int = 0,
        frac_xy: float = 0.0,
        frac_yz: float = 0.0,
        frac_xz: float = 0.0,
        frac_class: str = "",
        skip_class: str = "",
        boost_class: str = "",
        classification_csv: str = "",
        class_min_confidence: float = 0.0,
        test_split: float = 0.1,
        eval_mode: str = "slice",
        save_eval_masks: bool = False,
        save_iou_masks: bool = False,
        save_cnr_masks: bool = False,
        eval_batch_size: int = 256,
        eval_resample: bool = False,
        eval_max_slices: int = 2000,
        eval_max_volumes: int = 2,
        voxel_z_um: float = 0.0,
        n_epochs: int = 100,
        save_every: int = 0,
        learning_rate: float = 1e-5,
        weight_decay: float = 0.1,
        batch_size: int = 8,
        recursive: bool = True,
        gpu: bool = True,
        training_gpu_device: int = 0,
        eval_gpu_devices: str = "",
        seed: int = 0,
        dry_run: bool = False,
        verbose: bool = False,
        channel: int = -1,
        num_workers: int = 0,
        reuse_staged: bool = False,
    ) -> int:
        """
        Fine-tune a custom Cellpose model from 3D masks and images.

        Pools (image, mask) pairs across one or more dataset directories, slices the
        3D volumes into 2D crops (YX/YZ/XZ planes), fine-tunes a base Cellpose model,
        and evaluates a held-out split. The saved model can be passed back to
        ``bfs segment`` via ``--model <path>``.

        Args:
            dataset_dirs: Comma-separated directories holding the IMAGE stacks (masks
                co-located unless --masks-dir is given). For the BFS layout pass the
                preprocessed variant dir, e.g. ".../preprocessed/Raw_Crop" or
                ".../preprocessed/BROffsetCorrected_AttenuationCorrected_Denoised_Crop".
            output_dir: Output directory (default: project).
            masks_dir: Separate ground-truth mask tree (BFS layout), e.g.
                ".../segmented/<variant>_3d_flows". Masks are discovered here and each
                image is found in a dataset_dir at the same scene subpath + stem, so the
                same GT masks pair against raw vs preprocessed images. Empty = masks are
                co-located with images in dataset_dirs.
            compartment: "nuclei" (single image) or "cell" (nuclei+cell composited).
            base_model: Base model to fine-tune (e.g. cpsam, cpsam_v2, cpdino,
                cpdino-vitb, or a custom model path).
            base_models: Compare multiple base models on the SAME staged training set
                and identical hyperparameters. Comma-separated names, or "all" for every
                cellpose built-in. Empty (default) = single-model run using --base-model.
                Writes model_sweep_results.csv + loss_curve_comparison.png and logs the
                best base model.
            model_name: Name for the saved fine-tuned model.
            channel: Channel index to train on; keeps only files whose name contains
                the ``_C<n>_`` token (the BFS app writes all channels into one folder).
                -1 (default) = auto-detect from each dataset dir's project
                (nuclei_channel_index, or cyto_channel_index for the cell compartment);
                if no project is found, all files are used.
            mask_suffix: Filename suffix identifying mask files.
            image_suffix: Image suffix for the nuclei compartment.
            nuclei_suffix: Nuclei-channel suffix for the cell compartment.
            cell_suffix: Cell-channel suffix for the cell compartment.
            anisotropy: Z anisotropy (ratio of Z spacing to XY spacing).
            planes: Comma-separated planes to slice (subset of YX,YZ,XZ).
            crop_size: Random crop size in pixels (0 = full plane).
            min_objects_per_slice: Drop slices with fewer object masks than this.
            max_objects_per_slice: Drop slices with more object masks than this
                (0 = no upper bound).
            nimg_per_volume: Max slices kept per source volume/FOV after filtering
                (0 = keep all surviving slices).
            total_slices: Global training-slice budget across all FOVs (0 = keep all).
            frac_xy: Target fraction of selected slices from the YX plane (0 = auto).
            frac_yz: Target fraction from the YZ plane.
            frac_xz: Target fraction from the XZ plane.
            frac_class: Comma-separated "class OP n:fraction" targets, e.g.
                "metaphase>=1:0.3" (>=30% of selected slices contain metaphase).
            skip_class: Comma-separated class rules; drop a slice if any is satisfied,
                e.g. "apoptosis>3,artifact>5". Uses BFS classification predictions.
            boost_class: Comma-separated class rules; slices satisfying any are sampled
                first under nimg_per_volume, e.g. "metaphase>=2".
            classification_csv: Explicit predictions.csv path (else auto-discovered
                from each mask's project at classification/predictions.csv).
            class_min_confidence: Ignore class predictions below this confidence.
            test_split: Fraction of source volumes held out for evaluation.
            eval_mode: "slice" (2D AP, fast), "volume" (3D do_3D AP on held-out
                whole volumes), or "both".
            save_eval_masks: Save predicted 3D instance masks (named with --mask-suffix,
                BFS-compatible) under <output>/eval_masks/ for napari. The intensity
                image is not re-saved. Requires eval_mode "volume" or "both".
            save_iou_masks: Also write per-object IoU-encoded masks under
                <output>/iou_masks/ (each nucleus' voxels = its detection IoU).
            save_cnr_masks: Also write per-object CNR-encoded masks under
                <output>/cnr_masks/ (each nucleus' voxels = its CNR).
            eval_batch_size: Tiles-per-forward for evaluation inference (model.eval).
            eval_resample: Run slice-eval mask dynamics at full resolution (slower,
                exact boundaries). Default False is much faster.
            eval_max_slices: Cap held-out slices used for the 2D slice AP (0 = all).
            eval_max_volumes: Cap held-out volumes run through 3D do_3D eval in
                volume/both mode (0 = all). do_3D per stack is slow.
            voxel_z_um: Physical z voxel size (um/slice) for the accuracy-vs-depth axis.
                0 = auto-detect from the project's processing_parameters.csv.
            n_epochs: Number of training epochs.
            learning_rate: Learning rate.
            weight_decay: Weight decay.
            batch_size: Training patches-per-forward (GPU utilization lever; lower on
                small-VRAM machines if OOM).
            recursive: Search dataset_dirs recursively.
            num_workers: Parallel source-volume staging workers (load + slice). 0 = auto
                (min(4, CPU count)); raise it to speed up staging on machines with RAM
                headroom, lower it for very large volumes.
            training_gpu_device: GPU id used for the training step.
            eval_gpu_devices: Comma-separated GPU ids (e.g. "0,1") to fan out the
                EVALUATION step across multiple GPUs; training stays on
                --training-gpu-device. Also used to spread --base-models comparison
                runs across GPUs. Empty = use the training device only.
            reuse_staged: Reuse already-staged train/test slices under --output-dir
                instead of re-slicing (skips the multi-minute staging when retrying).
            gpu: Use GPU acceleration.
            seed: RNG seed for splitting/cropping reproducibility.
            dry_run: Stage the dataset only; skip the actual training.
            verbose: Show detailed output.

        Returns:
            Exit code (0 = success, 1 = failure).
        """
        if not dataset_dirs:
            print("Error: dataset_dirs is required")
            sys.exit(1)

        dirs = [Path(d.strip()) for d in _fire_text(dataset_dirs).split(",") if d.strip()]
        plane_tuple = tuple(p.upper() for p in _comma_items(planes))
        skip_class_rules = [r.strip() for r in _fire_text(skip_class).split(",") if r.strip()]
        boost_class_rules = [r.strip() for r in _fire_text(boost_class).split(",") if r.strip()]
        class_fraction_rules = [r.strip() for r in _fire_text(frac_class).split(",") if r.strip()]

        request = TrainingRequest(
            dataset_dirs=dirs,
            output_dir=Path(output_dir).resolve(),
            masks_dir=Path(masks_dir).resolve() if masks_dir else None,
            compartment=as_literal(
                compartment,
                (
                    "nuclei",
                    "cell",
                ),
                field="compartment",
            ),
            channel=None if int(channel) < 0 else int(channel),
            base_model=base_model,
            model_name=model_name,
            mask_suffix=mask_suffix,
            image_suffix=image_suffix,
            nuclei_suffix=nuclei_suffix,
            cell_suffix=cell_suffix,
            anisotropy=anisotropy,
            planes=plane_tuple,
            crop_size=crop_size,
            min_objects_per_slice=min_objects_per_slice,
            max_objects_per_slice=max_objects_per_slice,
            nimg_per_volume=nimg_per_volume,
            total_slices=total_slices,
            frac_xy=frac_xy,
            frac_yz=frac_yz,
            frac_xz=frac_xz,
            class_fraction_rules=class_fraction_rules,
            skip_class_rules=skip_class_rules,
            boost_class_rules=boost_class_rules,
            classification_csv=classification_csv,
            class_min_confidence=class_min_confidence,
            test_split=test_split,
            eval_mode=as_literal(
                eval_mode,
                (
                    "slice",
                    "volume",
                    "both",
                ),
                field="eval_mode",
            ),
            save_eval_masks=save_eval_masks,
            save_iou_masks=save_iou_masks,
            save_cnr_masks=save_cnr_masks,
            eval_batch_size=eval_batch_size,
            eval_resample=eval_resample,
            eval_max_slices=eval_max_slices,
            eval_max_volumes=eval_max_volumes,
            voxel_z_um=voxel_z_um,
            n_epochs=n_epochs,
            save_every=save_every,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            batch_size=batch_size,
            recursive=recursive,
            num_workers=num_workers,
            reuse_staged=reuse_staged,
            use_gpu=gpu,
            gpu_device=training_gpu_device,
            eval_gpu_devices=_parse_gpu_devices(eval_gpu_devices, fallback=training_gpu_device)
            if eval_gpu_devices
            else [],
            seed=seed,
            dry_run=dry_run,
        )

        models_list = _parse_base_models(base_models)
        if models_list:
            from dataclasses import replace

            from .training.sweep import run_model_comparison

            devices = (
                _parse_gpu_devices(eval_gpu_devices, fallback=training_gpu_device)
                if eval_gpu_devices
                else [training_gpu_device]
            )
            output_root = Path(output_dir).resolve() / "training" / f"{model_name}_models"
            print(f"Comparing {len(models_list)} base model(s) {models_list} on one training set; devices={devices}")
            df = run_model_comparison(
                replace(request, base_model=models_list[0]), models_list, output_root, gpu_devices=devices
            )
            if df.empty:
                print("Model comparison produced no results (no training slices?).")
                return 1
            print(f"\nModel comparison complete -> {output_root / 'model_sweep_results.csv'}")
            print(df.to_string(index=False))
            return 0

        print(f"Training {compartment} model '{model_name}' from {len(dirs)} dataset dir(s)")
        result = run_training(request, progress_callback=_progress_callback)
        _print_result(result, verbose)

        return 0 if result.success else 1

    def train_labelfree(
        self,
        project_dirs: str = "",
        training_csv: str = "",
        init: str = "",
        from_scratch: bool = False,
        compartment: str = "nuclei",
        fl_source: str = "preprocessed",
        use_aligned: str = "auto",
        dataset_dirs: str = "",
        output_dir: str = "project",
        model_name: str = "",
        input_suffix: str = "_input.tif",
        target_suffix: str = "_target.tif",
        roi_size: str = "",
        overlap: float = 0.25,
        sw_batch_size: int = 4,
        temporal_context: int = 0,
        patch_sampling: str = "tile",
        tile_overlap: float = 0.5,
        gpu_resident_stacks: bool = True,
        prefetch: bool = True,
        augment: bool = True,
        aug_gamma: str = "0.9,1.5",
        aug_flip: bool = True,
        aug_rot90: bool = True,
        aug_noise_std: float = 0.0,
        noise_aug: bool = False,
        noise_aug_prob: float = 0.5,
        noise_aug_f_range: str = "0.025,1.0",
        noise_aug_camera: str = "",
        noise_aug_native_dirs: str = "",
        holdout_copy_dirs: str = "",
        ema_decay: float = 0.0,
        lr_schedule: str = "cosine",
        warmup_frac: float = 0.04,
        lr_peak: float = 2e-4,
        min_lr_ratio: float = 0.005,
        exponential_gamma: float = 0.995,
        grad_accum_steps: int = 1,
        n_epochs: int = 30,
        learning_rate: float = 1e-4,
        weight_decay: float = 1e-4,
        batch_size: int = 8,
        patches_per_volume: int = 4,
        loss: str = "l1",
        msssim_weight: float = 0.1,
        msssim_warmup_epochs: float = 0.0,
        grad_weight: float = 0.5,
        grad_z_weight: float = 0.5,
        grad_clip_norm: float = 0.0,
        boundary_weight_alpha: float = 3.0,
        mitotic_weight: float = 1.0,
        perceptual_weight: float = 0.0,
        perceptual_gate: str = "none",
        hf_weight: float = 0.0,
        hf_sigma: float = 2.0,
        adv_weight: float = 0.0,
        adv_lr: float = 1e-4,
        adv_gate: str = "none",
        mitotic_centered_fraction: float = 0.0,
        mitotic_center_jitter: int = 8,
        mitotic_center_pad: bool = True,
        shallow_centered_fraction: float = 0.0,
        boundary_weight_sigma: float = 2.0,
        dice_weight: float = 0.0,
        tversky_alpha: float = 0.3,
        tversky_beta: float = 0.7,
        dice_foreground_pctl: float = 70.0,
        tversky_gate: str = "intensity",
        deep_supervision: bool = False,
        deep_supr_num: int = 2,
        torch_compile: bool = True,
        channels_last: bool = True,
        cache_normalized_stacks: bool = True,
        eval_every_n_epochs: int = 5,
        test_split: float = 0.2,
        holdout_stems: str = "",
        include_stems: str = "",
        cnr_gate: bool = True,
        cnr_gate_min: float = 5.0,
        cnr_gate_min_good_fraction: float = 0.3,
        cnr_gate_fl_source: str = "raw",
        cnr_gate_require_both: bool = False,
        tile_cnr_gate: bool = False,
        tile_cnr_min: float = 0.0,
        tile_cnr_fl_source: str = "raw",
        recursive: bool = True,
        gpu: bool = True,
        gpu_device: int = 0,
        gpu_devices: str = "",
        seed: int = 0,
        seg_eval: bool = True,
        gold_fl_source: str = "",
        require_gold_masks: bool = False,
        seg_eval_save_float32: bool = False,
        seg_eval_cell_composite: bool = True,
        seg_eval_out_min: float | None = None,
        seg_eval_out_max: float | None = None,
        seg_eval_out_max_percentile: float = 99.0,
        seg_eval_out_min_mode_offset_bins: int = 0,
        oversample_fraction: float = 0.0,
        interphase_class: str = "interphase",
        class_fraction_rules: str = "",
        class_min_confidence: float = 0.0,
        predictions_csv: str = "",
        early_stop_patience: int = 12,
        early_stop_min_delta: float = 1e-4,
        snapshot_every_n_epochs: int = 5,
        dry_run: bool = False,
        verbose: bool = False,
    ) -> int:
        """
        Train/fine-tune a label-free (brightfield -> fluorescence) model from BFS volumes.

        Project mode (recommended): pass ``project_dirs`` (and/or ``training_csv``) and the
        brightfield input + ``compartment`` fluorescence target are autodiscovered from each
        project's processing_parameters.csv. ``fl_source`` picks the raw or preprocessed
        target channel — train one model per source to test whether fluorescence
        z-attenuation is a property of the training data. The trained model directory
        (``<model_name>_epoch<NNN>.ckpt`` + ``config.yaml``) drops straight into the label-free preprocessing path.

        Args:
            project_dirs: Comma-separated BFS project folders (autodiscovery mode).
            training_csv: CSV listing project folder paths (one per row; pooled with project_dirs).
            init: Initialization. A checkpoint path (e.g. acm_v2.ckpt) fine-tunes from it;
                "scratch" random-initializes the default label-free DynUNet.
            from_scratch: Train from random weights. With ``--init <ckpt>`` this keeps that
                checkpoint's architecture but discards its weights (architecture-matched
                scratch run); with ``--init scratch`` it uses the default DynUNet.
            compartment: Target fluorescence compartment: "nuclei" or "cell".
            fl_source: Target channel version: "raw", "preprocessed" (deepest correction),
                or an explicit preprocessed folder name.
            use_aligned: Bead-alignment gate on the fluorescence target folder: "auto" trains on
                whatever it resolves to (logging its alignment state); "aligned"/"unaligned" assert
                the target IS / IS NOT bead-aligned before training (for aligned-vs-unaligned A/B).
            dataset_dirs: Suffix mode alternative — dirs of paired input/target TIFFs.
            output_dir: Output directory (default: project).
            model_name: Trained model directory name (default: lf_<compartment>_<fl_source>).
            input_suffix: (suffix mode) transmitted-light input suffix.
            target_suffix: (suffix mode) ground-truth fluorescence suffix.
            roi_size: Comma-separated 3D patch size "Z,Y,X" (empty = checkpoint/default roi).
            overlap: Sliding-window overlap for held-out inference.
            sw_batch_size: Sliding-window batch size for held-out inference.
            temporal_context: Brightfield frames on each side of a timepoint the model takes as
                extra input channels (t-k..t+k of the same scene; the edge frame repeats at the
                first/last timepoint). Every stem needs its neighbouring timepoints in its
                brightfield folder, else training is refused. A single-frame --init is inflated
                (neighbour weights start at zero). Predict with lf_temporal_context set to the
                same k. 0 = the frame alone.
            patch_sampling: "tile" (GPU-resident full-coverage z-stack tiling) or "random"
                (legacy per-epoch random crops, for A/B comparison).
            tile_overlap: Tile-start overlap fraction in [0, 1) for patch_sampling="tile".
            gpu_resident_stacks: Keep the whole stack on GPU and slice tiles there.
            prefetch: Background-load the next stack while training the current.
            augment: Enable on-GPU augmentation.
            aug_gamma: Gamma range "lo,hi" applied to input only (empty disables).
            aug_flip: Random flips over Z/Y/X (applied to input and target).
            aug_rot90: Random in-plane rot90 on Y,X (applied to input and target).
            aug_noise_std: Gaussian noise std added to input only.
            noise_aug: Simulated dim transmitted light (a camera model on the raw counts, before normalisation):
                each training tile is dimmed with probability noise_aug_prob by f log-uniform in noise_aug_f_range
                "lo,hi". Off by default; needs noise_aug_camera, noise_aug_native_dirs, patch_sampling "tile" and
                temporal_context 0.
            noise_aug_prob: Per-tile probability of dimming (default 0.5).
            noise_aug_f_range: "lo,hi" range of the dim factor f (default "0.025,1.0"; 1 = the recorded level).
            noise_aug_camera: "offset,gain,read_noise" of the camera that recorded the stacks: dark level in
                counts, counts per electron, read noise in counts. Measured values; there is no default.
            noise_aug_native_dirs: Comma-separated folders holding each training input's native-grid recorded
                stack under the same file name (the stack the model-grid input was resampled from; checked).
            holdout_copy_dirs: Comma-separated project dirs holding copies of the held-out frames (e.g. dimmed
                with make_labelfree_project). The mean of the held-out loss and each copy's then stands in for the
                held-out loss: checkpoint selection, early stopping and the loss curve all read it.
            ema_decay: EMA of the weights, ema <- d*ema + (1-d)*weights after every optimizer step (0 = off). The
                held-out loss is then measured on the EMA weights, and the checkpoint selection, the epoch
                snapshots and the saved checkpoint use them.
            lr_schedule: "cosine", "plateau", "constant", or "exponential".
            warmup_frac: Fraction of total steps used for cosine warmup, in [0, 1).
            lr_peak: Cosine/exponential peak LR; "constant" uses learning_rate.
            min_lr_ratio: Cosine floor = lr_peak * min_lr_ratio, in [0, 1].
            exponential_gamma: Per-epoch decay for lr_schedule="exponential".
            grad_accum_steps: Optimizer-step accumulation count (>= 1).
            n_epochs: Number of training epochs.
            learning_rate: Learning rate.
            weight_decay: Weight decay.
            batch_size: Training batch size (patches per step).
            patches_per_volume: Random patches drawn per source volume each epoch.
            loss: Regression loss: "l1", "mse", "l1_msssim", "l1_grad", "l1_boundary", or
                "l1grad_boundary" (rim-weighted L1 + gradient — best edge fidelity; needs masks).
            boundary_weight_alpha: boundary-loss rim up-weight strength (weight = 1 + alpha*blur).
            mitotic_weight: per-voxel loss multiplier for mitotic-phase objects (1.0 = off).
            perceptual_weight: frozen-encoder feature-loss weight (0.0 = off); resists the
                L1 median-blur that smooths condensed chromatin.
            hf_weight: high-pass L1 weight on chromosome-scale detail (0.0 = off); hf_sigma is the
                lateral cutoff in voxels.
            adv_weight: conditional 3D PatchGAN hinge weight (0.0 = off); adv_lr is the critic LR
                and adv_gate="mitotic" restricts the game to tiles containing mitotic voxels.
            mitotic_centered_fraction: fraction of crops centred on a mitotic object (0.0 = off).
                Needs gold masks and --predictions-csv.
            mitotic_center_jitter: voxels of jitter applied to centred crops.
            shallow_centered_fraction: fraction of crops centred on near-coverslip objects.
            mitotic_center_pad: let a centred crop overhang the volume, replicating the edge,
                so objects near the coverslip are centred instead of clamped to the crop edge.
            boundary_weight_sigma: boundary-loss Gaussian boundary-falloff sigma in voxels.
            dice_weight: Weight on an additive soft-Tversky footprint term (0 = off) wrapped
                around ANY base loss — aligns training with downstream segmentation. Needs masks.
            tversky_alpha: Tversky false-positive weight (alpha==beta==0.5 => soft Dice).
            tversky_beta: Tversky false-negative weight; raise above alpha to punish missed rim.
            dice_foreground_pctl: Target percentile defining the soft-foreground gate (0-100).
            tversky_gate: Footprint target gate: "intensity" (threshold the target) or "mask"
                (use the gold instance masks). "mask" needs gold masks and degrades to intensity
                per stack when one is missing. A/B the two on held-out AP.
            deep_supervision: Add DynUNet multi-scale training heads for sharper boundaries
                (training-only; stripped from the saved inference model).
            deep_supr_num: Number of deep-supervision heads (clamped to len(strides)-2).
            torch_compile: torch.compile the training forward (CUDA single-device; eager fallback).
            channels_last: Use channels_last_3d memory format for faster cuDNN 3D convs.
            cache_normalized_stacks: Cache z-scored stacks as fp16 to skip re-decode+zscore.
            eval_every_n_epochs: Evaluate the held-out loss every N epochs (1 = every epoch; >1
                skips intermediate epochs to reclaim the between-epoch eval gap). The final epoch
                is always evaluated. Only affects the monitoring loss curve, not the trained model.
            msssim_weight: Weight on the (1 - SSIM) term when loss="l1_msssim" (default 0.1).
            msssim_warmup_epochs: Ramp the SSIM weight 0->target over N epochs (0 = constant).
                Use ~1.0 to stably train a larger weight (constant large weights diverge).
                Training only: the held-out loss is scored at the target weight.
            grad_weight: Weight on the gradient-difference term when loss="l1_grad" (default 0.5).
            grad_z_weight: Relative z-axis weight in the l1_grad gradient term (default 0.5).
            grad_clip_norm: Clip global grad-norm before each optimizer step (0 = off). Use
                ~1.0 to stabilize sharp losses (e.g. l1_msssim) on oversampled tiles.
            test_split: Fraction of source volumes held out for evaluation.
            holdout_stems: Comma- or semicolon-separated texts; every source volume whose stem contains one is
                held out for evaluation and every other one trains, so test_split and seed choose nothing
                (e.g. "_S0_T" holds out position S0). Pin it for every run you mean to compare.
            include_stems: Comma- or semicolon-separated texts; only source volumes whose stem contains one are
                used at all, for training or held out. Empty = every discovered volume.
            cnr_gate: Drop crops whose high-z slices attenuate below CNR before the split, so the
                model does not learn the fluorescence z-attenuation of faded top slices. Always
                writes a per-crop crop_cnr_gate.csv; cnr_gate_min_good_fraction=0 is a report-only
                dry run (rejects nothing).
            cnr_gate_min: Per-slice CNR a mask-bearing z-slice must clear to count as "good".
            cnr_gate_min_good_fraction: Min fraction of a crop's mask-bearing slices at/above
                cnr_gate_min required to keep the crop (in [0, 1]).
            cnr_gate_fl_source: Fluorescence the gate measures on: "raw" (intrinsic,
                condition-invariant; recommended), "" = the training fl_source, or a folder name.
            cnr_gate_require_both: Also gate on the other compartment (cell fades first); reject a
                crop when either compartment's high-z tail fails.
            tile_cnr_gate: Per-TILE local-CNR gate, independent of the stack gate above (both may
                be on). Scores each training tile against the background of its OWN z-planes and
                drops only the attenuated tiles, so a stack with a clean bottom and an unusable
                top contributes its clean tiles instead of being kept or discarded whole. Writes
                tile_cnr_gate.csv.
            tile_cnr_min: Local-CNR floor a tile must clear. NOT comparable to cnr_gate_min -- the
                stack gate normalises against one whole-volume background (depth-biased ~5x),
                this one against the tile's own planes, so the scales differ and each needs its
                own threshold. <= 0 rejects nothing and still writes the CSV (report-only pass
                for finding the threshold).
            tile_cnr_fl_source: Fluorescence the tile gate measures on ("raw" = intrinsic, so an
                upstream correction cannot hide a faded tile; "" = the training fl_source).
            recursive: (suffix mode) search dataset_dirs recursively.
            gpu: Use GPU acceleration.
            gpu_device: GPU device index.
            seed: RNG seed: the train/test split, the crop order and augmentation, and the starting values of the
                weights the run creates (deep-supervision heads, a from-scratch model, the texture critic).
            seg_eval: After training, segment the predicted channel with the project's
                Cellpose model and benchmark vs ground-truth masks (accuracy vs IoU/depth/CNR).
            gold_fl_source: Resolve ALL gold masks from this fl_source (e.g. "preprocessed")
                instead of the training target: the training boundary/footprint masks AND the
                seg-eval gold + intensity reference. Lets a raw-target model be trained and scored
                against the SAME fully-denoised segmentation as the preprocessed model, so
                raw-vs-preprocessed isolates the target. Empty = use the training fl_source.
            require_gold_masks: For a gold-dependent loss (boundary or mask-gate), fail up front if
                any training stack lacks a resolvable gold mask instead of silently falling back to
                uniform/intensity per stack. Use for controlled sweeps.
            seg_eval_save_float32: Also save the raw float32 predicted stacks (for tuning
                the contrast clip from their histograms), in addition to the uint16 stacks.
            seg_eval_out_min: Constant float lower clip (noise floor) for float32->uint16.
                Empty = sample the modal floor off the first held-out volume and hold constant.
            seg_eval_out_max: Constant float upper clip for float32->uint16. Empty = use
                seg_eval_out_max_percentile of the first held-out volume, held constant.
            seg_eval_out_max_percentile: Upper percentile (90-99.9) for the auto out_max.
            seg_eval_out_min_mode_offset_bins: Nudge the auto modal floor by N histogram bins.
            oversample_fraction: Target fraction of crops/epoch containing a non-interphase
                object (0 = off). Needs the project gold masks + classifier predictions.
            interphase_class: The "common" class name; every OTHER class is oversampled.
            class_fraction_rules: Comma/semicolon-separated cellpose-style per-class targets,
                e.g. "mitotic>=1:0.3;apoptosis>=1:0.1". Explicit rules win for their class.
            class_min_confidence: Drop classifier predictions below this confidence (0-1).
            predictions_csv: Explicit classifier predictions.csv (else newest under
                classifier_predictions/).
            early_stop_patience: Stop if test loss hasn't improved for N epochs (0 = off,
                always runs to n_epochs).
            early_stop_min_delta: Min test-loss improvement to reset early-stop patience.
            snapshot_every_n_epochs: Save a timestamped model snapshot every N epochs (0 = off).
            dry_run: Stage the dataset only; skip the actual training.
            verbose: Show detailed output.

        Returns:
            Exit code (0 = success, 1 = failure).
        """
        projects = [Path(d.strip()) for d in _fire_text(project_dirs).split(",") if d.strip()]
        dirs = [Path(d.strip()) for d in _fire_text(dataset_dirs).split(",") if d.strip()]
        if not projects and not dirs and not training_csv:
            print("Error: provide project_dirs (and/or training_csv) or dataset_dirs")
            sys.exit(1)

        # Three init modes:
        #   --init <ckpt>                      -> fine-tune (architecture + weights from ckpt)
        #   --init scratch                     -> random weights, DEFAULT architecture
        #   --init <ckpt> --from-scratch True  -> random weights, but that ckpt's ARCHITECTURE
        explicit_scratch = str(init).strip().lower() == "scratch"
        ckpt_path = None if explicit_scratch else (Path(init) if init else None)
        from_scratch = explicit_scratch or bool(from_scratch)
        if not from_scratch and ckpt_path is None:
            print(
                "Error: --init must be a checkpoint path to fine-tune from, or 'scratch'. "
                "To train from scratch using an existing model's architecture, pass "
                "--init <ckpt> --from-scratch True."
            )
            sys.exit(1)

        try:
            roi_tuple = tuple(int(v) for v in _comma_items(roi_size))
        except ValueError:
            print("Error: roi_size must be comma-separated integers in Z,Y,X order, e.g. '16,128,128'")
            sys.exit(1)
        if roi_tuple and len(roi_tuple) != 3:
            print("Error: roi_size must contain exactly 3 integers in Z,Y,X order (or be empty)")
            sys.exit(1)

        gamma_items = _comma_items(aug_gamma)
        if not gamma_items:
            gamma_tuple = None
        else:
            try:
                gamma_vals = tuple(float(v) for v in gamma_items)
            except ValueError:
                print("Error: aug_gamma must be 'lo,hi' floats (e.g. '0.9,1.5') or empty to disable")
                sys.exit(1)
            if len(gamma_vals) != 2:
                print("Error: aug_gamma must contain exactly 2 floats 'lo,hi' (or be empty)")
                sys.exit(1)
            gamma_tuple = gamma_vals

        # Accept class-fraction rules as a comma- or semicolon-separated string.
        rules_list = [r.strip() for r in re.split(r"[,;]", _fire_text(class_fraction_rules)) if r.strip()]

        if from_scratch:
            label = f"scratch_{ckpt_path.stem}" if ckpt_path is not None else "scratch"
        else:
            label = ckpt_path.stem
        name = model_name or f"lf_{compartment}_{fl_source}_{label}"

        request = LabelFreeTrainingRequest(
            project_dirs=projects,
            training_csv=Path(training_csv) if training_csv else None,
            compartment=as_literal(
                compartment,
                (
                    "nuclei",
                    "cell",
                ),
                field="compartment",
            ),
            fl_source=fl_source,
            use_aligned=as_literal(
                use_aligned,
                (
                    "auto",
                    "aligned",
                    "unaligned",
                ),
                field="use_aligned",
            ),
            dataset_dirs=dirs,
            base_ckpt=ckpt_path,
            from_scratch=from_scratch,
            output_dir=_resolve_labelfree_output_dir(output_dir, projects, dirs, training_csv=training_csv),
            base_model=label,
            model_name=name,
            input_suffix=input_suffix,
            target_suffix=target_suffix,
            roi_size=roi_tuple,
            overlap=overlap,
            sw_batch_size=sw_batch_size,
            temporal_context=temporal_context,
            patch_sampling=as_literal(
                patch_sampling,
                (
                    "tile",
                    "random",
                ),
                field="patch_sampling",
            ),
            tile_overlap=tile_overlap,
            gpu_resident_stacks=gpu_resident_stacks,
            prefetch=prefetch,
            augment=augment,
            aug_gamma=gamma_tuple,
            aug_flip=aug_flip,
            aug_rot90=aug_rot90,
            aug_noise_std=aug_noise_std,
            noise_aug=noise_aug,
            noise_aug_prob=noise_aug_prob,
            noise_aug_f_range=_f_range_option(noise_aug_f_range),
            noise_aug_camera=_camera_option(noise_aug_camera),
            noise_aug_native_dirs=[Path(d) for d in _comma_items(noise_aug_native_dirs)],
            holdout_copy_dirs=[Path(d) for d in _comma_items(holdout_copy_dirs)],
            ema_decay=float(ema_decay),
            lr_schedule=as_literal(
                lr_schedule,
                (
                    "cosine",
                    "plateau",
                    "constant",
                    "exponential",
                ),
                field="lr_schedule",
            ),
            warmup_frac=warmup_frac,
            lr_peak=lr_peak,
            min_lr_ratio=min_lr_ratio,
            exponential_gamma=exponential_gamma,
            grad_accum_steps=grad_accum_steps,
            n_epochs=n_epochs,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            batch_size=batch_size,
            patches_per_volume=patches_per_volume,
            loss=as_literal(
                loss,
                (
                    "l1",
                    "mse",
                    "l1_msssim",
                    "l1_grad",
                    "l1_boundary",
                    "l1grad_boundary",
                ),
                field="loss",
            ),
            msssim_weight=msssim_weight,
            msssim_warmup_epochs=msssim_warmup_epochs,
            grad_weight=grad_weight,
            grad_z_weight=grad_z_weight,
            grad_clip_norm=grad_clip_norm,
            boundary_weight_alpha=boundary_weight_alpha,
            mitotic_weight=mitotic_weight,
            perceptual_weight=perceptual_weight,
            perceptual_gate=perceptual_gate,
            hf_weight=hf_weight,
            hf_sigma=hf_sigma,
            adv_weight=adv_weight,
            adv_lr=adv_lr,
            adv_gate=adv_gate,
            mitotic_centered_fraction=mitotic_centered_fraction,
            mitotic_center_jitter=mitotic_center_jitter,
            mitotic_center_pad=mitotic_center_pad,
            shallow_centered_fraction=shallow_centered_fraction,
            boundary_weight_sigma=boundary_weight_sigma,
            dice_weight=dice_weight,
            tversky_alpha=tversky_alpha,
            tversky_beta=tversky_beta,
            dice_foreground_pctl=dice_foreground_pctl,
            tversky_gate=as_literal(
                tversky_gate,
                (
                    "intensity",
                    "mask",
                ),
                field="tversky_gate",
            ),
            deep_supervision=deep_supervision,
            deep_supr_num=deep_supr_num,
            torch_compile=torch_compile,
            channels_last=channels_last,
            cache_normalized_stacks=cache_normalized_stacks,
            eval_every_n_epochs=eval_every_n_epochs,
            test_split=test_split,
            holdout_stems=[h.strip() for h in re.split(r"[,;]", _fire_text(holdout_stems)) if h.strip()],
            include_stems=[h.strip() for h in re.split(r"[,;]", _fire_text(include_stems)) if h.strip()],
            cnr_gate=cnr_gate,
            cnr_gate_min=cnr_gate_min,
            cnr_gate_min_good_fraction=cnr_gate_min_good_fraction,
            cnr_gate_fl_source=cnr_gate_fl_source,
            cnr_gate_require_both=cnr_gate_require_both,
            tile_cnr_gate=tile_cnr_gate,
            tile_cnr_min=tile_cnr_min,
            tile_cnr_fl_source=tile_cnr_fl_source,
            recursive=recursive,
            use_gpu=gpu,
            gpu_device=gpu_device,
            gpu_devices=_parse_gpu_devices_param_raw(gpu_devices),
            seed=seed,
            seg_eval=seg_eval,
            gold_fl_source=gold_fl_source,
            require_gold_masks=require_gold_masks,
            seg_eval_save_float32=seg_eval_save_float32,
            seg_eval_cell_composite=seg_eval_cell_composite,
            seg_eval_out_min=seg_eval_out_min,
            seg_eval_out_max=seg_eval_out_max,
            seg_eval_out_max_percentile=seg_eval_out_max_percentile,
            seg_eval_out_min_mode_offset_bins=seg_eval_out_min_mode_offset_bins,
            oversample_fraction=oversample_fraction,
            interphase_class=interphase_class,
            class_fraction_rules=rules_list,
            class_min_confidence=class_min_confidence,
            predictions_csv=Path(predictions_csv) if predictions_csv else None,
            early_stop_patience=early_stop_patience,
            early_stop_min_delta=early_stop_min_delta,
            snapshot_every_n_epochs=snapshot_every_n_epochs,
            dry_run=dry_run,
        )

        src = f"{len(projects)} project(s)" if projects else f"{len(dirs)} dataset dir(s)"
        if from_scratch:
            init_desc = f"scratch (arch from {ckpt_path.name})" if ckpt_path is not None else "scratch"
        else:
            init_desc = f"fine-tune {ckpt_path.name}"
        print(f"Label-free training '{name}' [{compartment}/{fl_source}, {init_desc}] from {src}")
        result = run_labelfree_training(request, progress_callback=_progress_callback)
        _print_result(result, verbose)

        return 0 if result.success else 1

    def train_labelfree_select(
        self,
        project_dirs: str = "",
        ckpts: str = "",
        compartment: str = "nuclei",
        fl_source: str = "preprocessed",
        use_aligned: str = "auto",
        training_csv: str = "",
        include_scratch: bool = True,
        gpu_devices: str = "",
        output_dir: str = "project",
        model_name: str = "lf_select",
        roi_size: str = "",
        patch_sampling: str = "tile",
        tile_overlap: float = 0.5,
        gpu_resident_stacks: bool = True,
        prefetch: bool = True,
        augment: bool = True,
        aug_gamma: str = "0.9,1.5",
        aug_flip: bool = True,
        aug_rot90: bool = True,
        aug_noise_std: float = 0.0,
        noise_aug: bool = False,
        noise_aug_prob: float = 0.5,
        noise_aug_f_range: str = "0.025,1.0",
        noise_aug_camera: str = "",
        noise_aug_native_dirs: str = "",
        holdout_copy_dirs: str = "",
        ema_decay: float = 0.0,
        lr_schedule: str = "cosine",
        warmup_frac: float = 0.04,
        lr_peak: float = 2e-4,
        min_lr_ratio: float = 0.005,
        exponential_gamma: float = 0.995,
        grad_accum_steps: int = 1,
        n_epochs: int = 30,
        learning_rate: float = 1e-4,
        weight_decay: float = 1e-4,
        batch_size: int = 8,
        patches_per_volume: int = 4,
        loss: str = "l1",
        loss_candidates: str = "",
        dice_weight: float = 0.0,
        tversky_alpha: float = 0.3,
        tversky_beta: float = 0.7,
        dice_foreground_pctl: float = 70.0,
        tversky_gate: str = "intensity",
        deep_supervision: bool = False,
        deep_supr_num: int = 2,
        torch_compile: bool = True,
        channels_last: bool = True,
        cache_normalized_stacks: bool = True,
        eval_every_n_epochs: int = 5,
        test_split: float = 0.2,
        oversample_fraction: float = 0.0,
        interphase_class: str = "interphase",
        class_fraction_rules: str = "",
        class_min_confidence: float = 0.0,
        predictions_csv: str = "",
        early_stop_patience: int = 12,
        early_stop_min_delta: float = 1e-4,
        snapshot_every_n_epochs: int = 5,
        criterion: str = "pearson",
        seg_eval: bool = True,
        gold_fl_source: str = "",
        require_gold_masks: bool = False,
        seg_eval_save_float32: bool = False,
        seg_eval_cell_composite: bool = True,
        seg_eval_out_min: float | None = None,
        seg_eval_out_max: float | None = None,
        seg_eval_out_max_percentile: float = 99.0,
        seg_eval_out_min_mode_offset_bins: int = 0,
        overlap: float = 0.25,
        sw_batch_size: int = 4,
        temporal_context: int = 0,
        msssim_weight: float = 0.1,
        msssim_warmup_epochs: float = 0.0,
        grad_weight: float = 0.5,
        grad_z_weight: float = 0.5,
        grad_clip_norm: float = 0.0,
        boundary_weight_alpha: float = 3.0,
        mitotic_weight: float = 1.0,
        perceptual_weight: float = 0.0,
        perceptual_gate: str = "none",
        hf_weight: float = 0.0,
        hf_sigma: float = 2.0,
        adv_weight: float = 0.0,
        adv_lr: float = 1e-4,
        adv_gate: str = "none",
        mitotic_centered_fraction: float = 0.0,
        mitotic_center_jitter: int = 8,
        mitotic_center_pad: bool = True,
        shallow_centered_fraction: float = 0.0,
        boundary_weight_sigma: float = 2.0,
        holdout_stems: str = "",
        include_stems: str = "",
        cnr_gate: bool = True,
        cnr_gate_min: float = 5.0,
        cnr_gate_min_good_fraction: float = 0.3,
        cnr_gate_fl_source: str = "raw",
        cnr_gate_require_both: bool = False,
        tile_cnr_gate: bool = False,
        tile_cnr_min: float = 0.0,
        tile_cnr_fl_source: str = "raw",
        gpu: bool = True,
        seed: int = 0,
    ) -> int:
        """
        Compare label-free base models and rank them by held-out regression quality.

        The label-free analog of Cellpose base-model selection: fine-tunes each candidate
        checkpoint (and optionally a from-scratch model) on the SAME autodiscovered
        project data and volume split, then ranks them by Pearson/SSIM/MSE. Candidate runs
        are distributed across ``gpu_devices``. Writes ``model_selection.csv`` + a plot to
        ``<output_dir>/training/<model_name>_selection/``.

        Args:
            project_dirs: Comma-separated BFS project folders (autodiscovery).
            ckpts: Comma-separated checkpoint paths to compare as fine-tune bases
                (e.g. acm_v2.ckpt,acm_v3.ckpt for cell; anm.ckpt for nuclei).
            compartment: Target fluorescence compartment: "nuclei" or "cell".
            fl_source: Target channel version: "raw", "preprocessed", or a folder name.
            use_aligned: Bead-alignment gate on the fluorescence target folder ("auto" |
                "aligned" | "unaligned"); asserts the target's alignment provenance before training
                so every candidate is compared on the same (aligned or unaligned) target.
            training_csv: CSV of project paths (pooled with project_dirs).
            include_scratch: Also train a from-scratch model as a candidate.
            gpu_devices: Comma-separated GPU indices (e.g. "0,1"); empty = single device.
            output_dir: Output directory (default: project).
            model_name: Base name for the selection run.
            roi_size: Comma-separated 3D patch size "Z,Y,X" (empty = checkpoint/default).
            temporal_context: Brightfield frames on each side of t every candidate takes (as for
                train_labelfree; single-frame checkpoints are inflated). 0 = the frame alone.
            patch_sampling/tile_overlap/gpu_resident_stacks/prefetch: Tiled-training data path
                applied to every candidate (see `bfs train_labelfree`).
            augment/aug_gamma/aug_flip/aug_rot90/aug_noise_std: On-GPU augmentation applied to
                every candidate (aug_gamma is "lo,hi" floats or empty to disable).
            noise_aug/noise_aug_prob/noise_aug_f_range/noise_aug_camera/noise_aug_native_dirs: Simulated dim
                transmitted light applied to every candidate (see `bfs train_labelfree`).
            holdout_copy_dirs/ema_decay: Held-out copies and the EMA of the weights, applied to every
                candidate (see `bfs train_labelfree`).
            lr_schedule/warmup_frac/lr_peak/min_lr_ratio/exponential_gamma/grad_accum_steps:
                Shared LR schedule + grad-accumulation recipe applied to every candidate.
            n_epochs/learning_rate/weight_decay/batch_size/patches_per_volume/loss/test_split:
                Shared training recipe applied to every candidate.
            loss_candidates: Comma/semicolon list of loss tokens to sweep as a per-candidate
                axis (crossed with {ckpts x scratch}); each variant is trained and ranked
                head-to-head. Empty = single shared `loss`. Valid tokens: "l1",
                "l1grad_boundary", "l1grad_boundary+tversky". Unknown tokens raise an error.
                The loss tag is folded into each candidate's name (e.g.
                epoch_590__l1grad_boundary) and recorded in model_selection.csv's `loss` column.
            dice_weight/tversky_alpha/tversky_beta/dice_foreground_pctl/tversky_gate: Optional
                soft-Tversky footprint term (edge/segmentation alignment) applied to every
                candidate; tversky_gate selects the intensity or gold-mask target foreground.
            deep_supervision/deep_supr_num: DynUNet multi-scale training heads (sharper edges).
            torch_compile/channels_last/cache_normalized_stacks: Shared throughput options.
            eval_every_n_epochs: Evaluate the held-out loss every N epochs (1 = every epoch; >1
                skips intermediate epochs; the final epoch is always evaluated). Monitoring-only.
            oversample_fraction/interphase_class/class_fraction_rules/class_min_confidence/predictions_csv:
                Shared phenotype-oversampling config applied to every candidate (see
                `bfs train_labelfree`); class_fraction_rules is a comma/semicolon-separated string.
            early_stop_patience/early_stop_min_delta/snapshot_every_n_epochs: Shared early-stop +
                snapshot config applied to every candidate.
            criterion: Primary ranking metric (default "pearson").
            gold_fl_source: Source ALL gold masks (training boundary/footprint + seg-eval gold +
                intensity reference) from this fl_source (e.g. "preprocessed") instead of the
                training target, for a fair raw-vs-preprocessed comparison. Empty = training fl_source.
            seg_eval/seg_eval_save_float32/seg_eval_out_min/seg_eval_out_max/seg_eval_out_max_percentile/
                seg_eval_out_min_mode_offset_bins: Held-out segmentation-eval bundle written per candidate
                (accuracy-vs-IoU, volumetric object eval, depth/CNR, predicted stacks) — same as
                `bfs train_labelfree`, so every ranked candidate can be validated, not just compared on
                regression metrics. The prior experiment recipe uses out_max_percentile 99.5. seg_eval=False
                skips it (faster ranking).
            gpu: Use GPU acceleration.
            seed: RNG seed.

        Returns:
            Exit code (0 = success, 1 = failure).
        """
        projects = [Path(d.strip()) for d in _fire_text(project_dirs).split(",") if d.strip()]
        ckpt_list = [Path(c.strip()) for c in _fire_text(ckpts).split(",") if c.strip()]
        try:
            devices = _parse_gpu_devices_param_raw(gpu_devices) or []
        except ValueError as exc:
            print(f"Error: {exc}")
            sys.exit(1)
        if not projects and not training_csv:
            print("Error: provide project_dirs (and/or training_csv)")
            sys.exit(1)
        if not ckpt_list and not include_scratch:
            print("Error: provide --ckpts to compare and/or --include-scratch")
            sys.exit(1)
        try:
            roi_tuple = tuple(int(v) for v in _comma_items(roi_size))
        except ValueError:
            print("Error: roi_size must be comma-separated integers in Z,Y,X order")
            sys.exit(1)

        gamma_items = _comma_items(aug_gamma)
        if not gamma_items:
            gamma_tuple = None
        else:
            try:
                gamma_vals = tuple(float(v) for v in gamma_items)
            except ValueError:
                print("Error: aug_gamma must be 'lo,hi' floats (e.g. '0.9,1.5') or empty to disable")
                sys.exit(1)
            if len(gamma_vals) != 2:
                print("Error: aug_gamma must contain exactly 2 floats 'lo,hi' (or be empty)")
                sys.exit(1)
            gamma_tuple = gamma_vals

        candidates = [{"name": c.stem, "base_ckpt": c, "from_scratch": False} for c in ckpt_list]
        if include_scratch:
            candidates.append({"name": "scratch", "base_ckpt": None, "from_scratch": True})

        # Optional per-candidate LOSS axis: cross {ckpts x scratch} with each loss variant so
        # every loss is trained + ranked head-to-head. Empty -> single shared `loss`.
        from .training.labelfree_sweep import cross_loss_candidates, parse_loss_candidates

        try:
            loss_specs = parse_loss_candidates(loss_candidates)
        except ValueError as exc:
            print(f"Error: {exc}")
            sys.exit(1)
        candidates = cross_loss_candidates(candidates, loss_specs)

        # Accept class-fraction rules as a comma- or semicolon-separated string.
        rules_list = [r.strip() for r in re.split(r"[,;]", _fire_text(class_fraction_rules)) if r.strip()]

        # Shared recipe request; per-candidate base_ckpt/from_scratch are set in the sweep.
        request = LabelFreeTrainingRequest(
            project_dirs=projects,
            training_csv=Path(training_csv) if training_csv else None,
            compartment=as_literal(
                compartment,
                (
                    "nuclei",
                    "cell",
                ),
                field="compartment",
            ),
            fl_source=fl_source,
            use_aligned=as_literal(
                use_aligned,
                (
                    "auto",
                    "aligned",
                    "unaligned",
                ),
                field="use_aligned",
            ),
            from_scratch=True,  # placeholder so construction validates; overridden per candidate
            output_dir=_resolve_labelfree_output_dir(output_dir, projects, [], training_csv=training_csv),
            model_name=model_name,
            roi_size=roi_tuple,
            patch_sampling=as_literal(
                patch_sampling,
                (
                    "tile",
                    "random",
                ),
                field="patch_sampling",
            ),
            tile_overlap=tile_overlap,
            gpu_resident_stacks=gpu_resident_stacks,
            prefetch=prefetch,
            augment=augment,
            aug_gamma=gamma_tuple,
            aug_flip=aug_flip,
            aug_rot90=aug_rot90,
            aug_noise_std=aug_noise_std,
            noise_aug=noise_aug,
            noise_aug_prob=noise_aug_prob,
            noise_aug_f_range=_f_range_option(noise_aug_f_range),
            noise_aug_camera=_camera_option(noise_aug_camera),
            noise_aug_native_dirs=[Path(d) for d in _comma_items(noise_aug_native_dirs)],
            holdout_copy_dirs=[Path(d) for d in _comma_items(holdout_copy_dirs)],
            ema_decay=float(ema_decay),
            lr_schedule=as_literal(
                lr_schedule,
                (
                    "cosine",
                    "plateau",
                    "constant",
                    "exponential",
                ),
                field="lr_schedule",
            ),
            warmup_frac=warmup_frac,
            lr_peak=lr_peak,
            min_lr_ratio=min_lr_ratio,
            exponential_gamma=exponential_gamma,
            grad_accum_steps=grad_accum_steps,
            n_epochs=n_epochs,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            batch_size=batch_size,
            patches_per_volume=patches_per_volume,
            loss=as_literal(
                loss,
                (
                    "l1",
                    "mse",
                    "l1_msssim",
                    "l1_grad",
                    "l1_boundary",
                    "l1grad_boundary",
                ),
                field="loss",
            ),
            dice_weight=dice_weight,
            tversky_alpha=tversky_alpha,
            tversky_beta=tversky_beta,
            dice_foreground_pctl=dice_foreground_pctl,
            tversky_gate=as_literal(
                tversky_gate,
                (
                    "intensity",
                    "mask",
                ),
                field="tversky_gate",
            ),
            deep_supervision=deep_supervision,
            deep_supr_num=deep_supr_num,
            torch_compile=torch_compile,
            channels_last=channels_last,
            cache_normalized_stacks=cache_normalized_stacks,
            eval_every_n_epochs=eval_every_n_epochs,
            test_split=test_split,
            oversample_fraction=oversample_fraction,
            interphase_class=interphase_class,
            class_fraction_rules=rules_list,
            class_min_confidence=class_min_confidence,
            predictions_csv=Path(predictions_csv) if predictions_csv else None,
            early_stop_patience=early_stop_patience,
            early_stop_min_delta=early_stop_min_delta,
            snapshot_every_n_epochs=snapshot_every_n_epochs,
            seg_eval=seg_eval,
            gold_fl_source=gold_fl_source,
            require_gold_masks=require_gold_masks,
            seg_eval_save_float32=seg_eval_save_float32,
            seg_eval_cell_composite=seg_eval_cell_composite,
            seg_eval_out_min=seg_eval_out_min,
            seg_eval_out_max=seg_eval_out_max,
            seg_eval_out_max_percentile=seg_eval_out_max_percentile,
            seg_eval_out_min_mode_offset_bins=seg_eval_out_min_mode_offset_bins,
            overlap=overlap,
            sw_batch_size=sw_batch_size,
            temporal_context=temporal_context,
            msssim_weight=msssim_weight,
            msssim_warmup_epochs=msssim_warmup_epochs,
            grad_weight=grad_weight,
            grad_z_weight=grad_z_weight,
            grad_clip_norm=grad_clip_norm,
            boundary_weight_alpha=boundary_weight_alpha,
            mitotic_weight=mitotic_weight,
            perceptual_weight=perceptual_weight,
            perceptual_gate=perceptual_gate,
            hf_weight=hf_weight,
            hf_sigma=hf_sigma,
            adv_weight=adv_weight,
            adv_lr=adv_lr,
            adv_gate=adv_gate,
            mitotic_centered_fraction=mitotic_centered_fraction,
            mitotic_center_jitter=mitotic_center_jitter,
            mitotic_center_pad=mitotic_center_pad,
            shallow_centered_fraction=shallow_centered_fraction,
            boundary_weight_sigma=boundary_weight_sigma,
            holdout_stems=[h.strip() for h in re.split(r"[,;]", _fire_text(holdout_stems)) if h.strip()],
            include_stems=[h.strip() for h in re.split(r"[,;]", _fire_text(include_stems)) if h.strip()],
            cnr_gate=cnr_gate,
            cnr_gate_min=cnr_gate_min,
            cnr_gate_min_good_fraction=cnr_gate_min_good_fraction,
            cnr_gate_fl_source=cnr_gate_fl_source,
            cnr_gate_require_both=cnr_gate_require_both,
            tile_cnr_gate=tile_cnr_gate,
            tile_cnr_min=tile_cnr_min,
            tile_cnr_fl_source=tile_cnr_fl_source,
            use_gpu=gpu,
            gpu_device=devices[0] if devices else 0,
            seed=seed,
        )

        print(
            f"Label-free model selection [{compartment}/{fl_source}]: "
            f"{len(candidates)} candidate(s) across GPU(s) {devices or [0]}"
        )
        df = run_labelfree_selection(request, candidates, gpu_devices=devices or None, criterion=criterion)
        try:
            best = df[df["best"]].iloc[0] if "best" in df.columns and df["best"].any() else None
        except Exception:
            best = None
        if best is not None:
            print(f"\nBest model: {best['model']}  (pearson={best.get('pearson')}, ssim={best.get('ssim')})")
        print(df.to_string(index=False))
        return 0

    def train_sweep(
        self,
        dataset_dirs: str,
        sizes: str = "0.1,0.25,0.5,1.0",
        output_dir: str = "project",
        compartment: str = "nuclei",
        base_model: str = "cpsam",
        model_name: str = "bfs_custom_model",
        gpu_devices: str = "",
        eval_mode: str = "volume",
        anisotropy: float = 1.0,
        planes: str = "YX,YZ,XZ",
        total_slices: int = 0,
        n_epochs: int = 100,
        learning_rate: float = 1e-5,
        weight_decay: float = 0.1,
        batch_size: int = 1,
        gpu: bool = True,
        seed: int = 0,
        channel: int = -1,
        num_workers: int = 0,
    ) -> int:
        """
        Learning-curve sweep: fine-tune at increasing training-set sizes.

        Trains the same recipe on progressively larger random subsets of the staged
        training slices against a fixed held-out eval set, then plots AP/IoU vs the
        number of training images and training mask objects so you can see where
        accuracy plateaus. Independent per-size runs are distributed across
        ``--gpu-devices`` (cellpose training itself is single-GPU).

        Args:
            dataset_dirs: Comma-separated directories holding paired image/mask TIFFs.
            sizes: Comma-separated fractions (0-1) or absolute slice counts, e.g.
                "0.1,0.25,0.5,1.0" or "50,100,200".
            output_dir: Output directory (default: project).
            gpu_devices: Comma-separated GPU ids to spread runs over, e.g. "0,1,2,3".
            eval_mode: "slice", "volume" (default), or "both".
            (other args mirror `bfs train`).

        Returns:
            Exit code (0 = success, 1 = failure).
        """
        if not dataset_dirs:
            print("Error: dataset_dirs is required")
            sys.exit(1)

        from .training.sweep import run_sweep

        dirs = [Path(d.strip()) for d in _fire_text(dataset_dirs).split(",") if d.strip()]
        size_list = [float(s.strip()) for s in _fire_text(sizes).split(",") if s.strip()]
        devices = _parse_gpu_devices(gpu_devices, fallback=0) if gpu_devices else None
        plane_tuple = tuple(p.upper() for p in _comma_items(planes))

        resolved_output_dir = _resolve_labelfree_output_dir(output_dir, [], dirs)

        request = TrainingRequest(
            dataset_dirs=dirs,
            output_dir=resolved_output_dir,
            compartment=as_literal(
                compartment,
                (
                    "nuclei",
                    "cell",
                ),
                field="compartment",
            ),
            channel=None if int(channel) < 0 else int(channel),
            base_model=base_model,
            model_name=model_name,
            anisotropy=anisotropy,
            planes=plane_tuple,
            total_slices=total_slices,
            num_workers=num_workers,
            eval_mode=as_literal(
                eval_mode,
                (
                    "slice",
                    "volume",
                    "both",
                ),
                field="eval_mode",
            ),
            n_epochs=n_epochs,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            batch_size=batch_size,
            use_gpu=gpu,
            seed=seed,
        )

        output_root = resolved_output_dir / "training" / f"{model_name}_sweep"
        print(f"Learning-curve sweep: sizes={size_list} devices={devices or 'single'}")
        df = run_sweep(request, size_list, output_root, gpu_devices=devices)
        if df.empty:
            print("Sweep produced no results (no training slices?).")
            return 1
        print(f"\nSweep complete: {len(df)} points -> {output_root / 'sweep_results.csv'}")
        print(df.to_string(index=False))
        return 0

    def track(
        self,
        masks_dir: str,
        output_dir: str = "project",
        channel: str = "",
        search_radius: float | str = "auto",
        gap_frames: int = 2,
        min_track_length: int = 1,
        export_geff: bool = True,
        gpu: bool = True,
        gpu_device: int = 0,
        gpu_devices: str = "",
        gpu_slots_per_device: int = 1,
        gpu_auto_tune: bool = True,
        verbose: bool = False,
    ) -> int:
        """
        Run tracking on segmentation masks.

        Args:
            masks_dir: Directory containing segmentation masks
            output_dir: Output directory (default: project)
            channel: Channel name (for filtering)
            search_radius: Maximum search radius for linking (pixels), or "auto" to estimate it from the masks
            gap_frames: Maximum gap for gap closing
            min_track_length: Minimum track length to keep
            export_geff: Also write tracking_graph.geff (geff spatial-graph format)
            gpu: Use GPU acceleration
            verbose: Show detailed output

        Returns:
            Exit code (0 = success, 1 = failure)
        """
        # Validate required inputs
        if not masks_dir:
            print("Error: masks_dir is required")
            sys.exit(1)

        request = TrackingRequest(
            masks_dir=Path(masks_dir),
            output_dir=Path(output_dir),
            channel=channel or "",
            search_radius=search_radius,
            gap_frames=gap_frames,
            min_track_length=min_track_length,
            export_geff=export_geff,
            use_gpu=gpu,
            gpu_device=gpu_device,
            gpu_devices=_parse_gpu_devices(gpu_devices, fallback=gpu_device),
            gpu_slots_per_device=gpu_slots_per_device,
            gpu_auto_tune=gpu_auto_tune,
        )

        print(f"Tracking: {masks_dir}")
        result = run_tracking(request, progress_callback=_progress_callback)
        _print_result(result, verbose)

        return 0 if result.success else 1

    def features(
        self,
        masks_dir: str,
        raw_dir: str,
        channels: str,
        output_dir: str = "project",
        measurements: str = "intensity,shape,texture",
        gpu: bool = True,
        output_format: str = "parquet",
        cp_enabled: bool = False,
        cp_enable_intensity: bool = False,
        cp_enable_sizeshape: bool = False,
        cp_enable_texture: bool = False,
        cp_use_gpu: bool = True,
        cp_texture_scale: int = 3,
        cp_texture_gray_levels: int = 256,
        gpu_slots_per_device: int | None = None,
        verbose: bool = False,
    ) -> int:
        """
        Extract features from masks and raw images.

        Args:
            masks_dir: Directory containing segmentation masks
            raw_dir: Directory containing raw images
            channels: Comma-separated list of channel names
            output_dir: Output directory (default: project)
            measurements: Comma-separated list of measurements
            gpu: Use GPU acceleration
            output_format: Output format (parquet or csv)
            cp_enabled: Enable CellProfiler measurements (parity with the GUI /
                config path). Off by default; turn on with the cp_enable_* toggles.
            cp_enable_intensity: CellProfiler intensity statistics.
            cp_enable_sizeshape: CellProfiler size/shape morphology.
            cp_enable_texture: CellProfiler Haralick texture (GLCM) — slow.
            cp_use_gpu: Use GPU for CellProfiler measurements.
            cp_texture_scale: Haralick texture scale (encoded in feature names).
            cp_texture_gray_levels: Haralick gray levels (encoded in feature names,
                e.g. 64). Must match what a downstream classifier was trained on.
            gpu_slots_per_device: Max concurrent GPU users per device (None = auto).
            verbose: Show detailed output

        Returns:
            Exit code (0 = success, 1 = failure)
        """
        request = FeatureRequest(
            masks_dir=Path(masks_dir),
            raw_dir=Path(raw_dir),
            channels=channels.split(",") if channels else [],
            output_dir=Path(output_dir),
            measurements=measurements.split(",") if measurements else [],
            use_gpu=gpu,
            output_format=cast("Literal['parquet', 'csv', 'hdf5']", output_format),
            cp_enabled=cp_enabled,
            cp_enable_intensity=cp_enable_intensity,
            cp_enable_sizeshape=cp_enable_sizeshape,
            cp_enable_texture=cp_enable_texture,
            cp_use_gpu=cp_use_gpu,
            cp_texture_scale=cp_texture_scale,
            cp_texture_gray_levels=cp_texture_gray_levels,
            gpu_slots_per_device=gpu_slots_per_device,
        )

        print(f"Extracting features: {masks_dir}")
        result = run_features(request, progress_callback=_progress_callback)
        _print_result(result, verbose)

        return 0 if result.success else 1

    def classify(
        self,
        features_path: str,
        output_dir: str = "project",
        model_path: str | None = None,
        annotations_path: str | None = None,
        classifier_type: str = "random_forest",
        gpu: bool = True,
        verbose: bool = False,
    ) -> int:
        """
        Classify cells based on features.

        Args:
            features_path: Path to features file (Parquet or CSV)
            output_dir: Output directory (default: project)
            model_path: Path to trained model (None = train new)
            annotations_path: Path to annotations (for training)
            classifier_type: Type of classifier
            gpu: Use GPU acceleration
            verbose: Show detailed output

        Returns:
            Exit code (0 = success, 1 = failure)
        """
        request = ClassificationRequest(
            features_path=Path(features_path),
            output_dir=Path(output_dir),
            model_path=Path(model_path) if model_path else None,
            annotations_path=Path(annotations_path) if annotations_path else None,
            classifier_type=cast(
                "Literal['random_forest', 'gradient_boost', 'svm', 'ridge', 'logistic']",
                classifier_type,
            ),
            use_gpu=gpu,
        )

        print(f"Classifying: {features_path}")
        result = run_classification(request, progress_callback=_progress_callback)
        _print_result(result, verbose)

        return 0 if result.success else 1

    def pipeline(
        self,
        input_path: str,
        output_dir: str = "project",
        stages: str = "preprocess,segment,features,track",
        channel: str = "",
        channels: str = "",
        model: str = "cpsam",
        gpu: bool = True,
        verbose: bool = False,
    ) -> int:
        """
        Run full analysis pipeline.

        Args:
            input_path: Path to input file
            output_dir: Output directory (default: project)
            stages: Comma-separated list of stages to run
            channel: Channel for segmentation
            channels: Channels for feature extraction (comma-separated)
            model: Cellpose model type
            gpu: Use GPU acceleration
            verbose: Show detailed output

        Returns:
            Exit code (0 = success, 1 = failure)
        """
        if isinstance(stages, (list, tuple)):
            stage_list = [s.strip() for s in stages]
        else:
            stage_list = [s.strip() for s in _fire_text(stages).split(",")]
        if isinstance(channels, (list, tuple)):
            channel_list = [c.strip() for c in channels]
        else:
            channel_list = [c.strip() for c in channels.split(",")] if channels else []

        # Build stage requests
        preprocess_req = (
            PreprocessRequest(
                input_path=Path(input_path),
                output_dir=Path(output_dir),
            )
            if "preprocess" in stage_list
            else None
        )

        segment_req = (
            SegmentationRequest(
                input_path=Path(input_path),
                channel=channel,
                output_dir=Path(output_dir),
                model_type=model,
                use_gpu=gpu,
            )
            if "segment" in stage_list
            else None
        )

        track_req = (
            TrackingRequest(
                masks_dir=Path(output_dir) / "masks" / channel,
                output_dir=Path(output_dir),
                use_gpu=gpu,
            )
            if "track" in stage_list
            else None
        )

        feature_req = (
            FeatureRequest(
                masks_dir=Path(output_dir) / "masks",
                raw_dir=Path(output_dir) / "raw",
                channels=channel_list or [channel],
                output_dir=Path(output_dir),
                use_gpu=gpu,
            )
            if "features" in stage_list
            else None
        )

        request = PipelineRequest(
            input_path=Path(input_path),
            output_dir=Path(output_dir),
            stages=stage_list,
            preprocess=preprocess_req,
            segmentation=segment_req,
            tracking=track_req,
            features=feature_req,
        )

        print(f"Running pipeline: {input_path}")
        print(f"Stages: {', '.join(stage_list)}")

        result = run_pipeline(request, progress_callback=_progress_callback)
        _print_result(result, verbose)

        return 0 if result.success else 1

    def merge_fragments(
        self,
        input_path: str,
        output: str = "",
        relative_volume_pct: float = 0.30,
        contact_fraction_min: float = 0.20,
        sphericity_min: float = 0.60,
        sphericity_gain_min: float = 0.02,
        cross_contact_min: float = 0.40,
        cross_contact_psi_max: float = 0.50,
        cross_contact_psi_drop_max: float = 0.15,
        cross_contact_vol_max_pct: float = 0.70,
        union_volume_max: int = 0,
        union_contact_fraction_min: float = 0.10,
        min_volume_abs: int = 0,
        min_volume_rel: float = 0.0,
        audit_misses: bool = False,
        gpu: bool = True,
        gpu_devices: str = "",
        audit_csv: bool = False,
        glob: str = "*.tif",
        workers: int = 1,
        suffix: str = "_merged",
        output_dtype: str = "",
        compression: str = "",
        compression_level: int = 3,
    ) -> int:
        """
        Merge over-segmented nucleus fragments in saved mask TIFFs.

        Operates purely on label masks (no Cellpose, no raw image required).
        Reads a TIFF or a directory of TIFFs and writes merged copies.

        Output layout:
            * If ``--output`` is empty: writes ``<stem><suffix>.tif`` (default
              ``<stem>_merged.tif``) alongside each input to avoid overwriting.
            * If ``--output`` points to a directory: writes ``<original name>``
              into that directory with **no suffix**, so downstream tooling
              that expects the original filenames can be pointed at the new
              folder unchanged. Pass ``--suffix _foo`` to override.
            * If ``--output`` points to a single file (single-file input only):
              writes to exactly that path.

        Args:
            input_path: Path to a single mask TIFF or a directory.
            output: Optional output directory or file path. See "Output layout".
            relative_volume_pct: Rule A fragment volume cutoff as a fraction
                of the per-timepoint median nucleus volume.
            contact_fraction_min: Minimum shared-face / smaller-surface ratio
                to consider a pair for Rules A and B.
            sphericity_min: Rule B floor on the merged shape's sphericity.
            sphericity_gain_min: Rule B minimum sphericity gain over the worst
                input piece, to reject merges of clearly-distinct adjacent nuclei.
            cross_contact_min: Rule C cross-section-fill override. For each
                candidate pair, the stacking axis is the bbox axis the
                labels are arranged along; the cross-section on the other
                two axes is what their joint face would span if they were
                stacked chunks of one object. Rule C fires when
                ``shared / min(cs_a, cs_b) >= this``. Default 0.40 admits
                genuine mid-metaphase trios (real-data range 0.42-0.56)
                while still gating out tangent-disc neighbours; the
                ``cross_contact_psi_max`` guard does the heavier lifting
                for rejecting intact-sphere pairs.
            cross_contact_psi_max: Rule C precondition: at least one piece
                must have individual sphericity below this for Rule C to
                fire. Metaphase halves are hemispherical (psi ~0.30-0.45);
                finished interphase nuclei are individually spherical
                (psi ~0.55-0.65). Default 0.50 is the key discriminator
                that keeps Rule C from over-merging adjacent intact
                nuclei.
            cross_contact_psi_drop_max: Rule C merge-quality ceiling:
                ``psi_merged >= max(psi_a, psi_b) - this``. Default 0.15
                accommodates elongated fragment trios where reuniting the
                pieces yields a longer (less spherical) shape than each
                short individual piece — the ``cross_contact_psi_max``
                guard already screens out intact-sphere neighbours so
                this lever can be permissive.
            cross_contact_vol_max_pct: Rule C fragment-volume ceiling.
                ``max(vol_a, vol_b)`` must be below ``this * median_vol``
                for Rule C to fire. Default 0.70 — real fragments are
                by definition smaller than a typical nucleus, so if
                both pieces are at-or-above median size, treat them as
                distinct intact nuclei whose contact face merely looks
                stacked. Catches the borderline-psi case where each
                piece's individual sphericity is too close to
                ``cross_contact_psi_max`` to discriminate alone (e.g.,
                pressed-together full nuclei with min(psi) ~0.495).
            union_volume_max: Rule D ceiling in VOXELS; 0 disables it. Two
                touching labels merge when their COMBINED volume is below this
                and their contact clears contact_fraction_min -- pieces that
                together are too small to be two nuclei are one nucleus,
                whatever shape they make. Catches anaphase/telophase halves,
                which Rule B rejects because merging two lobes of a dumbbell
                lowers sphericity.
            min_volume_abs: Post-merge absolute volume floor in voxels.
                Labels whose final (post-merge) volume is below this are
                removed from the output mask (set to background). Default
                0 disables the filter. Combined with ``min_volume_rel``
                via OR — a label is removed if it fails *either* check.
                Useful when you want to drop debris below a known
                hardware cutoff (e.g., the smallest object Cellpose can
                reliably segment).
            min_volume_rel: Post-merge relative volume floor as a fraction
                of the post-merge median nucleus volume. Labels below
                ``this * median_post_merge`` are removed. Default 0.0
                disables the filter. Typical apoptotic-debris cleanup
                values: 0.10-0.20 (strip pieces under 10-20 % of a
                typical nucleus). The median is recomputed *after* the
                merging step so reunited fragments contribute their
                final size, not the pre-merge pieces. Each removed
                label appears in the audit CSV as a ``rule="filtered"``
                row with ``a = label_id`` and ``vol_a = removed_volume``
                so you can see exactly which labels were dropped.
            audit_misses: When set with ``--audit-csv``, also record pairs
                that passed ``cross_contact_min`` but were rejected by the
                sphericity guards, tagged with ``rule="C-miss"``. Lets
                you see which threshold to nudge for borderline metaphases
                (filter the audit CSV by ``rule == "C-miss"`` and inspect
                ``psi_a``/``psi_b``/``psi_merged``/``cross_contact``).
                No effect on the merged output mask.
            gpu: Use CuPy when available.
            gpu_devices: Comma-separated CUDA device IDs to round-robin tasks
                across (e.g. ``"0,1"`` for two physical GPUs). Each worker
                process pins its CuPy work to its assigned device via
                ``cp.cuda.Device(N)`` so VRAM stays partitioned per GPU.
                Empty (the default) uses CuPy's current default device for
                every worker. Combine with ``--workers N`` to control
                concurrency; the user is expected to monitor VRAM and
                tune ``--workers`` against the available headroom per GPU.
            audit_csv: Also write ``<output stem>_audit.csv`` with per-pair rows.
            glob: Glob pattern for directory inputs (default ``*.tif``).
            workers: Parallel worker processes for directory inputs. Each
                worker processes one timepoint at a time in its own process.
                With ``--gpu-devices "0,1"`` and ``--workers 4`` you get
                two concurrent jobs per GPU; with ``--workers 2`` one per
                GPU. CuPy initialises once per worker process, so workers
                are reused across many timepoints.
            suffix: Filename suffix applied when writing alongside the input
                (i.e. when ``--output`` is empty). Set to ``""`` together with
                ``--output`` to write to a separate directory with original
                names; the ``output`` directory mode already drops the suffix.
            output_dtype: Numpy dtype string for the written TIFF (e.g.
                ``"uint16"`` or ``"uint32"``). Default empty preserves the
                input dtype -- merging only reduces the label count so
                whatever dtype held the input still holds the output.
            compression: tifffile codec name for the output TIFF. Empty
                (default) writes uncompressed. ``"zstd"`` is recommended
                for label masks -- runs of repeated label IDs compress
                near-best-case for zstd, typically yielding ~30-50 %
                of uncompressed size at level 3 with sub-second cost.
                Other accepted values: ``"zlib"``, ``"deflate"``,
                ``"lzw"``. CPU compression only; for GPU compression
                use the OME-Zarr postprocessing path which has nvcomp
                wired in natively.
            compression_level: Codec level when ``compression`` is set
                and the codec accepts levels (zstd, zlib, deflate).
                Default 3 matches the rest of the codebase. zstd range
                1-22; zlib range 1-9. Ignored for codecs without level
                control (e.g. lzw).

        Returns:
            Exit code (0 success, 1 failure).
        """
        from concurrent.futures import ProcessPoolExecutor, as_completed

        src = Path(input_path)
        if not src.exists():
            print(f"Error: input_path does not exist: {src}", file=sys.stderr)
            return 1

        # Resolve output layout. A directory output drops the suffix so
        # downstream tools can be pointed at the new folder unchanged.
        out_dir: Path | None = None
        single_file_out: Path | None = None
        if output:
            out_path_arg = Path(output)
            # Treat as a directory if it exists as one or if input is a dir.
            if out_path_arg.is_dir() or src.is_dir() or output.endswith(("/", "\\")):
                out_dir = out_path_arg
                out_dir.mkdir(parents=True, exist_ok=True)
            else:
                single_file_out = out_path_arg
                single_file_out.parent.mkdir(parents=True, exist_ok=True)

        def _resolve_out(in_path: Path) -> Path:
            if single_file_out is not None:
                return single_file_out
            if out_dir is not None:
                # Directory output: keep original filename, no suffix.
                return out_dir / in_path.name
            # In-place output: append suffix to avoid overwriting the input.
            return in_path.with_name(f"{in_path.stem}{suffix}{in_path.suffix}")

        if src.is_dir():
            # Skip prior outputs so reruns don't produce *_merged_merged.tif
            # (only relevant for the in-place suffix mode; harmless otherwise
            # because directory-output mode writes to a different folder).
            inputs = sorted(p for p in src.glob(glob) if p.is_file() and not (suffix and p.stem.endswith(suffix)))
            if not inputs:
                print(f"Error: no files matching '{glob}' under {src}", file=sys.stderr)
                return 1
            pairs = [(p, _resolve_out(p)) for p in inputs]
        else:
            pairs = [(src, _resolve_out(src))]

        # Guard: don't silently overwrite the input when an empty suffix +
        # in-place output would map output == input.
        for in_path, out_path in pairs:
            if out_path.resolve() == in_path.resolve():
                print(
                    f"Error: refusing to overwrite input {in_path}; pass --output "
                    "to write to a separate directory or set --suffix to a "
                    "non-empty value",
                    file=sys.stderr,
                )
                return 1

        params = {
            "relative_volume_pct": relative_volume_pct,
            "contact_fraction_min": contact_fraction_min,
            "sphericity_min": sphericity_min,
            "sphericity_gain_min": sphericity_gain_min,
            "cross_contact_min": cross_contact_min,
            "cross_contact_psi_max": cross_contact_psi_max,
            "cross_contact_psi_drop_max": cross_contact_psi_drop_max,
            "cross_contact_vol_max_pct": cross_contact_vol_max_pct,
            "union_volume_max": union_volume_max,
            "union_contact_fraction_min": union_contact_fraction_min,
            "min_volume_abs": min_volume_abs,
            "min_volume_rel": min_volume_rel,
            "audit_misses": audit_misses,
            "use_gpu": gpu,
        }

        device_ids: list[int] = []
        if gpu and gpu_devices != "":
            # Fire coerces ``--gpu-devices 1`` to int and ``--gpu-devices 0,1``
            # (CMD strips quotes) to a tuple, so accept int/tuple/list/str
            # uniformly by flattening to a comma-separated string first.
            if isinstance(gpu_devices, (tuple, list)):
                normalized = ",".join(str(x) for x in gpu_devices)
            else:
                normalized = str(gpu_devices)
            try:
                device_ids = [int(tok.strip()) for tok in normalized.split(",") if tok.strip() != ""]
            except ValueError:
                print(
                    f"Error: --gpu-devices must be a comma-separated list of ints, got {gpu_devices!r}",
                    file=sys.stderr,
                )
                return 1

        def _device_for(task_index: int) -> int | None:
            if not device_ids:
                return None
            return device_ids[task_index % len(device_ids)]

        def _log(name: str, info: dict, elapsed: float, device_id: int | None) -> None:
            dev_tag = f" gpu={device_id}" if device_id is not None else ""
            print(
                f"[merge-fragments] {name}:{dev_tag} "
                f"labels_in={info.get('labels_in', 0)} "
                f"ruleA={info.get('rule_a_merges', 0)} "
                f"ruleB={info.get('rule_b_merges', 0)} "
                f"ruleC={info.get('rule_c_merges', 0)} "
                f"filtered={info.get('labels_filtered', 0)} "
                f"labels_out={info.get('labels_out', 0)} "
                f"median_vol={info.get('median_volume', 0.0):.0f} "
                f"elapsed={elapsed:.1f}s"
            )

        if device_ids:
            print(
                f"[merge-fragments] GPU round-robin across devices {device_ids} "
                f"with {workers} worker process(es); monitor VRAM and adjust "
                "--workers if you see OOM.",
            )

        failures = 0
        if workers <= 1 or len(pairs) <= 1:
            for idx, (in_path, out_path) in enumerate(pairs):
                device_id = _device_for(idx)
                _, info, elapsed, dev, err = _merge_fragments_worker(
                    str(in_path),
                    str(out_path),
                    params,
                    audit_csv,
                    device_id,
                    output_dtype,
                    compression,
                    compression_level,
                )
                if err:
                    print(f"[merge-fragments] {in_path.name}: {err}", file=sys.stderr)
                    failures += 1
                    continue
                _log(in_path.name, info, elapsed, dev)
        else:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                futures = [
                    ex.submit(
                        _merge_fragments_worker,
                        str(p[0]),
                        str(p[1]),
                        params,
                        audit_csv,
                        _device_for(idx),
                        output_dtype,
                        compression,
                        compression_level,
                    )
                    for idx, p in enumerate(pairs)
                ]
                for fut in as_completed(futures):
                    in_path_str, info, elapsed, dev, err = fut.result()
                    name = Path(in_path_str).name
                    if err:
                        print(f"[merge-fragments] {name}: {err}", file=sys.stderr)
                        failures += 1
                        continue
                    _log(name, info, elapsed, dev)

        return 0 if failures == 0 else 1

    def review_membranes(self, manifest: str, annotations_file: str = "", validate: bool = False) -> int:
        """Annotate one shared membrane boundary for raw/restored mask comparisons.

        Opens a portable review manifest in napari. N / Shift+N move through CSV
        cases; Alt+N / Alt+Shift+N move between cells in perimeter reviews.
        F2 swaps raw/restored, F3 toggles outlines, F5 toggles the selected cell.
        Points and notes save atomically. Images and masks are never modified.

        Example: bfs review-membranes manifest.json --annotations-file ANNOTATE_PERIMETERS.csv
        Use --validate to check the package and initialize the CSV without Qt.
        """
        from pathlib import Path

        from bfs2.visualization.membrane_review_launch import (
            MembraneReviewRequest,
            launch_review,
            validate_review,
        )

        request = MembraneReviewRequest(Path(manifest), Path(annotations_file) if annotations_file else None)
        result = validate_review(request) if validate else launch_review(request)
        print(f"{result.cases} review cases: {result.annotations_file}")
        return 0

    def review_tracks(
        self,
        manifest: str,
        annotations_file: str = "",
        validate: bool = False,
        row: int = 0,
        build_cases: bool = False,
        html: bool = False,
        layout: str = "dock",
    ) -> int:
        """Step through tracking review cases (divisions, new tracks, identity breaks) in napari.

        The manifest names the case CSV, each tracker's masks and tracking_data.json,
        the image, optional segmentation/comparison masks and the voxel size
        (docs/track-review.md). N / Alt+Left move between cases; G / X / C / Alt+U set
        the verdict; Alt+O jumps to the context frame; Shift+S shows only the case's
        mask. Verdicts, classes and notes save atomically to the CSV (a
        .before-review.bak copy is kept); images and masks are never modified.

        Example: bfs review-tracks review.json --annotations-file my_verdicts.csv
        Use --validate to check every case and layer and create the CSV without Qt.
        Use --build-cases to write the manifest's case CSV from each tracker's
        tracking_data.json (every division, single-child link, parentless start and
        track end, flagged ones first); it refuses to overwrite an existing sheet.
        Use --layout to choose how napari shows the cases: dock (the default, described
        above), keys (no dock: the question on the canvas, N / B to move, G / X / C for
        the verdict) or crops (each case as a small box held in memory, so the time and
        z sliders respond at once; a verdict key opens the next case).
        Use --html to write a review page for a browser instead of opening napari:
        <sheet>.html and <sheet>_img/ beside the sheet, one card per case with the
        frames around it and the same verdict fields; its Export CSV button downloads
        the reviewed sheet.
        """
        from pathlib import Path

        from bfs2.visualization.track_review_launch import (
            TrackReviewRequest,
            build_case_sheet,
            build_review_page,
            launch_review,
            validate_review,
        )

        request = TrackReviewRequest(
            Path(manifest).expanduser(),
            Path(annotations_file).expanduser() if annotations_file else None,
            int(row),
            str(layout),
        )
        page_wanted = str(html).strip().lower() not in {"false", "no", "off", "0"}  # Fire passes "--html false" as text
        if build_cases:
            result = build_case_sheet(request)
        elif not page_wanted:
            result = validate_review(request) if validate else launch_review(request)
        if page_wanted:
            page = build_review_page(request)
            print(f'{page.cases} review cases: open "{page.page}" in a browser')
            return 0
        print(f"{result.cases} review cases over {result.frames} frames: {result.annotations_file}")
        return 0

    def make_review_cases(
        self,
        masks: str,
        image: str,
        output_dir: str,
        voxel_z_um: float,
        voxel_xy_um: float,
        image_pattern: str = "*_T*.tif*",
        tracker: str = "BFS",
        segmentation: str = "",
        html: bool = True,
    ) -> int:
        """Set up a tracking review from one tracking run: the case sheet, the manifest and a review page.

        masks is the folder a BFS tracking run wrote (its *_tracked.tif masks and
        tracking_data.json); image is the folder of per-timepoint TIFFs, or the
        OME-Zarr store, those masks were made from. The sheet holds every division,
        single-child link, parentless start and track end the run recorded, flagged
        ones first. review.json, cases.csv, cases.html and cases_img/ are written to
        output_dir and checked as a review; a sheet or manifest that is already there
        is never overwritten (docs/track-review.md).

        Example: bfs make-review-cases tracked/Denoised_Crop/P1_S0 preprocessed/Denoised_Crop/P1_S0 review
            --voxel-z-um 0.29 --voxel-xy-um 0.108 --image-pattern "*_C1_T*.tif"
        Then review in napari (bfs review-tracks review/review.json) or open
        review/cases.html in a browser. Use --html false to skip the page, and
        --segmentation <folder> to add the input segmentation masks as a layer.
        """
        from pathlib import Path

        from bfs2.visualization.track_review_cases import ReviewCasesRequest, make_review_cases

        result = make_review_cases(
            ReviewCasesRequest(
                Path(masks),
                Path(image),
                Path(output_dir),
                float(voxel_z_um),
                float(voxel_xy_um),
                str(image_pattern),
                str(tracker),
                Path(segmentation) if segmentation else None,
                str(html).strip().lower() not in {"false", "no", "off", "0"},  # Fire passes "--html false" as text
            )
        )
        kinds = ", ".join(f"{count} {kind}" for kind, count in sorted(result.case_types.items()))
        print(f"{result.cases} review cases ({kinds}): {result.cases_file}")
        print(f'Review them in napari: bfs review-tracks "{result.manifest}"')
        if result.page:
            print(f'Or in a browser: open "{result.page}"')
        return 0

    def review_sheets(
        self,
        index_csv: str,
        annotations_file: str,
        reviewer: str = "",
        raw_dir: str = "",
        mask_dir: str = "",
        voxel_z: float = 0.5,
        voxel_xy: float = 0.16,
        wait: bool = False,
    ) -> int | None:
        """Open the contact-sheet review window.

        Step through an exported sheet, correct classes with the same shortcuts
        the annotator uses, flag bad masks, and append the corrections to a NEW
        datetime-stamped annotation file. The original is never modified.

        Needs neither the raw data nor a GPU — the sheets and their index are
        self-contained.

        Parameters
        ----------
        index_csv : str
            contact_sheet_index.csv from an export.
        annotations_file : str
            Annotations JSON the corrections are appended to.
        reviewer : str, optional
            Recorded in the review sidecar.
        raw_dir, mask_dir : str, optional
            Enable the "open in napari" button, which shows the selected object
            as a volume with every other mask hidden. Reviewing works without them.
        voxel_z, voxel_xy : float, optional
            Voxel size for the napari view, in microns.
        wait : bool, optional
            Block until the window closes and return its exit code, instead of
            returning immediately with None.
        """
        from bfs2.visualization.sheet_review_launch import build_reviewer_command, launch_reviewer

        index_path = Path(index_csv).expanduser().resolve()
        annotations_path = Path(annotations_file).expanduser().resolve()
        for label, path in (("index CSV", index_path), ("annotations file", annotations_path)):
            if not path.exists():
                raise FileNotFoundError(f"No such {label}: {path}")

        cmd = build_reviewer_command(
            index_path,
            annotations_path,
            reviewer=reviewer,
            raw_dir=raw_dir or None,
            mask_dir=mask_dir or None,
            voxel_z=voxel_z,
            voxel_xy=voxel_xy,
        )
        print(f"Launching the sheet reviewer for {index_path}")
        result = launch_reviewer(cmd, wait=wait)
        # The exit code is the only signal a scripted `--wait` run has that the
        # reviewer failed; swallowing it makes a crash look like a clean close.
        # Narrowed by isinstance rather than by `wait`, because launch_reviewer's
        # return type depends on it and mypy cannot follow that from the flag.
        return result if isinstance(result, int) else None

    def make_labelfree_project(
        self,
        source_project: str,
        output_project: str,
        scene: str = "",
        timepoints: str = "",
        compartment: str = "nuclei",
        fl_source: str = "preprocessed",
        use_aligned: str = "auto",
        model_voxel_z_um: float = 0.0,
        temporal_context: int = 0,
        tracks_dir: str = "",
        dim_to_mean: float = 0.0,
        camera: str = "",
        dim_seed: str = "0",
        workers: int = 4,
    ) -> int:
        """Build a label-free training project from one position of a preprocessed time-lapse project.

        Writes the brightfield inputs and fluorescence targets of the chosen frames into output_project in the
        layout `bfs train_labelfree --project-dirs` reads, on the label-free model's z grid when
        --model-voxel-z-um is given. With --tracks-dir the tracked masks become the gold masks and every division
        becomes rows of classifier_predictions/track_divisions/predictions.csv, which mitotic oversampling and
        mitotic-centred crops read. With --dim-to-mean the brightfield is dimmed with a camera model first: a copy
        of the held-out frames for `bfs train_labelfree --holdout-copy-dirs`.

        Args:
            source_project: Preprocessed BFS project (brightfield in its raw folder, fluorescence in --fl-source).
            output_project: Project folder to write; it must not hold files yet.
            scene: The position's folder name, e.g. plate_S1. Blank = the project's only position.
            timepoints: Frames to write, e.g. "1-100" or "5,13-15,23". Blank = every frame with both channels.
            compartment: "nuclei" or "cell": which fluorescence channel is the target.
            fl_source: The target's folder: "raw", "preprocessed" or a folder name under preprocessed/, as for
                `bfs train_labelfree`.
            use_aligned: "auto", "aligned" or "unaligned", as for `bfs train_labelfree`.
            model_voxel_z_um: Z spacing in um the label-free model was trained at (e.g. 0.5). Inputs and targets
                are resampled linearly along z to it, masks by nearest neighbour, and the written project's
                voxel_z_um is set to it. 0 = keep the project's own z grid. Predict with lf_model_voxel_z_um
                set to the same value.
            temporal_context: Also write the brightfield of this many frames on each side of every timepoint
                (for `bfs train_labelfree --temporal-context`).
            tracks_dir: The position's tracked folder of the fluorescence channel (tracking_data.json and
                *_tracked.tif), e.g. <project>/tracked/<chain>_3d_flows_tracked/<scene>. Blank = no gold masks
                and no division table.
            dim_to_mean: Dim each brightfield frame to this mid-plane mean in camera counts, on the recorded grid
                and before any z resampling. 0 = leave it as recorded. Needs --camera.
            camera: "offset,gain,read_noise" of the camera that recorded the stacks: dark level in counts, counts
                per electron, read noise in counts. Measured values; there is no default.
            dim_seed: Seed of the dimming, one or more integers ("7" or "20261130,1"). The frame's timepoint is
                appended, so every frame has its own random stream and a rebuild gives the same files.
            workers: Files written at once. Dimming holds about 40 bytes per voxel of a stack while it runs, so
                lower this for very large stacks.
        """
        from .training.labelfree_timelapse_project import make_labelfree_project, parse_timepoints

        result = make_labelfree_project(
            source_project,
            output_project,
            scene=_fire_text(scene),
            timepoints=parse_timepoints(_fire_text(timepoints)),
            compartment=compartment,
            fl_source=fl_source,
            use_aligned=use_aligned,
            model_voxel_z_um=float(model_voxel_z_um) if model_voxel_z_um else None,
            temporal_context=int(temporal_context),
            tracks_dir=tracks_dir or None,
            dim_to_mean=float(dim_to_mean) if dim_to_mean else None,
            camera=_camera_option(camera),
            dim_seed=[int(v) for v in _comma_items(dim_seed)],
            workers=int(workers),
        )
        print(
            f"Label-free training project written to {result.output_dir}: position {result.scene}, "
            f"{result.n_targets} frame(s) with a target, {result.n_inputs} brightfield frame(s), "
            f"{result.n_masks} gold mask(s), {result.n_division_objects} division object(s). "
            f"Next: bfs train_labelfree --project-dirs {result.output_dir} ..."
        )
        return 0

    def make_train_crops(
        self,
        image_dir: str,
        mask_dir: str,
        output_dir: str,
        t_first: int = -1,
        t_last: int = -1,
        n: int = 48,
        voxel_z_um: float = 0.0,
        voxel_xy_um: float = 0.0,
        project: str = "",
        tracked: bool | None = None,
        lineage_csv: str = "",
        channel: int = -1,
        extra_channel_dir: str = "",
        extra_channel: int = -1,
        whole_frame_until: int = -1,
        max_objects: int = 6,
        prefix: str = "crop",
        seed: int = 20261013,
        clean: bool = True,
    ) -> int:
        """Cut candidate 3-D crops for Cellpose fine-tuning, and clean their contact spurs.

        Writes <stem>.tif / <stem>_masks.tif (the layout `bfs train` reads), the cleaning
        record <stem>_masks_removed.tif and candidates.csv into output_dir. Review them next
        with `bfs review_train_crops <output_dir>`.

        Args:
            image_dir: Folder of per-timepoint image TIFFs (the image the model will segment,
                e.g. the denoised nuclear channel), named with a _T<n> token.
            mask_dir: Folder of per-timepoint label masks, paired to images by timepoint.
            output_dir: Candidate folder to write.
            t_first: First frame, inclusive (-1 = no bound).
            t_last: Last frame, inclusive (-1 = no bound). Keep held-out test frames outside the range.
            n: Number of crops to pick.
            voxel_z_um: Z voxel size in um. 0 = read from --project.
            voxel_xy_um: XY voxel size in um. 0 = read from --project.
            project: BFS project folder whose processing_parameters.csv gives voxel_z_um/voxel_xy_um.
            tracked: Masks keep labels across frames, enabling the per-track volume screen
                (default: auto, true when every mask filename contains "_tracked").
            lineage_csv: Lineage table (track_id, parent_id, and first/last or timepoint) that
                marks dividing nuclei so division crops are guaranteed.
            channel: Keep only image files containing _C<channel>_ (-1 = all).
            extra_channel_dir: Folder of a second channel saved as <stem>_c1.tif, for review only
                (defaults to image_dir when only --extra-channel is given).
            extra_channel: Keep only second-channel files containing _C<extra_channel>_ (-1 = all).
            whole_frame_until: Frames up to this one are a single crop of every object (-1 = none).
            max_objects: Nuclei per sub-crop.
            prefix: Crop filename prefix.
            seed: Random seed of the pick.
            clean: Run contact-spur cleaning on every crop.
        """
        from .training.crop_candidates import make_crop_candidates, resolve_voxel_size

        voxel_size = resolve_voxel_size(voxel_z_um, voxel_xy_um, project)
        result = make_crop_candidates(
            image_dir,
            mask_dir,
            output_dir,
            voxel_size,
            t_first=None if t_first < 0 else t_first,
            t_last=None if t_last < 0 else t_last,
            n=n,
            tracked=tracked,
            lineage_csv=lineage_csv or None,
            channel=channel,
            extra_channel_dir=extra_channel_dir or None,
            extra_channel=extra_channel,
            whole_frame_until=whole_frame_until,
            max_objects=max_objects,
            prefix=prefix,
            seed=seed,
            clean=clean,
        )
        print(
            f"{result.n_crops} candidates written to {result.output_dir} "
            f"({result.n_passed_screen} of {result.n_screened} crops passed the volume screen). "
            f"Next: bfs review_train_crops {result.output_dir}"
        )
        return 0

    def review_train_crops(
        self,
        candidates_dir: str,
        voxel_z_um: float = 0.0,
        voxel_xy_um: float = 0.0,
        project: str = "",
    ) -> int:
        """Open the napari reviewer on a `bfs make_train_crops` folder: accept, reject or fix each crop.

        Keys: K accept, J reject, U unsure, N/H next/previous, W masks on/off; for the selected
        nucleus Shift-F grow, Shift-Z grow into this plane, Shift-N new nucleus at the last click,
        Shift-D shrink, G trim, Shift-G undo, Shift-S split, Shift-M merge, Q mark bad.
        Edits autosave to <stem>_masks_edited.tif; verdicts go to review.csv.

        Args:
            candidates_dir: Folder written by `bfs make_train_crops`.
            voxel_z_um: Z voxel size in um. 0 = the size recorded in candidates.csv, else --project.
            voxel_xy_um: XY voxel size in um. 0 = the size recorded in candidates.csv, else --project.
            project: BFS project folder whose processing_parameters.csv gives the voxel size.
        """
        from .training.crop_candidates import recorded_voxel_size, resolve_voxel_size
        from .visualization.training_crop_review import launch_crop_review

        folder = Path(candidates_dir).expanduser().resolve()
        if not (folder / "candidates.csv").exists():
            raise FileNotFoundError(f"No candidates.csv in {folder}: run `bfs make_train_crops` first.")
        explicit = voxel_z_um > 0 or voxel_xy_um > 0 or bool(project)  # one axis alone is refused below
        voxel_size = resolve_voxel_size(voxel_z_um, voxel_xy_um, project) if explicit else recorded_voxel_size(folder)
        launch_crop_review(folder, voxel_size)
        return 0

    def stage_train_crops(self, candidates_dir: str, output_dir: str) -> int:
        """Copy the ACCEPTED reviewed crops (edited masks preferred) into a new folder for `bfs train`.

        Writes <stem>.tif, <stem>_masks.tif and manifest.csv (sha256 of every file).

        Args:
            candidates_dir: Folder reviewed with `bfs review_train_crops`.
            output_dir: New or empty folder to stage into.
        """
        from .training.crop_candidates import recorded_voxel_size, stage_accepted_crops

        result = stage_accepted_crops(candidates_dir, output_dir)
        vz, vxy, _ = recorded_voxel_size(Path(candidates_dir))
        print(
            f"{result.n_crops} accepted crops ({result.n_nuclei} nuclei) staged in {result.output_dir}. Train with:\n"
            f"  bfs train --dataset-dirs {result.output_dir} --planes YX,YZ,XZ "
            f"--anisotropy {vz / vxy:g} --min-objects-per-slice 1"
        )
        return 0

    def info(self) -> None:
        """Show BFS2 version and system information."""
        from . import __version__
        from .io.manifest import get_environment_info, get_gpu_info

        env_info = get_environment_info()
        gpu_info = get_gpu_info()

        print(f"\nBFS2 v{__version__}")
        print(f"{'=' * 40}")
        print(f"Python: {env_info['python_version'].split()[0]}")
        print(f"Platform: {env_info['platform']}")
        print(f"Hostname: {env_info['hostname']}")
        print()
        print("GPU:")
        if gpu_info["available"]:
            print("  Available: Yes")
            print(f"  Name: {gpu_info['name']}")
            print(f"  Memory: {gpu_info['memory_gb']:.1f} GB")
            if gpu_info["cuda_version"]:
                print(f"  CUDA: {gpu_info['cuda_version']}")
        else:
            print("  Available: No (CuPy not installed)")

    def version(self) -> None:
        """Show BFS2 version."""
        from . import __version__

        print(f"bfs2 {__version__}")

    def presets(self, apply: str = "", params_csv: str = "") -> None:
        """List presets, or apply one to a parameters file.

        A preset is a recipe (settings saved from a successful run) that the user validated
        in the Claude window and that has since run cleanly: at least ``min_runs_ok`` runs ok
        and no failures, set under ``preset`` in the recipe store's ``config.json``
        (``BFS_MEMORY_DIR``, default ``~/.bfs/memory``). Applying one writes its processing
        settings and ``recipe_id`` into the CSV, keeping a backup; the input, channel roles,
        calibration and crop box stay as they are. Run ``bfs batch`` as usual afterwards: the
        OME-Zarr outputs record the recipe and any setting changed since.

        Examples:
            bfs presets
            bfs presets --apply lumenoid_40x --params-csv project/configs/processing_parameters.csv
        """
        from .recipes import MemoryStore

        store = MemoryStore()
        if apply:
            if not params_csv:
                raise ValueError("--apply needs --params-csv, the parameters file to write the preset into.")
            if apply not in {p["recipe_id"] for p in store.presets()}:
                raise ValueError(f"{apply!r} is not a preset. Run `bfs presets` to list them.")
            changed = store.apply_to_params_csv(apply, params_csv)
            print(f"Applied preset {apply} to {params_csv}: {len(changed)} setting(s) changed.")
            for name in changed:
                print(f"  {name}")
            return
        presets = store.presets()
        print(f"\nPresets in {store.root}")
        if not presets:
            print("  None yet: a recipe becomes a preset once it is validated and has run cleanly.")
            return
        for preset in presets:
            stats = preset["validation"]
            print(f"  {preset['recipe_id']}: {preset['data']}")
            print(f"    {stats['n_runs_ok']} run(s) ok, last ok {stats['last_ok']}. {preset['notes']}".rstrip())
            if preset["warning"]:
                print(f"    Warning: {preset['warning']}")

    def assistant_mcp(self, project: str, params_csv: str = "") -> None:
        """Serve the Claude assistant's ``bfs_*`` tools over stdio for one project.

        The GUI's Claude window starts these tools itself. This command gives a Claude Code
        session the same tools, e.g. on a workstation authoring the workflow recipes. Every run
        the session starts is logged, with its QC, in the recipe store, where it can become a
        recipe. Register it once:

            claude mcp add bfs -- bfs assistant_mcp --project /path/to/project

        ``params_csv`` defaults to ``<project>/configs/processing_parameters.csv``, which must exist
        (``bfs recipes prepare`` or the GUI's Save makes it). Parameter changes are applied to that
        file as the GUI applies them with auto-apply on.
        """
        from .ui.assistant.server import create_server
        from .ui.assistant.session import AssistantSession
        from .ui.assistant.tools import AssistantTools

        root = Path(project).expanduser().resolve()
        csv = Path(params_csv).expanduser().resolve() if params_csv else root / "configs" / "processing_parameters.csv"
        if not csv.is_file():
            raise ValueError(f"No parameters file at {csv}. Run `bfs recipes prepare` or save one from the GUI first.")
        create_server(AssistantTools(AssistantSession(root, csv))).run("stdio")

    def formats(self) -> None:
        """Show which microscope formats this install can read."""
        from .io.formats import (
            NATIVE_EXTENSIONS,
            PLUGIN_EXTENSIONS,
            describe_installed_plugins,
            missing_plugin_hint,
        )

        print("\nSupported input formats")
        print("=" * 40)
        print("Native (no reader plugin needed):")
        print(f"  {', '.join(sorted(NATIVE_EXTENSIONS))}")
        print("  directories: folder-of-TIFFs, .zarr / .ome.zarr stores")

        available: dict[str, list[str]] = {}
        missing: dict[str, list[str]] = {}
        for ext, target in sorted(PLUGIN_EXTENSIONS.items()):
            bucket = missing if missing_plugin_hint(ext) else available
            bucket.setdefault(target, []).append(ext)

        if available:
            print("\nPlugin-backed (installed):")
            for target, exts in sorted(available.items()):
                print(f"  {target}: {', '.join(exts)}")
        if missing:
            print("\nPlugin-backed (NOT installed):")
            for target, exts in sorted(missing.items()):
                print(f"  {target}: {', '.join(exts)}")
                print(f"    enable with: pip install '{target}'")

        plugins = describe_installed_plugins()
        print("\nInstalled bioio reader plugins:")
        if plugins:
            # plugin_exts: `exts` above is a list[str] from the extras maps,
            # while describe_installed_plugins yields tuples.
            for name, ver, plugin_exts in plugins:
                print(f"  {name} {ver} -> {', '.join(plugin_exts)}")
        else:
            print("  (none detected - is bioio installed?)")

        if any(t == "bfs2[bioformats]" for t in missing):
            print(
                "\nNote: bfs2[bioformats] is GPL-licensed and downloads a Java\n"
                "runtime plus the Bio-Formats jars on first use, so its first\n"
                "read needs network access."
            )

    @staticmethod
    def _saved_timing_rows(csv_path: Path) -> list[dict[str, str]] | None:
        """Rows of a CSV previously written by ``--output-csv``, or None for a file list.

        Re-reading a saved run is what makes the report cheap to iterate on: the
        profiling itself is one network round-trip per file, which over a share
        or S3 is the entire cost.
        """
        import csv

        from .io.timing_report import looks_like_timing_rows

        try:
            with open(csv_path, newline="", encoding="utf-8-sig") as fh:
                reader = csv.DictReader(fh)
                if not looks_like_timing_rows(reader.fieldnames):
                    return None
                return list(reader)
        except OSError:
            # Let the file-list path report the read failure with its own message.
            return None

    @staticmethod
    def _timing_targets_from_filelist(csv_path: Path, path_column: str = "") -> list[str]:
        """Profilable paths from a BFS file list or an FMS manifest.

        Each row is read from the fastest source it has: the VAST mount path when
        present, else the S3/https URL. A manifest carries both, and FMS leaves
        the local path empty for files that never materialized on ``/allen``, so
        the fallback is per row -- some rows come off the share while others in
        the same manifest stream.

        Honors the file list's ``selected`` column when present, matching what
        the pipeline stages do, and deduplicates while preserving order: a BFS
        file list holds one row per *scene*, so the same file appears many times
        and would otherwise be profiled once per row.

        Paths are returned as strings, never ``Path``: a manifest's paths are
        typically ``https://`` or ``s3://`` URLs, and ``Path`` collapses their
        ``//`` into ``/``.

        Raises:
            ValueError: If no usable path column is present.
        """
        import pandas as pd

        from .io.timelapse_timing import SUPPORTED_SUFFIXES
        from .utils.path_utils import looks_like_vast_path, normalize_vast_path
        from .utils.scene_selection import coerce_bool_series, resolve_path_columns

        frame = pd.read_csv(csv_path)
        columns = resolve_path_columns(frame.columns, path_column)
        if "selected" in frame.columns:
            frame = frame[coerce_bool_series(frame["selected"])]

        targets: list[str] = []
        seen: set[str] = set()
        used: dict[str, int] = {}
        unsupported = 0

        for row in frame[columns].itertuples(index=False):
            for column, value in zip(columns, row, strict=True):
                text = "" if value is None or pd.isna(value) else str(value).strip()
                if not text:
                    continue
                if Path(text).suffix.lower() not in SUPPORTED_SUFFIXES:
                    unsupported += 1
                    continue
                # A manifest writes the share path posix-style (/allen/...), which
                # resolves nowhere on Windows; the UNC form (\\allen\...) does.
                if looks_like_vast_path(text):
                    text = normalize_vast_path(text, "unc" if sys.platform.startswith("win") else "posix")
                if text not in seen:
                    seen.add(text)
                    targets.append(text)
                    used[column] = used.get(column, 0) + 1
                break

        sources = ", ".join(f"{count} from {column!r}" for column, count in used.items())
        print(f"{csv_path.name}: {len(targets)} file(s) to profile" + (f" ({sources})" if sources else ""))
        if unsupported:
            print(f"  skipped {unsupported} row(s) whose path is not {' or '.join(SUPPORTED_SUFFIXES)}")
        return targets

    def denoise_profile(
        self,
        project: str,
        scope: str = "",
        project_roots: str = "",
        scenes: str = "",
        timepoints: str = "",
        reference: str = "",
        anchor: str = "",
        anchor_pct: float | None = None,
        shared_json: str = "",
        dry_run: bool = False,
    ) -> int:
        """Profile plates for cross-project denoise normalisation and write each plate's constant recast.

        Samples the scenes of one project (or of every project in ``--project-roots``), denoises
        the sampled timepoints with Cellpose 3 at the plate's raw_max, and matches every plate to
        the reference: its background maps to 0 and its signal anchor to where the reference's
        anchor lands. Each plate's ``const_ch{N}_raw_max/out_min/out_max`` is written into its own
        ``configs/processing_parameters.csv`` (constant denoise mode then uses them), and one
        shared JSON records every plate's statistics, the reference, the samples and the code
        version. Unset options come from the project's ``denoise_profile_*`` rows.

        Args:
            project: Project root (its CSV supplies the defaults; scope filelist/scenes profiles it).
            scope: filelist, scenes or projects.
            project_roots: ';'-separated project roots for scope=projects.
            scenes: Scene indices for scope=scenes, e.g. 0-11.
            timepoints: first, or N timepoints spread across each time-lapse.
            reference: A project root, or median (default: the first root).
            anchor: percentile, or control (each plate's denoise_profile_control_scenes).
            anchor_pct: Percentile of the debris-masked foreground used as the anchor.
            shared_json: Where the shared report goes.
            dry_run: Profile and write the JSON, but leave every processing CSV unchanged.

        Examples:
            bfs denoise_profile D:\\plates\\P1
            bfs denoise_profile D:\\plates\\P1 --scope projects --project-roots "D:\\plates\\P1;D:\\plates\\P2" --reference median
        """
        from bfs2.api import run_denoise_profile
        from bfs2.preprocessing.denoise_profile import profile_request_from_params

        request = profile_request_from_params(
            Path(project),
            scope=scope or None,
            project_roots=[Path(p.strip()) for p in project_roots.split(";") if p.strip()] or None,
            scenes=scenes or None,
            timepoints=timepoints or None,
            reference=reference or None,
            anchor=anchor or None,
            anchor_pct=anchor_pct,
            shared_json=Path(shared_json) if shared_json else None,
            write_csv=not dry_run,
        )
        result = run_denoise_profile(request)
        if not result.success:
            print(f"Denoise profile failed: {result.error_message}")
            return 1
        for row in result.plates:
            print(
                f"{row['plate']} C{row['channel']}{' (reference)' if row['reference'] else ''}: raw_max={row['raw_max']} "
                f"out_min={row['out_min']:.5g} out_max={row['out_max']:.5g} clip<={row['clip_fraction_max']:.3%}"
                + (f"  [{row['flags']}]" if row["flags"] else "")
            )
        for warning in result.warnings:
            print(f"WARNING: {warning}")
        print(f"Report: {result.json_path}")
        return 0

    # --- interactive Data Viewer (P3-10)
    def data_viewer(
        self,
        project: str = "",
        project_roots: str | Sequence[str] = "",
        workspace: str = "",
        chain: str = "",
        mode: str = "auto",
        port: int = 0,
        debug: bool = False,
    ) -> int:
        """Open the interactive Data Viewer on one project, on several projects compared, or on a saved workspace.

        Several projects open as one table with a ``dataset_id`` column: a Projects
        selector in the rail, scenes listed as ``<project> :: S0``, a Dataset colour and
        the Batch QC drawer preset to them. A comparison writes nothing into the
        projects: CSV feature tables are read through parquet copies under
        ~/.bfs2/cache/data_viewer/batch_qc, and the viewer's presets and logs go to
        ~/.bfs2/data_viewer/workspaces/<name>.

        Args:
            project: The project folder to open.
            project_roots: ';'-separated project folders to compare instead.
            workspace: A saved workspace (its name, or the path of its workspace.json) instead.
            chain: Preprocessing chain the compared projects' features tables are read on
                (e.g. BROffsetCorrected_Crop); default: one every project has, non-denoised first.
            mode: View mode (auto, tracking, timelapse, plate or single).
            port: Serve on this port (default: a free one).
            debug: Dash dev tools and verbose logging.

        Examples:
            bfs data_viewer D:\\plates\\P1
            bfs data_viewer --project_roots "D:\\plates\\P1;D:\\plates\\P2;D:\\plates\\P3" --chain BROffsetCorrected_Crop
            bfs data_viewer --workspace laser-series
        """
        import uuid

        from bfs2.ui.dashboard.launch import main as launch_main

        try:
            argv = _data_viewer_argv(
                project,
                project_roots,
                workspace,
                chain=chain,
                mode=mode,
                session_id=uuid.uuid4().hex,
                port=port,
                debug=debug,
            )
        except ValueError as e:
            print(f"Error: {e}")
            return 1
        return launch_main(argv)

    # --- profiling (W6)
    def profile(self, project: str, params_csv: str = "", verbose: bool = False, **overrides: Any) -> int:
        """Build well-level profiles and score retrieval (PNSB / PNSBW / NSCB) from a project's features.

        Reads ``<project>/features/features.parquet`` (or ``prof_feature_table``), aggregates objects to
        sites and wells, runs the listed batch corrections in the paper's order (Abdelmoula et al.,
        Nature Methods 2026), scores the copairs retrieval tasks and writes 2-D maps. Every table goes to
        ``<project>/profiling/`` with ``profiling_manifest.json``. Settings come from the project's
        ``prof_*`` rows (``--params_csv``, default ``<project>/configs/processing_parameters.csv``);
        any ``--prof_<name>=<value>`` flag overrides its row for this run only.

        Args:
            project: Project root (holds features/ and receives profiling/).
            params_csv: Parameter CSV (default: the project's configs/processing_parameters.csv, if any).
            verbose: Show detailed output.
            **overrides: prof_* parameters, e.g. --prof_feature_families=cp,gpu --prof_corrections=mad.

        Examples:
            bfs profile E:\\cellpainting\\plate1
            bfs profile E:\\cellpainting\\plate1 --prof_feature_families=emb --prof_corrections=sphering,mad,harmony
        """
        from bfs2.adapters.params_adapter import params_to_profiling_request
        from bfs2.api import run_profiling

        root = Path(project).resolve()
        csv_path = Path(params_csv) if params_csv else root / "configs" / "processing_parameters.csv"
        params: dict[str, str] = {}
        if params_csv or csv_path.exists():
            params = {k: str(v) for k, v in load_params_csv(csv_path).items()}
        unknown = sorted(k for k in overrides if not k.startswith("prof_"))
        if unknown:
            print(f"Error: unknown option(s) {unknown}; only prof_* parameters can be overridden here")
            return 1
        for key, value in overrides.items():
            # Fire hands back "a,b" as a tuple; the CSV cell is comma-separated text.
            params[key] = ",".join(map(str, value)) if isinstance(value, (list, tuple)) else str(value)

        request = params_to_profiling_request(params, root)
        print(f"Profiling: {request.feature_table or root / 'features'}")
        result = run_profiling(
            request, progress_callback=_progress_callback if verbose else None, output_callback=print
        )
        if not result.success:
            print(f"Profiling failed: {result.error_message}")
            return 1
        print(f"{result.n_profiles} profiles, {result.n_features} features -> {result.output_dir}")
        return 0

    # --- end profiling (W6)

    # --- batch-effect QC report and batch correction (P3-13)
    def qc_report(
        self,
        project: str,
        project_roots: str | Sequence[str] = "",
        output_dir: str = "",
        params_csv: str = "",
        verbose: bool = False,
        **overrides: Any,
    ) -> int:
        """Write a batch-effect QC report over one or more projects (HTML, JSON and CSV tables).

        Grades how much each feature group (per-channel intensity, morphology, density) differs
        between batches, with effect sizes and the cut-off next to every grade, separates technical
        shifts from biology using bridge wells, tries the candidate corrections on a sample, and
        recommends one with the exact ``bfs batch_correct`` command. The batch is, by default, the
        harvested instrument + acquisition date, else one batch per project, and per scene for a
        single project. The projects' input tables are never changed: parquet copies of CSV tables
        are cached under ~/.bfs2/cache/data_viewer/batch_qc, and the only thing written into a
        project is the report folder under the default ``--output_dir`` (<first project>/qc_reports).

        Settings come from the project's ``qc_*`` rows (``--params_csv``, default
        ``<project>/configs/processing_parameters.csv``); any ``--qc_<name>=<value>`` flag overrides
        its row for this run only.

        Args:
            project: Project root; its CSV supplies the qc_* settings, and it is the only project
                unless --project_roots is given.
            project_roots: ';'-separated project roots to compare (default: just the project).
            output_dir: Where the report folder goes (default: <first project>/qc_reports).
            params_csv: Parameter CSV (default: the project's configs/processing_parameters.csv, if any).
            verbose: Show progress.
            **overrides: qc_* parameters, e.g. --qc_chain=BROffsetCorrected_Crop --qc_batch_columns=dataset_id.

        Examples:
            bfs qc_report D:\\plates\\P1
            bfs qc_report D:\\plates\\P1 --project_roots "D:\\plates\\P1;D:\\plates\\P2" --qc_chain BROffsetCorrected_Crop --output_dir D:\\reports
        """
        from bfs2.adapters.params_adapter import params_to_qc_report_request
        from bfs2.api import run_qc_report

        root = Path(project).resolve()
        params = self._qc_params(root, params_csv, overrides)
        if params is None:
            return 1
        roots = [r.resolve() for r in _project_roots_arg(project_roots)] or [root]
        try:
            request = params_to_qc_report_request(params, roots, Path(output_dir).resolve() if output_dir else None)
        except ValueError as e:
            print(f"Error: {e}")
            return 1
        print(f"QC report over {len(roots)} project(s) -> {request.output_dir}")
        result = run_qc_report(
            request, progress_callback=_progress_callback if verbose else None, output_callback=print
        )
        if not result.success:
            print(f"QC report failed: {result.error_message}")
            return 1
        print(
            f"{result.n_batches} batches, {result.n_objects:,} objects, {result.n_features_scored} features scored; "
            f"overall {result.overall_grade}" + (f" ({result.overall_group})" if result.overall_group else "")
        )
        if result.batch_classifier_balanced_accuracy is not None and result.chance_accuracy is not None:
            print(
                f"Batch classifier balanced accuracy {result.batch_classifier_balanced_accuracy:.2f} "
                f"(chance {result.chance_accuracy:.2f})"
            )
        top = next((r for r in result.recommendations if r.get("action_kind") != "none"), None)
        if top is not None:
            print(f"Top recommendation: {top['title']}")
            if top.get("cli"):
                from bfs2.analytics.batch_qc.recommend import command_shell_label

                # On its own line, so the command line still pastes as printed.
                shell = command_shell_label(top["cli"])
                if shell:
                    print(f"  {shell}:")
                print(f"  {top['cli']}")
        if result.warnings:
            print(f"{len(result.warnings)} warning(s); see the report's summary.")
        for section, why in result.skipped_sections.items():
            print(f"Skipped {section}: {why}")
        print(f"Report: {result.html_path or result.output_dir}")
        return 0

    @staticmethod
    def _qc_params(root: Path, params_csv: str, overrides: dict[str, Any]) -> dict[str, str] | None:
        """The project's qc_* settings with ``--qc_*`` overrides applied; None (after printing why) on a bad flag."""
        csv_path = Path(params_csv) if params_csv else root / "configs" / "processing_parameters.csv"
        params: dict[str, str] = {}
        if params_csv or csv_path.exists():
            params = {k: str(v) for k, v in load_params_csv(csv_path).items()}
        unknown = sorted(k for k in overrides if not k.startswith("qc_"))
        if unknown:
            print(f"Error: unknown option(s) {unknown}; only qc_* parameters can be overridden here")
            return None
        for key, value in overrides.items():
            # Fire hands back "a,b" as a tuple; the CSV cell is comma-separated text.
            params[key] = ",".join(map(str, value)) if isinstance(value, (list, tuple)) else str(value)
        return params

    def batch_correct(
        self,
        project_roots: str | Sequence[str],
        method: str = "robust_z",
        group: str = "",
        exclude_columns: str | Sequence[str] = "",
        batch_column: str | Sequence[str] = "auto",
        batch_map: str = "",
        chain: str = "",
        feature_families: str | Sequence[str] = "all",
        control_column: str = "",
        control_label: str = "",
        covariates: str | Sequence[str] = "",
        reference_batch: str = "",
        predictions_name: str = "",
        workspace: str = "default",
        output_dir: str = "",
        verbose: bool = False,
    ) -> int:
        """Write a batch-corrected copy of one or more projects' features (parquet + provenance.json).

        The usual input is the command a ``bfs qc_report`` recommendation prints. The corrected table
        is for the Data Viewer and the QC report: it is written to
        ``<output_dir>/<timestamp>_<method>/features_corrected.parquet`` (default output_dir
        ``~/.bfs2/data_viewer/workspaces/<workspace>/batch_corrected``), never into a project's
        features/, with every loaded column and the batch-effect metrics before and after.

        Args:
            project_roots: ';'-separated project roots.
            method: robust_z, control_robust_z, ratio_median, ratio_control, quantile, combat, sphering
                or harmony (GPL, needs bfs2[harmony]).
            group: Correct only this QC feature group, e.g. intensity:C1 (default: every feature column).
            exclude_columns: Columns left uncorrected (comma-separated), e.g. the zero-inflated ones a
                qc_report recommendation names.
            batch_column: The batch: a column, columns joined with '+' (Metadata_Instrument+Metadata_AcquisitionDate),
                or auto (as in bfs qc_report).
            batch_map: CSV of project,batch grouping projects into batches (with batch_column=auto).
            chain: Preprocessing chain of the features table to read in every project.
            feature_families: gpu, cp, emb, emb:<model> (comma-separated) or all.
            control_column: Column marking negative-control rows (control-based methods).
            control_label: Value of control_column on negative-control rows.
            covariates: Biology columns ComBat protects (comma-separated; combat only).
            reference_batch: Batch the others are matched to (default: the method decides).
            predictions_name: Classifier run whose predicted_class is read (covariate).
            workspace: Viewer workspace whose folder holds the default output_dir.
            output_dir: Folder for the run folder (never inside a project's features/).
            verbose: Show progress.

        Examples:
            bfs batch_correct "D:\\plates\\P1;D:\\plates\\P2" --method quantile --group intensity:C0 --chain BROffsetCorrected_Crop
            bfs batch_correct "D:\\plates\\P1;D:\\plates\\P2" --method robust_z --group intensity:C0 --exclude_columns cp_Intensity_MinIntensity_C0_nuclei
        """
        from bfs2.api import run_batch_correct
        from bfs2.types import BatchCorrectionRequest
        from bfs2.types.requests import CORRECTION_METHODS

        roots = _project_roots_arg(project_roots)
        extra: dict[str, Any] = {"output_dir": Path(output_dir).resolve()} if output_dir else {}
        try:
            request = BatchCorrectionRequest(
                project_roots=[r.resolve() for r in roots],
                method=as_literal(method, CORRECTION_METHODS, field="method"),
                chain=_fire_text(chain),
                predictions_name=_fire_text(predictions_name),
                # The report names a combined batch "a+b"; either separator lists its columns.
                batch_columns=tuple(p for item in _comma_items(batch_column) for p in item.split("+") if p)
                or ("auto",),
                batch_map=Path(batch_map).resolve() if batch_map else None,
                feature_families=tuple(_comma_items(feature_families)) or ("all",),
                group=_fire_text(group),
                exclude_columns=tuple(_comma_items(exclude_columns)),
                control_column=_fire_text(control_column),
                control_label=_fire_text(control_label),
                covariates=tuple(_comma_items(covariates)),
                reference_batch=_fire_text(reference_batch),
                workspace=_fire_text(workspace),
                **extra,
            )
        except ValueError as e:
            print(f"Error: {e}")
            return 1
        result = run_batch_correct(
            request,
            progress_callback=_progress_callback if verbose else None,
            output_callback=print,
        )
        if not result.success:
            print(f"Batch correction failed: {result.error_message}")
            return 1
        print(f"{result.method}: {result.n_features_corrected} column(s) corrected over {result.n_rows:,} rows")
        for warning in result.warnings:
            print(f"WARNING: {warning}")
        print(f"Corrected table: {result.corrected_path}")
        print(f"Provenance: {result.provenance_path}")
        return 0

    # --- end batch-effect QC report and batch correction (P3-13)

    def classifier_benchmark(
        self,
        annotations: str,
        features: str,
        feature_sets: str | Sequence[str] = "gpu+cp",
        output_dir: str = "classifier_benchmark",
        gold_model: str = "",
        extra_tables: str | Sequence[str] = "",
        merge_classes: str | Sequence[str] = "",
        model_type: str = "random_forest",
        folds: int = 5,
        repeats: int = 5,
        seed: int = 0,
        n_bootstrap: int = 10000,
        train_fractions: str | float | Sequence[float] = "1.0",
    ) -> int:
        """Score feature sets head to head on annotated objects, with identical scene-grouped folds.

        Every set is scored on the same ``repeats`` x ``folds`` stratified folds grouped by
        ``scene_id`` (a scene is never split across train and test) by ``model_type`` (the gold
        model's hyperparameters when ``--gold_model`` is given), a logistic-regression linear probe
        and a kNN (k=10, cosine). Writes summary.csv, folds.csv, pairwise.csv (paired per-fold
        differences with corrected resampled-t 95% CIs and p, bootstrap CIs for reference, McNemar),
        predictions.parquet, confusion_<set>.png and report.md.

        Args:
            annotations: Annotation JSON keyed (scene_id, timepoint, object_id).
            features: Feature table (CSV or parquet) with those key columns.
            feature_sets: Comma-separated sets: gpu, cp, emb, emb:<model>, all, gold, or a+b unions.
            output_dir: Folder that receives the tables, plots and report.
            gold_model: Gold classifier pickle; required for the 'gold' set.
            extra_tables: Comma-separated CSV/parquet tables joined on the key (e.g. embeddings).
            merge_classes: 'default' (interphase / mitotic / apoptotic) or 'class=coarse,...'.
            model_type: ClassifierTrainer model scored next to the linear probe and kNN.
            folds: Scene-grouped folds per repeat.
            repeats: Repeats, each reshuffled with seed + repeat.
            seed: Base random seed.
            n_bootstrap: Bootstrap resamples for the confidence intervals.
            train_fractions: Comma-separated fractions of each training fold's scenes to train on
                (label-efficiency curve). Whole scenes, kept to the fold's class mix; the test folds
                never change, so fractions are paired. Adds train_fraction columns and one report
                section per fraction; the default 1.0 writes exactly what a run without it did.

        Examples:
            bfs classifier-benchmark annotations.json features.csv --feature_sets=gold,gpu,cp,gpu+cp,all --gold_model=rf.pkl
            bfs classifier-benchmark annotations.json features.csv --feature_sets=gpu+cp,emb:celldino3d_mitotic_v1 --extra_tables=embeddings_trained.parquet --merge_classes=default
            bfs classifier-benchmark annotations.json features.csv --feature_sets=gpu+cp,emb:celldino3d_mitotic_v1 --extra_tables=embeddings_trained.parquet --train_fractions=0.1,0.25,0.5,1.0
        """
        from bfs2.classification.benchmark import run_classifier_benchmark

        def names(value: str | Sequence[str] | bool | None) -> list[str]:
            # Fire hands back "a,b" as a tuple, and None/False/True as Python values.
            if value is None or value is False:
                return []
            if isinstance(value, bool):
                return [str(value)]
            text = value if isinstance(value, str) else ",".join(map(str, value))
            return [item.strip() for item in text.split(",") if item.strip()]

        try:
            result = run_classifier_benchmark(
                annotations,
                features,
                feature_sets=names(feature_sets),
                model_type=model_type,
                folds=int(folds),
                repeats=int(repeats),
                seed=int(seed),
                extra_tables=names(extra_tables),
                merge_classes=",".join(names(merge_classes)) or None,
                out_dir=output_dir,
                gold_model=gold_model or None,
                n_bootstrap=int(n_bootstrap),
                train_fractions=train_fractions,
            )
        except (ValueError, FileNotFoundError, ImportError) as exc:
            print(f"Error: {exc}")
            return 1
        print(
            f"{result.n_objects} objects over {result.n_scenes} scenes, {len(result.feature_sets)} feature sets "
            f"-> {result.out_dir / 'report.md'}"
        )
        return 0

    def profile_timing(
        self,
        input_path: str,
        scene: str = "0",
        output_csv: str = "",
        path_column: str = "",
        report_html: str = "",
    ) -> None:
        """Measure the actual interval between timepoints in ND2 and CZI timelapses.

        Reads the acquisition times the microscope software recorded per frame
        (ND2 ``CustomData|AcqTimesCache!``) or per subblock (CZI
        ``METADATA/Tags/AcquisitionTime``) and compares them to the interval the
        file's metadata declares, which is only the interval the acquisition was
        *configured* with. Metadata-only: no pixel data is read.

        Args:
            input_path: An ``.nd2`` or ``.czi`` file, a directory to scan for both,
                a ``.csv`` file list / FMS manifest whose path column names them, or a
                CSV previously written by ``--output-csv``, which is re-read instead of
                re-profiling the files.
            scene: Scene index, a comma-separated list, or ``all``.
            output_csv: Optional path to write per-timepoint rows for all profiled files.
            path_column: Pin a CSV run to one path column. By default each row is
                read from the fastest source it has -- the VAST mount path
                (``File Path (Local VAST)`` / ``local_path``) when present, else
                scene_path/path/file_path/input_path, else ``cloud_path`` -- so a
                manifest whose rows have both reads off the share rather than S3.
            report_html: Optional path to write a standalone HTML report with plots of
                interval over time, drift across the cohort, and measured vs declared.

        Examples:
            bfs profile-timing experiment.nd2
            bfs profile-timing experiment.czi --scene all
            bfs profile-timing D:\\Timelapses --output-csv timing.csv
            bfs profile-timing manifest.csv --output-csv timing.csv
            bfs profile-timing manifest.csv --path-column "File Path (Local VAST)"
            bfs profile-timing manifest.csv --output-csv timing.csv --report-html timing.html
            bfs profile-timing timing.csv --report-html timing.html
        """
        import csv

        from .io.timelapse_timing import (
            SUPPORTED_SUFFIXES,
            format_profile_report,
            profile_rows,
            profile_timing,
            scene_indices,
        )
        from .io.timing_report import profiles_from_rows, write_report_html

        path = Path(input_path)
        # Targets stay strings: a remote path must never round-trip through Path,
        # which collapses the "//" in "https://host/key" to "https:/host/key".
        if path.suffix.lower() == ".csv":
            saved = self._saved_timing_rows(path)
            if saved is not None:
                profiles = profiles_from_rows(saved)
                print(f"{path.name}: {len(profiles)} saved profile(s); rendering without re-reading the files")
                for profile in profiles:
                    print()
                    print(format_profile_report(profile))
                if report_html:
                    written = write_report_html(profiles, Path(report_html), title=f"Timelapse timing: {path.stem}")
                    print(f"\nWrote report to {written}")
                return
            try:
                files = self._timing_targets_from_filelist(path, path_column)
            except (ValueError, OSError) as e:
                print(f"{path.name}: {e}")
                return
            if not files:
                print(f"{path.name}: no {' or '.join(SUPPORTED_SUFFIXES)} paths to profile")
                return
        elif path.is_dir():
            files = [str(p) for p in sorted(path.rglob("*")) if p.suffix.lower() in SUPPORTED_SUFFIXES]
            if not files:
                print(f"No {' or '.join(SUPPORTED_SUFFIXES)} files found under {path}")
                return
        else:
            if path.suffix.lower() not in SUPPORTED_SUFFIXES:
                # Name the formats up front: timing lives in format-specific
                # records, so anything else fails deep inside a parser with an
                # error that mentions none of this.
                print(
                    f"{path.name}: profile-timing reads {' and '.join(SUPPORTED_SUFFIXES)} files "
                    f"or a .csv file list; {path.suffix or 'this file'} is not supported"
                )
                return
            files = [input_path]

        # `_parse_scene_indices` answers None both for "all" and for a value it
        # could not parse, so a typo would silently profile every scene instead
        # of the one asked for.
        requested = str(scene).strip()
        if requested and requested.lower() != "all" and self._parse_scene_indices(requested) is None:
            print(f"Could not read --scene {scene!r}; expected a scene index, a comma-separated list, or 'all'")
            return

        rows: list[dict[str, object]] = []
        profiles = []
        for file_path in files:
            name = Path(file_path).name
            try:
                # The indices a file holds, not a count: a split multi-position
                # acquisition keeps each scene's original index, so its 22nd file
                # holds scene 21 alone and range(1) would ask it for scene 0.
                present = scene_indices(file_path)
                # requested_indices: `requested` holds the raw scene STRING
                # earlier in this class.
                requested_indices = self._parse_scene_indices(scene)
                if requested_indices is None:
                    requested_indices = present
                for scene_index in requested_indices:
                    if scene_index not in present:
                        print(f"{name}: scene {scene_index} not present (file holds {present}); skipping")
                        continue
                    profile = profile_timing(file_path, scene=scene_index)
                    if profile is None:
                        print(f"{name}: no per-frame acquisition times recorded; cannot profile")
                        continue
                    print()
                    print(format_profile_report(profile))
                    rows.extend(profile_rows(profile))
                    profiles.append(profile)
            except Exception as e:
                # Name the exception type: an unreachable remote path surfaces as
                # a FileNotFoundError whose message is just the URL, which alone
                # reads like the profiler simply printed the path back.
                print(f"{name}: failed to profile ({type(e).__name__}: {e})")

        if output_csv and rows:
            csv_path = Path(output_csv)
            csv_path.parent.mkdir(parents=True, exist_ok=True)
            with open(csv_path, "w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)
            print(f"\nWrote {len(rows)} timepoint rows to {csv_path}")

        if report_html and profiles:
            written = write_report_html(profiles, Path(report_html), title=f"Timelapse timing: {path.stem}")
            print(f"\nWrote report to {written}")

    def luxar_tracks(
        self,
        tracking_json: str,
        output_path: str,
        voxel_xy_um: float | None = None,
        voxel_z_um: float | None = None,
        space: str = "voxel",
        timepoints: str = "",
    ) -> None:
        """Write a tracking_data.json as a geff store laid out for a luxar scene.

        A luxar time-lapse stacks one splat fit per timepoint in frame order, so
        node ``t`` here is the frame index, not the acquisition timepoint BFS
        reads from file names (``_T0100`` is t=100 everywhere else in BFS). The
        source timepoint is kept as the ``timepoint`` node property.

        Args:
            tracking_json: A ``tracking_data.json`` written by ``bfs track``.
            output_path: Destination store, conventionally ``tracks.geff``.
            voxel_xy_um: XY voxel size in micrometers.
            voxel_z_um: Z voxel size in micrometers.
            space: ``voxel`` (default) keeps voxel coordinates and records the voxel
                size as each axis' scale, matching luxar fits made in voxel space
                (the ``luxar gsplat fit`` / ``batch-fit`` default). ``physical``
                writes micrometers, matching ``batch-fit --physical``; it needs
                both voxel sizes.
            timepoints: The timepoints the splat stack was fitted from, in any order,
                e.g. ``100-199`` or ``0,5,10-20``. Default: every tracked timepoint.
                Detections at other timepoints are dropped.

        Examples:
            bfs luxar-tracks tracking/tracking_data.json tracks.geff --voxel-xy-um 0.145 --voxel-z-um 0.145
            bfs luxar-tracks tracking_data.json tracks.geff --space physical --voxel-xy-um 0.145 --voxel-z-um 0.4
            bfs luxar-tracks tracking_data.json tracks.geff --timepoints 100-149
        """
        import json

        from .tracking.geff_export import COORDINATE_SPACES, write_geff
        from .types.requests import as_literal
        from .visualization.luxar_export import parse_timepoint_list

        coordinate_space = as_literal(space, COORDINATE_SPACES, field="space")
        if coordinate_space == "physical" and (voxel_xy_um is None or voxel_z_um is None):
            raise ValueError(
                "space=physical writes micrometers, which needs --voxel-xy-um and --voxel-z-um. "
                "Pass both, or use --space voxel."
            )
        tracking_data = json.loads(Path(tracking_json).read_text(encoding="utf-8"))
        frame_timepoints = parse_timepoint_list(timepoints)
        if frame_timepoints is None:
            frame_timepoints = sorted(
                {int(n.get("timepoint", 0)) for nuclei in tracking_data.get("tracks", {}).values() for n in nuclei}
            )
            gaps = (
                sorted(set(range(frame_timepoints[0], frame_timepoints[-1] + 1)) - set(frame_timepoints))
                if frame_timepoints
                else []
            )
            if gaps:
                # A fitted timepoint with no tracked detection would otherwise shift
                # every later frame one step early against the splat stack.
                print(
                    f"WARNING: timepoints {gaps[:10]}{' ...' if len(gaps) > 10 else ''} have no tracked "
                    "detection, so they get no frame and later frames shift earlier. If the splat stack "
                    "was fitted from them, pass --timepoints with the fitted range."
                )
        written = write_geff(
            tracking_data,
            output_path,
            voxel_xy_um=voxel_xy_um,
            voxel_z_um=voxel_z_um,
            coordinate_space=coordinate_space,
            frame_timepoints=frame_timepoints,
        )
        if frame_timepoints:
            print(
                f"Wrote {written}: frames 0..{len(frame_timepoints) - 1} = timepoints "
                f"{frame_timepoints[0]}..{frame_timepoints[-1]} ({len(frame_timepoints)} frames, {coordinate_space} space)"
            )

    def luxar_qc(
        self,
        source_dir: str,
        rendered_dir: str,
        masks_dir: str,
        output_csv: str,
        gsplats_dir: str = "",
        image_min: float | None = None,
        min_retention: float = 0.8,
    ) -> None:
        """Flag nuclei that a luxar Gaussian-splat fit reproduced too faintly or dropped.

        Compares, per BFS mask label, the mean intensity of ``luxar gsplat render``
        output with the volume the fit was made from, on the fit's own
        background-subtracted basis. Files are matched by the timepoint in their
        names (``_T0100``).

        Args:
            source_dir: TIFFs the fits were made from (raw or denoised).
            rendered_dir: ``luxar gsplat render`` TIFFs, one per timepoint, same grid.
            masks_dir: BFS nucleus masks for the same timepoints.
            output_csv: Per-label table (timepoint, label, retention, flagged, ...).
            gsplats_dir: The fitted ``*.gsplats.zarr`` stores; each one's recorded
                ``image_min`` sets the basis for its timepoint.
            image_min: Override the subtracted level for every timepoint.
            min_retention: Flag labels whose rendered/source mean ratio is below this.

        Examples:
            bfs luxar-qc denoised/ rendered/ masks/ luxar_qc.csv --gsplats-dir fits/
            bfs luxar-qc denoised/ rendered/ masks/ luxar_qc.csv --gsplats-dir fits/ --min-retention 0.9
        """
        from .visualization.luxar_export import run_luxar_qc

        table = run_luxar_qc(
            source_dir,
            rendered_dir,
            masks_dir,
            gsplats_dir=gsplats_dir or None,
            image_min=image_min,
            min_retention=min_retention,
        )
        csv_path = Path(output_csv)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(csv_path, index=False)
        flagged = table[table["flagged"]]
        print(
            f"{len(flagged)}/{len(table)} nuclei flagged across {table['timepoint'].nunique()} timepoint(s) "
            f"(retention < {min_retention} or erased by the floor). Wrote {csv_path}"
        )
        for row in flagged.sort_values("retention", na_position="first").head(20).itertuples():
            reason = "below floor" if row.below_floor else f"retention {row.retention:.2f}"
            print(f"  T{row.timepoint} label {row.label}: {reason} ({row.n_voxels} voxels)")

    def _do_postprocess(
        self,
        project_path: Path,
        output_dir_name: str = "ZarrOut",
        xy_chunk: int = 1024,
        z_chunk: int = 8,
        clevel: int = 1,
        threads: int = 8,
        workers: int = 4,
        zarr_format: int | None = None,
        voxel_xy_um: float | None = None,
        voxel_z_um: float | None = None,
        network_base: str = "",
        copy_workers: int = 8,
        overwrite: bool = False,
        manifest_output: str = "",
        manifest_format: str = "yaml",
        manifest_name: str = "",
        manifest_always: bool = False,
        include_image_folders: bool = True,
        include_mask_folders: bool = True,
        include_image_zarrs: bool = True,
        include_mask_zarrs: bool = True,
        indent: str = "",
        run_provenance: dict | None = None,
        # --- Parameters matching GUI convert_folder call ---
        selected_tiff_targets: list[str] | None = None,
        channels: str | None = None,
        compression_backend: str = "blosc",
        nvcomp_devices: str | None = None,
        prefetch_readers: int = 4,
        gpu_batch_size: int = 8,
        chunk_mode: str = "auto",
        layer_name_components: list[str] | None = None,
        # --- Network copy filtering ---
        selected_zarr_dirs: list[str] | None = None,
        selected_artifact_items: list[str] | None = None,
        manifest_grouping: str = "per_scene",
        # --- Artifact inclusion toggles (postprocess CSV) ---
        include_performance_report_artifacts: bool = True,
        include_config_artifacts: bool = True,
        # --- Pyramid / sharding ---
        pyramid_levels: int = 0,
        enable_sharding: bool = False,
        shard_z_blocks: int | None = None,
    ) -> bool:
        """Shared TIFF-to-OME-Zarr conversion, network copy, and manifest generation.

        Returns True if all conversions succeeded, False if any failed.
        """
        from .postprocessing.omezarr_converter import convert_folder

        # Fail fast on invalid pyramid/sharding combinations
        if pyramid_levels < -1:
            raise ValueError(
                f"Invalid pyramid_levels={pyramid_levels}. "
                "Use 0 to disable, -1 for auto, or a positive integer for explicit level count."
            )
        if enable_sharding and zarr_format not in (None, 3):
            raise ValueError(
                f"Chunk sharding requires zarr_format=3, but zarr_format={zarr_format} was specified. "
                "Set zarr_format=3 or disable sharding with enable_sharding=False."
            )
        if shard_z_blocks is not None and shard_z_blocks <= 0:
            raise ValueError(
                f"Invalid shard_z_blocks={shard_z_blocks}. "
                "Must be a positive integer, or omit to use the full Z stack per shard."
            )

        zarr_output_base = project_path / output_dir_name

        _MASK_KEYWORDS = {"mask", "track", "segment", "label", "tracked", "segmented"}
        _STRONG_MASK_KEYWORDS = {"mask", "track", "segment", "tracked", "segmented"}
        _SKIP_DIRS = {
            output_dir_name,
            "configs",
            "manifest_logs",
            "FEATURES",
            "features",
            "CLASSIFICATION",
            "classifier_predictions",
            "__pycache__",
            "paths_csv",
            "performance_reports",
            "classification",
            "plugins",
            # plugin_output has canonical <slug>/{images,labels,...}/ substructure;
            # it is handled below rather than by the generic top-level scanner.
            "plugin_output",
        }
        _CONTAINER_DIRS = {"preprocessed", "segmented", "tracked"}

        def _is_label_free_folder(name: str) -> bool:
            name_lower = name.lower()
            return "labelfree" in name_lower or "label_free" in name_lower or "label-free" in name_lower

        def _is_mask_folder(name: str) -> bool:
            name_lower = name.lower()
            if any(kw in name_lower for kw in _STRONG_MASK_KEYWORDS):
                return True
            if _is_label_free_folder(name):
                return False
            return "label" in name_lower

        def _has_any_tiffs(path: Path) -> bool:
            return any(f.suffix.lower() in (".tif", ".tiff") for f in path.rglob("*") if f.is_file())

        def _iter_conversion_dirs(base_dir: Path) -> list[Path]:
            """Expand aggregate folders into concrete TIFF-bearing conversion roots."""
            if not base_dir.is_dir() or not _has_any_tiffs(base_dir):
                return []

            direct_tiffs = any(f.suffix.lower() in (".tif", ".tiff") for f in base_dir.iterdir() if f.is_file())
            child_dirs = [
                child
                for child in sorted(base_dir.iterdir())
                if child.is_dir() and not child.name.startswith((".", "_")) and _has_any_tiffs(child)
            ]
            if base_dir.name in _CONTAINER_DIRS or (child_dirs and not direct_tiffs):
                return child_dirs
            return [base_dir]

        if layer_name_components is None:
            layer_name_components = ["Subfolder", "Position"]

        def _warn_about_unselected_container_children(labels: list[str]) -> None:
            selected_children_by_container: dict[str, set[str]] = {}
            selected_all_containers: set[str] = set()

            for raw_label in labels:
                label_path = Path(raw_label[:-2] if raw_label.endswith("/*") else raw_label)
                if not label_path.parts:
                    continue

                container_name = label_path.parts[0]
                if container_name not in _CONTAINER_DIRS:
                    continue

                if raw_label.endswith("/*") or len(label_path.parts) == 1:
                    selected_all_containers.add(container_name)
                    continue

                selected_children_by_container.setdefault(container_name, set()).add(label_path.parts[1])

            for container_name, selected_children in sorted(selected_children_by_container.items()):
                if container_name in selected_all_containers:
                    continue

                container_dir = project_path / container_name
                available_children = {child.name for child in _iter_conversion_dirs(container_dir)}
                omitted_children = sorted(available_children - selected_children)
                if omitted_children:
                    print(
                        f"{indent}  Warning: saved TIFF target selection under {container_name} "
                        f"omits {len(omitted_children)} TIFF folder(s): {', '.join(omitted_children)}"
                    )

        def _normalize_selected_zarr_dir(label: str) -> str:
            normalized = str(label).strip().replace("\\", "/").strip("/")
            if not normalized:
                return ""

            output_prefix = f"{output_dir_name}/"
            if normalized == output_dir_name:
                return ""
            if normalized.startswith(output_prefix):
                normalized = normalized[len(output_prefix) :]
            return normalized.strip("/")

        # Resolve conversion targets.
        # When both include_image_folders and include_mask_folders are True,
        # always auto-discover ALL output folders — the GUI-saved tiff_targets
        # list may be stale or incomplete for headless batch runs with new files.
        #
        # ``selected_zarr_dirs`` deliberately has no say here. It lists zarr
        # stores that already exist, and the GUI writes it from a packaging
        # widget, so using it as a conversion-target list meant a project
        # silently converted only the folders converted on some earlier run.
        # It still filters what gets packaged and copied, below.
        _use_auto_discovery = include_image_folders and include_mask_folders

        conversion_targets: list[tuple[Path, Path, str]] = []  # (input_dir, output_dir, label)
        if selected_tiff_targets and not _use_auto_discovery:
            _warn_about_unselected_container_children(selected_tiff_targets)
            for label in selected_tiff_targets:
                if label.endswith("/*"):
                    # "all" mode: expand to direct child subdirs containing TIFFs
                    folder_name = label[:-2]
                    parent = project_path / folder_name
                    if parent.is_dir():
                        for child in _iter_conversion_dirs(parent):
                            rel_child = child.relative_to(project_path)
                            conversion_targets.append((child, zarr_output_base / rel_child, str(rel_child)))
                else:
                    input_dir = project_path / label
                    expanded_dirs = _iter_conversion_dirs(input_dir)
                    if expanded_dirs:
                        for child in expanded_dirs:
                            rel_child = child.relative_to(project_path)
                            conversion_targets.append((child, zarr_output_base / rel_child, str(rel_child)))
                    else:
                        print(f"{indent}  Warning: target not found: {label}")
        else:
            # Auto-discovery: scan top-level dirs AND their immediate subdirectories
            # (e.g., preprocessed/Raw_Crop/, preprocessed/LabelFree_Crop/,
            #        segmented/..., tracked/...)
            print(
                f"{indent}  Auto-discovering TIFF folders (include_images={include_image_folders}, include_masks={include_mask_folders})..."
            )
            for d in sorted(project_path.iterdir()):
                if not d.is_dir() or d.name.startswith((".", "_")) or d.name in _SKIP_DIRS:
                    continue

                for sub in _iter_conversion_dirs(d):
                    rel_name = str(sub.relative_to(project_path))
                    is_mask = _is_mask_folder(rel_name)
                    is_lf = _is_label_free_folder(rel_name)
                    kind = "mask" if is_mask else ("label-free image" if is_lf else "image")
                    included = (is_mask and include_mask_folders) or (not is_mask and include_image_folders)
                    if included:
                        conversion_targets.append((sub, zarr_output_base / rel_name, rel_name))
                        print(f"{indent}    {rel_name} ({kind})")
                    else:
                        print(f"{indent}    {rel_name} ({kind}) — skipped")

            # Plugin outputs use a canonical type-based layout
            # (plugin_output/<slug>/{images,labels,...}). Descend two levels
            # so labels/ → mask zarr and images/ → image zarr, matching
            # the UI's plugin-output discovery path.
            from bfs2.postprocessing.plugin_manifest import (
                discover_plugin_outputs,
                filter_raster_entries,
            )

            for entry in filter_raster_entries(discover_plugin_outputs(project_path)):
                sub = entry["path"]
                rel_name = str(sub.relative_to(project_path)).replace("\\", "/")
                is_mask = entry["kind"] == "labels"
                included = (is_mask and include_mask_folders) or (not is_mask and include_image_folders)
                kind = "mask" if is_mask else "image"
                if included:
                    conversion_targets.append((sub, zarr_output_base / rel_name, rel_name))
                    print(f"{indent}    {rel_name} ({kind})")
                else:
                    print(f"{indent}    {rel_name} ({kind}) — skipped")

        deduped_targets: list[tuple[Path, Path, str]] = []
        seen_labels: set[str] = set()
        for input_dir, folder_output, label in conversion_targets:
            if label in seen_labels:
                continue
            seen_labels.add(label)
            deduped_targets.append((input_dir, folder_output, label))
        conversion_targets = deduped_targets

        failed_folders: list[str] = []
        if not conversion_targets:
            print(f"{indent}No TIFF folders found for conversion; continuing with existing Zarr outputs.")
        else:
            print(f"{indent}Found {len(conversion_targets)} TIFF folder(s) to convert")
        for input_dir, folder_output, label in conversion_targets:
            print(f"{indent}  Converting {label}...")
            try:
                # Build layer name prefix from components (matches GUI logic)
                prefix_parts: list[str] = []
                if "Folder" in layer_name_components:
                    prefix_parts.append(input_dir.parent.name)
                if "Subfolder" in layer_name_components:
                    prefix_parts.append(input_dir.name)
                built_prefix = "_".join(prefix_parts) if prefix_parts else ""
                include_position = "Position" in layer_name_components

                kw: dict = {
                    "input_dir": str(input_dir),
                    "output_dir": str(folder_output),
                    "xy_chunk": xy_chunk,
                    "z_chunk": z_chunk,
                    "clevel": clevel,
                    "threads": threads,
                    "workers": workers,
                    "zarr_format": zarr_format,
                    "chunk_mode": chunk_mode,
                    "compression_backend": compression_backend,
                    "prefetch_readers": prefetch_readers,
                    "gpu_batch_size": gpu_batch_size,
                    "layer_name_prefix": built_prefix,
                    "include_position_in_prefix": include_position,
                    "pyramid_levels": pyramid_levels,
                    "is_mask": _is_mask_folder(label),
                    "enable_sharding": enable_sharding,
                    "shard_z_blocks": shard_z_blocks,
                }
                if channels is not None:
                    kw["channels"] = channels
                if nvcomp_devices is not None:
                    kw["nvcomp_devices"] = nvcomp_devices
                if voxel_xy_um is not None:
                    kw["voxel_xy_um"] = voxel_xy_um
                if voxel_z_um is not None:
                    kw["voxel_z_um"] = voxel_z_um
                if run_provenance:
                    kw["run_provenance"] = run_provenance
                summary = convert_folder(**kw)
                # convert_folder reports per-position/per-file failures in its
                # summary and does not raise, so ignoring the return value
                # printed "converted" over a folder that partly (or wholly)
                # failed.
                if summary.get("status") == "failed":
                    n_failed = summary.get("failed", 0)
                    n_ok = summary.get("success", 0)
                    print(f"{indent}    Conversion failed for {label}: {n_failed} failed, {n_ok} succeeded")
                    failed_folders.append(label)
                else:
                    print(f"{indent}    {label} converted")
            except Exception as e:
                print(f"{indent}    Conversion failed for {label}: {e}")
                failed_folders.append(label)

        if failed_folders:
            print(f"{indent}  {len(failed_folders)} folder(s) failed: {', '.join(failed_folders)}")

        def _filter_zarr_items(items: list) -> list:
            if include_image_zarrs and include_mask_zarrs:
                return items

            def _zarr_is_mask(item: dict) -> bool:
                # Check parent directory name from relative_path (e.g. "Masks/pos_001.zarr" → "Masks")
                rel = item.get("relative_path", "")
                parent = str(Path(rel).parent) if rel else ""
                return _is_mask_folder(parent) or _is_mask_folder(item.get("name", ""))

            return [
                item
                for item in items
                if ((_zarr_is_mask(item) and include_mask_zarrs) or (not _zarr_is_mask(item) and include_image_zarrs))
            ]

        def _filter_by_selected_zarrs(items: list) -> list:
            if not selected_zarr_dirs:
                return items
            selected_set = {
                normalized
                for normalized in (_normalize_selected_zarr_dir(sel) for sel in selected_zarr_dirs)
                if normalized
            }
            return [
                item
                for item in items
                if any(
                    sel in str(item.get("name", "")).replace("\\", "/").strip("/")
                    or sel in str(item.get("relative_path", "")).replace("\\", "/").strip("/")
                    for sel in selected_set
                )
            ]

        # Build artifact items from selected_artifact_items labels
        def _build_artifact_items() -> list[dict]:
            if not selected_artifact_items:
                return []
            items: list[dict] = []
            for label in selected_artifact_items:
                # Strip display-label prefix (e.g. "Features: FEATURES/morphology.csv" -> "FEATURES/morphology.csv")
                raw = label.split(": ", 1)[-1] if ": " in label else label
                artifact_path = project_path / raw
                if artifact_path.exists():
                    items.append(
                        {
                            "name": artifact_path.name,
                            "path": str(artifact_path),
                            "relative_path": raw,
                            "item_type": "file",
                        }
                    )
            return items

        # Network copy
        if network_base:
            from .postprocessing.manifest_generator import copy_to_network, scan_zarr_outputs

            zarr_items = _filter_by_selected_zarrs(
                _filter_zarr_items(scan_zarr_outputs(str(zarr_output_base), recursive=True))
            )
            artifact_items = _build_artifact_items()
            if not artifact_items and not selected_artifact_items:
                # Auto-discover only when no explicit selection was provided
                artifact_items = self._discover_project_artifacts(
                    project_path,
                    include_performance_report_artifacts=include_performance_report_artifacts,
                    include_config_artifacts=include_config_artifacts,
                )
            copy_items = zarr_items + artifact_items
            if copy_items:
                print(f"{indent}  Copying {len(copy_items)} item(s) to network...")
                copy_summary = copy_to_network(
                    source_dir=str(project_path),
                    network_path=network_base,
                    zarr_items=copy_items,
                    overwrite=overwrite,
                    n_workers=copy_workers,
                )
                if copy_summary.get("failed", 0) > 0:
                    print(f"{indent}  Network copy failed for {copy_summary['failed']} item(s)")
                    for name, _reason in copy_summary.get("failed_items", []):
                        failed_folders.append(f"copy:{name}")

        # Manifest generation
        if manifest_always or manifest_output or network_base:
            from .postprocessing.manifest_generator import generate_manifest, scan_zarr_outputs

            manifest_dir = Path(manifest_output) if manifest_output else project_path / "manifests"
            manifest_dir.mkdir(parents=True, exist_ok=True)
            zarr_items = _filter_by_selected_zarrs(
                _filter_zarr_items(scan_zarr_outputs(str(zarr_output_base), recursive=True))
            )

            # Discover non-zarr artifacts (features, classification, tracking CSVs)
            # so they are also catalogued in the manifest.
            artifact_items = _build_artifact_items()
            if not artifact_items and not selected_artifact_items:
                # Auto-discover only when no explicit selection was provided
                artifact_items = self._discover_project_artifacts(
                    project_path,
                    include_performance_report_artifacts=include_performance_report_artifacts,
                    include_config_artifacts=include_config_artifacts,
                )

            all_manifest_items = zarr_items + artifact_items
            if all_manifest_items:
                mname = manifest_name or project_path.name
                ext = ".yaml" if manifest_format == "yaml" else ".csv"

                # Group items for separate manifests based on manifest_grouping
                groups: dict[str, list[dict]] = {}
                for item in all_manifest_items:
                    if manifest_grouping == "per_type":
                        key = str(item.get("artifact_group") or item.get("item_type") or "output")
                    else:  # per_scene
                        key = str(
                            item.get("scene_name") or Path(str(item.get("relative_path", ""))).parts[0]
                            if item.get("relative_path")
                            else "output"
                        )
                    groups.setdefault(key, []).append(item)

                if len(groups) <= 1:
                    # Single group — generate one manifest as before
                    out_file = manifest_dir / f"{mname}{ext}"
                    generate_manifest(
                        zarr_items=all_manifest_items,
                        output_path=out_file,
                        format=manifest_format,
                        network_base_path=network_base if network_base else None,
                        manifest_name=mname,
                    )
                    print(
                        f"{indent}  Manifest generated: {out_file} ({len(zarr_items)} zarr + {len(artifact_items)} artifacts)"
                    )
                else:
                    for group_name, items in groups.items():
                        group_label = group_name.replace("/", "_").replace("\\", "_")
                        group_mname = f"{mname}_{group_label}"
                        out_file = manifest_dir / f"{group_mname}{ext}"
                        generate_manifest(
                            zarr_items=items,
                            output_path=out_file,
                            format=manifest_format,
                            network_base_path=network_base if network_base else None,
                            manifest_name=group_mname,
                        )
                    print(
                        f"{indent}  Generated {len(groups)} manifests ({manifest_grouping}): "
                        f"{len(zarr_items)} zarr + {len(artifact_items)} artifacts"
                    )
            else:
                print(f"{indent}  Warning: No outputs found for manifest generation")

        return not failed_folders

    @staticmethod
    def _discover_project_artifacts(
        project_path: Path,
        include_performance_report_artifacts: bool = True,
        include_config_artifacts: bool = True,
    ) -> list[dict]:
        """Discover non-zarr artifacts for manifest + network copy.

        Covers ``FEATURES/``, ``features/``, ``CLASSIFICATION/``,
        ``classifier_predictions/``, tracking CSVs, ``performance_reports/``,
        ``configs/``, and every non-raster file under
        ``plugin_output/<slug>/`` (tables, plots, metadata, arrays). Raster
        plugin outputs (``images``, ``labels``) are handled by the zarr
        conversion pass and are intentionally excluded here.

        ``include_performance_report_artifacts`` /
        ``include_config_artifacts`` gate the ``performance_reports/`` and
        ``configs/`` groups so the headless toggles change what gets packaged.
        """
        artifacts: list[dict] = []
        seen_paths: set[Path] = set()

        def _add_file(file_path: Path, group: str) -> None:
            if not file_path.is_file() or file_path in seen_paths:
                return
            if any(part.endswith(".zarr") for part in file_path.parts):
                return
            rel_path = file_path.relative_to(project_path)
            artifacts.append(
                {
                    "name": file_path.stem,
                    "path": str(file_path),
                    "relative_path": str(rel_path),
                    "item_type": "file",
                    "artifact_group": group,
                    "source_label": group,
                }
            )
            seen_paths.add(file_path)

        # Features and classification outputs
        for dirname, group in (
            ("FEATURES", "features"),
            ("features", "features"),
            ("CLASSIFICATION", "classification"),
            ("classifier_predictions", "classification"),
        ):
            root = project_path / dirname
            if not root.exists():
                continue
            for file_path in sorted(root.rglob("*")):
                if file_path.is_file():
                    _add_file(file_path, group)

        # Tracking CSV outputs
        for file_path in sorted(project_path.rglob("*.csv")):
            lower_parts = {part.lower() for part in file_path.parts}
            # Skip files that belong to performance_reports or configs directories
            if "performance_reports" in lower_parts or "configs" in lower_parts:
                continue
            if "track" in lower_parts or any("track" in part for part in lower_parts):
                _add_file(file_path, "tracking")

        # Performance reports
        if include_performance_report_artifacts:
            perf_root = project_path / "performance_reports"
            if perf_root.exists():
                for file_path in sorted(perf_root.rglob("*")):
                    if file_path.is_file():
                        _add_file(file_path, "performance_reports")

        # Config files
        if include_config_artifacts:
            config_root = project_path / "configs"
            if config_root.exists():
                for file_path in sorted(config_root.rglob("*")):
                    if file_path.is_file():
                        _add_file(file_path, "config")

        # Plugin outputs (non-raster kinds only — images/labels are routed to
        # the zarr conversion pass separately). This uses the same
        # ``discover_plugin_outputs`` helper that manifest_generator consumes,
        # so manifest and network copy stay in sync with plugin artifacts.
        try:
            from .postprocessing.plugin_manifest import discover_plugin_outputs

            for entry in discover_plugin_outputs(project_path):
                if entry["kind"] in ("images", "labels"):
                    continue
                group = f"plugin:{entry['plugin_id']}:{entry['kind']}"
                for file_path in entry["files"]:
                    _add_file(file_path, group)
        except Exception as plugin_exc:
            print(f"Warning: failed to discover plugin artifacts: {plugin_exc}")

        return artifacts

    def postprocess(
        self,
        project_dir: str,
        output_dir_name: str = "ZarrOut",
        xy_chunk: int = 1024,
        z_chunk: int = 8,
        clevel: int = 1,
        threads: int = 8,
        workers: int = 4,
        zarr_format: int | None = None,
        network_base: str = "",
        copy_workers: int = 8,
        manifest_format: str = "yaml",
        manifest_name: str = "",
        pyramid_levels: int = 0,
        enable_sharding: bool = False,
        shard_z_blocks: int | None = None,
    ) -> int:
        """
        Run postprocessing (OME-Zarr conversion, network copy, manifest).

        Converts TIFF folders in project_dir to OME-Zarr format, optionally
        copies to a network location and generates manifests.

        Args:
            project_dir: Project directory containing TIFF folders
            output_dir_name: Subdirectory name for zarr output (default: ZarrOut)
            xy_chunk: XY chunk size for zarr (default: 1024)
            z_chunk: Z chunk size for zarr (default: 8)
            clevel: Compression level 0-5 (default: 1)
            threads: Threads per worker (default: 8)
            workers: Parallel workers (default: 4)
            zarr_format: Zarr format version 2 or 3; unset uses v2 for
                combined-time output (the default here). Per-position output
                picks v3 when sharding is enabled, else v2 (default: unset)
            network_base: Network path for copy (empty = skip)
            copy_workers: Threads for network copy (default: 8)
            manifest_format: Manifest format yaml or csv (default: yaml)
            manifest_name: Short manifest name (default: project dir name)
            pyramid_levels: Pyramid levels (0=none, -1=auto, N=specific)
            enable_sharding: Enable chunk sharding (requires zarr v3)
            shard_z_blocks: Z-chunk blocks per shard (None=full Z stack)

        Returns:
            Exit code (0 = success, 1 = failure)
        """
        project_path = Path(project_dir)
        if not project_path.is_dir():
            print(f"Error: Project directory not found: {project_dir}")
            return 1

        ok = self._do_postprocess(
            project_path=project_path,
            output_dir_name=output_dir_name,
            xy_chunk=xy_chunk,
            z_chunk=z_chunk,
            clevel=clevel,
            threads=threads,
            workers=workers,
            zarr_format=zarr_format,
            network_base=network_base,
            copy_workers=copy_workers,
            manifest_format=manifest_format,
            manifest_name=manifest_name,
            manifest_always=True,
            pyramid_levels=pyramid_levels,
            enable_sharding=enable_sharding,
            shard_z_blocks=shard_z_blocks,
        )
        if ok:
            print("Postprocessing complete")
            return 0
        print("Postprocessing finished with errors")
        return 1

    def service(
        self,
        host: str = "127.0.0.1",
        port: int = 8000,
        reload: bool = False,
        workers: int = 1,
    ) -> None:
        """
        Start the BFS2 REST API server.

        Binds loopback by default, where no credential is needed. Binding any
        other interface exposes every endpoint to the network, so it requires
        BFS_API_KEY to be set; clients then send it as the X-API-Key header.

        Keep the loopback bind when a reverse proxy that terminates auth runs on
        this host: a proxy does not stop a client from connecting to the Uvicorn
        port directly and bypassing it. If a non-loopback bind is genuinely
        required, also restrict the port to the trusted proxy's addresses with
        firewall or security-group rules.

        Args:
            host: Host address to bind to (default 127.0.0.1, local only).
                Any other address requires BFS_API_KEY.
            port: Port number to listen on
            reload: Enable auto-reload for development
            workers: Number of worker processes
        """
        try:
            import uvicorn  # type: ignore[import-untyped]
        except ImportError:
            print("Error: uvicorn not installed.")
            print("Install with: pip install bfs2[fastapi]")
            sys.exit(1)

        # Enforce, do not warn. #618 printed a warning and continued, with text
        # asserting "The service has no authentication" -- true when it was
        # written, false once this PR added it. A warning also cannot stop an
        # unauthenticated public bind, which is the thing that matters.
        from bfs2.service.app import require_api_key_for_host

        try:
            require_api_key_for_host(host)
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            sys.exit(1)

        print(f"Starting BFS2 API server on http://{host}:{port}")
        print("Press Ctrl+C to stop")

        uvicorn.run(
            "bfs2.service.app:app",
            host=host,
            port=port,
            reload=reload,
            workers=workers if not reload else 1,
        )

    def batch(
        self,
        params_csv: str,
        dataset_csv: str,
        stages: str = DEFAULT_BATCH_STAGES,
        output_dir: str = "project",
        gpu: bool = True,
        verbose: bool = False,
        shard_index: int | None = None,
        num_shards: int | None = None,
        force: bool = False,
    ) -> int:
        """
        Run batch processing from CSV files.

        This is the main entry point for headless batch processing.
        It reads parameters from a processing_parameter.csv file and
        processes multiple files listed in a dataset CSV.

        Stage order matches the GUI: preprocess → segment → features →
        classify → track → plugins → postprocess.  Classification runs
        before tracking so that phenotype predictions are available for
        phenotype-based track splitting. Plugins run before postprocess
        so plugin outputs are packaged into OME-Zarr and the project
        manifest in the same batch run.

        Args:
            params_csv: Path to processing_parameter.csv
            dataset_csv: Path to CSV with dataset paths (scene_path column)
            stages: Comma-separated list of stages to run
                    (preprocess, segment, features, classify, track, plugins, postprocess)
            output_dir: Base output directory
            gpu: Use GPU acceleration
            verbose: Show detailed output
            shard_index: Process only shard N of the dataset (0-based).
                         Auto-detected from BEAKER_REPLICA_RANK env var if not set.
            num_shards: Total number of shards to split dataset into.
                        Auto-detected from BEAKER_REPLICA_COUNT env var if not set.
            force: Clear completion checkpoints for the selected stages before running,
                so those stages re-run
                   from scratch instead of resuming.

        Examples:
            bfs batch params.csv dataset.csv --stages preprocess,segment
            bfs batch processing_parameter.csv dataset_paths.csv --output-dir /data/output
            bfs batch params.csv dataset.csv --shard-index 0 --num-shards 4
            bfs batch F:\\Project\\configs\\processing_parameters.csv F:\\Project\\paths_csv\\file_list.csv --stages preprocess,segment,features,classify,track,postprocess --output-dir F:\\Project --gpu

        Returns:
            Exit code (0 = success, 1 = failure)
        """
        import pandas as pd

        params_path = Path(params_csv)
        dataset_path = Path(dataset_csv)

        if not params_path.exists():
            print(f"Error: Parameters file not found: {params_csv}")
            return 1

        if not dataset_path.exists():
            print(f"Error: Dataset file not found: {dataset_csv}")
            return 1

        # Load parameters through the same migration/loader path used by the GUI.
        print(f"Loading parameters from: {params_csv}")
        from .config.params_io import migrate_params_csv

        migrate_params_csv(params_path)
        params = load_params_csv(params_path)
        params["input_mode"] = "CSV File of Paths"
        params["file_list_csv"] = str(dataset_path)
        params["raw"] = str(dataset_path)

        # Load dataset
        print(f"Loading dataset from: {dataset_csv}")
        dataset_df = pd.read_csv(dataset_path)

        # Find the scene_path or path column
        path_column = None
        for col in ["scene_path", "path", "file_path", "input_path"]:
            if col in dataset_df.columns:
                path_column = col
                break

        if path_column is None:
            print("Error: No path column found. Expected one of: scene_path, path, file_path, input_path")
            print(f"Found columns: {list(dataset_df.columns)}")
            return 1

        # Honor the filelist `selected` column if present. Excel-round-tripped
        # CSVs store booleans as strings ("TRUE"/"FALSE"), so use coerce_bool_series
        # — `df[df["selected"]]` would silently keep every row because
        # bool("FALSE") is True in Python.
        if "selected" in dataset_df.columns:
            from .utils.scene_selection import coerce_bool_series

            mask = coerce_bool_series(pd.Series(dataset_df["selected"]))
            n_total = len(dataset_df)
            dataset_df = dataset_df.loc[mask].reset_index(drop=True)
            n_kept = len(dataset_df)
            if n_kept < n_total:
                print(f"  Filelist selection: keeping {n_kept}/{n_total} rows where selected=True")
            if n_kept == 0:
                print("Error: No rows in filelist have selected=True. Nothing to process.")
                return 1

        if isinstance(stages, (list, tuple)):
            stage_list = [s.strip() for s in stages]
        else:
            stage_list = [s.strip() for s in _fire_text(stages).split(",")]
        stage_list = [s for s in stage_list if s]

        # Reject typos here rather than silently running nothing: an unrecognized
        # stage matches no `if "<stage>" in stages:` block, so the run would report
        # success and write a .done checkpoint for a stage that never executed.
        unknown_stages = [s for s in stage_list if s not in PIPELINE_STAGES]
        if unknown_stages:
            print(f"Error: unknown stage(s): {', '.join(unknown_stages)}")
            print(f"Valid stages: {', '.join(PIPELINE_STAGES)}")
            return 1
        # Re-emit in canonical order (and de-duplicate), matching
        # bfs2/tools/process_and_train.py::normalize_stages. The dispatch loop below runs
        # one stage per _run_batch_pipeline call, so that function's canonical block
        # ordering never applies: `--stages track,classify` would run tracking before
        # classification and silently drop phenotype splitting.
        requested = set(stage_list)
        stage_list = [s for s in PIPELINE_STAGES if s in requested]
        if not stage_list:
            print(f"Error: no stages selected. Valid stages: {', '.join(PIPELINE_STAGES)}")
            return 1

        # --- Dataset sharding for multi-node (Beaker/distributed) ---
        import os

        if shard_index is None and "BEAKER_REPLICA_RANK" in os.environ:
            shard_index = int(os.environ["BEAKER_REPLICA_RANK"])
            num_shards = int(os.environ.get("BEAKER_REPLICA_COUNT", "1"))
            print(f"  Auto-detected Beaker replica: rank={shard_index}, count={num_shards}")

        if num_shards is not None and num_shards > 1:
            # Every replica sees the whole project, so a project-scoped stage would have
            # each of them write the same features table and the same OME-Zarr —
            # last writer wins, silently.
            conflicting = [s for s in stage_list if s in PROJECT_SCOPED_STAGES]
            if conflicting:
                print(
                    f"Error: project-scoped stage(s) {', '.join(conflicting)} cannot run with "
                    f"--num-shards={num_shards}: every replica would write the same "
                    "features/classification/OME-Zarr output."
                )
                print(
                    "  Run the sharded job with --stages preprocess,segment, then run "
                    "--stages features,classify,track,plugins,postprocess once on a single node."
                )
                return 1

        if shard_index is not None and num_shards is not None:
            if shard_index < 0 or shard_index >= num_shards:
                print(f"Error: shard_index={shard_index} out of range [0, {num_shards})")
                return 1
            total_before = len(dataset_df)
            dataset_df = dataset_df.iloc[shard_index::num_shards].reset_index(drop=True)
            print(f"  Shard {shard_index}/{num_shards}: processing {len(dataset_df)} of {total_before} files")

        total_files = len(dataset_df)

        print("\nBatch Processing Configuration:")
        print(f"  Parameters: {len(params)} settings")
        print(f"  Files: {total_files}")
        print(f"  Stages: {', '.join(stage_list)}")
        print(f"  Output: {output_dir}")
        print(f"  GPU: {gpu}")
        if shard_index is not None:
            print(f"  Shard: {shard_index}/{num_shards}")
        print()

        # Build per-file info list. Per-row columns override the global params for this
        # file; keep this list in sync with
        # bfs2.ui.streamlit_app.pages.pipeline._build_file_infos and the per-row branch
        # in bfs2.preprocessing.orchestrator._process_file_row (which reads br_path and
        # the crop_* fields off the file-list row).
        per_row_columns = [
            "tp_start",
            "tp_end",
            "channels",
            "br_path",
            "crop_z_min",
            "crop_z_max",
            "crop_y_min",
            "crop_y_max",
            "crop_x_min",
            "crop_x_max",
            "crop_use_specific_timepoint",
            "crop_timepoint",
        ]
        # Per-position denoise-contrast: forward any per-row const_ch{ch}_out_min/out_max/raw_max
        # columns (written by `optimize-contrast --scope position`) through the SAME per-row override
        # path as crop_*/channels, so each position's own recast reaches the denoise step — including
        # the parallel denoiser, which reads const_ch straight from params. Without this the columns
        # are dropped and denoise falls back to the (cleared) plate config -> blown-out output.
        per_row_columns += _per_row_const_ch_columns(dataset_df.columns)
        file_infos: list[dict] = []
        for _idx, row in dataset_df.iterrows():
            file_path = str(row[path_column])
            file_params = params.copy()
            # Kept apart from file_params so the project-scoped stages, which run on the
            # global params, can still key their checkpoints on this row's selection.
            row_overrides: dict[str, str] = {}
            for col in per_row_columns:
                if col in row.index and bool(pd.notna(row[col])):
                    value = row[col]
                    if isinstance(value, float) and value.is_integer():
                        row_overrides[col] = str(int(value))
                    else:
                        row_overrides[col] = str(value)
            file_params.update(row_overrides)
            # Batch scene selection reads the 'scene' param, but GUI-generated file
            # lists carry a per-scene 'scene_index' column (one row per scene) and no
            # 'scene' column — without deriving it, a 1-scene GUI file list would still
            # extract every scene in a multi-scene ND2.
            _scene = _batch_scene_selection(row)
            if _scene is not None:
                file_params["scene"] = _scene
            file_stem = _scene_file_stem(file_path)
            file_infos.append(
                {
                    "input_path": file_path,
                    "output_dir": str(Path(output_dir)),
                    "checkpoint_stem": _batch_checkpoint_stem(file_stem, _scene),
                    "params": file_params,
                    "row_overrides": row_overrides,
                    "stem": file_stem,
                    "masks_path": None,
                    "features_path": None,
                    "predictions_path": None,
                }
            )

        failed_files: set[int] = set()
        project_stage_failures: list[str] = []
        stopped = False
        last_processed_idx = -1
        # Files a worker declined to start because a stop was requested. With the
        # per-stage fan-out, "everything after the highest completed index" is no
        # longer a sound proxy: workers finish out of order, so a low-numbered
        # file can be skipped while a higher one has already completed.
        stopped_indices: set[int] = set()

        # Scenes this invocation covers, after the `selected` filter and sharding. The
        # project-scoped stages see the whole project on disk, so without this filter
        # they would also measure/track positions from earlier runs.
        selected_scene_keys = _batch_selected_scene_keys(file_infos)
        if selected_scene_keys is not None:
            print(f"  Scene filter: {len(selected_scene_keys)} scene(s) from the file list")

        from .utils.checkpoint import checkpoint_summary, clear_checkpoints, has_checkpoint, write_checkpoint
        from .utils.stop_flag import StopProcessing, clear_stop, is_stop_requested

        # Clear any stale stop flag from previous runs
        clear_stop()

        # Report checkpoint status on startup (helps see resume progress)
        if force:
            # Scoped to the stages actually requested: an unscoped clear made
            # `--stages track --force` delete the preprocess/segment markers too, so the
            # next resume re-ran finished segmentation the user never asked to redo.
            cleared = sum(clear_checkpoints(output_dir, stage) for stage in stage_list)
            print(f"  --force: cleared {cleared} checkpoint(s); the selected stage(s) will re-run")

        existing_checkpoints = checkpoint_summary(output_dir)
        if existing_checkpoints:
            print("  Resuming from checkpoints:")
            for cp_stage, cp_count in existing_checkpoints.items():
                print(f"    {cp_stage}: {cp_count} files already done")

        for stage in stage_list:
            if stopped or is_stop_requested():
                print("\n  [STOP] Skipping remaining stages (stop requested)")
                break

            if stage in PROJECT_SCOPED_STAGES:
                stopped = self._run_project_scoped_stage(
                    stage,
                    output_dir=output_dir,
                    file_infos=file_infos,
                    params=params,
                    gpu=gpu,
                    verbose=verbose,
                    selected_scene_keys=selected_scene_keys,
                    failures=project_stage_failures,
                    failed_files=failed_files,
                )
                continue

            # Count how many files can be skipped via checkpoints
            skip_count = sum(
                1
                for info in file_infos
                if has_checkpoint(
                    output_dir, stage, info["checkpoint_stem"], config_hash=_params_config_hash(info["params"], stage)
                )
            )
            remaining = total_files - skip_count

            print(f"\n{'=' * 60}")
            if skip_count > 0:
                print(f"Stage: {stage} ({remaining} remaining, {skip_count} checkpointed)")
            else:
                print(f"Stage: {stage} ({total_files} files)")
            print(f"{'=' * 60}")

            # Files within a stage are independent, so they fan out across
            # `parallel_scenes` workers -- the same Performance-tab slider the GUI
            # uses, so headless and GUI parallelise identically. The per-stage loop
            # stays a barrier: every file finishes `preprocess` before `segment`
            # starts, which the downstream stages rely on.
            #
            # This loop, not the orchestrator, is where headless runs serialised:
            # `bfs batch` explodes the file list into one entry per (file, scene)
            # and called the whole pipeline once per entry, so the orchestrator only
            # ever saw a single row and every autotuner below it sized itself to 1.
            # write_checkpoint is already atomic (temp + os.replace) and per-file, so
            # concurrent completion is safe.
            pending: list[tuple[int, dict]] = []
            for file_idx, info in enumerate(file_infos):
                if file_idx in failed_files:
                    print(f"\n  [{file_idx + 1}/{total_files}] SKIPPED (prior failure): {info['checkpoint_stem']}")
                    continue

                # Skip files that already have a valid checkpoint
                if has_checkpoint(
                    output_dir, stage, info["checkpoint_stem"], config_hash=_params_config_hash(info["params"], stage)
                ):
                    if verbose:
                        print(f"\n  [{file_idx + 1}/{total_files}] SKIPPED (checkpointed): {info['checkpoint_stem']}")
                    continue

                pending.append((file_idx, info))

            state_lock = threading.Lock()

            def _run_one_file(
                file_idx: int,
                info: dict,
                # Bound at definition: this closure is created inside the
                # `for stage in stage_list` loop, so a late-bound reference would
                # read whatever stage the loop had advanced to (ruff B023).
                stage: str = stage,
                state_lock: threading.Lock = state_lock,
            ) -> None:
                """Run one file through this stage, recording its outcome."""
                nonlocal stopped, last_processed_idx
                if is_stop_requested():
                    with state_lock:
                        if not stopped:
                            print(f"\n  [STOP] Stop requested — not starting {info['checkpoint_stem']}")
                        stopped = True
                        stopped_indices.add(file_idx)
                    return

                print(f"\n  [{file_idx + 1}/{total_files}] {stage}: {info['checkpoint_stem']}")
                _file_start = time.time()
                # Hashed before the run: segmentation switches a single-plane input's method in
                # these params, and a resume hashes the configured value.
                config_hash = _params_config_hash(info["params"], stage)
                try:
                    result = self._run_batch_pipeline(
                        input_path=info["input_path"],
                        output_dir=info["output_dir"],
                        stages=[stage],
                        params=info["params"],
                        gpu=gpu,
                        verbose=verbose,
                        masks_path_hint=info.get("masks_path"),
                        features_path_hint=info.get("features_path"),
                        predictions_path_hint=info.get("predictions_path"),
                    )
                    if isinstance(result, dict):
                        # `info` belongs to this file alone, so no lock is needed.
                        if result.get("masks_path"):
                            info["masks_path"] = result["masks_path"]
                        if result.get("features_path"):
                            info["features_path"] = result["features_path"]
                        if result.get("predictions_path"):
                            info["predictions_path"] = result["predictions_path"]
                        with state_lock:
                            last_processed_idx = max(last_processed_idx, file_idx)
                        # Write atomic checkpoint after successful completion
                        write_checkpoint(
                            output_dir,
                            stage,
                            info["checkpoint_stem"],
                            config_hash=config_hash,
                            duration_seconds=time.time() - _file_start,
                        )
                    elif not result:
                        with state_lock:
                            failed_files.add(file_idx)
                    else:
                        with state_lock:
                            last_processed_idx = max(last_processed_idx, file_idx)
                        write_checkpoint(
                            output_dir,
                            stage,
                            info["checkpoint_stem"],
                            config_hash=config_hash,
                            duration_seconds=time.time() - _file_start,
                        )
                except StopProcessing:
                    print("    [STOP] Processing stopped by user")
                    with state_lock:
                        stopped = True
                        stopped_indices.add(file_idx)
                except Exception as e:
                    # Name the file: with several running at once, a bare "Error:"
                    # cannot be attributed to one of them from the interleaved log.
                    print(f"    Error [{stage}] {info['checkpoint_stem']} ({info['input_path']}): {e}")
                    with state_lock:
                        failed_files.add(file_idx)

            stage_workers = max(1, int(_batch_parallel_scenes(params, stage)))
            if stage_workers > 1 and len(pending) > 1:
                workers = min(stage_workers, len(pending))
                print(f"  Running {len(pending)} file(s) with {workers} parallel worker(s) (parallel_scenes)")
                with ThreadPoolExecutor(max_workers=workers, thread_name_prefix=f"batch_{stage}") as pool:
                    list(pool.map(lambda item: _run_one_file(*item), pending))
            else:
                for pos, (file_idx, info) in enumerate(pending):
                    if stopped:
                        # Record every file this break skips. The stopped_count
                        # fallback below infers them from last_processed_idx, which
                        # is only equivalent while nothing has failed out of order.
                        stopped_indices.update(idx for idx, _ in pending[pos:])
                        break
                    _run_one_file(file_idx, info)

        # Count files that were actually processed vs stopped
        if stopped:
            stopped_count = sum(
                1
                for idx in range(total_files)
                if idx not in failed_files and (idx in stopped_indices or idx > last_processed_idx)
            )
        else:
            stopped_count = 0
        # A stop during a project-scoped stage never advances last_processed_idx. In a
        # project-only run it is still -1, so every file counts as stopped and the exit
        # code is already 1; but in a mixed run where the per-file stages all completed
        # the sum is 0, and without this flag a stopped, incomplete run would exit 0 and
        # look like a clean success to the calling .bat/CI.
        stopped_during_project_stage = stopped and stopped_count == 0
        success_count = total_files - len(failed_files) - stopped_count
        fail_count = len(failed_files)

        print(f"\n{'=' * 60}")
        # Per-file counts only mean something when a per-file stage ran; a run of only
        # project-scoped stages would otherwise report "N/N succeeded" for files that
        # were never individually processed.
        ran_per_file_stage = any(stage not in PROJECT_SCOPED_STAGES for stage in stage_list)
        if ran_per_file_stage:
            summary = f"Batch Complete: {success_count}/{total_files} succeeded, {fail_count} failed"
        else:
            summary = f"Batch Complete: {total_files} file(s) over {len(stage_list)} stage(s)"
        if stopped_count > 0 and ran_per_file_stage:
            summary += f", {stopped_count} stopped"
        elif stopped:
            summary += " — STOPPED before completion"
        if project_stage_failures:
            summary += f", stage(s) failed: {', '.join(project_stage_failures)}"
        print(summary)
        print(f"{'=' * 60}")

        # Provenance: write the processed file list (with detected crop dims) to the project
        # root — the single source of truth for the FL-processing record.
        processed_fl = _write_processed_filelist(output_dir, dataset_path, dataset_df, path_column)
        if processed_fl is not None:
            print(f"  Processed file list: {processed_fl}")

        # Freeze the applied crop box into the SOURCE file list so a GUI/pipeline rerun reuses
        # it (the apply path prefers saved coords) instead of re-detecting and drifting.
        frozen_fl = _write_crops_to_source_filelist(output_dir, path_column)
        if frozen_fl is not None:
            print(f"  Froze crop box into source file list: {frozen_fl}")

        return (
            0
            if fail_count == 0
            and stopped_count == 0
            and not stopped_during_project_stage
            and not project_stage_failures
            else 1
        )

    def _run_project_scoped_stage(
        self,
        stage: str,
        *,
        output_dir: str,
        file_infos: list[dict],
        params: dict,
        gpu: bool,
        verbose: bool,
        selected_scene_keys: list[str] | None,
        failures: list[str],
        failed_files: Collection[int] = (),
    ) -> bool:
        """Run one whole-project stage exactly once. Returns True if the run was stopped.

        Uses the GLOBAL params, not ``file_infos[0]["params"]``: the per-row overrides
        (``tp_*``, ``crop_*``, ``channels``, ``scene``, ``const_ch*``) are
        position-specific, and applying position 0's crop box or timepoint window to a
        whole-project pass is silently wrong. Every key these stages read is global; the
        overrides enter only the checkpoint key (``_project_config_hash``).

        A failure is recorded against the run, not against individual files — adding to
        ``failed_files`` would poison-pill those files out of the remaining per-file
        stages, cancelling e.g. tracking because classification failed. ``failed_files``
        (rows that failed an earlier per-file stage of this run) is only read here, to
        withhold the checkpoint.
        """
        import time

        from .utils.checkpoint import has_checkpoint, remove_checkpoint, write_checkpoint
        from .utils.stop_flag import StopProcessing, is_stop_requested

        print(f"\n{'=' * 60}")
        print(f"Stage: {stage} (project-scoped, 1 pass over {len(file_infos)} file(s))")
        print(f"{'=' * 60}")

        # Key the marker on the set of files this run covers. A bare per-stage marker
        # would make an incremental rerun (same output dir, positions appended to the
        # file list) skip the stage entirely and silently leave the new positions out.
        checkpoint_stem = _project_checkpoint_stem(file_infos)
        config_hash = _project_config_hash(params, file_infos, stage)
        if has_checkpoint(output_dir, stage, checkpoint_stem, config_hash=config_hash):
            print("  SKIPPED (checkpointed)")
            return False
        # A marker still here was written under another configuration, such as an earlier
        # timepoint window (the stem does not carry the hash). This pass replaces the outputs
        # it certified, so if the pass then fails, is stopped or withholds its own marker,
        # going back to that configuration must not match it and skip.
        try:
            remove_checkpoint(output_dir, stage, checkpoint_stem)
        except OSError as exc:
            # Running anyway would leave that marker to certify the outputs this pass replaces.
            print(f"    Error: could not remove the previous {stage} checkpoint: {exc}")
            failures.append(stage)
            return False

        # Segmentation hands back per-scene dirs; the consumers narrow to the variant.
        masks_hint = next((info.get("masks_path") for info in file_infos if info.get("masks_path")), None)
        features_hint = next((info.get("features_path") for info in file_infos if info.get("features_path")), None)
        predictions_hint = next(
            (info.get("predictions_path") for info in file_infos if info.get("predictions_path")), None
        )

        started = time.time()
        try:
            result = self._run_batch_pipeline(
                # These stages never read input_path, so pass empty rather than row 0's
                # file: a future edit that starts reading it fails loudly instead of
                # silently processing one position's worth of a whole-project pass.
                input_path="",
                # Only the tracking-profile detector reads this: one header, to recognise
                # the instrument (lattice light-sheet) when the project's raw row is blank.
                profile_input_hint=next(
                    (info.get("input_path") for info in file_infos if info.get("input_path")), None
                ),
                output_dir=str(Path(output_dir)),
                stages=[stage],
                params=params,
                gpu=gpu,
                verbose=verbose,
                masks_path_hint=masks_hint,
                features_path_hint=features_hint,
                predictions_path_hint=predictions_hint,
                selected_scene_keys=selected_scene_keys,
            )
        except StopProcessing:
            print("    [STOP] Processing stopped by user")
            return True
        except Exception as exc:  # noqa: BLE001 — one bad stage must not abort the rest
            print(f"    Error: {exc}")
            failures.append(stage)
            return False

        if isinstance(result, dict):
            # Fan artifacts out to every file so the per-file stages that follow (track
            # reads predictions_path for phenotype splitting) find them.
            for info in file_infos:
                for key in ("masks_path", "features_path", "predictions_path"):
                    if result.get(key):
                        info[key] = result[key]
            if result.get("skipped"):
                # Nothing was done, so nothing is complete — checkpointing here would
                # skip the stage forever once it is configured.
                return is_stop_requested()
        elif not result:
            failures.append(stage)
            return False

        if failed_files:
            # Those rows' preprocess or segment outputs are stale or missing, so this pass
            # read old inputs. A marker under this run's hash would certify their new
            # selection as done, and the retry that completes them would skip this stage
            # and keep the stale results. Same rule as the "skipped" branch above.
            print(f"  Not checkpointed: {len(failed_files)} file(s) failed an earlier stage; {stage} re-runs next time")
            return is_stop_requested()

        write_checkpoint(
            output_dir,
            stage,
            checkpoint_stem,
            config_hash=config_hash,
            duration_seconds=time.time() - started,
        )
        return is_stop_requested()

    def _run_batch_pipeline(
        self,
        input_path: str,
        output_dir: str,
        stages: list[str],
        params: dict,
        gpu: bool,
        verbose: bool,
        masks_path_hint: Path | None = None,
        features_path_hint: Path | None = None,
        predictions_path_hint: Path | None = None,
        selected_scene_keys: list[str] | None = None,
        profile_input_hint: str | None = None,
    ) -> bool | dict:
        """Run pipeline for one batch unit — a single file, or the whole project for
        the project-scoped stages (see ``PROJECT_SCOPED_STAGES``).

        ``selected_scene_keys`` restricts the project-scoped stages to the scenes this
        run actually covers (``--limit-stacks``, the file list's ``selected`` column,
        ``--shard-index``); ``None`` means no filter, matching the GUI when the file
        list carries no scene columns.

        Returns True/False for success/failure, or a dict with
        'success', 'masks_path', 'features_path', 'predictions_path' keys when paths are produced.
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        def _raw_param(*keys: str, allow_empty: bool = False) -> str | None:
            for key in keys:
                if not key:
                    continue
                if key not in params:
                    continue
                raw = params[key]
                if raw is None:
                    continue
                value = str(raw).strip()
                if value == "" and not allow_empty:
                    continue
                return value
            return None

        def require_param(*keys: str, allow_empty: bool = False) -> str:
            value = _raw_param(*keys, allow_empty=allow_empty)
            if value is None:
                joined = ", ".join(keys)
                raise ValueError(
                    f"Missing required processing_parameters.csv value for: {joined}. "
                    "Headless mode now requires explicit CSV values instead of falling back to hardcoded defaults."
                )
            return value

        def optional_param(*keys: str, default: str | None = None, allow_empty: bool = False) -> str | None:
            value = _raw_param(*keys, allow_empty=allow_empty)
            return default if value is None else value

        def require_param_bool(*keys: str) -> bool:
            return require_param(*keys).lower() in ("true", "1", "yes")

        def optional_param_bool(*keys: str, default: bool) -> bool:
            value = _raw_param(*keys)
            return default if value is None else value.lower() in ("true", "1", "yes")

        def require_param_float(*keys: str) -> float:
            raw = require_param(*keys)
            try:
                return float(raw)
            except Exception as exc:
                raise ValueError(f"Invalid float value for {', '.join(keys)}: {raw!r}") from exc

        def optional_param_float(*keys: str, default: float | None = None) -> float | None:
            raw = _raw_param(*keys)
            if raw is None:
                return default
            try:
                return float(raw)
            except Exception as exc:
                raise ValueError(f"Invalid float value for {', '.join(keys)}: {raw!r}") from exc

        def require_param_int(*keys: str) -> int:
            raw = require_param(*keys)
            try:
                return int(float(raw))
            except Exception as exc:
                raise ValueError(f"Invalid integer value for {', '.join(keys)}: {raw!r}") from exc

        def zarr_format_param(*keys: str) -> int | None:
            """``auto`` (the default) means "let the converter pick"; 2 and 3 pin the format."""
            raw = str(_raw_param(*keys) or "").strip().lower()
            if raw in ("", "auto", "none"):
                return 2  # historical default; v3 sharding is opt-in
            try:
                value = float(raw)
            except Exception as exc:
                raise ValueError(f"Invalid zarr_format for {', '.join(keys)}: {raw!r} (use auto, 2 or 3)") from exc
            if not value.is_integer() or int(value) not in (2, 3):
                raise ValueError(f"Invalid zarr_format for {', '.join(keys)}: {raw!r} (use auto, 2 or 3)")
            return int(value)

        def optional_param_int(*keys: str, default: int | None = None) -> int | None:
            raw = _raw_param(*keys)
            if raw is None:
                return default
            try:
                return int(float(raw))
            except Exception as exc:
                raise ValueError(f"Invalid integer value for {', '.join(keys)}: {raw!r}") from exc

        def parse_gpu_devices_param(*keys: str) -> list[int] | None:
            try:
                return _parse_gpu_devices_param_raw(_raw_param(*keys))
            except ValueError as exc:
                raise ValueError(f"Invalid GPU device value for {', '.join(keys)}: {exc}") from exc

        # Track features path produced in this run for use in classify stage
        features_path_from_run: Path | None = features_path_hint
        masks_path_from_run: Path | None = masks_path_hint
        predictions_path_from_run: Path | None = predictions_path_hint
        # Set when a stage had nothing to do; suppresses the completion checkpoint so
        # the stage runs for real once it is configured.
        stage_skipped = False

        # Run preprocessing if in stages
        if "preprocess" in stages:
            print("  Running preprocessing...")
            preprocess_request = params_to_preprocess_request(
                params,
                _coerce_input_path(input_path),
                output_path,
                project_root=output_path,
                scenes=self._parse_scene_indices(optional_param("scene")),
                use_gpu_flag=gpu,
            )

            # Handle timepoint range — clamp tp_end to the file's actual
            # timepoint count so files with fewer timepoints don't fail with
            # "Coordinate for dimension 'T' is out-of-range".
            tp_start = params.get("tp_start")
            tp_end = params.get("tp_end")
            if tp_start and tp_end:
                _tp_s = int(tp_start)
                _tp_e = int(tp_end)
                # Query the file's actual timepoint count to clamp
                try:
                    from .io.metadata_extractor import extract_metadata

                    _meta = extract_metadata(input_path)
                    _actual_tp = getattr(_meta, "num_timepoints", None) or _tp_e
                    if _actual_tp and _tp_e > int(_actual_tp):
                        print(f"  Clamping tp_end from {_tp_e} to {_actual_tp} (file has {_actual_tp} timepoints)")
                        _tp_e = int(_actual_tp)
                except Exception as e:
                    print(f"  Warning: could not query timepoint count for clamping: {e}")
                if _tp_s <= _tp_e:
                    preprocess_request.timepoints = list(range(_tp_s, _tp_e + 1))

            preprocess_result = run_preprocessing(
                preprocess_request, progress_callback=_progress_callback if verbose else None
            )
            if not preprocess_result.success:
                print(f"  Preprocessing failed: {preprocess_result.error_message}")
                return False
            # getattr: the result is only ever read for this optional report, so a
            # caller passing a lighter stand-in must not break the run.
            _summary = getattr(preprocess_result, "summary_metrics", None) or {}
            _merged_idx = _summary.get("merged_nuclei_channel_index")
            if _merged_idx is not None:
                _merge_method = _summary.get("nuclei_merge_method", "sum")
                print(f"  Dual nuclei merge complete: merged channel C{int(_merged_idx)} (method={_merge_method})")
            print("  Preprocessing complete")

        # Run segmentation if in stages
        if "segment" in stages:
            print("  Running segmentation...")

            # Find the correct preprocessed subfolder containing TIFFs
            seg_input = Path(input_path)
            file_stem = _scene_file_stem(input_path)
            preproc_dir = output_path / "preprocessed"
            input_source = None
            target_folder = ""
            use_cropped = optional_param_bool("crop_enabled", default=False)
            if preproc_dir.is_dir():
                # Map seg_nuclei_input_source (from CSV) to folder name
                _source_to_folder = {
                    "Raw (no preprocessing)": "Raw",
                    "Raw Denoised": "Raw_Denoised",
                    "Raw + Attenuation Corrected": "Raw_AttenuationCorrected",
                    "Raw + Attenuation + Denoised": "Raw_AttenuationCorrected_Denoised",
                    "Fixed Offset Corrected": "FixedOffsetCorrected",
                    "Fixed Offset Corrected Denoised": "FixedOffsetCorrected_Denoised",
                    "Fixed Offset + Attenuation Corrected": "FixedOffsetCorrected_AttenuationCorrected",
                    "Fixed Offset + Attenuation + Denoised": "FixedOffsetCorrected_AttenuationCorrected_Denoised",
                    "Black Ref Subtracted": "BROffsetCorrected",
                    "Black Ref Subtracted Denoised": "BROffsetCorrected_Denoised",
                    "Black Ref + Attenuation Corrected": "BROffsetCorrected_AttenuationCorrected",
                    "Black Ref + Attenuation + Denoised": "BROffsetCorrected_AttenuationCorrected_Denoised",
                    "Label Free": "LabelFree",  # legacy alias: older CSVs use the space variant
                    "Label-Free": "LabelFree",
                }
                # A blank cell means the registry default, auto: the folder the enabled
                # preprocessing chain writes. An explicit label is used as written.
                requested_source = optional_param("seg_nuclei_input_source", default="auto") or "auto"
                input_source = resolve_seg_input_source({**params, "seg_nuclei_input_source": requested_source})
                if input_source != requested_source:
                    print(f"  Segmentation input source auto: '{input_source}' (from the enabled preprocessing)")
                target_folder = _source_to_folder.get(input_source, "")
                # The denoise stage names its output after the *preprocessing
                # chain it actually ran*, which need not match the label picked in
                # the UI: a fixed-offset black reference produces
                # `Raw_AttenuationCorrected_Denoised`, not the
                # `BROffsetCorrected_...` the "Black Ref + ..." label maps to. When
                # the mapped folder is absent but exactly one denoised folder
                # exists, use it rather than aborting on a naming mismatch.
                if target_folder and not _folder_present(preproc_dir, target_folder):
                    denoised = _sole_denoised_folder(preproc_dir)
                    if denoised is not None:
                        print(
                            f"  Note: '{input_source}' maps to '{target_folder}', which does not exist; "
                            f"using the only denoised folder present: {denoised.name}"
                        )
                        target_folder = denoised.name.removesuffix("_Crop")
                if not target_folder:
                    # Literal folder name fallback: accept input_source values that match an
                    # actual subdirectory under preprocessed/ (e.g. "AttenuationCorrected"
                    # from a user-edited CSV) instead of failing with an empty-match error.
                    if (preproc_dir / input_source).is_dir() or (preproc_dir / f"{input_source}_Crop").is_dir():
                        target_folder = input_source

                # Also check crop suffix
                crop_enabled = require_param_bool("crop_enabled")
                seg_use_cropped = require_param_bool("seg_use_cropped")
                use_cropped = crop_enabled or seg_use_cropped

                subdirs = [d for d in preproc_dir.iterdir() if d.is_dir()]
                found = False
                matched_dirs: list[Path] = []

                # Try exact match from CSV setting first
                if target_folder:
                    # Prefer the exact crop variant that matches the user's setting
                    expected_name = f"{target_folder}_Crop" if use_cropped else target_folder
                    fallback_name = target_folder if use_cropped else f"{target_folder}_Crop"
                    variants = [d for name in (expected_name, fallback_name) for d in subdirs if d.name == name]
                    # A path naming one variant (or a scene in it) decides BEFORE either stem lookup
                    # runs. Checked per variant inside the loop, a stem match in the preferred variant
                    # won before the named fallback was ever looked at, and an empty named selection
                    # fell through to the other variant: either way, a scene the path did not name.
                    # Which variant is named is decided by containment alone, never by whether its
                    # scenes resolved: a named FLAT stage folder has no scene subfolders, and treating
                    # that as "not named" let the other variant's stem match win.
                    input_dir = Path(input_path)
                    named_dir: Path | None = None
                    if input_dir.is_dir():
                        target = input_dir.resolve()
                        # The variant itself, or a scene folder directly inside it.
                        named_dir = next((v for v in variants if v.resolve() in (target, target.parent)), None)
                    named: list[Path] | None = None
                    if named_dir is not None:
                        named = self._scene_dirs_named_by_input(
                            input_dir, named_dir, scene_value=optional_param("scene")
                        )
                        if named is None:  # the flat layout: TIFFs sit in the stage folder itself
                            named = self._resolve_batch_scene_inputs(
                                named_dir, file_stem=file_stem, scene_value=optional_param("scene")
                            )
                    if named == []:
                        scene = optional_param("scene")
                        raise FileNotFoundError(
                            f"--input_path {input_path} points into {named_dir}, but no scene folder there "
                            "holds TIFFs" + (f" for scene={scene}" if scene not in (None, "") else "") + ". "
                            "Pass a scene folder that holds the preprocessed TIFFs, or fix 'scene' in the params CSV."
                        )
                    for match_dir in variants if named_dir is None else [named_dir]:
                        if found:
                            break
                        matched_dirs.append(match_dir)
                        scene_dirs = (
                            named
                            if named is not None
                            else self._resolve_batch_scene_inputs(
                                match_dir,
                                file_stem=file_stem,
                                scene_value=optional_param("scene"),
                            )
                        )
                        if scene_dirs and any(
                            f.suffix.lower() in (".tif", ".tiff")
                            for d in scene_dirs
                            for f in d.iterdir()
                            if f.is_file()
                        ):
                            if len(scene_dirs) > 1 and self._parse_scene_indices(optional_param("scene")) is not None:
                                # An explicit selection is a request for exactly those scenes, and one
                                # run segments one folder: taking the first would drop the rest silently.
                                raise ValueError(
                                    f"'scene' selects {len(scene_dirs)} scene folders for {file_stem} "
                                    f"({', '.join(d.name for d in scene_dirs)}). One run segments one folder. "
                                    "Set 'scene' to a single index, or use `bfs batch --dataset_csv` "
                                    "to segment them all."
                                )
                            if len(scene_dirs) > 1:
                                print(
                                    f"  Warning: multiple scene directories matched for {file_stem}; "
                                    f"using first match {scene_dirs[0].name}. "
                                    f"Set 'scene' in CSV to target a specific scene."
                                )
                            seg_input = scene_dirs[0]
                            # The loop accepts `fallback_name`, i.e. the OTHER crop
                            # variant, so the folder actually chosen need not agree
                            # with the two CSV crop flags. `use_cropped` feeds
                            # `seg_output_dir`, and a run that read `<X>_Crop` while
                            # writing `segmented/<X>_<method>/` cannot be matched
                            # back to `preprocessed/<variant>` by
                            # `_resolve_features_raw_dir` -- the features stage then
                            # picks a different variant's images. Derive the flag
                            # from the folder that won.
                            use_cropped = match_dir.name == f"{target_folder}_Crop"
                            print(f"  Segmentation input ({input_source}): {seg_input}")
                            found = True

                if not found and matched_dirs:
                    # The stage folder exists; what is missing is a scene inside it. Saying
                    # "expected a folder matching X" here named a folder that was present (#906).
                    raise FileNotFoundError(
                        f"Could not resolve segmentation input source '{input_source}' from processing_parameters.csv. "
                        f"Found {', '.join(str(d) for d in matched_dirs)}, but no scene folder holding TIFFs for "
                        f"'{file_stem}' (looked for '{file_stem}_S*'). Pass the source file, that stage folder, or "
                        f"one of its scene folders as --input_path, or check 'seg_nuclei_input_source'."
                    )
                if not found:
                    crop_suffix = "_Crop" if use_cropped else ""
                    raise FileNotFoundError(
                        f"Could not resolve segmentation input source '{input_source}' from processing_parameters.csv. "
                        f"Expected a preprocessed folder matching '{target_folder}{crop_suffix}' under {preproc_dir}."
                    )

            # Route Label-Free input through lf_* channel indices the same way the
            # Streamlit segment page does. Shared normalization (Issue #245) matches
            # every reasonable variant ("Label-Free", "Label Free", "labelfree",
            # "Label_Free", "LABEL-FREE") so older/hand-edited CSVs never silently
            # fall through to fluorescent channel routing.
            from bfs2.config.preflight import nuclei_segmentation_channel
            from bfs2.utils.folder_naming import is_label_free_source

            using_lf_nuclei = is_label_free_source(input_source)
            # Shared with the preflight (bfs_check_setup), so it reports what this stage does.
            # Dual nuclei mode segments the synthetic merged channel in one pass, matching the
            # Streamlit segment page.
            nuclei_idx, nuclei_route = nuclei_segmentation_channel(params, input_source)
            if nuclei_route == "merged":
                print(f"  Dual nuclei mode: segmenting merged channel C{nuclei_idx}")
            channel = optional_param(f"ch{nuclei_idx}_name", default=f"C{nuclei_idx}") or f"C{nuclei_idx}"
            nuclei_flow_threshold = require_param_float("seg_nuclei_flow_threshold")
            nuclei_cellprob_threshold = require_param_float("seg_nuclei_cellprob_threshold")
            nuclei_min_size = require_param_int("seg_nuclei_min_size")
            nuclei_stitch_threshold = require_param_float("seg_nuclei_stitch_threshold")
            # Get cytoplasm channel index
            if using_lf_nuclei:
                cyto_idx = int(
                    optional_param("lf_cell_channel_index", default=str(nuclei_idx + 1)) or str(nuclei_idx + 1)
                )
            else:
                cyto_idx = int(optional_param("cyto_channel_index", default="1") or "1")

            # Replicate EXACTLY what the GUI does (segment.py _process_single_file):
            # 1. Discover nuclei + cyto files in the scene folder
            # 2. Build SegmentationRequest per timepoint with scene_output_dir
            # 3. Call run_segmentation() from API with shared model cache
            nuclei_pattern = f"_C{nuclei_idx}_"
            cyto_pattern = f"_C{cyto_idx}_"
            seg_input_path = Path(seg_input)
            seg_structure_enable = require_param_bool("seg_structure_enable")
            seg_structure_model = (optional_param("seg_structure_model", default="nellie") or "nellie").strip().lower()
            # Structure seg now runs as a per-scene batch (multi-channel,
            # round-robin GPU). Resolved below; executed after Cellpose for the scene.
            structure_files: list[Path] = []
            structure_scene_path: Path | None = None
            structure_channels: list[int] = []

            nuclei_files = sorted(f for f in seg_input_path.glob("*.tif") if nuclei_pattern in f.name)
            # Cells read seg_cell_input_source, which need not be the nuclei folder: auto never
            # takes the denoised one, and denoise usually writes only the nuclei channel, so
            # looking for the cell channel beside the nuclei found nothing and skipped cells.
            cyto_input_path = seg_input_path
            if optional_param_bool("seg_run_cyto", default=False) and preproc_dir.is_dir():
                cell_source = resolve_seg_input_source(params, "seg_cell_input_source")
                cell_folder = _source_to_folder.get(cell_source, cell_source)
                crop_first = (f"{cell_folder}_Crop", cell_folder)
                for name in crop_first if use_cropped else crop_first[::-1]:
                    if cell_folder and (preproc_dir / name / seg_input_path.name).is_dir():
                        cyto_input_path = preproc_dir / name / seg_input_path.name
                        break
            cyto_files = sorted(f for f in cyto_input_path.glob("*.tif") if cyto_pattern in f.name)
            from bfs2.segmentation.orchestrator import (
                extract_timepoint_from_filename,
                files_in_timepoint_window,
                staged_segmentation_window,
            )

            seg_window = staged_segmentation_window(input_path, params)
            if seg_window is not None:
                nuclei_files = files_in_timepoint_window(nuclei_files, seg_window)
                cyto_files = files_in_timepoint_window(cyto_files, seg_window)
                print(f"  Timepoint window: staged T{seg_window[0]:04d}-T{seg_window[1]:04d}")

            if not nuclei_files:
                print(f"  No nuclei files matching {nuclei_pattern} in {seg_input_path}")
                return False

            # A single-plane input segments with 2D+stitching whatever the CSV says: 3-D flows
            # on one plane returns an empty mask without an error. Resolved before the methods
            # are read, so the output folder, the requests and every later stage agree.
            from bfs2.segmentation.orchestrator import single_plane_method_updates
            from bfs2.utils.tiff_writer import tiff_plane_count

            params.update(single_plane_method_updates(params, nuclei_files[0]))
            # Without an explicit override, derive the ratio through the shared
            # resolver instead of require_param: a blank anisotropy_ratio cell is
            # recoverable from voxel_z_um / voxel_xy_um. This is the same precedence
            # bfs2.segmentation.orchestrator and params_adapter already apply, so the
            # CLI and the in-process path can't disagree on Z anisotropy, and the
            # resolver raises an actionable error only when no sampling exists at all.
            # optional_param_bool, not require_param_bool: the row is registered and migration
            # backfills it, but an EXISTING project CSV can still carry a blank cell, and a
            # blank override is "not overriding" — not a reason to abort the stage.
            if optional_param_bool("seg_anisotropy_override", default=False):
                anisotropy = require_param_float("seg_anisotropy_override_value")
            else:
                from bfs2.config.voxel_sampling import resolve_anisotropy_ratio

                anisotropy = resolve_anisotropy_ratio(params, n_planes=tiff_plane_count(nuclei_files[0]))
            # Parity with the GUI (segment.py): default both methods to "3d_flows"
            # when the CSV omits them (silent, no require_param abort), while still
            # honoring the legacy "seg_method" key for nuclei. The GUI defaults
            # cell_method independently rather than inheriting nuclei_method.
            nuclei_method = optional_param("seg_nuclei_method", "seg_method", default="3d_flows") or "3d_flows"
            cell_method = optional_param("seg_cell_method", default="3d_flows") or "3d_flows"
            nuc_method_suffix = "stitch" if nuclei_method == "2d_stitched" else "flow"
            nuc_preproc_prefix = f"seg_{nuc_method_suffix}_"
            cell_method_suffix = "stitch" if cell_method == "2d_stitched" else "flow"
            cell_preproc_prefix = f"seg_cell_{cell_method_suffix}_"

            # Build segmentation output dir matching GUI structure:
            # {project_root}/segmented/{preproc_folder}_{method}/{scene}/
            from bfs2.utils.folder_naming import get_seg_folder_name

            _preproc_folder = target_folder or "LabelFree"
            if use_cropped:
                _preproc_folder = f"{_preproc_folder}_Crop"
            seg_folder_name = get_seg_folder_name(_preproc_folder, nuclei_method)
            seg_output_dir = output_path / "segmented" / seg_folder_name

            # Scene output dir = segmented/{folder}/{scene_name}/
            scene_name = seg_input_path.name  # e.g., STEM_S0
            scene_output_dir = seg_output_dir / scene_name
            seg_skip_existing = optional_param_bool("seg_skip_if_exists", "seg_skip_existing", default=False)

            def _paired_cyto_file(file_idx: int, nuclei_file: Path) -> Path | None:
                """The cell input segmented with this nuclei file: its timepoint's, else the one at its place in the list."""
                nuc_tp = extract_timepoint_from_filename(nuclei_file.name)
                if nuc_tp is not None:
                    return next((cf for cf in cyto_files if extract_timepoint_from_filename(cf.name) == nuc_tp), None)
                return cyto_files[file_idx] if file_idx < len(cyto_files) else None

            # Skip if exists is decided per file, by the rule of the Segment page: a file is left out
            # only when every mask its run writes is there (the nuclei mask when nuclei are segmented,
            # and the cell mask when cells are). Any mask in the scene's folder used to skip the whole
            # scene, so a scene that was stopped part-way was never finished.
            seg_done_files: set[Path] = set()
            if seg_skip_existing and scene_output_dir.exists():
                from bfs2.segmentation.channel_utils import segmented_masks_present

                _nuclei_segmented = optional_param_bool("seg_run_nuclei", default=True)
                _cells_segmented = optional_param_bool("seg_run_cyto", default=False)
                _mask_stems = {f.stem.removesuffix("_cp_masks") for f in scene_output_dir.glob("*_cp_masks.tif*")}
                for file_idx, nuclei_file in enumerate(nuclei_files):
                    _nuclei_done, _cell_done = segmented_masks_present(
                        nuclei_file,
                        _paired_cyto_file(file_idx, nuclei_file) if _cells_segmented else None,
                        _mask_stems,
                        params,
                    )
                    if _mask_stems and (_nuclei_done or not _nuclei_segmented) and _cell_done:
                        seg_done_files.add(nuclei_file)

            if seg_structure_enable:
                from bfs2.segmentation.structure_segmentation import parse_structure_channels

                structure_channels = parse_structure_channels(params)
                structure_source = optional_param("seg_structure_input_source", default="Raw (no preprocessing)")
                structure_target_folder = _source_to_folder.get(structure_source or "", "")
                structure_root = None
                if structure_target_folder:
                    for subdir in subdirs:
                        if subdir.is_dir() and subdir.name in (
                            structure_target_folder,
                            f"{structure_target_folder}_Crop",
                        ):
                            structure_root = subdir
                            break
                if structure_root is None or not structure_channels:
                    print(
                        f"  Warning: structure input source '{structure_source}' could not be resolved "
                        f"or no structure channels selected (channels={structure_channels}); "
                        "structure segmentation will be skipped"
                    )
                    seg_structure_enable = False
                else:
                    structure_scene_path = structure_root / scene_name
                    if not structure_scene_path.exists():
                        structure_scene_path = structure_root
                    print(
                        f"  Structure ({seg_structure_model}): channels {structure_channels} "
                        f"from {structure_scene_path}"
                    )

            # Structure segmentation has no skip check of its own and follows the Cellpose files. With
            # every Cellpose file skipped it still runs when the scene's structure masks are not all there.
            run_structure = bool(seg_structure_enable and structure_scene_path is not None and structure_channels)
            if len(seg_done_files) == len(nuclei_files):
                masks_path_from_run = scene_output_dir
                print(f"  Segmentation input: {seg_input_path}")
                print(f"  Segmentation output: {scene_output_dir}")
                print("  Segmentation output exists, skipping")
                if run_structure and structure_scene_path is not None:
                    from bfs2.segmentation.structure_segmentation import structure_masks_missing

                    _missing = structure_masks_missing(structure_scene_path, seg_structure_model, structure_channels)
                    run_structure = _missing > 0
                    if run_structure:
                        print(f"  {_missing} structure mask(s) are missing for this scene; making them")
            else:
                scene_output_dir.mkdir(parents=True, exist_ok=True)
                if seg_done_files:
                    print(
                        f"  {len(seg_done_files)} of {len(nuclei_files)} file(s) already have their masks "
                        "and are skipped"
                    )

                print(f"  Segmentation input: {seg_input_path}")
                print(f"  Segmentation output: {scene_output_dir}")
                print(
                    f"  Nuclei: C{nuclei_idx} ({len(nuclei_files)} files), Cyto: C{cyto_idx} ({len(cyto_files)} files)"
                    + (f" from {cyto_input_path.parent.name}" if cyto_input_path != seg_input_path else "")
                )
                print(f"  Method: {nuclei_method}")

                # Pre-load models + GPU scheduler (same as GUI segment.py lines 2055-2084)
                from bfs2.segmentation.band_run3d import tile_grid_halo_of, tile_grid_of
                from bfs2.segmentation.orchestrator import (
                    ModelDependencyError,
                    _trt_cache_for,
                    preload_segmentation_models,
                )
                from bfs2.utils.gpu_scheduler import (
                    GPUDeviceScheduler,
                    autotune_gpu_slots_per_device,
                    resolve_gpu_devices,
                )
                from bfs2.utils.stop_flag import is_stop_requested

                seg_gpu_devices = parse_gpu_devices_param("seg_gpu_devices") or [0]
                seg_gpu_devices = resolve_gpu_devices(seg_gpu_devices, fallback=0, use_gpu=gpu)
                seg_slots = require_param_int("seg_gpu_slots_per_device")
                seg_auto_tune = require_param_bool("seg_gpu_auto_tune")
                # Use batch_workers from CSV (same as GUI segment.py) for autotune cap
                seg_batch_workers = optional_param_int("seg_batch_workers", default=1) or 1
                n_gpus = len(seg_gpu_devices) if gpu else 1
                batch_workers = _segmentation_batch_workers(seg_batch_workers, n_gpus, gpu)

                _runtime_key = _segmentation_runtime_key(
                    params, seg_gpu_devices, seg_slots, gpu, str(_trt_cache_for("", False, output_path))
                )
                _cached_runtime = _SEG_RUNTIME_CACHE.get(_runtime_key)
                if _cached_runtime is not None:
                    shared_scheduler, model_cache = _cached_runtime
                    seg_slots = shared_scheduler.slots_per_device if shared_scheduler.enabled else seg_slots
                else:
                    if gpu and seg_auto_tune and seg_gpu_devices:
                        tuned = [
                            autotune_gpu_slots_per_device(seg_slots, batch_workers, dev) for dev in seg_gpu_devices
                        ]
                        if tuned:
                            seg_slots = max(1, min(tuned))

                    shared_scheduler = GPUDeviceScheduler(
                        devices=seg_gpu_devices,
                        slots_per_device=seg_slots,
                        use_gpu=gpu,
                        label="cli_segmentation",
                        stop_check=is_stop_requested,
                    )
                    print(f"  GPU scheduler: {len(seg_gpu_devices)} GPU(s), {seg_slots} slots/device")

                    model_cache = None
                    try:
                        # The CSV's project_root is blank or another machine's path, so
                        # without the real output dir built-in TensorRT engines cached
                        # under the CWD (/app/.trt_cache in the container).
                        nuclei_pool, cyto_pool = preload_segmentation_models(
                            params={**params, "project_root": str(output_path)},
                            devices=seg_gpu_devices,
                            use_gpu=gpu,
                            slots_per_device=seg_slots,
                        )
                        model_cache = (nuclei_pool, cyto_pool)
                        print(f"  Model cache: nuclei={list(nuclei_pool.keys())}, cyto={list(cyto_pool.keys())}")
                    except ModelDependencyError:
                        # Fatal, as in the GUI: falling back to per-call loading silently
                        # substitutes a model and runs ~10x slower, which reads as "headless
                        # is just slow" rather than a misconfiguration.
                        raise
                    except Exception as pool_err:
                        print(f"  Warning: model pre-load failed, will load per-call: {pool_err}")
                    # Cached against the whole key, so the next scene in this process reuses
                    # the loaded models instead of paying the load again. Only on success:
                    # caching a None pool would pin every later scene in the process to
                    # per-call loading, even when the failure was transient.
                    if model_cache is not None:
                        _SEG_RUNTIME_CACHE[_runtime_key] = (shared_scheduler, model_cache)

                # Build work items (same as GUI segment.py Phase 1, lines 2319-2334)
                from concurrent.futures import ThreadPoolExecutor, as_completed

                work_items: list[tuple[int, Path, Path | None, Path | None]] = []
                for file_idx, nuclei_file in enumerate(nuclei_files):
                    if nuclei_file in seg_done_files:
                        continue
                    cyto_file = _paired_cyto_file(file_idx, nuclei_file)
                    structure_file = None
                    if seg_structure_enable and structure_files:
                        nuc_tp = extract_timepoint_from_filename(nuclei_file.name)
                        if nuc_tp is not None:
                            for sf in structure_files:
                                if extract_timepoint_from_filename(sf.name) == nuc_tp:
                                    structure_file = sf
                                    break
                        elif file_idx < len(structure_files):
                            structure_file = structure_files[file_idx]
                    work_items.append((file_idx, nuclei_file, cyto_file, structure_file))

                # Worker function (identical to GUI _process_single_file)
                def _seg_worker(
                    file_idx: int,
                    nuclei_file: Path,
                    cyto_file: Path | None,
                    structure_file: Path | None,
                ):
                    segmentation_request = SegmentationRequest(
                        input_path=seg_input_path,
                        channel=channel,
                        output_dir=scene_output_dir,
                        seg_structure_enable=seg_structure_enable and structure_file is not None,
                        seg_structure_model=cast("Literal['nellie', 'megaseg', 'subcellseg']", seg_structure_model),
                        megaseg_model_path=optional_param("megaseg_model_path", default="models/megaseg")
                        or "models/megaseg",
                        megaseg_threshold=optional_param_float("megaseg_threshold", default=0.5) or 0.5,
                        megaseg_overlap=optional_param_float("megaseg_overlap", default=0.25) or 0.25,
                        megaseg_sw_batch_size=optional_param_int("megaseg_sw_batch_size", default=1) or 1,
                        megaseg_roi_size=optional_param("megaseg_roi_size", default="", allow_empty=True) or "",
                        subcellseg_model_path=optional_param("subcellseg_model_path", default="models/subcellseg")
                        or "models/subcellseg",
                        subcellseg_threshold=optional_param_float("subcellseg_threshold", default=0.5) or 0.0,
                        subcellseg_overlap=optional_param_float("subcellseg_overlap", default=0.3) or 0.0,
                        subcellseg_sw_batch_size=optional_param_int("subcellseg_sw_batch_size", default=4) or 4,
                        nellie_track=optional_param_bool("seg_nellie_track", default=False),
                        nellie_features=optional_param_bool("seg_nellie_features", default=False),
                        nellie_device=cast(
                            "Literal['auto', 'cpu', 'gpu']",
                            optional_param("seg_nellie_device", default="auto") or "auto",
                        ),
                        nellie_low_memory=optional_param_bool("seg_nellie_low_memory", default=False),
                        nellie_max_chunk_voxels=optional_param_int("seg_nellie_max_chunk_voxels", default=int(1e6))
                        or int(1e6),
                        nellie_filter_remove_edges=optional_param_bool("seg_nellie_filter_remove_edges", default=False),
                        nellie_filter_min_radius_um=optional_param_float(
                            "seg_nellie_filter_min_radius_um", default=0.25
                        )
                        or 0.25,
                        nellie_filter_max_radius_um=optional_param_float(
                            "seg_nellie_filter_max_radius_um", default=1.75
                        )
                        or 1.75,
                        nellie_filter_alpha_sq=optional_param_float("seg_nellie_filter_alpha_sq", default=0.5) or 0.5,
                        nellie_filter_beta_sq=optional_param_float("seg_nellie_filter_beta_sq", default=0.5) or 0.5,
                        nellie_filter_frob_thresh=optional_param_float("seg_nellie_filter_frob_thresh"),
                        # 0 turns Nellie's Frobenius threshold off: only a missing value takes the default.
                        nellie_filter_frob_thresh_division=(
                            4.0
                            if (frob_div := optional_param_float("seg_nellie_filter_frob_thresh_division")) is None
                            else max(0.0, frob_div)
                        ),
                        nellie_filter_max_threshold_samples=optional_param_int(
                            "seg_nellie_filter_max_threshold_samples", default=int(1e6)
                        )
                        or int(1e6),
                        nellie_label_threshold=optional_param_float("seg_nellie_label_threshold"),
                        nellie_label_otsu_thresh_intensity=optional_param_bool(
                            "seg_nellie_label_otsu_thresh_intensity", default=False
                        ),
                        nellie_label_chunk_z=optional_param_int("seg_nellie_label_chunk_z"),
                        nellie_label_flush_interval=optional_param_int("seg_nellie_label_flush_interval", default=1)
                        or 1,
                        nellie_label_min_radius_um=optional_param_float("seg_nellie_label_min_radius_um", default=0.25)
                        or 0.25,
                        nellie_label_threshold_sampling_pixels=optional_param_int(
                            "seg_nellie_label_threshold_sampling_pixels", default=1_000_000
                        )
                        or 1_000_000,
                        nellie_label_histogram_nbins=optional_param_int("seg_nellie_label_histogram_nbins", default=256)
                        or 256,
                        nellie_network_min_radius_um=optional_param_float(
                            "seg_nellie_network_min_radius_um", default=0.20
                        )
                        or 0.20,
                        nellie_network_max_radius_um=optional_param_float(
                            "seg_nellie_network_max_radius_um", default=1.0
                        )
                        or 1.0,
                        nuclei_input_override=nuclei_file,
                        cyto_input_override=cyto_file,
                        structure_input_override=structure_file,
                        run_nuclei=require_param_bool("seg_run_nuclei"),
                        run_cyto=require_param_bool("seg_run_cyto") if cyto_file else False,
                        model_nuc=optional_param("seg_model_nuc", default="", allow_empty=True) or "",
                        model_cyto=optional_param("seg_model_cyto", default="", allow_empty=True) or "",
                        nuclei_method=as_literal(
                            nuclei_method,
                            (
                                "2d_stitched",
                                "3d_flows",
                            ),
                            field="nuclei_method",
                        ),
                        cell_method=as_literal(
                            cell_method,
                            (
                                "2d_stitched",
                                "3d_flows",
                            ),
                            field="cell_method",
                        ),
                        nuclei_flow_threshold=nuclei_flow_threshold,
                        nuclei_cellprob_threshold=nuclei_cellprob_threshold,
                        nuclei_flow3d_smooth_z=require_param_float("seg_nuclei_flow3d_smooth_z"),
                        nuclei_flow3d_smooth_xy=require_param_float("seg_nuclei_flow3d_smooth_xy"),
                        nuclei_min_size=nuclei_min_size,
                        nuclei_stitch_threshold=nuclei_stitch_threshold,
                        cell_flow_threshold=require_param_float("seg_cell_flow_threshold"),
                        cell_cellprob_threshold=require_param_float("seg_cell_cellprob_threshold"),
                        cell_flow3d_smooth_z=require_param_float("seg_cell_flow3d_smooth_z"),
                        cell_flow3d_smooth_xy=require_param_float("seg_cell_flow3d_smooth_xy"),
                        cell_min_size=require_param_int("seg_cell_min_size"),
                        cell_stitch_threshold=require_param_float("seg_cell_stitch_threshold"),
                        anisotropy=anisotropy,
                        use_gpu=gpu and require_param_bool("seg_use_gpu"),
                        gpu_device=(parse_gpu_devices_param("seg_gpu_devices") or [0])[0],
                        gpu_devices=parse_gpu_devices_param("seg_gpu_devices"),
                        gpu_slots_per_device=require_param_int("seg_gpu_slots_per_device"),
                        gpu_auto_tune=require_param_bool("seg_gpu_auto_tune"),
                        batch_size=require_param_int("seg_batch_size"),
                        downsample=require_param_int("seg_downsample"),
                        roi_enable=require_param_bool("seg_roi_enable"),
                        roi_threshold_method=require_param("seg_roi_threshold_method"),
                        roi_padding=require_param("seg_roi_padding"),
                        multi_roi=optional_param_bool("seg_multi_roi_enable", default=True),
                        max_rois=optional_param_int("seg_multi_roi_max_components", default=6) or 6,
                        obj_filtering=require_param_bool("seg_obj_filtering"),
                        min_z_slices=require_param_int("seg_min_z_slices"),
                        min_object_volume=require_param_int("seg_min_object_volume"),
                        do_merge_detection=require_param_bool("seg_enable_merged"),
                        merged_volume_threshold=require_param_float("seg_merged_volume_threshold"),
                        merged_z_peak_threshold=require_param_int("seg_merged_z_peak_threshold"),
                        merged_score_threshold=require_param_float("seg_merged_score_threshold"),
                        merged_smoothing_sigma=require_param_float("seg_merged_smoothing_sigma"),
                        merged_peak_height_ratio=require_param_float("seg_merged_peak_height_ratio"),
                        merged_peak_prominence_ratio=require_param_float("seg_merged_peak_prominence_ratio"),
                        merged_peak_distance=require_param_int("seg_merged_peak_distance"),
                        merged_padding=require_param("seg_merged_padding"),
                        merged_min_overlap_ratio=require_param_float("seg_merged_min_overlap_ratio"),
                        save_merged_analysis=require_param_bool("seg_save_merged_analysis"),
                        save_merged_crops=require_param_bool("seg_save_merged_crops"),
                        reseg_batch_size=require_param_int("seg_reseg_batch_size"),
                        relabel_mode=as_literal(
                            optional_param("seg_relabel_mode", default="cell_by_nuclei") or "cell_by_nuclei",
                            (
                                "cell_by_nuclei",
                                "nuclei_by_cell",
                                "nuclei_by_cell_expand",
                                "none",
                            ),
                            field="relabel_mode",
                        ),
                        boundary_mode=as_literal(
                            optional_param("seg_boundary_mode", default="none") or "none",
                            BOUNDARY_MODES,
                            field="boundary_mode",
                        ),
                        keep_unmatched=optional_param_bool("seg_keep_unmatched", default=False),
                        ensure_sequential=optional_param_bool("seg_ensure_sequential", default=True),
                        nuclei_percentile_low=optional_param_float(f"{nuc_preproc_prefix}percentile_low", default=1.0)
                        or 1.0,
                        nuclei_percentile_high=optional_param_float(
                            f"{nuc_preproc_prefix}percentile_high", default=90.0
                        )
                        or 90.0,
                        nuclei_norm3d=optional_param_bool(f"{nuc_preproc_prefix}norm3d", default=True),
                        nuclei_invert=optional_param_bool(f"{nuc_preproc_prefix}invert", default=False),
                        cell_percentile_low=optional_param_float(f"{cell_preproc_prefix}percentile_low", default=1.0)
                        or 1.0,
                        cell_percentile_high=optional_param_float(f"{cell_preproc_prefix}percentile_high", default=90.0)
                        or 90.0,
                        cell_norm3d=optional_param_bool(f"{cell_preproc_prefix}norm3d", default=True),
                        cell_invert=optional_param_bool(f"{cell_preproc_prefix}invert", default=False),
                        debug_mode=require_param_bool("seg_debug_mode"),
                        verbose_logging=optional_param_bool("seg_verbose_logging", default=True),
                        save_preprocess_crops=require_param_bool("seg_save_preprocess_crops"),
                        save_preprocess_seg_crops=require_param_bool("seg_save_preprocess_seg_crops"),
                        save_roi_visualization=optional_param_bool("seg_save_roi_visualization", default=False),
                        save_roi_binary_mask=optional_param_bool("seg_save_roi_binary_mask", default=False),
                        load_from_seg_crops=optional_param_bool("seg_load_from_seg_crops", default=False),
                        fix_fragments_before=optional_param_bool("seg_fix_fragments_before", default=False),
                        fix_fragments_after=optional_param_bool("seg_fix_fragments_after", default=False),
                        fragment_max_pct=(optional_param_float("seg_fragment_max_pct", default=10.0) or 10.0) / 100.0,
                        use_3d=nuclei_method == "3d_flows",
                        use_tensorrt=optional_param_bool("seg_use_tensorrt", default=True),
                        tensorrt_exact=optional_param_bool("seg_tensorrt_exact", default=False),
                        generate_performance_report=optional_param_bool(
                            "seg_generate_performance_report", default=False
                        ),
                        memfix=optional_param("seg_memfix", default="") or "",
                        band_ram_gb=optional_param_float("seg_band_ram_gb"),
                        band_dir=optional_param("seg_band_dir", default="") or "",
                        ooc_ram_gb=optional_param_float("seg_ooc_ram_gb"),
                        ooc_dir=optional_param("seg_ooc_dir", default="") or "",
                        tile_grid=tile_grid_of(params),
                        tile_grid_halo=tile_grid_halo_of(params),
                        skip_existing=seg_skip_existing,
                        extra_params=params,
                    )

                    segmentation_result = run_segmentation(
                        segmentation_request,
                        gpu_scheduler=shared_scheduler,
                        model_cache=model_cache,
                    )
                    if segmentation_result.success:
                        return (file_idx, nuclei_file.name, True, segmentation_result.num_objects, None)
                    return (file_idx, nuclei_file.name, False, 0, segmentation_result.error_message)

                # Write project-level processing log for segmentation.
                # (run_segmentation writes a per-scene log to scene_output_dir, but the
                # user expects ALL stage logs under {project}/performance_reports/ProcessingLogs/.)
                from .utils.processing_log import complete_processing_log, write_processing_log

                _seg_log_request = SegmentationRequest(
                    input_path=seg_input_path,
                    channel=channel,
                    output_dir=output_path,
                    run_nuclei=require_param_bool("seg_run_nuclei"),
                    run_cyto=require_param_bool("seg_run_cyto"),
                    model_nuc=optional_param("seg_model_nuc", default="", allow_empty=True) or "",
                    model_cyto=optional_param("seg_model_cyto", default="", allow_empty=True) or "",
                    model_type=optional_param("seg_model_type", default="cpsam") or "cpsam",
                    nuclei_method=as_literal(
                        nuclei_method,
                        (
                            "2d_stitched",
                            "3d_flows",
                        ),
                        field="nuclei_method",
                    ),
                    cell_method=as_literal(
                        cell_method,
                        (
                            "2d_stitched",
                            "3d_flows",
                        ),
                        field="cell_method",
                    ),
                    nuclei_flow_threshold=nuclei_flow_threshold,
                    nuclei_cellprob_threshold=nuclei_cellprob_threshold,
                    nuclei_flow3d_smooth_z=require_param_float("seg_nuclei_flow3d_smooth_z"),
                    nuclei_flow3d_smooth_xy=require_param_float("seg_nuclei_flow3d_smooth_xy"),
                    nuclei_min_size=nuclei_min_size,
                    nuclei_stitch_threshold=nuclei_stitch_threshold,
                    cell_flow_threshold=require_param_float("seg_cell_flow_threshold"),
                    cell_cellprob_threshold=require_param_float("seg_cell_cellprob_threshold"),
                    cell_flow3d_smooth_z=require_param_float("seg_cell_flow3d_smooth_z"),
                    cell_flow3d_smooth_xy=require_param_float("seg_cell_flow3d_smooth_xy"),
                    cell_min_size=require_param_int("seg_cell_min_size"),
                    cell_stitch_threshold=require_param_float("seg_cell_stitch_threshold"),
                    anisotropy=anisotropy,
                    use_gpu=gpu and require_param_bool("seg_use_gpu"),
                    gpu_device=(parse_gpu_devices_param("seg_gpu_devices") or [0])[0],
                    gpu_devices=parse_gpu_devices_param("seg_gpu_devices"),
                    gpu_slots_per_device=seg_slots,
                    gpu_auto_tune=require_param_bool("seg_gpu_auto_tune"),
                    batch_size=require_param_int("seg_batch_size"),
                    downsample=require_param_int("seg_downsample"),
                    roi_enable=require_param_bool("seg_roi_enable"),
                    roi_threshold_method=require_param("seg_roi_threshold_method"),
                    roi_padding=require_param("seg_roi_padding"),
                    multi_roi=optional_param_bool("seg_multi_roi_enable", default=True),
                    max_rois=optional_param_int("seg_multi_roi_max_components", default=6) or 6,
                    obj_filtering=require_param_bool("seg_obj_filtering"),
                    min_z_slices=require_param_int("seg_min_z_slices"),
                    min_object_volume=require_param_int("seg_min_object_volume"),
                    do_merge_detection=require_param_bool("seg_enable_merged"),
                    merged_volume_threshold=require_param_float("seg_merged_volume_threshold"),
                    merged_z_peak_threshold=require_param_int("seg_merged_z_peak_threshold"),
                    merged_score_threshold=require_param_float("seg_merged_score_threshold"),
                    merged_smoothing_sigma=require_param_float("seg_merged_smoothing_sigma"),
                    merged_peak_height_ratio=require_param_float("seg_merged_peak_height_ratio"),
                    merged_peak_prominence_ratio=require_param_float("seg_merged_peak_prominence_ratio"),
                    merged_peak_distance=require_param_int("seg_merged_peak_distance"),
                    merged_padding=require_param("seg_merged_padding"),
                    merged_min_overlap_ratio=require_param_float("seg_merged_min_overlap_ratio"),
                    save_merged_analysis=require_param_bool("seg_save_merged_analysis"),
                    save_merged_crops=require_param_bool("seg_save_merged_crops"),
                    reseg_batch_size=require_param_int("seg_reseg_batch_size"),
                    relabel_mode=as_literal(
                        optional_param("seg_relabel_mode", default="cell_by_nuclei") or "cell_by_nuclei",
                        (
                            "cell_by_nuclei",
                            "nuclei_by_cell",
                            "nuclei_by_cell_expand",
                            "none",
                        ),
                        field="relabel_mode",
                    ),
                    boundary_mode=as_literal(
                        optional_param("seg_boundary_mode", default="none") or "none",
                        BOUNDARY_MODES,
                        field="boundary_mode",
                    ),
                    keep_unmatched=optional_param_bool("seg_keep_unmatched", default=False),
                    ensure_sequential=optional_param_bool("seg_ensure_sequential", default=True),
                    nuclei_percentile_low=optional_param_float(f"{nuc_preproc_prefix}percentile_low", default=1.0)
                    or 1.0,
                    nuclei_percentile_high=optional_param_float(f"{nuc_preproc_prefix}percentile_high", default=90.0)
                    or 90.0,
                    nuclei_norm3d=optional_param_bool(f"{nuc_preproc_prefix}norm3d", default=True),
                    nuclei_invert=optional_param_bool(f"{nuc_preproc_prefix}invert", default=False),
                    cell_percentile_low=optional_param_float(f"{cell_preproc_prefix}percentile_low", default=1.0)
                    or 1.0,
                    cell_percentile_high=optional_param_float(f"{cell_preproc_prefix}percentile_high", default=90.0)
                    or 90.0,
                    cell_norm3d=optional_param_bool(f"{cell_preproc_prefix}norm3d", default=True),
                    cell_invert=optional_param_bool(f"{cell_preproc_prefix}invert", default=False),
                    debug_mode=require_param_bool("seg_debug_mode"),
                    verbose_logging=optional_param_bool("seg_verbose_logging", default=True),
                    save_preprocess_crops=require_param_bool("seg_save_preprocess_crops"),
                    save_preprocess_seg_crops=require_param_bool("seg_save_preprocess_seg_crops"),
                    save_roi_visualization=optional_param_bool("seg_save_roi_visualization", default=False),
                    save_roi_binary_mask=optional_param_bool("seg_save_roi_binary_mask", default=False),
                    load_from_seg_crops=optional_param_bool("seg_load_from_seg_crops", default=False),
                    fix_fragments_before=optional_param_bool("seg_fix_fragments_before", default=False),
                    fix_fragments_after=optional_param_bool("seg_fix_fragments_after", default=False),
                    fragment_max_pct=(optional_param_float("seg_fragment_max_pct", default=10.0) or 10.0) / 100.0,
                    use_3d=nuclei_method == "3d_flows",
                    use_tensorrt=optional_param_bool("seg_use_tensorrt", default=True),
                    tensorrt_exact=optional_param_bool("seg_tensorrt_exact", default=False),
                    generate_performance_report=optional_param_bool("seg_generate_performance_report", default=False),
                    memfix=optional_param("seg_memfix", default="") or "",
                    band_ram_gb=optional_param_float("seg_band_ram_gb"),
                    band_dir=optional_param("seg_band_dir", default="") or "",
                    ooc_ram_gb=optional_param_float("seg_ooc_ram_gb"),
                    ooc_dir=optional_param("seg_ooc_dir", default="") or "",
                    tile_grid=tile_grid_of(params),
                    tile_grid_halo=tile_grid_halo_of(params),
                    skip_existing=seg_skip_existing,
                    extra_params=params,
                )
                _seg_log_path = write_processing_log(_seg_log_request, "segmentation", output_path)
                _seg_start_time = time.perf_counter()

                # Phase 2: ThreadPoolExecutor, capped to the total GPU slots exactly as
                # the GUI does. Each worker needs a model from the pool, so surplus
                # workers just block in _borrow_model_from_pool — which POLLS every 30s,
                # so a thread that misses the queue idles well past the model becoming
                # free. The old `3 * n_gpus` also ignored seg_batch_workers entirely.
                n_gpus = len(seg_gpu_devices) if gpu else 1
                n_workers = (
                    _segmentation_worker_count(batch_workers, seg_slots, n_gpus, gpu) if len(work_items) > 1 else 1
                )

                print(f"  Processing {len(work_items)} timepoints with {n_workers} workers on {n_gpus} GPU(s)")

                # Two parallelism layers must not both claim the same GPUs: this
                # loop pins each worker to a scheduler-assigned device, so the
                # nuclei/cyto compartment split inside run_segmentation may only
                # take a second device when this loop is single-threaded. The rule
                # itself lives in compartment_split_policy so this path, the
                # Streamlit loop and run_segmentation_batch cannot drift apart.
                # params is passed to the request as extra_params by reference, so
                # stamping it here covers every worker.
                from bfs2.segmentation.orchestrator import SPLIT_FLAG, compartment_split_policy

                params[SPLIT_FLAG] = compartment_split_policy(n_workers=n_workers)

                processed_count = 0
                failed_count = 0

                if n_workers > 1 and len(work_items) > 1:
                    with ThreadPoolExecutor(max_workers=n_workers) as executor:
                        futures = {
                            executor.submit(_seg_worker, fi, nf, cf, sf): nf.name for fi, nf, cf, sf in work_items
                        }
                        for future in as_completed(futures):
                            _fi, fname, success, _n_obj, err = future.result()
                            if success:
                                processed_count += 1
                            else:
                                failed_count += 1
                                print(f"    FAILED: {fname}: {err}")
                else:
                    for fi, nf, cf, sf in work_items:
                        _fi_out, fname, success, _n_obj, err = _seg_worker(fi, nf, cf, sf)
                        if success:
                            processed_count += 1
                        else:
                            failed_count += 1
                            print(f"    FAILED: {fname}: {err}")

                # Complete the project-level segmentation processing log
                _seg_duration = time.perf_counter() - _seg_start_time
                complete_processing_log(_seg_log_path, _seg_duration)

                if processed_count == 0:
                    print("  Segmentation failed: no files processed")
                    return False
                masks_path_from_run = scene_output_dir
                if failed_count > 0:
                    print(
                        f"  Segmentation partially failed: {processed_count}/{len(work_items)} succeeded, "
                        f"{failed_count} failed"
                    )
                    return False
                print(f"  Segmentation complete: {processed_count}/{len(work_items)} timepoints")

            # ---- Structure segmentation (Nellie / MegaSeg / SubCellSeg): per-scene batch ----
            # Written to segmented/<input folder>_<engine>/<scene>, multi-channel, round-robin GPU.
            if run_structure and structure_scene_path is not None:
                try:
                    from bfs2.segmentation.structure_segmentation import (
                        run_structure_segmentation_batch,
                        structure_output_dirs,
                    )
                    from bfs2.utils.gpu_scheduler import resolve_gpu_devices

                    _struct_out = structure_output_dirs(structure_scene_path, seg_structure_model).values()
                    print(
                        f"  Structure segmentation ({seg_structure_model}): "
                        f"channels {structure_channels} -> {', '.join(map(str, _struct_out))}"
                    )
                    _struct_res = run_structure_segmentation_batch(
                        structure_input_dir=structure_scene_path,
                        method=seg_structure_model,
                        channels=structure_channels,
                        params=params,
                        gpu_devices=resolve_gpu_devices(
                            parse_gpu_devices_param("seg_gpu_devices") or [0], fallback=0, use_gpu=gpu
                        ),
                        slots_per_device=require_param_int("seg_gpu_slots_per_device"),
                        use_gpu=gpu and require_param_bool("seg_use_gpu"),
                        megaseg_model_path=optional_param("megaseg_model_path", default="models/megaseg")
                        or "models/megaseg",
                    )
                    print(
                        f"  Structure segmentation complete: {_struct_res['processed']} mask(s), "
                        f"{_struct_res['failed']} failed"
                    )
                except Exception as _struct_err:
                    print(f"  Structure segmentation failed (non-fatal): {_struct_err}")

        # Run features if in stages (before classify and track, matching GUI order)
        if "features" in stages:
            print("  Running feature extraction...")
            # Mask sets configured in the GUI, as (dir, pattern, label). Parsed
            # unconditionally so every compartment reaches feature extraction, not just
            # the primary dir — otherwise headless measures nuclei only while the GUI
            # measures every selected mask set.
            mask_sets: list[tuple[str, str, str]] = []
            try:
                masks_count = optional_param_int("feat_masks_count", default=0) or 0
            except (ValueError, TypeError):
                # Malformed value in a headless CSV must not abort the run; fall
                # back to 0 (then the feat_mask_sets blob / auto-discovery below).
                masks_count = 0
            for idx in range(masks_count):
                indexed_dir = optional_param(f"feat_mask_dir_{idx}", default="") or ""
                if not indexed_dir:
                    continue
                mask_sets.append(
                    (
                        indexed_dir,
                        optional_param(f"feat_mask_pattern_{idx}", default="*.tif") or "*.tif",
                        optional_param(f"feat_mask_label_{idx}", default="nuclei") or "nuclei",
                    )
                )
            if not mask_sets:
                # Indexed feat_mask_dir_{i} rows are unregistered and get pruned on a
                # fresh-defaults reload; the registered feat_mask_sets JSON blob survives.
                mask_sets = deserialize_mask_sets(optional_param("feat_mask_sets", default="", allow_empty=True) or "")

            if masks_path_from_run:
                # Segmentation hands back a PER-SCENE dir; features measures a whole
                # variant (see _segmentation_variant_dir).
                masks_dir = _segmentation_variant_dir(output_path, Path(masks_path_from_run))
            else:
                masks_dir = None
                for dir_name, _pattern, _label in mask_sets:
                    if dir_name and (output_path / dir_name).is_dir():
                        masks_dir = output_path / dir_name
                        break  # Use first valid mask dir as primary

                if masks_dir is None:
                    # Fallback: find ALL segmentation subdirs (not just the first)
                    seg_dir = output_path / "segmented"
                    if seg_dir.is_dir():
                        masks_dir = seg_dir
                        # Prefer directories matching the segmentation input source
                        for subdir in sorted(seg_dir.iterdir()):
                            if subdir.is_dir() and any(subdir.rglob("*_cp_masks*.tif")):
                                masks_dir = subdir
                                break
                    else:
                        masks_dir = output_path / "masks"
            # Optional, not required: the GUI derives the source from
            # scan_preprocessing_directories when the CSV is blank (features.py
            # render path), and _resolve_features_raw_dir already prefers the
            # variant matching masks_dir — so a blank cell must not abort the run.
            feat_input_source = optional_param("feat_input_source", default="", allow_empty=True) or ""
            raw_dir = _resolve_features_raw_dir(
                output_path,
                feat_input_source,
                masks_dir,
                crop_enabled=optional_param_bool("crop_enabled", default=False),
            )
            feat_output_format = optional_param("feature_output_format", default="parquet") or "parquet"
            feat_skip_existing = optional_param_bool("feat_skip_if_exists", "feat_skip_existing", default=False)
            _skip_features = False
            if feat_skip_existing:
                existing_features = _find_existing_features_output(output_path, feat_input_source, feat_output_format)
                if existing_features is not None:
                    features_path_from_run = existing_features
                    print(f"  Feature output exists at {existing_features}, skipping")
                    _skip_features = True
            if not _skip_features:
                # Get channels
                channels_str = (
                    optional_param("feat_selected_channels", "feature_channels", default="", allow_empty=True) or ""
                )
                channels = [c.strip() for c in channels_str.split(",") if c.strip()]

                # Compartments, matching the GUI's run_features_action. The FIRST entry
                # must be the project-relative form of the masks_dir actually passed:
                # batch_processor._resolve_comp_masks_dir_for infers the project root by
                # walking masks_dir up len(compartments[0]["dir"].parts) levels, so a
                # stale CSV entry there would resolve every other compartment to garbage.
                compartments = _feature_compartments(output_path, masks_dir, mask_sets)

                features_request = params_to_feature_request(
                    params,
                    masks_dir,
                    raw_dir,
                    output_path,
                    channels,
                    use_gpu_flag=gpu,
                    compartments=compartments,
                    selected_scene_keys=selected_scene_keys,
                )

                features_result = run_features(
                    features_request, progress_callback=_progress_callback if verbose else None
                )
                if not features_result.success:
                    print(f"  Feature extraction failed: {features_result.error_message}")
                    return False
                features_path_from_run = getattr(features_result, "features_path", None)
                print(
                    f"  Features complete: {features_result.num_objects} objects, {features_result.num_features} features"
                )
                if not features_result.num_objects or not (
                    features_path_from_run and Path(features_path_from_run).is_file()
                ):
                    # Every mask was empty, so no table was written (a file under the same
                    # name is an earlier run's). Nothing is complete: a checkpoint here skipped
                    # the stage on every rerun, even after new masks gave it something to measure.
                    print("  No features table was written; the stage is not checkpointed, so a rerun measures again")
                    features_path_from_run = None
                    stage_skipped = True

        # Run classification if in stages
        if "classify" in stages:
            print("  Running classification...")
            features_file = optional_param("cls_features_file", default="", allow_empty=True) or ""
            # Prefer the artifact produced by the features stage in this run
            if not features_file and features_path_from_run:
                features_file = str(features_path_from_run)
            if not features_file:
                # Auto-detect features file from output using configured format.
                # run_features writes to features/ (api.py); FEATURES/ is the legacy
                # spelling. Probe both, like the GUI (classification.py), so this
                # works on case-sensitive filesystems too.
                # optional_param, not require_param: the features stage reads this same
                # key with a "parquet" default, so a blank cell that features tolerates
                # must not abort classify. The fallback below probes every supported
                # extension anyway, so this only picks the preferred pattern.
                fmt = optional_param("feature_output_format", default="parquet") or "parquet"
                ext_map = {"parquet": "*.parquet", "csv": "*.csv", "hdf5": "*.h5"}
                pattern = ext_map.get(fmt, "*.parquet")

                # Pick by mtime across BOTH dirs and, in the fallback, across all formats.
                # The table name is prefixed with feat_input_source, so name order picks by
                # variant rather than by recency; and stopping at the first dir or the
                # first extension that has any match would let an older table beat a newer
                # one just for being in features/ rather than FEATURES/, or .parquet
                # rather than .csv.
                # Prefer the main table: the structure, Nellie and compartment tables are
                # written after it, so "newest" alone would pick one of them. Any file is
                # still accepted when none carries the standard name.
                from bfs2.utils.folder_naming import prefer_main_features_tables

                feat_dirs = [d for d in (output_path / "features", output_path / "FEATURES") if d.exists()]
                candidates = prefer_main_features_tables(
                    [path for feat_dir in feat_dirs for path in feat_dir.glob(pattern)]
                )
                if not candidates:
                    candidates = prefer_main_features_tables(
                        [
                            path
                            for feat_dir in feat_dirs
                            for fallback_pattern in ("*.parquet", "*.csv", "*.h5")
                            for path in feat_dir.glob(fallback_pattern)
                        ]
                    )
                if candidates:
                    features_file = str(max(candidates, key=lambda p: p.stat().st_mtime))

            if not features_file:
                print("  Classification failed: no features file found in features/ or FEATURES/")
                return False
            else:
                cls_request = ClassificationRequest(
                    features_path=Path(features_file),
                    output_dir=output_path,
                    model_path=Path(optional_param("cls_model_file", default="", allow_empty=True) or "")
                    if optional_param("cls_model_file", default="", allow_empty=True)
                    else None,
                    annotations_path=(
                        Path(optional_param("cls_annotations_file", default="", allow_empty=True) or "")
                        if optional_param("cls_annotations_file", default="", allow_empty=True)
                        else None
                    ),
                    classifier_type=cast(
                        "Literal['random_forest', 'gradient_boost', 'svm', 'ridge', 'logistic']",
                        require_param("cls_model_type"),
                    ),
                    use_gpu=gpu and require_param_bool("classify_use_gpu"),
                    feature_families=optional_param("cls_feature_families", default="", allow_empty=True) or "",
                )

                classification_result = run_classification(
                    cls_request, progress_callback=_progress_callback if verbose else None
                )
                if not classification_result.success:
                    print(f"  Classification failed: {classification_result.error_message}")
                    return False
                print("  Classification complete")
                predictions_path_from_run = getattr(classification_result, "predictions_path", None)

        # --- profiling (W6): well profiles + retrieval metrics from the features table
        if "profiling" in stages:
            from bfs2.adapters.params_adapter import params_to_profiling_request
            from bfs2.api import run_profiling

            print("  Running profiling...")
            prof_request = params_to_profiling_request(params, output_path)
            if prof_request.feature_table is None and features_path_from_run and Path(features_path_from_run).is_file():
                prof_request.feature_table = Path(features_path_from_run)
            prof_result = run_profiling(
                prof_request,
                progress_callback=_progress_callback if verbose else None,
                output_callback=lambda message: print(f"    {message}"),
            )
            if not prof_result.success:
                print(f"  Profiling failed: {prof_result.error_message}")
                return False
            print(f"  Profiling complete: {prof_result.n_profiles} profiles -> {prof_result.output_dir}")

        # Run tracking if in stages (after features and classify, matching GUI order)
        if "track" in stages:
            print("  Running tracking...")
            # Same rule as the Track page: a project still on track_profile=auto gets the
            # profile its acquisition calls for (lattice light-sheet -> "lattice"), written
            # only into settings still at their defaults. Rebinding (not mutating) keeps the
            # caller's dict -- and so the next project in this batch -- untouched.
            from bfs2.tracking.profiles import raw_input_for_profile, read_profile_metadata, tracking_profile_setup

            profile_setup = tracking_profile_setup(
                read_profile_metadata(input_path or profile_input_hint or raw_input_for_profile(params)), params
            )
            if profile_setup.profile and profile_setup.updates:
                params = {**params, **{k: str(v) for k, v in profile_setup.updates.items()}}
                applied = ", ".join(f"{k}={v}" for k, v in profile_setup.updates.items() if k != "track_profile")
                print(f"  Tracking profile '{profile_setup.profile}' applied ({profile_setup.reason}): {applied}")
                if profile_setup.kept:
                    print(f"  Kept your own values: {profile_setup.kept}")
            elif verbose:
                print(f"  Tracking profile: none applied ({profile_setup.reason})")
            # Narrow a per-scene segmentation artifact to its variant dir:
            # _resolve_tracking_masks_dir returns the hint verbatim, and tracking runs
            # once for the project (scene filtering is selected_scene_keys' job), so a
            # scene dir here would silently track a single position.
            _track_masks_hint = (
                _segmentation_variant_dir(output_path, Path(masks_path_from_run)) if masks_path_from_run else None
            )
            masks_dir = _resolve_tracking_masks_dir(output_path, params, _track_masks_hint)
            track_output_dir = _resolve_tracking_output_dir(output_path, masks_dir)
            track_skip_existing = optional_param_bool("track_skip_existing", default=False)
            # Same precedence as the GUI's _get_tracking_mask_channel_index
            # (ui/streamlit_app/pages/track.py): an explicit
            # track_mask_channel_index wins, then lf_nuclei_channel_index when the
            # masks come from a label-free source — segment writes those masks at
            # the virtual nuclei channel, not at nuclei_channel_index.
            track_mask_channel_index = optional_param_int("track_mask_channel_index")
            if track_mask_channel_index is None and "labelfree" in masks_dir.name.lower():
                track_mask_channel_index = optional_param_int("lf_nuclei_channel_index")
            if track_mask_channel_index is None:
                track_mask_channel_index = optional_param_int("nuclei_channel_index")
            # Skip if exists is decided per position: with every position tracked there is
            # nothing to do; with some tracked, run_tracking tracks the rest and leaves the
            # tracked ones as they are.
            _skip_track = False
            if track_skip_existing:
                from bfs2.api import tracking_skip_status

                _tracked_positions, _pending_positions = tracking_skip_status(
                    masks_dir,
                    track_output_dir,
                    nuclei_channel_index=track_mask_channel_index,
                    selected_scene_keys=selected_scene_keys,
                )
                if _tracked_positions and not _pending_positions:
                    print(f"  Tracking output exists in {track_output_dir}, skipping")
                    _skip_track = True
                elif _tracked_positions:
                    print(
                        f"  {len(_tracked_positions)} position(s) already have tracking output in "
                        f"{track_output_dir} and are skipped; tracking the other {len(_pending_positions)}"
                    )
            if not _skip_track:
                voxel_xy_um = optional_param_float("voxel_xy_um")
                # Called for its side effect: it raises when voxel_z_um is unusable,
                # which is the guard against a silent isotropic fallback on 3D data.
                optional_param_float("voxel_z_um")
                use_physical_units = optional_param_bool("track_physical_units", default=False)

                # Declared across both arms: the pixel branch can assign the
                # "auto" sentinel, the physical-units branch only a float.
                search_radius: float | str
                if use_physical_units:
                    if voxel_xy_um in (None, 0):
                        raise ValueError(
                            "track_physical_units is enabled, but voxel_xy_um is missing from processing_parameters.csv."
                        )
                    # A blank cell falls back to the GUI's 25 um (pages/track.py).
                    search_radius = optional_param_float("track_search_radius_um", default=25.0) / voxel_xy_um
                else:
                    search_radius_raw = require_param("track_search_radius")
                    if search_radius_raw.lower() == "auto":
                        search_radius = "auto"
                    else:
                        search_radius = require_param_float("track_search_radius")
                # z_scale is derived from voxel_z_um/voxel_xy_um when
                # anisotropy_ratio is blank, and raises if sampling is undefined
                # — never a silent isotropic (z_scale=1) fallback on 3D data.
                from bfs2.config.voxel_sampling import resolve_track_z_scale

                # Side effect only: resolve_track_z_scale RAISES when neither voxel
                # sampling nor a usable anisotropy_ratio exists -- never a silent 1.0
                # on a stack (single-plane masks have no Z distances to scale).
                from bfs2.utils.tiff_writer import mask_plane_count

                resolve_track_z_scale(params, n_planes=mask_plane_count(masks_dir))
                # Build through the SAME adapter the GUI and every other stage use.
                # Hand-rolling this read 38 of the CSV's tracking keys and silently
                # ignored 28 others -- including track_gap_closing, track_max_gap,
                # track_search_radius, track_skip_existing and every corrective pass --
                # so a headless batch run could not match a GUI run. preprocessing
                # (params_to_preprocess_request) and features (params_to_feature_request)
                # already route this way in this same loop.
                tracking_request = params_to_tracking_request(
                    params,
                    masks_dir=masks_dir,
                    output_dir=track_output_dir,
                )
                # Values batch resolves itself, which the CSV cannot express: the
                # segmentation-variant masks dir, this run's scene selection, and the
                # channel/search-radius the surrounding code already computed. The
                # adapter agrees with batch on search_radius in both the pixel and
                # physical-units branches (verified), so it is re-applied for
                # provenance rather than to change the value.
                tracking_request = dataclasses.replace(
                    tracking_request,
                    masks_dir=masks_dir,
                    output_dir=track_output_dir,
                    # The CLI --gpu flag gates every stage; the CSV alone cannot turn it back on.
                    use_gpu=bool(gpu) and bool(tracking_request.use_gpu),
                    nuclei_channel_index=track_mask_channel_index,
                    search_radius=search_radius,
                    skip_existing=track_skip_existing,
                    selected_scene_keys=selected_scene_keys,
                    # Computed from THIS run's classification output; the adapter can only
                    # read a CSV string, which resolves to '' and would silently disable
                    # phenotype splitting while still reporting it as enabled.
                    phenotype_split_predictions=_resolve_predictions_path(
                        output_path, params, predictions_artifact=predictions_path_from_run
                    ),
                )

                tracking_result = run_tracking(
                    tracking_request, progress_callback=_progress_callback if verbose else None
                )
                if not tracking_result.success:
                    print(f"  Tracking failed: {tracking_result.error_message}")
                    return False
                print(f"  Tracking complete: {tracking_result.num_tracks} tracks")

                # Write project-level manifest so it lands under
                # {project}/manifest_logs/ instead of inside tracked/subfolder/.
                from .io.manifest import write_run_manifest

                try:
                    write_run_manifest(tracking_request, tracking_result, output_dir=output_path)
                except Exception as e:
                    print(f"  Warning: failed to write tracking manifest: {e}")

        # Run plugins BEFORE postprocess so plugin outputs are on disk when
        # postprocess's discover_plugin_outputs/manifest pass walks
        # plugin_output/. ``plugin_selected`` is stored in the CSV as a
        # comma-separated list (a single name still works); discovery scans
        # both the project's plugins/ dir and the installed bfs2/plugins/
        # package dir so headless runs work even before any project-local
        # plugin has been added.
        if "plugins" in stages:
            raw_selected = optional_param("plugin_selected", default=None)
            selected_names = [n.strip() for n in str(raw_selected).split(",") if n.strip()] if raw_selected else []
            if not selected_names:
                # Not a failure: `plugins` is in DEFAULT_WORKFLOW_STAGES, and a plate
                # with no plugins configured is a normal run, not a broken one. But
                # flag the result as skipped so the batch runner writes NO checkpoint
                # — otherwise the stage stays skipped forever once the CSV is fixed.
                print(
                    "  Skipping plugins: no plugins selected. Set `plugin_selected` in "
                    "processing_parameters.csv to a comma-separated list of plugin names "
                    "to enable this stage."
                )
                stage_skipped = True
            else:
                from bfs2.api import run_plugins
                from bfs2.plugins import builtin_plugins_dir, discover_all_plugins
                from bfs2.types.requests import PluginsRequest

                project_plugins_dir = output_path / "plugins"
                builtin_dir = builtin_plugins_dir()
                discovered = discover_all_plugins(project_plugins_dir, builtin_dir)
                if not discovered:
                    print(f"  Error: no plugins discoverable in either {project_plugins_dir} or {builtin_dir}")
                    return False

                # Translate CSV plugin_<id>_<key> entries into per-plugin
                # widget kwargs once (only for plugins we'll actually run).
                plugin_params: dict[str, dict[str, Any]] = {}
                for name in selected_names:
                    if name in discovered:
                        plugin = discovered[name]
                        plugin_params[plugin.plugin_id] = _extract_plugin_params(plugin, params, output_path)

                input_images = _collect_input_images_headless(output_path)
                print(f"  Running {len(selected_names)} plugin(s): {', '.join(selected_names)}")

                plugins_request = PluginsRequest(
                    output_dir=output_path,
                    plugin_names=selected_names,
                    plugin_params=plugin_params,
                    project_plugins_dir=project_plugins_dir,
                    input_images=input_images,
                    stop_on_error=False,
                )
                plugins_result = run_plugins(plugins_request)

                for name in plugins_result.plugins_run:
                    print(f"  Plugin '{name}' complete")
                for name in plugins_result.plugins_failed:
                    plugin_id = discovered[name].plugin_id if name in discovered else name
                    pr = plugins_result.plugin_results.get(plugin_id)
                    if pr is not None and getattr(pr, "error_message", None):
                        print(f"  Plugin '{name}' failed: {pr.error_message}")
                    else:
                        print(f"  Plugin '{name}' failed")
                if not plugins_result.success:
                    return False

        # Run postprocessing if in stages
        if "postprocess" in stages:
            print("  Running postprocessing (OME-Zarr conversion)...")
            # Segmentation is done by now; hand its VRAM back before the converter's
            # GPU compression, which frees pools that a live model reference pins.
            _release_segmentation_runtime()
            from .utils.processing_log import complete_processing_log as _complete_post_log

            # Parse CSV postprocessing selections
            _tiff_targets_raw = optional_param("post_selected_tiff_targets", default="", allow_empty=True) or ""
            _selected_tiff_targets = [s.strip() for s in _tiff_targets_raw.split("|") if s.strip()] or None
            _zarr_dirs_raw = optional_param("post_selected_zarr_dirs", default="", allow_empty=True) or ""
            _selected_zarr_dirs = [s.strip() for s in _zarr_dirs_raw.split("|") if s.strip()] or None
            _artifact_raw = optional_param("post_selected_artifact_items", default="", allow_empty=True) or ""
            _selected_artifact_items = [s.strip() for s in _artifact_raw.split("|") if s.strip()] or None
            _channels_raw = optional_param("post_selected_channel_indices", default="", allow_empty=True) or ""
            _channels = None if not _channels_raw else ("all" if _channels_raw.lower() == "all" else _channels_raw)
            _compression_backend = optional_param("post_compression_backend", default="blosc") or "blosc"
            _nvcomp_devices = optional_param("post_nvcomp_devices", default="", allow_empty=True) or None
            _prefetch_readers = optional_param_int("post_prefetch_readers", default=4) or 4
            _chunk_mode = optional_param("post_chunk_mode", default="auto") or "auto"
            _layer_components_raw = (
                optional_param("post_layer_name_components", default="Subfolder|Position") or "Subfolder|Position"
            )
            _layer_name_components = [s.strip() for s in _layer_components_raw.split("|") if s.strip()]
            _gpu_batch_size = optional_param_int("post_gpu_batch_size", default=8) or 8
            # Full-extent chunking: when the user opted into a single chunk per
            # stack, substitute a sentinel that the converter clamps to the real
            # volume extent (mirrors the GUI's _run_zarr_conversion).
            _FULL_EXTENT_SENTINEL = 2_147_483_647
            _xy_chunk = require_param_int("post_xy_chunk")
            _z_chunk = require_param_int("post_z_chunk")
            if optional_param_bool("post_full_xy_chunk", default=False):
                _xy_chunk = _FULL_EXTENT_SENTINEL
            if optional_param_bool("post_full_z_chunk", default=False):
                _z_chunk = _FULL_EXTENT_SENTINEL
            # A blank manifest name falls back to the project dir name, same as the
            # GUI (postprocessing.py) — there is no static default to register.
            _manifest_name = (
                optional_param("post_manifest_name", default="", allow_empty=True) or ""
            ).strip() or output_path.name

            # Build a lightweight log of postprocess parameters
            _post_params = {
                "output_dir_name": require_param("post_output_dir_name"),
                "xy_chunk": _xy_chunk,
                "z_chunk": _z_chunk,
                "gpu_batch_size": _gpu_batch_size,
                "clevel": require_param_int("post_clevel"),
                "threads": require_param_int("post_threads"),
                "workers": require_param_int("post_workers"),
                "zarr_format": zarr_format_param("post_zarr_format"),
                "voxel_xy_um": optional_param_float("voxel_xy_um"),
                "voxel_z_um": optional_param_float("voxel_z_um"),
                "copy_workers": require_param_int("post_copy_workers"),
                "overwrite": require_param_bool("post_overwrite"),
                "selected_tiff_targets": _tiff_targets_raw,
                "selected_zarr_dirs": _zarr_dirs_raw,
                "selected_artifact_items": _artifact_raw,
                "channels": _channels,
                "compression_backend": _compression_backend,
                "nvcomp_devices": _nvcomp_devices,
                "chunk_mode": _chunk_mode,
                "layer_name_components": _layer_components_raw,
                "network_base": require_param("post_network_base", allow_empty=True),
                "manifest_format": require_param("post_manifest_format"),
                "manifest_name": _manifest_name,
            }
            _post_log_path = self._write_simple_processing_log(output_path, "postprocessing", _post_params, params)
            _post_start = time.perf_counter()

            from .recipes import run_provenance

            ok = self._do_postprocess(
                project_path=output_path,
                run_provenance=run_provenance(params),
                output_dir_name=require_param("post_output_dir_name"),
                xy_chunk=_xy_chunk,
                z_chunk=_z_chunk,
                clevel=require_param_int("post_clevel"),
                threads=require_param_int("post_threads"),
                workers=require_param_int("post_workers"),
                zarr_format=zarr_format_param("post_zarr_format"),
                voxel_xy_um=optional_param_float("voxel_xy_um"),
                voxel_z_um=optional_param_float("voxel_z_um"),
                network_base=require_param("post_network_base", allow_empty=True),
                copy_workers=require_param_int("post_copy_workers"),
                overwrite=require_param_bool("post_overwrite"),
                manifest_always=True,
                manifest_output=require_param("post_manifest_output", allow_empty=True),
                manifest_format=require_param("post_manifest_format"),
                manifest_name=_manifest_name,
                include_image_folders=require_param_bool("post_include_image_folders"),
                include_mask_folders=require_param_bool("post_include_mask_folders"),
                include_image_zarrs=require_param_bool("post_include_image_zarrs"),
                include_mask_zarrs=require_param_bool("post_include_mask_zarrs"),
                indent="  ",
                # New parameters matching GUI
                selected_tiff_targets=_selected_tiff_targets,
                channels=_channels,
                compression_backend=_compression_backend,
                nvcomp_devices=_nvcomp_devices,
                prefetch_readers=_prefetch_readers,
                gpu_batch_size=_gpu_batch_size,
                chunk_mode=_chunk_mode,
                layer_name_components=_layer_name_components,
                selected_zarr_dirs=_selected_zarr_dirs,
                selected_artifact_items=_selected_artifact_items,
                manifest_grouping=optional_param("post_manifest_grouping", default="per_scene") or "per_scene",
                include_performance_report_artifacts=optional_param_bool(
                    "post_include_performance_report_artifacts", default=False
                ),
                include_config_artifacts=optional_param_bool("post_include_config_artifacts", default=True),
                pyramid_levels=(optional_param_int("post_pyramid_levels", default=0) or -1)
                if optional_param_bool("post_pyramid_enabled", default=False)
                else 0,
                enable_sharding=optional_param_bool("post_sharding_enabled", default=False),
                shard_z_blocks=optional_param_int("post_shard_z_blocks", default=0) or None,
            )

            _post_duration = time.perf_counter() - _post_start
            _complete_post_log(_post_log_path, _post_duration)

            if ok:
                print("  Postprocessing complete")
            else:
                print("  Postprocessing finished with errors")
                return False

        return {
            "success": True,
            "skipped": stage_skipped,
            "masks_path": masks_path_from_run,
            "features_path": features_path_from_run,
            "predictions_path": predictions_path_from_run,
        }

    def query(
        self,
        project_dir: str,
        sql: str | None = None,
        run_id: str | None = None,
        output: str = "table",
        limit: int = 100,
    ) -> None:
        """
        Query feature data using SQL.

        Args:
            project_dir: Project directory containing catalog
            sql: SQL query to execute
            run_id: Run ID to query (alternative to sql)
            output: Output format (table, csv, json)
            limit: Maximum rows to return

        Examples:
            bfs query project/ --sql "SELECT * FROM run_001 WHERE area > 100"
            bfs query project/ --run-id run_001 --limit 50
        """
        try:
            from .analytics import FeatureCatalog, FeatureQuery
        except ImportError:
            print("Error: DuckDB not installed.")
            print("Install with: pip install duckdb")
            sys.exit(1)

        catalog = FeatureCatalog(project_dir)
        query = FeatureQuery(catalog)

        if sql:
            result = query.execute(sql)
            df = result.to_dataframe()
        elif run_id:
            result = query.filter_features(run_id, limit=limit)
            df = result.to_dataframe()
        else:
            # Show catalog summary
            summary = catalog.get_summary()
            print(f"\nCatalog: {project_dir}")
            print(f"Runs: {summary['num_runs']}")
            print(f"Total rows: {summary['total_rows']}")
            print(f"Total size: {summary['total_bytes_human']}")
            print("\nRuns:")
            for run in summary.get("runs", []):
                print(f"  - {run['run_id']}: {run['total_rows']} rows")
            return

        if output == "csv":
            print(df.to_csv(index=False))
        elif output == "json":
            print(df.to_json(orient="records", indent=2))
        else:
            # Table format
            print(df.to_string(max_rows=limit))
            print(f"\n({len(df)} rows)")


def _open_analytics_catalog(catalog_dir: str = ""):
    """Open the global feature catalog. Exits if duckdb is missing."""
    try:
        from .analytics.catalog import HAS_DUCKDB, FeatureCatalog
    except ImportError:
        print("Error: DuckDB not installed. Install with: pip install duckdb")
        sys.exit(1)
    if not HAS_DUCKDB:
        print("Error: DuckDB not installed. Install with: pip install duckdb")
        sys.exit(1)
    return FeatureCatalog.from_global(catalog_dir or None)


class AnalyticsCommands:
    """Manage the global feature catalog: list, tag, and export training sets.

    Examples:
        bfs analytics list
        bfs analytics list --tag cohort:hela
        bfs analytics register run_001 /path/to/features
        bfs analytics tag run_001 cohort:hela,batch:2026-05
        bfs analytics export-training-set --tag cohort:hela --output train.parquet
    """

    def list(
        self,
        tag: str = "",
        catalog_dir: str = "",
        output: str = "table",
    ) -> None:
        """List registered runs, optionally filtered by tag."""
        catalog = _open_analytics_catalog(catalog_dir)
        runs = list(catalog.list_runs(tag=tag or None))
        if output == "json":
            import json

            print(json.dumps([r.to_dict() for r in runs], indent=2, default=str))
            return
        if not runs:
            print("No runs registered." if not tag else f"No runs with tag {tag!r}.")
            return
        print(f"{'run_id':<32} {'rows':>10} {'files':>6}  tags")
        for r in runs:
            print(f"{r.run_id:<32} {r.total_rows:>10} {r.num_files:>6}  {','.join(r.tags)}")

    def register(
        self,
        run_id: str,
        features_path: str,
        tags: str = "",
        catalog_dir: str = "",
        force: bool = False,
    ) -> None:
        """Register a feature directory with the global catalog."""
        catalog = _open_analytics_catalog(catalog_dir)
        info = catalog.register_run(
            run_id=run_id,
            features_path=features_path,
            tags=tags or None,
            force=force,
        )
        print(f"Registered {info.run_id} -> {info.path} ({info.total_rows} rows)")

    def unregister(self, run_id: str, catalog_dir: str = "") -> None:
        """Remove a run from the catalog (does not delete files)."""
        catalog = _open_analytics_catalog(catalog_dir)
        if catalog.unregister_run(run_id):
            print(f"Unregistered {run_id}")
        else:
            print(f"Run not found: {run_id}")
            sys.exit(1)

    def tag(
        self,
        run_id: str,
        tags: str,
        replace: bool = False,
        catalog_dir: str = "",
    ) -> None:
        """Apply one or more tags (comma-separated) to a registered run."""
        catalog = _open_analytics_catalog(catalog_dir)
        info = catalog.tag_run(run_id, tags, replace=replace)
        print(f"{info.run_id} tags: {','.join(info.tags)}")

    def untag(self, run_id: str, tags: str, catalog_dir: str = "") -> None:
        """Remove tags from a registered run."""
        catalog = _open_analytics_catalog(catalog_dir)
        info = catalog.untag_run(run_id, tags)
        print(f"{info.run_id} tags: {','.join(info.tags)}")

    def tags(self, catalog_dir: str = "") -> None:
        """List all tags in the catalog with their associated runs."""
        catalog = _open_analytics_catalog(catalog_dir)
        for tag, runs in sorted(catalog.list_tags().items()):
            print(f"{tag}: {', '.join(runs)}")

    def export_training_set(
        self,
        output: str,
        tag: str = "",
        run_ids: str = "",
        columns: str = "",
        union_mode: str = "by_name",
        format: str = "parquet",
        drop_na: bool = False,
        catalog_dir: str = "",
    ) -> None:
        """Materialize a pooled training set to a single Parquet/CSV file.

        Provide either --tag or --run-ids (comma-separated).
        """
        valid_union_modes = {"all", "by_name", "intersect"}
        if union_mode not in valid_union_modes:
            print(f"Error: invalid --union-mode {union_mode!r}. Valid options: {sorted(valid_union_modes)}")
            sys.exit(1)
        valid_formats = {"parquet", "csv"}
        if format not in valid_formats:
            print(f"Error: invalid --format {format!r}. Valid options: {sorted(valid_formats)}")
            sys.exit(1)

        rid_list = [r.strip() for r in run_ids.split(",") if r.strip()] if run_ids else None
        if bool(tag) == bool(rid_list):
            print("Error: provide exactly one of --tag or --run-ids (not both, not neither).")
            sys.exit(1)

        catalog = _open_analytics_catalog(catalog_dir)
        from .analytics.query import FeatureQuery

        query = FeatureQuery(catalog)
        col_list = [c.strip() for c in columns.split(",") if c.strip()] if columns else None

        result = query.export_training_set(
            output_path=output,
            run_ids=rid_list,
            tag=tag or None,
            columns=col_list,
            union_mode=union_mode,  # type: ignore[arg-type]
            format=format,  # type: ignore[arg-type]
            drop_na=drop_na,
        )
        print(
            f"Exported {result.num_rows} rows x {len(result.columns)} columns "
            f"to {result.output_path} (union_mode={result.union_mode})"
        )


class BeakerCommands:
    """Beaker experiment management for running BFS2 on AI2 clusters.

    Generate, submit, and monitor Beaker experiments that run the same
    ``bfs batch`` pipeline used locally, with automatic multi-node
    dataset sharding via replicas.

    Examples:
        bfs beaker hello --cluster ai1/octo-hub-aws-l40s --budget ai1/my-budget
        bfs beaker spec params.csv dataset.csv --gpu-count 8 --num-nodes 4
        bfs beaker submit beaker-spec.yaml --workspace ai2/bfs2
        bfs beaker status 01HXYZ123
    """

    def spec(
        self,
        params_csv: str = "",
        dataset_csv: str = "",
        docker_image: str = "ghcr.io/allencell/bfs2-gpu:latest",
        beaker_image: str = "",
        cluster: str = "",
        budget: str = "",
        gpu_count: int = 8,
        gpu_type: str = "h100",
        memory: str = "64GiB",
        shared_memory: str = "16GiB",
        cpu_count: float = 32.0,
        num_nodes: int = 1,
        stages: str = "preprocess,segment,features,track",  # cloud runs stay classify-free
        output: str = "beaker-spec.yaml",
        input_data: str = "",
        input_mount: str = "/input",
        priority: str = "normal",
        preemptible: bool = False,
        description: str = "",
        timeout_hours: float = 0,
        max_retries: int = 3,
        models_source: str = "",
        models_mount: str = "/app/models",
        env_secrets: dict[str, str] | None = None,
    ) -> None:
        """Generate a Beaker experiment YAML spec.

        Args:
            params_csv: Beaker dataset ID containing params CSV (or host path).
            dataset_csv: Beaker dataset ID containing dataset CSV (or host path).
            docker_image: Docker image tag for BFS2.
            beaker_image: Beaker-hosted image (e.g. "username/bfs2-gpu-v2-37-2" from
                ``beaker image create``). When set, the spec references this Beaker
                image instead of pulling docker_image from a registry — use for
                private images the cluster can't pull externally. Takes precedence
                over docker_image.
            cluster: Beaker cluster name (e.g. "ai2/jupiter-cirrascale-2").
            budget: Beaker budget account.
            gpu_count: GPUs per node.
            gpu_type: GPU type (h100, a100, etc.).
            memory: Memory per node.
            shared_memory: Shared memory per node.
            cpu_count: CPUs per node.
            num_nodes: Number of parallel nodes (dataset auto-sharded).
            stages: Pipeline stages to run.
            output: Output YAML file path.
            input_data: Beaker dataset ID, Weka bucket (weka://...), or host path for raw data.
            input_mount: Mount point for input data.
            priority: Task priority (normal, high, urgent, low, preemptible).
            preemptible: Whether the job can be preempted.
            description: Experiment description.
            timeout_hours: Max runtime per node in hours (0 = no limit).
            max_retries: Auto-retries on preemption/failure (0-10, default 3).
            models_source: Beaker dataset ID, Weka URI (weka://...), or host path for models bundle.
            models_mount: Container path where models_source is mounted (default: /app/models).
            env_secrets: Secret-backed env vars as a mapping of env var name to
                Beaker secret name, e.g.
                ``--env_secrets '{"AWS_ACCESS_KEY_ID": "aws-key", "AWS_SECRET_ACCESS_KEY": "aws-secret"}'``.
                Required to authenticate s3:// dataset access without baking
                credentials into the spec. The secrets must already exist in the
                workspace (``beaker secret write <name> <value>``).
        """
        from .beaker import BeakerJobConfig, generate_beaker_yaml

        config = BeakerJobConfig(
            docker_image=docker_image,
            beaker_image=beaker_image,
            cluster=cluster,
            budget=budget or None,
            priority=priority,
            preemptible=preemptible,
            gpu_count=gpu_count,
            gpu_type=gpu_type,
            memory=memory,
            shared_memory=shared_memory,
            cpu_count=cpu_count,
            num_replicas=num_nodes,
            params_csv_source=params_csv,
            dataset_csv_source=dataset_csv,
            input_data_source=input_data,
            input_data_mount=input_mount,
            stages=stages,
            description=description,
            timeout_hours=timeout_hours,
            max_retries=max_retries if preemptible else 0,
            models_source=models_source,
            models_mount=models_mount,
            env_secrets=env_secrets or {},
        )

        out = generate_beaker_yaml(config, Path(output))
        print(f"Beaker spec written to: {out}")
        print("\nSubmit with:")
        print(f"  beaker experiment create {out}")
        if num_nodes > 1:
            print(f"\n  ({num_nodes} replicas — dataset will be auto-sharded across nodes)")

    def train_spec(
        self,
        command: str,
        projects_source: str,
        zoo_source: str,
        projects_mount: str = "/projects",
        zoo_mount: str = "/zoo",
        output_dir: str = "/results",
        task_name: str = "bfs2-labelfree-train",
        docker_image: str = "ghcr.io/allencell/bfs2-gpu:latest",
        beaker_image: str = "",
        cluster: str = "",
        budget: str = "",
        gpu_count: int = 1,
        gpu_type: str = "h100",
        memory: str = "64GiB",
        shared_memory: str = "16GiB",
        cpu_count: float = 16.0,
        output: str = "beaker-train-spec.yaml",
        priority: str = "normal",
        preemptible: bool = False,
        description: str = "",
        timeout_hours: float = 0,
        max_retries: int = 3,
    ) -> None:
        """Generate a Beaker spec that runs a label-free training command in-container.

        Unlike ``bfs beaker spec`` (which runs ``bfs batch``), this runs an
        arbitrary training subcommand — pass ``command`` as the argv *after*
        ``bfs`` using container paths, e.g.::

            bfs beaker train-spec \\
              "train_labelfree_select --project-dirs /projects/3500008771 \\
               --ckpts /zoo/Nikon_40x_WI_case1/nuclei/epoch_590.ckpt \\
               --compartment nuclei --output-dir /results --model-name lf_nuclei" \\
              --projects-source ai2/lumenoid-projects --zoo-source ai2/labelfree-zoo \\
              --cluster ai2/jupiter-cirrascale-2 --budget ai2/bfs2 --gpu-count 1

        ``bfs2/tools/labelfree_train.py --target beaker`` builds these specs for you
        across many projects; use this for a single manual job.

        Args:
            command: Training argv after ``bfs`` (container paths), space-separated.
            projects_source: Beaker dataset id / ``weka://…`` / host path mounted at projects_mount.
            zoo_source: Beaker dataset id / ``weka://…`` / host path for the model zoo, mounted at zoo_mount.
            projects_mount: Container mount for project dirs (default /projects).
            zoo_mount: Container mount for the model zoo (default /zoo).
            output_dir: Container result dir (default /results).
            task_name: Beaker task name.
            docker_image: Docker image for the training container.
            beaker_image: Beaker-hosted image (takes precedence over docker_image).
            cluster: Beaker cluster name.
            budget: Beaker budget account.
            gpu_count: GPUs for the job.
            gpu_type: GPU type constraint.
            memory: Memory per job.
            shared_memory: Shared memory per job.
            cpu_count: CPUs per job.
            output: Output YAML file path.
            priority: Task priority.
            preemptible: Whether the job can be preempted.
            description: Experiment description.
            timeout_hours: Max runtime in hours (0 = no limit).
            max_retries: Auto-retries on preemption (only applied when preemptible).
        """
        import shlex

        from .beaker import BeakerJobConfig, generate_beaker_yaml

        command_args = shlex.split(command) if isinstance(command, str) else [str(c) for c in command]
        if not command_args:
            raise ValueError("`command` is empty — pass the training argv after `bfs` (container paths).")

        if projects_mount == zoo_mount:
            raise ValueError(
                f"projects_mount and zoo_mount must differ (both are {projects_mount!r}); "
                "identical mounts would silently drop one dataset."
            )

        # Single source of truth for the result path: if the command bakes in its
        # own --output-dir, Beaker must archive *that* dir (where training writes),
        # not the separately-defaulted output_dir param.
        if "--output-dir" in command_args:
            idx = command_args.index("--output-dir")
            if idx + 1 < len(command_args):
                output_dir = command_args[idx + 1]

        config = BeakerJobConfig(
            docker_image=docker_image,
            beaker_image=beaker_image,
            cluster=cluster,
            budget=budget or None,
            priority=priority,
            preemptible=preemptible,
            gpu_count=gpu_count,
            gpu_type=gpu_type,
            memory=memory,
            shared_memory=shared_memory,
            cpu_count=cpu_count,
            output_dir=output_dir,
            task_name=task_name,
            command_args=command_args,
            extra_data_mounts={projects_mount: projects_source, zoo_mount: zoo_source},
            description=description,
            timeout_hours=timeout_hours,
            max_retries=max_retries if preemptible else 0,
        )

        out = generate_beaker_yaml(config, Path(output))
        print(f"Beaker training spec written to: {out}")
        print("\nSubmit with:")
        print(f"  bfs beaker submit {out} --workspace <ai2/your-workspace>")

    @staticmethod
    def hello(
        cluster: str = "",
        budget: str = "",
        workspace: str = "",
        beaker_image: str = "",
        priority: str = "low",
        preemptible: bool = True,
        follow_logs: bool = True,
        job_wait_timeout: float = 300.0,
    ) -> None:
        """Submit a hello-world experiment to verify Beaker connectivity.

        A zero-cost smoke test that confirms Beaker auth, workspace, and
        cluster access work *before* launching a real ``bfs batch`` run. Uses
        the beaker-py Python client directly (no Go ``beaker`` CLI, no YAML).

        Args:
            cluster: Beaker cluster to target (e.g. "ai1/octo-hub-aws-l40s").
                Leave empty to let Beaker pick any eligible cluster.
            budget: Beaker budget account (e.g. "ai1/your-budget").
            workspace: Beaker workspace ("<org>/<name>"). Falls back to the
                Beaker config file's default workspace when empty.
            beaker_image: Beaker-hosted image to run. Empty (default) runs the
                public Docker Hub ``hello-world`` image.
            priority: Task priority: low, normal, high, or urgent.
            preemptible: Whether the job may be preempted (rescheduled on
                interruption). The server still accepts this in the spec.
            follow_logs: Stream job logs until the job finishes.
            job_wait_timeout: Seconds to wait for a job to attach before
                failing fast (default: 300). Raise it on a busy cluster.
        """
        from .beaker import run_hello_experiment

        workload_id = run_hello_experiment(
            beaker_image=beaker_image,
            priority=priority,
            preemptible=preemptible,
            cluster=cluster,
            budget=budget,
            workspace=workspace,
            follow_logs=follow_logs,
            job_wait_timeout=job_wait_timeout,
        )
        print(f"\nSubmitted hello-world workload: {workload_id}")

    @staticmethod
    def submit(
        spec_yaml: str,
        workspace: str = "",
        dry_run: bool = False,
    ) -> None:
        """Submit a Beaker experiment from a YAML spec via the beaker-py client.

        Loads the spec with the Python client and creates the experiment
        workload — no Go ``beaker`` CLI required. Use ``beaker experiment
        create <spec_yaml>`` directly if you prefer the Go CLI.

        Args:
            spec_yaml: Path to the Beaker experiment YAML spec.
            workspace: Beaker workspace (overrides the default).
            dry_run: Parse and validate the spec without submitting it.
        """
        from .beaker import submit_spec

        submit_spec(spec_yaml, workspace=workspace, dry_run=dry_run)

    @staticmethod
    def status(experiment_id: str, workspace: str = "") -> None:
        """Check the status of a Beaker workload via the beaker-py client.

        Args:
            experiment_id: Beaker workload/experiment ID.
            workspace: Beaker workspace (overrides the default).
        """
        from .beaker import get_workload_status

        get_workload_status(experiment_id, workspace=workspace)


class RecipeCommands:
    """Recipes shipped with BFS2, each bound to the example dataset it was validated on.

    A shipped recipe (``bfs2/recipe_library/<id>/``) is what a workflow guide runs: its processing
    settings, the example dataset's own settings, two file lists (``s3://`` or ``https://`` inputs) --
    ``file_list.csv`` with one scene to test on and ``file_list_full.csv`` with every scene -- any named
    extra examples (another dataset the settings run on, with its own overrides), and the evidence its
    author recorded. ``draft`` recipes carry the guide's starter settings and have not
    been run to a validated result yet. The assistant finds shipped recipes like the user's own.

    Examples:
        bfs recipes list
        bfs recipes check 40x-spinning-disk-seg-track
        bfs recipes check 40x-spinning-disk-seg-track --full
        bfs recipes check 40x-spinning-disk-seg-track --example laser-power
        bfs recipes prepare 40x-spinning-disk-seg-track /path/to/new/project
        bfs recipes export my_validated_recipe --as-id 40x-spinning-disk-seg-track --notes-from /path/to/project
        bfs recipes draft lls-seg-track --uris s3://bucket/lls.czi --stages preprocess,segment,features,track
    """

    def list(self) -> None:
        """List shipped recipes with their status, dataset and evidence."""
        from .recipes import FULL_FILE_LIST, MemoryStore

        store = MemoryStore()
        shipped = store.shipped_recipes()
        print(f"\nShipped recipes in {store.library}")
        if not shipped:
            print("  None.")
            return
        for recipe in shipped:
            recipe_id = recipe["recipe_id"]
            stats = store.validation(recipe)
            uris = (recipe.get("dataset") or {}).get("uris") or []
            print(f"  {recipe_id} [{recipe.get('status')}, revision {recipe.get('revision', 0)}]")
            print(f"    {stats['n_runs_ok']} run(s) ok, {stats['n_runs_failed']} failed. Guide: {recipe.get('doc')}")
            if uris:
                print(f"    Example data: {uris[0]}" + (f" (+{len(uris) - 1} more)" if len(uris) > 1 else ""))
            full_list = store.library / recipe_id / FULL_FILE_LIST
            if full_list.is_file():
                n_files = len(store.example_inputs(recipe_id, full=True))
                n_rows = len(full_list.read_text(encoding="utf-8").strip().splitlines()) - 1
                print(f"    Full example: {n_rows} scene row(s) in {n_files} file(s), {FULL_FILE_LIST}")
            for example in store.shipped_examples(recipe_id):
                n_files = len(store.example_inputs(recipe_id, example=example["name"]))
                print(f"    Example {example['name']}: {n_files} file(s). {example.get('description', '')}")

    def prepare(self, recipe_id: str, project: str, force: bool = False) -> None:
        """Make a project that runs a shipped recipe on its example dataset.

        Writes ``<project>/configs/processing_parameters.csv`` (registry defaults, the example's
        dataset settings and the recipe's settings), ``<project>/paths_csv/file_list.csv`` (one scene,
        to test the settings) and ``<project>/paths_csv/file_list_full.csv`` (every scene), and each of
        the recipe's named extra examples as its own project in ``<project>/examples/<name>/``, then
        prints the ``bfs batch`` command for each. Reading data that is not public yet needs AWS
        credentials in the environment; BFS2 reads ``s3://`` anonymously when none are set.
        """
        from .recipes import MemoryStore

        made = MemoryStore().prepare_project(recipe_id, project, force=force)
        print(f"Prepared {recipe_id} ({made['status']}) in {Path(made['params_csv']).parents[1]}")
        if made["status"] != "validated":
            print("  This recipe is a draft: its settings have not been run to a validated result yet.")
        print(f"  Guide: {made['doc']}")
        stages = ",".join(MemoryStore().shipped(recipe_id).get("stages") or []) or "preprocess,segment,features"
        tail = f"--output-dir {Path(made['params_csv']).parents[1]} --stages {stages} --gpu=True"
        print(f"\nTest it on one scene:\n  bfs batch {made['params_csv']} {made['file_list_csv']} {tail}")
        if made["file_list_full_csv"]:
            print(f"\nThen run every scene:\n  bfs batch {made['params_csv']} {made['file_list_full_csv']} {tail}")
        for example in made["examples"]:
            folder = Path(example["params_csv"]).parents[1]
            print(
                f"\nExample {example['name']}: {example['description']}\n  bfs batch {example['params_csv']} "
                f"{example['file_list_csv']} --output-dir {folder} --stages {','.join(example['stages']) or stages} --gpu=True"
            )

    def check(self, recipe_id: str, full: bool = False, example: str | None = None) -> int:
        """Read the metadata of a shipped recipe's example inputs.

        Proves each input can be read from this machine (credentials, network) before a long run,
        and prints what the guide states about the data: channels, voxel size, shape, timepoints,
        scenes and frame interval. Reads the files of the one-scene list, with ``--full`` every file of
        the full list, or with ``--example <name>`` those of a named extra example. Exits 1 when any
        input cannot be read.
        """
        from .io.metadata_extractor import extract_metadata
        from .recipes import MemoryStore, describe_fingerprint, fingerprint_from_metadata

        uris = MemoryStore().example_inputs(recipe_id, full=full, example=example)
        if not uris:
            raise ValueError(f"{recipe_id} names no example inputs.")
        failed = 0
        for uri in uris:
            try:
                meta = extract_metadata(uri)
            except Exception as exc:  # noqa: BLE001 - each input is reported, and the exit code counts them
                failed += 1
                print(f"  FAILED {uri}\n    {type(exc).__name__}: {exc}")
                continue
            print(f"  ok {uri}\n    {describe_fingerprint(fingerprint_from_metadata(meta))}")
            print(
                f"    {meta.n_timepoints} timepoint(s), {meta.n_scenes} scene(s), shape {list(meta.shape)}, "
                f"channels {meta.channel_names}"
            )
        if failed:
            print(
                f"\n{failed} of {len(uris)} input(s) could not be read. Data that is not public yet needs AWS "
                "credentials in the environment (AWS_PROFILE, or AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY)."
            )
        return 1 if failed else 0

    def draft(
        self,
        recipe_id: str,
        uris: str | Sequence[str],
        name: str = "",
        stages: str | Sequence[str] = "preprocess,segment,features",
        starter: str = "",
    ) -> None:
        """Start a shipped draft for a workflow guide: its starter settings bound to example inputs.

        ``recipe_id`` is the guide's name (``docs/workflows/training/<recipe_id>.md``); ``uris`` are the
        example's s3:// or https:// inputs, comma-separated. The starter settings default to the guide's
        ``configs/<recipe_id>.csv``. Run from a repository checkout: the draft is written into its
        ``bfs2/recipe_library``.
        """
        from .recipes import MemoryStore

        def as_list(value: str | Sequence[str]) -> list[str]:
            return [v.strip() for v in (value.split(",") if isinstance(value, str) else value) if v.strip()]

        repo = Path(__file__).resolve().parents[1]
        doc = f"docs/workflows/training/{recipe_id}.md"
        starter_csv = (
            Path(starter) if starter else repo / "docs" / "workflows" / "training" / "configs" / f"{recipe_id}.csv"
        )
        folder = MemoryStore().draft(
            recipe_id, as_list(uris), starter_csv, name=name or recipe_id, doc=doc, stages=as_list(stages)
        )
        print(f"Drafted {recipe_id} in {folder}")

    def export(
        self,
        recipe_id: str,
        as_id: str,
        drop: str | Sequence[str] = "",
        notes: str | None = None,
        notes_from: str = "",
    ) -> None:
        """Write a recipe you validated into the shipped library as ``as_id`` (a new revision if it exists).

        The recipe's source run must have read its inputs from URLs (``s3://``/``https://``), and no
        setting may name a file on this machine; ``--drop a,b`` leaves out settings the example does not
        need. ``--notes-from <project>`` adds that project's notes (not the notes for all projects) to the
        recipe's guidance, which the assistant follows on every machine that runs it; the previous
        revision's guidance is kept. Review the guidance in the diff, then commit
        ``bfs2/recipe_library/<as_id>/`` with the guide that uses it.
        """
        from .recipes import MemoryStore

        # Fire hands `--drop a,b` over as a tuple; a single name arrives as a string.
        names = [str(n).strip() for n in (drop.split(",") if isinstance(drop, str) else drop) if str(n).strip()]
        folder = MemoryStore().export(recipe_id, as_id, drop=names, notes=notes, notes_from=notes_from or None)
        print(f"Exported {recipe_id} to {folder}")


class MemoryCommands:
    """The Claude assistant's memory: where it is kept, and moving it to another workstation.

    The memory store (``BFS_MEMORY_DIR``, default ``~/.bfs/memory``) holds the notes that apply to
    all projects, the recipes and the run logs they are validated by, and known-bad settings. A
    project's own notes stay in the project folder and move with it.

    Examples:
        bfs memory where
        bfs memory export my_bfs_memory.zip
        bfs memory merge my_bfs_memory.zip
    """

    def where(self) -> None:
        """Print where the memory store is and what it holds."""
        import os

        from .recipes import MEMORY_ENV, memory_root
        from .ui.assistant.notes import read_notes

        root = memory_root()
        notes = read_notes(root / "assistant_notes.jsonl", "all_projects")
        recipes = list((root / "recipes").glob("*.json")) if (root / "recipes").is_dir() else []
        runs = list((root / "runs").glob("*/*.json")) if (root / "runs").is_dir() else []
        source = f"{MEMORY_ENV}={os.environ[MEMORY_ENV]}" if os.environ.get(MEMORY_ENV, "").strip() else "default"
        print(f"Memory store: {root} ({source})")
        print(f"  {len(notes)} note(s) for all projects, {len(recipes)} recipe(s), {len(runs)} run log(s)")
        print(f"Point {MEMORY_ENV} at a synced folder or network share to share it between workstations.")

    def export(self, path: str) -> None:
        """Write the memory store into one zip, to import on another workstation."""
        from .ui.assistant.memory_bundle import export_memory

        dest = Path(path).expanduser()
        if dest.exists():
            raise ValueError(f"{dest} already exists; choose a new file name.")
        counts = export_memory(dest)
        print(
            f"Exported {counts['notes']} note(s), {counts['recipes']} recipe(s), {counts['runs']} run log(s) and "
            f"{counts['known_bad']} known-bad entr(ies) to {dest}"
        )

    def merge(self, path: str) -> None:
        """Merge a zip from `bfs memory export` into this workstation's memory store; nothing here is overwritten."""
        from .recipes import memory_root
        from .ui.assistant.memory_bundle import import_memory

        report = import_memory(Path(path).expanduser())
        print(f"{report.summary()} Store: {memory_root()}")
        for title, items in (("Updated", report.updated), ("Kept as they were here", report.conflicts)):
            for item in items:
                print(f"  {title}: {item}")


class ModelCommands:
    """Install models that BFS does not bundle.

    Examples:
        bfs models fetch-embedding dinov2_vitb16_jump --accept-license
        bfs models fetch-embedding dinov2_vitb16_jump --source C:/dev/DeepCellMorpho --accept-license
    """

    def fetch_embedding(
        self,
        name: str,
        source: str = "",
        model_dir: str = "models/embeddings",
        accept_license: bool = False,
        force: bool = False,
    ) -> int:
        """Install an embedding model into <model_dir>/<name>/ (weights + config.yaml).

        Args:
            name: Catalogue name (dinov2_vitb16_jump).
            source: Local weights file, a folder holding it (a DeepCellMorpho checkout works),
                or a URL. Empty downloads from the catalogue URL.
            model_dir: Embedding model folder (emb_model_dir in the params CSV).
            accept_license: Confirms you accept the weights' licence, printed first.
            force: Re-copy or re-download even when valid weights are already installed.
        """
        from .features.embeddings import EMBEDDING_CATALOG, WEIGHTS_LICENSE_NOTICE, fetch_embedding_model

        print(WEIGHTS_LICENSE_NOTICE)
        if name not in EMBEDDING_CATALOG:
            print(f"Unknown embedding model {name!r}; known: {', '.join(sorted(EMBEDDING_CATALOG))}", file=sys.stderr)
            return 1
        if not accept_license:
            print("Re-run with --accept-license to accept these terms and install the weights.", file=sys.stderr)
            return 1
        dest = fetch_embedding_model(name, Path(model_dir).expanduser(), source=source, force=force)
        print(f"Installed {name} in {dest}. Enable it with emb_enabled=TRUE and emb_models={name}.")
        return 0


class TuneCommands:
    """Grid-search tuning of pipeline parameters.

    Sweep any processing parameter(s) across a stage, run that stage headless
    per combination, score each by a quality metric read from the outputs, and
    rank them. Reuses the shared processing_parameters.csv so a tuned CSV runs
    identically via the GUI, ``bfs batch``, and Beaker.

    Examples:
        bfs tune grid params.csv dataset.csv --stage segment \\
            --grid "seg_nuclei_flow_threshold=0,0.4; seg_nuclei_min_size=50,150" \\
            --metric num_objects --reuse-preprocess project/preprocessed \\
            --write-best params_tuned.csv
    """

    def grid(
        self,
        params_csv: str,
        dataset_csv: str,
        stage: str,
        grid: str,
        metric: str = "",
        maximize: bool = True,
        reuse_preprocess: str = "",
        scratch: str = "",
        out: str = "tune_report.csv",
        write_best: str = "",
        gpu: bool = True,
        max_combos: int = 64,
        timeout: float = 0.0,
    ) -> int:
        """Run a grid sweep of one stage and rank parameter combinations.

        Args:
            params_csv: Base processing_parameters.csv (must already be valid for the stage).
            dataset_csv: Dataset/filelist CSV (path/scene_path column).
            stage: Stage to tune (currently 'segment' or 'features').
            grid: Sweep spec, e.g. "param_a=1,2; param_b=3,4".
            metric: Quality metric to optimize (default: stage's default, e.g. num_objects).
            maximize: Maximize the metric (set False to minimize).
            reuse_preprocess: Existing preprocessed dir to symlink in so only the tuned
                stage reruns (e.g. project/preprocessed or a single source subfolder).
            scratch: Scratch root for per-combo outputs (default: <out dir>/.tune/<stage>).
            out: Path to write the ranked report (.csv or .parquet).
            write_best: If set, write the winning values into this params CSV.
            gpu: Use GPU.
            max_combos: Safety cap on combinations (logged if exceeded, never silent).

        Returns:
            0 if at least one combo succeeded, else 1.
        """
        import pandas as pd

        from .config._default_params import DEFAULT_PARAMS
        from .tuning import GridSpecError, expand_grid, parse_grid_spec
        from .tuning.metrics import STAGE_METRICS, available_metrics
        from .tuning.runner import derive_params_csv, rank_results, results_to_rows, run_grid

        # Fail fast on an unsupported stage or unknown metric — before running
        # (and scoring) every expensive combo.
        if stage not in STAGE_METRICS:
            print(f"Error: tuning is not supported for stage {stage!r}. Supported: {sorted(STAGE_METRICS)}.")
            return 1
        if metric and metric not in available_metrics(stage):
            print(f"Error: unknown metric {metric!r} for stage {stage!r}. Available: {available_metrics(stage)}.")
            return 1

        # Allowed param names: union of canonical defaults and the base CSV's own keys.
        try:
            base_df = pd.read_csv(
                params_csv, header=None, names=["Parameter", "Value", "Stage", "Description"], dtype=str
            )
            csv_keys = set(base_df["Parameter"].dropna())
        except Exception as exc:  # noqa: BLE001
            print(f"Error: could not read params CSV {params_csv}: {exc}")
            return 1
        allowed = {row["Parameter"] for row in DEFAULT_PARAMS} | csv_keys

        try:
            parsed = parse_grid_spec(grid, valid_params=allowed)
        except GridSpecError as exc:
            print(f"Error: {exc}")
            return 1
        combos = expand_grid(parsed)
        print(f"Tuning '{stage}': {len(combos)} combination(s) over {list(parsed)} (metric={metric or 'default'}).")

        scratch_root = scratch or str(Path(out).resolve().parent / ".tune" / stage)
        results = run_grid(
            base_params_csv=params_csv,
            dataset_csv=dataset_csv,
            stage=stage,
            combos=combos,
            metric=metric or None,
            scratch_root=scratch_root,
            reuse_preprocess=reuse_preprocess or None,
            gpu=gpu,
            max_combos=max_combos,
            timeout=timeout or None,
        )
        ranked = rank_results(results, maximize=maximize)

        rows = results_to_rows(ranked)
        out_path = Path(out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        report_df = pd.DataFrame(rows)
        if out_path.suffix == ".parquet":
            report_df.to_parquet(out_path, index=False)
        else:
            report_df.to_csv(out_path, index=False)

        n_ok = sum(1 for r in ranked if r.ok)
        print(f"\nResults ({n_ok}/{len(ranked)} succeeded) — report: {out_path}")
        for r in ranked[:10]:
            if r.ok:
                print(f"  #{r.index}: {metric or 'metric'}={r.metric:.4g}  {r.overrides}  ({r.elapsed_s:.0f}s)")
            else:
                print(f"  #{r.index}: FAILED  {r.overrides}  ({r.error.splitlines()[-1] if r.error else 'error'})")

        if n_ok == 0:
            print(
                "No combination produced a scorable result. "
                f"Available metrics for '{stage}': {available_metrics(stage)}."
            )
            return 1

        best = ranked[0]
        print(f"\nBest: {best.overrides}  ({metric or 'metric'}={best.metric:.4g})")
        if write_best:
            derive_params_csv(params_csv, best.overrides, write_best)
            print(f"Wrote tuned params to: {write_best}")
        return 0

    def analyze(
        self,
        params_csv: str,
        dataset_csv: str = "",
        stages: str = DEFAULT_WORKFLOW_STAGES,
        project_root: str = "",
    ) -> int:
        """Check a params CSV (and optional project outputs) for problems.

        Flags missing headless-required values per stage (discovered from the CLI
        source, so the check never drifts), metadata mismatches (anisotropy,
        channel index) against the first dataset file, and output red flags
        (0-object masks, empty feature tables).

        Args:
            params_csv: processing_parameters.csv to check.
            dataset_csv: optional dataset/filelist CSV — enables metadata checks.
            stages: comma-separated stages to validate.
            project_root: optional project dir — enables output red-flag checks.

        Returns:
            0 if no ERROR-level findings, else 1.
        """
        from .tuning.analyze import analyze_params

        # Fire parses `--stages a,b,c` into a tuple; accept str or list/tuple.
        if isinstance(stages, (list, tuple)):
            stage_list = [str(s).strip() for s in stages if str(s).strip()]
        else:
            stage_list = [s.strip() for s in _fire_text(stages).split(",") if s.strip()]
        findings = analyze_params(
            params_csv,
            stages=stage_list,
            dataset_csv=dataset_csv or None,
            project_root=project_root or None,
        )
        if not findings:
            print(f"[OK] No issues found for stages {stage_list}.")
            return 0
        order = {"ERROR": 0, "WARN": 1, "INFO": 2}
        findings.sort(key=lambda f: (order.get(f.severity, 9), f.category))
        n_err = sum(1 for f in findings if f.severity == "ERROR")
        print(f"Analysis: {len(findings)} finding(s), {n_err} error(s).\n")
        for f in findings:
            icon = {"ERROR": "❌", "WARN": "⚠️ ", "INFO": "ℹ️ "}.get(f.severity, "  ")
            print(f"  {icon} [{f.category}] {f.message}")
            if f.fix:
                print(f"        fix: {f.fix}")
        return 1 if n_err else 0


def _install_signal_handlers():
    """Install signal handlers for graceful shutdown in headless mode.

    On first Ctrl+C: sets the stop flag so the current task finishes, then exits.
    On second Ctrl+C: forces immediate exit.
    """
    from .utils.stop_flag import request_stop

    _interrupted_once = {"value": False}

    def _handler(signum, frame):
        if _interrupted_once["value"]:
            print("\nForce quit (second interrupt)")
            sys.exit(130)
        _interrupted_once["value"] = True
        print("\n[STOP] Ctrl+C received — finishing current task, then stopping.")
        print("[STOP] Press Ctrl+C again to force quit immediately.")
        request_stop()

    signal.signal(signal.SIGINT, _handler)


# Subcommands that run Cellpose PyTorch inference after the parity console
# transitively imports CuPy (via the preprocessing pipeline). On Windows +
# Blackwell GPUs a CuPy import poisons PyTorch's batched cuBLAS
# (cublasSgemm / cublasLtMatmulAlgoGetHeuristic) so Cellpose 4.x dies with
# CUBLAS_STATUS_NOT_INITIALIZED. Not just training: `batch`/`pipeline` run
# preprocess (imports CuPy) then segment (Cellpose), and a bare `segment` does too.
# `features` runs the embedding family's torch models after the CuPy feature phases.
_CUBLAS_WARMUP_SUBCOMMANDS = ("train", "train_sweep", "batch", "pipeline", "segment", "features")


def _needs_cublas_warmup(argv: list[str]) -> bool:
    """True when ``argv`` names a subcommand that must warm up PyTorch's cuBLAS
    before CuPy is imported (see ``_CUBLAS_WARMUP_SUBCOMMANDS``)."""
    return any(arg in _CUBLAS_WARMUP_SUBCOMMANDS for arg in argv)


# Subcommands that run Cellpose segmentation in this process.
_SEGMENTATION_SUBCOMMANDS = ("batch", "pipeline", "segment")


def _launches_segmentation(argv: list[str]) -> bool:
    """True when ``argv`` names a subcommand that segments (see ``_SEGMENTATION_SUBCOMMANDS``)."""
    return any(arg in _SEGMENTATION_SUBCOMMANDS for arg in argv)


def _segmentation_params_csv(argv: list[str]) -> str | None:
    """The params CSV of a ``bfs batch`` / ``segment`` / ``pipeline`` command line.

    ``--params_csv`` / ``--params-csv`` for all three; for ``batch`` also its first argument (the first
    argument of ``segment`` and ``pipeline`` is the input path).
    """
    command = next((arg for arg in argv if arg in _SEGMENTATION_SUBCOMMANDS), None)
    if command is None:
        return None
    rest = argv[argv.index(command) + 1 :]
    for i, arg in enumerate(rest):
        for flag in ("--params_csv", "--params-csv"):
            if arg == flag and i + 1 < len(rest):
                return rest[i + 1]
            if arg.startswith(flag + "="):
                return arg.split("=", 1)[1]
    if command == "batch" and rest and not rest[0].startswith("-"):
        return rest[0]
    return None


def _segmentation_memfix_flag(argv: list[str]) -> str | None:
    """The ``--seg_memfix`` / ``--seg-memfix`` value of a ``segment`` / ``pipeline`` command line.

    Direct mode passes it into the run's parameters; with a params CSV the CSV's row is used
    instead, which is why ``main`` only consults this when no CSV is given.
    """
    command = next((arg for arg in argv if arg in _SEGMENTATION_SUBCOMMANDS), None)
    if command is None:
        return None
    rest = argv[argv.index(command) + 1 :]
    for i, arg in enumerate(rest):
        for flag in ("--seg_memfix", "--seg-memfix"):
            if arg == flag and i + 1 < len(rest):
                return rest[i + 1]
            if arg.startswith(flag + "="):
                return arg.split("=", 1)[1]
    return None


def main():
    """CLI entrypoint.

    Routes through the parity-aware console surface (``bfs2.cli_entry.main``)
    so that argument-driven and CSV-backed modes share a single entrypoint.
    Console guards and signal handlers are installed here so they apply
    regardless of which subcommand the parity console dispatches to.
    """
    # PyTorch reads its allocator settings once, at CUDA initialisation, and the cuBLAS
    # warmup below initialises CUDA -- so expandable segments (seg_memfix "alloc", from
    # BFS_SEG_MEMFIX, the params CSV's seg_memfix row, or a direct-mode --seg_memfix) go in before it.
    if _launches_segmentation(sys.argv[1:]):
        from .segmentation import memfix

        params_csv = _segmentation_params_csv(sys.argv[1:])
        memfix_flag = _segmentation_memfix_flag(sys.argv[1:])
        # expanded as the commands expand it: a quoted "~/params.csv" reaches argv unexpanded
        if params_csv and Path(params_csv).expanduser().is_file():
            memfix.configure(load_params_csv(Path(params_csv).expanduser()))
        elif not params_csv and memfix_flag is not None:
            memfix.configure({memfix.PARAM: memfix_flag})
        if memfix.enabled("alloc"):
            from .utils.torch_memory import ensure_expandable_segments

            ensure_expandable_segments()
    # Windows + Blackwell cuBLAS fix: initialize PyTorch's cuBLAS handles (matmul +
    # bmm) on every visible GPU BEFORE the CuPy import below, so PyTorch wins the
    # cuBLAS DLL race. Scoped so lightweight commands don't pay an eager torch import.
    if _needs_cublas_warmup(sys.argv[1:]):
        try:
            import torch

            if torch.cuda.is_available():
                from .training.trainer import warmup_cublas_before_cupy

                for _dev in range(torch.cuda.device_count()):
                    warmup_cublas_before_cupy(_dev, use_gpu=True)
        except Exception:
            pass

    from .cli_entry import main as _parity_main
    from .utils.console_guard import install_console_guards

    install_console_guards()
    _install_signal_handlers()
    try:
        _parity_main()
    except KeyboardInterrupt:
        print("\nInterrupted by user")
        sys.exit(130)
    except Exception as e:
        print(f"\nError: {e}", file=sys.stderr)
        sys.exit(1)
    finally:
        from .utils.stop_flag import clear_stop

        clear_stop()


if __name__ == "__main__":
    main()
