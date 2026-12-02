"""
CP3 denoising wrapper with multi-GPU support.

Spawns a single subprocess that loads one model per GPU and round-robins
timepoints across them. Threaded I/O workers keep all GPUs fed.
"""

import json
import logging
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

from bfs2.utils.gpu_scheduler import cuda_visible_devices_for, resolve_gpu_devices
from bfs2.utils.memory import host_ram_budget_bytes

from .denoise import (
    TP_RANGE_STAGED_KEY,
    enumerate_existing_denoise_outputs,
    parse_timepoint_range,
    resolve_cp3_python_from_params,
    resolve_denoise_model,
)

logger = logging.getLogger(__name__)

# Cumulative completed-timepoint counter the CP3 runner prints in its heartbeat
# lines (e.g. "[gpu0] heartbeat: completed=16/0 ..."). Used to detect liveness.
_COMPLETED_RE = re.compile(r"completed=(\d+)")


def parse_progress_count(line: str) -> int | None:
    """Extract the cumulative completed-timepoint count from a runner stdout line.

    The CP3 subprocess prints ``completed=<N>`` in its periodic heartbeat lines.
    Returns the integer count when the line carries one, else ``None``.
    """
    match = _COMPLETED_RE.search(line)
    if match:
        return int(match.group(1))
    return None


def detect_progress(line: str, last_completed: int) -> tuple[bool, int]:
    """Decide whether a runner stdout line represents forward progress.

    Progress is any increase in the subprocess's cumulative ``completed=`` count,
    or a fresh ``[Progress]`` line (emitted as each timepoint finishes). Repeated
    heartbeats with an unchanged count do NOT count as progress, so a genuinely
    hung subprocess is still detected.

    Returns ``(made_progress, updated_last_completed)``.
    """
    count = parse_progress_count(line)
    made_progress = False
    if count is not None and count > last_completed:
        made_progress = True
        last_completed = count
    if "[Progress]" in line:
        made_progress = True
    return made_progress, last_completed


def should_abort_subprocess(
    now: float,
    last_progress_time: float,
    start_time: float,
    stall_timeout_s: float,
    max_runtime_s: float = 0.0,
) -> tuple[bool, str]:
    """Decide whether to kill the denoise subprocess.

    A job is aborted only when it has made no progress for ``stall_timeout_s``
    (the hang signal), or — when ``max_runtime_s > 0`` — when total runtime
    exceeds that absolute safety ceiling. A subprocess that keeps completing
    timepoints is never aborted, no matter how slow each individual volume is.

    Returns ``(abort, reason)``.
    """
    if stall_timeout_s and stall_timeout_s > 0 and (now - last_progress_time) > stall_timeout_s:
        return True, f"no progress for {stall_timeout_s:.0f}s"
    if max_runtime_s and max_runtime_s > 0 and (now - start_time) > max_runtime_s:
        return True, f"exceeded max runtime {max_runtime_s:.0f}s"
    return False, ""


def _conda_env_exists(env_name: str) -> bool | None:
    """Return whether a conda env exists, or None if conda cannot be queried."""
    conda_exe = shutil.which("conda")
    if not conda_exe:
        return None

    try:
        result = subprocess.run(
            [conda_exe, "env", "list", "--json"],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
    except Exception:
        return None

    if result.returncode != 0:
        return None

    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError:
        return None

    env_paths = payload.get("envs", [])
    env_names = {Path(p).name for p in env_paths}
    return env_name in env_names


def _get_conda_env_path(env_name: str) -> Path | None:
    """Return the filesystem path for a conda environment, or None if unavailable."""
    conda_exe = shutil.which("conda")
    if not conda_exe:
        return None

    try:
        result = subprocess.run(
            [conda_exe, "env", "list", "--json"],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
    except Exception:
        return None

    if result.returncode != 0:
        return None

    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError:
        return None

    for env_path in payload.get("envs", []):
        path_obj = Path(env_path)
        if path_obj.name == env_name:
            return path_obj
    return None


def _get_conda_env_python(env_name: str) -> str | None:
    """Resolve the python executable for a conda environment when possible."""
    env_path = _get_conda_env_path(env_name)
    if env_path is None:
        return None

    candidates = []
    if os.name == "nt":
        candidates.append(env_path / "python.exe")
    else:
        candidates.append(env_path / "bin" / "python")
        candidates.append(env_path / "python")

    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    return None


def _resolve_conda_env_name(env_name: str) -> tuple[str, bool] | tuple[None, bool]:
    """Resolve cp3 conda env name, accepting known alias fallbacks when possible."""
    exists = _conda_env_exists(env_name)
    if exists is True:
        return env_name, False
    if exists is None:
        return env_name, False

    aliases = {
        "bfs2-cp3": ["cellpose3"],
        "cellpose3": ["bfs2-cp3"],
    }
    for candidate in aliases.get(env_name, []):
        candidate_exists = _conda_env_exists(candidate)
        if candidate_exists is True:
            return candidate, True

    return None, False


def _list_tiff_files(folder: Path, stem: str) -> list[Path]:
    """``stem.tif`` and ``stem.tiff`` files in ``folder``: the CP3 runner reads both spellings."""
    return sorted({*folder.glob(f"{stem}.tif"), *folder.glob(f"{stem}.tiff")})


def get_available_channels_from_tiff_dir(tiff_dir: Path) -> set[int]:
    """
    Detect which channels are available in a TIFF directory.

    Looks for files matching pattern *_C{channel}_T*.tif and returns
    the set of channel indices found.

    Parameters
    ----------
    tiff_dir : Path
        Directory containing TIFF files

    Returns
    -------
    set[int]
        Set of channel indices found in the directory
    """
    if not tiff_dir.is_dir():
        return set()

    channels_found = set()
    # The same names the CP3 runner reads: _T####.tif and single-file OME-TIFF _T####.ome.tif.
    pattern = re.compile(r"_C(\d+)_T\d+\.(?:ome\.)?tiff?$", re.IGNORECASE)

    for tiff_file in _list_tiff_files(tiff_dir, "*"):
        match = pattern.search(tiff_file.name)
        if match:
            channels_found.add(int(match.group(1)))

    return channels_found


_TIMEPOINT_RE = re.compile(r"_T(\d+)\.(?:ome\.)?tiff?$", re.IGNORECASE)


def tiff_dir_timepoints(tiff_dir: Path, ch: int) -> set[int]:
    """The 1-based timepoints the CP3 runner will find for channel ``ch`` in a TIFF folder.

    Mirrors the runner's discovery: ``*_C{ch}_T*.tif`` first, and when that matches nothing, the
    channel-less ``*_T*.tif`` files of a single-channel OME-TIFF folder; the timepoint is read from
    ``_T####.tif`` or ``_T####.ome.tif``.
    """
    files = _list_tiff_files(tiff_dir, f"*_C{ch}_T*") or _list_tiff_files(tiff_dir, "*_T*")
    return {int(m.group(1)) for f in files if (m := _TIMEPOINT_RE.search(f.name))}


def all_timepoints(raw_path: str, scene_idx: int | None) -> list[int]:
    """Every 1-based timepoint of an input: the ``_T####`` indices of a TIFF folder, or 1..T from
    the file's metadata. Empty when neither can be read."""
    input_path = Path(raw_path)
    if input_path.is_dir():
        return sorted(
            {int(m.group(1)) for f in _list_tiff_files(input_path, "*_T*") if (m := _TIMEPOINT_RE.search(f.name))}
        )
    try:
        from bfs2.io.metadata_extractor import extract_metadata

        count = int(extract_metadata(raw_path, scene=scene_idx).n_timepoints or 0)
    except Exception as exc:  # noqa: BLE001 - reported by the caller as "cannot determine"
        logger.warning(f"[Parallel Denoise] Could not read the timepoint count of {raw_path}: {exc}")
        return []
    return list(range(1, count + 1))


def get_expected_output_filename(raw_path: str, channel: int, timepoint: int, scene_idx: int | None) -> str:
    """
    Generate the expected output filename for a denoise task.

    Matches the naming convention in denoise_cp3_runner.py:
    {raw_stem}{scene_suffix}_C{ch}_T{t_idx:04d}.tif

    For TIFF directories: uses directory name as stem, scene already embedded in name
    For raw files: uses file stem with scene suffix added
    """
    import re

    path = Path(raw_path)
    is_tiff_dir = path.is_dir()

    if is_tiff_dir:
        # For TIFF directories, use the full directory name as the stem
        # (dots are part of the name, not extensions)
        raw_stem = path.name

        # Check if scene is already in the directory name (e.g., "filename_S0")
        # If so, don't add scene suffix again
        if re.search(r"_S\d+$", raw_stem):
            scene_suffix = ""
        else:
            scene_suffix = f"_S{scene_idx}" if scene_idx is not None else ""
    else:
        # For raw files, use file stem and strip extension suffixes like .ome
        raw_stem = path.stem
        while "." in raw_stem:
            raw_stem, _ = raw_stem.rsplit(".", 1)
        scene_suffix = f"_S{scene_idx}" if scene_idx is not None else ""

    return f"{raw_stem}{scene_suffix}_C{channel}_T{timepoint:04d}.tif"


def resolve_device_isolation(
    gpu_device: str | None, inherited_visible_devices: str | None = None
) -> tuple[str | None, str | None]:
    """Decide CUDA device pinning for a single denoise subprocess.

    ``gpu_device`` is in this process's own device numbering. ``inherited_visible_devices``
    is this process's ``CUDA_VISIBLE_DEVICES`` (``None`` when unset): the child's variable
    is not resolved relative to its parent's, so a pinned id is mapped through it.

    Returns ``(device_arg, visible_devices)``:

    - ``device_arg``: value to pass to the runner's ``--device`` flag.
    - ``visible_devices``: value for ``CUDA_VISIBLE_DEVICES``; ``None`` means leave
      the inherited value untouched.

    When ``gpu_device`` names exactly one GPU (e.g. ``"1"``), the subprocess is
    pinned to the physical GPU that id refers to via ``CUDA_VISIBLE_DEVICES`` and the
    runner is told ``--device 0`` (the only visible device). This stops default-device
    (``cuda:0``) init paths — e.g. the cuBLASLt probe's ``device="cuda"``
    allocation, cudnn warmup — from leaking a stray context onto physical GPU 0
    from a subprocess that actually owns a different GPU. In per-GPU sharded runs
    that leak made GPU 0 carry ~2x the VRAM and extra load versus its peers.

    Multi-GPU (e.g. ``"0,1"``) and unset cases do no pinning: the device list is passed
    through unchanged and the child keeps the inherited restriction, so its ids mean the
    same GPUs they do here.
    """
    if gpu_device is None:
        return None, None
    ids = [d.strip() for d in str(gpu_device).split(",") if d.strip()]
    if len(ids) == 1:
        return "0", cuda_visible_devices_for(ids[0], inherited_visible_devices)
    return str(gpu_device), None


def plan_gpu_slots_for_workload(requested_slots: int, n_gpus: int, effective_tasks: int) -> int:
    """Scale concurrent GPU model slots down to match the available work.

    A "slot" is a model instance a GPU can run concurrently; a second slot lets
    one slot's eval overlap the other slot's imread/rescale so the GPU doesn't
    drop to 0% between timepoints. That overlap only needs each slot to be fed
    once, so we keep up to ``requested_slots`` as long as every slot on a GPU
    has at least one task (``tasks_per_gpu >= slots``); below that we shrink to
    the number of slots we can actually keep busy (``tasks_per_gpu``).

    ``effective_tasks`` is the whole-batch task count (channels x timepoints x
    scenes in the subprocess), NOT a single scene — a plate with few timepoints
    but several scenes still fills the slots. Never returns below 1.

    This deliberately loosens the earlier ``tasks_per_gpu >= slots * 2`` rule,
    which collapsed the common 2-FL-channel / few-timepoint workload to a single
    slot and left the GPU idling between evals. Slots are still bounded upstream
    by the VRAM-aware autotuner and the worker count, so this does not add OOM
    risk — it only stops the small-batch heuristic from over-shrinking.
    """
    slots = max(1, int(requested_slots))
    n_gpus = max(1, int(n_gpus))
    tasks_per_gpu = max(1, int(effective_tasks) // n_gpus)
    return max(1, min(slots, tasks_per_gpu))


def _uses_scene_reference(mode: str, task_kwargs: dict[str, Any]) -> bool:
    """Whether the run freezes a per-scene recast reference (selfcal, or dynamic on a baseline).

    Such a run must not be timepoint-sharded: each shard would measure its own reference."""
    return mode == "selfcal" or "dynamic_baseline" in task_kwargs


def _dynamic_baseline_kwargs(params: dict, mode: str, channel_params: dict) -> dict[str, Any]:
    """The runner kwargs for dynamic mode on a baseline (``denoise_dynamic_baseline``); {} otherwise,
    so a run without it builds exactly the command it always did."""
    baseline = str(params.get("denoise_dynamic_baseline", "none") or "none").strip().lower()
    if mode != "dynamic" or baseline in ("", "none"):
        return {}
    if baseline not in ("selfcal", "constant"):
        raise ValueError(f"denoise_dynamic_baseline={baseline!r}: expected none, selfcal or constant")
    kwargs: dict[str, Any] = {
        "dynamic_baseline": baseline,
        "dynamic_max_adjust": float(params.get("denoise_dynamic_max_adjust", 0.10)),
        "dynamic_smoothing": float(params.get("denoise_dynamic_smoothing", 0.3)),
        "profile_anchor_pct": float(params.get("denoise_profile_anchor_pct", 99.0)),
    }
    if baseline == "constant":
        missing = [
            f"const_ch{ch}_{k}"
            for ch in channel_params
            for k in ("raw_max", "out_min", "out_max")
            if params.get(f"const_ch{ch}_{k}") in (None, "")
        ]
        if missing:
            raise ValueError(
                f"denoise_dynamic_baseline=constant needs the constant recast, but {missing} are not set; "
                f"run the denoise profile (bfs denoise_profile) or set them, or use the selfcal baseline."
            )
        kwargs["baseline_constants"] = {
            ch: (
                _integer_raw_max(ch, params[f"const_ch{ch}_raw_max"]),
                float(params[f"const_ch{ch}_out_min"]),
                float(params[f"const_ch{ch}_out_max"]),
            )
            for ch in channel_params
        }
    return kwargs


def _integer_raw_max(ch: int, value: Any) -> int:
    """``const_ch{ch}_raw_max`` as the integer the CP3 runner's ``--ch{ch}_raw_max`` parses (``2000.0`` -> 2000)."""
    number = float(value)
    if not number.is_integer():
        raise ValueError(
            f"const_ch{ch}_raw_max={value!r} must be a whole number (the CP3 runner reads it as an integer); "
            f"set it to {round(number)} or re-run the denoise profile."
        )
    return int(number)


def _parse_selfcal_reference_tp(raw: str) -> int:
    """``selfcal_reference_tp`` as a timepoint number (``"102.0"`` from a spreadsheet -> 102)."""
    try:
        number = float(raw)
    except ValueError:
        number = float("nan")
    if not number.is_integer() or number < 0:
        raise ValueError(
            f"selfcal_reference_tp={raw!r} is not a timepoint: set a whole timepoint number such as 102 "
            "(the T number in the file names), or leave it blank for each position's first timepoint."
        )
    return int(number)


def _role_raw_max_mult(ch: int, params: dict) -> float:
    """Per-role raw_max multiplier for dynamic/selfcal denoise, derived from the channel roles
    (``nuclei_channel_index`` / ``cyto_channel_index`` — set by the filelist/param builder), matching
    the two-pass recast: nuclei 3.13, cyto 5.87, any other FL channel 3.13. Lets a bat-built param file
    drive per-role scaling with no per-index ``dyn_ch{N}_raw_max_mult`` (which stays an explicit
    override). Uses ``denoise_contrast``'s role map — a sibling numpy-only module, no CuPy import."""
    from bfs2.preprocessing.denoise_contrast import (
        DEFAULT_RAW_MAX_MULT,
        DEFAULT_RAW_MAX_MULT_DEFAULT,
        role_of,
    )

    roles: dict[str, int] = {}
    for role, key in (("nuclei", "nuclei_channel_index"), ("cyto", "cyto_channel_index")):
        v = params.get(key)
        if v not in (None, ""):
            try:
                roles[role] = int(v)
            except (TypeError, ValueError):
                continue
    return float(DEFAULT_RAW_MAX_MULT.get(role_of(int(ch), roles), DEFAULT_RAW_MAX_MULT_DEFAULT))


def denoise_all_channels_task(
    raw_path: str,
    output_dir: str,
    channels: list[int],
    tp_start: int,
    tp_end: int,
    mode: str,
    norm: str,
    p_low: float,
    p_high: float,
    channel_params: dict,  # constant: {ch:(raw_max,out_min,out_max)}; dynamic: {ch:(mult,out_min_pct,out_max_pct)}
    denoise_model: str = "denoise_cyto3",
    eval_mode: str = "slice",
    save_raw: bool = False,
    scene_idx: int | None = None,
    cp3_python: str | None = None,
    cp3_env_name: str = "bfs2-cp3",
    threaded_workers: int = 4,
    file_workers: int = 4,
    gpu_device: str | None = None,
    gpu_slots: int = 1,
    compression: str = "zstd",
    max_inflight: int = 0,
    save_queue_depth: int = 0,
    cudnn_benchmark: bool = True,
    use_bfloat16: bool = False,
    compile_model: bool = False,
    use_tensorrt: bool = False,
    trt_cache_dir: str | None = None,
    gpu_tiler: bool = False,
    trt_batch_size: int = 8,
    stall_timeout_s: float = 1800.0,
    max_runtime_s: float = 0.0,
    tp_stride: int = 1,
    tp_offset: int = 0,
    forward_tp_range: bool = True,
    task_id: str = "all_channels",
    output_callback=None,
    scene_manifest: list[dict] | None = None,
    channel_tasks: dict[int, list[int]] | None = None,
    selfcal_headroom: float = 0.20,
    selfcal_black_point_frac: float = 0.10,
    selfcal_bright_k: float = 3.0,
    selfcal_area_max: int = 757,  # px (mag-adaptive; caller converts from um^2 via voxel_xy_um)
    selfcal_black_k: float = 3.0,
    selfcal_black_k_sweep: str = "",
    selfcal_reference_tp: int | None = None,
    host_ram_budget_gb: float = 0.0,
    dynamic_baseline: str = "none",
    dynamic_max_adjust: float = 0.10,
    dynamic_smoothing: float = 0.3,
    profile_anchor_pct: float = 99.0,
    baseline_constants: dict | None = None,
) -> tuple[int, str, int]:
    """
    Denoise ALL channels and ALL timepoints in a SINGLE subprocess.

    Loads the DenoiseModel once per GPU and reuses for all channels/timepoints.
    When gpu_device specifies multiple GPUs (e.g. "0,1"), the runner loads one
    model per GPU and round-robins timepoints for parallel inference.

    Parameters
    ----------
    raw_path : str
        Path to raw image file or TIFF directory
    output_dir : str
        Output directory
    channels : list[int]
        List of channels to process
    tp_start : int
        First timepoint (1-based)
    tp_end : int
        Last timepoint (1-based)
    forward_tp_range : bool
        Pass ``--tp_start/--tp_end`` to the runner. False when no range was requested:
        the runner then processes every timepoint, and a real window starting at T0000
        stays distinguishable from "no range".
    mode : str
        "dynamic" or "constant"
    norm : str
        Normalization method
    p_low, p_high : float
        Percentile bounds for dynamic mode
    channel_params : dict
        Per-channel parameters. Constant mode: {ch: (raw_max, out_min, out_max)}.
        Dynamic mode: {ch: (raw_max_mult, out_min_pct, out_max_pct)} — the runner resolves
        raw_max = mult x median-per-slice-p99 and out_min/out_max from the denoised float at runtime.
    denoise_model : str
        Cellpose 3 restoration model the runner loads (``--denoise_model``). Without it the runner
        falls back to its own default, ``denoise_cyto3``, whatever the project CSV says.
    eval_mode : str
        "slice" or "3d"
    save_raw : bool
        Whether to save raw data
    scene_idx : int, optional
        Scene index
    cp3_python : str, optional
        Path to CP3 Python executable
    cp3_env_name : str
        CP3 conda environment name
    gpu_device : str, optional
        Comma-separated GPU device IDs (e.g. "0,1"). Loads one model per GPU.

    Returns
    -------
    tuple[int, str, int]
        (exit_code, message, num_timepoints_processed)
    """
    if tp_stride < 1:
        tp_stride = 1
    tp_offset = int(tp_offset)
    timepoints_for_task = [tp for tp in range(tp_start, tp_end + 1) if ((tp - 1 - tp_offset) % tp_stride == 0)]
    n_scenes = len(scene_manifest) if scene_manifest else 1
    # When an explicit task set is provided, the real workload is the size of
    # that set (modulo the stride filter); the range above only bounds it.
    if channel_tasks:
        num_actual_tasks = sum(
            1 for ch_tps in channel_tasks.values() for tp in ch_tps if ((tp - 1 - tp_offset) % tp_stride == 0)
        )
        num_timepoints = num_actual_tasks * n_scenes
    else:
        num_timepoints = len(timepoints_for_task) * len(channels) * n_scenes
    channels_str = ",".join(str(ch) for ch in channels)

    runner_script = Path(__file__).parent / "denoise_cp3_runner.py"

    # When a single GPU is named, pin the subprocess to it via CUDA_VISIBLE_DEVICES (see env
    # build below) and remap --device to 0 so the only visible GPU is used; visible_devices is
    # the physical GPU gpu_device names under this process's own CUDA_VISIBLE_DEVICES. Resolved
    # before the sidecars below: a gpu_device the parent cannot see raises here, and the
    # sidecars are only removed by the launch's own `finally`, which a raise this early skips.
    device_arg, visible_devices = resolve_device_isolation(gpu_device, os.environ.get("CUDA_VISIBLE_DEVICES"))

    # Write manifest file for batched multi-scene mode
    manifest_path = None
    if scene_manifest and len(scene_manifest) > 1:
        import json as _json

        manifest_path = Path(output_dir) / f".denoise_manifest_{task_id}.json"
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        with open(manifest_path, "w") as f:
            _json.dump({"scenes": scene_manifest}, f)
        logger.info(f"[{task_id}] Wrote manifest with {len(scene_manifest)} scenes to {manifest_path}")

    # Write per-task sidecar so the subprocess only touches the explicit
    # (channel, timepoint) gap set, not the full range. Lets sparse re-runs
    # complete in a single pass and avoids re-decoding done timepoints.
    tasks_file_path: Path | None = None
    if channel_tasks:
        import json as _json

        tasks_file_path = Path(output_dir) / f".denoise_tasks_{task_id}.json"
        tasks_file_path.parent.mkdir(parents=True, exist_ok=True)
        # Serialize as [[ch, tp], ...] — JSON has no tuple type, but the runner
        # rebuilds a set of tuples on load.
        pairs = sorted({(int(ch), int(tp)) for ch, tps in channel_tasks.items() for tp in tps})
        with open(tasks_file_path, "w") as f:
            _json.dump({"tasks": [list(p) for p in pairs]}, f)
        logger.info(f"[{task_id}] Wrote {len(pairs)} (ch, tp) task(s) to {tasks_file_path}")

    if manifest_path:
        base_args = ["--manifest", str(manifest_path)]
    else:
        base_args = ["--raw", str(raw_path), "--out", str(output_dir)]

    if tasks_file_path is not None:
        base_args.extend(["--tasks_file", str(tasks_file_path)])

    if forward_tp_range:
        base_args.extend(["--tp_start", str(tp_start), "--tp_end", str(tp_end)])

    base_args.extend(
        [
            "--channels",
            channels_str,
            "--max_workers",
            str(threaded_workers),
            "--file_workers",
            str(file_workers),
            "--eval_mode",
            eval_mode,
            "--denoise_model",
            str(denoise_model),
            "--tp_stride",
            str(tp_stride),
            "--tp_offset",
            str(tp_offset),
            "--threaded",
            "--compression",
            str(compression),
        ]
    )

    # Pass GPU device IDs to the runner for multi-GPU model loading.
    # Each GPU gets gpu_slots model instances for concurrent inference.
    # (device_arg / visible_devices are resolved above, before any sidecar is written.)
    if device_arg is not None:
        base_args.extend(["--device", device_arg])
    if gpu_slots > 1:
        base_args.extend(["--gpu_slots", str(gpu_slots)])

    if save_raw:
        base_args.append("--save_raw")
    if host_ram_budget_gb and host_ram_budget_gb > 0:
        # The runner streams a timepoint in z-slabs when its in-RAM working set does not fit its
        # share of this budget (it cannot import bfs2, so the budget is handed over).
        base_args.extend(["--host_ram_budget_gb", f"{float(host_ram_budget_gb):.3f}"])
    if max_inflight and int(max_inflight) > 0:
        base_args.extend(["--max_inflight", str(int(max_inflight))])
    if save_queue_depth and int(save_queue_depth) > 0:
        base_args.extend(["--save_queue_depth", str(int(save_queue_depth))])
    base_args.extend(["--cudnn_benchmark", "true" if cudnn_benchmark else "false"])
    # bf16 + TensorRT crashes the denoise runner, and the TRT engine sets its own
    # precision anyway, so bf16 autocast only applies to the PyTorch path.
    if use_bfloat16 and use_tensorrt:
        logger.warning(f"[{task_id}] BFloat16 is disabled because TensorRT is enabled for denoising.")
    elif use_bfloat16:
        base_args.append("--use_bfloat16")
    if compile_model:
        base_args.append("--compile_model")
    if use_tensorrt:  # pragma: no cover - subprocess CLI assembly, exercised on GPU
        base_args.append("--use_tensorrt")
        if trt_cache_dir:
            base_args.extend(["--trt_cache_dir", str(trt_cache_dir)])
    if gpu_tiler:
        base_args.append("--gpu_tiler")
        # The tiler batches `trt_batch_size` tiles per forward, so the engine's
        # dynamic profile has to be built that wide; Cellpose's own loop only
        # ever asks for 8 and works under any wider profile.
        base_args.extend(["--trt_batch_size", str(int(trt_batch_size))])

    if mode == "constant":
        base_args.extend(["--mode", "constant"])
        # Add per-channel parameters
        for ch, (raw_max, out_min, out_max) in channel_params.items():
            base_args.extend(
                [
                    f"--ch{ch}_raw_max",
                    str(raw_max or 2000),
                    f"--ch{ch}_out_min",
                    str(out_min or 0),
                    f"--ch{ch}_out_max",
                    str(out_max or 65535),
                ]
            )
    else:
        # dynamic OR selfcal: both carry per-channel self-calibration (mult, out_min_pct, out_max_pct).
        # selfcal additionally applies out_max headroom + black-point cap + interphase masking and
        # freezes the recast per position (see denoise_cp3_runner selfcal mode).
        base_args.extend(["--mode", mode, "--norm", norm, "--p_low", str(p_low), "--p_high", str(p_high)])
        if mode == "selfcal" or dynamic_baseline != "none":
            base_args.extend(
                [
                    "--selfcal_headroom",
                    str(selfcal_headroom),
                    "--selfcal_black_point_frac",
                    str(selfcal_black_point_frac),
                    "--selfcal_bright_k",
                    str(selfcal_bright_k),
                    "--selfcal_area_max",
                    str(int(selfcal_area_max)),
                    "--selfcal_black_k",
                    str(selfcal_black_k),
                    "--selfcal_black_k_sweep",
                    str(selfcal_black_k_sweep),
                ]
            )
        if mode == "selfcal" and selfcal_reference_tp is not None:
            base_args.extend(["--selfcal_reference_tp", str(int(selfcal_reference_tp))])
        if mode == "dynamic" and dynamic_baseline != "none":
            # Dynamic on a baseline: the selfcal or constant recast, moved by bounded smoothed drift.
            base_args.extend(
                [
                    "--dynamic_baseline",
                    str(dynamic_baseline),
                    "--dynamic_max_adjust",
                    str(float(dynamic_max_adjust)),
                    "--dynamic_smoothing",
                    str(float(dynamic_smoothing)),
                    "--profile_anchor_pct",
                    str(float(profile_anchor_pct)),
                ]
            )
            for ch, (raw_max, out_min, out_max) in (baseline_constants or {}).items():
                base_args.extend(
                    [
                        f"--ch{ch}_raw_max",
                        str(raw_max),
                        f"--ch{ch}_out_min",
                        str(out_min),
                        f"--ch{ch}_out_max",
                        str(out_max),
                    ]
                )
        # Per-channel dynamic (per-stack self-calibrating) recast params.
        for ch, (raw_max_mult, out_min_pct, out_max_pct) in channel_params.items():
            base_args.extend(
                [
                    f"--ch{ch}_raw_max_mult",
                    str(raw_max_mult if raw_max_mult else 3.13),
                    f"--ch{ch}_out_min_pct",
                    str(out_min_pct if out_min_pct is not None else 0.0),
                    f"--ch{ch}_out_max_pct",
                    str(out_max_pct if out_max_pct is not None else 99.99),
                ]
            )

    if scene_idx is not None:
        base_args.extend(["--scene", str(scene_idx)])

    # Build command
    if cp3_python and Path(cp3_python).exists():
        cmd = [cp3_python, str(runner_script)] + base_args
    else:
        cmd = ["conda", "run", "-n", cp3_env_name, "python", str(runner_script)] + base_args

    scenes_desc = f", {n_scenes} scene(s)" if n_scenes > 1 else ""
    logger.info(
        f"[{task_id}] Running SINGLE subprocess with {threaded_workers} threaded workers for "
        f"{len(channels)} channels, {len(timepoints_for_task)} sharded timepoints{scenes_desc}"
    )
    logger.info(
        f"[{task_id}] Channels: {channels_str}, Timepoints: T{tp_start:04d}-T{tp_end:04d}, "
        f"shard stride={tp_stride} offset={tp_offset}"
    )
    logger.info(
        f"[{task_id}] This loads the model ONCE and uses {threaded_workers} threads for parallel I/O with GPU inference"
    )
    logger.info(
        f"[{task_id}] Processing {len(channels)} channels x {len(timepoints_for_task)} sharded timepoints "
        f"with {threaded_workers} threaded workers"
    )

    try:
        if not runner_script.exists():
            logger.error(f"[{task_id}] Runner script not found: {runner_script}")
            return 1, f"[X] Runner script not found: {runner_script}", 0

        import platform

        use_shell = platform.system() == "Windows" and cmd[0] == "conda"

        # Progress-based watchdog: never kill a subprocess that is still
        # completing timepoints, no matter how slow each large 3D volume is.
        # We only abort after `stall_timeout_s` of zero new completions (a hang),
        # or — if set — an absolute `max_runtime_s` ceiling. The old fixed
        # `num_timepoints * 30s` budget killed healthy jobs on lattice volumes
        # whose per-timepoint eval runs 100-200s.
        logger.info(
            f"[{task_id}] Watchdog: stall_timeout={stall_timeout_s:.0f}s, "
            f"max_runtime={'disabled' if not max_runtime_s else f'{max_runtime_s:.0f}s'}, "
            f"workload={num_timepoints} timepoint(s)"
        )

        # Build a CLEAN environment for the CP3 subprocess.
        # CRITICAL: The parent process (bfs2 env) has PATH entries with its
        # own CUDA/PyTorch DLLs. On Windows, even with cp3 paths first,
        # DLL loading can pick up conflicting libraries from bfs2 entries
        # deeper in PATH, causing ACCESS_VIOLATION (0xC0000005) segfaults
        # on the very first CUDA operation.
        # Fix: REMOVE all other conda env paths from PATH, keeping only
        # cp3 env paths and essential system paths.
        env = os.environ.copy()
        if cp3_python and platform.system() == "Windows":
            cp3_env_dir = str(Path(cp3_python).parent)
            cp3_env_dir_lower = cp3_env_dir.lower()

            # Build cp3 env paths
            cp3_paths = [
                cp3_env_dir,
                str(Path(cp3_env_dir) / "Library" / "bin"),
                str(Path(cp3_env_dir) / "Scripts"),
                str(Path(cp3_env_dir) / "Library" / "mingw-w64" / "bin"),
            ]

            # Filter PATH: keep cp3 paths + system paths, REMOVE other conda envs
            existing_parts = env.get("PATH", "").split(";")
            filtered_parts = []
            for p in existing_parts:
                p_lower = p.lower().strip()
                if not p_lower:
                    continue
                # Keep if it's a cp3 env path
                if cp3_env_dir_lower in p_lower:
                    filtered_parts.append(p)
                # Remove if it's ANY other conda env path (bfs2, base, etc.)
                elif ".conda" in p_lower and "envs" in p_lower:
                    continue
                elif "miniconda3" in p_lower or "anaconda3" in p_lower:
                    continue
                else:
                    # Keep system paths (Windows, NVIDIA, etc.)
                    filtered_parts.append(p)

            # Prepend cp3 paths (deduplicating)
            clean_path_parts = cp3_paths.copy()
            for p in filtered_parts:
                if p not in clean_path_parts:
                    clean_path_parts.append(p)

            env["PATH"] = ";".join(clean_path_parts)
            env["CONDA_PREFIX"] = cp3_env_dir
            # Clean up stale conda stack vars that point to bfs2 env
            env["CONDA_DEFAULT_ENV"] = "cp3_3.13"
            for key in list(env.keys()):
                if key.startswith("CONDA_PREFIX_"):
                    del env[key]
            env["CONDA_SHLVL"] = "1"
        if visible_devices is not None:
            # Pin this subprocess to a single physical GPU. With only one GPU
            # visible, default-device (cuda:0) ops can't leak a context onto
            # physical GPU 0 from a shard that owns a different GPU.
            env["CUDA_VISIBLE_DEVICES"] = visible_devices
            logger.info(
                f"[{task_id}] Pinned to physical GPU {visible_devices} "
                f"(CUDA_VISIBLE_DEVICES={visible_devices}, runner --device {device_arg})"
            )

        # CUDA module loading mode. EAGER is the Blackwell + CUDA 13.0 workaround
        # for the cellpose eager-inference path (lazy loading can segfault on new
        # architectures there). On the TensorRT path the net is a TRT engine, not
        # that eager path, and TensorRT recommends LAZY for faster init + lower
        # VRAM — so use LAZY only when TensorRT is enabled.
        env["CUDA_MODULE_LOADING"] = "LAZY" if use_tensorrt else "EAGER"
        # Disable CUDA cache to avoid stale PTX compilations for new SM
        env["CUDA_CACHE_DISABLE"] = "1"
        # Remove system CUDA_PATH to prevent runtime from loading mismatched toolkit
        for key in list(env.keys()):
            if key.startswith("CUDA_PATH"):
                del env[key]

        # Use Popen for real-time progress streaming to the UI callback.
        popen_args: str | list[str] = subprocess.list2cmdline(cmd) if use_shell else cmd

        import time as _time

        stdout_lines = []
        # Outputs count only if this run wrote them: with skip-if-exists off an old file is still on
        # disk, and counting it would pass a rewrite that failed. Record every output's modification
        # time now; one that existed must have changed. A rewrite that lands on the same coarse
        # timestamp (FAT, some SMB shares) then reads as missing, which fails loud rather than silent.
        out_dirs = [Path(output_dir), *(Path(entry["out"]) for entry in scene_manifest or [])]
        # None: the file existed but its time could not be read, so no run can prove it rewrote it.
        before_run: dict[Path, int | None] = {}
        for out_dir in out_dirs:
            if out_dir.is_dir():
                for tif in out_dir.glob("*.tif"):
                    try:
                        before_run[tif] = tif.stat().st_mtime_ns
                    except OSError:
                        before_run[tif] = None
        proc = subprocess.Popen(
            args=popen_args,
            shell=use_shell,
            stdout=subprocess.PIPE,
            # Merge stderr into stdout so the child can never block on a full
            # stderr pipe while parent is reading only stdout.
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
            bufsize=1,  # Line-buffered
        )

        assert proc.stdout is not None
        timed_out = False
        abort_reason = ""
        try:
            # Stream stdout line by line for real-time progress.
            # The subprocess emits a heartbeat at least every HEARTBEAT_INTERVAL_S
            # (30s), so readline() wakes up regularly even when an eval is mid-
            # flight — giving the stall watchdog a chance to run on each line.
            start_time = _time.time()
            last_progress_time = start_time
            last_completed = 0
            while True:
                line = proc.stdout.readline()
                if not line and proc.poll() is not None:
                    break
                if line:
                    line = line.rstrip("\n")
                    stdout_lines.append(line)
                    logger.info(f"[{task_id}] {line}")
                    # Forward progress lines to UI callback
                    if output_callback and "[Progress]" in line:
                        output_callback(line)
                    elif output_callback and "[CP3 Runner]" in line and "Model" not in line:
                        output_callback(line)

                    # Reset the stall timer whenever the subprocess advances
                    # (a new completed timepoint or a fresh [Progress] line).
                    made_progress, last_completed = detect_progress(line, last_completed)
                    if made_progress:
                        last_progress_time = _time.time()

                # Abort only on a genuine stall (no progress) or the optional
                # absolute ceiling — never just because the job is slow.
                abort, abort_reason = should_abort_subprocess(
                    _time.time(),
                    last_progress_time,
                    start_time,
                    stall_timeout_s,
                    max_runtime_s,
                )
                if abort:
                    logger.error(f"[{task_id}] Aborting subprocess: {abort_reason}")
                    proc.kill()
                    timed_out = True
                    # Fall through to file verification below — the subprocess may
                    # have finished all writes and only hung during shutdown.
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        pass
                    break

            returncode = proc.returncode
        finally:
            proc.stdout.close()

        # Clean up manifest file
        if manifest_path and manifest_path.exists():
            try:
                manifest_path.unlink()
            except Exception:
                pass
        if tasks_file_path and tasks_file_path.exists():
            try:
                tasks_file_path.unlink()
            except Exception:
                pass

        # Always verify output files, regardless of subprocess exit code.
        # The subprocess may crash during shutdown even after writing most files.
        def _written(path: Path) -> bool:
            try:
                mtime = path.stat().st_mtime_ns
            except OSError:
                return False
            if path not in before_run:
                return True
            prior = before_run[path]
            return prior is not None and mtime != prior

        files_found = 0
        if scene_manifest and len(scene_manifest) > 1:
            for entry in scene_manifest:
                scene_out = Path(entry["out"])
                scene_tifs = list(scene_out.glob("*.tif"))
                files_found += len([f for f in scene_tifs if "_C" in f.name and _written(f)])
            expected_total = len(channels) * len(timepoints_for_task) * len(scene_manifest)
        else:
            output_dir_path = Path(output_dir)
            if channel_tasks:
                # Only count the gap-filling (ch, tp) pairs this run was asked
                # to produce, so partial success/failure metrics are scoped to
                # the actual workload — not the full requested range.
                for ch, ch_tps in channel_tasks.items():
                    for tp in ch_tps:
                        if (tp - 1 - tp_offset) % tp_stride != 0:
                            continue
                        expected_filename = get_expected_output_filename(raw_path, ch, tp, scene_idx)
                        if _written(output_dir_path / expected_filename):
                            files_found += 1
                expected_total = sum(
                    1 for ch_tps in channel_tasks.values() for tp in ch_tps if (tp - 1 - tp_offset) % tp_stride == 0
                )
            else:
                for ch in channels:
                    for tp in timepoints_for_task:
                        expected_filename = get_expected_output_filename(raw_path, ch, tp, scene_idx)
                        if _written(output_dir_path / expected_filename):
                            files_found += 1
                expected_total = len(channels) * len(timepoints_for_task)

        if returncode != 0:
            # Subprocess hanging on shutdown (e.g. CUDA teardown) can trip the
            # watchdog after all files are already written. Treat that as success.
            if timed_out and files_found == expected_total:
                logger.warning(
                    f"[{task_id}] Subprocess watchdog fired ({abort_reason}) during shutdown, "
                    f"but all {files_found} output files are on disk — treating as success"
                )
                return (
                    0,
                    f"[OK] Completed {files_found} files (subprocess hung on shutdown; killed: {abort_reason})",
                    files_found,
                )
            fail_reason = f"Aborted ({abort_reason})" if timed_out else f"exit code {returncode}"
            all_output = "\n".join(stdout_lines[-40:])
            logger.error(f"[{task_id}] Subprocess failed ({fail_reason})")
            logger.error(f"[{task_id}] Last output: {all_output[-2000:]}")
            if files_found > 0:
                logger.warning(f"[{task_id}] Despite failure, {files_found}/{expected_total} files created")
                return (
                    1,
                    f"[PARTIAL] Subprocess failed ({fail_reason}) but {files_found}/{expected_total} files created",
                    files_found,
                )
            return 1, f"[X] Subprocess failed ({fail_reason}): {all_output[-500:]}", 0

        if files_found == expected_total:
            logger.info(f"[{task_id}] [OK] All {files_found} output files verified")
            return (
                0,
                f"[OK] Completed {files_found} files ({len(channels)} channels x {len(timepoints_for_task)} tp x {n_scenes} scenes)",
                files_found,
            )
        elif files_found > 0:
            # A partial run used to return 0, so the stage reported success with
            # half the dataset missing: a 200-timepoint series produced 101 files
            # and the pipeline carried on as if complete. ``files_found`` counts
            # only the pairs THIS run was asked for, so a resumed run that fills
            # its gaps still lands in the ``== expected_total`` branch above —
            # reaching here genuinely means the run did less than it was asked.
            logger.error(f"[{task_id}] Partial: {files_found}/{expected_total} files created")
            return (
                1,
                f"[PARTIAL] only {files_found} of {expected_total} files were created. "
                f"Re-run to fill the gap (existing outputs are skipped), or check the "
                f"subprocess log above for why the remaining {expected_total - files_found} were not written.",
                files_found,
            )
        else:
            logger.error(f"[{task_id}] No output files created")
            last_output = "\n".join(stdout_lines[-30:])
            if last_output:
                logger.error(f"[{task_id}] Subprocess output:\n{last_output}")
            return 1, "[X] No output files created", 0

    except subprocess.TimeoutExpired:
        logger.error(f"[{task_id}] Subprocess wait timed out during shutdown")
        return 1, "[X] Subprocess wait timed out during shutdown", 0
    except FileNotFoundError:
        cmd_preview = " ".join(cmd[:3]) if len(cmd) > 3 else " ".join(cmd)
        logger.error(f"[{task_id}] Command not found: {cmd_preview}...")
        return 1, f"[X] Command not found: {cmd_preview}... (set cp3_python in params)", 0
    except Exception as e:
        logger.error(f"[{task_id}] Exception: {str(e)}")
        return 1, f"[X] Error: {str(e)[:200]}", 0


def resolve_channels_spec(
    channels_str: str,
    raw_path: str,
    scene_idx: int | None = None,
    output_callback: Any = None,
) -> list[int]:
    """Resolve a ``channels`` parameter into the concrete channel indices to denoise.

    ``"all"`` is answered from the input itself; anything else is a literal
    comma-separated list. A TIFF directory is enumerated from its
    ``*_C<n>_T*.tif`` filenames, because BioImage cannot open a directory and
    resolving from metadata there silently collapsed to ``[0]``.

    A single image is answered by ``extract_metadata``, NOT by BioImage: bioio
    routes ND2 through the ``nd2`` package, which raises on a file whose
    experiment record never finalized, and the fallback below turns that into
    "denoise channel 0 only" -- a partial result reported as a success.
    """
    if channels_str.lower() != "all":
        channels = [int(c.strip()) for c in channels_str.split(",") if c.strip()]
        logger.info(f"  Explicit channels: {channels}")
        return channels

    input_path = Path(raw_path)
    if input_path.is_dir():
        found = get_available_channels_from_tiff_dir(input_path)
        channels = sorted(found) if found else [0]
        logger.info(f"  'all' channels resolved from TIFF directory to: {channels}")
        if output_callback:
            output_callback(f"[DEBUG] 'all' resolved from TIFF directory to channels: {channels}")
        return channels

    # No BIOIO_AVAILABLE precondition: extract_metadata picks the reader per
    # format, and several of them need no bioio at all -- ND2 through
    # RemoteND2Reader, local and http(s) CZI through pylibczirw. Gating on bioio
    # returned [0] for those, silently denoising one channel of a multi-channel
    # file. A reader that genuinely cannot open the input raises, and the
    # handler below is what falls back.
    try:
        from bfs2.io.metadata_extractor import extract_metadata

        n_channels = extract_metadata(raw_path, scene=scene_idx).n_channels
        channels = list(range(n_channels))
        logger.info(f"  'all' channels resolved to {n_channels} channels from metadata: {channels}")
        if output_callback:
            output_callback(f"[DEBUG] Detected {n_channels} channels in file, processing all: {channels}")
        return channels
    except Exception as e:
        logger.error(f"  Failed to get channel count from metadata: {e}")
        logger.warning("  Falling back to channels [0] only")
        if output_callback:
            output_callback("[WARNING] Could not detect channels, defaulting to [0]")
        return [0]


def resolve_timepoints_for_range(input_path: Path, tp_range: tuple[int, int]) -> list[int]:
    """Map a 1-based ``tp_range`` onto the timepoint numbers on disk.

    Canonical staged files are named ``..._C<c>_T<t>.tif``, and ``<t>`` is the
    acquisition's own numbering -- ``T0100``..``T0299`` for a series stitched
    from TP100 onwards. Selections elsewhere in BFS2 (``tp_range``, the file
    list's tp_start/tp_end) count 1..N instead, so the two only coincide when the
    filenames happen to start at 1.

    Returns the ``tp_range``-th through ``tp_range``-th available timepoints, in
    file order. Falls back to the literal range when the directory holds no
    parseable timepoints (an ND2/CZI input, or an empty directory), which keeps
    the previous behaviour for every non-staged caller.
    """
    if not input_path.is_dir():
        return list(range(tp_range[0], tp_range[1] + 1))

    available = sorted(
        {
            int(m.group(1))
            for f in input_path.rglob("*.tif*")
            if (m := re.search(r"_T(\d+)\.(?:ome\.)?tiff?$", f.name, flags=re.IGNORECASE))
        }
    )
    if not available:
        return list(range(tp_range[0], tp_range[1] + 1))

    start = max(1, tp_range[0]) - 1
    stop = min(tp_range[1], len(available))
    selected = available[start:stop]
    if not selected:
        logger.warning(
            "resolve_timepoints_for_range: %s selects nothing from %d available timepoints (T%d-T%d)",
            tp_range,
            len(available),
            available[0],
            available[-1],
        )
    return selected


def timepoints_for_window(input_path: Path, tp_range: tuple[int, int], params: dict[str, Any]) -> list[int]:
    """The filename timepoints a ``tp_range`` selects from ``input_path``.

    When an earlier step already applied the window to this input (the orchestrator sets
    ``TP_RANGE_STAGED_KEY``), ``tp_range`` is in the staged files' own ``T`` numbers and
    is matched literally: the input holds only the window, so counting it 1..N again
    turned 97-108 into "the 97th to 108th of 12 files" and selected nothing. Otherwise
    the range counts 1..N over the timepoints present (resolve_timepoints_for_range).
    """
    if not params.get(TP_RANGE_STAGED_KEY):
        return resolve_timepoints_for_range(input_path, tp_range)
    if not input_path.is_dir():
        return list(range(tp_range[0], tp_range[1] + 1))
    present = {
        int(m.group(1))
        for f in input_path.rglob("*.tif*")
        if (m := re.search(r"_T(\d+)\.(?:ome\.)?tiff?$", f.name, flags=re.IGNORECASE))
    }
    return sorted(t for t in present if tp_range[0] <= t <= tp_range[1])


def discard_stale_selfcal_recasts(
    scene_dirs: list[Path], channels: list[int], timepoints: list[int], *, skip_existing: bool
) -> list[str]:
    """Forget a channel's frozen selfcal recast only when no output written with it survives this run.

    A timelapse must keep one recast per (scene, channel) so its intensity range stays fixed, and the
    sidecar is how a later run (a resume, or a rerun of some timepoints) keeps it. It is matched on
    settings only, so it cannot tell the images changed: a channel whose every output this run
    rewrites (skip-if-exists off and all of them inside ``timepoints``, or none on disk) must measure
    it afresh. If any output of that channel survives (outside the rerun range, or kept by
    skip-if-exists), its recast stays, or the rerun timepoints would drift from the rest.

    The sidecar sits beside the outputs, in the scene folder or its ``Denoised`` subfolder (where
    ``enumerate_existing_denoise_outputs`` looks). Returns ``"<sidecar> channel <ch>"`` per recast dropped.
    """
    from .denoise_cp3_runner import SELFCAL_SIDECAR

    rerun = set(timepoints)
    dropped: list[str] = []
    for scene_dir in scene_dirs:
        # Strict: a scan that failed must not read as "no output survives" and discard a recast still
        # in use (a share that dropped mid-run).
        try:
            existing = enumerate_existing_denoise_outputs(scene_dir, channels, strict=True)
        except OSError as exc:
            raise RuntimeError(
                f"Could not read the denoise outputs in {scene_dir} ({exc}), so BFS2 cannot tell which "
                "survive this run. Check the drive is reachable, then re-run denoise."
            ) from exc
        survivors = {ch for ch, tp in existing if skip_existing or tp not in rerun}
        for sidecar in (scene_dir / SELFCAL_SIDECAR, scene_dir / "Denoised" / SELFCAL_SIDECAR):
            if not sidecar.is_file():
                continue
            try:
                data = json.loads(sidecar.read_text(encoding="utf-8"))
                stale = [key for key in data if int(key) in channels and int(key) not in survivors]
                if not stale:
                    continue
                for key in stale:
                    del data[key]
                if data:
                    tmp = sidecar.with_name(f".{sidecar.name}.{os.getpid()}.tmp")
                    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
                    os.replace(tmp, sidecar)
                else:
                    sidecar.unlink()
            except (OSError, ValueError, TypeError, AttributeError) as exc:
                # Left in place, the runner would silently reuse it for the new images.
                raise RuntimeError(
                    f"Could not update the selfcal recast {sidecar} ({exc}). Delete it by hand to "
                    "recompute every timepoint, then re-run denoise."
                ) from exc
            dropped += [f"{sidecar} channel {key}" for key in stale]
    return dropped


def _concurrent_denoise_runners(params: dict[str, Any], gpu_devices: list[int] | None) -> int:
    """How many CP3 runners can hold host RAM at once: one per denoise GPU.

    The orchestrator runs one denoise group per configured GPU at a time (its
    per-GPU batches and ``_denoise_gpu_gate``), and a multi-GPU call shards over
    its own devices, so either way up to that many runners share the host.
    """
    n_call = len(gpu_devices) if gpu_devices else 1
    if str(params.get("denoise_use_gpu", True)).strip().lower() not in ("true", "1", "yes"):
        return n_call
    configured = resolve_gpu_devices(params.get("gpu_devices", params.get("gpu_device", "0")), fallback=0, use_gpu=True)
    return max(1, n_call, len(configured))


def denoise_cp3_parallel(
    raw_path: str,
    output_dir: str,
    params: dict[str, Any],
    scene_idx: int | None = None,
    cp3_python: str | None = None,
    cp3_env_name: str = "bfs2-cp3",
    max_workers: int = 4,
    output_callback=None,
    gpu_devices: list[int] | None = None,
    scene_manifest: list[dict] | None = None,
) -> tuple[int, Path]:
    """
    Run CP3 denoising in a single subprocess with multi-GPU support.

    Spawns ONE subprocess that loads a model on each available GPU and
    round-robins timepoints across them for parallel inference. Threaded
    I/O workers keep all GPUs fed.

    Parameters
    ----------
    raw_path : str
        Path to raw image
    output_dir : str
        Output directory
    params : Dict[str, Any]
        Denoising parameters. Key params:
        - gpu_workers: number of I/O threads (default: 4)
        - denoise_channels: "0", "0,1", or "all"
        - tp_range: "1-100" (1-based inclusive)
    scene_idx : int, optional
        Scene index
    cp3_python : str, optional
        CP3 python executable
    cp3_env_name : str
        CP3 conda environment
    max_workers : int
        Ignored (kept for API compatibility). Thread count comes from gpu_workers param.
    output_callback : callable, optional
        Callback for progress updates
    gpu_devices : list[int], optional
        GPU device IDs (e.g. [0, 1]). One model loaded per GPU.

    Returns
    -------
    Tuple[int, Path]
        (exit_code, output_directory)
    """
    # Ensure output directory exists
    # CP3 runner will create Denoised/ and Raw/ subdirectories
    output_dir_path = Path(output_dir)
    output_dir_path.mkdir(parents=True, exist_ok=True)
    # Validated before any pre-flight work: an unknown name would otherwise reach the runner.
    denoise_model = resolve_denoise_model(params)

    # Resolve CP3 Python executable based on environment type settings in params
    logger.info(f"[Parallel Denoise] cp3_python arg: '{cp3_python}'")
    logger.info(f"[Parallel Denoise] params cp3_python: '{params.get('cp3_python', '')}'")
    logger.info(f"[Parallel Denoise] params cp3_env_type: '{params.get('cp3_env_type', 'venv')}'")
    logger.info(f"[Parallel Denoise] params cp3_env_name: '{params.get('cp3_env_name', cp3_env_name)}'")
    logger.info(f"[Parallel Denoise] params cp3_env_path: '{params.get('cp3_env_path', '')}'")

    resolved_python, resolved_env_name = resolve_cp3_python_from_params(
        params, cp3_python=cp3_python, cp3_env_name=cp3_env_name
    )
    # Backward compat: older saved configs may omit cp3_env_type entirely while
    # still supplying a cp3_env_name. Treat an empty/missing type as conda so
    # those configs keep working instead of hitting the hard-error branch.
    cp3_env_type = str(params.get("cp3_env_type") or "").lower()
    if not cp3_env_type:
        cp3_env_type = "conda"

    if resolved_python:
        cp3_python = resolved_python
        logger.info(f"[Parallel Denoise] Resolved cp3_python: {cp3_python}")
    elif cp3_env_type == "conda":
        # Fall back to conda env resolution
        cp3_env_name = resolved_env_name or cp3_env_name
        conda_resolved_env, used_alias = _resolve_conda_env_name(cp3_env_name)
        if conda_resolved_env is None:
            msg = (
                f"[Parallel Denoise] CP3 environment '{cp3_env_name}' was not found. "
                "Set a valid `cp3_python`, `cp3_env_path`, or `cp3_env_name` before denoising."
            )
            logger.error(msg)
            if output_callback:
                output_callback(msg)
            return 1, Path(output_dir)
        if used_alias and conda_resolved_env != cp3_env_name:
            logger.warning(
                "[Parallel Denoise] Requested conda env '%s' not found; using detected alias '%s' instead",
                cp3_env_name,
                conda_resolved_env,
            )
            if output_callback:
                output_callback(
                    f"[Parallel Denoise] Requested env '{cp3_env_name}' not found; using '{conda_resolved_env}'"
                )
            cp3_env_name = conda_resolved_env
        cp3_python = _get_conda_env_python(cp3_env_name)
        if cp3_python:
            logger.info(
                "[Parallel Denoise] Resolved conda env '%s' to python executable: %s",
                cp3_env_name,
                cp3_python,
            )
        else:
            logger.info(f"[Parallel Denoise] Will use conda run with env: {cp3_env_name}")
    else:
        msg = (
            f"[Parallel Denoise] CP3 environment not found (cp3_env_type={cp3_env_type}, "
            f"cp3_env_name={resolved_env_name or cp3_env_name}, cp3_env_path={params.get('cp3_env_path', '')}). "
            "Set cp3_python to an absolute path, or cp3_env_path to the venv directory, "
            "or cp3_env_type=conda with a valid cp3_env_name."
        )
        logger.error(msg)
        if output_callback:
            output_callback(msg)
        return 1, Path(output_dir)
    logger.info(f"[Parallel Denoise] Module path: {__file__}")

    # Parse parameters (case-insensitive check). "self"/"self-cal"/"per-position" -> one-pass
    # self-calibrating constant (selfcal); "constant" -> fixed const_ch recast; else dynamic.
    mode = str(params.get("denoise_method", "selfcal")).strip().lower()
    is_selfcal = "self" in mode or "per-position" in mode or "per position" in mode
    is_constant = ("constant" in mode) and not is_selfcal
    mode_str = "selfcal" if is_selfcal else ("constant" if is_constant else "dynamic")

    norm = params.get("denoise_norm", "percentile") if not is_constant else "none"
    p_low = float(params.get("denoise_p_low", 1.0))
    p_high = float(params.get("denoise_p_high", 99.0))

    # selfcal recast knobs. area_max is stored in physical um^2 and converted to pixels via the
    # dataset's XY pixel size, so the interphase mask scales with magnification (no fixed pixel count).
    selfcal_headroom = float(params.get("selfcal_headroom", 0.20))
    selfcal_black_point_frac = float(params.get("selfcal_black_point_frac", 0.10))
    selfcal_bright_k = float(params.get("selfcal_bright_k", 3.0))
    selfcal_black_k = float(params.get("selfcal_black_k", 3.0))
    selfcal_black_k_sweep = str(params.get("selfcal_black_k_sweep", "") or "")
    reference_tp_raw = str(params.get("selfcal_reference_tp", "") or "").strip()
    selfcal_reference_tp = _parse_selfcal_reference_tp(reference_tp_raw) if is_selfcal and reference_tp_raw else None
    selfcal_area_max_um2 = float(params.get("selfcal_area_max_um2", 20.0))
    voxel_xy_um = float(params.get("voxel_xy_um", 0.0) or params.get("pixel_size_xy", 0.0) or 0.1625)
    selfcal_area_max_px = int(round(selfcal_area_max_um2 / (voxel_xy_um * voxel_xy_um)))
    if is_selfcal:
        logger.info(
            f"[Parallel Denoise] selfcal: bright_k={selfcal_bright_k} area_max={selfcal_area_max_um2}um^2 "
            f"-> {selfcal_area_max_px}px @ {voxel_xy_um}um/px, headroom={selfcal_headroom}, "
            f"black_point_frac={selfcal_black_point_frac}"
            + (f", reference T{selfcal_reference_tp}" if selfcal_reference_tp is not None else "")
        )
    elif reference_tp_raw:
        logger.warning(
            f"[Parallel Denoise] selfcal_reference_tp={reference_tp_raw} is ignored: it applies to "
            f"denoise_method=selfcal, and this run is {mode_str}."
        )

    # Allow max_workers override from params (gpu_workers)
    # Default is 4 for good GPU utilization; set to 1 for memory-constrained systems
    params_max_workers = params.get("gpu_workers", None)
    if params_max_workers is not None:
        try:
            max_workers = int(params_max_workers)
            logger.info(f"[Parallel Denoise] Using gpu_workers from params: {max_workers}")
        except (ValueError, TypeError):
            pass  # Keep the default/passed value

    channels_str = params.get("denoise_channels", "0").strip()

    # DEBUG: Log parameter values received
    logger.info("[Parallel Denoise] Parameters received:")
    logger.info(f"  denoise_channels: '{channels_str}'")
    logger.info(f"  tp_range: '{params.get('tp_range', '')}'")
    if output_callback:
        output_callback(f"[DEBUG] Channels param: '{channels_str}', TP range param: '{params.get('tp_range', '')}'")

    # Parse channels
    input_path = Path(raw_path)
    channels = resolve_channels_spec(channels_str, raw_path, scene_idx, output_callback)

    # For TIFF directory inputs, validate which channels actually exist
    if input_path.is_dir():
        available_channels = get_available_channels_from_tiff_dir(input_path)
        if available_channels:
            logger.info(f"  Available channels in TIFF directory: {sorted(available_channels)}")
            if output_callback:
                output_callback(f"[DEBUG] Available channels in input: {sorted(available_channels)}")

            # Filter out channels that don't exist
            missing_channels = [ch for ch in channels if ch not in available_channels]
            if missing_channels:
                logger.warning(f"  Channels {missing_channels} not found in input directory, skipping them")
                if output_callback:
                    output_callback(f"[WARNING] Channels {missing_channels} not found in input, skipping")
                channels = [ch for ch in channels if ch in available_channels]

            if not channels:
                logger.error("  No valid channels to process after filtering")
                if output_callback:
                    output_callback("[ERROR] No valid channels to process")
                return 1, Path(output_dir)
        else:
            logger.warning(f"  Could not detect channels in TIFF directory: {input_path}")

    # Parse timepoints
    tp_range = parse_timepoint_range(params.get("tp_range", ""))
    if tp_range:
        # ``tp_range`` counts 1..N; the staged filenames carry whatever the
        # acquisition numbered its timepoints. Both the task set below and the
        # runner's own ``--tp_start/--tp_end`` filter compare against the T
        # parsed out of the filename, so a series staged as T0100..T0299 met a
        # window of 1..200 and silently processed only T0100..T0200 -- 101 of
        # 200 files, then reported "Completed 101/101 tasks" because 101 was
        # all it had been given.
        timepoints = timepoints_for_window(input_path, tp_range, params)
        if not timepoints:
            # resolve_timepoints_for_range warns and returns [] when the 1..N
            # window maps onto no file. Failing here with the range and what IS
            # on disk beats the bare "min() iterable argument is empty" that the
            # forwarded-range derivation below would otherwise raise.
            msg = (
                (
                    f"No staged file in {input_path} carries T{tp_range[0]:04d}-T{tp_range[1]:04d}, the "
                    f"timepoints staging selected for this window; check that the earlier stage produced them."
                )
                if params.get(TP_RANGE_STAGED_KEY)
                else (
                    f"Timepoint range {tp_range[0]}-{tp_range[1]} selects no timepoints from "
                    f"{input_path}. The range counts 1..N over the timepoints actually present, so "
                    f"check it against the staged files (and that the earlier stage produced them)."
                )
            )
            logger.error(f"[Parallel Denoise] {msg}")
            if output_callback:
                output_callback(f"[ERROR] {msg}")
            return 1, Path(output_dir)
        logger.info(
            f"  Timepoint range: {tp_range[0]}-{tp_range[1]} = {len(timepoints)} timepoint(s)"
            + (
                f" -> filename T{min(timepoints):04d}-T{max(timepoints):04d}"
                if timepoints and (min(timepoints), max(timepoints)) != tp_range
                else ""
            )
        )
    else:
        # No range: every timepoint of the input. The old fallback, [0], was no timepoint at all
        # (timepoints here are 1-based, and the runner filters its 1-based indices against this
        # set), so a run with no tp_range denoised nothing and still reported success.
        found = all_timepoints(raw_path, scene_idx)
        if not found:
            msg = (
                f"Could not determine the timepoints of {raw_path}; set tp_range (for example '1-10') "
                "in the parameters, or tp_start/tp_end in the file list, and re-run."
            )
            logger.error(f"[Parallel Denoise] {msg}")
            if output_callback:
                output_callback(f"[ERROR] {msg}")
            return 1, Path(output_dir)
        timepoints = found
        logger.info(f"  No tp_range specified: all {len(timepoints)} timepoint(s) of the input")

    # A batch shares one timepoint plan (one --tp_start/--tp_end for every scene), read above from the
    # first scene only. A scene with more timepoints would be cut short and still report success, so
    # scenes whose timepoints differ are denoised one at a time, each on its own plan.
    if scene_manifest and len(scene_manifest) > 1:
        plans = [
            timepoints_for_window(Path(entry["raw"]), tp_range, params)
            if tp_range
            else all_timepoints(entry["raw"], entry.get("scene_idx"))
            for entry in scene_manifest
        ]
        if any(plan != timepoints for plan in plans):
            logger.warning(
                f"[Parallel Denoise] The {len(scene_manifest)} batched scenes do not share their timepoints "
                f"({sorted({len(plan) for plan in plans})} per scene); denoising them one at a time."
            )
            exit_code = 0
            for entry in scene_manifest:
                code, _ = denoise_cp3_parallel(
                    raw_path=entry["raw"],
                    output_dir=entry["out"],
                    params=params,
                    scene_idx=entry.get("scene_idx"),
                    cp3_python=cp3_python,
                    cp3_env_name=cp3_env_name,
                    max_workers=max_workers,
                    output_callback=output_callback,
                    gpu_devices=gpu_devices,
                )
                exit_code = exit_code or code
            return exit_code, Path(output_dir)

    # Build channel-based task list (one task per channel, processing all timepoints)
    # This is more memory efficient: each subprocess loads the model ONCE and reuses it
    total_timepoints = 0

    # For each channel, determine which timepoints need processing.
    # One directory scan instead of N per-(channel, tp) globs — turns a slow-share
    # pre-flight from O(N) round-trips into O(1).
    channel_tasks = {}  # channel -> list of timepoints to process
    skipped_count = 0
    # With skip-if-exists off, a rerun must recompute every output: new settings would
    # otherwise leave the old outputs in place and report success.
    skip_existing = str(params.get("denoise_skip_if_exists", "True")).strip().lower() in ("true", "1", "yes")
    existing_outputs = (
        enumerate_existing_denoise_outputs(output_dir_path, list(channels), verify=True) if skip_existing else set()
    )
    logger.info(
        f"[Parallel Denoise] Pre-flight scan: {len(existing_outputs)} TIFF(s) already present "
        f"under {output_dir_path.resolve()}"
        + ("" if skip_existing else " (skip-if-exists off: existing outputs are recomputed)")
    )
    scene_dirs = [output_dir_path, *(Path(entry["out"]) for entry in scene_manifest or [])]
    for dropped in discard_stale_selfcal_recasts(scene_dirs, list(channels), timepoints, skip_existing=skip_existing):
        logger.info(f"[Parallel Denoise] Every output is being recomputed, so is its selfcal recast: {dropped}")

    # Timepoints read from a TIFF folder's filenames are a union over channels; plan each channel
    # only on the files it has, or a missing (channel, timepoint) file is a task the runner can
    # never produce and the run ends partial.
    per_channel = (
        {ch: tiff_dir_timepoints(input_path, ch) for ch in channels} if input_path.is_dir() and not tp_range else None
    )
    for ch in channels:
        ch_timepoints = [tp for tp in timepoints if per_channel is None or tp in per_channel[ch]]
        tps_to_process = [tp for tp in ch_timepoints if (ch, tp) not in existing_outputs]
        total_timepoints += len(ch_timepoints)
        skipped_count += len(ch_timepoints) - len(tps_to_process)
        if tps_to_process:
            channel_tasks[ch] = tps_to_process

    # Forensic record so we can see exactly which (ch, tp) pairs were planned
    # this run vs. what the existing-outputs pre-flight thought was already on
    # disk. Helps diagnose any future "stopped early" / "off-by-one" reports.
    #
    # Bounds come from `timepoints`, NOT from `tp_range`: `timepoints` already
    # holds the on-disk filename numbering that `resolve_timepoints_for_range`
    # mapped the 1..N window onto, and the runner applies --tp_start/--tp_end as
    # a second filter against the T parsed out of the filename. Forwarding the
    # logical 1-200 for a series staged as T0100..T0299 excluded every file and
    # the run died with "no input files were discovered".
    requested_tp_start, requested_tp_end = min(timepoints), max(timepoints)
    for ch, tps in sorted(channel_tasks.items()):
        gap_preview = ",".join(str(t) for t in tps[:8])
        more = "" if len(tps) <= 8 else f", ... ({len(tps) - 8} more)"
        logger.info(
            f"[Parallel Denoise] Ch{ch} missing TPs (requested {requested_tp_start}-{requested_tp_end}, "
            f"count={len(tps)}): [{gap_preview}{more}]"
        )

    # Log task analysis
    task_analysis_msg = "[Parallel Denoise] Task analysis (channel-based for memory efficiency):"
    logger.info(task_analysis_msg)
    if output_callback:
        output_callback(task_analysis_msg)

    total_msg = (
        f"  Total timepoints: {total_timepoints} ({len(channels)} channels, up to {len(timepoints)} timepoints each)"
    )
    logger.info(total_msg)
    if output_callback:
        output_callback(total_msg)

    skip_msg = f"  Skipped (output exists): {skipped_count}"
    logger.info(skip_msg)
    if output_callback:
        output_callback(skip_msg)

    to_process_count = sum(len(tps) for tps in channel_tasks.values())
    process_msg = f"  To process: {to_process_count} timepoints across {len(channel_tasks)} channel(s)"
    logger.info(process_msg)
    if output_callback:
        output_callback(process_msg)

    for ch, tps in channel_tasks.items():
        ch_detail = f"    - Channel {ch}: {len(tps)} timepoints (T{min(tps):04d}-T{max(tps):04d})"
        logger.info(ch_detail)
        if output_callback:
            output_callback(ch_detail)

    if not channel_tasks:
        if output_callback:
            output_callback("[Parallel Denoise] All tasks complete - skipping denoising")
        return 0, Path(output_dir)

    # Build per-channel parameters. Constant mode carries the fixed (raw_max, out_min, out_max)
    # recast; dynamic mode carries per-stack self-calibration (mult, out_min_pct, out_max_pct)
    # that the runner resolves at runtime (raw_max = mult x median-per-slice-p99 of each volume).
    # Declared: constant mode stores (int, float, float) and dynamic mode
    # (float, float, float), so the first branch alone would fix the type.
    channel_params: dict[int, tuple[float, float, float]] = {}
    for ch in channel_tasks.keys():
        if is_constant:
            ch_raw_max = int(params.get(f"const_ch{ch}_raw_max", 2000))
            ch_out_min = float(params.get(f"const_ch{ch}_out_min", 0.0))
            ch_out_max = float(params.get(f"const_ch{ch}_out_max", 65535.0))
            channel_params[ch] = (ch_raw_max, ch_out_min, ch_out_max)
            logger.info(f"[Parallel Denoise] Ch{ch}: raw_max={ch_raw_max}, out_min={ch_out_min}, out_max={ch_out_max}")
        else:
            # raw_max multiplier defaults to the PER-ROLE value derived from the channel roles
            # (nuclei_channel_index / cyto_channel_index — set by the filelist/param builder), matching
            # the two-pass recast (nuclei 3.13, cyto 5.87). So a bat-built param file needs no per-index
            # dyn_ch{N}_raw_max_mult; an explicit dyn_ch{N}_raw_max_mult still overrides.
            _ov = params.get(f"dyn_ch{ch}_raw_max_mult")
            ch_mult = float(_ov) if _ov not in (None, "") else _role_raw_max_mult(ch, params)
            ch_out_min_pct = float(params.get(f"dyn_ch{ch}_out_min_pct", 0.0))
            ch_out_max_pct = float(params.get(f"dyn_ch{ch}_out_max_pct", 99.99))
            channel_params[ch] = (ch_mult, ch_out_min_pct, ch_out_max_pct)
            logger.info(
                f"[Parallel Denoise] Ch{ch} (dynamic/selfcal): raw_max_mult={ch_mult}"
                f"{' (from role)' if _ov in (None, '') else ' (dyn_ch override)'}, "
                f"out_min_pct={ch_out_min_pct}, out_max_pct={ch_out_max_pct}"
            )

    # gpu_workers controls thread pool size inside the subprocess
    threaded_workers = int(params.get("gpu_workers", 2))
    file_workers = int(params.get("io_workers", max(8, threaded_workers)))
    # gpu_slots_per_device controls model instances per GPU (concurrent inference)
    gpu_slots = int(params.get("gpu_slots_per_device", 1))
    eval_mode = str(params.get("denoise_eval_mode", "3d")).lower()
    compression = str(params.get("denoise_compression") or "zstd").strip() or "zstd"
    max_inflight = int(params.get("denoise_max_inflight", 0) or 0)
    save_queue_depth = int(params.get("denoise_save_queue_depth", 0) or 0)
    cudnn_benchmark = str(params.get("denoise_cudnn_benchmark") or "true").lower() in ("true", "1", "yes")
    use_bfloat16 = str(params.get("denoise_use_bfloat16", "false")).lower() in ("true", "1", "yes")
    compile_model = str(params.get("denoise_compile_model", "false")).lower() in ("true", "1", "yes")
    use_tensorrt = str(params.get("denoise_use_tensorrt", "true")).lower() in ("true", "1", "yes")
    # TRT engines are GPU/model-specific, not scene-specific. When no explicit
    # denoise_trt_cache_dir is set, leave this empty so the runner defaults the
    # cache to the Cellpose model directory (<MODEL_DIR>/<model>_trt) — built
    # once and reused across datasets/runs, alongside the model itself.
    trt_cache_dir = str(params.get("denoise_trt_cache_dir", "") or "")
    gpu_tiler = str(params.get("denoise_gpu_tiler", "false")).lower() in ("true", "1", "yes")
    trt_batch_size = int(params.get("denoise_trt_batch_size", 36) or 36)
    # Watchdog knobs: kill a subprocess only after this many seconds of zero
    # new completions (a hang), never just because a large 3D volume is slow.
    # `denoise_max_runtime_s` is an optional absolute ceiling (0 = disabled).
    stall_timeout_s = float(params.get("denoise_stall_timeout_s", 1800) or 1800)
    max_runtime_s = float(params.get("denoise_max_runtime_s", 0) or 0)
    logger.info(
        f"[Parallel Denoise] Runtime config pass-through: denoise_model={denoise_model}, eval_mode={eval_mode}, "
        f"gpu_workers={threaded_workers}, file_workers={file_workers}, "
        f"gpu_slots_per_device={gpu_slots}, compression={compression}, "
        f"max_inflight={max_inflight or 'auto'}, save_queue_depth={save_queue_depth or 'auto'}, "
        f"cudnn_benchmark={cudnn_benchmark}, use_bfloat16={use_bfloat16}, compile_model={compile_model}, "
        f"use_tensorrt={use_tensorrt}, gpu_tiler={gpu_tiler}, stall_timeout_s={stall_timeout_s:.0f}, "
        f"max_runtime_s={'disabled' if not max_runtime_s else f'{max_runtime_s:.0f}'}"
        + (f", trt_cache_dir={trt_cache_dir}" if use_tensorrt else "")
    )

    # Preserve the full requested window so a partial completion at the tail
    # doesn't shrink it — `max(channel_tasks)` would silently drop the high TP
    # whenever the only missing pair lies below it. These are filename-space
    # values (see the derivation above), which is what the runner filters on.
    global_tp_start, global_tp_end = requested_tp_start, requested_tp_end
    channels_to_process = list(channel_tasks.keys())

    logger.info(
        (
            f"[Parallel Denoise] Forwarding range tp_start={global_tp_start} tp_end={global_tp_end} "
            if tp_range
            else "[Parallel Denoise] No range requested, none forwarded "
        )
        + f"(requested {requested_tp_start}-{requested_tp_end}, {to_process_count} task(s) across "
        f"{len(channel_tasks)} channel(s)); explicit task set sent via tasks-file"
    )

    # Only forward the explicit (ch, tp) set in single-scene mode; multi-scene
    # batches share one subprocess across scenes whose existing-output sets we
    # haven't pre-scanned here, so fall back to range-only behavior there.
    forwarded_channel_tasks = channel_tasks if not (scene_manifest and len(scene_manifest) > 1) else None

    # dict[str, Any]: splatted into denoise_all_channels_task's ~20 parameters,
    # and a joined value union matches none of them.
    common_kwargs: dict[str, Any] = {
        "raw_path": raw_path,
        "output_dir": str(output_dir),
        "tp_start": global_tp_start,
        "tp_end": global_tp_end,
        "forward_tp_range": bool(tp_range),
        "channel_tasks": forwarded_channel_tasks,
        "mode": mode_str,
        "norm": norm,
        "p_low": p_low,
        "p_high": p_high,
        "channel_params": channel_params,
        "selfcal_headroom": selfcal_headroom,
        "selfcal_black_point_frac": selfcal_black_point_frac,
        "selfcal_bright_k": selfcal_bright_k,
        "selfcal_area_max": selfcal_area_max_px,
        "selfcal_black_k": selfcal_black_k,
        "selfcal_black_k_sweep": selfcal_black_k_sweep,
        "selfcal_reference_tp": selfcal_reference_tp,
        **_dynamic_baseline_kwargs(params, mode_str, channel_params),
        "denoise_model": denoise_model,
        "eval_mode": eval_mode,
        "save_raw": False,
        "scene_idx": scene_idx,
        "cp3_python": cp3_python,
        "cp3_env_name": cp3_env_name,
        "threaded_workers": threaded_workers,
        "file_workers": file_workers,
        "gpu_slots": gpu_slots,
        "compression": compression,
        "max_inflight": max_inflight,
        "save_queue_depth": save_queue_depth,
        "cudnn_benchmark": cudnn_benchmark,
        "use_bfloat16": use_bfloat16,
        "compile_model": compile_model,
        "use_tensorrt": use_tensorrt,
        "trt_cache_dir": trt_cache_dir,
        "gpu_tiler": gpu_tiler,
        "trt_batch_size": trt_batch_size,
        "stall_timeout_s": stall_timeout_s,
        "max_runtime_s": max_runtime_s,
        # Per runner: this call's GPU shards and the orchestrator's other per-GPU denoise
        # groups run at once, so the host-RAM budget is shared by all of them.
        "host_ram_budget_gb": host_ram_budget_bytes() / 1e9 / _concurrent_denoise_runners(params, gpu_devices),
    }

    n_gpus = len(gpu_devices) if gpu_devices else 1

    # Honor the user's requested slots, but let the VRAM-aware autotuner drop
    # them when the device can't actually hold that many concurrent models
    # (the proper "over-scheduled" fallback). A second slot overlaps eval on
    # one model with the inter-timepoint I/O of the other, which keeps the GPU
    # busy instead of dropping to 0% between evals — so we do NOT cap multi-slot
    # 3D unconditionally. The earlier stats/in-place memory fixes keep the host
    # RAM of the extra in-flight volume bounded.
    from bfs2.utils.gpu_scheduler import autotune_gpu_slots_per_device

    if gpu_slots > 1:
        vram_per_slot_gb = float(params.get("denoise_vram_per_slot_gb", 8.0) or 8.0)
        tuned_slots = autotune_gpu_slots_per_device(
            requested_slots=gpu_slots,
            n_workers=threaded_workers,
            device=gpu_devices[0] if gpu_devices else None,
            vram_per_slot_gb=vram_per_slot_gb,
        )
        if tuned_slots != gpu_slots:
            logger.info(
                f"[Denoise] Autotuned gpu_slots {gpu_slots} -> {tuned_slots} "
                f"(free VRAM / {vram_per_slot_gb:.0f} GB-per-slot, bounded by {threaded_workers} workers)"
            )
            gpu_slots = tuned_slots
            common_kwargs["gpu_slots"] = gpu_slots

    # Scale gpu_slots down for small batches — no point loading 4 models per
    # GPU when there are only a handful of tasks to process.
    # NOTE: to_process_count is per-scene (channels * timepoints). When
    # scene_manifest batches multiple scenes into one subprocess, the real
    # workload is per-scene count * scenes — otherwise a single-tp multi-scene
    # run looks tiny (e.g. 2) and the heuristic caps GPU slots to 1.
    n_scenes_in_batch = max(1, len(scene_manifest)) if scene_manifest else 1
    effective_tasks = to_process_count * n_scenes_in_batch
    tp_per_gpu = max(1, effective_tasks // n_gpus) if n_gpus else effective_tasks
    if gpu_slots > 1:
        planned_slots = plan_gpu_slots_for_workload(gpu_slots, n_gpus, effective_tasks)
        if planned_slots != gpu_slots:
            old_slots = gpu_slots
            gpu_slots = planned_slots
            common_kwargs["gpu_slots"] = gpu_slots
            logger.info(
                f"[Denoise] Reduced gpu_slots {old_slots} -> {gpu_slots} "
                f"(only {tp_per_gpu} tasks per GPU across {n_scenes_in_batch} scene(s))"
            )

    force_device_sharding = str(params.get("denoise_force_device_sharding") or "true").lower() in ("true", "1", "yes")
    efficiency_msg = (
        f"[Denoise] {n_gpus} GPU(s) x {gpu_slots} slot(s), "
        f"{threaded_workers} workers, "
        f"{len(channel_tasks)} channel(s), {to_process_count} timepoints"
    )
    logger.info(efficiency_msg)
    if output_callback:
        output_callback(efficiency_msg)

    # For small batches, skip per-GPU sharding and use a single subprocess
    # with all GPUs. The startup cost of multiple subprocesses (conda env,
    # CUDA init, model loading) outweighs the benefit for few timepoints.
    # Threshold: shard only when each GPU gets enough work to justify its
    # own subprocess startup (~30-60s).
    shard_min_tp_per_gpu = int(params.get("denoise_shard_min_tp", 16))
    # NEVER timepoint-shard selfcal: each shard subprocess owns a separate ThreadedDenoiser
    # ._selfcal_cache, so the same scene/channel would freeze DIFFERENT recasts in different shards,
    # breaking constant-across-timepoints contrast. The single-subprocess path still uses all GPUs
    # (one model per device, shared cache), so a scene's recast is frozen once for all its timepoints.
    # A dynamic baseline is the same: its drift reference and EMA chain are per scene.
    scene_reference = _uses_scene_reference(mode_str, common_kwargs)
    can_shard = n_gpus > 1 and force_device_sharding and tp_per_gpu >= shard_min_tp_per_gpu
    use_sharding = can_shard and not scene_reference
    if can_shard and scene_reference:
        logger.info(
            f"[Denoise] {mode_str}: timepoint-sharding disabled (single multi-GPU subprocess) so the "
            "per-position recast reference stays the same across timepoints."
        )

    if use_sharding:
        from concurrent.futures import ThreadPoolExecutor, as_completed

        shard_msg = (
            f"[Denoise] Per-GPU sharding enabled: {n_gpus} subprocess(es), one per GPU, "
            f"stride={n_gpus} across timepoints"
        )
        logger.info(shard_msg)
        if output_callback:
            output_callback(shard_msg)

        workers_per_proc = max(4, (threaded_workers + n_gpus - 1) // n_gpus)
        file_workers_per_proc = max(4, (file_workers + n_gpus - 1) // n_gpus)
        max_inflight_per_proc = 0
        if max_inflight and max_inflight > 0:
            max_inflight_per_proc = max(1, (max_inflight + n_gpus - 1) // n_gpus)

        results: list[tuple[int, str, int]] = []
        with ThreadPoolExecutor(max_workers=n_gpus) as ex:
            futs = []
            assert gpu_devices is not None
            for shard_offset, dev_id in enumerate(gpu_devices):
                # dict[str, Any]: this is splatted into a 20-parameter call,
                # and a joined value union matches none of them.
                shard_kwargs: dict[str, Any] = dict(common_kwargs)
                shard_kwargs.update(
                    {
                        "channels": channels_to_process,
                        "gpu_device": str(dev_id),
                        "threaded_workers": workers_per_proc,
                        "file_workers": file_workers_per_proc,
                        "max_inflight": max_inflight_per_proc,
                        "tp_stride": n_gpus,
                        "tp_offset": shard_offset,
                        "task_id": f"gpu{dev_id}",
                        "output_callback": output_callback,
                        "scene_manifest": scene_manifest,
                    }
                )
                futs.append(ex.submit(denoise_all_channels_task, **shard_kwargs))
            for fut in as_completed(futs):
                results.append(fut.result())

        exit_code = 0 if all(r[0] == 0 for r in results) else 1
        completed_timepoints = sum(r[2] for r in results)
        message = " | ".join(r[1] for r in results if r[1])
    else:
        # Single subprocess with all GPUs — either single GPU, sharding disabled,
        # or small batch where startup overhead > sharding benefit.
        if n_gpus > 1 and tp_per_gpu < shard_min_tp_per_gpu:
            skip_msg = (
                f"[Denoise] Using single subprocess for {to_process_count} timepoints "
                f"(< {shard_min_tp_per_gpu}/GPU threshold) — avoids duplicate startup"
            )
            logger.info(skip_msg)
            if output_callback:
                output_callback(skip_msg)

        gpu_device_str = None
        if gpu_devices:
            gpu_device_str = ",".join(str(d) for d in gpu_devices)

        exit_code, message, completed_timepoints = denoise_all_channels_task(
            channels=channels_to_process,
            gpu_device=gpu_device_str,
            output_callback=output_callback,
            scene_manifest=scene_manifest,
            **common_kwargs,
        )

    if exit_code == 0:
        if output_callback:
            output_callback(f"[Progress] {message}")
    else:
        if output_callback:
            output_callback(f"[Error] {message}")

    # Summary
    summary = f"[Denoise] Complete: {skipped_count} skipped, {completed_timepoints} processed"
    logger.info(summary)
    if output_callback:
        output_callback(summary)

    return exit_code, Path(output_dir)
