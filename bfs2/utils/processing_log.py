"""
Processing Log — captures ALL parameters actually used at runtime.

Enables direct comparison between GUI and CLI runs by logging the
serialized Request object at the start of each pipeline stage.
"""

from __future__ import annotations

import dataclasses
import inspect
import logging
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def _find_project_root(output_dir: Path) -> Path:
    """Walk up from output_dir to find the project root.

    Checks for ``configs/`` subdir first (definitive marker), then for
    stage directories (``segmented/``, ``tracked/``, ``preprocessed/``)
    as siblings (heuristic).
    """
    _STAGE_DIRS = {"segmented", "tracked", "preprocessed", "features"}

    d = output_dir
    for _ in range(5):
        if (d / "configs").is_dir():
            return d
        children = {c.name for c in d.iterdir() if c.is_dir()} if d.is_dir() else set()
        if children & _STAGE_DIRS:
            return d
        parent = d.parent
        if parent == d:
            break
        d = parent
    if output_dir.parent.name in _STAGE_DIRS:
        return output_dir.parent.parent
    return output_dir


def _extract_tp_tag(request: Any) -> str:
    """Extract a timepoint tag like '_T0001' from a request's input paths."""
    import re as _re

    for attr in ("nuclei_input_override", "input_path"):
        _override = getattr(request, attr, None)
        if _override is not None:
            _tp_match = _re.search(r"_T(\d+)", str(_override))
            if _tp_match:
                return f"_T{_tp_match.group(1)}"
    return ""


def _extract_scene_name(request: Any) -> str:
    """Extract scene folder name like 'filename_S0' from a request's input path."""
    import re as _re

    input_path = getattr(request, "input_path", None)
    if input_path is not None:
        name = Path(input_path).name if Path(input_path).is_dir() else Path(input_path).stem
        # Strip channel/timepoint suffixes to get scene base: keep up to _S#
        match = _re.match(r"(.+_S\d+)", name)
        if match:
            return match.group(1)
        return name
    return ""


def write_processing_log(
    request: Any,
    stage: str,
    output_dir: Path,
) -> Path | None:
    """Write a processing log for the given request and stage.

    Logs are written under
    ``{project_root}/performance_reports/ProcessingLogs/{scene}/``.
    Falls back to ``{output_dir}/performance_reports/...`` if
    the request has no config_path.

    Filenames include the timepoint for easy identification:
    ``{stage}_T0001_{timestamp}_{unique}.log``

    Args:
        request: A dataclass request object (PreprocessRequest, etc.)
        stage: Pipeline stage name (e.g. "preprocessing", "segmentation")
        output_dir: Root output directory for this run

    Returns:
        Path to the written log file, or None if logging failed.
    """
    try:
        timestamp = datetime.now().strftime("%Y%m%dT%H%M%S%f")
        unique = uuid.uuid4().hex[:6]

        # Place performance_reports at the project root.
        # The config CSV lives at {project_root}/configs/params.csv,
        # so .parent.parent gives the project root.
        scene_name = _extract_scene_name(request)
        config_csv = getattr(request, "config_path", None)
        if config_csv and Path(str(config_csv)).exists():
            csv_parent = Path(str(config_csv)).parent
            base = (csv_parent.parent if csv_parent.name == "configs" else csv_parent) / "performance_reports"
        else:
            base = _find_project_root(Path(output_dir)) / "performance_reports"

        log_dir = base / "ProcessingLogs" / scene_name if scene_name else base / "ProcessingLogs"
        log_dir.mkdir(parents=True, exist_ok=True)

        _tp_tag = _extract_tp_tag(request)
        log_path = log_dir / f"{stage}{_tp_tag}_{timestamp}_{unique}.log"

        # Extract fields from the dataclass
        if not dataclasses.is_dataclass(request):
            return None

        fields = {
            f.name: getattr(request, f.name, None) for f in dataclasses.fields(request) if f.name != "extra_params"
        }
        extra_params: dict[str, Any] = getattr(request, "extra_params", None) or {}

        # Sort fields alphabetically
        sorted_fields = sorted(fields.items())

        # Build log content
        lines: list[str] = []
        sep = "=" * 60
        lines.append(sep)
        lines.append(f"BFS2 Processing Log - {stage.upper()}")
        lines.append(sep)
        mode = _detect_processing_mode()
        lines.append(f"Timestamp: {datetime.now().isoformat()}")
        lines.append(f"Run ID:    {getattr(request, 'run_id', 'unknown')}")
        lines.append(f"Mode:      {mode}")
        lines.append(f"Stage:     {stage}")
        lines.append("")

        # --- Request parameters ---
        lines.append(f"--- Request Parameters ({len(sorted_fields)} params) ---")
        for name, value in sorted_fields:
            lines.append(f"{name} = {value}")
        lines.append("")

        # --- Extra parameters from CSV ---
        if extra_params:
            sorted_extra = sorted(extra_params.items())
            lines.append(f"--- Extra Parameters from CSV ({len(sorted_extra)} params) ---")
            for name, value in sorted_extra:
                lines.append(f"{name} = {value}")
            lines.append("")

        # --- Performance options ---
        perf_opts = _extract_performance_options(fields, extra_params)
        if perf_opts:
            lines.append(f"--- Performance Options ({len(perf_opts)} params) ---")
            for name, value in perf_opts:
                lines.append(f"{name} = {value}")
            lines.append("")

        # --- Divergence check ---
        divergences = _find_divergences(fields, extra_params)
        lines.append("--- Divergence Check ---")
        if divergences:
            for msg in divergences:
                lines.append(msg)
        else:
            lines.append("No divergences detected.")
        lines.append("")

        log_path.write_text("\n".join(lines), encoding="utf-8")

        # Print condensed console summary
        _print_console_summary(request, stage, sorted_fields, log_path)

        return log_path

    except Exception as e:
        # Never crash the pipeline, but log the failure for diagnostics
        logger.warning(f"Failed to write {stage} processing log to {output_dir}: {e}", exc_info=True)
        return None


def complete_processing_log(
    log_path: Path | None,
    duration_seconds: float,
    result: Any = None,
) -> None:
    """Append runtime summary to an existing processing log file.

    Called after a stage completes to record how long it took and
    key result metrics.

    Args:
        log_path: Path returned by ``write_processing_log``.
        duration_seconds: Wall-clock time for the stage.
        result: The result dataclass (PreprocessResult, etc.), optional.
    """
    if log_path is None or not log_path.exists():
        return
    try:
        lines: list[str] = []
        lines.append("")
        lines.append("--- Runtime Summary ---")
        lines.append(f"Duration:  {_format_duration(duration_seconds)}")

        if result is not None:
            success = getattr(result, "success", None)
            if success is not None:
                lines.append(f"Status:    {'SUCCESS' if success else 'FAILED'}")
            error = getattr(result, "error_message", None)
            if error:
                lines.append(f"Error:     {error}")

            # Stage-specific metrics
            metrics = _extract_result_metrics(result)
            if metrics:
                for name, value in metrics:
                    lines.append(f"{name}: {value}")

        lines.append("")

        with open(log_path, "a", encoding="utf-8") as f:
            f.write("\n".join(lines))

        # Print console timing
        stage = log_path.stem.split("_", 1)[0]  # e.g. "preprocessing" from "preprocessing_20260318T..."
        print(f"[ProcessingLog] {stage.upper()} completed in {_format_duration(duration_seconds)}")

    except Exception as e:
        logger.debug(f"Failed to complete processing log at {log_path}: {e}")


def _format_duration(seconds: float) -> str:
    """Format seconds into human-readable duration."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes = int(seconds // 60)
    secs = seconds % 60
    if minutes < 60:
        return f"{minutes}m {secs:.1f}s"
    hours = int(minutes // 60)
    mins = minutes % 60
    return f"{hours}h {mins}m {secs:.0f}s"


def _extract_result_metrics(result: Any) -> list[tuple[str, Any]]:
    """Pull key metrics from a result dataclass for the runtime summary."""
    metrics: list[tuple[str, Any]] = []
    # Each result type has different interesting fields
    metric_fields = [
        ("channels_processed", "Channels processed"),
        ("num_objects", "Objects detected"),
        ("num_timepoints", "Timepoints processed"),
        ("num_tracks", "Tracks created"),
        ("num_frames", "Frames tracked"),
        ("num_features", "Features extracted"),
        ("num_classified", "Cells classified"),
        ("stages_completed", "Stages completed"),
        ("stages_failed", "Stages failed"),
    ]
    for attr, label in metric_fields:
        val = getattr(result, attr, None)
        if val is not None and val != 0 and val != [] and val != {}:
            metrics.append((label, val))
    return metrics


_PERFORMANCE_KEYWORDS = {
    "gpu",
    "cpu",
    "device",
    "worker",
    "thread",
    "batch",
    "chunk",
    "precision",
    "bfloat",
    "tensorrt",
    "compile",
    "mixed",
    "tile",
    "downsample",
    "prefetch",
    "memory",
    "cache",
    "concurrent",
    "parallel",
    "slots",
}


def _extract_performance_options(
    fields: dict[str, Any],
    extra_params: dict[str, Any],
) -> list[tuple[str, Any]]:
    """Extract performance-related options from request fields and extra_params."""
    result: list[tuple[str, Any]] = []
    for name, value in sorted(fields.items()):
        name_lower = name.lower()
        if any(kw in name_lower for kw in _PERFORMANCE_KEYWORDS):
            result.append((name, value))
    # Also check extra_params for performance keys
    for name, value in sorted(extra_params.items()):
        name_lower = name.lower()
        if any(kw in name_lower for kw in _PERFORMANCE_KEYWORDS):
            result.append((f"csv:{name}", value))
    return result


def _find_divergences(
    fields: dict[str, Any],
    extra_params: dict[str, Any],
) -> list[str]:
    """Compare request fields vs CSV extra_params for mismatches."""
    if not extra_params:
        return []

    divergences: list[str] = []

    # Build a mapping from request field names to plausible CSV keys
    # e.g. request.denoise -> csv denoise_enabled, request.z_attenuation -> csv z_attenuation_enabled
    field_to_csv_candidates: dict[str, list[str]] = {}
    for name in fields:
        candidates = list(
            dict.fromkeys(
                [
                    name,
                    f"{name}_enabled",
                    name.replace("_", ""),
                ]
            )
        )
        field_to_csv_candidates[name] = candidates

    for field_name, field_value in fields.items():
        for csv_key in field_to_csv_candidates[field_name]:
            if csv_key in extra_params:
                csv_value = extra_params[csv_key]
                if not _values_match(field_value, csv_value):
                    divergences.append(f"{field_name}: request={field_value}, csv_{csv_key}={csv_value}  <-- MISMATCH")

    return divergences


def _values_match(request_val: Any, csv_val: Any) -> bool:
    """Compare values loosely (handle str/bool/int coercion)."""
    if request_val == csv_val:
        return True

    # Normalize booleans vs strings
    r_str = str(request_val).lower().strip()
    c_str = str(csv_val).lower().strip()

    if r_str == c_str:
        return True

    # "true"/"false" vs "1"/"0"
    bool_map = {"true": "1", "false": "0", "yes": "1", "no": "0"}
    if bool_map.get(r_str) == c_str or r_str == bool_map.get(c_str):
        return True

    # Numeric comparison
    try:
        if float(r_str) == float(c_str):
            return True
    except (ValueError, TypeError):
        pass

    return False


def _print_console_summary(
    request: Any,
    stage: str,
    sorted_fields: list[tuple[str, Any]],
    log_path: Path,
) -> None:
    """Print a one-line summary to the console."""
    # Pick a few key params to highlight based on stage
    key_params = _pick_key_params(request, stage)
    key_str = ", ".join(f"{k}={v}" for k, v in key_params)
    n_params = len(sorted_fields)
    rel_path = log_path.name
    print(f"[ProcessingLog] {stage.upper()} | {key_str} | {n_params} params -> ProcessingLogs/{rel_path}")


def _pick_key_params(request: Any, stage: str) -> list[tuple[str, Any]]:
    """Pick 2-4 key params for the console summary based on stage."""
    keys_by_stage: dict[str, list[str]] = {
        "preprocessing": ["denoise", "z_attenuation", "crop_enabled", "black_reference"],
        "segmentation": ["model_nuc", "nuclei_method", "use_gpu", "do_merge_detection"],
        "tracking": ["search_radius", "gap_frames", "cost_function", "use_gpu"],
        "features": ["cp_enabled", "use_gpu", "output_format"],
        "classification": ["classifier_type", "use_gpu"],
        "pipeline": ["stages"],
    }
    keys = keys_by_stage.get(stage, [])
    result = []
    for k in keys:
        val = getattr(request, k, None)
        if val is not None:
            result.append((k, val))
        if len(result) >= 4:
            break
    return result


def _detect_processing_mode() -> str:
    """Detect whether the current run was triggered from GUI, CLI, or REST API.

    Walks the call stack looking for known entry-point modules.
    """
    for frame_info in inspect.stack():
        filename = frame_info.filename
        # Streamlit GUI
        if "streamlit_app" in filename or "streamlit" in filename:
            return "GUI (Streamlit)"
        # CLI
        if "bfs2/cli.py" in filename or "bfs2\\cli.py" in filename:
            return "CLI (headless)"
        # REST API
        if "bfs2/service/" in filename or "bfs2\\service\\" in filename:
            return "REST API (FastAPI)"
    return "unknown"
