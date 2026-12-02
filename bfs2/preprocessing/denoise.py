"""
Cellpose 3 Denoising Module

Provides wrapper for running CP3 denoise subprocess in external conda environment.
This module handles:
- Building command arguments for the CP3 runner script
- Executing denoising in separate CP3 environment
- Output directory management
- Error handling and logging

The actual denoise model inference is performed by the original
denoise_cp3_runner.py script to avoid dependency conflicts between CP3 and CP4.
"""

from __future__ import annotations

import logging
import os
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from bfs2.utils.channel_naming import parse_channel_index
from bfs2.utils.tiff_writer import first_incomplete_tiff, incomplete_tiff_reason

from ..utils.debug_utils import log_step, log_subprocess

if TYPE_CHECKING:
    from bfs2.utils.batch_logger import BatchProcessingLogger

logger = logging.getLogger(__name__)


def _venv_python(venv_dir: Path) -> Path | None:
    """Return the python interpreter for an environment directory, or None.

    Handles both venv layout (``Scripts/python.exe`` on Windows, ``bin/python``
    on POSIX) and conda-env layout (``python.exe`` at the env root on Windows),
    so a user can point at either kind of environment directory.
    """
    for candidate in (
        venv_dir / "Scripts" / "python.exe",  # venv (Windows)
        venv_dir / "python.exe",  # conda env (Windows)
        venv_dir / "bin" / "python",  # venv/conda (POSIX)
    ):
        if candidate.exists():
            return candidate
    return None


def _resolve_python_arg(value: str | None) -> str | None:
    """Resolve a cp3_python value that may be an interpreter file OR an env dir.

    Returns the interpreter path as a string, or None if ``value`` is empty or
    neither a python file nor a directory containing one. Accepting a directory
    lets users point ``cp3_python`` at a conda/venv env folder (e.g.
    ``...\\.conda\\envs\\cp3_3.13``) instead of the exact ``python.exe``.
    """
    if not value:
        return None
    path = Path(value)
    if path.is_file():
        return str(path)
    if path.is_dir():
        exe = _venv_python(path)
        if exe is not None:
            return str(exe)
    return None


def _find_bfs_root_candidates() -> list[Path]:
    """Return plausible BFS root directories in priority order.

    Works for both source installs (BFS/bfs2/preprocessing/*.py) and pip/wheel
    installs (BFS/.venv/Lib/site-packages/bfs2/preprocessing/*.py), plus
    handles users launching Streamlit from the BFS root directory.
    """
    candidates: list[Path] = []
    seen: set[Path] = set()

    def _add(p: Path) -> None:
        try:
            resolved = p.resolve()
        except OSError:
            return
        if resolved not in seen and resolved.is_dir():
            seen.add(resolved)
            candidates.append(resolved)

    # Prefer package-derived candidates so CP3 resolution depends on where
    # bfs2/preprocessing/denoise.py lives, not on the launch directory.
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "BFS.py").exists() or (parent / "pyproject.toml").exists():
            _add(parent)
        if parent.name.lower() in {".venv", "venv", "site-packages", "lib"}:
            _add(parent.parent)

    _add(here.parents[2])

    # Fall back to cwd last, and only when it looks like a BFS root.
    try:
        cwd = Path.cwd()
        if (cwd / "BFS.py").exists() or (cwd / "pyproject.toml").exists():
            _add(cwd)
    except OSError:
        pass

    return candidates


def resolve_cp3_python_from_params(
    params: dict[str, Any],
    cp3_python: str | None = None,
    cp3_env_name: str | None = None,
) -> tuple[str | None, str | None]:
    """Resolve a CP3 python executable and effective env name from params.

    Priority:
      1. Explicit ``cp3_python`` arg / param (must exist on disk) — an explicit
         interpreter always wins, regardless of ``cp3_env_type``.
      2. If ``cp3_env_type`` is ``conda``, return ``(None, env_name)`` so the
         caller resolves the named conda env. A venv-style ``cp3_env_path``
         (often stale from a previous install) must NOT override an explicit
         conda selection.
      3. ``cp3_env_path`` (treat as venv directory)
      4. If ``cp3_env_type`` is venv/uv, search BFS root candidates for a
         directory matching ``cp3_env_name`` (or ``.venv-cp3`` as fallback)
      5. Return ``(None, env_name)`` to signal conda fallback

    Returns
    -------
    tuple[str | None, str | None]
        (python_executable_path, resolved_env_name). Python path is None when
        no venv-style executable could be resolved.
    """
    # An explicit cp3_python wins. Accept either an interpreter file or an
    # environment directory (conda or venv) and resolve the interpreter inside
    # it — pointing at the env folder is a common, reasonable user input.
    resolved_arg = _resolve_python_arg(cp3_python)
    if resolved_arg:
        return resolved_arg, cp3_env_name

    resolved_param = _resolve_python_arg(params.get("cp3_python"))
    if resolved_param:
        return resolved_param, cp3_env_name

    env_type = str(params.get("cp3_env_type", "venv")).lower()
    env_name = params.get("cp3_env_name") or cp3_env_name or ""
    env_path = params.get("cp3_env_path") or ""

    # Conda mode: do not resolve a venv interpreter from cp3_env_path or the
    # venv search. Signal the caller to resolve the named conda env instead, so
    # selecting "conda" actually uses the conda env even when a stale
    # cp3_env_path (from a prior venv install) is still present in the config.
    if env_type == "conda":
        return None, env_name or None

    if env_path:
        env_dir = Path(env_path)
        if env_dir.is_dir():
            python_exe = _venv_python(env_dir)
            if python_exe:
                return str(python_exe), env_name or None

    if env_type in ("venv", "uv"):
        search_names: list[str] = []
        if env_name:
            search_names.append(env_name)
        if ".venv-cp3" not in search_names:
            search_names.append(".venv-cp3")

        for root in _find_bfs_root_candidates():
            for name in search_names:
                candidate_dir = root / name
                python_exe = _venv_python(candidate_dir)
                if python_exe:
                    return str(python_exe), env_name or None

    return None, env_name or None


#: Params flag set by the preprocessing orchestrator once staging/extraction has applied
#: the source window: ``tp_range`` then holds the staged files' own ``T`` numbers
#: (raw_extraction.staged_timepoint_window) and is matched literally, not counted 1..N again.
TP_RANGE_STAGED_KEY = "_tp_range_staged"


def resolve_denoise_model(params: dict[str, Any]) -> str:
    """The Cellpose 3 restoration model the runner must load (``--denoise_model``); blank means ``denoise_cyto3``.

    Raises on a name outside ``DENOISE_MODELS``: Cellpose falls back to its default for a name it does
    not know, so the run would use another model while every log line named this one.
    """
    from bfs2.types.requests import DENOISE_MODELS, as_literal

    model = str(params.get("denoise_model") or "").strip() or "denoise_cyto3"
    return as_literal(model, DENOISE_MODELS, field="denoise_model")


def parse_timepoint_range(tp_str: str | list[int] | tuple[int, ...] | None) -> tuple[int, int] | None:
    """
    Parse timepoint range string.

    Parameters
    ----------
    tp_str : str | list[int] | tuple[int, ...] | None
        Timepoint range string: "1-10" or single "5", or a contiguous
        1-based list/tuple like [1, 2, 3]

    Returns
    -------
    Optional[Tuple[int, int]]
        (start, end) 1-based inclusive range, or None if empty

    Examples
    --------
    >>> parse_timepoint_range("1-10")
    (1, 10)
    >>> parse_timepoint_range("5")
    (5, 5)
    >>> parse_timepoint_range("")
    None
    """
    if tp_str is None:
        return None

    list_values: list[int] | None = None
    if isinstance(tp_str, (list, tuple)):
        list_values = [int(v) for v in tp_str]
    else:
        tp_str = str(tp_str).strip()
        if not tp_str:
            return None
        if tp_str.startswith("[") and tp_str.endswith("]"):
            inner = tp_str[1:-1].strip()
            if not inner:
                return None
            try:
                list_values = [int(part.strip()) for part in inner.split(",") if part.strip()]
            except ValueError:
                list_values = None

    if list_values is not None:
        if not list_values:
            return None
        ordered = sorted(list_values)
        if ordered[0] < 1:
            raise ValueError(f"Timepoint range must be 1-based (start from 1, not 0). Got: {ordered[0]}")
        expected = list(range(ordered[0], ordered[-1] + 1))
        if ordered != expected:
            raise ValueError(f"Non-contiguous timepoint selections are not supported here. Got: {list_values!r}")
        return (ordered[0], ordered[-1])

    if not isinstance(tp_str, str):
        return None

    if "-" in tp_str:
        parts = tp_str.split("-")
        try:
            start = int(parts[0].strip())
            end = int(parts[1].strip())

            # Validate 1-based range
            if start < 1:
                raise ValueError(
                    f"Timepoint range must be 1-based (start from 1, not 0). Got start={start}. Use '1-{end + 1}' instead of '0-{end}'."
                )
            if end < 1:
                raise ValueError(f"Timepoint range must be 1-based. Got end={end}.")
            if end < start:
                raise ValueError(f"Invalid timepoint range: end ({end}) must be >= start ({start}).")

            return (start, end)
        except (ValueError, IndexError):
            raise
    else:
        try:
            tp = int(tp_str)

            # Validate 1-based
            if tp < 1:
                raise ValueError(f"Timepoint must be 1-based (start from 1, not 0). Got: {tp}")

            return (tp, tp)
        except ValueError:
            raise


def format_timepoint_range(timepoints: list[int] | tuple[int, ...] | None) -> str:
    """Render a typed timepoint selection as the ``tp_range`` string every stage parses.

    ``PreprocessRequest.timepoints`` is a 1-based list, while the params dict that the
    preprocessing stages read carries ``tp_range`` as ``"start-end"`` (the CSV form).
    Handing the list through unconverted is how ``bfs batch`` staged every frame of a
    windowed TIFF folder: staging could not parse ``"[97, 98, ...]"`` and fell back to
    all timepoints. Non-contiguous or 0-based selections raise rather than widen.
    """
    window = parse_timepoint_range(list(timepoints) if timepoints is not None else None)
    return f"{window[0]}-{window[1]}" if window else ""


def find_local_raw_tiffs(project_root: Path, filename_stem: str) -> Path | None:
    """
    Find local extracted Raw TIFF files if they exist.

    Parameters
    ----------
    project_root : Path
        Project root directory
    filename_stem : str
        Sanitized filename stem (from sanitize_dirname())

    Returns
    -------
    Optional[Path]
        Path to Raw/ directory if it exists and contains TIFF files, None otherwise

    Examples
    --------
    >>> find_local_raw_tiffs(Path("project"), "3500006256_19_raw_converted")
    Path("project/Raw_Denoised/3500006256_19_raw_converted/Raw")
    """
    # Check common output locations for Raw/ TIFFs
    possible_locations = [
        project_root / "Raw" / filename_stem,
        project_root / "Raw_Denoised" / filename_stem / "Raw",
        project_root / "BlackRefSubtracted_Denoised" / filename_stem / "Raw",
        project_root / "BlackRefSubtracted_AttenuationCorrected_Denoised" / filename_stem / "Raw",
    ]

    for raw_dir in possible_locations:
        if raw_dir.exists() and raw_dir.is_dir():
            # Check if directory contains TIFF files
            tiff_files = list(raw_dir.glob("*.tif")) + list(raw_dir.glob("*.tiff"))
            if tiff_files:
                logger.info(f"[OK] Found local Raw TIFFs: {raw_dir} ({len(tiff_files)} files)")
                return raw_dir

    logger.info(f"[!] No local Raw TIFFs found for {filename_stem}")
    return None


def check_denoise_output_exists(
    output_dir: Path,
    channels_spec: str,
    timepoint_range: tuple[int, int] | None = None,
    *,
    expected_channel_count: int | None = None,
) -> bool:
    """
    Check if denoised output files already exist for the specified range.

    Verifies that every (channel, timepoint) TIFF expected by ``channels_spec``
    and ``timepoint_range`` exists. When the channel spec is ``"all"`` the caller
    must pass ``expected_channel_count`` so we can enumerate the expected files
    instead of guessing; without it we fall back to the legacy "any TIFF" check
    so we don't false-skip a partial output set.

    Logs the decision (with the resolved absolute path) at INFO level so users
    can diagnose skip-if-exists failures without enabling debug logging.

    Parameters
    ----------
    output_dir : Path
        The denoise output directory
    channels_spec : str
        Channel specification (e.g., "0", "0,1", "all")
    timepoint_range : Optional[Tuple[int, int]]
        (start, end) timepoint range. If provided, checks for ALL timepoints
        in the range. If None, checks for any output.
    expected_channel_count : Optional[int]
        Required when ``channels_spec == "all"``. Total channel count from the
        source (e.g. 4 for a 4-channel ND2). When omitted with ``"all"`` the
        helper falls back to a non-strict any-TIFF check and warns.

    Returns
    -------
    bool
        True if complete denoised output found for the range, False otherwise
    """
    abs_output = output_dir if output_dir.is_absolute() else output_dir.resolve()
    if not output_dir.exists():
        logger.info(f"[denoise] Skip-if-exists NOT triggered: output dir does not exist: {abs_output}")
        return False

    # Parse channels. "all" requires expected_channel_count to enumerate; otherwise we
    # fall back to a non-strict any-TIFF check so we don't false-skip partial output.
    channels: list[int] | None
    strict = True
    if channels_spec.lower() == "all":
        if expected_channel_count and expected_channel_count > 0:
            channels = list(range(expected_channel_count))
        else:
            channels = None
            strict = False
            logger.warning(
                "[denoise] channels_spec='all' but expected_channel_count not provided; "
                "skip-if-exists will use a non-strict 'any TIFF' check."
            )
    else:
        try:
            channels = [int(c.strip()) for c in channels_spec.split(",") if c.strip()]
        except ValueError:
            channels = [0]
        if not channels:
            logger.warning(
                f"[denoise] Skip-if-exists NOT triggered: no valid channels parsed from "
                f"channels_spec={channels_spec!r} under {abs_output}"
            )
            return False

    dirs_to_check = [output_dir, output_dir / "Denoised"]

    # Non-strict path: any TIFF in either output_dir or output_dir/Denoised counts.
    # Only safe when timepoint_range is None, otherwise an unknown channel set plus a
    # ranged check would produce an empty expected-patterns list and vacuously succeed.
    if not strict:
        if timepoint_range is not None:
            logger.info(
                f"[denoise] Skip-if-exists NOT triggered: channels_spec='all' with "
                f"timepoint_range={timepoint_range} requires expected_channel_count "
                f"for a safe completeness check under {abs_output}"
            )
            return False
        dirs_with_raw = dirs_to_check + [output_dir / "Raw"]
        for check_dir in dirs_with_raw:
            if check_dir.exists():
                tif_files = list(check_dir.glob("*.tif")) + list(check_dir.glob("*.tiff"))
                if tif_files and first_incomplete_tiff(tif_files) is not None:
                    return False
                if tif_files:
                    logger.info(
                        f"[denoise] Skip-if-exists triggered (non-strict): "
                        f"{len(tif_files)} TIFF(s) under {check_dir.resolve()}"
                    )
                    return True
        logger.info(
            f"[denoise] Skip-if-exists NOT triggered: no TIFFs found under {abs_output} "
            f"(non-strict check; pass expected_channel_count for per-channel verification)"
        )
        return False

    # Strict check.
    # When timepoint_range is provided, every (channel, timepoint) TIFF must exist.
    # When timepoint_range is None, every requested channel must have at least one TIFF
    # (any timepoint), so we don't false-skip when the user's data starts at T0002 or
    # spans an unknown range.
    if timepoint_range is not None:
        timepoints = list(range(timepoint_range[0], timepoint_range[1] + 1))
        # Trailing dot so the substring check matches both ``_C0_T0001.tif`` and
        # ``_C0_T0001.ome.tif`` while still rejecting ``_C0_T00010.tif`` (different TP).
        expected_patterns = [f"_C{ch}_T{tp:04d}." for ch in (channels or []) for tp in timepoints]
        expected_label = f"{len(expected_patterns)} expected TIFF(s)"
    else:
        # Match any TP per requested channel.
        expected_patterns = [f"_C{ch}_T" for ch in (channels or [])]
        expected_label = f"{len(expected_patterns)} requested channel(s)"

    for check_dir in dirs_to_check:
        if not check_dir.exists():
            continue
        actual_files = [f.name for f in check_dir.glob("*.tif")] + [f.name for f in check_dir.glob("*.tiff")]
        if not actual_files:
            continue

        missing: list[str] = []
        for pattern in expected_patterns:
            if not any(pattern in name for name in actual_files):
                missing.append(pattern.lstrip("_").rstrip("_T") if pattern.endswith("_T") else pattern.lstrip("_"))
                if len(missing) >= 3:
                    break

        if not missing:
            matched = [check_dir / n for n in actual_files if any(p in n for p in expected_patterns)]
            if first_incomplete_tiff(matched) is not None:
                logger.info(
                    f"[denoise] Skip-if-exists NOT triggered: an existing output is incomplete under {check_dir}"
                )
                continue
            logger.info(f"[denoise] Skip-if-exists triggered: {expected_label} present under {check_dir.resolve()}")
            return True
        logger.info(
            f"[denoise] Skip-if-exists NOT triggered: missing TIFFs ({', '.join(missing)}) under {check_dir.resolve()}"
        )

    logger.info(f"[denoise] Skip-if-exists NOT triggered: no directory under {abs_output} had all {expected_label}")
    return False


_DENOISE_OUTPUT_FILENAME_RE = re.compile(r"_C(\d+)_T(\d+)\.(?:ome\.)?tiff?$", re.IGNORECASE)


def enumerate_existing_denoise_outputs(
    output_dir: Path,
    channels: list[int],
    *,
    strict: bool = False,
    verify: bool = False,
) -> set[tuple[int, int]]:
    """Return the set of ``(channel, timepoint)`` pairs already on disk.

    With ``verify`` (skip-if-exists), a pair counts only when one of its files is a
    finished stack (:func:`~bfs2.utils.tiff_writer.incomplete_tiff_reason`): a write
    that died leaves a file that exists and opens, and must be recomputed.

    An unreadable folder is logged and skipped, or with ``strict`` raises ``OSError``: a caller
    that deletes something when no output is found must not mistake a failed scan for an empty one.

    Replaces N per-(channel, timepoint) globs with one directory scan per
    candidate folder. On a slow share (e.g. SMB-mounted F:\\) this turns the
    pre-flight from O(N) network round-trips into O(1).

    Scans ``output_dir`` and ``output_dir / "Denoised"`` once each via
    ``Path.iterdir``, parses ``_C<ch>_T<tp>.tif`` (and the ``_T<tp>.ome.tif``
    variant for single-channel OME-TIFFs) from filenames, and returns the
    union restricted to ``channels``.

    Parameters
    ----------
    output_dir : Path
        Denoise output directory (typically the per-scene out-root).
    channels : list[int]
        Channels the caller is about to process. Pairs from other channels
        on disk are dropped from the returned set so the caller's
        membership test doesn't accidentally mark un-requested channels as
        "already done".
    """
    if not channels:
        return set()
    requested = set(channels)
    dirs_to_check = [output_dir, output_dir / "Denoised"]
    found: set[tuple[int, int]] = set()
    candidates: dict[tuple[int, int], list[Path]] = {}
    for check_dir in dirs_to_check:
        if not check_dir.exists():
            continue
        try:
            entries = list(check_dir.iterdir())
        except OSError as exc:
            if strict:
                raise
            logger.warning(f"[denoise] enumerate failed for {check_dir}: {exc}")
            continue
        for entry in entries:
            if not entry.is_file():
                continue
            m = _DENOISE_OUTPUT_FILENAME_RE.search(entry.name)
            if not m:
                continue
            try:
                ch = int(m.group(1))
                tp = int(m.group(2))
            except ValueError:
                continue
            if ch in requested:
                found.add((ch, tp))
                candidates.setdefault((ch, tp), []).append(entry)
    if verify:
        found = {pair for pair in found if any(incomplete_tiff_reason(p) is None for p in candidates[pair])}
        for pair in sorted(set(candidates) - found):
            logger.warning(f"[denoise] C{pair[0]} T{pair[1]}: existing output is incomplete; recomputing it")
    return found


def parse_channel_selection(channels_str: str) -> list[int | str]:
    """
    Parse channel selection string.

    Parameters
    ----------
    channels_str : str
        Channel specification: "0,1" or "all" or single "0"

    Returns
    -------
    List[int]
        List of 0-based channel indices

    Examples
    --------
    >>> parse_channel_selection("0,1,2")
    [0, 1, 2]
    >>> parse_channel_selection("0")
    [0]
    """
    if not channels_str or not str(channels_str).strip():
        return [0]

    channels_str = str(channels_str).strip().lower()

    if channels_str == "all":
        # Return "all" string - runner script will detect actual channel count
        return ["all"]

    out: list[int | str] = []
    for part in channels_str.split(","):
        s = part.strip()
        if s:
            try:
                out.append(int(s))
            except ValueError:
                pass

    return out if out else [0]


def get_scene_indices(scene_sel: str, filepath: str) -> list[int]:
    """
    Get list of scene indices from CSV value or file metadata.

    Parameters
    ----------
    scene_sel : str
        Scene selection string from CSV: "all", "0", "0,1,2", etc.
    filepath : str
        Path to raw image file for reading scene metadata

    Returns
    -------
    List[int]
        List of 0-based scene indices to process

    Examples
    --------
    >>> get_scene_indices("all", "data.zarr")  # reads from file metadata
    [0, 1, 2]
    >>> get_scene_indices("0,2", "data.zarr")
    [0, 2]
    >>> get_scene_indices("1", "data.zarr")
    [1]
    """
    # Handle empty or "all" - read scene count from file metadata
    if not scene_sel or not str(scene_sel).strip() or str(scene_sel).strip().lower() == "all":
        try:
            # extract_metadata, not BioImage: it reads ND2 through
            # RemoteND2Reader, so a file whose experiment record never finalized
            # still reports its scenes. The handler below turns a reader failure
            # into "scene 0 only", which silently drops every other scene.
            from bfs2.io.metadata_extractor import extract_metadata

            scene_count = extract_metadata(filepath).n_scenes
            logger.info(f"Detected {scene_count} scene(s) from file metadata")
            return list(range(scene_count))
        except Exception as e:
            logger.warning(f"Could not read scene metadata from {filepath}: {e}. Defaulting to scene 0.")
            return [0]

    scene_sel = str(scene_sel).strip()

    # Handle comma-separated list: "0,1,2" or "0, 2, 4"
    if "," in scene_sel:
        indices = []
        for part in scene_sel.split(","):
            s = part.strip()
            if s.isdigit():
                indices.append(int(s))
        return indices if indices else [0]

    # Handle single scene: "0" or "1"
    if scene_sel.isdigit():
        return [int(scene_sel)]

    # Fallback to scene 0
    logger.warning(f"Could not parse scene selection '{scene_sel}'. Defaulting to scene 0.")
    return [0]


def _denoise_source_folders(denoise_input_source: str) -> list[str] | None:
    """Map a denoise input source selection to the folder names to search.

    Returns the ordered list of base folder names (without crop suffix) to try,
    or ``None`` if the source is unrecognized.
    """
    source_to_folder = {
        # New specific options (param values)
        "raw": "Raw",
        "fixedoffset_corrected": "FixedOffsetCorrected",
        "br_corrected": "BROffsetCorrected",
        "fixedoffset_attenuationcorrected": "FixedOffsetCorrected_AttenuationCorrected",
        "br_attenuationcorrected": "BROffsetCorrected_AttenuationCorrected",
        "raw_attenuationcorrected": "Raw_AttenuationCorrected",
        # Legacy display labels (for backward compatibility)
        "Raw (no preprocessing)": "Raw",
        "Fixed Offset Corrected": "FixedOffsetCorrected",
        "BR Offset Corrected": "BROffsetCorrected",
        "Attenuation Corrected": "FixedOffsetCorrected_AttenuationCorrected",
        "Fixed Offset + Attenuation Corrected": "FixedOffsetCorrected_AttenuationCorrected",
        "BR Offset + Attenuation Corrected": "BROffsetCorrected_AttenuationCorrected",
        "Raw + Attenuation Corrected": "Raw_AttenuationCorrected",
    }

    if denoise_input_source in ("auto", "Auto (use preprocessing chain)"):
        # Auto mode - try folders in order of preference (most processed first)
        return [
            # Z-attenuation outputs (new naming convention)
            "FixedOffsetCorrected_AttenuationCorrected",
            "BROffsetCorrected_AttenuationCorrected",
            "Raw_AttenuationCorrected",
            # Legacy z-attenuation naming
            "AttenuationCorrected",
            # Black reference outputs
            "FixedOffsetCorrected",
            "BROffsetCorrected",
            # Raw
            "Raw",
        ]
    if denoise_input_source in source_to_folder:
        return [source_to_folder[denoise_input_source]]
    return None


def _denoise_filename_stem(raw_filepath: str) -> str:
    """Return the raw filename with its known image extension stripped.

    Strips only recognized image extensions (e.g. ``.nd2``, ``.ome.zarr``);
    inner dots (such as decimal stage coordinates ``25.23_40.6``) are preserved
    so the stem matches the scene folders written by earlier stages.
    """
    filename_stem = Path(raw_filepath).name
    for ext in [".ome.zarr", ".zarr", ".ome.tiff", ".ome.tif", ".nd2", ".czi"]:
        if filename_stem.lower().endswith(ext):
            return filename_stem[: -len(ext)]
    return filename_stem


def _denoise_crop_suffix(params: dict[str, Any]) -> str:
    """Resolve the crop suffix ('_Crop' or '') for preprocessed folder names."""
    try:
        from .crop import get_crop_suffix

        return get_crop_suffix(params)
    except ImportError:
        return "_Crop" if str(params.get("crop_enabled", "")).lower() in ("true", "1", "yes") else ""


def discover_preprocessed_scene_indices(
    raw_filepath: str, project_root: Path, denoise_input_source: str, params: dict[str, Any]
) -> list[int]:
    """Return scene indices that have an existing preprocessed input folder.

    Scans the preprocessed source directories for ``{stem}_S<n>`` folders that
    contain TIFFs so the denoise loop can reconcile against what actually exists
    on disk, rather than trusting only the raw file's scene-count metadata.
    Raw metadata can under-report the scene count, which silently truncates
    high-numbered scenes from ``range(scene_count)``; this lets the batch
    recover them. Returns a sorted list of 0-based scene indices (empty if none
    found). Scans every candidate source folder (a scene may live only in a
    lower-priority folder) and treats an unreadable folder as empty so this
    additive step never aborts the run.
    """
    folders = _denoise_source_folders(denoise_input_source)
    if not folders:
        return []

    crop_suffix = _denoise_crop_suffix(params)
    stem = _denoise_filename_stem(raw_filepath)
    scene_re = re.compile(rf"^{re.escape(stem)}_S(\d+)$")

    found: set[int] = set()
    for folder_name in folders:
        base_dir = project_root / f"{folder_name}{crop_suffix}"
        if not base_dir.is_dir():
            continue
        try:
            children = list(base_dir.iterdir())
        except OSError as exc:
            logger.warning("[denoise] Could not scan %s for scenes: %s", base_dir, exc)
            continue
        for child in children:
            if not child.is_dir():
                continue
            m = scene_re.match(child.name)
            if m and (list(child.glob("*.tif")) or list(child.glob("*.tiff"))):
                found.add(int(m.group(1)))
    return sorted(found)


def summarize_missing_scenes(scene_outcomes: list[tuple[str, int, str, str]]) -> str:
    """Build a summary of scenes that produced no denoised output.

    ``scene_outcomes`` is a list of ``(filepath, scene_idx, status, reason)``.
    Returns a multi-line warning string listing every scene whose status is not
    ``"success"``, or ``""`` when every scene succeeded.
    """
    missing = [entry for entry in scene_outcomes if entry[2] != "success"]
    if not missing:
        return ""

    lines = [f"[Batch Denoise] WARNING: {len(missing)} scene(s) produced no denoised output:"]
    for filepath, scene_idx, status, reason in missing:
        detail = f" ({reason})" if reason else ""
        lines.append(f"  - {Path(filepath).name} scene S{scene_idx}: {status}{detail}")
    return "\n".join(lines)


def resolve_denoise_input_path(
    raw_filepath: str, project_root: Path, denoise_input_source: str, scene_idx: int, params: dict[str, Any]
) -> Path | None:
    """
    Resolve the actual input path for denoising based on input source selection.

    Parameters
    ----------
    raw_filepath : str
        Original raw file path (e.g., "F:/data/file.zarr")
    project_root : Path
        Project root directory where preprocessed outputs are stored
    denoise_input_source : str
        Input source selection: "Auto (use preprocessing chain)", "Raw (no preprocessing)",
        "Fixed Offset Corrected", "Attenuation Corrected", etc.
    scene_idx : int
        Scene index (0-based)
    params : Dict[str, Any]
        Parameters dict (for crop suffix)

    Returns
    -------
    Optional[Path]
        Path to the preprocessed TIFF directory, or None if not found
    """

    # Get crop suffix from params
    crop_suffix = _denoise_crop_suffix(params)

    # Determine folder name(s) to search for this input source
    folders_to_try = _denoise_source_folders(denoise_input_source)
    if folders_to_try is None:
        logger.warning(f"Unknown denoise_input_source: {denoise_input_source}")
        return None

    # Extract filename stem from raw path (preserves inner dots / decimal coords)
    filename_stem = _denoise_filename_stem(raw_filepath)

    # Search for preprocessed directory
    for folder_name in folders_to_try:
        base_dir = project_root / f"{folder_name}{crop_suffix}"
        scene_dir = base_dir / f"{filename_stem}_S{scene_idx}"

        logger.info(f"[resolve_denoise_input] Checking: {scene_dir}")
        print(f"[resolve_denoise_input] Checking: {scene_dir}", flush=True)

        if scene_dir.exists() and scene_dir.is_dir():
            # Check for TIFF files
            tiff_files = list(scene_dir.glob("*.tif")) + list(scene_dir.glob("*.tiff"))
            if tiff_files:
                logger.info(f"[resolve_denoise_input] [OK] Found {len(tiff_files)} TIFFs in {scene_dir}")
                print(f"[resolve_denoise_input] [OK] Found {len(tiff_files)} TIFFs in {scene_dir}", flush=True)
                return scene_dir
            else:
                logger.warning(f"[resolve_denoise_input] Directory exists but no TIFFs: {scene_dir}")
                print(f"[resolve_denoise_input] [X] No TIFFs in {scene_dir}", flush=True)

    logger.error(f"[resolve_denoise_input] [X] No preprocessed input found for {filename_stem}_S{scene_idx}")
    print(f"[resolve_denoise_input] [X] NOT FOUND for {filename_stem}_S{scene_idx}", flush=True)
    return None


def _scene_output_complete(entry: dict[str, Any], channels_spec: str, channel_count: int | None) -> bool:
    """Whether every (channel, timepoint) of a scene's input has a denoised output.

    The input's own timepoints decide: the ``_T####`` files a TIFF folder holds for each channel,
    or 1..T from a file's metadata. Anything that cannot be determined counts as incomplete, so
    the scene runs rather than being skipped.
    """
    from .denoise_parallel import all_timepoints, get_available_channels_from_tiff_dir, tiff_dir_timepoints

    raw = Path(str(entry["raw_path"]))
    if channels_spec.lower() == "all":
        # A TIFF folder names its channels; channel_count in the parameters may belong to another input.
        found = sorted(get_available_channels_from_tiff_dir(raw)) if raw.is_dir() else []
        channels = found or (list(range(channel_count)) if channel_count else [])
    else:
        try:
            channels = [int(c) for c in channels_spec.split(",") if c.strip()]
        except ValueError:
            return False
    if not channels:
        return False
    if raw.is_dir():
        wanted = {(ch, tp) for ch in channels for tp in tiff_dir_timepoints(raw, ch)}
    else:
        timepoints = all_timepoints(str(raw), entry.get("scene_idx"))
        wanted = {(ch, tp) for ch in channels for tp in timepoints}
    return bool(wanted) and wanted <= enumerate_existing_denoise_outputs(
        Path(entry["output_dir"]), channels, verify=True
    )


def _resolve_all_channel_indices(raw_path: str, params: dict[str, Any]) -> list[int]:
    """Resolve concrete channel indices for a ``channels="all"`` selection.

    The constant-rescale path needs explicit per-channel indices to look up the
    per-channel rescaling parameters. Hardcoding ``[0, 1, 2, 3]`` silently
    mis-rescales datasets whose channel count differs (e.g. >4 channels are
    dropped, <4 channels read bogus params), so resolve the count from, in
    priority order: an explicit channel-count param, a scan of extracted TIFF
    filenames, or the image metadata. Falls back to ``[0, 1, 2, 3]`` only if
    none of those are available.
    """
    for key in ("channel_count", "num_channels", "n_channels"):
        raw_val = params.get(key)
        if raw_val not in (None, ""):
            try:
                count = int(raw_val)
            except (ValueError, TypeError):
                continue
            if count > 0:
                return list(range(count))

    try:
        p = Path(raw_path)
        if p.is_dir():
            found: set[int] = set()
            for tif in p.rglob("*.tif"):
                ch = parse_channel_index(tif.name)
                if ch is not None:
                    found.add(ch)
            if found:
                return sorted(found)
    except Exception as e:
        logger.debug(f"Channel scan of {raw_path!r} failed: {e}")

    try:
        from bfs2.io.metadata_extractor import extract_metadata

        meta = extract_metadata(str(raw_path))
        count = int(getattr(meta, "n_channels", 0) or 0)
        if count > 0:
            return list(range(count))
    except Exception as e:
        logger.debug(f"Metadata channel resolution for {raw_path!r} failed: {e}")

    logger.warning(
        "Could not resolve channel count for channels='all' from params, TIFF scan, "
        "or metadata; falling back to [0, 1, 2, 3]. Datasets with a different channel "
        "count may be mis-rescaled."
    )
    return [0, 1, 2, 3]


def build_denoise_command(
    raw_path: str,
    output_dir: Path,
    params: dict[str, Any],
    scene_idx: int | None = None,
    cp3_python: str | None = None,
    cp3_env_name: str | None = None,
) -> list[str] | None:
    """
    Build command for running CP3 denoise subprocess.

    Supports both Dynamic and Constant rescaling modes.

    Parameters
    ----------
    raw_path : str
        Path to raw image file (ND2, CZI, OME-TIFF, etc.)
    output_dir : Path
        Output directory for denoised images
    params : Dict[str, Any]
        Parameter dictionary with keys (Dynamic mode):
        - denoise_method: "Dynamic Rescaling" or "Constant Rescaling"
        - denoise_norm: "none", "minmax", or "percentile"
        - denoise_p_low: lower percentile (for percentile norm)
        - denoise_p_high: upper percentile (for percentile norm)

        Additional keys (both modes):
        - gpu_workers: max parallel GPU workers
        - io_workers: file I/O workers
        - denoise_channels: channel specification
        - denoise_eval_mode: "slice" or "3d"
        - denoise_save_raw: save raw image data
        - tp_range: timepoint range string

        Additional keys (Constant mode):
        - const_raw_max: raw intensity max
        - const_p99: 99th percentile
        - const_out_min: output min value
        - const_out_max: output max value
    scene_idx : Optional[int]
        0-based scene index for multi-scene files
    cp3_python : Optional[str]
        Explicit path to CP3 Python executable
    cp3_env_name : Optional[str]
        Conda environment name containing CP3

    Returns
    -------
    Optional[List[str]]
        Command as list of strings, or None if invalid configuration
    """
    # Find runner script
    runner_script = Path(__file__).parent / "denoise_cp3_runner.py"
    if not runner_script.exists():
        raise FileNotFoundError(f"CP3 runner script not found: {runner_script}")

    # Determine rescaling mode (case-insensitive check)
    denoise_method = str(params.get("denoise_method", "selfcal")).strip().lower()
    if "self" in denoise_method or "per-position" in denoise_method or "per position" in denoise_method:
        raise ValueError(
            "The self-calibrated recast (denoise_method=selfcal) runs through the parallel denoise runner; "
            "call denoise_cp3, which routes it there, instead of build_denoise_command."
        )
    is_constant_mode = "constant" in denoise_method

    # Parse common parameters
    channels_spec = str(params.get("denoise_channels", "0")).strip()
    max_workers = int(params.get("gpu_workers", 2))
    file_workers = int(params.get("io_workers", 2))
    eval_mode = str(params.get("denoise_eval_mode", "3d")).lower()
    # NOTE: denoise_save_raw is NOT used here - only for Raw Extraction
    tp_range = parse_timepoint_range(params.get("tp_range", ""))

    # DEBUG: Log parameter reading
    print("\n[DEBUG denoise.py] Reading parameters from params dict:", flush=True)
    print(f"  denoise_method from params: '{params.get('denoise_method', '')}'", flush=True)
    print(f"  is_constant_mode: {is_constant_mode}", flush=True)
    print(f"  tp_range from params: '{params.get('tp_range', '')}'", flush=True)
    print(f"  Parsed tp_range: {tp_range}", flush=True)
    print(f"  channels_spec: '{channels_spec}'", flush=True)

    denoise_model = resolve_denoise_model(params)
    logger.info("denoise_model: '%s'", denoise_model)

    # Build base arguments
    base_args = [
        "--raw",
        str(raw_path),
        "--out",
        str(output_dir),
        "--channels",
        channels_spec,
        "--max_workers",
        str(max_workers),
        "--file_workers",
        str(file_workers),
        "--eval_mode",
        eval_mode,
        "--denoise_model",
        denoise_model,
    ]

    # NOTE: --save_raw flag is NOT added here
    # denoise_save_raw parameter is only for Raw Extraction, not denoise processing
    # Denoise input is controlled by "Denoise Input Source" selection

    # Add mode-specific parameters
    if is_constant_mode:
        # Constant rescaling mode with per-channel parameters
        base_args.append("--mode")
        base_args.append("constant")

        # Parse channels to get per-channel params
        if channels_spec.lower() == "all":
            # Resolve the real channel count instead of assuming 4 channels.
            channel_indices = _resolve_all_channel_indices(raw_path, params)
        else:
            channel_indices = [int(c.strip()) for c in channels_spec.split(",") if c.strip().isdigit()]

        # Add per-channel rescaling parameters
        print(f"[DEBUG denoise.py] Building CONSTANT mode args for channels: {channel_indices}", flush=True)
        for ch in channel_indices:
            # Constant-mode recast is CSV-driven: warn loudly if any const_ch key is absent so a
            # silent default never masks an un-tuned channel (produces unstretched/inconsistent output).
            missing = [
                k
                for k in (f"const_ch{ch}_raw_max", f"const_ch{ch}_out_min", f"const_ch{ch}_out_max")
                if k not in params
            ]
            if missing:
                logger.warning(
                    f"Denoise constant recast: channel {ch} missing {missing} in the params CSV; using defaults. "
                    f"Set these (e.g. via batch-norm/optimize) for correct contrast."
                )
            ch_raw_max = int(params.get(f"const_ch{ch}_raw_max", 2000))
            ch_out_min = float(params.get(f"const_ch{ch}_out_min", 0.0))
            ch_out_max = float(params.get(f"const_ch{ch}_out_max", 65535.0))

            print(
                f"[DEBUG denoise.py] Ch{ch}: raw_max={ch_raw_max}, out_min={ch_out_min}, out_max={ch_out_max}",
                flush=True,
            )

            base_args.extend(
                [
                    f"--ch{ch}_raw_max",
                    str(ch_raw_max),
                    f"--ch{ch}_out_min",
                    str(ch_out_min),
                    f"--ch{ch}_out_max",
                    str(ch_out_max),
                ]
            )
            logger.info(f"Channel {ch} rescaling: raw_max={ch_raw_max}, out_min={ch_out_min}, out_max={ch_out_max}")
    else:
        # Dynamic rescaling mode (default)
        base_args.append("--mode")
        base_args.append("dynamic")

        norm_mode = str(params.get("denoise_norm", "percentile")).lower()
        p_low = float(params.get("denoise_p_low", 1.0))
        p_high = float(params.get("denoise_p_high", 99.0))

        base_args.extend(
            [
                "--norm",
                norm_mode,
                "--p_low",
                str(p_low),
                "--p_high",
                str(p_high),
            ]
        )

    # Add timepoint range if specified
    if tp_range:
        base_args.extend(["--tp_start", str(tp_range[0]), "--tp_end", str(tp_range[1])])

    # Add scene if specified
    if scene_idx is not None:
        base_args.extend(["--scene", str(scene_idx)])

    # Add GPU flag if disabled
    use_gpu = params.get("denoise_use_gpu", True)
    if isinstance(use_gpu, str):
        use_gpu = use_gpu.lower() in ("true", "1", "yes")
    if not use_gpu:
        base_args.append("--no-gpu")

    # Resolve CP3 python via shared helper (handles venv/uv + pip-install site-packages layout)
    resolved_python, resolved_env_name = resolve_cp3_python_from_params(
        params, cp3_python=cp3_python, cp3_env_name=cp3_env_name
    )
    # Backward compat: older saved configs may omit cp3_env_type while still
    # providing cp3_env_name. Treat an empty value as conda so those configs
    # keep resolving instead of hitting the hard-error branch below.
    cp3_env_type = str(params.get("cp3_env_type") or "").lower()
    if not cp3_env_type:
        cp3_env_type = "conda"

    if resolved_python:
        cmd = [resolved_python, str(runner_script)] + base_args
        logger.info(f"Using CP3 Python: {resolved_python}")
    elif cp3_env_type == "conda" and resolved_env_name:
        cmd = ["conda", "run", "-n", resolved_env_name, "python", str(runner_script)] + base_args
        logger.info(f"Using conda environment: {resolved_env_name}")
    else:
        # Raise instead of returning None so the detailed context (env_type,
        # env_name, env_path) reaches the caller — otherwise denoise_cp3()
        # replaces it with a generic message and users have no way to tell why
        # the CP3 environment resolution failed.
        detail = (
            f"CP3 environment not found (cp3_env_type={cp3_env_type}, "
            f"cp3_env_name={resolved_env_name or ''}, "
            f"cp3_env_path={params.get('cp3_env_path', '')}). "
            "Set cp3_python to an absolute path, or cp3_env_path to the venv directory, "
            "or cp3_env_type=conda with a valid cp3_env_name."
        )
        logger.error(detail)
        raise ValueError(detail)

    # Log the command for debugging
    logger.info(f"Denoise command: {' '.join(cmd)}")
    logger.info(f"Channel spec: {channels_spec}")

    return cmd


def run_denoise_subprocess(
    cmd: list[str],
    output_callback=None,
    debug_mode: bool = False,
    env_overrides: dict[str, str] | None = None,
) -> tuple[int, list[str]]:
    """
    Execute denoising subprocess and capture output.

    Parameters
    ----------
    cmd : List[str]
        Command as list of strings
    output_callback : callable, optional
        Callback function to receive output lines for live display
    debug_mode : bool, optional
        Enable verbose debug logging with wall-clock timestamps, by default False

    Returns
    -------
    Tuple[int, List[str]]
        (exit_code, output_lines) where output_lines is list of stdout/stderr lines
    """
    output_lines = []

    try:
        cmd_str = " ".join(cmd)
        log_step(f"Executing subprocess: {cmd[0]} (full command logged below)", debug_mode)
        if debug_mode:
            logger.info(f"[DEBUG] Full command: {cmd_str}")

        t_start = time.time()
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env={**os.environ, **(env_overrides or {})},
        )

        if proc.stdout:
            for line in proc.stdout:
                line = line.rstrip()
                output_lines.append(line)

                # Call output callback if provided (for streaming to UI)
                if output_callback:
                    output_callback(line)

        ret = proc.wait()
        duration = time.time() - t_start
        log_subprocess(cmd_str, ret, duration, debug_mode)
        return ret, output_lines

    except Exception as e:
        return 1, [f"Subprocess error: {e}"]


def _normalize_cuda_visible_devices(value):
    """Normalize the denoise_cuda_visible_devices param to an override or None.

    The registered default is "" (= unset): a blank must NOT reach
    CUDA_VISIBLE_DEVICES, which would hide every GPU — while an explicit
    device 0 (int or "0") must survive.
    """
    if value is None or str(value).strip() == "":
        return None
    return str(value).strip()


def _subprocess_cuda_visible_devices(params, gpu_device):
    """CUDA_VISIBLE_DEVICES for the denoise subprocess, or None to inherit ours.

    An explicit ``denoise_cuda_visible_devices`` wins and is taken as physical.
    Otherwise a GPU-enabled run pins to ``gpu_device``, which is in this process's
    numbering and so goes through our own CUDA_VISIBLE_DEVICES.
    """
    explicit = _normalize_cuda_visible_devices(params.get("denoise_cuda_visible_devices", None))
    if explicit is not None:
        return explicit
    use_gpu = params.get("denoise_use_gpu", True)
    if isinstance(use_gpu, str):
        use_gpu = use_gpu.lower() in ("true", "1", "yes")
    if gpu_device is None or not use_gpu:
        return None
    from bfs2.utils.gpu_scheduler import cuda_visible_devices_for

    return cuda_visible_devices_for(gpu_device, os.environ.get("CUDA_VISIBLE_DEVICES"))


def denoise_cp3(
    raw_path: str,
    output_dir: Path,
    params: dict[str, Any],
    scene_idx: int | None = None,
    cp3_python: str | None = None,
    cp3_env_name: str = "bfs2-cp3",
    output_callback=None,
    use_parallel: bool = True,
    debug_mode: bool = False,
    gpu_device: int | None = None,
) -> tuple[int, Path]:
    """
    Run CP3 denoising on raw image.

    This function orchestrates the denoising workflow:
    1. Validates input and environment
    2. Builds denoising command
    3. Executes subprocess
    4. Returns exit code and output directory

    Parameters
    ----------
    raw_path : str
        Path to raw image file
    output_dir : Path
        Output directory (e.g., Raw_Denoised/, BlackRefSubtracted_Denoised/)
    params : Dict[str, Any]
        Denoising parameters
    scene_idx : Optional[int]
        0-based scene index
    cp3_python : Optional[str]
        Explicit CP3 Python path
    cp3_env_name : str
        Conda environment name (default: "cellpose3")
    output_callback : callable, optional
        Callback for live output display
    use_parallel : bool, optional
        Use parallel processing for (channel, timepoint) combinations (default: True)
    debug_mode : bool, optional
        Enable verbose debug logging with wall-clock timestamps, by default False

    Returns
    -------
    Tuple[int, Path]
        (exit_code, denoise_output_dir)

    Raises
    ------
    FileNotFoundError
        If runner script not found
    ValueError
        If invalid parameters
    """
    if not output_dir.is_absolute():
        raise ValueError(
            f"denoise_cp3 received relative output_dir={output_dir!r}. "
            f"Callers must pass an absolute path (resolve against project_root before dispatch)."
        )

    # EARLY EXIT: Check skip-if-exists before any I/O, logging, or metadata reads.
    # Uses only CSV-provided channel_count (no BioImage read). If CSV doesn't provide it
    # and channels_spec is "all", falls through to the full flow where BioImage metadata
    # can be read for a strict check.
    # Coerce to str so non-string params (e.g. bool True from the typed pipeline)
    # don't crash the .lower() calls below.
    channels_spec = str(params.get("denoise_channels", "0")).strip()
    skip_if_exists = str(params.get("denoise_skip_if_exists", "False")).strip().lower() in ("true", "1", "yes")
    tp_range = parse_timepoint_range(params.get("tp_range", ""))
    expected_channel_count: int | None = None
    try:
        cc = int(params.get("channel_count", 0) or 0)
        if cc > 0:
            expected_channel_count = cc
    except (TypeError, ValueError):
        expected_channel_count = None

    # Determine if we have multiple tasks (multiple channels OR multiple timepoints)
    has_multiple_channels = "," in channels_spec or channels_spec.lower() == "all"
    has_multiple_timepoints = tp_range is not None and tp_range[0] != tp_range[1]

    # Self-calibrated recast exists only in the parallel runner: the sequential command below
    # knows dynamic and constant, and would silently run a selfcal request as dynamic.
    denoise_mode = str(params.get("denoise_method", "selfcal")).strip().lower()
    is_selfcal = "self" in denoise_mode or "per-position" in denoise_mode or "per position" in denoise_mode
    # Use parallel processing if enabled and we have multiple (channel, timepoint) combinations
    # Dynamic mode on a baseline needs the threaded runner's ordered per-scene drift (parallel path).
    on_baseline = str(params.get("denoise_dynamic_baseline", "none") or "none").strip().lower() not in ("", "none")
    routes_parallel = is_selfcal or on_baseline or (use_parallel and (has_multiple_channels or has_multiple_timepoints))
    # With no tp_range the check below cannot know the input's timepoints and passes on one output
    # per channel. The parallel runner discovers them and skips each existing (channel, timepoint)
    # on its own, so leave skip-if-exists to it.
    if skip_if_exists and tp_range is None and routes_parallel:
        skip_if_exists = False
        logger.info("[denoise] No tp_range: skip-if-exists is checked per timepoint by the parallel runner")

    if skip_if_exists and (expected_channel_count is not None or channels_spec.lower() != "all"):
        if check_denoise_output_exists(
            output_dir, channels_spec, tp_range, expected_channel_count=expected_channel_count
        ):
            logger.info("Denoised output already exists and skip_if_exists is enabled - skipping denoising")
            if output_callback:
                output_callback("[Denoise] Output already exists - skipping (skip_if_exists enabled)")
            return 0, output_dir

    log_step("Starting CP3 denoising", debug_mode)
    # Ensure output directory exists
    output_dir.mkdir(parents=True, exist_ok=True)

    # Validate input file (handle both local paths and S3/HTTP URLs)
    is_url = str(raw_path).lower().startswith(("http://", "https://", "s3://"))

    if is_url:
        # S3/URL input - keep as string, skip existence check (bioio will handle it)
        raw_file_str = str(raw_path)
        logger.info(f"Processing remote file: {raw_file_str}")
    else:
        # Local file - validate existence
        raw_file = Path(raw_path)
        if not raw_file.exists():
            raise FileNotFoundError(f"Raw image file not found: {raw_path}")
        raw_file_str = str(raw_file)
        logger.info(f"Processing local file: {raw_file_str}")

    max_workers = int(params.get("gpu_workers", 2))

    # Second-chance skip check for channels_spec="all" when CSV channel_count wasn't set:
    # read it from file metadata so the strict per-channel check can fire.
    # extract_metadata, not BioImage: an ND2 must go through RemoteND2Reader, or
    # a file whose experiment record never finalized raises here, leaves the
    # count unresolved, and the skip check silently never fires.
    if skip_if_exists and expected_channel_count is None and channels_spec.lower() == "all" and not is_url:
        try:
            from bfs2.io.metadata_extractor import extract_metadata

            n_channels = extract_metadata(raw_file_str).n_channels
            if n_channels > 0:
                expected_channel_count = int(n_channels)
        except Exception as e:
            logger.warning(f"[denoise] Could not resolve channel count from {raw_file_str} for skip-if-exists: {e}")
        if expected_channel_count is not None and check_denoise_output_exists(
            output_dir, channels_spec, tp_range, expected_channel_count=expected_channel_count
        ):
            logger.info("Denoised output already exists and skip_if_exists is enabled - skipping denoising")
            if output_callback:
                output_callback("[Denoise] Output already exists - skipping (skip_if_exists enabled)")
            return 0, output_dir

    if routes_parallel:
        logger.info(f"Using parallel denoising with {max_workers} workers")
        logger.info(f"  Multiple channels: {has_multiple_channels}, Multiple timepoints: {has_multiple_timepoints}")
        if output_callback:
            output_callback("[Denoise] Using single subprocess with multi-GPU support")

        from .denoise_parallel import denoise_cp3_parallel

        # Resolve GPU devices for multi-model inference within single subprocess.
        # When gpu_device is explicitly assigned (multi-scene scheduling), restrict
        # to that single device so each scene uses one GPU without contention.
        # When gpu_device is None (timelapse / single scene), use all available
        # GPUs for multi-timepoint parallelism.
        denoise_gpu_devices = None
        use_gpu = params.get("denoise_use_gpu", True)
        if isinstance(use_gpu, str):
            use_gpu = use_gpu.lower() in ("true", "1", "yes")
        if use_gpu:
            if gpu_device is not None:
                # Orchestrator assigned a specific GPU — use only that device
                denoise_gpu_devices = [int(gpu_device)]
                logger.info(f"[Denoise] Using assigned GPU device: {denoise_gpu_devices}")
            else:
                # No assignment — use all GPUs (timelapse multi-timepoint mode)
                from bfs2.utils.gpu_scheduler import resolve_gpu_devices

                denoise_gpu_devices = resolve_gpu_devices(
                    params.get("gpu_devices", params.get("gpu_device", "0")),
                    fallback=0,
                    use_gpu=True,
                )
                if denoise_gpu_devices:
                    logger.info(f"[Denoise] GPU devices for multi-model inference: {denoise_gpu_devices}")

        return denoise_cp3_parallel(
            raw_path=raw_file_str,
            output_dir=str(output_dir),
            params=params,
            scene_idx=scene_idx,
            cp3_python=cp3_python,
            cp3_env_name=cp3_env_name,
            max_workers=max_workers,
            output_callback=output_callback,
            gpu_devices=denoise_gpu_devices,
        )

    # Fall back to sequential processing (single channel or single timepoint)
    logger.info(f"Using sequential denoising for channels: {channels_spec}")

    # Build command
    cmd = build_denoise_command(
        raw_path=raw_file_str,
        output_dir=output_dir,
        params=params,
        scene_idx=scene_idx,
        cp3_python=cp3_python,
        cp3_env_name=cp3_env_name,
    )

    if not cmd:
        # build_denoise_command raises ValueError with a detailed message when
        # CP3 resolution fails; this fallback only fires for other None returns
        # (e.g. missing runner script after the FileNotFoundError is caught
        # elsewhere). Keep the generic text short but non-fatal-sounding.
        raise ValueError("Could not build denoising command — check CP3 environment configuration.")

    # Log command for debugging
    logger.info(f"Running denoise with channels: {channels_spec}")
    logger.info(f"Command: {' '.join(cmd)}")

    log_step("Building denoise command complete", debug_mode)

    # Execute subprocess
    log_step("Executing denoise subprocess", debug_mode)
    env_overrides: dict[str, str] = {}
    effective_device = _subprocess_cuda_visible_devices(params, gpu_device)
    if effective_device is not None:
        env_overrides["CUDA_VISIBLE_DEVICES"] = effective_device

    exit_code, output_lines = run_denoise_subprocess(
        cmd,
        output_callback=output_callback,
        debug_mode=debug_mode,
        env_overrides=env_overrides,
    )

    if exit_code == 0:
        log_step("Denoising completed successfully", debug_mode)
    else:
        logger.error(f"Denoising failed with exit code {exit_code}")

    # Return the output directory (e.g., Raw_Denoised/, BlackRefSubtracted_Denoised/)
    return exit_code, output_dir


def denoise_batch_from_csv(
    dataset_paths: pd.DataFrame,
    output_base_dir: Path,
    params: dict[str, Any],
    scene_sel: str = "",
    cp3_python: str | None = None,
    cp3_env_name: str = "bfs2-cp3",
    progress_callback=None,
    output_callback=None,
) -> BatchProcessingLogger:
    """
    Run batch denoising on multiple files from a CSV dataset.

    This function processes multiple raw image files sequentially, creating
    a separate output subdirectory for each source file. Errors in individual
    files do not stop the batch process.

    Parameters
    ----------
    dataset_paths : pd.DataFrame
        DataFrame with 'path' and 'valid' columns (from parse_csv_file_paths)
    output_base_dir : Path
        Base output directory (e.g., project/Raw_Denoised/)
        Each file will create a subdirectory: output_base_dir/filename/
    params : Dict[str, Any]
        Denoising parameters (same format as denoise_cp3)
    scene_sel : str, optional
        Scene selection string (applies to all files)
    cp3_python : Optional[str]
        Explicit CP3 Python path
    cp3_env_name : str
        Conda environment name (default: "cellpose3")
    progress_callback : callable, optional
        Callback for progress updates: callback(current, total, filename)
    output_callback : callable, optional
        Callback for log messages: callback(message)

    Returns
    -------
    BatchProcessingLogger
        Logger object with processing records and summary

    Examples
    --------
    >>> from bfs2.utils import BatchProcessingLogger
    >>> logger = denoise_batch_from_csv(
    ...     dataset_paths=df,
    ...     output_base_dir=Path("project/Raw_Denoised"),
    ...     params=denoise_params,
    ...     scene_sel="all",
    ... )
    >>> print(logger.get_summary())
    """
    # Import helper for generating output directory names
    # (assumes BFS.py helper is available via import)
    import re

    from bfs2.utils import BatchProcessingLogger

    def sanitize_dirname(filepath: str) -> str:
        """Local copy of sanitize_output_dirname helper."""
        path_obj = Path(filepath)
        filename = path_obj.name
        while "." in filename:
            filename, _ = filename.rsplit(".", 1)
        return re.sub(r'[<>:"/\\|?*]', "_", filename)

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
        output_callback(f"[Batch Denoise] Starting batch processing of {total_files} files")

    # Get batch worker count from params (default: 1 for sequential processing)
    batch_workers = int(params.get("gpu_workers", 1))

    if output_callback:
        output_callback(f"[Batch Denoise] Using {batch_workers} parallel workers")

    # Helper function to process a single file
    def _process_single_file(idx: int, row) -> tuple[int, str, bool, str, str | None, list[tuple[int, str, str]]]:
        """
        Process a single file.

        Returns ``(idx, filepath, success, message, output_dir, scene_outcomes)``
        where ``scene_outcomes`` is a list of ``(scene_idx, status, reason)`` for
        every scene attempted (status is ``"success"``, ``"missing_input"`` or
        ``"failed"``).
        """
        filepath = row.path
        scene_outcomes: list[tuple[int, str, str]] = []

        # Create per-file params by copying global params
        file_params = params.copy()

        # Override with per-file settings if present (from CSV columns)
        # tp_start and tp_end
        if hasattr(row, "tp_start") and row.tp_start and str(row.tp_start).strip():
            tp_start_str = str(row.tp_start).strip()
            # If we have both tp_start and tp_end in CSV, update tp_range
            if hasattr(row, "tp_end") and row.tp_end and str(row.tp_end).strip():
                tp_end_str = str(row.tp_end).strip()
                file_params["tp_range"] = f"{tp_start_str}-{tp_end_str}"
                if output_callback:
                    output_callback(f"  Per-file timepoint range: {file_params['tp_range']}")

        # Denoise channels - use denoise_channels column from CSV if present
        # This is separate from general 'channels' column used by other preprocessing steps
        if hasattr(row, "denoise_channels") and row.denoise_channels and str(row.denoise_channels).strip():
            # Per-file denoise_channels from CSV takes priority
            file_params["denoise_channels"] = str(row.denoise_channels).strip()
            if output_callback:
                output_callback(f"  Per-file denoise_channels: {file_params['denoise_channels']}")
        # Note: Do NOT use general 'channels' column - that's for other preprocessing steps
        # If no per-file denoise_channels, the global 'denoise_channels' from params is used

        # Per-position const_ch recast: if this row carries per-row filelist
        # const_ch{ch}_* columns, resolve them into file_params (precedence
        # per-row filelist -> params-csv -> default). No row columns => no-op,
        # so plate / GUI-constant mode is byte-identical.
        from .denoise_contrast import extract_row_const_ch, resolve_const_ch_params

        row_const_ch = extract_row_const_ch(row)
        if row_const_ch:
            scene_label = str(getattr(row, "scene_index", "") or "").strip()
            file_params = resolve_const_ch_params(file_params, row_const_ch, scene_label=scene_label)

        # Get per-file scene selection from 'scenes' column
        file_scene_sel = None
        if hasattr(row, "scenes") and row.scenes:
            file_scene_sel = str(row.scenes)
        else:
            file_scene_sel = scene_sel  # Fallback to global scene_sel

        # Get scene indices from CSV or file metadata
        scene_indices = get_scene_indices(file_scene_sel, filepath)

        # Get denoise input source from params
        denoise_input_source = file_params.get("denoise_input_source", "Auto (use preprocessing chain)")

        # Reconcile an "all" selection against the scenes that actually exist on
        # disk. Raw metadata can under-report the scene count, which silently
        # truncates high-numbered scenes from range(scene_count); merging in the
        # discovered folders recovers them (only ever adds scenes, never removes).
        is_all_scenes = not file_scene_sel or str(file_scene_sel).strip().lower() == "all"
        if is_all_scenes:
            discovered = discover_preprocessed_scene_indices(
                filepath, output_base_dir.parent, denoise_input_source, file_params
            )
            merged = sorted(set(scene_indices) | set(discovered))
            if merged != sorted(scene_indices):
                extra = sorted(set(merged) - set(scene_indices))
                logger.warning(
                    "Scene reconciliation for %s: metadata reported %s but found preprocessed "
                    "input for %s on disk; adding %s",
                    Path(filepath).name,
                    sorted(scene_indices),
                    discovered,
                    extra,
                )
                if output_callback:
                    output_callback(
                        f"  [reconcile] Metadata reported scenes {sorted(scene_indices)}; "
                        f"found input for {discovered} on disk -> adding {extra}"
                    )
                scene_indices = merged

        if progress_callback:
            progress_callback(idx, total_files, filepath)

        if output_callback:
            output_callback(f"\n[{idx}/{total_files}] Processing: {Path(filepath).name}")
            output_callback(
                f"  Scene selection: {file_scene_sel or 'all'} -> {len(scene_indices)} scene(s): {scene_indices}"
            )

        try:
            # Track results across all scenes for this file
            all_success = True
            last_output_dir = None
            failed_scenes = []

            if output_callback:
                output_callback(f"  Denoise input source: {denoise_input_source}")

            # Process each scene
            for scene_idx in scene_indices:
                # Resolve the actual input path based on input source selection
                # This finds the preprocessed TIFF directory instead of using raw file
                input_path = resolve_denoise_input_path(
                    raw_filepath=filepath,
                    project_root=output_base_dir.parent,  # Go up from output dir to project root
                    denoise_input_source=denoise_input_source,
                    scene_idx=scene_idx,
                    params=file_params,
                )

                if input_path is None:
                    # Could not find preprocessed input - fail for this scene
                    if output_callback:
                        output_callback(
                            f"  [X] Scene {scene_idx} FAILED: Could not find preprocessed input for '{denoise_input_source}'"
                        )
                        output_callback(
                            f"    Expected: {output_base_dir.parent}/FixedOffsetCorrected*/{sanitize_dirname(filepath)}_S{scene_idx}/"
                        )
                    all_success = False
                    failed_scenes.append(scene_idx)
                    scene_outcomes.append((scene_idx, "missing_input", "no preprocessed input found"))
                    continue

                if output_callback:
                    output_callback(f"  Using input: {input_path}")

                # Create filename-specific output directory with scene suffix
                # e.g., FixedOffsetCorrected_Denoised_Crop/data_S0/
                file_dirname = sanitize_dirname(filepath)
                file_dirname_with_scene = f"{file_dirname}_S{scene_idx}"
                file_output_dir = output_base_dir / file_dirname_with_scene
                file_output_dir.mkdir(parents=True, exist_ok=True)

                if output_callback:
                    output_callback(f"  Output: {file_output_dir}")

                # Run denoising for this scene with per-file parameters
                # Use resolved input_path instead of original filepath
                exit_code, denoised_dir = denoise_cp3(
                    raw_path=str(input_path),  # Use preprocessed TIFF directory
                    output_dir=file_output_dir,
                    params=file_params,
                    scene_idx=scene_idx,  # Pass explicit scene index
                    cp3_python=cp3_python,
                    cp3_env_name=cp3_env_name,
                    output_callback=output_callback,
                )

                if exit_code == 0:
                    if output_callback:
                        output_callback(f"  [OK] Scene {scene_idx} success")
                    last_output_dir = str(denoised_dir)
                    scene_outcomes.append((scene_idx, "success", ""))
                else:
                    all_success = False
                    failed_scenes.append(scene_idx)
                    scene_outcomes.append((scene_idx, "failed", f"exit code {exit_code}"))
                    if output_callback:
                        output_callback(f"  [X] Scene {scene_idx} failed (exit code {exit_code})")

            # Return overall result for this file
            if all_success:
                if output_callback:
                    output_callback(f"  [OK] All {len(scene_indices)} scene(s) completed successfully: {filepath}")
                return (idx, filepath, True, "success", last_output_dir, scene_outcomes)
            else:
                msg = f"Failed scenes: {failed_scenes}"
                if output_callback:
                    output_callback(f"  [X] {msg}: {filepath}")
                return (idx, filepath, False, msg, last_output_dir, scene_outcomes)

        except Exception as e:
            if output_callback:
                output_callback(f"  [X] Error: {e}")
            return (idx, filepath, False, str(e), None, scene_outcomes)

    # Track per-scene outcomes across all files for an end-of-run reconciliation
    all_scene_outcomes: list[tuple[str, int, str, str]] = []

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
                idx, filepath, success, message, output_dir, scene_outcomes = future.result()
                all_scene_outcomes.extend((filepath, s, st, r) for s, st, r in scene_outcomes)

                if success:
                    logger_obj.add_record(filepath=filepath, status="success", step="denoise", output_dir=output_dir)
                else:
                    logger_obj.add_record(filepath=filepath, status="failed", step="denoise", error_message=message)
    else:
        # Sequential processing (original behavior when batch_workers=1)
        for idx, row in enumerate(valid_paths.itertuples(), start=1):
            idx, filepath, success, message, output_dir, scene_outcomes = _process_single_file(idx, row)
            all_scene_outcomes.extend((filepath, s, st, r) for s, st, r in scene_outcomes)

            if success:
                logger_obj.add_record(filepath=filepath, status="success", step="denoise", output_dir=output_dir)
            else:
                logger_obj.add_record(filepath=filepath, status="failed", step="denoise", error_message=message)

    # Save batch processing log
    logger_obj.save_to_csv()

    # Loudly surface any scene that produced no denoised output so partial
    # results don't slip through unnoticed.
    missing_summary = summarize_missing_scenes(all_scene_outcomes)
    if missing_summary:
        logger.warning(missing_summary)
        if output_callback:
            output_callback(f"\n{missing_summary}")

    if output_callback:
        output_callback(f"\n{logger_obj.get_summary()}")

    return logger_obj


def denoise_cp3_batched(
    scene_entries: list[dict],
    params: dict[str, Any],
    cp3_python: str | None = None,
    cp3_env_name: str = "bfs2-cp3",
    gpu_device: int | str | None = None,
) -> list[tuple[int, Path]]:
    """Denoise multiple scenes in a single subprocess (one model load).

    Parameters
    ----------
    scene_entries : list[dict]
        Each dict has keys: ``raw_path``, ``output_dir``, ``scene_idx``.
    params : dict
        Denoising parameters (same as ``denoise_cp3``).
    gpu_device : int or str or None
        Assigned GPU device.  If None, uses all GPUs.

    Returns
    -------
    list[tuple[int, Path]]
        Per-scene ``(exit_code, output_dir)`` results.
    """
    from .denoise_parallel import denoise_cp3_parallel

    if not scene_entries:
        return []

    # Filter out scenes that already exist (skip_if_exists). Use the strict
    # per-(channel, timepoint) completeness check rather than "any *.tif exists",
    # which would false-skip a scene whose previous run produced only a partial
    # set of output TIFFs.
    skip = str(params.get("denoise_skip_if_exists", "False")).lower() in ("true", "1", "yes")
    channels_spec = str(params.get("denoise_channels", "0")).strip()
    tp_range = parse_timepoint_range(params.get("tp_range", ""))
    base_channel_count: int | None = None
    try:
        cc = int(params.get("channel_count", 0) or 0)
        if cc > 0:
            base_channel_count = cc
    except (TypeError, ValueError):
        base_channel_count = None

    remaining = []
    results: list[tuple[int, Path]] = []
    for entry in scene_entries:
        out_dir = Path(entry["output_dir"])
        expected_channel_count = base_channel_count
        if skip and expected_channel_count is None and channels_spec.lower() == "all":
            try:
                expected_channel_count = len(_resolve_all_channel_indices(entry["raw_path"], params))
            except Exception:
                expected_channel_count = None
        if tp_range is None:
            # check_denoise_output_exists cannot know the input's timepoints without a range and
            # passes on one output per channel, so a partial scene would be skipped as complete.
            complete = skip and _scene_output_complete(entry, channels_spec, expected_channel_count)
        else:
            complete = skip and check_denoise_output_exists(
                out_dir, channels_spec, tp_range, expected_channel_count=expected_channel_count
            )
        if complete:
            logger.info(f"[Denoise batch] Skipping {out_dir.name} (complete output exists)")
            results.append((0, out_dir))
        else:
            remaining.append(entry)

    if not remaining:
        logger.info("[Denoise batch] All scenes already denoised — nothing to do")
        return results

    # Resolve each scene's const_ch{ch}_* recast per (file, scene) row precedence
    # (per-row filelist const_ch -> params-csv -> default), held CONSTANT across
    # that position's timepoints. Scenes whose resolved recast is identical (all
    # of plate / GUI-constant mode) still share ONE subprocess below; per-position
    # scenes whose recast differs cannot (a manifest applies one channel_params to
    # every scene), so each is dispatched as its own single-scene subprocess.
    from .denoise_contrast import const_ch_signature, resolve_const_ch_params

    resolved_entries: list[tuple[dict, dict]] = []
    for entry in remaining:
        scene_label = Path(entry["output_dir"]).name
        scene_params = resolve_const_ch_params(params, entry.get("const_ch_row"), scene_label=scene_label)
        resolved_entries.append((entry, scene_params))

    if len({const_ch_signature(sp) for _, sp in resolved_entries}) > 1:
        for entry, scene_params in resolved_entries:  # pragma: no cover - GPU denoise path
            exit_code, out = denoise_cp3(
                raw_path=entry["raw_path"],
                output_dir=Path(entry["output_dir"]),
                params=scene_params,
                scene_idx=entry.get("scene_idx"),
                cp3_python=cp3_python,
                cp3_env_name=cp3_env_name,
                gpu_device=int(gpu_device) if gpu_device is not None else None,
            )
            results.append((exit_code, Path(out)))
        return results

    # Uniform recast across scenes: share the resolved params (equal in content to
    # the input in plate mode) and keep the single-subprocess batching below.
    params = resolved_entries[0][1]

    # Single scene: delegate to existing denoise_cp3 (no batching overhead)
    if len(remaining) == 1:
        entry = remaining[0]
        exit_code, out = denoise_cp3(
            raw_path=entry["raw_path"],
            output_dir=Path(entry["output_dir"]),
            params=params,
            scene_idx=entry.get("scene_idx"),
            cp3_python=cp3_python,
            cp3_env_name=cp3_env_name,
            gpu_device=int(gpu_device) if gpu_device is not None else None,
        )
        results.append((exit_code, Path(out)))
        return results

    # Multiple scenes: batch into single subprocess via manifest
    logger.info(f"[Denoise batch] Processing {len(remaining)} scenes in one subprocess (gpu_device={gpu_device})")

    # Resolve GPU devices
    denoise_gpu_devices = None
    use_gpu = params.get("denoise_use_gpu", True)
    if isinstance(use_gpu, str):
        use_gpu = use_gpu.lower() in ("true", "1", "yes")
    if use_gpu:
        if gpu_device is not None:
            denoise_gpu_devices = [int(gpu_device)]
        else:
            from bfs2.utils.gpu_scheduler import resolve_gpu_devices

            denoise_gpu_devices = resolve_gpu_devices(
                params.get("gpu_devices", params.get("gpu_device", "0")),
                fallback=0,
                use_gpu=True,
            )

    # Build manifest for the subprocess
    manifest = [
        {
            "raw": str(e["raw_path"]),
            "out": str(e["output_dir"]),
            "scene_idx": e.get("scene_idx"),
        }
        for e in remaining
    ]

    exit_code, out_path = denoise_cp3_parallel(
        raw_path=str(remaining[0]["raw_path"]),
        output_dir=str(remaining[0]["output_dir"]),
        params=params,
        scene_idx=remaining[0].get("scene_idx"),
        cp3_python=cp3_python,
        cp3_env_name=cp3_env_name,
        gpu_devices=denoise_gpu_devices,
        scene_manifest=manifest,
    )

    # Return per-scene results
    for entry in remaining:
        out_dir = Path(entry["output_dir"])
        results.append((exit_code, out_dir))

    return results
