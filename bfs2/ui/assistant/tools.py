"""The tools Claude calls to set up and run a BFS2 project.

Claude translates and explains; it does not measure. Every figure it may quote
comes from here: file metadata, the parameter registry, a tuning sweep's scores,
the tracking auto-tuner's estimates or a stage's outputs. Parameter changes are
recorded as proposals the user approves on Home (see ``session.py``); runs go
through ``bfs batch`` in a subprocess registered as a background job, so they
outlive the Claude request and the browser tab and show in the sidebar.

Nothing here calls Streamlit: the tools run on the MCP server's worker threads.
"""

from __future__ import annotations

import functools
import logging
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, Field

from bfs2.config._default_params import DEFAULT_PARAMS
from bfs2.config.stages import PIPELINE_STAGES
from bfs2.recipes import (
    RECIPE_PARAM,
    RUN_ID_ENV,
    MemoryStore,
    current_env,
    describe_fingerprint,
    env_changes,
    env_warning,
    fingerprint_from_metadata,
    measure_qc,
    params_digest,
    qc_failures,
    recipe_differences,
)
from bfs2.ui.streamlit_app.background_jobs import JobAlreadyRunning, JobState, get_job, jobs_for_project, start_job

from .notes import Scope as NoteScope
from .notes import add_note, remove_note
from .session import AssistantSession

logger = logging.getLogger(__name__)

Stage = Literal["preprocess", "segment", "features", "classify", "track", "plugins", "postprocess"]
Page = Literal[
    "home",
    "load_data",
    "preprocessing",
    "segmentation",
    "features",
    "classification",
    "tracking",
    "plugins",
    "postprocessing",
    "visualization",
    "pipeline",
]
JobKind = Literal["run", "tune", "preprocess", "autotune"]
Button = Literal["load_preview", "calculate_crop", "calculate_crop_all_scenes", "crop_this_file", "crop_all_files"]

#: Buttons Claude may press: name -> (page, widget key). Each key's ``st.button`` also reads
#: ``pressed_by_assistant`` (``assistant_panel``); a test keeps the two in step.
BUTTONS: dict[str, tuple[str, str]] = {
    "load_preview": ("load_data", "load_preview_btn"),
    "calculate_crop": ("load_data", "calc_crop_btn"),
    "calculate_crop_all_scenes": ("load_data", "calc_crop_all_btn"),
    "crop_this_file": ("load_data", "csv_calc_crop_btn"),
    "crop_all_files": ("load_data", "csv_crop_all_btn"),
}

#: How long bfs_press_button waits for a BFS tab to draw the button (the tab polls every 2 s).
PRESS_WAIT_SECONDS = 30.0

#: Background-job stage keys for work Claude starts (listed in stage_jobs.JOB_PAGES).
JOB_STAGES: dict[str, str] = {
    "run": "assistant_run",
    "tune": "assistant_tune",
    "preprocess": "assistant_preprocess",
    "autotune": "assistant_autotune",
}

#: Registry ``Stage`` column -> the GUI page that owns those widgets.
PARAM_STAGE_PAGES: dict[str, str] = {
    "io": "load_data",
    "load_data": "load_data",
    "metadata": "load_data",
    "preprocessing": "preprocessing",
    "denoise": "preprocessing",
    "segment": "segmentation",
    "features": "features",
    "classification": "classification",
    "track": "tracking",
    "plugins": "plugins",
    "postprocess": "postprocessing",
    "visualization": "visualization",
    "pipeline": "pipeline",
}

#: Longest a tool call may block waiting for a job; the CLI's MCP timeout is set above it.
MAX_WAIT_SECONDS = 1200

_REGISTRY: dict[str, dict[str, str]] = {row["Parameter"]: row for row in DEFAULT_PARAMS}
_INT_RE = re.compile(r"-?\d+")
_FLOAT_RE = re.compile(r"-?(?:\d+\.\d*|\d*\.\d+)(?:[eE]-?\d+)?")
_URL_SCHEME = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")
_TRUE = {"true", "1", "yes", "on"}
_FALSE = {"false", "0", "no", "off"}


class ParamChange(BaseModel):
    """One parameter change Claude proposes to the user."""

    name: str = Field(description="Exact parameter name from bfs_list_params")
    value: str | int | float | bool = Field(description="New value")
    reason: str = Field(description="One plain sentence for the user: why this value")
    evidence: str = Field(
        description=(
            "Where the value comes from: the tool and field that returned it (e.g. 'bfs_inspect_data: "
            "voxel_size_z_um'), the user's own words, or 'starting point, verify with a trial run'"
        )
    )


def param_kind(default: str) -> str:
    """The type a registry default implies: bool, int, float or str (empty defaults are free text)."""
    if default.lower() in ("true", "false"):
        return "bool"
    if _INT_RE.fullmatch(default):
        return "int"
    if _FLOAT_RE.fullmatch(default):
        return "float"
    return "str"


def listed_options(description: str, default: str) -> list[str]:
    """The choices a description enumerates after its colon (``a | b`` or ``a, b``), if the default is one of them.

    The registry has no enum column; "Nuclei segmentation method: 2d_stitched, 3d_flows" is the
    notation. Requiring the default among the tokens keeps prose lists from reading as choices.
    """
    if ":" not in description:
        return []
    head = re.split(r"\s[(\[]", description.split(":", 1)[1], maxsplit=1)[0]
    tokens = [t.strip() for t in re.split(r"[|,]", head)]
    if len(tokens) < 2 or not all(re.fullmatch(r"[A-Za-z0-9_.+-]+", t) for t in tokens):
        return []
    return tokens if default in tokens else []


#: Suffixes of settings with an empty default that are still numbers (calibration, channel indices).
_POSITIVE_SUFFIXES = ("_um", "_ratio")
_INDEX_SUFFIXES = ("_channel_index", "_count")


def _numbers(text: str) -> list[float] | None:
    """Every comma-separated token as a number (some numeric settings take lists, e.g. '3,5'), or None."""
    try:
        return [float(token) for token in text.split(",")]
    except ValueError:
        return None


def coerce_param_value(name: str, value: str | int | float | bool) -> tuple[str, str | None]:
    """Validate ``value`` for ``name`` against the registry; return its CSV string and an optional note.

    Types are inferred from the registry default, which is only a hint: a setting whose
    default is "0" may be read as a float. So a non-integral value for a whole-number
    default is accepted with a note for Claude to relay, not refused.
    Raises ValueError naming the expected type, so Claude can correct the call.
    """
    row = _REGISTRY.get(name)
    if row is None:
        raise ValueError(
            f"Unknown parameter '{name}'. Look the name up with bfs_list_params; unregistered names are not saved."
        )
    default = row["Value"]
    text = str(value).strip()
    options = listed_options(row["Description"], default)
    if options:
        if text not in options:
            raise ValueError(f"'{name}' takes one of {', '.join(options)}; got {value!r}.")
        return text, None
    kind = param_kind(default)
    if kind == "bool":
        lowered = text.lower()
        if lowered not in _TRUE | _FALSE:
            raise ValueError(f"'{name}' is a true/false setting; got {value!r}.")
        truth = lowered in _TRUE
        return (("True" if truth else "False") if default[:1].isupper() else ("true" if truth else "false")), None
    if kind in ("int", "float"):
        numbers = _numbers(text)
        if numbers is None:
            raise ValueError(f"'{name}' takes a number (default {default}); got {value!r}.")
        if kind == "int" and not all(n.is_integer() for n in numbers):
            return (
                text,
                f"'{name}' defaults to a whole number ({default}); check the value is not rounded where it is read.",
            )
        if kind == "int" and len(numbers) == 1:
            return str(int(numbers[0])), None
        return text, None
    if default == "" and text and name.endswith(_POSITIVE_SUFFIXES):
        numbers = _numbers(text)
        if numbers is None or len(numbers) != 1 or numbers[0] <= 0:
            raise ValueError(f"'{name}' takes a positive number; got {value!r}.")
    if default == "" and text and name.endswith(_INDEX_SUFFIXES):
        numbers = _numbers(text)
        if numbers is None or len(numbers) != 1 or not numbers[0].is_integer() or numbers[0] < 0:
            raise ValueError(f"'{name}' takes a whole number of 0 or more; got {value!r}.")
        return str(int(numbers[0])), None
    return text, None


def structured_errors(fn: Callable[..., dict[str, Any]]) -> Callable[..., dict[str, Any]]:
    """Return a tool failure as ``{"ok": False, "error": ...}`` so Claude can read and correct it."""

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> dict[str, Any]:
        try:
            return fn(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001 - every failure goes back to the model as data
            logger.info("Assistant tool %s failed: %s", fn.__name__, exc)
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    return wrapper


def _refresh_completed_stages(job: JobState) -> None:
    """``on_complete`` of a run: the page applies it on its script thread, so the sidebar sees the new outputs."""
    from bfs2.ui.streamlit_app.state import restore_completed_stages_from_disk

    restore_completed_stages_from_disk(job.project_root)


#: Stages each stage needs run first in a fresh trial folder.
_PREREQUISITES: dict[str, tuple[str, ...]] = {
    "segment": ("preprocess",),
    "features": ("segment",),
    "classify": ("features",),
    "track": ("segment",),
    "plugins": ("segment",),
    "postprocess": ("segment",),
}


def _with_prerequisites(stages: set[str]) -> set[str]:
    closed = set(stages)
    pending = list(stages)
    while pending:
        for needed in _PREREQUISITES.get(pending.pop(), ()):
            if needed not in closed:
                closed.add(needed)
                pending.append(needed)
    return closed


def _terminate_tree(proc: subprocess.Popen[str]) -> None:
    """Stop a job's process and everything it started (CP3 denoise, per-device converters)."""
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True, check=False)
        else:
            os.killpg(proc.pid, signal.SIGTERM)
    except (OSError, subprocess.SubprocessError):
        proc.terminate()


_CHANNEL_RE = re.compile(r"_C(\d+)_T\d+")
#: Files per (step folder, channel) and Z planes per file read for contrast metrics. The metrics run
#: in the GUI process, and a lattice stack is ~1.75 GB: whole stacks would not fit.
_CONTRAST_FILES = 6
_CONTRAST_PLANES = 16


def contrast_metrics(output_dir: Path) -> dict[str, dict[str, dict[str, float]]]:
    """Per preprocessing step folder and channel: clipping and range use of the uint16 output.

    Measured, not judged: the fraction of voxels at the top of the dtype range (saturated), at 0,
    three percentiles and the share of the range between P1 and P99.9. Reads at most
    ``_CONTRAST_FILES`` stacks per step and channel and ``_CONTRAST_PLANES`` evenly spaced planes
    of each, so memory stays at a few planes whatever the stack size.
    """
    from bfs2.utils.xp import get_array_module

    # CPU statistics on a few planes read by tifffile in the GUI process.
    xp = get_array_module("numpy")
    import tifffile

    root = Path(output_dir) / "preprocessed"
    report: dict[str, dict[str, dict[str, float]]] = {}
    if not root.is_dir():
        return report
    for step in sorted(p for p in root.iterdir() if p.is_dir()):
        by_channel: dict[int, list[Path]] = {}
        for tif_path in sorted(step.rglob("*.tif")):
            match = _CHANNEL_RE.search(tif_path.name)
            if match:
                by_channel.setdefault(int(match.group(1)), []).append(tif_path)
        for channel, files in sorted(by_channel.items()):
            planes: list[Any] = []
            for path in files[:_CONTRAST_FILES]:
                with tifffile.TiffFile(str(path)) as tif:
                    pages = tif.pages
                    picks = sorted(
                        {round(i * (len(pages) - 1) / max(_CONTRAST_PLANES - 1, 1)) for i in range(_CONTRAST_PLANES)}
                    )
                    planes.extend(xp.asarray(pages[i].asarray()).ravel() for i in picks if i < len(pages))
            if not planes:
                continue
            data = xp.concatenate(planes)
            if data.size == 0 or not xp.issubdtype(data.dtype, xp.integer):
                continue
            top = float(xp.iinfo(data.dtype).max)
            p1, p50, p999 = (float(v) for v in xp.percentile(data, [1, 50, 99.9]))
            report.setdefault(step.name, {})[f"C{channel}"] = {
                "saturated_fraction": round(float(xp.mean(data >= top)), 6),
                "zero_fraction": round(float(xp.mean(data == 0)), 6),
                "p1": p1,
                "p50": p50,
                "p99_9": p999,
                "range_used_p1_to_p99_9": round((p999 - p1) / top, 4),
                "files_measured": float(min(len(files), _CONTRAST_FILES)),
                "planes_measured": float(len(planes)),
            }
    return report


def batch_norm_recast(output_dir: Path, roles: dict[str, int]) -> dict[str, str]:
    """The const_ch recast batch-norm would set from this output's denoise float-stats sidecars, or {}."""
    if not roles:
        return {}
    from bfs2.preprocessing.denoise_contrast import compute_optimize_contrast_edits

    return compute_optimize_contrast_edits(Path(output_dir), roles)


def _batch_command() -> list[str]:
    """The ``bfs`` CLI of THIS interpreter: a ``bfs`` on PATH may be another install, or absent.

    Through ``bfs2.cli.main`` like the ``bfs`` script, never ``cli_entry`` directly: ``main`` warms
    up PyTorch's cuBLAS before CuPy loads, without which segmentation dies on Windows + Blackwell.
    """
    return [sys.executable, "-c", "from bfs2.cli import main; main()"]


class AssistantTools:
    """Tool methods registered on the MCP server; ``session`` supplies the project and its params CSV."""

    TOOL_NAMES = (
        "bfs_status",
        "bfs_inspect_data",
        "bfs_make_file_list",
        "bfs_list_params",
        "bfs_propose_params",
        "bfs_focus_page",
        "bfs_press_button",
        "bfs_check_setup",
        "bfs_tune_grid",
        "bfs_optimize_preprocessing",
        "bfs_auto_tune_tracking",
        "bfs_run_pipeline",
        "bfs_job_status",
        "bfs_stop_job",
        "bfs_summarize_outputs",
        "bfs_find_recipe",
        "bfs_get_recipe",
        "bfs_apply_recipe",
        "bfs_propose_recipe",
        "bfs_mark_known_bad",
        "bfs_remember",
        "bfs_forget",
    )

    def __init__(self, session: AssistantSession, *, request_id: Callable[[], str | None] = lambda: None) -> None:
        self.session = session
        self.request_id = request_id
        self._procs: dict[str, subprocess.Popen[str]] = {}
        self._procs_lock = threading.Lock()

    @property
    def project_root(self) -> Path:
        return self.session.project_root

    # ------------------------------------------------------------------ inspect
    @structured_errors
    def bfs_status(self) -> dict[str, Any]:
        """Project overview: input path and mode, channel and calibration settings, which stages have outputs on disk, which stages the Pipeline page runs, pending proposals and background jobs. Call this first."""
        from bfs2.ui.streamlit_app.state import auto_detect_completed_stages

        params = self.session.current_params()
        keys = (
            "input_mode",
            "raw",
            "file_list_csv",
            "channel_count",
            "nuclei_channel_index",
            "cyto_channel_index",
            "voxel_xy_um",
            "voxel_z_um",
            "anisotropy_ratio",
            "num_timepoints",
        )
        pipeline = {k.removeprefix("pipeline_run_"): params.get(k, "") for k in params if k.startswith("pipeline_run_")}
        return {
            "ok": True,
            "project_root": str(self.project_root),
            "params_csv": str(self.session.params_csv),
            "input": {k: params.get(k, "") for k in keys},
            "stages_with_outputs": auto_detect_completed_stages(self.project_root),
            "pipeline_stages_enabled": pipeline,
            "pending_proposals": [
                {"name": p.name, "current": p.current, "value": p.value} for p in self.session.pending_proposals()
            ],
            "auto_apply": self.session.auto_apply,
            "jobs": [self._job_view(job, log_lines=3) for job in jobs_for_project(self.project_root)],
        }

    @structured_errors
    def bfs_inspect_data(self, path: str | None = None, scene: int | None = None) -> dict[str, Any]:
        """Read an image's metadata: dimensions, voxel sizes (um), channel names, timepoints, scenes, time interval, objective. With no path, reads the project's current input (or the first file of its file list). A directory that is not an OME-Zarr store is listed instead, with the first supported file inspected."""
        from bfs2.io.metadata_extractor import extract_metadata

        target, listing = self._metadata_target(path)
        if listing == []:
            return {
                "ok": True,
                "path": target,
                "is_directory": True,
                "supported_files": [],
                "note": "No supported image files directly in this folder.",
            }
        meta = extract_metadata(target, scene=scene)
        result: dict[str, Any] = {
            "ok": True,
            "path": target,
            "file_type": meta.file_type,
            "dims": meta.dims,
            "shape": list(meta.shape),
            "voxel_size_x_um": meta.voxel_size_x_um,
            "voxel_size_y_um": meta.voxel_size_y_um,
            "voxel_size_z_um": meta.voxel_size_z_um,
            "n_timepoints": meta.n_timepoints,
            "n_channels": meta.n_channels,
            "channel_names": meta.channel_names,
            "n_scenes": meta.n_scenes,
            "scene_names": meta.scene_names[:20],
            "time_interval_ms": meta.time_interval_ms,
            "objective_na": meta.objective_na,
            "objective_mag": meta.objective_mag,
        }
        if meta.voxel_size_x_um and meta.voxel_size_z_um:
            # Computed here, not by the model, so the proposal can cite it.
            result["anisotropy_ratio_z_over_xy"] = round(meta.voxel_size_z_um / meta.voxel_size_x_um, 4)
        if listing is not None:
            result["directory_files"] = listing[:50]
            result["directory_file_count"] = len(listing)
        return result

    @structured_errors
    def bfs_make_file_list(
        self, paths: list[str] | None = None, directory: str | None = None, name: str = "assistant"
    ) -> dict[str, Any]:
        """Write a file-list CSV (one row per image, 'path' column) for multi-file projects, from explicit paths (local, or s3:// / https:// URLs) or every supported image directly inside a directory. Returns the CSV path to propose as file_list_csv with input_mode 'CSV File of Paths'."""
        from bfs2.io.formats import is_supported_image_path

        chosen = list(paths or [])
        if directory:
            folder = Path(directory)
            if not folder.is_dir():
                raise ValueError(f"{directory} is not a directory.")
            chosen += sorted(str(p) for p in folder.iterdir() if is_supported_image_path(str(p)))
        if not chosen:
            raise ValueError("No image paths: pass paths, or a directory that contains supported images.")
        # A URL is checked when BFS2 reads it; only a local path can be checked here.
        missing = [p for p in chosen if not _URL_SCHEME.match(p) and not Path(p).exists()]
        if missing:
            raise ValueError(f"{len(missing)} path(s) do not exist, e.g. {missing[0]}")
        safe = re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_") or "assistant"
        out = self.project_root / "paths_csv" / f"{safe}.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"path": chosen, "selected": [True] * len(chosen)}).to_csv(out, index=False)
        return {"ok": True, "file_list_csv": str(out), "rows": len(chosen), "first": chosen[0]}

    @structured_errors
    def bfs_list_params(
        self, stage: str | None = None, query: str | None = None, names: list[str] | None = None, limit: int = 60
    ) -> dict[str, Any]:
        """Look up processing parameters: name, registry stage, owning GUI page, current value, default, type and description. Filter by registry stage (io, metadata, preprocessing, denoise, segment, features, classification, track, plugins, postprocess, visualization, pipeline), a text query over names and descriptions, or exact names. Without filters returns the stage list."""
        params = self.session.current_params()
        rows = list(DEFAULT_PARAMS)
        if names:
            wanted = set(names)
            rows = [r for r in rows if r["Parameter"] in wanted]
        if stage:
            rows = [r for r in rows if r["Stage"] == stage]
        if query:
            words = query.lower().split()
            rows = [r for r in rows if all(w in (r["Parameter"] + " " + r["Description"]).lower() for w in words)]
        if not (names or stage or query):
            counts: dict[str, int] = {}
            for r in DEFAULT_PARAMS:
                counts[r["Stage"]] = counts.get(r["Stage"], 0) + 1
            return {"ok": True, "stages": counts, "note": "Pass stage, query or names to list parameters."}
        limit = max(1, min(int(limit), 200))
        return {
            "ok": True,
            "total": len(rows),
            "truncated": len(rows) > limit,
            "params": [
                {
                    "name": r["Parameter"],
                    "stage": r["Stage"],
                    "page": PARAM_STAGE_PAGES.get(r["Stage"], "settings"),
                    "current": params.get(r["Parameter"], r["Value"]),
                    "default": r["Value"],
                    "type": param_kind(r["Value"]) if r["Value"] else "text",
                    "description": r["Description"],
                }
                for r in rows[:limit]
            ],
        }

    # ------------------------------------------------------------------ configure
    @structured_errors
    def bfs_propose_params(self, changes: list[ParamChange]) -> dict[str, Any]:
        """Change parameters. With the user's default setting they are saved at once (status "applied") and shown on their page with the reason and an Undo button; if the user switched that off they wait on Home for Apply or Reject. Every change needs a reason and evidence. Checks names, true/false and numeric values and listed choices (types are inferred from the defaults, so notes flag doubtful cases); nothing is proposed if any change is invalid."""
        if not changes:
            raise ValueError("No changes given.")
        errors: list[str] = []
        prepared: list[dict[str, str]] = []
        notes: list[str] = []
        for change in changes:
            if not change.reason.strip() or not change.evidence.strip():
                errors.append(f"{change.name}: reason and evidence are both required.")
                continue
            try:
                value, note = coerce_param_value(change.name, change.value)
            except ValueError as exc:
                errors.append(str(exc))
                continue
            if note:
                notes.append(note)
            prepared.append(
                {
                    "name": change.name,
                    "stage": _REGISTRY[change.name]["Stage"],
                    "value": value,
                    "reason": change.reason.strip(),
                    "evidence": change.evidence.strip(),
                }
            )
        if errors:
            return {"ok": False, "error": "No changes were proposed. Fix these and call again: " + " | ".join(errors)}
        created = self.session.propose(prepared, request_id=self.request_id())
        applied = self.session.auto_apply
        return {
            "ok": True,
            "notes": notes,
            "status": "applied" if applied else "awaiting user approval on the Home page",
            "proposals": [{"name": p.name, "current": p.current, "value": p.value} for p in created],
        }

    @structured_errors
    def bfs_focus_page(self, page: Page) -> dict[str, Any]:
        """Open a page of the BFS2 app for the user (for example the page whose settings you just proposed, or Visualize to review results)."""
        self.session.request_navigation(page)
        return {"ok": True, "page": page}

    @structured_errors
    def bfs_press_button(self, button: Button, scene: int | None = None) -> dict[str, Any]:
        """Click a button in the user's BFS2 tab, as if they clicked it; the tab opens the button's page first. Buttons (Load Data page): load_preview (Load Preview: shows one scene at the chosen timepoint, Z and channels; scene picks which, 0-based, so press again with the next scene to show another), calculate_crop and calculate_crop_all_scenes (single-file mode), crop_this_file and crop_all_files (file-list mode). Settings the button reads must be saved first with bfs_propose_params. Returns status pressed (the click ran; its work continues in the page), not_shown (the page did not draw the button, e.g. no channel selected, the other input mode or crop off; detail says what is known), failed (e.g. no such scene) or no_tab (no BFS2 tab took it: the user must open one). You cannot see the result: ask the user what it shows."""
        if button not in BUTTONS:
            return {"ok": False, "error": f"Unknown button {button!r}. Choose one of: {', '.join(BUTTONS)}"}
        if scene is not None and button != "load_preview":
            return {"ok": False, "error": "scene applies to load_preview only"}
        if scene is not None and scene < 0:
            return {"ok": False, "error": "scene is 0-based and cannot be negative"}
        page, key = BUTTONS[button]
        press_id = self.session.request_press(page, key, scene=scene)
        deadline = time.monotonic() + PRESS_WAIT_SECONDS
        while (result := self.session.press_result(press_id)) is None and time.monotonic() < deadline:
            time.sleep(0.25)
        if result is None and self.session.withdraw_press(press_id):
            result = {
                "status": "no_tab",
                "detail": f"No BFS2 tab picked the click up within {PRESS_WAIT_SECONDS:.0f} s. "
                "Ask the user to open the BFS2 app in a browser tab (not only the Claude window).",
            }
        elif result is None:
            # A tab took it but has not drawn the button: settle it so the tab cannot click it later.
            self.session.finish_press(
                press_id,
                "not_shown",
                f"A BFS2 tab opened the {page} page but did not draw the button within "
                f"{PRESS_WAIT_SECONDS:.0f} s; it may still be loading the file. Press again once it is shown.",
            )
            result = self.session.press_result(press_id) or {"status": "not_shown", "detail": ""}
        return {"ok": result["status"] == "pressed", "button": button, "page": page, "scene": scene, **result}

    # ------------------------------------------------------------------ check and optimize
    @structured_errors
    def bfs_check_setup(self, stages: list[Stage] | None = None) -> dict[str, Any]:
        """Check the saved parameters before a run: required values that are empty, metadata mismatches (anisotropy, channel indices out of range) and red flags in existing outputs (masks with zero objects, empty feature tables)."""
        from bfs2.tuning.analyze import analyze_params

        chosen = list(stages or ["preprocess", "segment", "features", "track"])
        dataset = self._dataset_csv(name="check", max_files=1)
        findings = analyze_params(
            self.session.params_csv, stages=chosen, dataset_csv=dataset, project_root=self.project_root
        )
        return {
            "ok": True,
            "stages": chosen,
            "findings": [
                {"severity": f.severity, "category": f.category, "message": f.message, "fix": f.fix} for f in findings
            ],
        }

    @structured_errors
    def bfs_tune_grid(
        self,
        grid: str,
        metric: str | None = None,
        maximize: bool = True,
        max_files: int = 1,
        timepoints: str | None = "1-1",
        max_combos: int = 12,
        gpu: bool = True,
        wait_seconds: int = 900,
    ) -> dict[str, Any]:
        """Grid-sweep segmentation parameters on a small subset and rank the combinations by an output count (num_objects = mean objects per mask, total_objects, num_masks). grid uses 'name=v1,v2; other=v3,v4'. The subset (max_files, timepoints '1-2', 1-based) is preprocessed once with the saved parameters, then each combination segments it. Runs as a background job; returns the ranking when it finishes within wait_seconds, otherwise poll bfs_job_status('tune'). A count is not a quality score: explain what it does and does not show."""
        from bfs2.tuning.grid import expand_grid, parse_grid_spec
        from bfs2.tuning.runner import _default_stage_runner, rank_results, results_to_rows, run_grid

        max_combos = max(1, min(int(max_combos), 48))
        combos = expand_grid(parse_grid_spec(grid))
        if len(combos) > max_combos:
            raise ValueError(
                f"The grid has {len(combos)} combinations but max_combos is {max_combos} (at most 48); narrow the grid."
            )
        dataset = self._dataset_csv(name="tune", max_files=max_files, timepoints=timepoints)
        scratch = self.project_root / "tuning" / f"assistant_segment_{time.strftime('%Y%m%d_%H%M%S')}"
        subset = scratch / "_subset"
        runner = functools.partial(_default_stage_runner, timeout=3600, command=_batch_command())
        prepare = [
            *_batch_command(),
            "batch",
            str(self.session.params_csv),
            str(dataset),
            "--stages",
            "preprocess",
            "--output-dir",
            str(subset),
            f"--gpu={gpu}",
        ]

        def work(job: JobState) -> dict[str, Any]:
            job.update(total=len(combos) + 1, completed=0, current="Preprocessing the subset")
            code = self._run_subprocess(job, prepare, scratch / "preprocess_subset.log", stages=[])
            if job.stop_requested:
                return {"ok": False, "stopped": True, "scratch_dir": str(scratch)}
            if code != 0 or not (subset / "preprocessed").is_dir():
                return {
                    "ok": False,
                    "error": "Preprocessing the subset failed; see the log.",
                    "log": str(scratch / "preprocess_subset.log"),
                }
            job.update(completed=1)

            def counted(
                params_csv: str, dataset_csv: str, stage: str, output_dir: str, use_gpu: bool
            ) -> tuple[bool, str]:
                if job.stop_requested:
                    return False, "stopped by request"
                # A copy, not a link: directory symlinks need extra rights on Windows.
                shutil.copytree(subset / "preprocessed", Path(output_dir) / "preprocessed", dirs_exist_ok=True)
                ok, tail = runner(params_csv, dataset_csv, stage, output_dir, use_gpu)
                job.update(completed=job.completed + 1, current=f"combination {job.completed}/{len(combos)} done")
                return ok, tail

            results = run_grid(
                base_params_csv=self.session.params_csv,
                dataset_csv=dataset,
                stage="segment",
                combos=combos,
                metric=metric,
                scratch_root=scratch,
                gpu=gpu,
                max_combos=max_combos,
                stage_runner=counted,
            )
            rows = results_to_rows(rank_results(results, maximize=maximize))
            pd.DataFrame(rows).to_csv(scratch / "ranking.csv", index=False)
            return {
                "ok": any(r.ok for r in results),
                "stopped": job.stop_requested,
                "ranking": rows,
                "scratch_dir": str(scratch),
            }

        job = self._start("tune", work)
        return self._wait_and_report(job, wait_seconds)

    @structured_errors
    def bfs_optimize_preprocessing(
        self,
        grid: str | None = None,
        max_files: int = 1,
        timepoints: str | None = "1-2",
        max_combos: int = 6,
        gpu: bool = True,
        wait_seconds: int = 900,
    ) -> dict[str, Any]:
        """Measure preprocessing contrast (up to 6 stacks per step and channel, 16 evenly spaced Z planes each) on a small subset, optionally sweeping preprocessing/denoise parameters (grid 'selfcal_black_k=2,3,4; selfcal_headroom=0.2,0.4'). Each combination preprocesses the subset (max_files, timepoints '1-2', 1-based) and reports, per output step and channel: the fraction of pixels saturated at 65535 (clipped bright nuclei), the fraction at 0 (clipped background), P1/P50/P99.9 and the share of the uint16 range between P1 and P99.9. When denoise wrote float-stats sidecars it also returns the batch-norm Constant Rescaling recast (const_ch raw_max/out_min/out_max) this subset implies. Nothing is ranked: explain the trade-off (a higher black point clips dim background and dim nuclei; more headroom avoids saturating bright nuclei but compresses the rest). Runs as a background job; poll bfs_job_status('preprocess')."""
        from bfs2.tuning.grid import expand_grid, parse_grid_spec
        from bfs2.tuning.runner import derive_params_csv

        max_combos = max(1, min(int(max_combos), 12))
        combos = expand_grid(parse_grid_spec(grid)) if grid else [{}]
        if len(combos) > max_combos:
            raise ValueError(
                f"The grid has {len(combos)} combinations but max_combos is {max_combos} (at most 12); narrow the grid."
            )
        params = self.session.current_params()
        dataset = self._dataset_csv(name="preprocess", max_files=max_files, timepoints=timepoints)
        scratch = self.project_root / "tuning" / f"assistant_preprocess_{time.strftime('%Y%m%d_%H%M%S')}"
        roles = {
            role: int(params[key])
            for role, key in (("nuclei", "nuclei_channel_index"), ("cyto", "cyto_channel_index"))
            if _INT_RE.fullmatch(params.get(key, "") or "")
        }

        def work(job: JobState) -> dict[str, Any]:
            job.update(total=len(combos), completed=0, current=f"Preprocessing {len(combos)} combination(s)")
            results: list[dict[str, Any]] = []
            for index, overrides in enumerate(combos):
                if job.stop_requested:
                    return {"ok": False, "stopped": True, "combinations": results, "scratch_dir": str(scratch)}
                combo_dir = scratch / f"combo_{index:03d}"
                combo_dir.mkdir(parents=True, exist_ok=True)
                params_csv = derive_params_csv(self.session.params_csv, overrides, combo_dir / "params.csv")
                argv = [
                    *_batch_command(),
                    "batch",
                    str(params_csv),
                    str(dataset),
                    "--stages",
                    "preprocess",
                    "--output-dir",
                    str(combo_dir),
                    f"--gpu={gpu}",
                ]
                job.update(current=f"combination {index + 1}/{len(combos)}: {overrides or 'saved parameters'}")
                code = self._run_subprocess(job, argv, combo_dir / "preprocess.log", stages=[])
                entry: dict[str, Any] = {"combo": index, "overrides": overrides, "ok": code == 0}
                if code == 0:
                    entry["contrast"] = contrast_metrics(combo_dir)
                    recast = batch_norm_recast(combo_dir, roles)
                    if recast:
                        entry["batch_norm_recast"] = recast
                else:
                    entry["log"] = str(combo_dir / "preprocess.log")
                results.append(entry)
                job.update(completed=index + 1)
            return {
                "ok": any(r["ok"] for r in results),
                "stopped": False,
                "denoise_enabled": params.get("denoise_enabled", ""),
                "denoise_method": params.get("denoise_method", ""),
                "combinations": results,
                "scratch_dir": str(scratch),
            }

        job = self._start("preprocess", work)
        return self._wait_and_report(job, wait_seconds)

    @structured_errors
    def bfs_auto_tune_tracking(
        self, mask_dir: str | None = None, profile: str = "auto", run_dynamic: bool = True, wait_seconds: int = 600
    ) -> dict[str, Any]:
        """Estimate tracking parameters from segmentation masks (object sizes, spacing and, with run_dynamic, a first-pass tracking of motion). Returns each estimate with its confidence and rationale, the detected data profile and a quality score. mask_dir defaults to the track_masks_folder parameter, or segmented/ under the project."""
        from bfs2.tracking.auto_tuner import run_auto_tuning

        params = self.session.current_params()
        folder = mask_dir or params.get("track_masks_folder") or "segmented"
        masks = Path(folder) if Path(folder).is_absolute() else self.project_root / folder
        if not masks.is_dir():
            raise ValueError(f"Mask folder {masks} does not exist. Run segmentation first, or pass mask_dir.")
        aniso_text = params.get("anisotropy_ratio", "")
        anisotropy = float(aniso_text) if _FLOAT_RE.fullmatch(aniso_text) or _INT_RE.fullmatch(aniso_text) else None
        voxel_text = params.get("voxel_xy_um", "")
        voxel_xy = float(voxel_text) if _FLOAT_RE.fullmatch(voxel_text) or _INT_RE.fullmatch(voxel_text) else None

        def work(job: JobState) -> dict[str, Any]:
            def progress(current: int, total: int, message: str) -> None:
                job.update(completed=current, total=max(total, 1), current=message)

            result = run_auto_tuning(
                mask_dir=masks,
                profile=profile,
                run_dynamic=run_dynamic,
                anisotropy_ratio=anisotropy,
                progress_callback=progress,
            )
            estimates = []
            for name, est in result.parameters.items():
                if name.startswith("_"):
                    continue
                row: dict[str, Any] = {
                    "name": name,
                    "value": est.value,
                    "confidence": getattr(est.confidence, "value", str(est.confidence)),
                    "rationale": est.rationale,
                    "source": est.source,
                }
                # The Track page stores both units for these two; convert here, as it does.
                if name in ("track_search_radius", "track_max_gap_dist") and voxel_xy:
                    row["companion"] = {f"{name}_um": float(est.value) * voxel_xy}
                estimates.append(row)
            return {
                "ok": True,
                "mask_dir": str(masks),
                "detected_profile": result.detected_profile,
                "quality_score": result.quality_score,
                "processing_time_seconds": result.processing_time_seconds,
                "warnings": result.warnings,
                "estimates": estimates,
            }

        job = self._start("autotune", work)
        return self._wait_and_report(job, wait_seconds)

    # ------------------------------------------------------------------ run
    @structured_errors
    def bfs_run_pipeline(
        self,
        stages: list[Stage],
        max_files: int | None = None,
        timepoints: str | None = None,
        scene: str | None = None,
        trial_name: str | None = None,
        force: bool = False,
        gpu: bool = True,
        wait_seconds: int = 0,
    ) -> dict[str, Any]:
        """Run pipeline stages headless with the SAVED parameters (proposals the user has not applied are not used). Every run is logged: its result carries run_id and outcome (ok, failed, qc_fail or stopped) with the QC metrics and any threshold it missed. With max_files, timepoints ('1-3', 1-based inclusive), scene or trial_name it is a trial: outputs go to a fresh assistant_trials/<name>/ so the project's own outputs are untouched, and the stages each requested stage needs are added (a segment trial also preprocesses, since the subset is cut at preprocessing). Without them it processes the whole input into the project. Runs as a background job visible in the sidebar; returns at once (or after wait_seconds). force re-runs stages whose outputs exist."""
        unknown = [s for s in stages if s not in PIPELINE_STAGES]
        if not stages or unknown:
            raise ValueError(f"Choose stages from {', '.join(PIPELINE_STAGES)}.")
        busy = [job.stage for job in jobs_for_project(self.project_root) if job.is_active]
        if busy:
            raise JobAlreadyRunning(
                f"Background work is still running for this project ({', '.join(busy)}); wait for it or stop it first."
            )
        trial = bool(max_files or timepoints or scene or trial_name)
        name = re.sub(r"[^A-Za-z0-9_-]+", "_", trial_name or "").strip("_") or time.strftime("trial_%Y%m%d_%H%M%S")
        output_dir = self.project_root / "assistant_trials" / name if trial else self.project_root
        if trial and output_dir.exists():
            # Reusing a name must not score outputs a previous trial left behind.
            name = f"{name}_{time.strftime('%Y%m%d_%H%M%S')}"
            output_dir = output_dir.with_name(name)
        dataset = self._dataset_csv(
            name=f"run_{name}" if trial else "run", max_files=max_files, timepoints=timepoints, scene=scene
        )
        requested: set[str] = set(stages)
        if trial:
            requested = _with_prerequisites(requested)
        ordered = [s for s in PIPELINE_STAGES if s in requested]
        argv = [
            *_batch_command(),
            "batch",
            str(self.session.params_csv),
            str(dataset),
            "--stages",
            ",".join(ordered),
            "--output-dir",
            str(output_dir),
            f"--gpu={gpu}",
        ]
        if force:
            argv.append("--force")
        pending = self.session.pending_proposals()
        log_path = self.session.state_dir / f"run_{time.strftime('%Y%m%d_%H%M%S')}.log"

        def work(job: JobState) -> dict[str, Any]:
            job.update(total=len(ordered), completed=0, current=f"bfs batch --stages {','.join(ordered)}")
            run, params_text = self._begin_run(
                stages=ordered, trial=trial, output_dir=output_dir, dataset=dataset, scene=scene
            )
            files_text = dataset.read_text(encoding="utf-8")
            code = self._run_subprocess(job, argv, log_path, stages=ordered, env_extra={RUN_ID_ENV: run["run_id"]})
            result = {
                "ok": code == 0,
                "returncode": code,
                "stopped": job.stop_requested,
                "output_dir": str(output_dir),
                "log": str(log_path),
            }
            result.update(
                self._finish_run(
                    run,
                    params_text,
                    files_text=files_text,
                    code=code,
                    stopped=job.stop_requested,
                    output_dir=output_dir,
                    log_path=log_path,
                )
            )
            return result

        job = self._start("run", work)
        report = self._wait_and_report(job, wait_seconds)
        report.update(trial=trial, output_dir=str(output_dir), stages=ordered)
        added = [s for s in ordered if s not in stages]
        if added:
            report["added_stages"] = added
        if pending:
            report["warning"] = (
                f"{len(pending)} proposed change(s) are not applied yet and are NOT used by this run: "
                + ", ".join(p.name for p in pending)
            )
        return report

    @structured_errors
    def bfs_job_status(self, job: JobKind | None = None, wait_seconds: int = 0, log_lines: int = 30) -> dict[str, Any]:
        """Status of a job Claude started ('run', 'tune', 'preprocess' or 'autotune'), or of every background job in the project. wait_seconds blocks until it finishes or the time is up. Includes the result when finished and the last log lines."""
        if job is None:
            return {"ok": True, "jobs": [self._job_view(j, log_lines=5) for j in jobs_for_project(self.project_root)]}
        state = get_job(JOB_STAGES[job], self.project_root)
        if state is None:
            return {"ok": True, "job": job, "status": "never started"}
        return self._wait_and_report(state, wait_seconds, log_lines=log_lines)

    @structured_errors
    def bfs_stop_job(self, job: JobKind) -> dict[str, Any]:
        """Stop a job Claude started. A pipeline run is terminated with everything it started; a sweep stops before its next combination. The tracking auto-tune cannot be stopped part-way."""
        state = get_job(JOB_STAGES[job], self.project_root)
        if state is None or not state.is_active:
            return {"ok": True, "job": job, "status": "not running"}
        if job == "autotune":
            return {
                "ok": True,
                "job": job,
                "status": "running; the auto-tune cannot be stopped part-way and finishes on its own",
            }
        return {"ok": True, "job": job, "status": self.stop(JOB_STAGES[job])}

    def stop(self, stage: str) -> str:
        """Stop a run or sweep job (also the Home page's Stop button)."""
        state = get_job(stage, self.project_root)
        if state is None or not state.is_active:
            return "not running"
        state.request_stop()
        with self._procs_lock:
            proc = self._procs.get(state.key)
        if proc is not None and proc.poll() is None:
            _terminate_tree(proc)
        return "stop requested"

    @structured_errors
    def bfs_summarize_outputs(self, output_dir: str | None = None) -> dict[str, Any]:
        """Summarize what a run produced in the project (or a trial's output_dir): preprocessed images, segmentation masks with object counts (for up to 40 masks), tracked masks and feature tables with row and column counts, plus the same red-flag findings bfs_check_setup reports."""
        from bfs2.tuning.analyze import _output_findings
        from bfs2.tuning.metrics import MetricError, score_output

        root = Path(output_dir) if output_dir else self.project_root
        if not root.is_dir():
            raise ValueError(f"{root} does not exist.")
        summary: dict[str, Any] = {"ok": True, "output_dir": str(root)}
        pre = root / "preprocessed"
        summary["preprocessed_tifs"] = sum(1 for _ in pre.rglob("*.tif")) if pre.is_dir() else 0
        seg = root / "segmented"
        masks = sorted(seg.rglob("*_cp_masks*.tif")) if seg.is_dir() else []
        summary["masks"] = len(masks)
        summary["tracked_masks"] = sum(1 for _ in seg.rglob("*_tracked.tif")) if seg.is_dir() else 0
        if 0 < len(masks) <= 40:
            try:
                summary["segment_metrics"] = score_output("segment", root)[1]
            except MetricError as exc:
                summary["segment_metrics"] = {"error": str(exc)}
        elif masks:
            summary["segment_metrics"] = {
                "note": f"{len(masks)} masks; counts are computed for trials of up to 40 masks."
            }
        try:
            summary["feature_metrics"] = score_output("features", root)[1]
        except MetricError:
            summary["feature_metrics"] = None
        findings = _output_findings(root, ["segment", "features"]) if len(masks) <= 200 else []
        summary["findings"] = [{"severity": f.severity, "message": f.message, "fix": f.fix} for f in findings]
        return summary

    # ------------------------------------------------------------------ memory
    @structured_errors
    def bfs_find_recipe(self, path: str | None = None, scene: int | None = None) -> dict[str, Any]:
        """Look up recipes saved in earlier sessions for this data. Fingerprints the input from its metadata (channel count and names, voxel size, stack shape, frame interval; no pixels are read) and returns matching recipes best first. Each has a confidence (strong: the same kind of data within tolerance; weak: the same channel count, with each difference listed), its status (candidate or validated), run counts from the run log, and any environment change since it last ran. Also returns settings recorded as known-bad for this kind of data. Call this before optimizing new data."""
        store = MemoryStore()
        fingerprint = self._fingerprint(path, scene)
        matches = store.match(fingerprint)
        result: dict[str, Any] = {
            "ok": True,
            "fingerprint": fingerprint,
            "summary": describe_fingerprint(fingerprint),
            "matches": matches[:5],
            "known_bad": [
                {"params": e.get("params"), "reason": e.get("reason"), "run_id": e.get("run_id"), "at": e.get("at")}
                for e in store.known_bad(fingerprint)[-10:]
            ],
            "memory_dir": str(store.root),
        }
        if not matches:
            result["note"] = (
                "No saved recipe fits this data. Optimize it, then save what works with bfs_propose_recipe."
            )
        return result

    @structured_errors
    def bfs_get_recipe(self, recipe_id: str) -> dict[str, Any]:
        """A saved recipe in full: fingerprint, notes, status, run counts, environment changes since it last ran, and each setting it would change in the current parameters."""
        store = MemoryStore()
        recipe = store.get_recipe(recipe_id)
        stats = store.validation(recipe)
        changes = env_changes(stats.pop("last_ok_env") or {})
        differences = recipe_differences(store.recipe_params(recipe_id), self.session.current_params())
        return {
            "ok": True,
            "recipe": recipe,
            "validation": stats,
            "environment_changes": changes,
            "warning": env_warning(changes),
            "changes_to_current": [
                {"name": name, "recipe": value, "current": current}
                for name, (value, current) in list(differences.items())[:80]
            ],
            "n_changes": len(differences),
        }

    @structured_errors
    def bfs_apply_recipe(self, recipe_id: str) -> dict[str, Any]:
        """Set the current parameters to a recipe's processing settings: cropping method, preprocessing, denoise, segmentation, features, classification and tracking. The input, channel roles, calibration, crop box and pipeline toggles stay as they are. The changes go through the same path as bfs_propose_params (listed on their pages with Undo, or awaiting approval). Later runs record that they used this recipe, and which settings were changed since."""
        store = MemoryStore()
        recipe = store.get_recipe(recipe_id)
        if recipe.get("status") == "retired":
            raise ValueError(f"{recipe_id} is retired; the user retired it in the Claude window.")
        stats = store.validation(recipe)
        changes = env_changes(stats.pop("last_ok_env") or {})
        current = self.session.current_params()
        differences = recipe_differences(store.recipe_params(recipe_id), current)
        updates = {name: value for name, (value, _now) in differences.items()}
        if current.get(RECIPE_PARAM, "") != recipe_id:
            # Recorded with the settings, so every later run (GUI, CLI or Claude) names the recipe.
            updates[RECIPE_PARAM] = recipe_id
        created = []
        if updates:
            created = self.session.propose(
                [
                    {
                        "name": name,
                        "stage": _REGISTRY[name]["Stage"],
                        "value": value,
                        "reason": f"Recipe {recipe_id} ({recipe.get('status')}; {stats['n_runs_ok']} run(s) ok).",
                        "evidence": f"recipe {recipe_id}, saved from run {recipe.get('source_run')}",
                    }
                    for name, value in updates.items()
                ],
                request_id=self.request_id(),
            )
        return {
            "ok": True,
            "recipe_id": recipe_id,
            "recipe_status": recipe.get("status"),
            "status": "applied" if self.session.auto_apply else "awaiting user approval on the Home page",
            "changed": [p.name for p in created if p.name != RECIPE_PARAM],
            "validation": stats,
            "warning": env_warning(changes),
            "note": (
                "A recipe holds processing settings only. Set this data's input (raw or file_list_csv), "
                "channel roles, voxel sizes and frame interval from bfs_inspect_data as usual. Explain the recipe's values only "
                "by its notes and run counts, not with reasons of your own."
            ),
        }

    @structured_errors
    def bfs_propose_recipe(self, run_id: str, name: str, notes: str = "") -> dict[str, Any]:
        """Save the settings a finished run used as a candidate recipe, so later sessions can reuse them for the same kind of data. Refused unless the run's outcome is ok (every stage succeeded and its QC passed). notes: what the settings suit and any caveat, in the user's terms. Only the user can validate a candidate, in the Claude window under Recipes."""
        recipe = MemoryStore().create_recipe(run_id, name, notes)
        return {
            "ok": True,
            "recipe_id": recipe["recipe_id"],
            "status": "candidate",
            "next": "Saved as a candidate. The user can validate it in the Claude window under Recipes.",
        }

    @structured_errors
    def bfs_mark_known_bad(self, run_id: str, params: list[str], reason: str) -> dict[str, Any]:
        """Record settings that made a run fail or give bad results, so later sessions do not retry them on the same kind of data. Name the settings; their values are read from that run's saved parameters."""
        entry = MemoryStore().add_known_bad(run_id, params, reason)
        return {"ok": True, "recorded": entry["params"], "reason": entry["reason"]}

    # ------------------------------------------------------------------ notes
    @structured_errors
    def bfs_remember(self, note: str, scope: NoteScope = "project") -> dict[str, Any]:
        """Save a note that every later message (and session) carries, so the user need not explain it again. One or two self-contained sentences (at most 500 characters) that make sense without this conversation: name the setting, file or step. scope project: facts about this project's data or setup; all_projects: how the user works, in any project. Never store passwords, tokens or signed URLs."""
        saved = add_note(self.project_root, note, scope, by="claude")
        return {"ok": True, "note_id": saved.note_id, "scope": saved.scope, "text": saved.text}

    @structured_errors
    def bfs_forget(self, note_id: str) -> dict[str, Any]:
        """Delete a note that turned out wrong or out of date (its id is listed with the notes in each message)."""
        removed = remove_note(self.project_root, note_id)
        return {"ok": True, "removed": removed.text}

    # ------------------------------------------------------------------ helpers
    def _metadata_target(self, path: str | None) -> tuple[str, list[str] | None]:
        """What to read metadata from, and the supported files when ``path`` is a folder of them
        (an empty list when it holds none). A TIFF folder is read as one dataset."""
        from bfs2.io.formats import is_supported_image_path
        from bfs2.io.metadata_extractor import is_zarr_directory

        target = path or self._first_input()
        if not target:
            raise ValueError("No path given and the project has no input yet. Ask the user where the images are.")
        candidate = Path(target)
        if not candidate.is_dir() or is_zarr_directory(str(candidate)):
            return target, None
        files = sorted(str(p) for p in candidate.iterdir() if p.is_file() and is_supported_image_path(str(p)))
        if files and not all(f.lower().endswith((".tif", ".tiff")) for f in files):
            return files[0], files
        return target, files

    def _fingerprint(self, path: str | None = None, scene: int | None = None) -> dict[str, Any]:
        from bfs2.io.metadata_extractor import extract_metadata

        target, listing = self._metadata_target(path)
        if listing == []:
            raise ValueError(f"No supported image files in {target}.")
        return fingerprint_from_metadata(extract_metadata(target, scene=scene))

    def _begin_run(
        self, *, stages: list[str], trial: bool, output_dir: Path, dataset: Path, scene: str | None
    ) -> tuple[dict[str, Any], str]:
        """The run log's opening half, read before the run starts: parameters, inputs, environment, recipe."""
        csv = self.session.params_csv
        params_text = csv.read_text(encoding="utf-8") if csv.exists() else ""
        params = self.session.current_params()
        frame = pd.read_csv(dataset, dtype=str, keep_default_na=False)
        column = next((c for c in ("scene_path", "path", "file_path", "input_path") if c in frame.columns), None)
        inputs = list(frame[column]) if column else []
        run: dict[str, Any] = {
            "run_id": MemoryStore.new_run_id(),
            "started_at": datetime.now().isoformat(timespec="seconds"),
            "host": socket.gethostname(),
            "request_id": self.request_id(),
            "project_root": str(self.project_root),
            "output_dir": str(output_dir),
            "trial": trial,
            "stages": list(stages),
            "dataset": {
                "inputs": inputs[:20],
                "n_inputs": len(inputs),
                **{c: frame[c].iloc[0] for c in ("tp_start", "tp_end", "scene") if c in frame.columns and len(frame)},
            },
            "params_sha256": params_digest(params_text),
            "env": current_env(params),
            "recipe": self._recipe_use(params),
        }
        try:
            run["fingerprint"] = self._fingerprint(scene=int(scene) if scene and str(scene).isdigit() else None)
        except Exception as exc:  # noqa: BLE001 - the run goes ahead; the log says why it has no fingerprint
            run["fingerprint"] = None
            run["fingerprint_error"] = f"{type(exc).__name__}: {exc}"
        return run, params_text

    def _recipe_use(self, params: dict[str, str]) -> dict[str, Any] | None:
        recipe_id = (params.get(RECIPE_PARAM) or "").strip()
        if not recipe_id:
            return None
        try:
            recipe_params = MemoryStore().recipe_params(recipe_id)
        except (OSError, ValueError):
            return {"recipe_id": recipe_id, "recipe_found": False}
        return {"recipe_id": recipe_id, "modified_params": sorted(recipe_differences(recipe_params, params))}

    def _finish_run(
        self,
        run: dict[str, Any],
        params_text: str,
        *,
        files_text: str | None = None,
        code: int,
        stopped: bool,
        output_dir: Path,
        log_path: Path,
    ) -> dict[str, Any]:
        """Close the run log: outcome, errors, QC; written whatever the outcome."""
        store = MemoryStore()
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines() if log_path.exists() else []
        run.update(
            finished_at=datetime.now().isoformat(timespec="seconds"),
            returncode=code,
            log=str(log_path),
            summary_line=next((line.strip() for line in reversed(lines) if "Batch Complete" in line), None),
            errors=[line.strip() for line in lines if line.strip().startswith("Error")][:5],
        )
        if stopped:
            run["outcome"] = "stopped"
        elif code != 0:
            run["outcome"] = "failed"
        else:
            try:
                metrics = measure_qc(output_dir, run["stages"])
            except Exception as exc:  # noqa: BLE001 - an unmeasurable output fails the thresholds below
                metrics = {}
                run["qc_error"] = f"{type(exc).__name__}: {exc}"
            run["qc"] = {"metrics": metrics}
            run["qc_failures"] = qc_failures(metrics, run["stages"], store.config()["qc"])
            run["outcome"] = "qc_fail" if run["qc_failures"] else "ok"
        report: dict[str, Any] = {"run_id": run["run_id"], "outcome": run["outcome"]}
        if run.get("qc"):
            report["qc_metrics"] = run["qc"]["metrics"]
        if run.get("qc_failures"):
            report["qc_failures"] = run["qc_failures"]
        if run.get("recipe"):
            report["recipe"] = run["recipe"]
        try:
            store.record_run(run, params_text, files_text)
        except OSError as exc:
            logger.warning("Could not log run %s in %s: %s", run["run_id"], store.root, exc)
            report["memory_error"] = f"The run was not logged ({exc}); it cannot become a recipe."
        return report

    def _first_input(self) -> str | None:
        params = self.session.current_params()
        if params.get("input_mode") == "CSV File of Paths":
            source = params.get("file_list_csv") or params.get("raw")
            if source and Path(source).is_file():
                frame = pd.read_csv(source, dtype=str, keep_default_na=False)
                for column in ("scene_path", "path", "file_path", "input_path", "File Path"):
                    if column in frame.columns and len(frame):
                        return str(frame.iloc[0][column])
            return None
        return params.get("raw") or None

    def _dataset_csv(
        self, *, name: str, max_files: int | None = None, timepoints: str | None = None, scene: str | None = None
    ) -> Path:
        """Materialize the project's input as the dataset CSV ``bfs batch`` reads, optionally cut down to a trial subset."""
        params = self.session.current_params()
        if params.get("input_mode") == "CSV File of Paths":
            source = params.get("file_list_csv") or params.get("raw") or ""
            if not source or not Path(source).is_file():
                raise ValueError("The project is in file-list mode but file_list_csv does not point at a CSV.")
            frame = pd.read_csv(source, dtype=str, keep_default_na=False)
            if "File Path" in frame.columns and "path" not in frame.columns:
                frame = frame.rename(columns={"File Path": "path"})
            if "selected" in frame.columns:
                frame = frame[frame["selected"].str.strip().str.lower().isin(_TRUE)]
        else:
            raw = params.get("raw", "")
            if not raw:
                raise ValueError(
                    "The project has no input (raw is empty). Propose raw first and have the user apply it."
                )
            frame = pd.DataFrame({"path": [raw]})
        if frame.empty:
            raise ValueError("The input has no selected files.")
        if max_files:
            frame = frame.head(max(1, int(max_files)))
        if timepoints:
            match = re.fullmatch(r"\s*(\d+)\s*(?:-\s*(\d+))?\s*", timepoints)
            if match is None:
                raise ValueError(f"timepoints must look like '1-3' or '2' (1-based, inclusive); got {timepoints!r}.")
            start = int(match.group(1))
            frame = frame.assign(tp_start=str(start), tp_end=str(int(match.group(2) or start)))
        if scene is not None:
            frame = frame.assign(scene=str(scene))
        out = self.session.state_dir / f"dataset_{name}.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(out, index=False)
        return out

    def _start(self, kind: str, work: Callable[[JobState], dict[str, Any]]) -> JobState:
        return start_job(
            JOB_STAGES[kind], self.project_root, work, on_complete=_refresh_completed_stages if kind == "run" else None
        )

    def _run_subprocess(
        self,
        job: JobState,
        argv: list[str],
        log_path: Path,
        *,
        stages: Sequence[str],
        env_extra: dict[str, str] | None = None,
    ) -> int:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8", **(env_extra or {})}
        if job.stop_requested:
            return -1
        with open(log_path, "w", encoding="utf-8") as log:
            log.write(" ".join(argv) + "\n")
            proc = subprocess.Popen(
                argv,
                # Its own process group, so a stop reaches the processes bfs batch starts in turn.
                start_new_session=os.name != "nt",
                creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) if os.name == "nt" else 0,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                errors="replace",
                cwd=self.project_root,
                env=env,
            )
            with self._procs_lock:
                self._procs[job.key] = proc
            # stop() sets the flag before it looks the process up, so a stop that found nothing
            # registered yet is seen here.
            if job.stop_requested:
                _terminate_tree(proc)
            try:
                assert proc.stdout is not None
                for line in proc.stdout:
                    log.write(line)
                    text = line.rstrip()
                    if not text:
                        continue
                    job.update(current=text[:200])
                    job.log("error" if "error" in text.lower() else "info", text[:300])
                code = proc.wait()
            finally:
                with self._procs_lock:
                    self._procs.pop(job.key, None)
        if code == 0:
            job.update(completed=len(stages))
        return code

    def _wait_and_report(self, job: JobState, wait_seconds: int, *, log_lines: int = 15) -> dict[str, Any]:
        deadline = time.monotonic() + max(0, min(int(wait_seconds), MAX_WAIT_SECONDS))
        while job.is_active and time.monotonic() < deadline:
            time.sleep(1.0)
        return {"ok": True, **self._job_view(job, log_lines=log_lines)}

    @staticmethod
    def _job_view(job: JobState, *, log_lines: int) -> dict[str, Any]:
        view: dict[str, Any] = {
            "job": next((k for k, v in JOB_STAGES.items() if v == job.stage), job.stage),
            "status": job.status,
            "progress": f"{job.completed}/{job.total}",
            "current": job.current,
            "elapsed_seconds": round(job.elapsed()),
            "log_tail": [m.text for m in job.messages()[-max(0, log_lines) :]],
        }
        if not job.is_active:
            view["result"] = job.result
            if job.error:
                view["error"] = job.error
        return view


__all__ = ["JOB_STAGES", "PARAM_STAGE_PAGES", "AssistantTools", "ParamChange", "coerce_param_value", "param_kind"]
