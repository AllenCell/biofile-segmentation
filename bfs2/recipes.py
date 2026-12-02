"""Recipes: dataset fingerprints, run logs, validated settings, presets and run provenance.

Claude does not learn between sessions. BFS2 keeps what worked on disk and puts the
relevant part back into each request. Python, not Claude, decides what counts:

* every pipeline run Claude starts is logged with its outcome (``ok``, ``failed``,
  ``qc_fail``, ``stopped``), whether or not Claude asks;
* a recipe can only be made from a run whose outcome is ``ok`` and is saved as a
  ``candidate``; only the user can mark it ``validated`` (Claude window, Recipes),
  and only if its run still passes the QC thresholds in ``config.json``;
* a recipe recorded in another environment (BFS2 version, GPU, Cellpose, a custom
  model file) is returned with a warning naming each difference, never hidden.

Layout under :func:`memory_root` (``BFS_MEMORY_DIR``, default ``~/.bfs/memory``)::

    config.json                  match tolerances and QC thresholds (defaults written on first use)
    index.md                     one line per recipe, rewritten on every recipe change
    recipes/<recipe_id>.json     fingerprint, environment, status, notes, source run
    recipes/<recipe_id>.csv      the processing parameters
    runs/<YYYY-MM-DD>/<run_id>.json and .csv   run log and its parameters
    runs/<YYYY-MM-DD>/<run_id>.files.csv       the file list the run read (runs the assistant starts)
    known_bad.jsonl              settings that failed, with the reason

Recipes shipped with BFS2 live in :func:`library_root` (``bfs2/recipe_library``), read-only,
one folder per workflow guide::

    <recipe_id>/recipe.json          status (draft or validated), revision, dataset URIs, evidence, guide,
                                     and the author's reviewed guidance (sent to the assistant with the recipe)
    <recipe_id>/params.csv           the processing settings
    <recipe_id>/example_params.csv   the example dataset's own settings (channels, calibration, crops)
    <recipe_id>/file_list.csv        one scene of the example, as s3:// or https:// URLs: the test run
    <recipe_id>/file_list_full.csv   every scene and timepoint of the example files, in the same columns

A shipped recipe is found, applied and counted like the user's own; ``bfs recipes export`` writes
one from a recipe the user validated, and ``bfs recipes prepare`` makes a project from one with both
file lists, so a reader tests the settings on one scene and then runs them on all of them.

Plain files replaced atomically: the store may live on an SMB share, where SQLite
locking is unreliable. Validation counts are derived from the run logs, never
stored, so two workstations logging runs at once cannot lose each other's counts.
"""

from __future__ import annotations

import copy
import functools
import hashlib
import importlib.metadata
import json
import logging
import os
import re
import socket
import subprocess
import time
import uuid
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from bfs2.config._default_params import DEFAULT_PARAMS
from bfs2.config.params_io import load_params_csv
from bfs2.config.stages import PIPELINE_STAGES
from bfs2.utils.path_utils import atomic_replace

logger = logging.getLogger(__name__)

MEMORY_ENV = "BFS_MEMORY_DIR"
#: Overrides where shipped recipes are read from (tests, and a checkout exporting into its own tree).
LIBRARY_ENV = "BFS_RECIPE_LIBRARY"

#: Registry stages a recipe carries. Paths, channel roles (io), calibration (metadata), crop
#: boxes, pipeline toggles, packaging and display settings belong to a dataset or a run: they are
#: set from each dataset, never copied from another.
RECIPE_STAGES = frozenset(
    {"load_data", "preprocessing", "denoise", "segment", "features", "classification", "track", "plugins"}
)
#: A plugin's own settings are ``plugin_<id>_<key>`` rows the plugin registers, not the registry; a
#: recipe whose stages include ``plugins`` carries them with ``plugin_selected``.
PLUGIN_PARAM_PREFIX = "plugin_"
#: The crop box a run detected or froze belongs to that dataset.
DATASET_PARAMS = frozenset(
    {"crop_z_min", "crop_z_max", "crop_y_min", "crop_y_max", "crop_x_min", "crop_x_max", "crop_timepoint"}
)
#: Parameters whose value may name a weights file; its size and date are part of the environment.
MODEL_PARAMS = ("seg_model_nuc", "seg_model_cyto")

DEFAULT_CONFIG: dict[str, Any] = {
    # Largest relative difference for a strong match, per fingerprint key.
    "match_tolerance": {"voxel_xy_um": 0.03, "voxel_z_um": 0.05, "shape_z": 0.25, "shape_yx": 0.1, "interval_s": 0.25},
    # A run is qc_fail when a metric of a stage it ran falls outside [min, max]. Placeholders: set them for your data.
    "qc": {"segment": {"num_objects": {"min": 1}}},
    # A validated recipe becomes a preset (GUI Pipeline page, `bfs presets`) once it has this record.
    "preset": {"min_runs_ok": 2, "max_runs_failed": 0},
}
#: Masks read (evenly spaced) to measure segmentation QC; a full run can hold hundreds.
QC_MASKS = 40

RUN_OUTCOMES = ("ok", "failed", "qc_fail", "stopped")
RECIPE_STATUSES = ("candidate", "validated", "retired")
#: A shipped recipe is a ``draft`` (starter settings bound to its example dataset, not yet run to a
#: validated result) until ``bfs recipes export`` replaces it with a validated recipe and its evidence.
SHIPPED_STATUSES = ("draft", "validated")
#: The parameter that names the recipe a parameters file came from; OME-Zarr provenance reads it.
RECIPE_PARAM = "recipe_id"
#: Set by the assistant for the ``bfs batch`` it starts, so the outputs name the logged run.
RUN_ID_ENV = "BFS_RUN_ID"
#: Settings that name this machine's project; never shipped, always set by ``prepare_project``.
PROJECT_PARAMS = frozenset({"project_root", "file_list_csv", RECIPE_PARAM})
#: A shipped recipe's list of every scene and timepoint of its example; ``file_list.csv`` holds one scene.
FULL_FILE_LIST = "file_list_full.csv"
#: A named extra example (``dataset.examples``) is prepared as its own project under this folder.
EXAMPLES_DIR = "examples"
_EXAMPLE_NAME = re.compile(r"[a-z0-9][a-z0-9-]*")
_URL = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")
#: What a shipped example's inputs may be: storage a reader can fetch from anywhere.
_FETCHABLE = re.compile(r"^(s3|gs|https?)://", re.IGNORECASE)
#: Longest guidance entry: a note's limit (``MAX_NOTE_CHARS``), since entries are copied from notes.
MAX_GUIDANCE_CHARS = 500
#: What separates a path from the prose around it: "(C:\data)," and "[input](/data/x.nd2)" both name a path.
_PROSE_SEPARATORS = re.compile(r"[\s()\[\]{}<>\"'`,;=]+")


def memory_root() -> Path:
    configured = os.environ.get(MEMORY_ENV, "").strip()
    return Path(configured).expanduser() if configured else Path.home() / ".bfs" / "memory"


def library_root() -> Path:
    """Where shipped recipes live: ``bfs2/recipe_library/<recipe_id>/`` unless ``BFS_RECIPE_LIBRARY`` says otherwise."""
    configured = os.environ.get(LIBRARY_ENV, "").strip()
    return Path(configured).expanduser() if configured else Path(__file__).resolve().parent / "recipe_library"


def is_local_path(value: str) -> bool:
    """True for an absolute path on this machine (``/data``, ``C:\\data``, ``\\\\server\\share``, ``~``);
    False for URLs (``s3://``, ``https://``), relative names and empty values."""
    text = str(value).strip()
    if not text:
        return False
    if text.lower().startswith("file:") or re.match(r"^[A-Za-z]:", text):
        return True  # file:// URLs and drive letters (C:\\, C:/, C://) name this machine's disk
    if _URL.match(text):
        return False
    return text.startswith(("/", "\\", "~"))


def model_setting_problem(value: str) -> str | None:
    """Why a :data:`MODEL_PARAMS` value would not load on another machine, or None.

    Empty and Cellpose's built-in names load anywhere, and segmentation downloads a weights URL
    (``https://``, ``http://`` or ``s3://``, optionally ``#sha256=``-pinned). Any other value names
    a file on this machine, extensionless or not; a URL carrying a user name or password, or a
    presigned one, would ship credentials (and a presigned one expires).
    """
    from urllib.parse import urlsplit

    from bfs2.segmentation.model_urls import is_model_url, is_presigned, parse_model_url
    from bfs2.training.trainer import builtin_cellpose_model_names

    text = str(value).strip()
    if not text:
        return None
    if is_model_url(text):
        try:
            parse_model_url(text)
        except ValueError as exc:
            return str(exc)
        if "@" in urlsplit(text).netloc:
            return "its URL carries a user name or password: ship a URL a reader can fetch without them"
        if is_presigned(text):
            return "it is a presigned URL, which expires and carries credentials: ship the object's plain URL"
        return None
    builtins = builtin_cellpose_model_names()
    if text in builtins:
        return None
    return (
        f"{text!r} is not a Cellpose built-in ({', '.join(builtins)}), so it names a weights file on this "
        "machine: upload it and set its https:// or s3:// URL"
    )


def guidance_problem(entry: str) -> str | None:
    """Why ``entry`` cannot ship as a recipe's guidance, else None: it is too long or names a path on this machine."""
    if len(entry) > MAX_GUIDANCE_CHARS:
        return f"is {len(entry)} characters, over the limit of {MAX_GUIDANCE_CHARS}"
    for word in _PROSE_SEPARATORS.split(entry):
        candidate = word.strip(".:!?")  # "the parameters file:" ends a phrase; it is not a file: URL
        # Labels glued on by colons hide a path ("raw:path:/home/a.nd2"), so try the text after each colon in turn.
        while candidate:
            # "~8 um" means about 8 um and a lone "/" separates two words: neither names a file.
            if len(candidate) > 1 and is_local_path(candidate) and not re.fullmatch(r"~[^/\\]*", candidate):
                return f"names {candidate!r}, a path on this machine"
            if _URL.match(candidate):
                break  # s3:// and https:// name storage a reader can fetch; the colon after a scheme is no label
            candidate = candidate.partition(":")[2]
    return None


def _list_rows(text: str) -> list[dict[str, str]]:
    import csv
    import io

    return list(csv.DictReader(io.StringIO(text)))


def row_covers(full: dict[str, str], test: dict[str, str]) -> bool:
    """Whether a full-list row holds a test-list row: the same file and every other column the test row
    has, the same scene (a row naming none reads every scene, so a full row naming none holds any test
    scene), and the test's frames within the full row's (a blank bound is open, so a test may stop early)."""
    frames = ("tp_start", "tp_end")
    scenes = ("scene", "scene_index")
    if any(full.get(k) != v for k, v in test.items() if k not in frames + scenes):
        return False
    if any(full.get(k) for k in scenes) and any((full.get(k) or "") != (test.get(k) or "") for k in scenes):
        return False

    def bound(row: dict[str, str], key: str) -> int | None:
        return int(float(row[key])) if row.get(key) else None

    f0, f1, t0, t1 = bound(full, "tp_start"), bound(full, "tp_end"), bound(test, "tp_start"), bound(test, "tp_end")
    return (f0 is None or (t0 is not None and f0 <= t0)) and (f1 is None or (t1 is not None and t1 <= f1))


def _list_inputs(path: Path) -> list[str]:
    """The distinct input files a file list names, in list order."""
    import csv

    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        columns = reader.fieldnames or []
    column = next((c for c in ("scene_path", "path", "file_path", "input_path") if c in columns), None)
    if column is None:
        raise RecipeRefused(f"{path} has no path column.")
    return list(dict.fromkeys(row[column].strip() for row in rows if row[column].strip()))


def shipped_guidance(recipe: dict[str, Any]) -> list[str]:
    """A recipe's guidance when it ships with BFS2; a user's own recipe has none, even one edited to hold some."""
    return list(recipe.get("guidance") or []) if recipe.get("source") == "shipped" else []


def recipe_param_names() -> frozenset[str]:
    """Registered parameters a recipe sets when applied."""
    return frozenset(
        r["Parameter"] for r in DEFAULT_PARAMS if r["Stage"] in RECIPE_STAGES and r["Parameter"] not in DATASET_PARAMS
    )


#: A plugin setting with one of these suffixes names a file of the project the run happened in (a
#: predictions CSV, a centroid table, a labels folder); carried into another project it would make the
#: plugin read the previous project's data, so it is an input, not a recipe setting.
PLUGIN_INPUT_SUFFIXES = ("_file", "_path", "_dir", "_folder")


def is_plugin_input(name: str) -> bool:
    """Whether ``name`` is a plugin's input file (see :data:`PLUGIN_INPUT_SUFFIXES`): neither a recipe
    setting nor an example setting, it stays with the project it was set in."""
    return name.startswith(PLUGIN_PARAM_PREFIX) and name.endswith(PLUGIN_INPUT_SUFFIXES)


def is_recipe_param(name: str) -> bool:
    """Whether a recipe carries ``name``: a registered method setting, or a plugin's own setting
    (not a plugin's input file)."""
    if name in recipe_param_names():
        return True
    return name.startswith(PLUGIN_PARAM_PREFIX) and not is_plugin_input(name)


def recipe_differences(recipe_params: dict[str, str], current: dict[str, Any]) -> dict[str, tuple[str, str]]:
    """Recipe settings whose value differs from ``current``: name -> (recipe value, current value).

    A setting missing from ``current`` counts at its registry default, as BFS2 runs it.
    """
    defaults = {r["Parameter"]: r["Value"] for r in DEFAULT_PARAMS}
    differences = {}
    for name in sorted(recipe_params):
        if not is_recipe_param(name):
            continue
        now = str(current[name]) if name in current else defaults.get(name, "")
        if recipe_params[name] != now:
            differences[name] = (recipe_params[name], now)
    return differences


def run_provenance(params: dict[str, Any], store: MemoryStore | None = None) -> dict[str, Any]:
    """What produced a run's outputs, for the OME-Zarr ``bfs`` block: a digest of the parameters, the
    recipe they came from with any setting changed since, and the logged run when the assistant started it."""
    canonical = json.dumps(sorted((str(k), str(v)) for k, v in params.items()))
    block: dict[str, Any] = {"params_sha256": params_digest(canonical)}
    run_id = os.environ.get(RUN_ID_ENV, "").strip()
    if run_id:
        block["run_id"] = run_id
    recipe_id = str(params.get(RECIPE_PARAM) or "").strip()
    if recipe_id:
        block["recipe_id"] = recipe_id
        store = store or MemoryStore()
        try:
            path = store.recipe_csv_path(recipe_id)
            block["recipe_sha256"] = params_digest(path.read_text(encoding="utf-8"))
            block["recipe_modified_params"] = sorted(recipe_differences(store.recipe_params(recipe_id), params))
        except (OSError, ValueError):
            block["recipe_found"] = False
    return block


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8", newline="\n")
        # Retries while another handle briefly holds the destination (a reader, or a virus scanner),
        # which fails a plain os.replace on Windows with WinError 5.
        atomic_replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        logger.warning("Skipping unreadable memory file %s: %s", path, exc)
        return None
    return data if isinstance(data, dict) else None


def host_tag(host: str | None = None) -> str:
    """This machine's tag in run ids: 8 hex digits of a hash of its name, never the name itself.

    Run ids travel: an exported recipe ships its source and evidence run ids, so a raw host name ended up in
    every published recipe. The tag still tells two machines' runs apart.
    """
    name = re.sub(r"[^A-Za-z0-9-]+", "", socket.gethostname() if host is None else host)[:16] or "host"
    return hashlib.sha256(name.encode("utf-8")).hexdigest()[:8]


_RUN_ID = re.compile(r"(\d{8}-\d{6})-(.+)-([0-9a-f]{4})")


def public_run_id(run_id: str) -> str:
    """The id an export ships for local run ``run_id``: its machine part replaced by a hash of it.

    Always hashed, whatever the machine part holds: ids made before :func:`host_tag` carry the host name, and
    one cannot be told from a tag by looking at it (a host may be named like a tag). So a shipped id is
    compared with the public form of a local id, never with the local id itself. Anything not shaped like a
    run id is returned unchanged.
    """
    m = _RUN_ID.fullmatch(run_id or "")
    return run_id if m is None else f"{m.group(1)}-{host_tag(m.group(2))}-{m.group(3)}"


def public_approver(approved_by: str | None) -> str | None:
    """The approver without the ``@host`` an older promote recorded."""
    return approved_by.split("@", 1)[0] if approved_by else approved_by


def _run_folder(root: Path, run_id: str) -> Path:
    """``runs/<YYYY-MM-DD>``, from the date a run id starts with."""
    if not re.fullmatch(r"\d{8}-\d{6}-[A-Za-z0-9-]+", run_id or ""):
        raise ValueError(f"Unknown run {run_id!r}.")
    return root / "runs" / f"{run_id[:4]}-{run_id[4:6]}-{run_id[6:8]}"


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9_-]+", "_", text.lower()).strip("_")[:60]


# ---------------------------------------------------------------------- fingerprint
def fingerprint_from_metadata(meta: Any) -> dict[str, Any]:
    """What identifies a kind of data, from file metadata only (no pixels are read).

    BFS2 does not read the objective, the instrument or the bit depth yet
    (``_extract_microscope_info`` is a stub), so channel names, voxel size and stack
    shape stand in for them; ``objective`` is kept for when it is.
    """
    dims = str(meta.dims).upper()
    shape = list(meta.shape)

    def size(axis: str) -> int | None:
        return int(shape[dims.index(axis)]) if axis in dims and len(shape) == len(dims) else None

    objective = f"{meta.objective_mag:g}x/{meta.objective_na:g}" if meta.objective_mag and meta.objective_na else None
    return {
        "file_type": meta.file_type,
        "n_channels": int(meta.n_channels),
        "channels": [str(c) for c in meta.channel_names],
        "voxel_um": [meta.voxel_size_z_um, meta.voxel_size_y_um, meta.voxel_size_x_um],
        "shape_zyx": [size("Z"), size("Y"), size("X")],
        "interval_s": meta.time_interval_ms / 1000 if meta.time_interval_ms else None,
        "objective": objective,
    }


def describe_fingerprint(fp: dict[str, Any]) -> str:
    channels = ", ".join(fp.get("channels") or []) or "unnamed"
    z, y, x = fp.get("voxel_um") or [None, None, None]
    shape = "x".join(str(s) for s in fp.get("shape_zyx") or [] if s)
    parts = [f"{fp.get('n_channels')} ch ({channels})", f"voxel {z:g}x{y:g}x{x:g} um" if z and x else "voxel unknown"]
    if shape:
        parts.append(f"ZYX {shape}")
    if fp.get("interval_s"):
        parts.append(f"every {fp['interval_s']:g} s")
    return " | ".join(parts)


def _relative(a: float, b: float) -> float:
    return abs(a - b) / max(abs(a), abs(b)) if max(abs(a), abs(b)) else 0.0


def compare_fingerprints(recipe: dict[str, Any], data: dict[str, Any], tolerance: dict[str, float]) -> dict[str, Any]:
    """``strong`` when everything agrees within tolerance, ``weak`` when it is the same kind of
    acquisition with differences (each named), ``none`` when the channel count or objective differs."""
    if recipe.get("n_channels") != data.get("n_channels"):
        return {
            "confidence": "none",
            "differences": [f"{recipe.get('n_channels')} channels in the recipe, {data.get('n_channels')} here"],
            "distance": 1.0,
        }
    if recipe.get("objective") and data.get("objective") and recipe["objective"] != data["objective"]:
        return {
            "confidence": "none",
            "differences": [f"objective {recipe['objective']} in the recipe, {data['objective']} here"],
            "distance": 1.0,
        }
    differences: list[str] = []
    if recipe.get("channels") != data.get("channels"):
        differences.append(f"channel names {recipe.get('channels')} in the recipe, {data.get('channels')} here")
    if recipe.get("file_type") != data.get("file_type"):
        differences.append(f"file type {recipe.get('file_type')} in the recipe, {data.get('file_type')} here")
    rz, ry, rx = recipe.get("voxel_um") or [None] * 3
    dz, dy, dx = data.get("voxel_um") or [None] * 3
    sz_r, sy_r, sx_r = recipe.get("shape_zyx") or [None] * 3
    sz_d, sy_d, sx_d = data.get("shape_zyx") or [None] * 3
    numeric = [
        ("voxel_xy_um", "XY voxel size (um)", rx, dx),
        ("voxel_xy_um", "Y voxel size (um)", ry, dy),
        ("voxel_z_um", "Z step (um)", rz, dz),
        ("shape_z", "Z slices", sz_r, sz_d),
        ("shape_yx", "Y pixels", sy_r, sy_d),
        ("shape_yx", "X pixels", sx_r, sx_d),
        ("interval_s", "frame interval (s)", recipe.get("interval_s"), data.get("interval_s")),
    ]
    distance = 0.0
    for key, label, a, b in numeric:
        if a is None and b is None:
            continue
        if a is None or b is None:
            differences.append(f"{label} is known on only one side ({a} in the recipe, {b} here)")
            continue
        rel = _relative(float(a), float(b))
        distance = max(distance, rel)
        if rel > tolerance.get(key, 0.0):
            differences.append(f"{label} {a:g} in the recipe, {b:g} here")
    return {"confidence": "weak" if differences else "strong", "differences": differences, "distance": distance}


# ---------------------------------------------------------------------- environment
@functools.cache
def _gpu_name() -> str | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    names = [line.strip() for line in out.stdout.splitlines() if line.strip()]
    return " + ".join(names) if out.returncode == 0 and names else None


@functools.cache
def _git_commit() -> str | None:
    repo = Path(__file__).resolve().parents[1]
    if not (repo / ".git").exists():
        return None
    try:
        out = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return (out.stdout.strip() or None) if out.returncode == 0 else None


def _version(dist: str) -> str | None:
    try:
        return importlib.metadata.version(dist)
    except importlib.metadata.PackageNotFoundError:
        return None


def _file_identity(path: Path) -> dict[str, Any] | None:
    try:
        stat = path.stat()
    except OSError:
        return None
    return {"size": stat.st_size, "modified": datetime.fromtimestamp(stat.st_mtime).isoformat(timespec="seconds")}


def current_env(params: dict[str, str]) -> dict[str, Any]:
    """The software, GPU and custom model files a run uses."""
    from bfs2 import __version__

    models = {}
    for name in MODEL_PARAMS:
        value = (params.get(name) or "").strip()
        if value and Path(value).is_absolute():
            models[value] = _file_identity(Path(value))
    return {
        "bfs_version": __version__,
        "bfs_commit": _git_commit(),
        "gpu": _gpu_name(),
        "cellpose": _version("cellpose"),
        "torch": _version("torch"),
        "tensorrt": _version("tensorrt"),
        "model_files": models,
    }


_ENV_LABELS = {
    "bfs_version": "BFS2 version",
    "bfs_commit": "BFS2 commit",
    "gpu": "GPU",
    "cellpose": "Cellpose version",
    "torch": "PyTorch version",
    "tensorrt": "TensorRT version",
}


def env_changes(recorded: dict[str, Any]) -> list[str]:
    """Each way this machine differs from the environment a recipe last ran in."""
    now = current_env({})
    changes: list[str] = []
    for key, label in _ENV_LABELS.items():
        before, after = recorded.get(key), now.get(key)
        if before and before != after:
            changes.append(f"{label}: {before} when recorded, {after or 'none'} now")
    for path, identity in (recorded.get("model_files") or {}).items():
        here = _file_identity(Path(path))
        if here is None:
            changes.append(f"model file {path} is not found on this machine")
        elif identity and here != identity:
            changes.append(f"model file {path} has changed since the recipe ran (now {here['modified']})")
    return changes


def env_warning(changes: list[str]) -> str | None:
    if not changes:
        return None
    return (
        "Recorded in a different environment ("
        + "; ".join(changes)
        + "). The settings may need some re-optimization: run a small trial and check its QC before a full run."
    )


# ---------------------------------------------------------------------- QC
def measure_qc(output_dir: Path, stages: Sequence[str]) -> dict[str, dict[str, float]]:
    """Metrics of a run's outputs: segmentation objects per mask (up to ``QC_MASKS`` evenly spaced
    masks) and the features table's rows and columns."""
    metrics: dict[str, dict[str, float]] = {}
    seg_root = output_dir / "segmented"
    if "segment" in stages and seg_root.is_dir():
        masks = sorted(seg_root.rglob("*_cp_masks.tif"))
        if masks:
            import tifffile

            from bfs2.utils.xp import get_array_module

            xp = get_array_module("numpy")
            if len(masks) > QC_MASKS:
                masks_read = [masks[round(i * (len(masks) - 1) / (QC_MASKS - 1))] for i in range(QC_MASKS)]
            else:
                masks_read = masks
            counts = [int((xp.unique(tifffile.imread(str(m))) != 0).sum()) for m in masks_read]
            metrics["segment"] = {
                "num_objects": sum(counts) / len(counts),
                "zero_object_masks": float(sum(1 for c in counts if c == 0)),
                "masks_measured": float(len(counts)),
                "masks_total": float(len(masks)),
            }
    if "features" in stages:
        from bfs2.tuning.metrics import MetricError, score_output

        try:
            metrics["features"] = score_output("features", output_dir)[1]
        except MetricError:
            pass
    return metrics


def qc_failures(metrics: dict[str, dict[str, float]], stages: Sequence[str], thresholds: dict[str, Any]) -> list[str]:
    """Every threshold a run misses, for the stages it ran. A metric that was not measured fails."""
    failures: list[str] = []
    for stage, rules in thresholds.items():
        if stage not in stages:
            continue
        measured = metrics.get(stage)
        for metric, bounds in rules.items():
            value = None if measured is None else measured.get(metric)
            if value is None:
                failures.append(f"{stage} {metric}: not measured (no {stage} output found)")
            elif "min" in bounds and value < bounds["min"]:
                failures.append(f"{stage} {metric} = {value:g}, below the minimum {bounds['min']:g}")
            elif "max" in bounds and value > bounds["max"]:
                failures.append(f"{stage} {metric} = {value:g}, above the maximum {bounds['max']:g}")
    return failures


# ---------------------------------------------------------------------- store
class RecipeRefused(ValueError):
    """A recipe cannot be created or promoted; the message says why."""


class MemoryStore:
    """Run logs, recipes and known-bad settings under one root folder."""

    def __init__(self, root: Path | str | None = None, library: Path | str | None = None) -> None:
        self.root = Path(root) if root else memory_root()
        #: Recipes shipped with BFS2: read-only, found and applied like the user's own.
        self.library = Path(library) if library else library_root()

    # -------------------------------------------------------------- config
    def config(self) -> dict[str, Any]:
        """Defaults overlaid with ``config.json``; reading never writes."""
        merged = copy.deepcopy(DEFAULT_CONFIG)
        path = self.root / "config.json"
        if path.exists():
            data = _read_json(path)
            for key in ("match_tolerance", "qc", "preset"):
                if data and isinstance(data.get(key), dict):
                    if key == "qc":
                        merged[key] = data[key]
                    else:
                        merged[key].update(data[key])
        return merged

    def _ensure_config(self) -> None:
        path = self.root / "config.json"
        if not path.exists():
            _atomic_write(path, json.dumps(DEFAULT_CONFIG, indent=2) + "\n")

    # -------------------------------------------------------------- runs
    @staticmethod
    def new_run_id() -> str:
        return f"{datetime.now():%Y%m%d-%H%M%S}-{host_tag()}-{uuid.uuid4().hex[:4]}"

    def record_run(self, run: dict[str, Any], params_text: str, files_text: str | None = None) -> Path:
        """Write a run log, the parameters it ran with and, when given, the file list it ran on."""
        self._ensure_config()
        folder = _run_folder(self.root, run["run_id"])
        _atomic_write(folder / f"{run['run_id']}.csv", params_text)
        if files_text is not None:
            _atomic_write(folder / f"{run['run_id']}.files.csv", files_text)
        path = folder / f"{run['run_id']}.json"
        _atomic_write(path, json.dumps(run, indent=1, default=str) + "\n")
        return path

    def runs(self) -> list[dict[str, Any]]:
        folder = self.root / "runs"
        found = (_read_json(p) for p in sorted(folder.glob("*/*.json"))) if folder.is_dir() else iter(())
        return [r for r in found if r and r.get("run_id")]

    def get_run(self, run_id: str) -> dict[str, Any]:
        run = _read_json(_run_folder(self.root, run_id) / f"{run_id}.json")
        if run is None:
            raise ValueError(f"No run {run_id} in {self.root / 'runs'}.")
        return run

    def run_params(self, run_id: str) -> dict[str, str]:
        return load_params_csv(_run_folder(self.root, run_id) / f"{run_id}.csv")

    # -------------------------------------------------------------- recipes
    def _recipe_path(self, recipe_id: str) -> Path:
        if not re.fullmatch(r"[a-z0-9_-]+", recipe_id or ""):
            raise ValueError(f"Unknown recipe {recipe_id!r}.")
        return self.root / "recipes" / f"{recipe_id}.json"

    def _shipped(self, recipe_id: str) -> dict[str, Any] | None:
        self._recipe_path(recipe_id)  # validates the id
        path = self.library / recipe_id / "recipe.json"
        recipe = _read_json(path) if path.is_file() else None
        if recipe is None:
            return None
        return {**recipe, "recipe_id": recipe_id, "source": "shipped"}

    def shipped(self, recipe_id: str) -> dict[str, Any]:
        """The shipped recipe ``recipe_id``, even when one of the user's recipes has the same id."""
        recipe = self._shipped(recipe_id)
        if recipe is None:
            raise RecipeRefused(f"{recipe_id} is not a shipped recipe; `bfs recipes list` shows them.")
        return recipe

    def shipped_examples(self, recipe_id: str) -> list[dict[str, Any]]:
        """A shipped recipe's named extra examples (``recipe.json`` ``dataset.examples``), each
        ``{"name", "description", "file_list", "settings"?, "stages"?}``: another dataset the same
        settings run on, with ``settings`` naming a CSV of overrides (channels, calibration, ROI
        channel) that apply to that example only. Refused unless every name is a unique lowercase id,
        every file it names is a plain file in the recipe's folder and its stages, when it lists any,
        are a list of pipeline stages."""
        recipe = self.shipped(recipe_id)
        folder = self.library / recipe_id
        examples = list((recipe.get("dataset") or {}).get("examples") or [])
        names: set[str] = set()
        for example in examples:
            name = str(example.get("name", ""))
            if not _EXAMPLE_NAME.fullmatch(name) or name in names:
                raise RecipeRefused(f"{recipe_id}: example name {name!r} is not a unique lowercase id.")
            names.add(name)
            for key in ("file_list", "settings"):
                value = str(example.get(key) or "")
                if key == "settings" and not value:
                    continue
                if Path(value).name != value or not (folder / value).is_file():
                    raise RecipeRefused(f"{recipe_id}: example {name} names {key} {value!r}, not a file in {folder}.")
            stages = example.get("stages")
            if stages and (not isinstance(stages, list) or not set(stages) <= set(PIPELINE_STAGES)):
                raise RecipeRefused(
                    f"{recipe_id} example {name}: stages {stages!r} are not a list of {', '.join(PIPELINE_STAGES)}."
                )
        return examples

    def example_inputs(self, recipe_id: str, *, full: bool = False, example: str | None = None) -> list[str]:
        """The distinct input files of a shipped recipe's example, in list order: those of its one-scene
        ``file_list.csv``, with ``full`` those of ``file_list_full.csv`` (every scene and timepoint), or
        those of the named extra ``example``."""
        self.shipped(recipe_id)
        name = FULL_FILE_LIST if full else "file_list.csv"
        if example is not None:
            found = [e for e in self.shipped_examples(recipe_id) if e["name"] == example]
            if not found:
                raise RecipeRefused(f"{recipe_id} has no example {example!r}; `bfs recipes list` shows them.")
            name = found[0]["file_list"]
        path = self.library / recipe_id / name
        if not path.is_file():
            raise RecipeRefused(f"{recipe_id} ships no {path.name}.")
        return _list_inputs(path)

    def shipped_recipes(self) -> list[dict[str, Any]]:
        if not self.library.is_dir():
            return []
        found = (self._shipped(d.name) for d in sorted(self.library.iterdir()) if re.fullmatch(r"[a-z0-9_-]+", d.name))
        return [r for r in found if r]

    def recipes(self) -> list[dict[str, Any]]:
        """The user's recipes, then shipped ones (a user's recipe of the same id takes precedence)."""
        folder = self.root / "recipes"
        found = (_read_json(p) for p in sorted(folder.glob("*.json"))) if folder.is_dir() else iter(())
        # Where a recipe was read from decides its source, never a "source" its file claims.
        own = [{**r, "source": "own"} for r in found if r and r.get("recipe_id")]
        taken = {r["recipe_id"] for r in own}
        return own + [r for r in self.shipped_recipes() if r["recipe_id"] not in taken]

    def get_recipe(self, recipe_id: str) -> dict[str, Any]:
        own = self._recipe_path(recipe_id)
        if own.exists():
            recipe = _read_json(own)
            if recipe is not None:
                recipe = {**recipe, "source": "own"}  # as in recipes(): the folder decides, not the file
        else:
            recipe = self._shipped(recipe_id)
        if recipe is None:
            raise ValueError(f"No recipe {recipe_id!r}. bfs_find_recipe lists the saved ones.")
        return recipe

    def recipe_csv_path(self, recipe_id: str) -> Path:
        """The parameters file of the user's recipe, or of the shipped one when the user has none."""
        own = self._recipe_path(recipe_id)
        return own.with_suffix(".csv") if own.exists() else self.library / recipe_id / "params.csv"

    def recipe_params(self, recipe_id: str) -> dict[str, str]:
        """A recipe's saved parameters; a missing or empty file is an error, never "no settings"."""
        path = self.recipe_csv_path(recipe_id)
        if not path.is_file():
            raise ValueError(f"Recipe {recipe_id!r} has no parameters file at {path}.")
        params = load_params_csv(path)
        if not params:
            raise ValueError(f"Recipe {recipe_id!r} has an empty parameters file at {path}.")
        return params

    def create_recipe(self, run_id: str, name: str, notes: str = "") -> dict[str, Any]:
        """A ``candidate`` recipe from a run whose outcome is ``ok``; anything else is refused."""
        run = self.get_run(run_id)
        if run.get("outcome") != "ok":
            detail = "; ".join(run.get("qc_failures") or run.get("errors") or []) or run.get("summary_line") or ""
            raise RecipeRefused(
                f"Run {run_id} ended {run.get('outcome')!r}"
                + (f" ({detail})" if detail else "")
                + ": only a run whose outcome is 'ok' can become a recipe."
            )
        if not run.get("fingerprint"):
            raise RecipeRefused(f"Run {run_id} has no dataset fingerprint, so a recipe could never be matched to it.")
        base = _slug(name) or f"recipe_{run_id[:8]}"
        recipe_id, n = base, 1
        while self._recipe_path(recipe_id).exists() or (self.library / recipe_id).exists():
            n += 1
            recipe_id = f"{base}_{n}"
        params_text = (_run_folder(self.root, run_id) / f"{run_id}.csv").read_text(encoding="utf-8")
        recipe = {
            "recipe_id": recipe_id,
            "name": name.strip() or recipe_id,
            "status": "candidate",
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "source_run": run_id,
            "fingerprint": run["fingerprint"],
            "env": run.get("env") or {},
            "stages": run.get("stages") or [],
            "notes": notes.strip(),
        }
        path = self._recipe_path(recipe_id)
        _atomic_write(path.with_suffix(".csv"), params_text)
        _atomic_write(path, json.dumps(recipe, indent=1, default=str) + "\n")
        self.write_index()
        return recipe

    def promote(self, recipe_id: str, *, approved_by: str) -> dict[str, Any]:
        """Mark a candidate ``validated`` after the user approved it; its run must still pass QC."""
        recipe = self._own_recipe(recipe_id)
        if recipe.get("status") != "candidate":
            raise RecipeRefused(f"{recipe_id} is {recipe.get('status')}; only a candidate can be validated.")
        run = self.get_run(recipe["source_run"])
        if run.get("outcome") != "ok" or run.get("returncode") != 0:
            raise RecipeRefused(f"Its run {run['run_id']} did not finish with every stage succeeding.")
        failures = qc_failures((run.get("qc") or {}).get("metrics") or {}, run.get("stages") or [], self.config()["qc"])
        if failures:
            raise RecipeRefused("Its run misses the QC thresholds in config.json: " + "; ".join(failures))
        recipe.update(
            status="validated", approved_by=approved_by, approved_at=datetime.now().isoformat(timespec="seconds")
        )
        _atomic_write(self._recipe_path(recipe_id), json.dumps(recipe, indent=1, default=str) + "\n")
        self.write_index()
        return recipe

    def retire(self, recipe_id: str) -> dict[str, Any]:
        recipe = self._own_recipe(recipe_id)
        recipe.update(status="retired", retired_at=datetime.now().isoformat(timespec="seconds"))
        _atomic_write(self._recipe_path(recipe_id), json.dumps(recipe, indent=1, default=str) + "\n")
        self.write_index()
        return recipe

    def _own_recipe(self, recipe_id: str) -> dict[str, Any]:
        recipe = self.get_recipe(recipe_id)
        if recipe.get("source") == "shipped":
            raise RecipeRefused(
                f"{recipe_id} is shipped with BFS2 and read-only here; a new revision comes from "
                "`bfs recipes export` of a recipe you validated."
            )
        return recipe

    @staticmethod
    def _used_runs(recipe: dict[str, Any], runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """The recipe's own run and every run that used it unmodified; for a shipped recipe, less the runs its
        export already counted (on the author's machine they are in the local log too)."""
        shipped = recipe.get("source") == "shipped"
        # Exports write public ids (public_run_id); a library exported before that lists the raw ids. Either form
        # of a local run's id means its export already counted it.
        counted = set(recipe.get("evidence_runs") or []) if shipped else set()
        return [
            r
            for r in runs
            if r["run_id"] not in counted
            and public_run_id(r["run_id"]) not in counted
            and (
                (not shipped and r["run_id"] == recipe.get("source_run"))
                or (
                    (r.get("recipe") or {}).get("recipe_id") == recipe["recipe_id"]
                    # A run whose recipe could not be read cannot show it ran the recipe unchanged.
                    and (r.get("recipe") or {}).get("recipe_found", True)
                    and not (r.get("recipe") or {}).get("modified_params")
                )
            )
        ]

    def validation(self, recipe: dict[str, Any], runs: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        """Counts from the run logs: the recipe's own run plus every run that used it unmodified.
        A shipped recipe adds the runs its author recorded when exporting it."""
        runs = self.runs() if runs is None else runs
        used = self._used_runs(recipe, runs)
        ok = sorted((r for r in used if r.get("outcome") == "ok"), key=lambda r: r.get("finished_at") or "")
        shipped = recipe.get("validation") if recipe.get("source") == "shipped" else None
        shipped = shipped if isinstance(shipped, dict) else {}
        last_ok = (ok[-1].get("finished_at") or "")[:10] if ok else None
        return {
            "n_runs_ok": len(ok) + int(shipped.get("n_runs_ok") or 0),
            "n_runs_failed": sum(1 for r in used if r.get("outcome") == "failed")
            + int(shipped.get("n_runs_failed") or 0),
            "n_runs_qc_fail": sum(1 for r in used if r.get("outcome") == "qc_fail")
            + int(shipped.get("n_runs_qc_fail") or 0),
            "last_ok": max(filter(None, (last_ok, shipped.get("last_ok"))), default=None),
            "last_ok_env": ok[-1].get("env") if ok else shipped.get("last_ok_env") or recipe.get("env"),
        }

    def match(self, fingerprint: dict[str, Any]) -> list[dict[str, Any]]:
        """Recipes that fit a dataset, best first, each with its differences and environment warning."""
        tolerance = self.config()["match_tolerance"]
        runs = self.runs()
        order = {"strong": 0, "weak": 1}
        matches = []
        for recipe in self.recipes():
            if recipe.get("status") == "retired":
                continue
            fit = compare_fingerprints(recipe.get("fingerprint") or {}, fingerprint, tolerance)
            if fit["confidence"] == "none":
                continue
            stats = self.validation(recipe, runs)
            changes = env_changes(stats.pop("last_ok_env") or {})
            matches.append(
                {
                    "recipe_id": recipe["recipe_id"],
                    "name": recipe.get("name"),
                    "status": recipe.get("status"),
                    "source": recipe.get("source", "own"),
                    "confidence": fit["confidence"],
                    "differences": fit["differences"],
                    "validation": stats,
                    "environment_changes": changes,
                    "warning": env_warning(changes),
                    "notes": recipe.get("notes", ""),
                    "guidance": shipped_guidance(recipe),
                    "_rank": (order[fit["confidence"]], recipe.get("status") != "validated", fit["distance"]),
                }
            )
        matches.sort(key=lambda m: m.pop("_rank"))
        return matches

    # -------------------------------------------------------------- presets
    def presets(self) -> list[dict[str, Any]]:
        """Validated recipes with enough successful runs and no failures (``config.json`` ``preset``),
        offered to run without the assistant."""
        rule = self.config()["preset"]
        runs = self.runs()
        found = []
        for recipe in self.recipes():
            if recipe.get("status") != "validated":
                continue
            stats = self.validation(recipe, runs)
            failures = stats["n_runs_failed"] + stats["n_runs_qc_fail"]
            if stats["n_runs_ok"] < rule.get("min_runs_ok", 2) or failures > rule.get("max_runs_failed", 0):
                continue
            changes = env_changes(stats.pop("last_ok_env") or {})
            found.append(
                {
                    "recipe_id": recipe["recipe_id"],
                    "name": recipe.get("name"),
                    "data": describe_fingerprint(recipe.get("fingerprint") or {}),
                    "validation": stats,
                    "environment_changes": changes,
                    "warning": env_warning(changes),
                    "notes": recipe.get("notes", ""),
                }
            )
        return found

    def apply_to_params_csv(self, recipe_id: str, params_csv: Path | str) -> list[str]:
        """Write a recipe's processing settings and its id into a parameters file (with a backup);
        returns the settings that changed. The input, channel roles, calibration and crop box stay."""
        from bfs2.config.params_io import update_params_in_csv

        recipe = self.get_recipe(recipe_id)
        if recipe.get("status") == "retired":
            raise RecipeRefused(f"{recipe_id} is retired.")
        csv = Path(params_csv)
        current = load_params_csv(csv) if csv.exists() else {}
        differences = recipe_differences(self.recipe_params(recipe_id), current)
        updates = {name: value for name, (value, _now) in differences.items()}
        updates[RECIPE_PARAM] = recipe_id
        update_params_in_csv(csv, updates, backup=True)
        return sorted(differences)

    # -------------------------------------------------------------- shipped recipes
    def export(
        self,
        recipe_id: str,
        as_id: str,
        *,
        drop: Sequence[str] = (),
        notes: str | None = None,
        notes_from: Path | str | None = None,
    ) -> Path:
        """Write a recipe the user validated into the shipped library as ``as_id``: its settings
        (``params.csv``), the dataset-specific settings of its source run (``example_params.csv``), the file
        list that run read (``file_list.csv``) and a descriptor with the run's evidence (``recipe.json``).

        Refused unless every input and setting a reader needs can be fetched from another machine:
        a local path in the file list, or in a setting not named in ``drop``, stops the export, and so
        does a model setting other than a built-in name or a weights URL (:func:`model_setting_problem`).

        The descriptor's ``guidance`` keeps the previous revision's and adds the notes of the project
        folder ``notes_from`` (see :func:`_export_guidance`); the author reviews them before committing.
        """
        import pandas as pd

        recipe = self._own_recipe(recipe_id)
        if recipe.get("status") != "validated":
            raise RecipeRefused(f"{recipe_id} is {recipe.get('status')}: validate it in the Claude window first.")
        self._recipe_path(as_id)  # validates the shipped id
        run = self.get_run(recipe["source_run"])
        if run.get("trial"):
            raise RecipeRefused(
                f"Run {run['run_id']} was a trial on a subset. Run the full example (not a trial) with this recipe "
                "and propose that run, so the shipped file list is the example a reader runs."
            )
        files = _run_folder(self.root, run["run_id"]) / f"{run['run_id']}.files.csv"
        if not files.is_file():
            raise RecipeRefused(
                f"Run {run['run_id']} did not record its file list; run the recipe again from the assistant and "
                "propose that run instead."
            )
        frame = pd.read_csv(files, dtype=str, keep_default_na=False)
        column = next((c for c in ("scene_path", "path", "file_path", "input_path") if c in frame.columns), None)
        unfetchable = [(column, v) for v in (frame[column] if column else []) if not _FETCHABLE.match(v.strip())]
        unfetchable += [(c, v) for c in frame.columns if c != column for v in frame[c] if is_local_path(v)]
        if column is not None and frame.empty:
            raise RecipeRefused(
                f"Run {run['run_id']} recorded an empty file list, so the recipe would ship no example inputs. "
                "Run the full example with this recipe and propose that run."
            )
        if column is None or unfetchable:
            where = f", e.g. {unfetchable[0][0]}={unfetchable[0][1]!r}" if unfetchable else ": it has no path column"
            raise RecipeRefused(
                f"The file list cannot be read on another machine{where}. A shipped example must read inputs a reader "
                "can fetch: point it at their s3:// or https:// URLs and run it again."
            )
        method = {k: v for k, v in self.recipe_params(recipe_id).items() if is_recipe_param(k) and k not in drop}
        example = {
            name: value
            for name, value in self.run_params(run["run_id"]).items()
            if not is_recipe_param(name)
            and not is_plugin_input(name)
            and name not in PROJECT_PARAMS
            and name not in drop
        }
        local = sorted(name for name, value in {**method, **example}.items() if is_local_path(value))
        if local:
            raise RecipeRefused(
                f"Setting(s) {', '.join(local)} name files on this machine. Upload them and set their s3:// or "
                "https:// URL, or pass them in drop if the example does not need them."
            )
        shipped_models = {**example, **method}
        unloadable = [
            f"{name}: {problem}"
            for name in MODEL_PARAMS
            if (problem := model_setting_problem(shipped_models.get(name, "")))
        ]
        if unloadable:
            raise RecipeRefused(
                f"{'; '.join(unloadable)}. A shipped model setting must be a built-in name or a weights URL a "
                "reader can download (add #sha256=<hex> to pin the file)."
            )
        previous = self._shipped(as_id) or {}
        guidance = _export_guidance(previous.get("guidance") or [], notes_from, self.library / as_id / "recipe.json")
        stats = self.validation(recipe)
        descriptor = {
            "recipe_id": as_id,
            "name": recipe.get("name"),
            "status": "validated",
            "revision": int(previous.get("revision") or 0) + 1,
            "exported_at": datetime.now().isoformat(timespec="seconds"),
            "exported_from": recipe_id,
            "approved_by": public_approver(recipe.get("approved_by")),
            "approved_at": recipe.get("approved_at"),
            "source_run": public_run_id(run["run_id"]),
            "fingerprint": recipe.get("fingerprint"),
            "env": recipe.get("env") or {},
            "stages": recipe.get("stages") or [],
            "notes": recipe.get("notes", "") if notes is None else notes,
            "guidance": guidance,
            "validation": {
                k: stats[k] for k in ("n_runs_ok", "n_runs_failed", "n_runs_qc_fail", "last_ok", "last_ok_env")
            },
            # The runs those counts came from, so the author's machine does not count them again.
            "evidence_runs": sorted(public_run_id(r["run_id"]) for r in self._used_runs(recipe, self.runs())),
            "expected": {"qc": (run.get("qc") or {}).get("metrics") or {}},
            "dataset": {
                **(previous.get("dataset") or {}),
                "uris": list(frame[column]),
            },
            "doc": previous.get("doc") or f"docs/workflows/training/{as_id}.md",
        }
        folder = self.library / as_id
        file_list = files.read_text(encoding="utf-8")
        kept_full = folder / FULL_FILE_LIST
        if kept_full.is_file():
            full_rows = _list_rows(kept_full.read_text(encoding="utf-8"))
            uncovered = [r for r in _list_rows(file_list) if not any(row_covers(f, r) for f in full_rows)]
            if uncovered:
                raise RecipeRefused(
                    f"{kept_full} does not hold {dict(uncovered[0])}, which the run read: add the run's rows "
                    "to it, or delete it to start the full list from them."
                )
        _atomic_write(folder / "params.csv", _params_csv_text(method))
        _atomic_write(folder / "example_params.csv", _params_csv_text(example))
        _atomic_write(folder / "file_list.csv", file_list)
        if not (folder / FULL_FILE_LIST).is_file():
            # A first export knows only the run's files; the author extends the full list to every scene.
            _atomic_write(folder / FULL_FILE_LIST, file_list)
        _atomic_write(folder / "recipe.json", json.dumps(descriptor, indent=1, default=str) + "\n")
        return folder

    def draft(
        self,
        recipe_id: str,
        uris: Sequence[str],
        starter_csv: Path | str,
        *,
        name: str,
        doc: str,
        stages: Sequence[str],
    ) -> Path:
        """Start a shipped ``draft``: a guide's starter settings (its processing settings only) bound to the
        example inputs it will be validated on. ``bfs recipes export`` later replaces it with a validated recipe."""
        self._recipe_path(recipe_id)  # validates the id
        folder = self.library / recipe_id
        if folder.exists():
            raise RecipeRefused(f"{folder} already exists; edit it, or export a validated recipe over it.")
        inputs = [str(u).strip() for u in uris if str(u).strip()]
        if not inputs or not all(_FETCHABLE.match(u) for u in inputs):
            raise RecipeRefused("A draft's example inputs must be s3:// or https:// URLs a reader can fetch.")
        starter = load_params_csv(Path(starter_csv))
        if not starter:
            raise RecipeRefused(f"No starter settings in {starter_csv}.")
        descriptor = {
            "name": name,
            "status": "draft",
            "revision": 0,
            "stages": list(stages),
            "notes": "The guide's starter settings bound to its example data; not yet run to a validated result.",
            "guidance": [],
            "dataset": {
                "uris": inputs,
                "public": False,
                "access": "Readable with AWS credentials until the paper is published, anonymously afterwards.",
            },
            "doc": doc,
        }
        _atomic_write(folder / "params.csv", _params_csv_text({k: v for k, v in starter.items() if is_recipe_param(k)}))
        listed = "path,selected\n" + "".join(f"{u},True\n" for u in inputs)
        _atomic_write(folder / "file_list.csv", listed)
        _atomic_write(folder / FULL_FILE_LIST, listed)
        _atomic_write(folder / "recipe.json", json.dumps(descriptor, indent=1) + "\n")
        return folder

    def prepare_project(self, recipe_id: str, project: Path | str, *, force: bool = False) -> dict[str, Any]:
        """Make a project that runs a shipped recipe on its example dataset: the registry defaults, the
        example's dataset settings, the recipe's settings and its stages ticked on the Pipeline page in
        ``configs/processing_parameters.csv``, its one-scene file list in ``paths_csv/file_list.csv``
        (which the settings name) and, when the recipe ships one, the list of every scene in
        ``paths_csv/file_list_full.csv``. Each named extra example becomes its own project in
        ``examples/<name>/`` with the same layout, its settings overrides applied over the recipe's and
        its own stages ticked. Existing files are kept unless ``force``."""
        from bfs2.config.params_io import ensure_default_params, update_params_in_csv

        recipe = self.shipped(recipe_id)
        folder = self.library / recipe_id
        if not (folder / "file_list.csv").is_file():
            raise RecipeRefused(
                f"{recipe_id} is not a shipped recipe with an example dataset; `bfs recipes list` shows them."
            )
        project = Path(project).expanduser().resolve()
        params_csv = project / "configs" / "processing_parameters.csv"
        files_csv = project / "paths_csv" / "file_list.csv"
        full_csv = project / "paths_csv" / FULL_FILE_LIST
        examples = self.shipped_examples(recipe_id)
        example_dirs = [project / EXAMPLES_DIR / e["name"] for e in examples]
        example_files = [
            (d / "configs" / "processing_parameters.csv", d / "paths_csv" / "file_list.csv") for d in example_dirs
        ]
        existing = [
            p for p in (params_csv, files_csv, full_csv, *(f for pair in example_files for f in pair)) if p.exists()
        ]
        if existing and not force:
            raise RecipeRefused(f"{existing[0]} already exists; pick a new project folder or pass force.")
        # Read everything the project gets BEFORE removing anything: with force, a missing or empty
        # recipe file would otherwise delete the user's project files and write nothing in their place.
        shipped_params = folder / "params.csv"
        recipe_settings = load_params_csv(shipped_params) if shipped_params.is_file() else {}
        if not recipe_settings:
            raise RecipeRefused(f"{recipe_id} ships no settings ({shipped_params} is missing or empty).")
        example = folder / "example_params.csv"
        stages = list(recipe.get("stages") or [])
        updates = {
            **(load_params_csv(example) if example.is_file() else {}),
            **{k: v for k, v in recipe_settings.items() if is_recipe_param(k)},
            # After the example's settings, which hold the ticks its own run saved and not the recipe's stages.
            **_stage_ticks(stages),
            "project_root": str(project),
            "input_mode": "CSV File of Paths",
            "file_list_csv": str(files_csv),
            RECIPE_PARAM: recipe_id,
        }
        file_list = (folder / "file_list.csv").read_text(encoding="utf-8")
        shipped_full = folder / FULL_FILE_LIST
        full_list = shipped_full.read_text(encoding="utf-8") if shipped_full.is_file() else None
        example_sources = [
            (
                (folder / e["file_list"]).read_text(encoding="utf-8"),
                load_params_csv(folder / e["settings"]) if e.get("settings") else {},
            )
            for e in examples
        ]
        for entry, (_, overrides) in zip(examples, example_sources, strict=True):
            if entry.get("settings") and not overrides:
                raise RecipeRefused(f"{recipe_id} example {entry['name']}: no settings in {entry['settings']}.")
        for path in existing:
            path.unlink()
        ensure_default_params(params_csv)
        update_params_in_csv(params_csv, updates, backup=False)
        _atomic_write(files_csv, file_list)
        if full_list is not None:
            _atomic_write(full_csv, full_list)
        prepared = []
        for entry, directory, (ex_params, ex_files), (ex_list, overrides) in zip(
            examples, example_dirs, example_files, example_sources, strict=True
        ):
            ensure_default_params(ex_params)
            project_settings = {"project_root": str(directory), "file_list_csv": str(ex_files)}
            ticks = _stage_ticks(entry.get("stages") or stages)
            update_params_in_csv(ex_params, {**updates, **overrides, **ticks, **project_settings}, backup=False)
            _atomic_write(ex_files, ex_list)
            prepared.append(
                {
                    "name": entry["name"],
                    "description": entry.get("description", ""),
                    "params_csv": str(ex_params),
                    "file_list_csv": str(ex_files),
                    "stages": list(entry.get("stages") or stages),
                }
            )
        return {
            "recipe_id": recipe_id,
            "status": recipe.get("status"),
            "params_csv": str(params_csv),
            "file_list_csv": str(files_csv),
            "file_list_full_csv": str(full_csv) if full_list is not None else None,
            "examples": prepared,
            "dataset": recipe.get("dataset") or {},
            "doc": recipe.get("doc"),
        }

    # -------------------------------------------------------------- known bad
    def add_known_bad(self, run_id: str, names: Sequence[str], reason: str) -> dict[str, Any]:
        run = self.get_run(run_id)
        params = self.run_params(run_id)
        missing = [n for n in names if n not in params]
        if not names or missing:
            raise ValueError(f"Name the settings to record, as saved in run {run_id}; not found: {missing}")
        if not reason.strip():
            raise ValueError("Say why these settings failed.")
        entry = {
            "at": datetime.now().isoformat(timespec="seconds"),
            "run_id": run_id,
            "outcome": run.get("outcome"),
            "fingerprint": run.get("fingerprint"),
            "params": {n: params[n] for n in names},
            "reason": reason.strip(),
        }
        self.root.mkdir(parents=True, exist_ok=True)
        with open(self.root / "known_bad.jsonl", "a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, default=str) + "\n")
        return entry

    def known_bad(self, fingerprint: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        """Entries recorded for the same kind of data (all of them without a fingerprint)."""
        path = self.root / "known_bad.jsonl"
        if not path.exists():
            return []
        entries = []
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                entries.append(json.loads(line))
            except ValueError:
                continue
        if fingerprint is None:
            return entries
        tolerance = self.config()["match_tolerance"]
        return [
            e
            for e in entries
            if compare_fingerprints(e.get("fingerprint") or {}, fingerprint, tolerance)["confidence"] != "none"
        ]

    # -------------------------------------------------------------- index
    def index_lines(self) -> list[str]:
        runs = self.runs()
        rows = []
        for recipe in self.recipes():
            if recipe.get("status") == "retired":
                continue
            stats = self.validation(recipe, runs)
            changed = " | environment changed" if env_changes(stats["last_ok_env"] or {}) else ""
            fingerprint = recipe.get("fingerprint")
            # A draft has no fingerprint, so nothing describes its data and bfs_find_recipe never lists it.
            data = (
                describe_fingerprint(fingerprint)
                if fingerprint
                else f"{recipe.get('name') or recipe['recipe_id']} (no data fingerprint: bfs_find_recipe never lists it)"
            )
            rows.append(
                (
                    recipe.get("status") != "validated",
                    f"{recipe['recipe_id']} | {data} | "
                    f"{recipe.get('status')} | {stats['n_runs_ok']} ok, {stats['n_runs_failed']} failed | "
                    f"last ok {stats['last_ok'] or 'never'}{changed}",
                )
            )
        return [line for _, line in sorted(rows)]

    def write_index(self) -> None:
        lines = self.index_lines()
        header = f"# BFS2 recipes\n\nGenerated {time.strftime('%Y-%m-%d %H:%M')}; do not edit.\n\n"
        _atomic_write(self.root / "index.md", header + "".join(f"- {line}\n" for line in lines))


def _stage_ticks(stages: Sequence[str]) -> dict[str, str]:
    """The Pipeline page's ``pipeline_run_<stage>`` rows ticking exactly ``stages``; none for no stages.
    Run Pipeline runs the ticked stages, where ``bfs batch`` is given ``--stages`` instead."""
    return {f"pipeline_run_{s}": str(s in stages) for s in PIPELINE_STAGES} if stages else {}


def _params_csv_text(params: dict[str, str]) -> str:
    """A parameters CSV (the registry's columns) holding ``params``, with each registered row's stage and description."""
    import csv
    import io

    registry = {r["Parameter"]: r for r in DEFAULT_PARAMS}
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["Parameter", "Value", "Stage", "Description"])
    for name in sorted(params):
        row = registry.get(name, {})
        writer.writerow([name, params[name], row.get("Stage", ""), row.get("Description", "")])
    return out.getvalue()


def _export_guidance(previous: Sequence[str], notes_from: Path | str | None, descriptor: Path) -> list[str]:
    """A shipped recipe's guidance: the previous revision's entries (hand edits included), then the notes of the
    project ``notes_from`` it does not hold yet, the same text counted once whatever its case.

    Only the project's own notes are read: notes for all projects say how one user works, not how the
    workflow runs. An entry that is too long or names a path on this machine stops the export.
    """
    from bfs2.ui.assistant.notes import notes_path, read_notes

    entries = [
        (str(e), f"Guidance entry {i + 1} of {descriptor}", f"edit it in {descriptor}") for i, e in enumerate(previous)
    ]
    if notes_from is not None:
        path = notes_path(Path(notes_from).expanduser(), "project")
        if not path.is_file():
            raise RecipeRefused(
                f"No project notes at {path}. Pass the project folder the example ran in (the one holding "
                ".bfs_assistant/notes.jsonl), or leave out --notes-from when that project has no notes."
            )
        entries += [
            (n.text, f"Project note {n.note_id}", "reword or forget it in the Claude window")
            for n in read_notes(path, "project")
        ]
    guidance: list[str] = []
    seen: set[str] = set()
    for entry, source, fix in entries:
        text = " ".join(entry.split())
        if not text or text.casefold() in seen:
            continue
        problem = guidance_problem(text)
        if problem:
            raise RecipeRefused(
                f"{source} {problem}. Guidance ships to every reader of the recipe: {fix}, then export again."
            )
        seen.add(text.casefold())
        guidance.append(text)
    return guidance


def params_digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


__all__ = [
    "DEFAULT_CONFIG",
    "LIBRARY_ENV",
    "MAX_GUIDANCE_CHARS",
    "MEMORY_ENV",
    "RECIPE_PARAM",
    "RUN_ID_ENV",
    "MemoryStore",
    "RecipeRefused",
    "compare_fingerprints",
    "current_env",
    "describe_fingerprint",
    "env_changes",
    "env_warning",
    "fingerprint_from_metadata",
    "guidance_problem",
    "is_local_path",
    "library_root",
    "measure_qc",
    "memory_root",
    "model_setting_problem",
    "params_digest",
    "qc_failures",
    "recipe_differences",
    "is_plugin_input",
    "is_recipe_param",
    "recipe_param_names",
    "run_provenance",
    "shipped_guidance",
]
