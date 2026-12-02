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
    known_bad.jsonl              settings that failed, with the reason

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

logger = logging.getLogger(__name__)

MEMORY_ENV = "BFS_MEMORY_DIR"

#: Registry stages a recipe carries. Paths, channel roles (io), calibration (metadata), crop
#: boxes, pipeline toggles, packaging and display settings belong to a dataset or a run: they are
#: set from each dataset, never copied from another.
RECIPE_STAGES = frozenset({"load_data", "preprocessing", "denoise", "segment", "features", "classification", "track"})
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
#: The parameter that names the recipe a parameters file came from; OME-Zarr provenance reads it.
RECIPE_PARAM = "recipe_id"
#: Set by the assistant for the ``bfs batch`` it starts, so the outputs name the logged run.
RUN_ID_ENV = "BFS_RUN_ID"


def memory_root() -> Path:
    configured = os.environ.get(MEMORY_ENV, "").strip()
    return Path(configured).expanduser() if configured else Path.home() / ".bfs" / "memory"


def recipe_param_names() -> frozenset[str]:
    """Registered parameters a recipe sets when applied."""
    return frozenset(
        r["Parameter"] for r in DEFAULT_PARAMS if r["Stage"] in RECIPE_STAGES and r["Parameter"] not in DATASET_PARAMS
    )


def recipe_differences(recipe_params: dict[str, str], current: dict[str, Any]) -> dict[str, tuple[str, str]]:
    """Recipe settings whose value differs from ``current``: name -> (recipe value, current value).

    A setting missing from ``current`` counts at its registry default, as BFS2 runs it.
    """
    defaults = {r["Parameter"]: r["Value"] for r in DEFAULT_PARAMS}
    differences = {}
    for name in sorted(recipe_param_names()):
        if name not in recipe_params:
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
            path = store._recipe_path(recipe_id).with_suffix(".csv")
            block["recipe_sha256"] = params_digest(path.read_text(encoding="utf-8"))
            block["recipe_modified_params"] = sorted(recipe_differences(store.recipe_params(recipe_id), params))
        except (OSError, ValueError):
            block["recipe_found"] = False
    return block


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        logger.warning("Skipping unreadable memory file %s: %s", path, exc)
        return None
    return data if isinstance(data, dict) else None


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

    def __init__(self, root: Path | str | None = None) -> None:
        self.root = Path(root) if root else memory_root()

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
        host = re.sub(r"[^A-Za-z0-9-]+", "", socket.gethostname())[:16] or "host"
        return f"{datetime.now():%Y%m%d-%H%M%S}-{host}-{uuid.uuid4().hex[:4]}"

    def record_run(self, run: dict[str, Any], params_text: str) -> Path:
        """Write a run log and the parameters it ran with."""
        self._ensure_config()
        folder = _run_folder(self.root, run["run_id"])
        _atomic_write(folder / f"{run['run_id']}.csv", params_text)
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

    def recipes(self) -> list[dict[str, Any]]:
        folder = self.root / "recipes"
        found = (_read_json(p) for p in sorted(folder.glob("*.json"))) if folder.is_dir() else iter(())
        return [r for r in found if r and r.get("recipe_id")]

    def get_recipe(self, recipe_id: str) -> dict[str, Any]:
        recipe = _read_json(self._recipe_path(recipe_id))
        if recipe is None:
            raise ValueError(f"No recipe {recipe_id!r}. bfs_find_recipe lists the saved ones.")
        return recipe

    def recipe_params(self, recipe_id: str) -> dict[str, str]:
        """A recipe's saved parameters; a missing or empty file is an error, never "no settings"."""
        path = self._recipe_path(recipe_id).with_suffix(".csv")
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
        while self._recipe_path(recipe_id).exists():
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
        recipe = self.get_recipe(recipe_id)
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
        recipe = self.get_recipe(recipe_id)
        recipe.update(status="retired", retired_at=datetime.now().isoformat(timespec="seconds"))
        _atomic_write(self._recipe_path(recipe_id), json.dumps(recipe, indent=1, default=str) + "\n")
        self.write_index()
        return recipe

    def validation(self, recipe: dict[str, Any], runs: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        """Counts from the run logs: the recipe's own run plus every run that used it unmodified."""
        runs = self.runs() if runs is None else runs
        used = [
            r
            for r in runs
            if r["run_id"] == recipe.get("source_run")
            or (
                (r.get("recipe") or {}).get("recipe_id") == recipe["recipe_id"]
                # A run whose recipe could not be read cannot show it ran the recipe unchanged.
                and (r.get("recipe") or {}).get("recipe_found", True)
                and not (r.get("recipe") or {}).get("modified_params")
            )
        ]
        ok = sorted((r for r in used if r.get("outcome") == "ok"), key=lambda r: r.get("finished_at") or "")
        return {
            "n_runs_ok": len(ok),
            "n_runs_failed": sum(1 for r in used if r.get("outcome") == "failed"),
            "n_runs_qc_fail": sum(1 for r in used if r.get("outcome") == "qc_fail"),
            "last_ok": (ok[-1].get("finished_at") or "")[:10] if ok else None,
            "last_ok_env": ok[-1].get("env") if ok else recipe.get("env"),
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
                    "confidence": fit["confidence"],
                    "differences": fit["differences"],
                    "validation": stats,
                    "environment_changes": changes,
                    "warning": env_warning(changes),
                    "notes": recipe.get("notes", ""),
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
            rows.append(
                (
                    recipe.get("status") != "validated",
                    f"{recipe['recipe_id']} | {describe_fingerprint(recipe.get('fingerprint') or {})} | "
                    f"{recipe.get('status')} | {stats['n_runs_ok']} ok, {stats['n_runs_failed']} failed | "
                    f"last ok {stats['last_ok'] or 'never'}{changed}",
                )
            )
        return [line for _, line in sorted(rows)]

    def write_index(self) -> None:
        lines = self.index_lines()
        header = f"# BFS2 recipes\n\nGenerated {time.strftime('%Y-%m-%d %H:%M')}; do not edit.\n\n"
        _atomic_write(self.root / "index.md", header + "".join(f"- {line}\n" for line in lines))


def params_digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


__all__ = [
    "DEFAULT_CONFIG",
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
    "measure_qc",
    "memory_root",
    "params_digest",
    "qc_failures",
    "recipe_differences",
    "recipe_param_names",
    "run_provenance",
]
