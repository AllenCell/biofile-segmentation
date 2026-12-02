"""Cross-project denoise normalisation: one recast per plate, matched to a reference plate.

Selfcal normalises each scene on its own first timepoint, which is the right
default inside one plate. Plates acquired on different scopes or days that feed
one classifier need a common intensity scale instead. The profile:

1. Samples scenes per plate (= project root): every scene row of a file list,
   a range of scene indices, or every project of a set of roots; per scene the
   first timepoint, or N timepoints spread across the time-lapse.
2. Input scaling: the plate's ``raw_max`` is the median, over its sampled
   volumes, of the selfcal rule (``mult x median-per-slice-p99``; same mult).
3. Runs the CP3 denoise on each sampled volume at that ``raw_max`` (the runner's
   ``--profile_tasks`` mode, which writes nothing) and measures, per volume, the
   selfcal recast components -- black point (mode + k x sigma, capped) and
   ``out_max`` -- by the selfcal formulas, plus a signal anchor: a high
   percentile of the debris-masked foreground. The plate statistic is the median
   over its volumes (the control scenes only, for the anchor, with anchor=control).
4. Reference: a designated plate, or the median of plates. Each plate's anchor
   fraction ``f = (anchor - black) / (out_max - black)`` says where its anchor
   lands in its own selfcal recast; every plate gets the linear recast
   ``out_min = black_P``, ``out_max = black_P + (anchor_P - black_P) / f_ref``,
   so its background maps to 0 and its anchor to ``f_ref x 65535``, as the
   reference's do.
5. Writes each plate's ``const_ch{N}_raw_max/out_min/out_max`` (the constant
   recast's existing rows) into THAT project's processing CSV, and one shared JSON
   with every plate's statistics, the reference, the sampled scenes and
   timepoints and the code version.

Checks reported per plate: robust outliers across plates (raw_max, foreground
span), the fraction of foreground the matched recast would clip (bounded from
a per-volume histogram of the foreground on ~0.8%-wide float32 order-key bins),
and a designated reference that leaves under 20% headroom (``f > 0.8``).
"""

from __future__ import annotations

import json
import logging
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

#: A plate whose matched recast clips more than this fraction of its foreground is flagged.
CLIP_FRACTION_WARN = 0.001
#: A designated reference whose anchor sits above this fraction of its range leaves < 20% headroom.
REFERENCE_FRACTION_WARN = 0.8
#: Robust z-score (|x - median| / (1.4826 MAD)) above which a plate is an outlier among plates.
OUTLIER_Z = 3.5

#: Pre-denoise preprocessing folders, most downstream first (denoise_input_source="auto").
_AUTO_INPUT_FOLDERS = (
    "FixedOffsetCorrected_AttenuationCorrected",
    "BROffsetCorrected_AttenuationCorrected",
    "Raw_AttenuationCorrected",
    "FixedOffsetCorrected",
    "BROffsetCorrected",
    "Raw",
)


@dataclass
class SceneSample:
    """One scene of a plate and the timepoints sampled from it."""

    label: str
    scene_index: int
    input_dir: Path
    timepoints: list[int] = field(default_factory=list)


@dataclass
class PlatePlan:
    """What the profile reads for one plate."""

    root: Path
    params_csv: Path
    params: dict[str, str]
    channels: list[int]
    scenes: list[SceneSample]
    control_scenes: set[int]


# --------------------------------------------------------------------------- planning


def project_params_csv(root: Path) -> Path:
    """A project's processing CSV (``configs/processing_parameters.csv``)."""
    return Path(root) / "configs" / "processing_parameters.csv"


def parse_index_list(spec: str) -> list[int]:
    """``"0-3,7"`` -> ``[0, 1, 2, 3, 7]``."""
    out: list[int] = []
    for part in str(spec or "").replace(" ", "").split(","):
        if not part:
            continue
        lo, sep, hi = part.partition("-")
        out.extend(range(int(lo), int(hi) + 1) if sep else [int(lo)])
    return sorted(set(out))


def sample_timepoints(available: list[int], spec: str) -> list[int]:
    """``first`` -> the first timepoint; ``N`` -> N timepoints spread evenly across the series."""
    tps = sorted({int(t) for t in available})
    if not tps:
        return []
    spec = str(spec or "first").strip().lower()
    if spec in ("", "first"):
        return tps[:1]
    n = int(spec)
    if n < 1:
        raise ValueError(f"denoise_profile_timepoints={spec!r}: expected 'first' or a positive count")
    idx = np.unique(np.round(np.linspace(0, len(tps) - 1, min(n, len(tps)))).astype(int))
    return [tps[i] for i in idx]


def denoise_input_folder(root: Path, params: dict[str, str]) -> Path:
    """The preprocessed folder the denoise stage reads for this project."""
    from bfs2.preprocessing.crop import get_output_folder_name_with_crop
    from bfs2.utils.folder_naming import INPUT_SOURCE_TO_FOLDER

    pre = Path(root) / "preprocessed"
    source = str(params.get("denoise_input_source", "auto") or "auto").strip()
    if source == "custom":
        custom = str(params.get("denoise_input_path", "") or "").strip()
        if not custom:
            raise ValueError(f"{root}: denoise_input_source=custom but denoise_input_path is empty")
        return Path(custom) if Path(custom).is_absolute() else Path(root) / custom
    if source != "auto":
        if source not in INPUT_SOURCE_TO_FOLDER:
            raise ValueError(f"{root}: unknown denoise_input_source={source!r}")
        return pre / get_output_folder_name_with_crop(INPUT_SOURCE_TO_FOLDER[source], params)
    for base in _AUTO_INPUT_FOLDERS:
        folder = pre / get_output_folder_name_with_crop(base, params)
        if folder.is_dir():
            return folder
    raise FileNotFoundError(
        f"{root}: no denoise input folder under {pre} (looked for {', '.join(_AUTO_INPUT_FOLDERS)}); "
        f"run preprocessing up to denoise first, or set denoise_input_source."
    )


def _file_list_rows(root: Path, params: dict[str, str]) -> list[tuple[str, int]]:
    """``(path, scene_index)`` of every row of the project's file list."""
    import pandas as pd

    flc = str(params.get("file_list_csv", "") or "").strip()
    if not flc:
        raise ValueError(f"{root}: file_list_csv is not set in {project_params_csv(root)}")
    path = Path(flc) if Path(flc).is_absolute() else Path(root) / flc
    df = pd.read_csv(path)
    col = next((c for c in ("path", "Path", "file_path") if c in df.columns), None)
    if col is None:
        raise ValueError(f"{path}: no path column")
    scenes = df["scene_index"] if "scene_index" in df.columns else [0] * len(df)
    return [(str(p), int(s)) for p, s in zip(df[col], scenes, strict=True)]


def _channels(params: dict[str, str], input_dir: Path) -> list[int]:
    spec = str(params.get("denoise_channels", "0") or "0").strip()
    if spec.lower() == "all":
        found = {int(m.group(1)) for p in input_dir.glob("*.tif") if (m := re.search(r"_C(\d+)_T\d+", p.name))}
        return sorted(found)
    return parse_index_list(spec)


def plan_plate(
    root: Path, *, scope: str, scenes: str = "", timepoints: str = "first", control_scenes: str = ""
) -> PlatePlan:
    """The scenes, channels and sampled timepoints the profile reads for the plate at ``root``."""
    from bfs2.config.params_io import load_params_csv
    from bfs2.preprocessing.denoise_parallel import tiff_dir_timepoints
    from bfs2.utils.path_utils import scene_stem

    root = Path(root)
    params_csv = project_params_csv(root)
    params = load_params_csv(params_csv)
    if not params:
        raise FileNotFoundError(f"{root}: no processing parameters at {params_csv}")
    rows = _file_list_rows(root, params)
    if scope == "scenes":
        wanted = set(parse_index_list(scenes))
        rows = [r for r in rows if r[1] in wanted]
    folder = denoise_input_folder(root, params)
    samples: list[SceneSample] = []
    channels: list[int] | None = None
    for path, s_idx in rows:
        label = f"{scene_stem(path)}_S{s_idx}"
        input_dir = folder / label
        if not input_dir.is_dir():
            raise FileNotFoundError(f"{root}: scene {label} has no denoise input at {input_dir}")
        channels = channels if channels is not None else _channels(params, input_dir)
        available = sorted(set().union(*(tiff_dir_timepoints(input_dir, ch) for ch in channels)))
        samples.append(SceneSample(label, s_idx, input_dir, sample_timepoints(available, timepoints)))
    if not samples or not channels:
        raise ValueError(f"{root}: the profile scope selects no scenes")
    controls = set(parse_index_list(control_scenes or params.get("denoise_profile_control_scenes", "")))
    return PlatePlan(root, params_csv, params, channels, samples, controls)


# --------------------------------------------------------------------------- statistics


def volume_raw_max(path: Path, mult: float) -> float:
    """``mult x`` the runner's median-per-slice-p99 of a stack, reading it a plane at a time."""
    from bfs2.io.tiff_zstack import TiffZStack

    with TiffZStack(path) as stack:
        per_slice = np.array(
            [np.percentile(stack[z].astype(np.float32), 99) for z in range(stack.shape[0])], dtype=np.float32
        )
    return float(mult) * float(np.median(per_slice))


def _raw_max_mult(ch: int, params: dict[str, str]) -> float:
    from bfs2.preprocessing.denoise_parallel import _role_raw_max_mult

    override = params.get(f"dyn_ch{ch}_raw_max_mult")
    return float(override) if override not in (None, "") else _role_raw_max_mult(ch, params)


def _tiff_for(scene: SceneSample, ch: int, t: int) -> Path:
    """Channel ``ch``'s timepoint ``t`` in the scene's folder, found as the planner found it
    (``denoise_parallel.tiff_dir_timepoints``: .tif/.tiff/.ome.tif, channel-less files of a single-channel folder)."""
    from bfs2.preprocessing.denoise_parallel import _TIMEPOINT_RE, _list_tiff_files

    files = _list_tiff_files(scene.input_dir, f"*_C{ch}_T*") or _list_tiff_files(scene.input_dir, "*_T*")
    matches = [f for f in files if (m := _TIMEPOINT_RE.search(f.name)) and int(m.group(1)) == int(t)]
    if not matches:
        raise FileNotFoundError(f"{scene.input_dir}: no C{ch} T{t:04d} TIFF")
    return matches[0]


def selfcal_settings(params: dict[str, str]) -> dict[str, float]:
    """The selfcal recast knobs, read as denoise_parallel reads them (area in um^2 -> px)."""
    voxel_xy = float(params.get("voxel_xy_um", 0.0) or params.get("pixel_size_xy", 0.0) or 0.1625)
    return {
        "headroom": float(params.get("selfcal_headroom", 0.20)),
        "black_point_frac": float(params.get("selfcal_black_point_frac", 0.10)),
        "bright_k": float(params.get("selfcal_bright_k", 3.0)),
        "black_k": float(params.get("selfcal_black_k", 3.0)),
        "area_max": int(round(float(params.get("selfcal_area_max_um2", 20.0)) / (voxel_xy * voxel_xy))),
    }


def _hist_fraction_above(volumes: list[dict], threshold: float) -> tuple[float, float]:
    """Bounds on the pooled foreground fraction above ``threshold`` from the per-volume key histograms."""
    from bfs2.utils.exact_quantiles import float32_keys

    key = int(float32_keys(np.array([threshold], dtype=np.float32))[0] >> np.uint32(16))
    total = above = at = 0
    for v in volumes:
        bins = np.asarray(v.get("fg_hist_bins", []), dtype=np.int64)
        counts = np.asarray(v.get("fg_hist_counts", []), dtype=np.int64)
        total += int(counts.sum())
        above += int(counts[bins > key].sum())
        at += int(counts[bins == key].sum())
    if total == 0:
        return 0.0, 0.0
    return above / total, (above + at) / total


def _median(values: list[float]) -> float:
    return float(np.median(np.asarray(values, dtype=np.float64)))


def aggregate_plate(volumes: list[dict], control_scenes: set[int], anchor_mode: str) -> dict[str, Any]:
    """A plate's statistics for one channel: medians over its sampled volumes."""
    if anchor_mode == "control":
        controls = [v for v in volumes if int(v["scene_index"]) in control_scenes]
        if not controls:
            raise ValueError("anchor=control but none of the sampled scenes is a control scene")
    else:
        controls = volumes
    black = _median([v["black_point"] for v in volumes])
    out_max = _median([v["out_max"] for v in volumes])
    anchor = _median([v["anchor"] for v in controls])
    span = out_max - black
    return {
        "black_point": black,
        "out_max": out_max,
        "anchor": anchor,
        "anchor_fraction": (anchor - black) / span if span > 0 else float("nan"),
        "n_volumes": len(volumes),
        "n_anchor_volumes": len(controls),
    }


def matched_recast(plate: dict[str, Any], reference_fraction: float) -> tuple[float, float]:
    """``(out_min, out_max)`` mapping the plate's black point to 0 and its anchor to ``reference_fraction``."""
    black, anchor = float(plate["black_point"]), float(plate["anchor"])
    return black, black + (anchor - black) / float(reference_fraction)


def robust_outliers(values: dict[str, float], z: float = OUTLIER_Z) -> set[str]:
    """Keys whose value is more than ``z`` robust standard deviations from the median (>= 3 values)."""
    if len(values) < 3:
        return set()
    arr = np.asarray(list(values.values()), dtype=np.float64)
    med = float(np.median(arr))
    mad = 1.4826 * float(np.median(np.abs(arr - med)))
    if mad <= 0:
        return set()
    return {k for k, v in values.items() if abs(v - med) / mad > z}


# --------------------------------------------------------------------------- runner


def _cp3_python(params: dict[str, str]) -> str:
    from bfs2.preprocessing.denoise import resolve_cp3_python_from_params
    from bfs2.preprocessing.denoise_parallel import _get_conda_env_python

    python, env = resolve_cp3_python_from_params(params)
    python = python or _get_conda_env_python(env or str(params.get("cp3_env_name", "bfs2-cp3")))
    if not python:
        raise RuntimeError("No Cellpose 3 environment found: set cp3_python or cp3_env_name in the processing CSV")
    return str(python)


def run_runner_profile(tasks: list[dict], work_dir: Path, params: dict[str, str]) -> list[dict]:
    """Run the CP3 runner's ``--profile_tasks`` mode on ``tasks`` in a GPU subprocess.

    Pinned like the denoise stage's subprocesses: one named GPU becomes the only visible one
    (``CUDA_VISIBLE_DEVICES``) and the runner is told ``--device 0``.
    """
    import os
    import subprocess

    from bfs2.preprocessing.denoise import resolve_denoise_model
    from bfs2.preprocessing.denoise_parallel import resolve_device_isolation

    work_dir.mkdir(parents=True, exist_ok=True)
    tasks_json, out_json = work_dir / "profile_tasks.json", work_dir / "profile_out.json"
    tasks_json.write_text(json.dumps(tasks), encoding="utf-8")
    s = selfcal_settings(params)
    runner = Path(__file__).parent / "denoise_cp3_runner.py"
    cmd = [
        _cp3_python(params), str(runner), "--mode", "constant", "--channels", "0",
        "--profile_tasks", str(tasks_json), "--profile_out", str(out_json),
        "--profile_anchor_pct", str(float(params.get("denoise_profile_anchor_pct", 99.0))),
        "--eval_mode", str(params.get("denoise_eval_mode", "3d")).lower(),
        "--denoise_model", resolve_denoise_model(params),
        "--selfcal_headroom", str(s["headroom"]), "--selfcal_black_point_frac", str(s["black_point_frac"]),
        "--selfcal_bright_k", str(s["bright_k"]), "--selfcal_area_max", str(s["area_max"]),
        "--selfcal_black_k", str(s["black_k"]),
    ]  # fmt: skip
    device, visible_devices = resolve_device_isolation(str(params.get("gpu_device", "") or "") or None)
    if device is not None:
        cmd.extend(["--device", device])
    env = os.environ.copy()
    if visible_devices is not None:
        env["CUDA_VISIBLE_DEVICES"] = visible_devices
    else:
        env.pop("CUDA_VISIBLE_DEVICES", None)
    subprocess.run(cmd, check=True, env=env)  # noqa: S603 - argv list, no shell
    return json.loads(out_json.read_text(encoding="utf-8"))["results"]


# --------------------------------------------------------------------------- profile


def _code_version() -> dict[str, str]:
    import subprocess

    import bfs2

    version = {"bfs2": str(getattr(bfs2, "__version__", "unknown"))}
    try:
        version["git"] = subprocess.run(
            ["git", "-C", str(Path(bfs2.__file__).parent), "rev-parse", "HEAD"],  # noqa: S607
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout.strip()
    except Exception:  # noqa: BLE001 - not a checkout (installed wheel)
        pass
    return version


def profile_projects(
    roots: list[Path],
    *,
    scope: str = "filelist",
    scenes: str = "",
    timepoints: str = "first",
    reference: str = "",
    anchor: str = "percentile",
    anchor_pct: float = 99.0,
    shared_json: Path | None = None,
    write_csv: bool = True,
    work_dir: Path | None = None,
) -> dict[str, Any]:
    """Profile ``roots`` (one plate each), match them to the reference, persist, and return the report.

    ``reference`` is a project root among ``roots``, ``"median"``, or empty (the first root).
    """
    if anchor not in ("percentile", "control"):
        raise ValueError(f"anchor={anchor!r}: expected percentile or control")
    roots = [Path(r).resolve() for r in roots]
    if not roots:
        raise ValueError("the profile needs at least one project root")
    reference = str(reference or "").strip()
    ref_key = "median" if reference.lower() == "median" else str(Path(reference).resolve() if reference else roots[0])
    if ref_key != "median" and ref_key not in {str(r) for r in roots}:
        raise ValueError(f"reference plate {reference!r} is not one of the profiled projects")
    plans = [plan_plate(r, scope=scope, scenes=scenes, timepoints=timepoints) for r in roots]

    plates: dict[str, dict[str, Any]] = {}
    for plan in plans:
        key = str(plan.root)
        params = {**plan.params, "denoise_profile_anchor_pct": str(anchor_pct)}
        per_channel: dict[str, Any] = {}
        tasks: list[dict] = []
        for ch in plan.channels:
            mult = _raw_max_mult(ch, plan.params)
            raw_maxes = [volume_raw_max(_tiff_for(sc, ch, t), mult) for sc in plan.scenes for t in sc.timepoints]
            raw_max = int(_median(raw_maxes))  # const_ch raw_max is an integer; profile at that value
            per_channel[str(ch)] = {"raw_max": raw_max, "raw_max_volumes": raw_maxes}
            out_max_pct = float(plan.params.get(f"dyn_ch{ch}_out_max_pct", 99.99))
            tasks.extend(
                {
                    "input": str(_tiff_for(sc, ch, t)),
                    "channel": ch,
                    "t": t,
                    "scene": sc.label,
                    "scene_index": sc.scene_index,
                    "raw_max": float(raw_max),
                    "out_max_pct": out_max_pct,
                }
                for sc in plan.scenes
                for t in sc.timepoints
            )
        base_work = Path(work_dir) if work_dir else plan.root / ".denoise_profile"
        base_work.mkdir(parents=True, exist_ok=True)
        # Fresh per call and plate: the runner's task/result files have fixed names.
        results = run_runner_profile(tasks, Path(tempfile.mkdtemp(prefix="profile-", dir=base_work)), params)
        for ch in plan.channels:
            vols = [v for v in results if int(v["channel"]) == ch]
            per_channel[str(ch)].update(aggregate_plate(vols, plan.control_scenes, anchor))
            per_channel[str(ch)]["volumes"] = vols
        plates[key] = {
            "params_csv": str(plan.params_csv),
            "channels": per_channel,
            "scenes": [
                {"label": s.label, "scene_index": s.scene_index, "timepoints": s.timepoints} for s in plan.scenes
            ],
            "control_scenes": sorted(plan.control_scenes),
        }

    channels = sorted({c for p in plates.values() for c in p["channels"]}, key=int)
    warnings: list[str] = []
    reference_fraction: dict[str, float] = {}
    for c in channels:
        fractions = {k: p["channels"][c]["anchor_fraction"] for k, p in plates.items() if c in p["channels"]}
        if ref_key == "median":
            reference_fraction[c] = _median(list(fractions.values()))
        else:
            reference_fraction[c] = fractions[ref_key]
            if reference_fraction[c] > REFERENCE_FRACTION_WARN:
                warnings.append(
                    f"C{c}: the reference plate's anchor sits at {reference_fraction[c]:.0%} of its range "
                    f"(< 20% headroom); bright plates will clip -- consider reference=median"
                )
        if not np.isfinite(reference_fraction[c]) or reference_fraction[c] <= 0:
            raise ValueError(f"C{c}: the reference anchor fraction is {reference_fraction[c]}; cannot match plates")
        for flag_key, metric in (("raw_max", "raw_max"), ("span", None)):
            values = {
                k: (
                    p["channels"][c]["raw_max"]
                    if metric
                    else p["channels"][c]["anchor"] - p["channels"][c]["black_point"]
                )
                for k, p in plates.items()
                if c in p["channels"]
            }
            for k in robust_outliers(values):
                plates[k]["channels"][c].setdefault("outliers", []).append(flag_key)
                warnings.append(f"{Path(k).name} C{c}: {flag_key} is an outlier among the plates")
        for k, p in plates.items():
            if c not in p["channels"]:
                continue
            stats = p["channels"][c]
            stats["out_min"], stats["out_max_matched"] = matched_recast(stats, reference_fraction[c])
            lo, hi = _hist_fraction_above(stats["volumes"], stats["out_max_matched"])
            stats["clip_fraction_bounds"] = [lo, hi]
            stats["clip_flag"] = hi > CLIP_FRACTION_WARN
            if stats["clip_flag"]:
                warnings.append(
                    f"{Path(k).name} C{c}: the matched recast clips up to {hi:.2%} of the foreground "
                    f"(> {CLIP_FRACTION_WARN:.1%}); its bright tail is longer than the reference's"
                )

    report = {
        "reference": ref_key,
        "reference_fraction": reference_fraction,
        "anchor": anchor,
        "anchor_pct": float(anchor_pct),
        "scope": scope,
        "timepoints": timepoints,
        "plates": plates,
        "warnings": warnings,
        "code_version": _code_version(),
    }
    shared_json = Path(shared_json) if shared_json else roots[0] / "configs" / "denoise_profile.json"
    shared_json.parent.mkdir(parents=True, exist_ok=True)
    shared_json.write_text(json.dumps(report, indent=1), encoding="utf-8")
    report["json_path"] = str(shared_json)
    for w in warnings:
        logger.warning("[denoise profile] %s", w)
    if write_csv:
        write_plate_constants(report)
    return report


def plate_csv_updates(report: dict[str, Any], plate_key: str) -> dict[str, str]:
    """The processing-CSV rows the profile writes for one plate (existing const_ch names).

    Not ``denoise_profile_reference``: that row is the user's input ("" means the first plate), and the
    resolved reference is in the shared JSON. Writing it back pinned every plate's CSV to the first root,
    so a later profile run from another plate refused it as "not one of the profiled projects".
    """
    updates = {"denoise_profile_json": str(report["json_path"])}
    for c, stats in report["plates"][plate_key]["channels"].items():
        updates[f"const_ch{c}_raw_max"] = str(int(stats["raw_max"]))
        updates[f"const_ch{c}_out_min"] = repr(float(stats["out_min"]))
        updates[f"const_ch{c}_out_max"] = repr(float(stats["out_max_matched"]))
    return updates


def write_plate_constants(report: dict[str, Any]) -> None:
    """Write every plate's matched constants into its own processing CSV."""
    from bfs2.config.params_io import update_params_in_csv

    for key, plate in report["plates"].items():
        update_params_in_csv(
            Path(plate["params_csv"]), plate_csv_updates(report, key), stage_hint="denoise", backup=True
        )
        logger.info("[denoise profile] wrote the matched recast into %s", plate["params_csv"])


def plate_table(report: dict[str, Any]) -> list[dict[str, Any]]:
    """One row per (plate, channel) for display: the statistics, the matched recast and the flags."""
    rows = []
    for key, plate in report["plates"].items():
        for c, s in plate["channels"].items():
            rows.append(
                {
                    "plate": Path(key).name,
                    "channel": int(c),
                    "reference": key == report["reference"],
                    "volumes": s["n_volumes"],
                    "raw_max": int(s["raw_max"]),
                    "black_point": s["black_point"],
                    "anchor": s["anchor"],
                    "anchor_fraction": s["anchor_fraction"],
                    "out_min": s["out_min"],
                    "out_max": s["out_max_matched"],
                    "clip_fraction_max": s["clip_fraction_bounds"][1],
                    "flags": ", ".join([*s.get("outliers", []), *(["clipping"] if s["clip_flag"] else [])]),
                }
            )
    return rows


def profile_request_from_params(project_root: Path, params: dict[str, str] | None = None, **overrides: Any) -> Any:
    """A :class:`~bfs2.types.requests.DenoiseProfileRequest` from a project's denoise_profile_* rows.

    ``overrides`` (any request field) win over the CSV, e.g. from CLI flags or the UI."""
    from bfs2.config.params_io import load_params_csv
    from bfs2.types.requests import DenoiseProfileRequest

    root = Path(project_root).resolve()
    p = params if params is not None else load_params_csv(project_params_csv(root))
    scope: Any = str(overrides.pop("scope", None) or p.get("denoise_profile_scope", "filelist") or "filelist")
    roots = overrides.pop("project_roots", None)
    if roots is None:
        if scope == "projects":
            listed = [s.strip() for s in str(p.get("denoise_profile_project_roots", "")).split(";") if s.strip()]
            roots = listed or [root]
        else:
            roots = [root]
    fields: dict[str, Any] = {
        "scenes": p.get("denoise_profile_scenes", ""),
        "timepoints": p.get("denoise_profile_timepoints", "first") or "first",
        "reference": p.get("denoise_profile_reference", ""),
        "anchor": p.get("denoise_profile_anchor", "percentile") or "percentile",
        "anchor_pct": float(p.get("denoise_profile_anchor_pct", 99.0) or 99.0),
    }
    fields.update({k: v for k, v in overrides.items() if v is not None})
    return DenoiseProfileRequest(output_dir=root, project_roots=[Path(r) for r in roots], scope=scope, **fields)
