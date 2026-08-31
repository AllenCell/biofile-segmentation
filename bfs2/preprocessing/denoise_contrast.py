"""Canonical per-plate denoise contrast-stretch (float->uint16 recast) computation.

This is the SINGLE importable implementation of the "optimize contrast" recast that both the
headless scripts (``bfs2/tools/batch_norm.py`` / ``bfs2/tools/process_and_train.py``) and the Streamlit
GUI use, so all three land the *identical* per-plate ``const_ch{ch}`` recast. It reads the denoise
``float_stats_ch{N}.json`` sidecars a plate's denoise wrote (one per scene) and aggregates them
per-PLATE (median across scenes).

Per FLUORESCENT channel ``ch`` the recast is:

* ``out_min`` = median-across-scenes of the denoised-output modal background (``fs["out_mode"]``).
* ``out_max`` = ``float_stats_out_max_base(project_dir, ch, out_max_percentile)`` x (1 + headroom)
  (OUTPUT P99.99 from the sidecar histogram, so mitotic nuclei / bright CAAX kept below input 1.0
  by a high raw_max are not re-clipped at the output recast); falls back to ``fs["out_p99"]`` x
  (1 + headroom) when no histogram is present.
* ``raw_max`` = ``mult[role]`` x ``base`` where ``base`` = the denoise INPUT median-per-slice-p99
  (``fs["in_median_slice_p99"]``, a debris-robust base), falling back to input p99.9
  (``fs["in_p99_9"]``); ``mult`` = 3.13 for nuclei, 5.87 for cyto, 3.13 for any other FL channel.

Dependency-light on purpose (numpy only — no torch / cupy / streamlit) so the GUI can import it.
"""

from __future__ import annotations

import json
import logging
import math
import re
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

# Preprocessing steps in pipeline order (bfs2 folder names). Only the denoise step is read here,
# but the full map is kept for parity with bfs2/tools/batch_norm.py's STEP_FOLDERS.
STEP_FOLDERS: dict[str, str] = {
    "raw": "Raw_Crop",
    "blackref": "BROffsetCorrected_Crop",
    "attenuation": "BROffsetCorrected_AttenuationCorrected_Crop",
    "denoise": "BROffsetCorrected_AttenuationCorrected_Denoised_Crop",
}

# Denoise contrast-stretch defaults — the SINGLE source of truth for the float_stats recast, shared
# by batch_norm.py's CLI (7_batch_norm.bat), process_and_train.py's --optimize-contrast pass, and the
# Streamlit GUI. Every path MUST land the same recast, so every path reads these.
DEFAULT_HEADROOM = 0.20  # fraction of range left above out_max for mitotic DNA headroom
DEFAULT_OUT_MAX_PERCENTILE = 99.99  # OUTPUT percentile for out_max (before headroom); >99 keeps mitotic/CAAX
DEFAULT_RAW_MAX_MULT: dict[str, float] = {"nuclei": 3.13, "cyto": 5.87}  # raw_max = mult x median-per-slice-p99
DEFAULT_RAW_MAX_MULT_DEFAULT = 3.13  # raw_max multiplier for any other FL channel
# Black-point ceiling as a fraction of the output signal range (out_max). out_min = modal background
# of the denoised float, measured on the FIRST pass — whose per-plate raw_max template can leave a
# bright-background plate's modal background disproportionately high (~0.30 of range vs ~0.10 for a
# well-behaved plate). Applied unchanged as the uint16 black point on the FINAL pass, that over-clips
# dim nuclei. Capping out_min here bounds how aggressive the black point can get, so a bright-
# background plate can't clip more than a well-behaved one; low-background plates (mode below the
# ceiling) are untouched. 0.10 = the ratio the known-good reference plate (3500008807) lands at.
DEFAULT_BLACK_POINT_MAX_FRAC = 0.10


def median(values: list[float]) -> float:
    a = np.asarray([x for x in values if np.isfinite(x)], dtype=np.float64)
    return float(np.median(a)) if a.size else float("nan")


def role_of(channel_index: int, roles: dict[str, int]) -> str:
    for role, idx in roles.items():
        if idx == channel_index:
            return role
    return "other"


def fl_channels(roles: dict[str, int]) -> set[int]:
    """The fluorescent channel indices declared in ``roles`` — every role EXCEPT brightfield.

    Generalizes beyond nuclei+cyto so a third FL channel (e.g. ``membrane``) still receives a recast
    via the ``role_of`` -> ``DEFAULT_RAW_MAX_MULT_DEFAULT`` path; identical to the old nuclei/cyto set
    for the standard layout (roles only ever holds nuclei/cyto/brightfield today)."""
    return {idx for role, idx in roles.items() if role != "brightfield" and idx >= 0}


def read_float_stats_sidecars(project_dir: Path, ch: int) -> dict[str, float] | None:
    """Median float-scale recast stats for channel ``ch`` from the denoise ``float_stats_ch{ch}.json``
    sidecars this plate's denoise wrote (one per scene). Returns the OUTPUT distribution p99/mode
    (post-denoise CP3 float — sets out_max/out_min directly, no back-conversion, no raw_max coupling)
    and the INPUT median-per-slice-p99 (pre-denoise raw — the debris-robust raw_max base) plus p99.9
    (a legacy raw_max candidate / NaN fallback). ``None`` if no sidecars exist."""
    denoise_dir = project_dir / "preprocessed" / STEP_FOLDERS["denoise"]
    out_p99: list[float] = []
    out_mode: list[float] = []
    in_p999: list[float] = []
    in_msp99: list[float] = []
    tile_lows: list[float] = []
    tile_highs: list[float] = []
    if denoise_dir.is_dir():
        for scene in sorted(p for p in denoise_dir.iterdir() if p.is_dir()):
            f = scene / f"float_stats_ch{ch}.json"
            if not f.exists():
                continue
            try:
                d = json.loads(f.read_text()).get(str(ch), {})
            except Exception:  # noqa: BLE001
                continue
            if "p99" in d:
                out_p99.append(float(d["p99"]))
            if "mode" in d:
                out_mode.append(float(d["mode"]))
            if d.get("tile_low") is not None:
                tile_lows.append(float(d["tile_low"]))
            if d.get("tile_high") is not None:
                tile_highs.append(float(d["tile_high"]))
            ins = d.get("input_stats", {})
            if "p99.9" in ins:
                in_p999.append(float(ins["p99.9"]))
            if "median_slice_p99" in ins:
                in_msp99.append(float(ins["median_slice_p99"]))
    if not out_p99:
        return None
    return {
        "out_p99": median(out_p99),
        "out_mode": median(out_mode) if out_mode else 0.0,
        "in_p99_9": median(in_p999) if in_p999 else float("nan"),
        "in_median_slice_p99": median(in_msp99) if in_msp99 else float("nan"),
        # Tile-norm levels (sidecars from BFS >= the #688 denoise): floor =
        # median of the scene floors, ceiling = the brightest scene's ceiling.
        # Finite-filtered like median(): Python's max() is order-dependent with
        # NaN, so one corrupt scene would otherwise poison the plate ceiling.
        "tile_low": median(tile_lows) if tile_lows else float("nan"),
        "tile_high": max(finite_highs)
        if (finite_highs := [v for v in tile_highs if math.isfinite(v)])
        else float("nan"),
    }


def full_percentile_from_hist(counts: list[float], centers: list[float], pct: float) -> float | None:
    """The ``pct``-th percentile (by count mass) of a histogram — the full-distribution percentile in
    the CP3 float scale. Used to set out_max at a percentile above p99 (e.g. p99.9 / p99.99) so bright
    structures preserved by a high raw_max aren't re-clipped at the output recast. ``None`` if empty."""
    c = np.asarray(counts, dtype=float)
    ctr = np.asarray(centers, dtype=float)
    if c.sum() <= 0:
        return None
    cum = np.cumsum(c)
    cum = cum / cum[-1] * 100.0
    idx = min(int(np.searchsorted(cum, pct)), len(ctr) - 1)
    return float(ctr[idx])


def float_stats_out_max_base(project_dir: Path, ch: int, pct: float) -> float | None:
    """Median across this plate's denoise sidecar scenes of the ``pct``-th percentile of the OUTPUT
    distribution (CP3 float scale), from each ``float_stats_ch{ch}.json`` histogram. Feeds out_max at a
    higher percentile than p99 so mitotic nuclei / bright CAAX (kept below input 1.0 by a high raw_max)
    are not re-clipped at the output recast. ``None`` if no usable sidecars."""
    denoise_dir = project_dir / "preprocessed" / STEP_FOLDERS["denoise"]
    vals: list[float] = []
    if denoise_dir.is_dir():
        for scene in sorted(p for p in denoise_dir.iterdir() if p.is_dir()):
            f = scene / f"float_stats_ch{ch}.json"
            if not f.exists():
                continue
            try:
                d = json.loads(f.read_text()).get(str(ch), {})
            except Exception:  # noqa: BLE001
                continue
            h = d.get("histogram", {})
            if h.get("counts") and h.get("bin_centers"):
                v = full_percentile_from_hist(h["counts"], h["bin_centers"], pct)
                if v is not None:
                    vals.append(v)
    return median(vals) if vals else None


def float_stats_recast(fs: dict[str, float], headroom: float, raw_max_val: float) -> dict[str, float]:
    """Denoise recast (CP3 float scale) straight from a ``read_float_stats_sidecars`` summary:
    ``out_min`` = output mode, ``out_max`` = output P99 x (1+headroom), ``raw_max`` = the rounded
    input clamp (>=1). No back-conversion — float_stats are already in the float output scale."""
    return {
        "out_min": float(fs["out_mode"]),
        "out_max": float(fs["out_p99"]) * (1.0 + float(headroom)),
        "raw_max": float(max(1.0, round(raw_max_val))),
    }


def apply_tile_levels_recast(recast: dict[str, float], fs: dict[str, float], headroom: float) -> bool:
    """Overwrite ``out_min``/``out_max`` with the sidecar tile-norm levels, if present.

    Opt-in alternative to the mode/P99.99 endpoints: ``out_min`` = the tile floor
    (median per-tile P1 — the typical local background, robust to spatial
    gradients) and ``out_max`` = the tile ceiling (brightest tile's P99) x
    (1+headroom). Returns True when applied; False (recast untouched) when the
    sidecars predate the tile stats or the levels are degenerate.
    """
    tile_low = float(fs.get("tile_low", float("nan")))
    tile_high = float(fs.get("tile_high", float("nan")))
    # isfinite, not just not-NaN: an inf from a corrupt sidecar would otherwise
    # sail through the comparison and land as an invalid out_max.
    if not math.isfinite(tile_low) or not math.isfinite(tile_high) or tile_high <= tile_low:
        return False
    recast["out_min"] = tile_low
    recast["out_max"] = tile_high * (1.0 + float(headroom))
    return True


def cap_black_point(recast: dict[str, float], max_frac: float = DEFAULT_BLACK_POINT_MAX_FRAC) -> dict[str, float]:
    """Clamp ``recast['out_min']`` to at most ``max_frac * out_max`` (mutates and returns ``recast``).
    No-op when the modal background already sits below the ceiling — only a disproportionately high
    black point (bright-background plate) is pulled down, so dim nuclei aren't clipped to 0."""
    recast["out_min"] = min(float(recast["out_min"]), float(max_frac) * float(recast["out_max"]))
    return recast


def selfcal_recast_endpoints(
    out_float: np.ndarray,
    bg_mode: float,
    *,
    sigma_bg: float = 0.0,
    black_k: float = 0.0,
    out_max_pct: float = DEFAULT_OUT_MAX_PERCENTILE,
    headroom: float = DEFAULT_HEADROOM,
    black_point_max_frac: float = DEFAULT_BLACK_POINT_MAX_FRAC,
) -> tuple[float, float]:
    """One-pass self-calibrating recast endpoints, measured from the SAME denoised float that will
    ship — so there is no Pass-A/Pass-B mismatch (the two-pass optimize-contrast measured on one
    denoise and applied to another, which inflated the black point). Same formula as the two-pass
    recast:

    * ``out_max`` = P{out_max_pct} of the float x (1+headroom) — the P99.99 x 1.20 top-end stretch
      that keeps mitotic DNA / bright CAAX below saturation.
    * ``out_min`` = ``bg_mode + black_k * sigma_bg`` (the black point set ``black_k`` noise-sigma above
      the modal background, clipping the dim noise tail; ``black_k=0`` -> the mode itself), capped at
      ``black_point_max_frac x out_max`` (see :func:`cap_black_point`) so a bright-background stack
      can't clip dim nuclei.

    ``bg_mode``/``sigma_bg`` are passed in (the GPU caller computes them on the volume) so this stays
    a pure, GPU-free, unit-testable function. Returns ``(out_min, out_max)`` in float scale."""
    out_max = float(np.percentile(out_float, out_max_pct)) * (1.0 + float(headroom))
    out_min = min(float(bg_mode) + float(black_k) * float(sigma_bg), float(black_point_max_frac) * out_max)
    return out_min, out_max


def const_ch_edits(ch: int, recast: dict[str, float]) -> dict[str, str]:
    """The params-CSV edits for a denoise recast dict (from ``float_stats_recast``): the three
    ``const_ch{ch}`` thresholds + ``denoise_method``."""
    return {
        f"const_ch{ch}_raw_max": str(int(recast["raw_max"])),
        f"const_ch{ch}_out_min": f"{recast['out_min']:.6g}",
        f"const_ch{ch}_out_max": f"{recast['out_max']:.6g}",
        "denoise_method": "Constant Rescaling",
    }


def compute_optimize_contrast_edits(
    project_dir: Path,
    roles: dict[str, int],
    headroom: float = DEFAULT_HEADROOM,
    out_max_percentile: float = DEFAULT_OUT_MAX_PERCENTILE,
    use_tile_levels: bool = False,
    raw_max_mult: dict[str, float] | None = None,
    raw_max_mult_default: float = DEFAULT_RAW_MAX_MULT_DEFAULT,
) -> dict[str, str]:
    """Optimal ``const_ch{ch}`` recast edits for ONE processed plate, from the denoise
    ``float_stats_ch{N}.json`` sidecars it wrote. Mirrors ``batch_norm.compute_and_write``'s
    float_stats path (i.e. ``7_batch_norm.bat``) so the "optimize contrast" re-run lands the same
    recast a per-plate batch-norm would:

    * ``out_min`` = modal background of the denoised float (``fs["out_mode"]``).
    * ``out_max`` = OUTPUT **P99.99** x (1+headroom), not P99 — so mitotic nuclei / bright CAAX kept
      below input 1.0 by a high raw_max aren't re-clipped at the output recast.
    * ``raw_max`` = ``mult[role]`` x median-per-slice-p99 of the denoise INPUT (debris-robust base;
      nuclei 3.13 / cyto 5.87), falling back to input p99.9 when the sidecar lacks the slice stat.

    Returns ``{}`` if no FL channel has a usable sidecar (then the CSV's existing recast is left
    as-is)."""
    if raw_max_mult is None:
        raw_max_mult = DEFAULT_RAW_MAX_MULT
    edits: dict[str, str] = {}
    for ch in sorted(fl_channels(roles)):
        fs = read_float_stats_sidecars(project_dir, ch)
        if not fs or fs["out_p99"] <= 0:
            continue
        base = fs.get("in_median_slice_p99", float("nan"))
        if math.isnan(base):
            base = fs.get("in_p99_9", float("nan"))
        if math.isnan(base):
            continue
        role = role_of(ch, roles)
        mult = raw_max_mult.get(role, raw_max_mult_default)
        recast = float_stats_recast(fs, headroom, mult * base)
        # out_max at the higher output percentile (P99.99); keep fs["out_p99"] only if unavailable.
        omb = float_stats_out_max_base(project_dir, ch, out_max_percentile)
        if omb is not None:
            recast["out_max"] = omb * (1.0 + headroom)
        if use_tile_levels:
            # Opt-in: tile-norm levels replace the mode/percentile endpoints
            # (falls through to them when the sidecars predate the tile stats).
            apply_tile_levels_recast(recast, fs, headroom)
        cap_black_point(recast)
        edits.update(const_ch_edits(ch, recast))
    return edits


# ---------------------------------------------------------------------------
# Per-POSITION (per-scene) recast — same formula, single-scene aggregation (NO median)
# ---------------------------------------------------------------------------
#
# Scene<->filelist-row mapping (traced from the pipeline; see below for the sources).
# ----------------------------------------------------------------------------------
# The filelist has ONE ROW PER POSITION: ``bfs2/io/filelist_generator.py`` expands each
# input file into one row per scene, emitting the columns ``path`` and ``scene_index``
# (``CSV_COLUMN_ORDER``). Preprocessing's raw extractor
# (``bfs2/preprocessing/raw_extraction.py`` -> ``scene_folder = output_dir / f"{raw_path_stem}_S{scene_idx}"``,
# with ``raw_path_stem = scene_stem(path)``) writes each scene's outputs under
# ``{scene_stem(path)}_S{scene_index}``. The denoise step's ``float_stats_ch{ch}.json`` sidecars
# therefore live at::
#
#     <project_dir>/preprocessed/BROffsetCorrected_AttenuationCorrected_Denoised_Crop/{scene_stem(path)}_S{scene_index}/
#
# ``scene_stem`` (``bfs2/utils/path_utils.py``) is the SINGLE canonical namer shared by the
# producer (raw_extraction) and every consumer that re-derives a scene folder from a filelist
# ``path`` (segmentation/tracking/features selection, ``bfs batch``). So the mapping from a
# filelist row -> its output scene dir is DETERMINISTIC (no ambiguity): ``scene_stem(row.path)``
# + ``_S`` + ``row.scene_index``. We match on file stem + scene_index, exactly as the rest of
# the pipeline does.


def read_float_stats_single_scene(scene_dir: Path, ch: int) -> dict[str, float] | None:
    """Float-scale recast stats for channel ``ch`` from ONE scene's ``float_stats_ch{ch}.json``.

    The single-scene analogue of :func:`read_float_stats_sidecars` — SAME dict shape
    (``out_p99`` / ``out_mode`` / ``in_p99_9`` / ``in_median_slice_p99``) but NO cross-scene
    median (per-position varies the constant BETWEEN positions, so each position reads only its
    own sidecar). ``None`` if the sidecar is missing/unreadable or lacks the output ``p99``."""
    f = scene_dir / f"float_stats_ch{ch}.json"
    if not f.exists():
        return None
    try:
        d = json.loads(f.read_text()).get(str(ch), {})
    except Exception:  # noqa: BLE001
        return None
    if "p99" not in d:
        return None
    ins = d.get("input_stats", {})
    return {
        "out_p99": float(d["p99"]),
        "out_mode": float(d["mode"]) if "mode" in d else 0.0,
        "in_p99_9": float(ins["p99.9"]) if "p99.9" in ins else float("nan"),
        "in_median_slice_p99": float(ins["median_slice_p99"]) if "median_slice_p99" in ins else float("nan"),
        "tile_low": float(d["tile_low"]) if d.get("tile_low") is not None else float("nan"),
        "tile_high": float(d["tile_high"]) if d.get("tile_high") is not None else float("nan"),
    }


def float_stats_out_max_base_single_scene(scene_dir: Path, ch: int, pct: float) -> float | None:
    """The ``pct``-th OUTPUT percentile from ONE scene's ``float_stats_ch{ch}.json`` histogram.

    Single-scene analogue of :func:`float_stats_out_max_base` (no median). Feeds out_max at a
    percentile above p99 so bright structures kept below 1.0 by a high raw_max aren't re-clipped
    at the output recast. ``None`` if the sidecar has no usable histogram."""
    f = scene_dir / f"float_stats_ch{ch}.json"
    if not f.exists():
        return None
    try:
        d = json.loads(f.read_text()).get(str(ch), {})
    except Exception:  # noqa: BLE001
        return None
    h = d.get("histogram", {})
    if h.get("counts") and h.get("bin_centers"):
        return full_percentile_from_hist(h["counts"], h["bin_centers"], pct)
    return None


def compute_optimize_contrast_edits_per_scene(
    scene_dir: Path,
    roles: dict[str, int],
    headroom: float = DEFAULT_HEADROOM,
    out_max_percentile: float = DEFAULT_OUT_MAX_PERCENTILE,
    use_tile_levels: bool = False,
    raw_max_mult: dict[str, float] | None = None,
    raw_max_mult_default: float = DEFAULT_RAW_MAX_MULT_DEFAULT,
) -> dict[str, str]:
    """Optimal ``const_ch{ch}`` recast edits for ONE scene (position) from its own denoise
    ``float_stats_ch{N}.json`` sidecar.

    Identical formula to :func:`compute_optimize_contrast_edits` (out_min = modal background,
    out_max = OUTPUT P99.99 x (1+headroom), raw_max = mult x median-per-slice-p99 with input-p99.9
    fallback) but computed from a SINGLE scene dir — no cross-scene median. This is the
    "Constant Rescaling" recast held constant across all timepoints WITHIN this position; only the
    value BETWEEN positions varies. Returns ``{}`` if no FL channel has a usable sidecar here."""
    if raw_max_mult is None:
        raw_max_mult = DEFAULT_RAW_MAX_MULT
    edits: dict[str, str] = {}
    for ch in sorted(fl_channels(roles)):
        fs = read_float_stats_single_scene(scene_dir, ch)
        if not fs or fs["out_p99"] <= 0:
            continue
        base = fs.get("in_median_slice_p99", float("nan"))
        if math.isnan(base):
            base = fs.get("in_p99_9", float("nan"))
        if math.isnan(base):
            continue
        role = role_of(ch, roles)
        mult = raw_max_mult.get(role, raw_max_mult_default)
        recast = float_stats_recast(fs, headroom, mult * base)
        omb = float_stats_out_max_base_single_scene(scene_dir, ch, out_max_percentile)
        if omb is not None:
            recast["out_max"] = omb * (1.0 + headroom)
        if use_tile_levels:
            apply_tile_levels_recast(recast, fs, headroom)
        cap_black_point(recast)
        edits.update(const_ch_edits(ch, recast))
    return edits


def scene_dir_for_row(project_dir: Path, path: str, scene_index: int) -> Path:
    """The denoise output scene dir a filelist row maps to: ``{scene_stem(path)}_S{scene_index}``
    under ``preprocessed/<denoise-step>/`` (see the mapping note above)."""
    from bfs2.utils.path_utils import scene_stem

    denoise_dir = Path(project_dir) / "preprocessed" / STEP_FOLDERS["denoise"]
    return denoise_dir / f"{scene_stem(path)}_S{int(scene_index)}"


def iter_scene_dir_rows(project_dir: Path, rows: list[dict]) -> list[tuple[Path, int]]:
    """Map each filelist row -> its output scene dir, best-effort.

    ``rows`` are filelist records (dicts with at least ``path``; ``scene_index`` defaults to 0
    when blank/missing). Returns ``(scene_dir, row_index)`` pairs; rows with a blank ``path`` are
    skipped. The mapping is deterministic (file stem + scene_index) — the same rule the producer
    and every other consumer use — so there is no ambiguity to resolve."""
    pairs: list[tuple[Path, int]] = []
    for i, row in enumerate(rows):
        path = row.get("path")
        if path is None or (isinstance(path, float) and math.isnan(path)):
            continue
        path = str(path).strip()
        if not path:
            continue
        si_raw = row.get("scene_index", 0)
        if si_raw is None or (isinstance(si_raw, float) and math.isnan(si_raw)) or str(si_raw).strip() == "":
            si = 0
        else:
            si = int(float(si_raw))
        pairs.append((scene_dir_for_row(project_dir, path, si), i))
    return pairs


def clear_const_ch_params(params_csv: Path, channels: list[int]) -> None:
    """Clear (REMOVE) the ``const_ch{ch}_raw_max/out_min/out_max`` rows from a params CSV for the
    given channels, so the per-position filelist columns become the single source of the recast.

    Removal (not an empty Value) is REQUIRED: the denoise runner treats a key as "unset" only when
    it is absent (``if k not in params``) and does ``int(params.get("const_chN_raw_max", 2000))`` —
    an empty Value survives ``load_params_csv`` and ``int("")`` would crash. Idempotent (removing an
    already-absent row is a no-op)."""
    import pandas as pd

    params_csv = Path(params_csv)
    if not params_csv.exists():
        return
    keys = {k for ch in channels for k in (f"const_ch{ch}_raw_max", f"const_ch{ch}_out_min", f"const_ch{ch}_out_max")}
    df = pd.read_csv(params_csv, keep_default_na=False, na_values=[""])
    if "Parameter" not in df.columns:
        return
    df = df[~df["Parameter"].astype(str).isin(keys)]
    df.to_csv(params_csv, index=False)


def write_per_position_contrast(
    project_dir: Path,
    filelist_path: Path,
    roles: dict[str, int],
    headroom: float = DEFAULT_HEADROOM,
    params_csv: Path | None = None,
    use_tile_levels: bool = False,
) -> dict[int, dict[str, str]]:
    """Compute the per-position (per-scene) recast and write it as PER-ROW filelist columns.

    For each (scene_dir, filelist row) pair it computes that scene's own recast
    (:func:`compute_optimize_contrast_edits_per_scene`) and writes the SAME key names used in the
    params CSV — ``const_ch{ch}_out_min`` / ``const_ch{ch}_out_max`` / ``const_ch{ch}_raw_max`` —
    into that row of the filelist CSV (adding the columns if absent, preserving all existing
    columns/rows/order). The params CSV's ``const_ch{ch}_*`` keys are then CLEARED (removed) so a
    value lives in exactly ONE place, and ``denoise_method`` is set to ``Constant Rescaling`` there
    (per-position only varies the constant BETWEEN positions; it is still held constant across
    timepoints within a position). Idempotent.

    Returns a ``{row_index: edits}`` map of the const_ch edits written per row (for logging/tests)."""
    import pandas as pd

    project_dir = Path(project_dir)
    filelist_path = Path(filelist_path)
    channels = sorted(fl_channels(roles))
    col_keys = [f"const_ch{ch}_{s}" for ch in channels for s in ("out_min", "out_max", "raw_max")]

    df = pd.read_csv(filelist_path, keep_default_na=False, na_values=[""])
    # Ensure per-row columns exist and are string-typed so assigning "0.03" never dtype-clashes.
    for key in col_keys:
        if key not in df.columns:
            df[key] = ""
        df[key] = df[key].astype(object)

    rows = df.to_dict(orient="records")
    written: dict[int, dict[str, str]] = {}
    for scene_dir, ridx in iter_scene_dir_rows(project_dir, rows):
        edits = compute_optimize_contrast_edits_per_scene(
            scene_dir, roles, headroom=headroom, use_tile_levels=use_tile_levels
        )
        # Only the const_ch thresholds go per-row; denoise_method stays global in the params CSV.
        row_edits = {k: v for k, v in edits.items() if k != "denoise_method"}
        if not row_edits:
            continue
        for key, val in row_edits.items():
            df.at[ridx, key] = val
        written[ridx] = row_edits

    # No scene produced a usable sidecar (denoise not run yet / Pass A failed): change NOTHING.
    # Otherwise a pre-denoise "Optimize (position)" click would wipe the plate's tuned const_ch out
    # of the params CSV while callers report "recast left as-is" / "run denoise first".
    if not written:
        return {}

    df.to_csv(filelist_path, index=False)

    # Single-source-of-truth: clear the const_ch keys in the params CSV, keep Constant Rescaling on.
    pcsv = Path(params_csv) if params_csv is not None else project_dir / "configs" / "processing_parameters.csv"
    if pcsv.exists():
        clear_const_ch_params(pcsv, channels)
        from bfs2.config.params_io import update_params_in_csv

        update_params_in_csv(pcsv, {"denoise_method": "Constant Rescaling"}, stage_hint="denoise")

    return written


# ---------------------------------------------------------------------------
# Denoise-runner precedence: resolve const_ch{ch}_* per (file, scene) ROW
# ---------------------------------------------------------------------------
#
# The denoise runner turns const_ch{ch}_raw_max/out_min/out_max into the CP3
# constant-rescale command. Those thresholds can now live in TWO places:
#   * per-row filelist columns (per-POSITION mode, written by
#     :func:`write_per_position_contrast`), or
#   * configs/processing_parameters.csv (plate / GUI-constant mode).
# Precedence, resolved once per (file, scene) row and then held CONSTANT across
# that position's timepoints:
#     per-row filelist const_ch{ch}_*  ->  params-csv const_ch{ch}_*  ->  default
# Only the ``filelist-row`` source ever overlays a new value; the params-csv and
# default cases leave the value where it already is, so a run with no per-row
# columns is byte-identical downstream to before this precedence existed.

_CONST_CH_SUFFIXES = ("raw_max", "out_min", "out_max")
_CONST_CH_RE = re.compile(r"^const_ch(\d+)_(?:raw_max|out_min|out_max)$")


def _cell_or_none(val: object) -> str | None:
    """Trimmed string of a cell value, or ``None`` when it is blank / NaN / missing."""
    if val is None:
        return None
    if isinstance(val, float) and math.isnan(val):
        return None
    s = str(val).strip()
    return s or None


def _row_get(row: object, key: str) -> object:
    """Read ``key`` from a filelist row that may be a dict, a pandas Series, or an
    ``itertuples`` namedtuple. Returns ``None`` when the key is absent."""
    if row is None:
        return None
    getter = getattr(row, "get", None)  # dict / pandas Series
    if callable(getter):
        try:
            return getter(key)
        except Exception:  # noqa: BLE001
            return None
    return getattr(row, key, None)  # namedtuple


def extract_row_const_ch(row: object) -> dict[str, str]:
    """The non-empty ``const_ch{ch}_raw_max/out_min/out_max`` cells of a filelist row as a plain
    ``{key: str}`` dict (empty when the row carries none — i.e. plate mode). Accepts a dict, a
    pandas Series, or an ``itertuples`` namedtuple."""
    if hasattr(row, "_fields"):  # namedtuple (itertuples) — check FIRST: tuple.index is a method
        keys: list[str] = list(row._fields)  # type: ignore[attr-defined]
    elif isinstance(row, dict):
        keys = list(row.keys())
    elif hasattr(row, "index"):  # pandas Series
        keys = [str(k) for k in row.index]  # type: ignore[attr-defined]
    else:
        keys = []
    out: dict[str, str] = {}
    for k in keys:
        if _CONST_CH_RE.match(str(k)):
            v = _cell_or_none(_row_get(row, k))
            if v is not None:
                out[str(k)] = v
    return out


def resolve_const_ch_recast(ch: int, row: object, params: dict | None) -> tuple[str, dict[str, str]]:
    """Resolve the ``const_ch{ch}_raw_max/out_min/out_max`` recast for ONE channel with precedence
    per (file, scene) row: per-row filelist columns -> ``params`` (processing_parameters.csv) ->
    default. ``row`` is a filelist row (dict / Series / namedtuple) or ``None``.

    Returns ``(source, values)`` where ``source`` is ``"filelist-row"`` | ``"params-csv"`` |
    ``"default"`` and ``values`` is the resolved ``{const_ch{ch}_*: str}`` (empty for
    ``"default"`` so the runner's own default applies). When the row supplies any of the three
    keys the source is ``"filelist-row"`` and blank row keys fall back to the params-csv value."""
    keys = {s: f"const_ch{ch}_{s}" for s in _CONST_CH_SUFFIXES}
    row_vals = {s: _cell_or_none(_row_get(row, keys[s])) for s in _CONST_CH_SUFFIXES}
    csv_vals = {s: _cell_or_none((params or {}).get(keys[s])) for s in _CONST_CH_SUFFIXES}
    if any(v is not None for v in row_vals.values()):
        values: dict[str, str] = {}
        for s in _CONST_CH_SUFFIXES:
            v = row_vals[s] if row_vals[s] is not None else csv_vals[s]
            if v is not None:
                values[keys[s]] = v
        return "filelist-row", values
    if any(v is not None for v in csv_vals.values()):
        return "params-csv", {keys[s]: csv_vals[s] for s in _CONST_CH_SUFFIXES if csv_vals[s] is not None}  # type: ignore[misc]
    return "default", {}


def _const_ch_channels(row: object, params: dict | None) -> list[int]:
    """Sorted channel indices that carry a ``const_ch{ch}_*`` key in the row OR in params."""
    chans: set[int] = set()
    for k in extract_row_const_ch(row):
        m = _CONST_CH_RE.match(k)
        if m:
            chans.add(int(m.group(1)))
    for k in params or {}:
        m = _CONST_CH_RE.match(str(k))
        if m:
            chans.add(int(m.group(1)))
    return sorted(chans)


def resolve_const_ch_params(params: dict, row: object, *, scene_label: str = "") -> dict:
    """Return ``params`` with each channel's ``const_ch{ch}_*`` recast resolved per
    :func:`resolve_const_ch_recast` (filelist-row -> params-csv -> default), logging one INFO line
    per channel naming the source for scene ``scene_label``.

    Only the ``filelist-row`` source overlays new values; ``params-csv`` and ``default`` leave the
    value where it already is, so when no row carries const_ch columns the returned params is equal
    in content to the input and the built command is byte-identical to before. Returns the original
    object unchanged when neither the row nor params carry any const_ch key (e.g. dynamic mode)."""
    channels = _const_ch_channels(row, params)
    if not channels:
        return params
    new_params = dict(params)
    scene = f" scene={scene_label}" if scene_label else ""
    for ch in channels:
        source, values = resolve_const_ch_recast(ch, row, params)
        if source == "filelist-row":
            new_params.update(values)
        detail = (
            ", ".join(f"{k.split('_', 1)[1]}={v}" for k, v in sorted(values.items())) if values else "runner default"
        )
        logger.info("[denoise] const_ch%d recast source=%s%s (%s)", ch, source, scene, detail)
    return new_params


def const_ch_signature(params: dict) -> tuple[tuple[str, str], ...]:
    """Stable signature of the ``const_ch{ch}_*`` recast in ``params`` for grouping scenes that can
    share ONE denoise subprocess. Scenes whose resolved recast is identical (every scene in plate
    mode) share a signature and stay batched; per-position scenes with distinct recasts do not."""
    return tuple(sorted((str(k), str(v)) for k, v in params.items() if _CONST_CH_RE.match(str(k))))
