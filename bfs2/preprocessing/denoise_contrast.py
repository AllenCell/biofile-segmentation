"""Canonical per-plate denoise contrast-stretch (float->uint16 recast) computation.

This is the SINGLE importable implementation of the "optimize contrast" recast that both the
headless scripts (``scripts/batch_norm.py`` / ``scripts/process_and_train.py``) and the Streamlit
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
import math
from pathlib import Path

import numpy as np

# Preprocessing steps in pipeline order (bfs2 folder names). Only the denoise step is read here,
# but the full map is kept for parity with scripts/batch_norm.py's STEP_FOLDERS.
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
        edits.update(const_ch_edits(ch, recast))
    return edits
