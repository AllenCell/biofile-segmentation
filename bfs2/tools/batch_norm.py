"""Per-plate batch normalization for the denoise float->uint16 recast.

Goal: denoised stacks across plates (different laser powers / imaging sessions) should
land in a consistent intensity range so the label-free model is stable. For each plate,
per FLUORESCENT channel, from the **denoise output** this computes:

* ``out_min`` = the **modal background** of the denoised float (for BOTH channels; the optional
  ``--nuclei-low-pct`` > 0 lifts it to mode + that percentile above the mode), and
* ``out_max`` = **P<--out-max-percentile> x (1 + headroom)** (default **P99.99**, matching the high
  ``--raw-max-percentile``) so mitotic nuclei / bright CAAX kept below input 1.0 at the input clamp are
  not re-clipped at the output recast; the headroom leaves further room above it. Pass 99 for legacy p99.

and from the pre-denoise step (default the z-attenuation-corrected input):

* ``raw_max`` = the ``--raw-max-percentile`` of the input (default **P99.99**), scanned **full-Z**
  (``--raw-max-stride 1``) so sparse Z-localized bright structures (mitotic nuclei / bright CAAX) are
  counted. P99.9 clips the top 0.1%% at the input clamp — those structures saturate before denoise;
  P99.99 keeps them below input 1.0 while still excluding hot pixels.

These become ``const_ch{ch}_raw_max`` / ``const_ch{ch}_out_min`` / ``const_ch{ch}_out_max``
(+ ``denoise_method=Constant Rescaling``). Both configs are kept per plate for comparison:
``processing_parameters_no_batch_norm.csv`` (untouched baseline) and
``processing_parameters_batch_norm.csv``; the canonical ``processing_parameters.csv`` is
pointed at the batch-norm version so a denoise re-run recasts each plate to a consistent
range. Every chosen value (incl. the headroom used) is recorded in ``batch_norm_report.csv``.

Verification (does per-plate norm actually equalize the batches?): ``batch_norm_zscore.csv``
gives, per (stage, channel), the global z-score mean/std and the **cross-plate CV** of the
per-plate mean/std. Run this on a no-batch-norm run and again after applying + re-denoising:
the denoise-stage cross-plate CV should drop.

Brightfield is **report-only** -- its P1..P99 intensity range is tracked because low-range
brightfield tends to lower label-free prediction accuracy vs full-range brightfield.

Usage::

    python -m bfs2.tools.batch_norm --project-root <root> --headroom 0.20 \
        [--barcodes 3500008771,3500008806] [--dry-run]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

from bfs2.utils.channel_naming import parse_channel_index

# Preprocessing steps in pipeline order (bfs2 folder names).
STEP_FOLDERS: dict[str, str] = {
    "raw": "Raw_Crop",
    "blackref": "BROffsetCorrected_Crop",
    "attenuation": "BROffsetCorrected_AttenuationCorrected_Crop",
    "denoise": "BROffsetCorrected_AttenuationCorrected_Denoised_Crop",
}

# Denoise contrast-stretch defaults — the SINGLE source of truth for the float_stats recast, shared
# by batch_norm.py's CLI (7_batch_norm.bat) and process_and_train.py's --optimize-contrast pass
# (3_batch_process / 5_process_and_train). Both paths MUST land the same recast, so both read these.
DEFAULT_HEADROOM = 0.20  # fraction of range left above out_max for mitotic DNA headroom
DEFAULT_OUT_MAX_PERCENTILE = 99.99  # OUTPUT percentile for out_max (before headroom); >99 keeps mitotic/CAAX
DEFAULT_RAW_MAX_MULT: dict[str, float] = {"nuclei": 3.13, "cyto": 5.87}  # raw_max = mult x median-per-slice-p99
DEFAULT_RAW_MAX_MULT_DEFAULT = 3.13  # raw_max multiplier for any other FL channel


# ---------------------------------------------------------------------------
# Pure metrics (numpy-only, unit-tested)
# ---------------------------------------------------------------------------


def compute_mode(volume: Any, bins: int = 256) -> float:
    """Modal (most common) intensity via a histogram over the robust [P0.5, P99.5] range."""
    import numpy as np

    v = np.asarray(volume, dtype=np.float64).ravel()
    if v.size == 0:
        return float("nan")
    lo, hi = (float(x) for x in np.percentile(v, [0.5, 99.5]))
    if hi <= lo:
        return float(np.median(v))
    counts, edges = np.histogram(v, bins=bins, range=(lo, hi))
    idx = int(np.argmax(counts))
    return float((edges[idx] + edges[idx + 1]) / 2.0)


def percentile_above(volume: Any, threshold: float, pct: float) -> float:
    """The ``pct``-th percentile of voxels strictly above ``threshold`` (falls back to
    ``threshold`` if none are above it)."""
    import numpy as np

    v = np.asarray(volume, dtype=np.float64).ravel()
    above = v[v > threshold]
    if above.size == 0:
        return float(threshold)
    return float(np.percentile(above, pct))


def compute_volume_stats(
    volume: Any, low_pct: float = 1.0, high_pct: float = 99.0, raw_max_pct: float = 99.9
) -> dict[str, float]:
    """Per-volume stats used for both batch-norm params and z-score verification. ``raw_max_at_pct``
    is the ``raw_max_pct``-th percentile — the input clamp for raw_max; on the pre-denoise stage it
    should be computed full-Z (stride 1) so sparse bright structures (mitotic nuclei, bright CAAX)
    are counted rather than clipped."""
    import numpy as np

    vol3d = np.asarray(volume, dtype=np.float64)
    # Median over z-slices of the per-slice p99 — a debris-robust raw_max base. A few
    # apoptotic/mitotic bright-outlier slices inflate a whole-volume p99.9 (and thus
    # raw_max_at_pct) but not the median of per-slice p99s, so this keeps raw_max from
    # input-clipping dim interphase nuclei. NaN when the volume isn't 3D (ZYX).
    median_slice_p99 = float(np.median(np.percentile(vol3d, 99, axis=(1, 2)))) if vol3d.ndim == 3 else float("nan")
    v = vol3d.ravel()
    if v.size == 0:
        keys = (
            "mean",
            "std",
            "mode",
            "p1",
            "p50",
            "p99",
            "p99_9",
            "p_high",
            "out_min",
            "range_p1_p99",
            "raw_max_at_pct",
            "median_slice_p99",
        )
        return {k: float("nan") for k in keys}
    mode = compute_mode(v)
    p1, p50, p99, p99_9 = (float(x) for x in np.percentile(v, [1, 50, 99, 99.9]))
    return {
        "mean": float(v.mean()),
        "std": float(v.std()),
        "mode": mode,
        "p1": p1,
        "p50": p50,
        "p99": p99,
        "p99_9": p99_9,
        "p_high": float(np.percentile(v, high_pct)),
        "out_min": percentile_above(v, mode, low_pct),
        "range_p1_p99": p99 - p1,
        "raw_max_at_pct": float(np.percentile(v, raw_max_pct)),
        "median_slice_p99": median_slice_p99,
    }


def uint16_to_float_scale(u: float, old_out_min: float, old_out_max: float) -> float:
    """Invert the denoise recast: a uint16 value in the denoised output maps back to the CP3
    float-output value that produced it. The recast was
    ``uint16 = (f - old_out_min)/(old_out_max - old_out_min) * 65535`` (in range), so
    ``f = u/65535 * (old_out_max - old_out_min) + old_out_min``. Needed because out_min/out_max
    are MEASURED in the uint16 output but APPLIED as thresholds on the float output."""
    return float(u) / 65535.0 * (float(old_out_max) - float(old_out_min)) + float(old_out_min)


def batch_norm_params(
    out_min: float,
    p_high: float,
    raw_max: float,
    headroom: float,
    old_out_min: float = 0.0,
    old_out_max: float = 65535.0,
) -> dict[str, float]:
    """Denoise recast params, in the CP3 FLOAT-output scale the recast applies. ``out_min`` and
    ``p_high`` are measured in the uint16 denoised output and are back-converted to the float
    scale using the plate's OLD ``const_ch`` recast (``old_out_min``/``old_out_max``), so
    ``out_max`` actually stretches the float p99 to full range. ``raw_max`` is the input
    (attenuation) scale and is left as-is. Defaults (0, 65535) reproduce the identity mapping for
    a plate whose prior recast was the full-range default."""
    f_out_min = uint16_to_float_scale(out_min, old_out_min, old_out_max)
    f_p_high = uint16_to_float_scale(p_high, old_out_min, old_out_max)
    return {
        "out_min": float(f_out_min),
        "out_max": float(f_p_high) * (1.0 + float(headroom)),
        "raw_max": float(max(1.0, round(raw_max))),
    }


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
    """The params-CSV edits for a denoise recast dict (from ``batch_norm_params`` /
    ``float_stats_recast``): the three ``const_ch{ch}`` thresholds + ``denoise_method``."""
    return {
        f"const_ch{ch}_raw_max": str(int(recast["raw_max"])),
        f"const_ch{ch}_out_min": f"{recast['out_min']:.6g}",
        f"const_ch{ch}_out_max": f"{recast['out_max']:.6g}",
        "denoise_method": "Constant Rescaling",
    }


def cross_plate_cv(values: list[float]) -> float:
    """std/|mean| across plates (batch-consistency; lower = more consistent). NaN if <2 finite."""
    import numpy as np

    a = np.asarray([x for x in values if np.isfinite(x)], dtype=np.float64)
    if a.size < 2:
        return float("nan")
    m = float(a.mean())
    return float(a.std() / abs(m)) if m != 0 else float("nan")


def role_of(channel_index: int, roles: dict[str, int]) -> str:
    for role, idx in roles.items():
        if idx == channel_index:
            return role
    return "other"


def median(values: list[float]) -> float:
    import numpy as np

    a = np.asarray([x for x in values if np.isfinite(x)], dtype=np.float64)
    return float(np.median(a)) if a.size else float("nan")


# ---------------------------------------------------------------------------
# I/O (guarded heavy deps)
# ---------------------------------------------------------------------------


def read_roles(params_csv: Path) -> dict[str, int]:
    keymap = {"nuclei_channel_index": "nuclei", "cyto_channel_index": "cyto", "bf_channel_index": "brightfield"}
    roles: dict[str, int] = {}
    with open(params_csv, newline="") as fh:
        for row in csv.reader(fh):
            if len(row) >= 2 and row[0].strip() in keymap:
                val = row[1].strip()
                if val.lstrip("-").isdigit() and int(val) >= 0:
                    roles[keymap[row[0].strip()]] = int(val)
    return roles


def read_denoise_method(params_csv: Path) -> str:
    """The plate's ``denoise_method`` value (e.g. ``Constant (self-calibrated)``, ``Constant Rescaling``,
    ``Dynamic``), or ``""`` if the key is absent. Used to detect a self-calibrated (one-pass) config so
    ``--optimize-contrast`` (the two-pass Constant Rescaling path) is not applied on top of it."""
    with open(params_csv, newline="") as fh:
        for row in csv.reader(fh):
            if len(row) >= 2 and row[0].strip() == "denoise_method":
                return row[1].strip()
    return ""


def read_recast(params_csv: Path, ch: int) -> tuple[float, float]:
    """The plate's current ``(const_ch{ch}_out_min, const_ch{ch}_out_max)`` recast thresholds —
    the ones that produced the denoised output being scanned — so measured uint16 stats can be
    back-converted to the CP3 float scale. Falls back to the recast's own defaults (0.0, 65535.0)
    only when the keys are genuinely absent."""
    out_min, out_max = 0.0, 65535.0
    keys = {f"const_ch{ch}_out_min": "min", f"const_ch{ch}_out_max": "max"}
    with open(params_csv, newline="") as fh:
        for row in csv.reader(fh):
            if len(row) >= 2 and row[0].strip() in keys and row[1].strip():
                try:
                    val = float(row[1])
                except ValueError:
                    continue
                if keys[row[0].strip()] == "min":
                    out_min = val
                else:
                    out_max = val
    return out_min, out_max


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


def percentile_above_from_hist(counts: list[float], centers: list[float], threshold: float, pct: float) -> float | None:
    """The ``pct``-th percentile (by count mass) among histogram bins whose center is strictly above
    ``threshold`` — a mode-subtracted floor computed from a float_stats sidecar histogram, so it
    stays in the CP3 float scale. ``pct <= 0`` returns ``threshold`` itself (out_min = the mode).
    ``None`` if there is no mass above ``threshold``."""
    import numpy as np

    c = np.asarray(counts, dtype=float)
    ctr = np.asarray(centers, dtype=float)
    mask = ctr > threshold
    if not mask.any() or c[mask].sum() <= 0:
        return None
    if pct <= 0:
        return float(threshold)
    cum = np.cumsum(c[mask])
    cum = cum / cum[-1] * 100.0
    idx = min(int(np.searchsorted(cum, pct)), int(mask.sum()) - 1)
    return float(ctr[mask][idx])


def float_stats_out_min_above_mode(project_dir: Path, ch: int, low_pct: float) -> float | None:
    """Median across this plate's denoise sidecar scenes of ``percentile_above(mode, low_pct)`` in the
    CP3 float scale, from each ``float_stats_ch{ch}.json`` histogram (computed pre-clamp, so it is
    correct even when the on-disk uint16 was over-clipped). Lifts a channel's out_min above the modal
    background — e.g. to clip 640-channel biliverdin autofluorescence — while staying sample-adaptive.
    ``None`` if no usable sidecars."""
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
            if "mode" in d and h.get("counts") and h.get("bin_centers"):
                v = percentile_above_from_hist(h["counts"], h["bin_centers"], float(d["mode"]), low_pct)
                if v is not None:
                    vals.append(v)
    return median(vals) if vals else None


def full_percentile_from_hist(counts: list[float], centers: list[float], pct: float) -> float | None:
    """The ``pct``-th percentile (by count mass) of a histogram — the full-distribution percentile in
    the CP3 float scale. Used to set out_max at a percentile above p99 (e.g. p99.9 / p99.99) so bright
    structures preserved by a high raw_max aren't re-clipped at the output recast. ``None`` if empty."""
    import numpy as np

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


def set_params_value(params_csv: Path, key: str, value: str, stage: str = "denoise") -> None:
    """Update or append a param row (idempotent)."""
    with open(params_csv, newline="") as fh:
        rows = list(csv.reader(fh))
    found = False
    for r in rows:
        if r and r[0].strip() == key:
            if len(r) >= 2:
                r[1] = value
            found = True
    if not found:
        rows.append([key, value, stage, "Batch-norm (auto)"])
    with open(params_csv, "w", newline="") as fh:
        csv.writer(fh, quoting=csv.QUOTE_MINIMAL).writerows(rows)


def _read_volume(path: Path, stride_z: int):
    import numpy as np
    import tifffile

    arr = np.asarray(tifffile.imread(str(path)))
    if stride_z > 1 and arr.ndim >= 3:
        arr = arr[::stride_z]
    return arr


def scan_plate(
    project_dir: Path,
    roles: dict[str, int],
    stride_z: int,
    low_pct: float,
    high_pct: float,
    raw_max_pct: float = 99.9,
    raw_max_source: str = "attenuation",
    raw_max_stride: int = 1,
) -> list[dict[str, Any]]:
    """Per (stage, channel) aggregated stats (median across that plate's scenes). The pre-denoise
    ``raw_max_source`` stage is scanned at ``raw_max_stride`` (default 1 = full-Z) so the raw_max
    percentile isn't blind to Z-localized sparse bright structures; other stages use ``stride_z``."""
    import numpy as np  # noqa: F401 — used via median()

    barcode = project_dir.name
    pre = project_dir / "preprocessed"
    # collect per (stage, channel) -> list of per-scene stat dicts
    acc: dict[tuple[str, int], list[dict[str, float]]] = {}
    for step, folder in STEP_FOLDERS.items():
        step_dir = pre / folder
        if not step_dir.is_dir():
            continue
        stride = raw_max_stride if step == raw_max_source else stride_z
        for scene_dir in sorted(p for p in step_dir.iterdir() if p.is_dir()):
            for tif in sorted(scene_dir.glob("*.tif")):
                ch = parse_channel_index(tif.name)
                if ch is None:
                    continue
                try:
                    vol = _read_volume(tif, stride)
                except Exception as exc:  # noqa: BLE001
                    print(f"  WARNING: could not read {tif}: {exc}", file=sys.stderr)
                    continue
                acc.setdefault((step, ch), []).append(compute_volume_stats(vol, low_pct, high_pct, raw_max_pct))

    rows: list[dict[str, Any]] = []
    for (step, ch), scenes in sorted(acc.items()):
        agg = {k: median([s[k] for s in scenes]) for k in scenes[0]}
        rows.append({"barcode": barcode, "stage": step, "channel": ch, "role": role_of(ch, roles), **agg})
    return rows


def _fl_channels(roles: dict[str, int]) -> set[int]:
    # Every role except brightfield (so a 3rd FL channel still gets a recast); matches
    # bfs2.preprocessing.denoise_contrast.fl_channels, which rebinds over this fallback.
    return {idx for role, idx in roles.items() if role != "brightfield" and idx >= 0}


def _suffixed(path: Path, suffix: str) -> Path:
    return path.with_name(f"{path.stem}_{suffix}{path.suffix}")


def write_batch_norm_variants(params_csv: Path, edits: dict[str, str]) -> tuple[Path, Path]:
    """Keep both configs on record for comparison. Snapshots the ORIGINAL params as
    ``*_no_batch_norm.csv`` (once), writes ``*_batch_norm.csv`` = original + the batch-norm
    edits, and points the canonical ``processing_parameters.csv`` at the batch-norm version
    so a denoise re-run applies it. Applying onto the preserved baseline makes re-runs
    idempotent. Returns ``(no_batch_norm_path, batch_norm_path)``."""
    import shutil

    no_bn = _suffixed(params_csv, "no_batch_norm")
    bn = _suffixed(params_csv, "batch_norm")
    if not no_bn.exists():
        shutil.copyfile(params_csv, no_bn)  # true baseline, snapshotted once
    with open(no_bn, newline="") as fh:
        rows = list(csv.reader(fh))
    seen: set[str] = set()
    for r in rows:
        if r and r[0].strip() in edits:
            if len(r) >= 2:
                r[1] = edits[r[0].strip()]
            seen.add(r[0].strip())
    for k, v in edits.items():
        if k not in seen:
            rows.append([k, v, "denoise", "Batch-norm (auto)"])
    with open(bn, "w", newline="") as fh:
        csv.writer(fh, quoting=csv.QUOTE_MINIMAL).writerows(rows)
    shutil.copyfile(bn, params_csv)  # canonical = batch-norm so re-run uses it
    return no_bn, bn


def compute_and_write(
    rows: list[dict[str, Any]],
    roles_by_barcode: dict[str, dict[str, int]],
    params_by_barcode: dict[str, Path],
    *,
    headroom: float,
    raw_max_source: str,
    apply: bool,
    raw_max_percentile: float = 99.9,
    float_stats_by_barcode: dict[str, dict[int, dict[str, float] | None]] | None = None,
    nuclei_low_pct: float = 0.0,
    out_min_black_point: float = 0.0,
    out_max_percentile: float = 99.99,
    raw_max_mult_by_role: dict[str, float] | None = None,
    raw_max_mult_default: float = 3.13,
    project_dirs_by_barcode: dict[str, Path] | None = None,
) -> list[dict[str, Any]]:
    """Derive per-plate/channel batch-norm params from the scanned stats, (optionally) write
    them into each plate's params CSV, and return the auditable per-channel report rows."""
    by_bc_stage_ch: dict[tuple[str, str, int], dict[str, Any]] = {
        (r["barcode"], r["stage"], r["channel"]): r for r in rows
    }
    report: list[dict[str, Any]] = []
    edits_by_bc: dict[str, dict[str, str]] = {}
    for barcode, roles in roles_by_barcode.items():
        fl = _fl_channels(roles)
        for ch in sorted({r["channel"] for r in rows if r["barcode"] == barcode}):
            denoise = by_bc_stage_ch.get((barcode, "denoise", ch))
            src = by_bc_stage_ch.get((barcode, raw_max_source, ch)) or by_bc_stage_ch.get((barcode, "attenuation", ch))
            role = role_of(ch, roles)
            entry: dict[str, Any] = {
                "barcode": barcode,
                "channel": ch,
                "role": role,
                "headroom": headroom,
                "raw_max_source": raw_max_source,
            }
            if denoise:
                entry.update({"mode": denoise["mode"], "out_min": denoise["out_min"], "p99": denoise["p99"]})
            fs = (float_stats_by_barcode or {}).get(barcode, {}).get(ch)
            if ch in fl and fs and fs["out_p99"] > 0:
                # ROBUST path: the denoise float_stats sidecar gives out_min/out_max directly in the
                # CP3 float scale (final raw_max already applied) — no back-conversion, no coupling.
                # raw_max = mult[role] x median-over-z of the per-slice p99 of the denoise INPUT. This
                # median-of-per-slice-p99 base is robust to debris-heavy slices (apoptotic/mitotic
                # bright outliers) that inflate a whole-volume p99.9 and input-clip dim interphase
                # nuclei. Prefer the full-Z scan's median-per-slice-p99 (src, captures Z-localized
                # sparse structure), else the sidecar's; fall back to p99.9 only when neither exists.
                base = fs.get("in_median_slice_p99", float("nan"))
                if src and "median_slice_p99" in src and src["median_slice_p99"] == src["median_slice_p99"]:
                    base = src["median_slice_p99"]
                if base != base:  # NaN → fall back to p99.9 (sidecar, then full-Z scan)
                    base = fs.get("in_p99_9", float("nan"))
                    if base != base and src:
                        base = src["p99"] if raw_max_percentile < 99.9 else src["p99_9"]
                mult = (raw_max_mult_by_role or {}).get(role, raw_max_mult_default)
                raw_max_val = mult * base
                entry["raw_max_mult"] = mult
                bn = float_stats_recast(fs, headroom, raw_max_val)
                proj = (project_dirs_by_barcode or {}).get(barcode)
                if proj is None and barcode in params_by_barcode:
                    proj = params_by_barcode[barcode].parent.parent
                # out_min = the modal background of the denoised float (fs["out_mode"], set by
                # float_stats_recast) for BOTH channels — the USER-APPROVED recast. The optional
                # nuclei_low_pct override (default 0) lifts out_min to mode + P{nuclei_low_pct} above
                # the modal background, e.g. to clip biliverdin on the nuclei/640 channel.
                # Stays sample-adaptive (the mode drifts per sample/plate).
                if nuclei_low_pct > 0 and proj:
                    ov = float_stats_out_min_above_mode(proj, ch, nuclei_low_pct)
                    if ov is not None:
                        bn["out_min"] = ov
                        entry["out_min_low_pct"] = nuclei_low_pct
                # out_max at a higher output percentile (p99.9/p99.99) so bright structures preserved by
                # a high raw_max are not re-clipped at the output recast. Default 99 keeps fs["out_p99"].
                if out_max_percentile > 99.0 and proj:
                    omb = float_stats_out_max_base(proj, ch, out_max_percentile)
                    if omb is not None:
                        bn["out_max"] = omb * (1.0 + headroom)
                        entry["out_max_percentile"] = out_max_percentile
                # out_min_black_point: place out_min at a UNIFORM uint16 black point for BOTH FL
                # channels (out_min = mode + (BP/65535)*(out_max - mode)). Unlike a percentile, a
                # fixed uint16 black point lands identically on 488 and 640 (a given uint16 sits at
                # a different percentile per channel), which is how the user sets the lower LUT.
                # Computed AFTER the out_max override so it uses the FINAL out_max.
                if out_min_black_point > 0:
                    bp = float(out_min_black_point)
                    bn["out_min"] = bn["out_min"] + (bp / 65535.0) * (bn["out_max"] - bn["out_min"])
                    entry["out_min_black_point"] = bp
                entry.update(
                    {
                        "raw_max": bn["raw_max"],
                        "out_min": bn["out_min"],
                        "out_max": bn["out_max"],
                        "recast_source": "float_stats",
                        "batch_normed": True,
                    }
                )
                edits_by_bc.setdefault(barcode, {}).update(const_ch_edits(ch, bn))
            elif ch in fl and denoise and src:
                # FALLBACK: no sidecar — back-convert the uint16-measured out_min/out_max to the CP3
                # float scale using the recast that produced this plate's denoised output. Read from
                # the pristine *_no_batch_norm.csv snapshot when present — a prior batch-norm run
                # mutates the canonical const_ch, so reading it would back-convert with the wrong scale.
                old_out_min, old_out_max = (0.0, 65535.0)
                if barcode in params_by_barcode:
                    recast_src = _suffixed(params_by_barcode[barcode], "no_batch_norm")
                    if not recast_src.exists():
                        recast_src = params_by_barcode[barcode]
                    old_out_min, old_out_max = read_recast(recast_src, ch)
                raw_max_stat = (
                    src["raw_max_at_pct"]
                    if src.get("raw_max_at_pct") == src.get("raw_max_at_pct") and "raw_max_at_pct" in src
                    else (src["p99"] if raw_max_percentile < 99.9 else src["p99_9"])
                )
                bn = batch_norm_params(
                    denoise["out_min"], denoise["p_high"], raw_max_stat, headroom, old_out_min, old_out_max
                )
                entry.update(
                    {
                        "raw_max": bn["raw_max"],
                        "out_min": bn["out_min"],  # written value (float scale), overrides the uint16 measurement
                        "out_max": bn["out_max"],
                        "old_out_min": old_out_min,
                        "old_out_max": old_out_max,
                        "recast_source": "back_converted",
                        "batch_normed": True,
                    }
                )
                edits_by_bc.setdefault(barcode, {}).update(const_ch_edits(ch, bn))
            else:
                # Brightfield / non-FL: report-only (track the intensity range).
                bf = by_bc_stage_ch.get((barcode, raw_max_source, ch)) or by_bc_stage_ch.get(
                    (barcode, "attenuation", ch)
                )
                if bf:
                    entry.update({"p1": bf["p1"], "p99": bf["p99"], "range_p1_p99": bf["range_p1_p99"]})
                entry["batch_normed"] = False
            report.append(entry)

    # Save both configs (no_batch_norm baseline + batch_norm) per plate for comparison.
    if apply:
        for barcode, edits in edits_by_bc.items():
            if barcode in params_by_barcode:
                no_bn, bn_path = write_batch_norm_variants(params_by_barcode[barcode], edits)
                print(f"  {barcode}: wrote {bn_path.name} + {no_bn.name}; canonical -> batch_norm")
    return report


def zscore_verification(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Per (stage, ROLE): global mean/std and the cross-plate CV of per-plate mean/std.

    Grouped by role rather than physical channel index so plates with different channel
    layouts still pool — e.g. nuclei at ch0 on Nikon2, ch1 on Nikon0, ch3 on Nikon1 all
    contribute to one 'nuclei' group. Grouping by index instead would scatter them into
    singleton groups (CV=nan) and make the cross-plate verification meaningless. The physical
    indices that contributed are recorded in ``channels``."""
    import numpy as np

    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in rows:
        groups.setdefault((r["stage"], r["role"]), []).append(r)
    out: list[dict[str, Any]] = []
    for (stage, role), rs in sorted(groups.items()):
        means = [r["mean"] for r in rs]
        stds = [r["std"] for r in rs]
        channels = sorted({int(r["channel"]) for r in rs})
        out.append(
            {
                "stage": stage,
                "role": role,
                "channels": ",".join(str(c) for c in channels),
                "n_plates": len(rs),
                "global_mean": float(np.nanmean(means)) if means else float("nan"),
                "global_std": float(np.nanmean(stds)) if stds else float("nan"),
                "mean_cross_plate_cv": cross_plate_cv(means),
                "std_cross_plate_cv": cross_plate_cv(stds),
            }
        )
    return out


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})


def _discover_projects(root: Path, want: list[str]) -> list[Path]:
    if (root / "configs" / "processing_parameters.csv").exists():
        return [root]
    projects: list[Path] = []
    for child in sorted(p for p in root.iterdir() if p.is_dir()) if root.is_dir() else []:
        if (child / "configs" / "processing_parameters.csv").exists() and (not want or child.name in want):
            projects.append(child)
    return projects


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--project-root", required=True, help="Root holding <barcode>/ processed project folders.")
    p.add_argument("--barcodes", default="all", help="Comma list of barcodes, or 'all'.")
    p.add_argument(
        "--headroom", type=float, default=DEFAULT_HEADROOM, help="Fraction of headroom above P99 (default 0.20 = 20%%)."
    )
    p.add_argument(
        "--raw-max-source",
        default="attenuation",
        choices=list(STEP_FOLDERS),
        help="Pre-denoise step scanned for the raw_max input clamp; default the denoise input.",
    )
    p.add_argument(
        "--low-pct", type=float, default=1.0, help="Lower percentile above the mode for out_min (default 1)."
    )
    p.add_argument(
        "--nuclei-low-pct",
        type=float,
        default=0.0,
        help="Percentile ABOVE the modal background for out_min, applied to ALL FL channels "
        "(float_stats path). Default 0 = out_min AT the modal background (the USER-APPROVED recast, "
        "for BOTH channels). Set >0 to lift out_min to mode + P{this}, e.g. to clip biliverdin on the "
        "nuclei/640 channel. Sample-adaptive.",
    )
    p.add_argument(
        "--out-min-black-point",
        type=float,
        default=0.0,
        help="Uniform uint16 BLACK POINT for out_min on BOTH FL channels: out_min = mode + "
        "(this/65535)*(out_max - mode). 0 = disabled. Unlike --nuclei-low-pct (a percentile that lands "
        "at different uint16 values per channel), a fixed black point matches the lower LUT threshold "
        "the same way on 488 and 640. Overrides the modal/low-pct out_min when > 0.",
    )
    p.add_argument(
        "--raw-max-mult-nuclei",
        type=float,
        default=DEFAULT_RAW_MAX_MULT["nuclei"],
        help="raw_max multiplier for the nuclei channel: raw_max = this x median-per-slice-p99 of the "
        "denoise input. Default 3.13 (recalibrated for the debris-robust median base).",
    )
    p.add_argument(
        "--raw-max-mult-cyto",
        type=float,
        default=DEFAULT_RAW_MAX_MULT["cyto"],
        help="raw_max multiplier for the cyto channel: raw_max = this x median-per-slice-p99 (brighter "
        "-> larger, ~no clip). Default 5.87 (recalibrated for the debris-robust median base).",
    )
    p.add_argument(
        "--raw-max-mult-default",
        type=float,
        default=DEFAULT_RAW_MAX_MULT_DEFAULT,
        help="raw_max multiplier for any other FL channel: raw_max = this x median-per-slice-p99. Default 3.13.",
    )
    p.add_argument("--high-pct", type=float, default=99.0, help="Upper percentile for out_max before headroom (99).")
    p.add_argument(
        "--out-max-percentile",
        type=float,
        default=DEFAULT_OUT_MAX_PERCENTILE,
        help="Output percentile for out_max (float_stats path), before headroom. Default 99.99 (matches "
        "the high --raw-max-percentile) so mitotic nuclei / bright CAAX preserved at the input aren't "
        "re-clipped to 65535 at the output recast. Pass 99 for the legacy p99 behavior. Sample-adaptive.",
    )
    p.add_argument(
        "--raw-max-percentile",
        type=float,
        default=99.99,
        help="Percentile of the pre-denoise (attenuation) input used for raw_max (the input clamp). "
        "Default 99.99: p99.9 clips the top 0.1%% (mitotic nuclei / bright CAAX saturate at input); "
        "99.99 keeps them below input 1.0 while excluding hot pixels. 99.999 keeps even more bright signal.",
    )
    p.add_argument(
        "--raw-max-stride",
        type=int,
        default=1,
        help="Z-stride for the raw_max (pre-denoise) scan only. Default 1 = full-Z so Z-localized "
        "sparse mitotic nuclei are counted (they are missed by --stride-z subsampling).",
    )
    p.add_argument("--stride-z", type=int, default=4, help="Sample every Nth Z-slice (default 4; 1=all).")
    p.add_argument("--output", default="", help="Report CSV (default <project-root>/batch_norm_report.csv).")
    p.add_argument("--dry-run", action="store_true", help="Compute + report only; do NOT edit any params CSV.")
    p.add_argument(
        "--allow-single",
        action="store_true",
        help="Allow running on a single barcode (batch norm normally needs >= 2 to normalize across).",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    root = Path(args.project_root)
    want = [b.strip() for b in args.barcodes.split(",") if b.strip() and b.strip().lower() != "all"]
    projects = _discover_projects(root, want)
    if not projects:
        print(f"No processed projects under {root}.", file=sys.stderr)
        return 1
    if len(projects) < 2 and not args.allow_single:
        print(
            f"Batch normalization needs >= 2 processed barcodes to normalize across (found {len(projects)}: "
            f"{', '.join(p.name for p in projects)}). Process more plates, or pass --allow-single to "
            "normalize this one plate on its own.",
            file=sys.stderr,
        )
        return 1

    all_rows: list[dict[str, Any]] = []
    roles_by_bc: dict[str, dict[str, int]] = {}
    params_by_bc: dict[str, Path] = {}
    for proj in projects:
        params = proj / "configs" / "processing_parameters.csv"
        roles = read_roles(params)
        roles_by_bc[proj.name] = roles
        params_by_bc[proj.name] = params
        print(f"Scanning {proj.name} (roles={roles}) ...")
        all_rows.extend(
            scan_plate(
                proj,
                roles,
                args.stride_z,
                args.low_pct,
                args.high_pct,
                raw_max_pct=args.raw_max_percentile,
                raw_max_source=args.raw_max_source,
                raw_max_stride=args.raw_max_stride,
            )
        )
    if not all_rows:
        print("No preprocessed TIFFs found (run processing first).", file=sys.stderr)
        return 1

    # Prefer the denoise float_stats sidecars (robust, correct-scale) over uint16 back-conversion.
    float_stats_by_bc: dict[str, dict[int, dict[str, float] | None]] = {}
    for proj in projects:
        fl = _fl_channels(roles_by_bc[proj.name])
        float_stats_by_bc[proj.name] = {ch: read_float_stats_sidecars(proj, ch) for ch in fl}
    n_fs = sum(1 for m in float_stats_by_bc.values() for v in m.values() if v)
    print(f"Float-stats sidecars found for {n_fs} FL channel(s); using them where present.")

    apply = not args.dry_run
    report = compute_and_write(
        all_rows,
        roles_by_bc,
        params_by_bc,
        headroom=args.headroom,
        raw_max_source=args.raw_max_source,
        apply=apply,
        raw_max_percentile=args.raw_max_percentile,
        float_stats_by_barcode=float_stats_by_bc,
        nuclei_low_pct=args.nuclei_low_pct,
        out_min_black_point=args.out_min_black_point,
        out_max_percentile=args.out_max_percentile,
        raw_max_mult_by_role={"nuclei": args.raw_max_mult_nuclei, "cyto": args.raw_max_mult_cyto},
        raw_max_mult_default=args.raw_max_mult_default,
        project_dirs_by_barcode={p.name: p for p in projects},
    )
    zscore = zscore_verification(all_rows)

    out = Path(args.output) if args.output else root / "batch_norm_report.csv"
    zpath = out.with_name(out.stem.replace("report", "zscore") if "report" in out.stem else out.stem + "_zscore")
    zpath = zpath.with_suffix(".csv")
    report_fields = [
        "barcode",
        "channel",
        "role",
        "batch_normed",
        "headroom",
        "raw_max_source",
        "mode",
        "out_min",
        "p99",
        "out_max",
        "raw_max",
        "recast_source",
        "old_out_min",
        "old_out_max",
        "p1",
        "range_p1_p99",
    ]
    zscore_fields = [
        "stage",
        "role",
        "channels",
        "n_plates",
        "global_mean",
        "global_std",
        "mean_cross_plate_cv",
        "std_cross_plate_cv",
    ]
    _write_csv(out, report, report_fields)
    _write_csv(zpath, zscore, zscore_fields)

    print(
        f"\n{'[dry-run] would apply' if args.dry_run else 'Applied'} per-plate denoise batch-norm "
        f"(headroom={args.headroom:.0%}, raw_max_source={args.raw_max_source})."
    )
    print(f"Wrote {out} and {zpath}.")
    normed = [r for r in report if r.get("batch_normed")]
    print(f"  {len(normed)} FL channel(s) normalized across {len(projects)} plate(s).")
    print("\n=== z-score verification (cross-plate CV; lower=more consistent) ===")
    for z in zscore:
        print(
            f"  {z['stage']:12} {z['role']:11} (ch {z['channels']}, n={z['n_plates']}) "
            f"mean-CV={z['mean_cross_plate_cv']:.3f} std-CV={z['std_cross_plate_cv']:.3f}"
        )
    print(
        "\nRe-run denoise (bat 3/5) to apply the new const_ch recast. Re-run this tool on the "
        "before/after outputs and compare the denoise-stage cross-plate CV to confirm it dropped."
        if apply
        else "\nDry-run: nothing written. Drop --dry-run to apply."
    )
    return 0


# ---------------------------------------------------------------------------
# Canonical shared implementation (single source of truth)
# ---------------------------------------------------------------------------
# The float_stats denoise-contrast recast lives in ``bfs2.preprocessing.denoise_contrast`` so the
# headless scripts AND the Streamlit GUI call ONE implementation. Prefer it: when bfs2 is importable
# (every real environment — the package is installed editable), the canonical functions REBIND the
# module-level names below, so batch_norm.py, process_and_train.py and the GUI can never drift. The
# local definitions above are kept only as a fallback for contexts where ``import bfs2`` fails (e.g.
# running ``bfs2/tools/batch_norm.py`` by path without the package installed).
try:
    from bfs2.preprocessing.denoise_contrast import (
        DEFAULT_HEADROOM,
        DEFAULT_OUT_MAX_PERCENTILE,
        DEFAULT_RAW_MAX_MULT,
        DEFAULT_RAW_MAX_MULT_DEFAULT,
        compute_optimize_contrast_edits,
        const_ch_edits,
        float_stats_out_max_base,
        float_stats_recast,
        full_percentile_from_hist,
        median,
        read_float_stats_sidecars,
        role_of,
    )
    from bfs2.preprocessing.denoise_contrast import fl_channels as _fl_channels
except Exception:  # noqa: BLE001 — bfs2 not importable here; keep the local fallback definitions above.

    def compute_optimize_contrast_edits(
        project_dir: Path,
        roles: dict[str, int],
        headroom: float = DEFAULT_HEADROOM,
        out_max_percentile: float = DEFAULT_OUT_MAX_PERCENTILE,
        # Present so this mirror's signature matches the real function's (#697
        # added it there and not here). This fallback cannot honour it --
        # apply_tile_levels_recast lives in bfs2.preprocessing.denoise_contrast,
        # which is by definition unimportable on this path -- so it refuses
        # rather than silently returning the non-tile numbers for an opt-in the
        # caller explicitly asked for.
        use_tile_levels: bool = False,
        raw_max_mult: dict[str, float] | None = None,
        raw_max_mult_default: float = DEFAULT_RAW_MAX_MULT_DEFAULT,
    ) -> dict[str, str]:
        """Fallback mirror of ``bfs2.preprocessing.denoise_contrast.compute_optimize_contrast_edits``
        (used only when bfs2 is not importable)."""
        if use_tile_levels:
            raise RuntimeError(
                "use_tile_levels=True needs bfs2.preprocessing.denoise_contrast, which is not "
                "importable here, so batch_norm's fallback cannot apply tile-norm levels. "
                "Run this from an environment where bfs2 imports, or set "
                "denoise_recast_use_tile_levels=False."
            )
        import math

        if raw_max_mult is None:
            raw_max_mult = DEFAULT_RAW_MAX_MULT
        edits: dict[str, str] = {}
        for ch in sorted(_fl_channels(roles)):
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
            omb = float_stats_out_max_base(project_dir, ch, out_max_percentile)
            if omb is not None:
                recast["out_max"] = omb * (1.0 + headroom)
            edits.update(const_ch_edits(ch, recast))
        return edits


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)
