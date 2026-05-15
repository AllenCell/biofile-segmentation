
"""
z_norm_timebleach_gpu_v7_2.py — Depth (Z) attenuation + time photobleaching normalization for 3D stacks.

WHAT'S NEW (v7.2)
  • Low-memory streaming writer:
      --stream_write True   (default) → writes TIFF pages per small z-chunk (no full out array).
      Uses TiffWriter with zlib + predictor in BigTIFF; stable with multi-worker runs.
  • Input memmap:
      --read_memmap True    (default) → tries tifffile.memmap() for inputs (saves a copy).
  • GPU & host cleanup per file:
      Frees CuPy pools and calls gc.collect() to prevent memory creep.
  • Auto boost region along Z:
      --z_boost_min_auto {none,max_hi,max_stat,fit_start}
      (final threshold = max(auto, --z_boost_min_index, --z_boost_min_frac * Z))

RECAP (v7.1 & earlier)
  • Per-slice robust quantiles → Δ_z, fit along z (exp tail from peak) and along time (exp/MA/auto).
  • Linear per-slice transform: (I - B_z) * g_z * g_t. No histogram warping.
  • Uniform per-file scale_factor prevents high-end clipping when recasting to original dtype.
  • CSVs: per-slice gains, SNR before/after, modeled Δ post, scale_factor.
  • Fit export & reuse:
      TIME:  time_model_params.csv, time_model_series.csv
      Z:     z_fit_params.csv  (z_fit_start, exp a/b, target, etc.)
  • QC PDF with time curves and Z overlays (raw Δ_z, Δ̂_z, post, fit start).
  • Prepass collects per-timepoint SNR; the QC plot shows it on a right-side axis.
  • Plot annotations include exp equation y = exp(a + b·t) and RMSEs for both fits.
  • MA smoothing now pads with reflect to remove endpoint slope artifacts.
  • New time_edge_trim parameter (default 3) trims the first/last frames for robust exponential fitting, and the exp fit is computed on a smoothed series.

EXAMPLE (memory-safe defaults; 2 workers OK on 64 GB for ~2 GB stacks)
  python z_norm_timebleach_gpu_v7_2.py run "D:/in" "D:/out" ^
    --pattern "*_T*.tif" --use_gpu True --apply_gain True ^
    --z_model exp --z_fit_auto max_hi --z_boost_min_auto fit_start ^
    --time_model exp --time_window 7 ^
    --boost_only_z True --boost_only_t True --target_percentile 60 --max_gain 6 ^
    --prepass_fast True --xy_stride 16 --nz_samples 5 ^
    --z_chunk 32 --full_xy_stride 2 --z_apply_chunk 16 ^
    --stream_write True --read_memmap True --workers 2 ^
    --save_fits True --save_z_fits True --save_plots True

How to tune fits:
Run as before; optionally tune:
--time_edge_trim 3 (increase if first/last frames are outliers)
--time_window 7 for MA window

Diagnostic plots description:

SNR (purple, dashed): before any normalization. It’s computed from the raw data during the prepass, not after Z/time gains.
SNR y-axis meaning: median across z-planes per timepoint, i.e., median_z of per-slice SNR where SNR_z = (q_hi − q_bg) / (0.5·(q_84 − q_16)). For a Gaussian, (0.5·(q_84 − q_16)is an unbiased, scale-robust estimate of σ and is more outlier-resistant than sample std.
“M_t data” (blue dots): per-timepoint median_z(Δ̂z), where Δ_z = (q_hi − q_bg) per z-slice and Δ̂_z is that curve smoothed along z (per the selected z_model), all from the raw data prior to normalization.
Note: If you run in “reuse time fits” mode without recomputing, the SNR curve may be omitted because SNR isn’t re-estimated in that path.


REUSE (skip both prepasses)
  python z_norm_timebleach_gpu_v7_2.py run "D:/in" "D:/out2" ^
    --use_gpu True --apply_gain True ^
    --reuse_time_params "D:/out/time_model_params.csv" ^
    --reuse_time_series "D:/out/time_model_series.csv" ^
    --reuse_z_fits "D:/out/z_fit_params.csv" ^
    --z_boost_min_auto fit_start --boost_only_z True --boost_only_t True
    
    python z_norm_timebleach_gpu_cursor_v7.2_FixPixelOverflow_nosuffix_SNR_MAFixFit.py run "D:\CAAX_488_H2B_640_BF_1HrTimelapse\CAAX_denoised_Max_2000_P99_20000_DenoiseMax_2_SequentialRescale" "D:\CAAX_488_H2B_640_BF_1HrTimelapse\CAAX_denoised_Max_2000_P99_20000_DenoiseMax_2_SequentialRescale_IntNormalized_Boostonly_cursor_v7.2_FixPixelOverflow_noSuffix_SNR_MAFixFit" --pattern "*_T*.tif" --use_gpu True --apply_gain True --z_model exp --time_model exp --max_gain 10 --z_chunk 32 --prepass_fast True --xy_stride 16 --nz_samples 5 --full_xy_stride 2 --boost_only_z True --boost_only_t True --target_percentile 60 --z_fit_auto max_hi --z_boost_min_auto fit_start --z_apply_chunk 16 --stream_write False --read_memmap True --workers 2 --save_fits True --save_z_fits True --save_plots True
    
    python z_norm_timebleach_gpu_cursor_v7.2_FixPixelOverflow_nosuffix_SNR_MAFixFit.py run "D:\CAAX_488_H2B_640_BF_1HrTimelapse\H2B_denoised_Max_500_P99_20000_DenoiseMax_3.5_SequentialRescale" "D:\CAAX_488_H2B_640_BF_1HrTimelapse\H2B_denoised_Max_500_P99_20000_DenoiseMax_3.5_SequentialRescale_IntNormalized_Boostonly_cursor_v7.2_FixPixelOverflow_noSuffix_SNR_MAFitFix_EXPTimeFit" --pattern "*_T*.tif" --use_gpu True --apply_gain True --z_model exp --time_model exp --max_gain 10 --z_chunk 32 --prepass_fast True --xy_stride 16 --nz_samples 5 --full_xy_stride 2 --boost_only_z True --boost_only_t True --target_percentile 60 --z_fit_auto max_hi --z_boost_min_auto fit_start --z_apply_chunk 16 --stream_write False --read_memmap True --workers 2 --save_fits True --save_z_fits True --save_plots True
    
    
New switches you’ll want: 
--time_model auto, --time_edge_trim 3, --time_auto_exp_margin 0.98 (set to 1.0 if you want “lower RMSE wins” strictly).
If you want to force exponential time model change --time_model exp (plots still show both fits, but exp is applied).

 
    python z_norm_timebleach_gpu_cursor_v7.2_FixPixelOverflow_nosuffix_SNR_MAFixFit_v2.py run "D:\CAAX_488_H2B_640_BF_1HrTimelapse\H2B_denoised_Max_500_P99_20000_DenoiseMax_3.5_SequentialRescale" "D:\CAAX_488_H2B_640_BF_1HrTimelapse\H2B_denoised_Max_500_P99_20000_DenoiseMax_3.5_SequentialRescale_IntNormalized_Boostonly_cursor_v7.2_FixPixelOverflow_noSuffix_SNR_MAFitFix_AutoTimeFit_v2" --pattern "*_T*.tif" --use_gpu True --apply_gain True --z_model exp --time_model auto --time_window 7 --time_edge_trim 3 --time_auto_exp_margin 0.98 --max_gain 10 --z_chunk 32 --prepass_fast True --xy_stride 16 --nz_samples 5 --full_xy_stride 2 --boost_only_z True --boost_only_t True --target_percentile 60 --z_fit_auto max_hi --z_boost_min_auto fit_start --z_apply_chunk 16 --stream_write False --read_memmap True --workers 2 --save_fits True --save_z_fits True --save_plots True
    
    python z_norm_timebleach_gpu_cursor_v7.2_FixPixelOverflow_nosuffix_SNR_MAFixFit_v2.py run "D:\CAAX_488_H2B_640_BF_1HrTimelapse\CAAX_denoised_Max_2000_P99_20000_DenoiseMax_2_SequentialRescale" "D:\CAAX_488_H2B_640_BF_1HrTimelapse\CAAX_denoised_Max_2000_P99_20000_DenoiseMax_2_SequentialRescale_IntNormalized_Boostonly_cursor_v7.2_FixPixelOverflow_noSuffix_SNR_MAFitFix_AutoTimeFit_v2" --pattern "*_T*.tif" --use_gpu True --apply_gain True --z_model exp --time_model auto --time_window 7 --time_edge_trim 3 --time_auto_exp_margin 0.98 --max_gain 10 --z_chunk 32 --prepass_fast True --xy_stride 16 --nz_samples 5 --full_xy_stride 2 --boost_only_z True --boost_only_t True --target_percentile 60 --z_fit_auto max_hi --z_boost_min_auto fit_start --z_apply_chunk 16 --stream_write False --read_memmap True --workers 2 --save_fits True --save_z_fits True --save_plots True
    
    python z_norm_timebleach_gpu_cursor_v7.2_FixPixelOverflow_nosuffix_SNR_MAFixFit_v2.py run "D:\CAAX_488_H2B_640_BF_1HrTimelapse\CAAX_BlackRefSubtracted_DenoisedPerTimepoint_codex" "D:\CAAX_488_H2B_640_BF_1HrTimelapse\CAAX_BlackRefSubtracted_DenoisedPerTimepoint_codex\IntNormalized_Boostonly_cursor_v7.2_FixPixelOverflow_noSuffix_SNR_MAFitFix_AutoTimeFit_v2" --pattern "*_T*.tif" --use_gpu True --apply_gain True --z_model exp --time_model auto --time_window 7 --time_edge_trim 3 --time_auto_exp_margin 0.98 --max_gain 10 --z_chunk 32 --prepass_fast True --xy_stride 16 --nz_samples 5 --full_xy_stride 2 --boost_only_z True --boost_only_t True --target_percentile 60 --z_fit_auto max_hi --z_boost_min_auto fit_start --z_apply_chunk 16 --stream_write False --read_memmap True --workers 2 --save_fits True --save_z_fits True --save_plots True
    
    python z_norm_timebleach_gpu_cursor_v7.2_FixPixelOverflow_nosuffix_SNR_MAFixFit_v2.py run "D:\\CAAX_488_H2B_640_BF_1HrTimelapse\\CAAX_BlackRefSubtracted" "D:\CAAX_488_H2B_640_BF_1HrTimelapse\CAAX_BlackRefSubtracted_IntNormalized_Boostonly_cursor_v7.2_FixPixelOverflow_noSuffix_SNR_MAFitFix_AutoTimeFit_v2" --pattern "*_T*.tif" --use_gpu True --apply_gain True --z_model exp --time_model auto --time_window 7 --time_edge_trim 3 --time_auto_exp_margin 0.98 --max_gain 10 --z_chunk 32 --prepass_fast True --xy_stride 16 --nz_samples 5 --full_xy_stride 2 --boost_only_z True --boost_only_t True --target_percentile 60 --z_fit_auto max_hi --z_boost_min_auto fit_start --z_apply_chunk 16 --stream_write False --read_memmap True --workers 2 --save_fits True --save_z_fits True --save_plots True
    
    python z_norm_timebleach_gpu_cursor_v7.2_FixPixelOverflow_nosuffix_SNR_MAFixFit_v2.py run "F:\\2D_3D_CAAX_488_H2B_640\\CAAX_BlackRefSubtracted" "F:\\2D_3D_CAAX_488_H2B_640\\CAAX_BlackRefSubtracted_IntNormalized_Boostonly_cursor_v7.2_FixPixelOverflow_noSuffix_SNR_MAFitFix_AutoTimeFit_v2" --pattern "*_T*.tif" --use_gpu True --apply_gain True --z_model exp --time_model auto --time_window 7 --time_edge_trim 3 --time_auto_exp_margin 0.98 --max_gain 10 --z_chunk 32 --prepass_fast True --xy_stride 16 --nz_samples 5 --full_xy_stride 2 --boost_only_z True --boost_only_t True --target_percentile 60 --z_fit_auto max_hi --z_boost_min_auto fit_start --z_apply_chunk 16 --stream_write False --read_memmap True --workers 2 --save_fits True --save_z_fits True --save_plots True
    
    
"""

from __future__ import annotations
import re, csv, logging, gc
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np
from tifffile import imread, imwrite, TiffWriter
from tifffile import memmap as tiff_memmap
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
import fire
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import pandas as pd

# ---------------- GPU (CuPy) ----------------
_HAVE_CUPY = False
try:
    import cupy as cp
    _HAVE_CUPY = True
except Exception:
    cp = None  # type: ignore

# ---------------- utils ----------------
CHAN_TIME_RE = re.compile(r"_(\d{3,4}|C\d+)_T(\d+)", re.IGNORECASE)
def parse_channel_time(fname: str) -> Tuple[str, int]:
    m = CHAN_TIME_RE.search(fname)
    if not m: return ("UNK", 0)
    return m.group(1), int(m.group(2))

def _open_stack(path: Path, use_memmap: bool):
    if use_memmap:
        try:
            return tiff_memmap(str(path))
        except Exception:
            return imread(str(path))
    return imread(str(path))

# ---------------- percentiles ----------------
def _percentiles_multi_chunked(arr3d, qs: List[float], use_gpu: bool,
                               xy_stride: int = 1, z_chunk: int = 8) -> np.ndarray:
    """Per-slice percentiles for qs (0..100). Returns (len(qs), Z)."""
    if xy_stride < 1: xy_stride = 1
    Z = int(arr3d.shape[0])
    out = np.empty((len(qs), Z), np.float32)
    if use_gpu and _HAVE_CUPY:
        g = cp.asarray(arr3d, dtype=cp.float32)
        if xy_stride > 1: g = g[:, ::xy_stride, ::xy_stride]
        qs_cp = cp.asarray(qs, dtype=cp.float32)
        for s in range(0, Z, z_chunk):
            ge = g[s:s+z_chunk]
            if ge.size == 0: break
            flat = ge.reshape(ge.shape[0], -1)
            p = cp.percentile(flat, qs_cp, axis=1, method="linear")
            out[:, s:s+ge.shape[0]] = cp.asnumpy(p).astype(np.float32, copy=False)
    else:
        a = np.asarray(arr3d, dtype=np.float32)
        if xy_stride > 1: a = a[:, ::xy_stride, ::xy_stride]
        for s in range(0, Z, z_chunk):
            ae = a[s:s+z_chunk]
            flat = ae.reshape(ae.shape[0], -1)
            try:    p = np.percentile(flat, qs, axis=1, method="linear")
            except TypeError: p = np.percentile(flat, qs, axis=1)
            out[:, s:s+ae.shape[0]] = p.astype(np.float32, copy=False)
    return out

def _smooth_1d(x: np.ndarray, model: str, window: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32); n = len(x)
    if n < 3 or model == "none": return x
    if model == "exp":
        idx = np.arange(n, dtype=np.float32)
        b, a = np.polyfit(idx, np.log(np.clip(x, 1e-9, None)), 1)
        return np.exp(a + b*idx).astype(np.float32)
    # Moving-average with reflect padding to avoid endpoint artifacts
    w = max(3, min(window, n)); k = max(1, w//2)
    ker = np.ones(2*k+1, np.float32) / (2*k+1)
    x_pad = np.pad(x, (k, k), mode="reflect")
    y = np.convolve(x_pad, ker, mode="valid")
    return y.astype(np.float32)

# ---------------- Z gain (fit OR reuse) ----------------
def compute_z_gain(arr3d,
                   q_bg: float, q_hi: float, z_model: str,
                   max_gain: float, use_gpu: bool,
                   xy_stride: int = 1, z_chunk: int = 8,
                   boost_only_z: bool = False,
                   target_percentile: float = 50.0,
                   # Z threshold boosting
                   z_boost_min_index: Optional[int] = None,
                   z_boost_min_frac: Optional[float] = None,
                   z_boost_min_auto: str = "none",     # 'none'|'max_hi'|'max_stat'|'fit_start'
                   # Z exp fit start
                   z_fit_auto: str = "none",
                   z_fit_min_index: Optional[int] = None,
                   # REUSE Z
                   reuse_params: Optional[dict] = None,
                   # SNR
                   snr_lo_q: float = 16.0, snr_hi_q: float = 84.0
                   ) -> Tuple[Dict[str, np.ndarray], float]:
    """
    Compute per-slice stats and gains.
    If reuse_params is provided, we do NOT fit; instead we reconstruct stat_model from (a,b,z_fit_start)
    and compute bg + noise percentiles only. hi for logging is estimated as bg + stat_model.
    """
    Z = arr3d.shape[0]

    # ---------- REUSE PATH ----------
    if reuse_params is not None:
        z_fit_start = int(reuse_params.get("z_fit_start", 0))
        a = float(reuse_params.get("z_exp_a", 0.0))
        b = float(reuse_params.get("z_exp_b", 0.0))
        target = float(reuse_params.get("target_value", 1.0))

        idx_tail = np.arange(z_fit_start, Z, dtype=np.float32)
        tail = np.exp(a + b * (idx_tail - float(z_fit_start))).astype(np.float32)
        stat_model = np.empty((Z,), np.float32)
        stat_model[z_fit_start:] = tail
        stat_model[:z_fit_start] = float(tail[0]) if len(tail) else 1.0

        qs = [q_bg, snr_lo_q, snr_hi_q]
        P = _percentiles_multi_chunked(arr3d, qs, use_gpu, xy_stride=xy_stride, z_chunk=z_chunk)
        bg, qlo, qhi = P[0], P[1], P[2]
        noise_sigma = 0.5 * np.clip(qhi - qlo, 1e-6, None).astype(np.float32)
        snr_pre = (stat_model / noise_sigma).astype(np.float32)

        # AUTO boost threshold on reuse
        thr_auto = 0
        if z_boost_min_auto == "fit_start":
            thr_auto = z_fit_start
        elif z_boost_min_auto == "max_stat":
            thr_auto = int(np.argmax(stat_model))
        elif z_boost_min_auto == "max_hi":
            hi_est = bg + stat_model
            thr_auto = int(np.argmax(hi_est))

        thr = thr_auto
        if z_boost_min_frac is not None:  thr = max(thr, int(np.floor(float(z_boost_min_frac) * Z)))
        if z_boost_min_index is not None: thr = max(thr, int(z_boost_min_index))

        gain_z_raw = target / np.clip(stat_model, 1e-6, None)
        gain_z = np.clip(gain_z_raw, (1.0 if boost_only_z else 1.0/max_gain), max_gain).astype(np.float32)
        if thr > 0:
            if boost_only_z: gain_z[:thr] = 1.0
            else:            gain_z[:thr] = np.minimum(gain_z[:thr], 1.0)

        info = {
            "bg": bg.astype(np.float32),
            "hi": (bg + stat_model).astype(np.float32),
            "stat": stat_model.copy(),
            "stat_model": stat_model.astype(np.float32),
            "gain_z_raw": gain_z_raw.astype(np.float32),
            "gain_z": gain_z,
            "noise_sigma": noise_sigma,
            "snr_pre": snr_pre,
            "z_fit_start": int(z_fit_start),
            "z_exp_a": float(a), "z_exp_b": float(b),
            "z_model_used": "exp"
        }
        return info, target

    # ---------- FIT PATH ----------
    qs = [q_bg, q_hi, snr_lo_q, snr_hi_q]
    P = _percentiles_multi_chunked(arr3d, qs, use_gpu, xy_stride=xy_stride, z_chunk=z_chunk)
    bg, hi, qlo, qhi = P[0], P[1], P[2], P[3]
    stat = np.clip(hi - bg, 1e-6, None).astype(np.float32)
    noise_sigma = 0.5 * np.clip(qhi - qlo, 1e-6, None).astype(np.float32)
    snr_pre = (stat / noise_sigma).astype(np.float32)

    # z_fit_start selection
    z_fit_start = 0
    if z_fit_min_index is not None:
        z_fit_start = int(np.clip(int(z_fit_min_index), 0, max(0, Z-3)))
    elif z_fit_auto == "max_hi":
        z_fit_start = int(np.argmax(hi));   z_fit_start = int(np.clip(z_fit_start, 0, max(0, Z-3)))
    elif z_fit_auto == "max_stat":
        z_fit_start = int(np.argmax(stat)); z_fit_start = int(np.clip(z_fit_start, 0, max(0, Z-3)))

    # model along z
    if z_model == "exp":
        idx_tail = np.arange(z_fit_start, Z, dtype=np.float32)
        y_tail = np.log(np.clip(stat[z_fit_start:], 1e-9, None))
        if len(idx_tail) < 3:
            stat_model = _smooth_1d(stat, model="ma", window=5); z_exp_a = np.nan; z_exp_b = np.nan; z_model_used = "ma"
        else:
            z_exp_b, z_exp_a = np.polyfit(idx_tail - float(z_fit_start), y_tail, 1)
            tail = np.exp(z_exp_a + z_exp_b * (idx_tail - float(z_fit_start))).astype(np.float32)
            stat_model = np.empty_like(stat, dtype=np.float32)
            stat_model[z_fit_start:] = tail
            stat_model[:z_fit_start] = float(tail[0])
            z_model_used = "exp"
    else:
        stat_model = _smooth_1d(stat, model=z_model, window=9); z_exp_a = np.nan; z_exp_b = np.nan; z_model_used = z_model

    target = float(np.percentile(stat, float(target_percentile)))
    gain_z_raw = target / np.clip(stat_model, 1e-6, None)
    gain_z = np.clip(gain_z_raw, (1.0 if boost_only_z else 1.0/max_gain), max_gain).astype(np.float32)

    # AUTO boost threshold on fit path
    thr_auto = 0
    if z_boost_min_auto == "fit_start":
        thr_auto = z_fit_start
    elif z_boost_min_auto == "max_stat":
        thr_auto = int(np.argmax(stat))
    elif z_boost_min_auto == "max_hi":
        thr_auto = int(np.argmax(hi))

    thr = thr_auto
    if z_boost_min_frac is not None:  thr = max(thr, int(np.floor(float(z_boost_min_frac) * Z)))
    if z_boost_min_index is not None: thr = max(thr, int(z_boost_min_index))
    if thr > 0:
        if boost_only_z: gain_z[:thr] = 1.0
        else:            gain_z[:thr] = np.minimum(gain_z[:thr], 1.0)

    info = {
        "bg": bg.astype(np.float32), "hi": hi.astype(np.float32),
        "stat": stat, "stat_model": stat_model.astype(np.float32),
        "gain_z_raw": gain_z_raw.astype(np.float32), "gain_z": gain_z,
        "noise_sigma": noise_sigma, "snr_pre": snr_pre,
        "z_fit_start": int(z_fit_start),
        "z_exp_a": float(z_exp_a), "z_exp_b": float(z_exp_b),
        "z_model_used": z_model_used
    }
    return info, target

# ---------------- apply (STREAMING), original dtype, uniform scale_factor ----------------
def apply_and_write_full(vol3d, info, t_gain: float, use_gpu: bool,
                         scale_factor: float, out_path: Path, compress: bool,
                         photometric="minisblack"):
    """Apply gains to full volume and write once via imwrite after squeezing axes."""
    dtype = vol3d.dtype
    dtype_max_val = (np.iinfo(dtype).max if np.issubdtype(dtype, np.integer) else None)
    if use_gpu and _HAVE_CUPY:
        g  = cp.asarray(vol3d, dtype=cp.float32)
        bg = cp.asarray(info["bg"], dtype=cp.float32)[:, None, None]
        gz = cp.asarray(info["gain_z"], dtype=cp.float32)[:, None, None]
        out = (g - bg) * (gz * float(t_gain)) * float(scale_factor)
        if dtype_max_val is not None:
            out = cp.clip(out, 0, float(dtype_max_val)).astype(dtype, copy=False)
        else:
            out = cp.maximum(out, 0).astype(dtype, copy=False)
        out_np = cp.asnumpy(out)
        del g, bg, gz, out
        try:
            cp.get_default_memory_pool().free_all_blocks()
            cp.get_default_pinned_memory_pool().free_all_blocks()
        except Exception:
            pass
    else:
        a  = vol3d.astype(np.float32, copy=False)
        bg = info["bg"][:, None, None]
        gz = info["gain_z"][:, None, None]
        tmp = (a - bg) * (gz * float(t_gain)) * float(scale_factor)
        if dtype_max_val is not None:
            out_np = np.clip(tmp, 0, dtype_max_val).astype(dtype, copy=False)
        else:
            out_np = np.maximum(tmp, 0).astype(dtype, copy=False)

    out_np = np.squeeze(out_np)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if compress:
        try:
            imwrite(str(out_path), out_np, photometric=photometric,
                    compression="zlib", compressionargs={"level": 8})
        except TypeError:
            imwrite(str(out_path), out_np, photometric=photometric,
                    compression="zlib")
    else:
        imwrite(str(out_path), out_np, photometric=photometric)

def apply_and_write_streaming(vol3d, info, t_gain: float, use_gpu: bool,
                              z_apply_chunk: int, scale_factor: float,
                              out_path: Path, compress: bool, photometric="minisblack"):
    """Apply in z-chunks and write each page directly; avoids allocating a full output array."""
    dtype = vol3d.dtype
    Z = int(vol3d.shape[0])
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with TiffWriter(str(out_path), bigtiff=True) as tw:
        axes_meta = {"axes": "ZYX"}
        height, width = int(vol3d.shape[1]), int(vol3d.shape[2])
        dtype_max_val = (np.iinfo(dtype).max if np.issubdtype(dtype, np.integer) else None)
        for s in range(0, Z, z_apply_chunk):
            e = min(Z, s + z_apply_chunk)
            if use_gpu and _HAVE_CUPY:
                g  = cp.asarray(vol3d[s:e], dtype=cp.float32)
                bg = cp.asarray(info["bg"][s:e], dtype=cp.float32)[:, None, None]
                gz = cp.asarray(info["gain_z"][s:e], dtype=cp.float32)[:, None, None]
                chunk = (g - bg) * (gz * float(t_gain)) * float(scale_factor)
                if dtype_max_val is not None:
                    chunk = cp.clip(chunk, 0, float(dtype_max_val)).astype(dtype, copy=False)
                else:
                    chunk = cp.maximum(chunk, 0).astype(dtype, copy=False)
                buf = cp.asnumpy(chunk)
                del g, bg, gz, chunk
            else:
                a  = vol3d[s:e].astype(np.float32, copy=False)
                bg = info["bg"][s:e][:, None, None]
                gz = info["gain_z"][s:e][:, None, None]
                tmp = (a - bg) * (gz * float(t_gain)) * float(scale_factor)
                if dtype_max_val is not None:
                    buf = np.clip(tmp, 0, dtype_max_val).astype(dtype, copy=False)
                else:
                    buf = np.maximum(tmp, 0).astype(dtype, copy=False)

            for k in range(buf.shape[0]):
                is_first_page = (s == 0 and k == 0)
                if compress:
                    # tifffile >=2022 prefers compressionargs; fall back if not supported
                    try:
                        tw.write(buf[k],
                                 photometric=photometric,
                                 metadata=axes_meta,
                                 imagej=True,
                                 shape=(Z, height, width) if is_first_page else None,
                                 dtype=dtype if is_first_page else None,
                                 compression="zlib",
                                 compressionargs={"level": 6},
                                 predictor=True)
                    except TypeError:
                        tw.write(buf[k],
                                 photometric=photometric,
                                 metadata=axes_meta,
                                 imagej=True,
                                 shape=(Z, height, width) if is_first_page else None,
                                 dtype=dtype if is_first_page else None,
                                 compression="zlib",
                                 predictor=True)
                else:
                    tw.write(buf[k], photometric=photometric, metadata=axes_meta,
                             imagej=True,
                             shape=(Z, height, width) if is_first_page else None,
                             dtype=dtype if is_first_page else None)
            del buf


def _rmse_log(a, b):
    a = np.log(np.clip(np.asarray(a, dtype=np.float32), 1e-9, None))
    b = np.log(np.clip(np.asarray(b, dtype=np.float32), 1e-9, None))
    return float(np.sqrt(np.mean((a-b)**2)))

# ---------------- time stat & model chooser ----------------
def estimate_time_stat(arr, q_bg: float, q_hi: float, z_model: str, use_gpu: bool,
                       prepass_fast: bool, xy_stride: int, nz_samples: int, z_chunk: int,
                       snr_lo_q: float, snr_hi_q: float) -> Tuple[float, float]:
    """Return (median_z(\hat{Δ}_z), median_z SNR) for the file (used to fit time bleach)."""
    def _one(vol3d) -> Tuple[float, float]:
        Z = vol3d.shape[0]
        if prepass_fast:
            z_idx = np.arange(Z, dtype=int) if nz_samples >= Z else np.linspace(0, Z-1, nz_samples).round().astype(int)
            P = _percentiles_multi_chunked(vol3d[z_idx], [q_bg, q_hi, snr_lo_q, snr_hi_q], use_gpu,
                                           xy_stride=xy_stride, z_chunk=z_chunk)
            stat = (P[1]-P[0]).astype(np.float32)
            noise_sigma = 0.5 * np.clip(P[3]-P[2], 1e-6, None).astype(np.float32)
            stat_model = _smooth_1d(stat, model=z_model, window=5)
            snr_z = stat / np.clip(noise_sigma, 1e-6, None)
            return float(np.median(stat_model)), float(np.median(snr_z))
        P = _percentiles_multi_chunked(vol3d, [q_bg, q_hi, snr_lo_q, snr_hi_q], use_gpu, xy_stride=1, z_chunk=z_chunk)
        stat = (P[1]-P[0]).astype(np.float32)
        noise_sigma = 0.5 * np.clip(P[3]-P[2], 1e-6, None).astype(np.float32)
        stat_model = _smooth_1d(stat, model=z_model, window=9)
        snr_z = stat / np.clip(noise_sigma, 1e-6, None)
        return float(np.median(stat_model)), float(np.median(snr_z))
    if arr.ndim == 4:
        vals = [_one(arr[c]) for c in range(arr.shape[0])]
        return float(np.median([v[0] for v in vals])), float(np.median([v[1] for v in vals]))
    return _one(arr)

def choose_time_model(stats_t: np.ndarray, time_window: int, time_edge_trim: int = 3, auto_exp_margin: float = 0.98) -> Tuple[str, np.ndarray, np.ndarray, float, float, float, float]:
    """Return (model_name, model_exp, model_ma, rmse_exp, rmse_ma, exp_a, exp_b).

    - Exponential fit is computed on a lightly smoothed and edge-trimmed series to
      better follow trends and reduce endpoint influence.
    - Moving average uses reflect padding to avoid sharp end slopes.
    """
    n = len(stats_t)
    idx_full = np.arange(n, dtype=np.float32)
    # Smooth series for robust exponential fitting
    smooth_w = max(3, min(time_window, max(3, n//3)))
    s_for_fit = _smooth_1d(stats_t, model="ma", window=int(smooth_w))
    et = int(max(0, min(time_edge_trim, max(0, (n-3)//2))))
    if n - 2*et < 3: et = 0
    idx = np.arange(et, n-et, dtype=np.float32)
    y = np.log(np.clip(s_for_fit[et:n-et], 1e-9, None)) if et > 0 else np.log(np.clip(s_for_fit, 1e-9, None))
    if len(idx) == 0:
        idx = idx_full
        y = np.log(np.clip(s_for_fit, 1e-9, None))
    b, a = np.polyfit(idx, y, 1)
    model_exp = np.exp(a + b*idx_full).astype(np.float32)
    model_ma  = _smooth_1d(stats_t, model="ma",  window=time_window)
    rmse_exp  = _rmse_log(stats_t, model_exp)
    rmse_ma   = _rmse_log(stats_t, model_ma)
    is_monotone = np.all(np.diff(model_exp) <= 1e-12)
    use_exp = (rmse_exp <= float(auto_exp_margin) * rmse_ma) and is_monotone
    return ("exp" if use_exp else "ma", model_exp, model_ma, rmse_exp, rmse_ma, float(a), float(b))

# ---------------- main ----------------
def run(input_dir: str,
        output_dir: str,
        pattern: str = "*_T*.tif",
        recursive: bool = False,
        use_gpu: bool = True,
        apply_gain: bool = True,
        write_images: bool = True,
        suffix: str = "",
        q_bg: float = 10.0,
        q_hi: float = 99.5,
        z_model: str = "exp",              # 'exp' | 'ma' | 'none'
        time_model: str = "auto",          # 'exp' | 'ma' | 'auto' | 'none'
        time_window: int = 7,
        time_edge_trim: int = 3,
        time_auto_exp_margin: float = 0.98,
        max_gain: float = 6.0,
        overwrite: bool = True,
        csv_name: str = "z_time_gains.csv",
        # GPU/memory knobs
        z_chunk: int = 32,
        # FAST prepass
        prepass_fast: bool = True,
        xy_stride: int = 16,
        nz_samples: int = 5,
        # Full pass stats stride (apply is full-res)
        full_xy_stride: int = 2,
        # Boost & targets
        boost_only_z: bool = True,
        boost_only_t: bool = True,
        target_percentile: float = 60.0,
        # Z threshold boosting
        z_boost_min_index: Optional[int] = None,
        z_boost_min_frac: Optional[float] = None,
        z_boost_min_auto: str = "none",    # 'none'|'max_hi'|'max_stat'|'fit_start'
        # Z exponential fit start
        z_fit_auto: str = "max_hi",        # 'none'|'max_hi'|'max_stat'
        z_fit_min_index: Optional[int] = None,
        # Time anchoring
        time_anchor_avg_n: int = 1,
        time_anchor_index: Optional[int] = None,
        time_freeze_until: Optional[int] = None,
        # Apply chunk size & anti-clip scale
        z_apply_chunk: int = 16,
        safety_headroom: float = 0.98,
        # SNR quantiles
        snr_lo_q: float = 16.0, snr_hi_q: float = 84.0,
        # I/O & memory
        stream_write: bool = True,
        read_memmap: bool = True,
        # Parallelism, plots, compression
        workers: int = 2,
        save_plots: bool = True,
        plots_pdf_name: str = "Normalization_QC.pdf",
        tiff_compress: bool = True,
        # Export / reuse time fits
        save_fits: bool = True,
        time_params_csv: str = "time_model_params.csv",
        time_series_csv: str = "time_model_series.csv",
        reuse_time_params: Optional[str] = None,
        reuse_time_series: Optional[str] = None,
        # Export / reuse Z fits
        save_z_fits: bool = True,
        z_fits_csv: str = "z_fit_params.csv",
        reuse_z_fits: Optional[str] = None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    if use_gpu and not _HAVE_CUPY:
        logging.warning("CuPy not available; falling back to NumPy (CPU).")
        use_gpu = False

    in_dir, out_dir = Path(input_dir), Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted([p for p in (in_dir.rglob(pattern) if recursive else in_dir.glob(pattern)) if p.is_file()])
    if not files:
        logging.error("No files matched pattern."); return

    # group by channel, sort by time
    by_chan: Dict[str, List[Path]] = {}
    for p in files:
        ch, _t = parse_channel_time(p.name)
        by_chan.setdefault(ch, []).append(p)
    for ch in by_chan:
        by_chan[ch].sort(key=lambda p: parse_channel_time(p.name)[1])

    # ---------- TIME fits: reuse or compute ----------
    time_gain_by_file: Dict[Path, float] = {}
    time_gain_raw_by_file: Dict[Path, float] = {}
    diag = {}  # per-channel diagnostics

    if reuse_time_params or reuse_time_series:
        params_df = pd.read_csv(reuse_time_params) if reuse_time_params else None
        series_df = pd.read_csv(reuse_time_series) if reuse_time_series else None
        for ch, lst in by_chan.items():
            if params_df is None and series_df is None:
                raise ValueError("No reusable time fits provided.")
            if params_df is not None:
                psub = params_df[params_df["channel"].astype(str) == str(ch)]
                if psub.empty: raise ValueError(f"No params for channel {ch} in {reuse_time_params}")
                model_used = str(psub["time_model_used"].iloc[0])
                baseline = float(psub["baseline"].iloc[0])
                a = float(psub.get("exp_a", pd.Series([0])).iloc[0])
                b = float(psub.get("exp_b", pd.Series([0])).iloc[0])
                tlen = int(psub.get("n_timepoints", pd.Series([len(lst)])).iloc[0])
                if model_used == "exp":
                    idx = np.arange(tlen, dtype=np.float32)
                    stats_model = np.exp(a + b*idx).astype(np.float32)
                elif model_used == "ma":
                    if series_df is None:
                        raise ValueError("MA model selected but no time series CSV provided.")
                    ssub = series_df[series_df["channel"].astype(str)==str(ch)].sort_values("time_index")
                    stats_model = ssub["stats_model"].to_numpy(dtype=np.float32)
                    if len(stats_model) != tlen:
                        logging.warning(f"Channel {ch}: series length {len(stats_model)} != expected {tlen}")
                else:
                    stats_model = np.ones(len(lst), np.float32)
            else:
                ssub = series_df[series_df["channel"].astype(str)==str(ch)].sort_values("time_index")
                stats_model = ssub["stats_model"].to_numpy(dtype=np.float32)
                model_used = ssub["time_model_used"].iloc[0] if "time_model_used" in ssub else "ma"
                baseline = float(ssub["baseline"].iloc[0]) if "baseline" in ssub else float(stats_model[0])

            gains_t_raw = baseline / np.clip(stats_model, 1e-6, None)
            gains_t = np.clip(gains_t_raw, 1.0, max_gain).astype(np.float32) if boost_only_t \
                      else np.clip(gains_t_raw, 1.0/max_gain, max_gain).astype(np.float32)
            for pth, g_raw, g in zip(lst, gains_t_raw, gains_t):
                time_gain_raw_by_file[pth] = float(g_raw)
                time_gain_by_file[pth] = float(g)
            diag[ch] = dict(stats_t=stats_model,
                            model_exp=(stats_model if model_used=="exp" else _smooth_1d(stats_model,"exp",time_window)),
                            model_ma=(stats_model if model_used=="ma" else _smooth_1d(stats_model,"ma",time_window)),
                            chosen=model_used, rmse_exp=np.nan, rmse_ma=np.nan,
                            stats_model=stats_model, baseline=baseline, gains_t=gains_t,
                            exp_a=float(a), exp_b=float(b), snr_t=None)
        logging.info("Reused TIME fits from CSV; skipped time prepass.")
    else:
        logging.info("Prepass: estimating TIME bleaching curves (per channel)…")
        for ch, lst in by_chan.items():
            stats_t: List[float] = []
            snr_t: List[float] = []
            for p in tqdm(lst, desc=f"[Prepass] {ch}"):
                arr = _open_stack(p, read_memmap)
                s, snr = estimate_time_stat(arr, q_bg, q_hi, z_model, use_gpu,
                                            prepass_fast, xy_stride, nz_samples, z_chunk,
                                            snr_lo_q, snr_hi_q)
                stats_t.append(s); snr_t.append(snr)
                del arr
            stats_t = np.asarray(stats_t, dtype=np.float32)
            snr_t = np.asarray(snr_t, dtype=np.float32)
            if time_model == "auto":
                chosen, model_exp, model_ma, rmse_exp, rmse_ma, exp_a, exp_b = choose_time_model(stats_t, time_window, time_edge_trim, time_auto_exp_margin)
                stats_model = model_exp if chosen == "exp" else model_ma
            elif time_model in ("exp","ma","none"):
                chosen = time_model
                # Always compute both for plotting
                _, model_exp, model_ma, rmse_exp, rmse_ma, exp_a, exp_b = choose_time_model(stats_t, time_window, time_edge_trim, time_auto_exp_margin)
                rmse_exp  = _rmse_log(stats_t, model_exp)
                rmse_ma   = _rmse_log(stats_t, model_ma)
                stats_model = model_exp if chosen == "exp" else model_ma
            else:
                raise ValueError("--time_model must be 'exp'|'ma'|'auto'|'none'")

            if time_anchor_index is not None:
                time_indices = [parse_channel_time(pp.name)[1] for pp in lst]
                try: pos = time_indices.index(int(time_anchor_index))
                except ValueError: pos = 0
                baseline = float(stats_model[max(0, min(pos, len(stats_model)-1))])
            elif time_anchor_avg_n and time_anchor_avg_n > 1:
                k = int(time_anchor_avg_n)
                baseline = float(np.mean(stats_model[:max(1, min(k, len(stats_model)))]))
            else:
                baseline = float(stats_model[0]) if len(stats_model) else 1.0

            gains_t_raw = baseline / np.clip(stats_model, 1e-6, None)
            gains_t = np.clip(gains_t_raw, 1.0, max_gain).astype(np.float32) if boost_only_t \
                      else np.clip(gains_t_raw, 1.0/max_gain, max_gain).astype(np.float32)
            for pth, g_raw, g in zip(lst, gains_t_raw, gains_t):
                time_gain_raw_by_file[pth] = float(g_raw)
                time_gain_by_file[pth] = float(g)
            diag[ch] = dict(stats_t=stats_t, model_exp=model_exp, model_ma=model_ma,
                            chosen=chosen, rmse_exp=rmse_exp, rmse_ma=rmse_ma,
                            stats_model=stats_model, baseline=baseline, gains_t=gains_t,
                            exp_a=float(exp_a), exp_b=float(exp_b), snr_t=snr_t)
        if save_fits:
            params_rows, series_rows = [], []
            for ch, lst in by_chan.items():
                d = diag[ch]
                hl = (np.log(2)/abs(d.get("exp_b", np.nan))) if (d["chosen"]=="exp" and d.get("exp_b") not in (None,0)) else np.nan
                params_rows.append({
                    "channel": ch, "time_model_used": d["chosen"],
                    "exp_a": d.get("exp_a", np.nan), "exp_b": d.get("exp_b", np.nan),
                    "half_life_frames": hl, "baseline": d["baseline"],
                    "time_window": time_window, "n_timepoints": len(d["stats_model"])
                })
                for i, sm in enumerate(d["stats_model"]):
                    series_rows.append({
                        "channel": ch, "time_index": i,
                        "stats_model": float(sm),
                        "time_gain_raw": float(d["baseline"]/max(sm,1e-6)),
                        "time_gain": float(d["gains_t"][i]),
                        "time_model_used": d["chosen"], "baseline": d["baseline"]
                    })
            pd.DataFrame(params_rows).to_csv(out_dir / "time_model_params.csv", index=False)
            pd.DataFrame(series_rows).to_csv(out_dir / "time_model_series.csv", index=False)
            logging.info(f"Saved TIME fits -> {out_dir/'time_model_params.csv'}, {out_dir/'time_model_series.csv'}")

    # ---------- Z fits REUSE (load if provided) ----------
    z_reuse_map: Dict[Tuple[str,int], dict] = {}
    if reuse_z_fits:
        zdf = pd.read_csv(reuse_z_fits)
        if "channel" in zdf.columns and "time_index" in zdf.columns:
            for _, r in zdf.iterrows():
                z_reuse_map[(str(r["channel"]), int(r["time_index"]))] = {
                    "z_fit_start": int(r["z_fit_start"]),
                    "z_exp_a": float(r["z_exp_a"]), "z_exp_b": float(r["z_exp_b"]),
                    "target_value": float(r["target_value"]),
                    "z_len": int(r.get("z_len", -1))
                }
        logging.info(f"Loaded Z fits for {len(z_reuse_map)} (channel,time) pairs from {reuse_z_fits}")

    # ---------- per-file processing (optionally parallel) ----------
    rows: List[Dict[str, object]] = []
    z_overlays: Dict[Tuple[str,int], Dict[str,np.ndarray]] = {}
    z_fit_rows: List[Dict[str, object]] = []

    def _process_file(p: Path):
        ch, t = parse_channel_time(p.name)
        t_gain = time_gain_by_file.get(p, 1.0)
        t_gain_raw = time_gain_raw_by_file.get(p, float(t_gain))
        arr = _open_stack(p, read_memmap)
        out_path = out_dir / (p.stem + suffix + p.suffix)
        if out_path.exists() and not overwrite:
            # Minimal bookkeeping when skipping
            return [], (ch, t, None, True, 1.0)

        rparams = None
        if (ch, t) in z_reuse_map:
            R = z_reuse_map[(ch, t)]
            if (R.get("z_len", arr.shape[0]) == arr.shape[0]) or (R.get("z_len", -1) < 0):
                rparams = R
            else:
                logging.warning(f"{p.name}: Z length mismatch (file {arr.shape[0]} vs reuse {R.get('z_len')}); refitting.")

        def _handle(vol3d, c_label: str):
            info, target_val = compute_z_gain(
                vol3d, q_bg, q_hi, z_model, max_gain, use_gpu,
                xy_stride=full_xy_stride, z_chunk=z_chunk,
                boost_only_z=boost_only_z, target_percentile=target_percentile,
                z_boost_min_index=z_boost_min_index, z_boost_min_frac=z_boost_min_frac,
                z_boost_min_auto=z_boost_min_auto,
                z_fit_auto=z_fit_auto, z_fit_min_index=z_fit_min_index,
                reuse_params=rparams,
                snr_lo_q=snr_lo_q, snr_hi_q=snr_hi_q
            )

            # Uniform anti-clip scale factor from modeled Δ
            dtype = vol3d.dtype
            dtype_max = np.iinfo(dtype).max if np.issubdtype(dtype, np.integer) else 65535.0
            est_hi = info["stat_model"] * info["gain_z"] * float(t_gain)
            est_hi_max = float(np.max(est_hi))
            scale_factor = 1.0 if est_hi_max <= 0 else min(1.0, float(safety_headroom) * float(dtype_max) / est_hi_max)

            if write_images:
                if stream_write:
                    apply_and_write_streaming(vol3d, info, t_gain, use_gpu,
                                              z_apply_chunk, scale_factor,
                                              out_path, tiff_compress)
                else:
                    apply_and_write_full(vol3d, info, t_gain, use_gpu,
                                         scale_factor, out_path, tiff_compress)

            # Per-slice rows
            Z = vol3d.shape[0]
            stat_z_post = info["stat_model"] * info["gain_z"]
            stat_zt_post = stat_z_post * float(t_gain) * float(scale_factor)
            snr_post_z = (stat_z_post / (info["noise_sigma"] * info["gain_z"] + 1e-9)).astype(np.float32)
            my_rows = []
            for zi in range(Z):
                my_rows.append({
                    "filename": p.name, "out_filename": out_path.name, "channel": c_label,
                    "time_index": t, "z_index": zi,
                    "bg": float(info["bg"][zi]), "hi": float(info["hi"][zi]), "stat": float(info["stat"][zi]),
                    "z_gain_raw": float(info["gain_z_raw"][zi]), "z_gain": float(info["gain_z"][zi]),
                    "time_gain_raw": float(t_gain_raw), "time_gain": float(t_gain),
                    "total_gain": float(info["gain_z"][zi] * t_gain),
                    "stat_z_post": float(stat_z_post[zi]), "stat_zt_post": float(stat_zt_post[zi]),
                    "snr_pre": float(info["snr_pre"][zi]), "snr_post_z": float(snr_post_z[zi]),
                    "scale_factor": float(scale_factor),
                    "z_fit_start": int(info["z_fit_start"]),
                    "applied": int(bool(apply_gain)),
                    "boost_only_z": int(bool(boost_only_z)), "boost_only_t": int(bool(boost_only_t)),
                    "time_model_used": diag[ch]["chosen"]
                })
            return my_rows, info, bool(rparams is not None), target_val

        if arr.ndim == 3:
            r, info, reused_z, target_val = _handle(arr, ch)
            # cleanup
            if _HAVE_CUPY:
                try:
                    cp.get_default_memory_pool().free_all_blocks()
                    cp.get_default_pinned_memory_pool().free_all_blocks()
                except Exception:
                    pass
            del arr; gc.collect()
            return r, (ch, t, info, reused_z, target_val)
        elif arr.ndim == 4:
            all_rows = []; last_info = None; reused_z = bool(rparams is not None); target_val = 1.0
            for c in range(arr.shape[0]):
                r, info, rz, tv = _handle(arr[c], f"{ch}|C{c}")
                all_rows.extend(r); last_info = info; reused_z = reused_z or rz; target_val = tv
            if _HAVE_CUPY:
                try:
                    cp.get_default_memory_pool().free_all_blocks()
                    cp.get_default_pinned_memory_pool().free_all_blocks()
                except Exception:
                    pass
            del arr; gc.collect()
            return all_rows, (ch, t, last_info, reused_z, target_val)
        else:
            del arr
            raise ValueError(f"Unsupported shape {arr.shape} for {p}")

    # run (optionally parallel)
    if workers <= 1:
        for p in tqdm(files, desc="[Process] Apply Z+Time gains"):
            r, it = _process_file(p); rows.extend(r)
            ch, t, info, reused_z, target_val = it
            if info is not None:
                # Pre/post SNR along z for overlays
                stat = info["stat_model"]
                noise_sigma = info["noise_sigma"]
                snr_pre_z = (stat / np.clip(noise_sigma, 1e-6, None)).astype(np.float32)
                post_stat = stat * info["gain_z"]
                post_noise = noise_sigma * info["gain_z"]
                snr_post_z = (post_stat / np.clip(post_noise, 1e-6, None)).astype(np.float32)
                z_overlays[(ch, t)] = {
                    "stat": (info["stat"] if not reused_z else None),
                    "stat_model": info["stat_model"], "post": info["stat_model"] * info["gain_z"],
                    "z_fit_start": info["z_fit_start"], "reused": reused_z,
                    "snr_pre_z": snr_pre_z, "snr_post_z": snr_post_z
                }
                if (not reused_z) and save_z_fits and info.get("z_model_used","exp")=="exp":
                    z_fit_rows.append({
                        "channel": ch, "time_index": t, "z_len": len(info["stat_model"]),
                        "z_fit_start": int(info["z_fit_start"]),
                        "z_exp_a": float(info.get("z_exp_a", np.nan)),
                        "z_exp_b": float(info.get("z_exp_b", np.nan)),
                        "target_value": float(target_val),
                        "target_percentile": float(target_percentile),
                        "z_model_used": info.get("z_model_used","exp"),
                        "boost_only_z": int(bool(boost_only_z)),
                        "z_boost_min_index": int(z_boost_min_index) if z_boost_min_index is not None else -1,
                        "z_boost_min_frac": float(z_boost_min_frac) if z_boost_min_frac is not None else np.nan
                    })
    else:
        with ThreadPoolExecutor(max_workers=int(workers)) as ex:
            futs = {ex.submit(_process_file, p): p for p in files}
            for fut in tqdm(as_completed(futs), total=len(futs), desc="[Process] Apply Z+Time gains"):
                r, it = fut.result(); rows.extend(r)
                ch, t, info, reused_z, target_val = it
                if info is not None:
                    stat = info["stat_model"]
                    noise_sigma = info["noise_sigma"]
                    snr_pre_z = (stat / np.clip(noise_sigma, 1e-6, None)).astype(np.float32)
                    post_stat = stat * info["gain_z"]
                    post_noise = noise_sigma * info["gain_z"]
                    snr_post_z = (post_stat / np.clip(post_noise, 1e-6, None)).astype(np.float32)
                    z_overlays[(ch, t)] = {
                        "stat": (info["stat"] if not reused_z else None),
                        "stat_model": info["stat_model"], "post": info["stat_model"] * info["gain_z"],
                        "z_fit_start": info["z_fit_start"], "reused": reused_z,
                        "snr_pre_z": snr_pre_z, "snr_post_z": snr_post_z
                    }
                    if (not reused_z) and save_z_fits and info.get("z_model_used","exp")=="exp":
                        z_fit_rows.append({
                            "channel": ch, "time_index": t, "z_len": len(info["stat_model"]),
                            "z_fit_start": int(info["z_fit_start"]),
                            "z_exp_a": float(info.get("z_exp_a", np.nan)),
                            "z_exp_b": float(info.get("z_exp_b", np.nan)),
                            "target_value": float(target_val),
                            "target_percentile": float(target_percentile),
                            "z_model_used": info.get("z_model_used","exp"),
                            "boost_only_z": int(bool(boost_only_z)),
                            "z_boost_min_index": int(z_boost_min_index) if z_boost_min_index is not None else -1,
                            "z_boost_min_frac": float(z_boost_min_frac) if z_boost_min_frac is not None else np.nan
                        })

    # ---------- CSV (per-slice) ----------
    csv_path = out_dir / csv_name
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "filename","out_filename","channel","time_index","z_index",
            "bg","hi","stat",
            "z_gain_raw","z_gain",
            "time_gain_raw","time_gain","total_gain",
            "stat_z_post","stat_zt_post",
            "snr_pre","snr_post_z",
            "scale_factor","z_fit_start",
            "applied","boost_only_z","boost_only_t",
            "time_model_used"
        ])
        writer.writeheader(); writer.writerows(rows)
    logging.info(f"Images -> {out_dir}")
    logging.info(f"Gains CSV -> {csv_path}")

    # ---------- Z fits CSV (per-file) ----------
    if save_z_fits and len(z_fit_rows):
        zfits_path = out_dir / z_fits_csv
        pd.DataFrame(z_fit_rows).to_csv(zfits_path, index=False)
        logging.info(f"Saved Z fits -> {zfits_path}")

    # ---------- QC plots ----------
    if save_plots:
        pdf_path = out_dir / plots_pdf_name
        with PdfPages(pdf_path) as pdf:
            # Time curves per channel
            for ch, lst in by_chan.items():
                d = diag[ch]; stats_t = d["stats_t"]
                mexp, mma = d["model_exp"], d["model_ma"]
                rmse_exp, rmse_ma, chosen = d["rmse_exp"], d["rmse_ma"], d["chosen"]
                a = float(d.get("exp_a", np.nan)); b = float(d.get("exp_b", np.nan))
                t = np.arange(len(stats_t))
                fig, ax1 = plt.subplots(figsize=(7.2, 4.5))
                ax1.set_title(f"Time curve (ch {ch}) — chosen: {chosen}")
                ax1.plot(t, stats_t, marker="o", linestyle="", label="M_t data")
                ax1.plot(t, mexp, label="exp fit")
                ax1.plot(t, mma, label="MA fit")
                ax1.set_xlabel("time index"); ax1.set_ylabel("median_z(Δ̂_z)")
                # Right axis for SNR if available
                snr_t = d.get("snr_t", None)
                ax2 = ax1.twinx()
                if snr_t is not None and not (isinstance(snr_t, float) and np.isnan(snr_t)):
                    ax2.plot(t, snr_t, color="purple", linestyle="--", label="SNR")
                    ax2.set_ylabel("SNR (median_z)")
                # Compose equation text
                exp_txt = (f"exp: y = exp({a:.3g} + {b:.3g}·t)  |  RMSE={rmse_exp:.4g}" if np.isfinite(a) and np.isfinite(b) else f"exp fit  |  RMSE={rmse_exp:.4g}")
                ma_txt = f"MA(window={time_window}, reflect)  |  RMSE={rmse_ma:.4g}"
                ax1.text(0.99, 0.12, exp_txt, transform=ax1.transAxes, va="bottom", ha="right", fontsize=8, bbox=dict(boxstyle="round", facecolor="#fff", alpha=0.6))
                ax1.text(0.99, 0.02, ma_txt, transform=ax1.transAxes, va="bottom", ha="right", fontsize=8, bbox=dict(boxstyle="round", facecolor="#fff", alpha=0.6))
                # Unified legend
                lines1, labels1 = ax1.get_legend_handles_labels()
                lines2, labels2 = ax2.get_legend_handles_labels()
                ax1.legend(lines1 + lines2, labels1 + labels2, loc="best")
                fig.tight_layout()
                pdf.savefig(fig); plt.close(fig)

            # Z overlays (Δ_z raw + fitted + post) for first/last time of each channel
            df = pd.DataFrame(rows)
            for ch in df["channel"].unique():
                sub = df[df["channel"] == ch]
                for t_pick in [sub["time_index"].min(), sub["time_index"].max()]:
                    zz = z_overlays.get((ch, t_pick))
                    if zz is None: continue
                    z = np.arange(len(zz["stat_model"]))
                    fig2, axz = plt.subplots(figsize=(7.2, 4.5))
                    title = f"Z overlays (ch {ch}, T{t_pick:02d}) — z_fit_start={int(zz['z_fit_start'])}"
                    if zz.get("reused"): title += " (reuse)"
                    axz.set_title(title)
                    if zz["stat"] is not None:
                        axz.plot(z, zz["stat"], label="Δ_z (raw)")
                    else:
                        axz.plot([], [], label="Δ_z (raw) [omitted; reuse]")
                    axz.plot(z, zz["stat_model"], label="Δ̂_z (fit)")
                    axz.plot(z, zz["post"], label="Δ̂_z * z_gain (post)")
                    axz.axvline(int(zz["z_fit_start"]), color="k", linestyle=":", linewidth=1)
                    axz.set_xlabel("z index"); axz.set_ylabel("Δ")
                    # SNR pre/post on twin axis
                    axsnr = axz.twinx()
                    if "snr_pre_z" in zz and "snr_post_z" in zz:
                        axsnr.plot(z, zz["snr_pre_z"], color="purple", linestyle="--", alpha=0.8, label="SNR pre")
                        axsnr.plot(z, zz["snr_post_z"], color="green", linestyle=":", alpha=0.8, label="SNR post")
                        axsnr.set_ylabel("SNR (per z)")
                        # Build combined legend
                        lines1, labels1 = axz.get_legend_handles_labels()
                        lines2, labels2 = axsnr.get_legend_handles_labels()
                        axz.legend(lines1 + lines2, labels1 + labels2, loc="best")
                    else:
                        axz.legend(loc="best")
                    fig2.tight_layout(); pdf.savefig(fig2); plt.close(fig2)
        logging.info(f"QC plots -> {pdf_path}")

if __name__ == "__main__":
    fire.Fire({"run": run})
