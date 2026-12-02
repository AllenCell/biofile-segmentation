"""
Intensity Analysis Module for Denoise Parameter Optimization.

Analyzes preprocessed images to help determine optimal rescaling parameters
for the constant rescaling denoise method. Provides statistics and recommendations
with headroom for mitotic cell brightening (2x intensity increase).
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

# Default upper trim percentile for outlier suppression. P99.99 removes
# the top 0.01% of voxels — typically enough to drop camera hot pixels
# (which are usually <100 isolated pixels in a 200M-voxel volume) while
# preserving sparse legitimate signal like mitotic nuclei (which occupy
# ≥0.01% of voxels). Adjust higher (e.g. 99.999) if you have unusually
# bright but real features.
OUTLIER_TRIM_HI_PERCENTILE = 99.99

# GPU detection follows the same pattern as bfs2/features/cp_measure_gpu/backend.py.
# When cupy + a working CUDA device are available, per-file stats run on the GPU
# and percentiles share a single sort pass instead of three separate sorts.
try:
    import cupy as _cp

    try:
        _cp.cuda.runtime.getDeviceCount()
        _GPU_AVAILABLE = True
    except _cp.cuda.runtime.CUDARuntimeError:
        _cp = None
        _GPU_AVAILABLE = False
except ImportError:
    _cp = None
    _GPU_AVAILABLE = False

# Above this many voxels, keep percentile/reduction work on the CPU even when a
# GPU is present. Uploading the whole flattened volume to the device (P32)
# spikes VRAM (and cupy's percentile sort allocates more on top); the CPU path
# yields the EXACT same percentile values (numerically identical, just slower).
# Typical single-timepoint volumes stay well under this, so the default GPU
# fast-path is unchanged — only oversized volumes fall back to the CPU.
_GPU_PERCENTILE_MAX_VALUES = 256 * 1024 * 1024


def _use_gpu_for(n_values: int) -> bool:
    """Whether to run percentile/reduction work on the GPU for ``n_values`` voxels.

    ``False`` (CPU) whenever a GPU isn't available OR the volume exceeds
    ``_GPU_PERCENTILE_MAX_VALUES`` — the CPU path is exact, so this is a pure
    memory guard with no effect on the returned statistics.
    """
    return _GPU_AVAILABLE and int(n_values) <= _GPU_PERCENTILE_MAX_VALUES


def _compute_per_file_stats(img: np.ndarray) -> tuple[dict[str, Any], np.ndarray]:
    """Single-pass stats for one volume + the flat float32 CPU copy used for histogram accumulation.

    Returns ``(stats_dict, full_flat_float32_cpu)``. Stats are produced in
    one trip through the data: percentiles share a sort, and min/max/mean
    each run as a single GPU/CPU reduction. Replaces the previous code
    path that ran ~7 full-volume scans per file (min, max, mean, median,
    and three separate ``np.percentile`` calls).
    """
    # Guard the full-volume GPU upload (P32): oversized volumes stay on the CPU
    # to bound VRAM. The CPU percentile is exact, so the returned stats are
    # numerically identical regardless of which branch runs.
    on_gpu = _use_gpu_for(getattr(img, "size", 0))
    xp = _cp if on_gpu else np
    arr = xp.asarray(img) if on_gpu else img
    flat = arr.ravel()

    # All four percentiles in a single sort: [trim_hi, 95, 99, 99.9].
    pcts = xp.percentile(flat, xp.asarray([OUTLIER_TRIM_HI_PERCENTILE, 95.0, 99.0, 99.9]))
    pcts_cpu = pcts.get() if on_gpu else np.asarray(pcts)
    trim_hi = float(pcts_cpu[0])

    min_val = int(flat.min().get()) if on_gpu else int(flat.min())
    max_val = int(flat.max().get()) if on_gpu else int(flat.max())
    mean_val = float(flat.mean().get()) if on_gpu else float(flat.mean())
    median_val = int(xp.median(flat).get()) if on_gpu else int(np.median(flat))

    # If the trim threshold sits at-or-above the max (uniform/flat-signal
    # data), the three high percentiles already came out of the same sort
    # above; otherwise the values above are computed on the full flat,
    # which matches the previous semantics where trim only affected the
    # global histogram and the per-file p95/p99/p99.9. We recompute the
    # trimmed percentiles to keep that contract.
    if trim_hi < float(max_val):
        trimmed = flat[flat <= trim_hi]
        trimmed_pcts = xp.percentile(trimmed, xp.asarray([95.0, 99.0, 99.9]))
        trimmed_pcts_cpu = trimmed_pcts.get() if on_gpu else np.asarray(trimmed_pcts)
        p95, p99, p999 = (float(v) for v in trimmed_pcts_cpu)
    else:
        p95, p99, p999 = float(pcts_cpu[1]), float(pcts_cpu[2]), float(pcts_cpu[3])

    stats: dict[str, Any] = {
        "min": min_val,
        "max": max_val,
        "mean": round(mean_val, 1),
        "median": median_val,
        "p95": int(p95),
        "p99": int(p99),
        "p99.9": int(p999),
    }

    full_flat_f32 = (
        _cp.asnumpy(flat).astype(np.float32, copy=False) if on_gpu else np.ascontiguousarray(flat, dtype=np.float32)
    )
    return stats, full_flat_f32


def _compute_trimmed_histogram(full_flat: np.ndarray, bins: int = 400) -> tuple[float, np.ndarray, np.ndarray]:
    """GPU-accelerated trimmed histogram for the aggregated flat distribution.

    Returns ``(trim_hi, counts, edges)``. Mirrors the prior CPU-only path
    of ``_trim_high_outliers`` + ``np.histogram`` but offloads to cupy when
    available so multi-timepoint histograms over hundreds of millions of
    voxels don't bottleneck on CPU percentile/histogram.
    """
    if _use_gpu_for(getattr(full_flat, "size", 0)):
        flat_gpu = _cp.asarray(full_flat)
        trim_hi = float(_cp.percentile(flat_gpu, OUTLIER_TRIM_HI_PERCENTILE).get())
        if trim_hi < float(flat_gpu.max().get()):
            trimmed_gpu = flat_gpu[flat_gpu <= trim_hi]
        else:
            trimmed_gpu = flat_gpu
        hist_counts, hist_edges = _cp.histogram(trimmed_gpu, bins=bins)
        return trim_hi, hist_counts.get(), hist_edges.get()

    trimmed, trim_hi = _trim_high_outliers(full_flat)
    hist_counts, hist_edges = np.histogram(trimmed, bins=bins)
    return float(trim_hi), hist_counts, hist_edges


def _trim_high_outliers(arr: np.ndarray, p_hi: float = OUTLIER_TRIM_HI_PERCENTILE) -> tuple[np.ndarray, float]:
    """Return ``(trimmed, trim_hi)`` where trimmed = arr[arr <= P(arr, p_hi)].

    Used to focus histograms and percentile stats on the real signal
    distribution instead of having a few hot pixels stretch the bin range
    over empty space. The full array's min/max should still be reported
    separately so the original extremes remain visible to the user.
    """
    if arr.size == 0:
        return arr, 0.0
    trim_hi = float(np.percentile(arr, p_hi))
    if trim_hi >= float(arr.max()):
        return arr, trim_hi
    return arr[arr <= trim_hi], trim_hi


def tile_norm_levels(volume, grid: int = 8) -> tuple[float, float]:
    """(tile_low, tile_high) levels from the tile-normalization statistic.

    Splits YX into a ``grid x grid`` lattice (tiles span all leading dims) and
    returns the median of per-tile P1 (the typical local background floor) and
    the max of per-tile P99 (the brightest tile's signal ceiling) — the
    constant-rescale analogues of what per-tile normalization computes
    locally, robust to spatial background gradients that skew one global
    histogram percentile. Mirrored (self-contained) in
    denoise_cp3_runner._tile_norm_levels for the CP3 environment — keep the
    two in sync.
    """
    v = np.asarray(volume)
    if v.size == 0:
        return 0.0, 0.0
    if v.ndim < 2:
        finite = v[np.isfinite(v)]
        if finite.size == 0:
            return 0.0, 0.0
        return float(finite.min()), float(finite.max())
    v = v.reshape(-1, v.shape[-2], v.shape[-1])
    # every dim >= 1 here, so ny/nx >= 1 and no tile is ever empty
    ny = max(1, min(grid, v.shape[-2] // 16))
    nx = max(1, min(grid, v.shape[-1] // 16))
    ys = np.linspace(0, v.shape[-2], ny + 1, dtype=int)
    xs = np.linspace(0, v.shape[-1], nx + 1, dtype=int)
    lows: list[float] = []
    highs: list[float] = []
    for i in range(ny):
        for j in range(nx):
            tile = v[:, ys[i] : ys[i + 1], xs[j] : xs[j + 1]]
            # NaN/inf voxels (denoise artifacts) must not poison the levels:
            # nanpercentile ignores them, and an entirely non-finite tile is
            # skipped rather than emitting a NaN bound.
            if not np.isfinite(tile).any():
                continue
            lows.append(float(np.nanpercentile(np.where(np.isfinite(tile), tile, np.nan), 1)))
            highs.append(float(np.nanpercentile(np.where(np.isfinite(tile), tile, np.nan), 99)))
    if not lows:
        return 0.0, 0.0
    return float(np.median(lows)), float(np.max(highs))


def analyze_channel_intensities(
    input_dir: Path,
    channel: int,
    sample_count: int = 5,
) -> dict[str, Any]:
    """
    Analyze intensity statistics for a single channel from preprocessed TIFF files.

    Parameters
    ----------
    input_dir : Path
        Directory containing preprocessed TIFF files (e.g., FixedOffsetCorrected_Crop/scene_S0/)
    channel : int
        Channel index to analyze (0-based)
    sample_count : int
        Number of timepoints to sample (evenly distributed)

    Returns
    -------
    dict
        Statistics including per-timepoint values, overall summary, histogram data,
        and recommendations for raw_max with mitotic headroom.
    """
    from tifffile import imread

    # Find TIFF files for this channel
    pattern = f"*_C{channel}_T*.tif"
    tiff_files = sorted(input_dir.glob(pattern))

    if not tiff_files:
        # Try alternative pattern without underscore before C
        pattern = f"*C{channel}_T*.tif"
        tiff_files = sorted(input_dir.glob(pattern))

    if not tiff_files:
        logger.warning(f"No files found for channel {channel} in {input_dir}")
        return {
            "error": f"No files found matching *_C{channel}_T*.tif",
            "channel": channel,
            "input_dir": str(input_dir),
        }

    logger.info(f"Found {len(tiff_files)} files for channel {channel}")

    # Sample evenly across timepoints
    if len(tiff_files) <= sample_count:
        sampled_files = tiff_files
    else:
        indices = np.linspace(0, len(tiff_files) - 1, sample_count, dtype=int)
        sampled_files = [tiff_files[i] for i in indices]

    results: dict[str, Any] = {
        "channel": channel,
        "files_total": len(tiff_files),
        "files_sampled": len(sampled_files),
        "timepoints": [],
        "overall": {},
        "histogram": {"bins": [], "counts": []},
        "recommendations": {},
    }

    all_min: list[int] = []
    all_max: list[int] = []
    all_p99: list[int] = []
    all_p999: list[int] = []
    # Accumulate full flat arrays across sampled timepoints, bounded by a
    # byte cap so analyzing many large Z-stacks doesn't push Streamlit into
    # multi-GB allocations. Above the cap, each volume is uniformly
    # random-downsampled to an equal per-volume budget (reservoir-style).
    flats: list[np.ndarray] = []
    all_tile_low: list[float] = []
    all_tile_high: list[float] = []
    flats_bytes = 0
    # ~2 GB float32 = ~500M values — large enough that typical single-tp
    # volumes fit whole; only multi-tp aggregates trigger the rebalance.
    flats_cap_bytes = 2 * 1024 * 1024 * 1024

    for tiff_path in sampled_files:
        try:
            img = imread(str(tiff_path))

            # Extract timepoint from filename
            tp_match = re.search(r"_T(\d+)", tiff_path.name)
            tp_name = f"T{tp_match.group(1)}" if tp_match else tiff_path.stem

            # Single GPU/CPU-vectorized pass: percentiles share one sort,
            # min/max/mean/median run as single reductions, and the flat
            # float32 CPU copy used by the histogram accumulator is returned
            # alongside so we never touch the data twice.
            file_stats, img_flat_f32 = _compute_per_file_stats(img)
            stats = {"timepoint": tp_name, "file": tiff_path.name, **file_stats}
            results["timepoints"].append(stats)

            all_min.append(stats["min"])
            all_max.append(stats["max"])
            all_p99.append(stats["p99"])
            all_p999.append(stats["p99.9"])
            t_low, t_high = tile_norm_levels(img)
            all_tile_low.append(t_low)
            all_tile_high.append(t_high)

            # Reservoir-style bounded accumulation: every sampled volume
            # contributes equally to the histogram. When the cap is exceeded,
            # all volumes (including older ones) get uniformly downsampled to
            # an equal per-volume budget so we don't bias toward early files.
            flats.append(img_flat_f32)
            flats_bytes += img_flat_f32.nbytes
            if flats_bytes > flats_cap_bytes:
                per_volume_values = max(1, (flats_cap_bytes // img_flat_f32.itemsize) // len(flats))
                rng = np.random.default_rng()
                for i, vol_arr in enumerate(flats):
                    if vol_arr.size <= per_volume_values:
                        continue
                    if per_volume_values <= 10_000_000:
                        idx = rng.choice(vol_arr.size, size=per_volume_values, replace=False)
                    else:
                        idx = rng.permutation(vol_arr.size)[:per_volume_values]
                    flats[i] = np.ascontiguousarray(vol_arr[idx], dtype=np.float32)
                flats_bytes = sum(a.nbytes for a in flats)

            logger.debug(f"Analyzed {tp_name}: min={stats['min']}, max={stats['max']}, p99={stats['p99']}")

        except Exception as e:
            logger.error(f"Error analyzing {tiff_path}: {e}")
            continue

    if not results["timepoints"]:
        return {"error": "Failed to analyze any files", "channel": channel}

    # Overall statistics (across all sampled timepoints)
    results["overall"] = {
        "min": min(all_min),
        "max": max(all_max),
        "p99_min": min(all_p99),
        "p99_max": max(all_p99),
        "p99.9_min": min(all_p999),
        "p99.9_max": max(all_p999),
        "tile_low": float(np.median(all_tile_low)) if all_tile_low else None,
        "tile_high": float(max(all_tile_high)) if all_tile_high else None,
    }

    if flats:
        full = np.concatenate(flats) if len(flats) > 1 else flats[0]
        # Trim the top OUTLIER_TRIM_HI_PERCENTILE before histogramming so
        # bins focus on the real distribution rather than spanning empty
        # space up to a few camera hot pixels.
        trim_hi, hist_counts, hist_edges = _compute_trimmed_histogram(full, bins=400)
        results["histogram"] = {
            "counts": hist_counts.tolist(),
            "bin_edges": hist_edges.tolist(),
            "bin_centers": [(hist_edges[i] + hist_edges[i + 1]) / 2 for i in range(len(hist_counts))],
            "trim_hi": float(trim_hi),
            "trim_hi_percentile": float(OUTLIER_TRIM_HI_PERCENTILE),
        }

    # Recommendations with 2x mitotic headroom
    p99_max = results["overall"]["p99_max"]
    p999_max = results["overall"]["p99.9_max"]
    actual_max = results["overall"]["max"]

    results["recommendations"] = {
        "raw_max_p99_2x": int(p99_max * 2),
        "raw_max_p999_2x": int(p999_max * 2),
        "raw_max_max": actual_max,
        # Tile-norm-derived level: brightest tile's P99 with the same 2x
        # mitotic headroom — robust to spatial background gradients.
        "raw_max_tile_2x": int(results["overall"]["tile_high"] * 2)
        if results["overall"]["tile_high"] is not None
        else None,
        "recommended": int(p99_max * 2),
        "basis": "P99 × 2 provides headroom for mitotic 2x brightening",
    }

    logger.info(
        f"Channel {channel} analysis complete: P99={p99_max}, recommended raw_max={results['recommendations']['recommended']}"
    )

    return results


def analyze_all_channels(
    input_dir: Path,
    channels: list[int],
    sample_count: int = 5,
) -> dict[int, dict[str, Any]]:
    """
    Analyze intensity statistics for multiple channels.

    Parameters
    ----------
    input_dir : Path
        Directory containing preprocessed TIFF files
    channels : list[int]
        List of channel indices to analyze
    sample_count : int
        Number of timepoints to sample per channel

    Returns
    -------
    dict[int, dict]
        Dictionary mapping channel index to analysis results
    """
    results = {}
    for ch in channels:
        logger.info(f"Analyzing channel {ch}...")
        results[ch] = analyze_channel_intensities(input_dir, ch, sample_count)
    return results


#: Page backgrounds the theme-aware figures are drawn on (``backgroundColor`` of ``[theme.light]`` /
#: ``[theme.dark]`` in ``bfs2/ui/.streamlit/config.toml``). The figures are filled with this colour, so
#: they blend into the page and their text, markers and legend are legible against it.
THEME_BACKGROUND = {"light": "#F1F5F9", "dark": "#081428"}
THEME_TEXT = {"light": "#0F172A", "dark": "#E2E8F0"}
_THEME_AXIS = {"light": "#64748B", "dark": "#94A3B8"}
# Named colours the legacy plots use that fall below 3:1 against the dark page background.
_DARK_SERIES = {
    "steelblue": "#60A5FA",
    "blue": "#60A5FA",
    "purple": "#C084FC",
    "darkred": "#FCA5A5",
    "green": "#4ADE80",
    "darkgreen": "#16A34A",
}


def _series_color(name: str, theme: str | None) -> str:
    return _DARK_SERIES.get(name, name) if theme == "dark" else name


def _apply_figure_theme(fig: Any, ax: Any, theme: str | None) -> None:
    """Fill ``fig`` with the ``theme`` page background and make its text, axes, grid and legend readable on it.

    The fill is opaque rather than transparent on purpose: Streamlit only learns of a theme switch on the
    next rerun, so a transparent figure keeps its old text colour on the new page (light text on a light
    page) until then, while a filled one stays legible as a panel.

    ``None`` leaves the figure exactly as drawn.
    """
    if theme is None:
        return
    if theme not in THEME_TEXT:
        raise ValueError(f"Unknown figure theme {theme!r}. Valid themes: {', '.join(THEME_TEXT)} (or None).")
    text, axis, background = THEME_TEXT[theme], _THEME_AXIS[theme], THEME_BACKGROUND[theme]
    fig.patch.set_facecolor(background)
    ax.set_facecolor(background)
    ax.tick_params(which="both", colors=text)
    for label in (ax.xaxis.label, ax.yaxis.label, ax.title, *ax.texts):
        label.set_color(text)
    for spine in ax.spines.values():
        spine.set_color(axis)
    ax.grid(True, color=axis, alpha=0.3, linewidth=0.5)
    ax.set_axisbelow(True)
    legend = ax.get_legend()
    if legend is not None:
        legend.get_frame().set_facecolor(background)
        legend.get_frame().set_edgecolor(axis)
        legend.get_frame().set_alpha(0.85)
        for label in legend.get_texts():
            label.set_color(text)


def create_intensity_histogram_figure(
    stats: dict[str, Any],
    current_raw_max: int | None = None,
    channel_name: str | None = None,
    *,
    theme: str | None = None,
) -> Any:
    """
    Create matplotlib histogram figure with percentile markers.

    Parameters
    ----------
    stats : dict
        Analysis results from analyze_channel_intensities()
    current_raw_max : int, optional
        Current raw_max setting to display as vertical line
    channel_name : str, optional
        Channel name for title
    theme : {"light", "dark"}, optional
        Draw on that page theme's background colour with text and markers readable on it.
        ``None`` (default) keeps the plain matplotlib appearance.

    Returns
    -------
    matplotlib.figure.Figure
        Histogram figure ready for display
    """
    import matplotlib.pyplot as plt

    if "error" in stats or "histogram" not in stats:
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.text(
            0.5,
            0.5,
            f"No data available: {stats.get('error', 'Unknown error')}",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        _apply_figure_theme(fig, ax, theme)
        return fig

    fig, ax = plt.subplots(figsize=(6, 3))

    hist_data = stats["histogram"]
    counts = hist_data["counts"]
    bin_centers = hist_data["bin_centers"]
    bin_width = bin_centers[1] - bin_centers[0] if len(bin_centers) > 1 else 1

    # Bar chart with log scale for counts
    ax.bar(bin_centers, counts, width=bin_width * 0.9, alpha=0.7, color=_series_color("steelblue", theme))
    ax.set_yscale("log")

    # Get overall stats for markers
    overall = stats["overall"]
    p99 = overall["p99_max"]
    p999 = overall["p99.9_max"]
    max_val = overall["max"]

    # Mark percentiles with vertical lines
    ax.axvline(p99, color="orange", linestyle="--", linewidth=1.5, label=f"P99: {p99:,}")
    ax.axvline(p999, color="red", linestyle="--", linewidth=1.5, label=f"P99.9: {p999:,}")
    ax.axvline(max_val, color=_series_color("darkred", theme), linestyle=":", linewidth=1.5, label=f"Max: {max_val:,}")

    # Mark current raw_max if provided
    if current_raw_max:
        ax.axvline(
            current_raw_max,
            color=_series_color("green", theme),
            linestyle="-",
            linewidth=2,
            label=f"Raw Max: {current_raw_max:,}",
        )

    # Mark recommended (P99 × 2)
    rec = stats["recommendations"]["recommended"]
    ax.axvline(rec, color=_series_color("blue", theme), linestyle="-.", linewidth=1.5, label=f"Rec (P99×2): {rec:,}")

    ax.set_xlabel("Pixel Intensity")
    ax.set_ylabel("Count (log)")

    title = f"Channel {stats['channel']} Intensity Distribution"
    if channel_name:
        title = f"{channel_name} Intensity Distribution"
    ax.set_title(title)

    ax.legend(loc="upper right", fontsize=8)

    # Set x-axis limits to show main distribution without outlier compression
    # Use P99.9 * 1.5 or max_val, whichever is smaller, to avoid outlier stretching
    x_right_limit = min(p999 * 1.5, max_val * 1.1) if p999 > 0 else max_val * 1.1
    # But ensure raw_max and recommended values are visible
    if current_raw_max:
        x_right_limit = max(x_right_limit, current_raw_max * 1.1)
    x_right_limit = max(x_right_limit, rec * 1.1)
    ax.set_xlim(left=0, right=x_right_limit)

    plt.tight_layout()
    _apply_figure_theme(fig, ax, theme)
    return fig


def create_output_histogram_figure(
    stats: dict[str, Any],
    current_out_min: float | None = None,
    current_out_max: float | None = None,
    channel_name: str | None = None,
    *,
    theme: str | None = None,
) -> tuple[Any, dict[str, Any]]:
    """
    Create matplotlib histogram figure for denoised output with out_min/out_max markers.

    Parameters
    ----------
    stats : dict
        Analysis results from analyze_channel_intensities()
    current_out_min : float, optional
        Current out_min setting to display as vertical line
    current_out_max : float, optional
        Current out_max setting to display as vertical line
    channel_name : str, optional
        Channel name for title
    theme : {"light", "dark"}, optional
        Draw on that page theme's background colour with text and markers readable on it.
        ``None`` (default) keeps the plain matplotlib appearance.

    Returns
    -------
    tuple[matplotlib.figure.Figure, dict]
        (Histogram figure, pixel_stats dict with below_min, in_range, above_max counts)
    """
    import matplotlib.pyplot as plt

    if "error" in stats or "histogram" not in stats:
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.text(
            0.5,
            0.5,
            f"No data available: {stats.get('error', 'Unknown error')}",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        _apply_figure_theme(fig, ax, theme)
        return fig, {}

    fig, ax = plt.subplots(figsize=(6, 3))

    hist_data = stats["histogram"]
    counts = np.array(hist_data["counts"])
    bin_centers = np.array(hist_data["bin_centers"])
    bin_width = bin_centers[1] - bin_centers[0] if len(bin_centers) > 1 else 1

    # Calculate mode (bin with highest count)
    mode_idx = int(np.argmax(counts))
    mode_val = int(bin_centers[mode_idx])

    # Calculate pixel counts in each region based on out_min/out_max
    pixel_stats: dict[str, float] = {"below_min": 0, "in_range": 0, "above_max": 0, "total": int(np.sum(counts))}
    if current_out_min is not None and current_out_max is not None:
        below_mask = bin_centers < current_out_min
        above_mask = bin_centers > current_out_max
        in_range_mask = (bin_centers >= current_out_min) & (bin_centers <= current_out_max)

        pixel_stats["below_min"] = int(np.sum(counts[below_mask]))
        pixel_stats["above_max"] = int(np.sum(counts[above_mask]))
        pixel_stats["in_range"] = int(np.sum(counts[in_range_mask]))

        # Calculate percentages
        total = pixel_stats["total"]
        if total > 0:
            pixel_stats["below_min_pct"] = pixel_stats["below_min"] / total * 100
            pixel_stats["in_range_pct"] = pixel_stats["in_range"] / total * 100
            pixel_stats["above_max_pct"] = pixel_stats["above_max"] / total * 100

    # Bar chart with log scale for counts
    ax.bar(bin_centers, counts, width=bin_width * 0.9, alpha=0.7, color="coral")
    ax.set_yscale("log")

    # Get overall stats for markers
    overall = stats["overall"]
    min_val = overall["min"]
    max_val = overall["max"]
    p999 = overall["p99.9_max"]

    # Mark mode (most common value - good for background/out_min)
    ax.axvline(mode_val, color=_series_color("purple", theme), linestyle="-", linewidth=2, label=f"Mode: {mode_val:,}")

    # Mark min, max, p99.9 with vertical lines
    ax.axvline(min_val, color=_series_color("blue", theme), linestyle=":", linewidth=1.5, label=f"Min: {min_val:,}")
    ax.axvline(p999, color="orange", linestyle="--", linewidth=1.5, label=f"P99.9: {p999:,}")
    ax.axvline(max_val, color="red", linestyle="--", linewidth=1.5, label=f"Max: {max_val:,}")

    # Mark current out_min/out_max if provided
    if current_out_min is not None:
        ax.axvline(
            current_out_min,
            color=_series_color("green", theme),
            linestyle="-",
            linewidth=2,
            label=f"Out Min: {current_out_min:,.0f}",
        )
    if current_out_max is not None:
        ax.axvline(
            current_out_max,
            color=_series_color("darkgreen", theme),
            linestyle="-",
            linewidth=2,
            label=f"Out Max: {current_out_max:,.0f}",
        )

    ax.set_xlabel("Pixel Intensity")
    ax.set_ylabel("Count (log)")

    title = f"Channel {stats['channel']} Output Distribution"
    if channel_name:
        title = f"{channel_name}"
    ax.set_title(title)

    ax.legend(loc="upper right", fontsize=7)
    ax.set_xlim(left=0)

    plt.tight_layout()
    _apply_figure_theme(fig, ax, theme)
    return fig, pixel_stats


def get_histogram_mode(stats: dict[str, Any]) -> int | None:
    """Get the mode (most frequent value) from histogram stats."""
    if "error" in stats or "histogram" not in stats:
        return None

    hist_data = stats["histogram"]
    counts = hist_data.get("counts", [])
    bin_centers = hist_data.get("bin_centers", [])

    if not counts or not bin_centers:
        return None

    mode_idx = int(np.argmax(counts))
    return int(bin_centers[mode_idx])


def get_float_histogram_mode(stats: dict[str, Any]) -> float | None:
    """Get the mode (most frequent value) from float histogram stats."""
    if "mode" in stats:
        return float(stats["mode"])
    if "histogram" not in stats:
        return None

    hist_data = stats["histogram"]
    counts = hist_data.get("counts", [])
    bin_centers = hist_data.get("bin_centers", [])

    if not counts or not bin_centers:
        return None

    mode_idx = int(np.argmax(counts))
    return float(bin_centers[mode_idx])


def create_float_histogram_figure(
    stats: dict[str, Any],
    current_out_min: float | None = None,
    current_out_max: float | None = None,
    channel_name: str | None = None,
    *,
    theme: str | None = None,
) -> tuple[Any, dict[str, Any]]:
    """
    Create matplotlib histogram figure for denoised float output.

    Parameters
    ----------
    stats : dict
        Float statistics from denoise runner (float_stats.json)
    current_out_min : float, optional
        Current out_min float threshold
    current_out_max : float, optional
        Current out_max float threshold
    channel_name : str, optional
        Channel name for title
    theme : {"light", "dark"}, optional
        Draw on that page theme's background colour with text and markers readable on it.
        ``None`` (default) keeps the plain matplotlib appearance.

    Returns
    -------
    tuple[matplotlib.figure.Figure, dict]
        (Histogram figure, pixel_stats dict with below_min, in_range, above_max counts)
    """
    import matplotlib.pyplot as plt

    if "histogram" not in stats:
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.text(0.5, 0.5, "No histogram data available", ha="center", va="center", transform=ax.transAxes)
        _apply_figure_theme(fig, ax, theme)
        return fig, {}

    fig, ax = plt.subplots(figsize=(6, 3))

    hist_data = stats["histogram"]
    counts = np.array(hist_data["counts"])
    bin_centers = np.array(hist_data["bin_centers"])
    bin_edges = np.array(hist_data.get("bin_edges", []))
    bin_width = bin_centers[1] - bin_centers[0] if len(bin_centers) > 1 else 0.01

    # Calculate pixel counts in each region using bin edges for accuracy
    pixel_stats: dict[str, float] = {"below_min": 0, "in_range": 0, "above_max": 0, "total": int(np.sum(counts))}
    if current_out_min is not None and current_out_max is not None:
        # Use bin edges if available for more accurate classification
        if len(bin_edges) == len(counts) + 1:
            # Each bin is [edge[i], edge[i+1])
            # A bin is "below" if its upper edge <= out_min
            # A bin is "above" if its lower edge >= out_max
            # A bin is "in range" if it overlaps [out_min, out_max]
            below_min_count = 0
            above_max_count = 0
            in_range_count = 0

            for i, count in enumerate(counts):
                bin_low = bin_edges[i]
                bin_high = bin_edges[i + 1]

                if bin_high <= current_out_min:
                    # Entire bin is below out_min
                    below_min_count += count
                elif bin_low >= current_out_max:
                    # Entire bin is above out_max
                    above_max_count += count
                else:
                    # Bin overlaps with [out_min, out_max] - count as in-range
                    in_range_count += count

            pixel_stats["below_min"] = int(below_min_count)
            pixel_stats["above_max"] = int(above_max_count)
            pixel_stats["in_range"] = int(in_range_count)
        else:
            # Fallback to bin_centers comparison
            below_mask = bin_centers < current_out_min
            above_mask = bin_centers > current_out_max
            in_range_mask = (bin_centers >= current_out_min) & (bin_centers <= current_out_max)

            pixel_stats["below_min"] = int(np.sum(counts[below_mask]))
            pixel_stats["above_max"] = int(np.sum(counts[above_mask]))
            pixel_stats["in_range"] = int(np.sum(counts[in_range_mask]))

        # Voxels trimmed from the histogram tails still get recast, so count them:
        # everything below trim_lo is below out_min whenever trim_lo <= out_min,
        # everything above trim_hi is above out_max whenever trim_hi >= out_max.
        lo_extra = int(stats.get("trimmed_lo_count", 0))
        hi_extra = int(stats.get("trimmed_hi_count", 0))
        if lo_extra:
            key = "below_min" if stats.get("trim_lo", current_out_min) <= current_out_min else "in_range"
            pixel_stats[key] += lo_extra
        if hi_extra:
            key = "above_max" if stats.get("trim_hi", current_out_max) >= current_out_max else "in_range"
            pixel_stats[key] += hi_extra
        pixel_stats["total"] += lo_extra + hi_extra

        total = pixel_stats["total"]
        if total > 0:
            pixel_stats["below_min_pct"] = pixel_stats["below_min"] / total * 100
            pixel_stats["in_range_pct"] = pixel_stats["in_range"] / total * 100
            pixel_stats["above_max_pct"] = pixel_stats["above_max"] / total * 100

    # Bar chart with log scale
    ax.bar(bin_centers, counts, width=bin_width * 0.9, alpha=0.7, color="coral")
    ax.set_yscale("log")

    # Get stats for markers
    min_val = stats.get("min", 0)
    max_val = stats.get("max", 1)
    mode_val = stats.get("mode", 0)
    p99 = stats.get("p99", max_val)
    p999 = stats.get("p99.9", max_val)

    # Mark mode, percentiles, and range
    ax.axvline(
        mode_val, color=_series_color("purple", theme), linestyle="-", linewidth=2, label=f"Mode: {mode_val:.4f}"
    )
    ax.axvline(min_val, color=_series_color("blue", theme), linestyle=":", linewidth=1.5, label=f"Min: {min_val:.4f}")
    ax.axvline(p99, color="orange", linestyle="--", linewidth=1.5, label=f"P99: {p99:.4f}")
    ax.axvline(p999, color="darkorange", linestyle="-.", linewidth=1.5, label=f"P99.9: {p999:.4f}")
    ax.axvline(max_val, color="red", linestyle="--", linewidth=1.5, label=f"Max: {max_val:.4f}")

    # Mark current out_min/out_max if provided
    if current_out_min is not None:
        ax.axvline(
            current_out_min,
            color=_series_color("green", theme),
            linestyle="-",
            linewidth=2,
            label=f"Out Min: {current_out_min:.4f}",
        )
    if current_out_max is not None:
        ax.axvline(
            current_out_max,
            color=_series_color("darkgreen", theme),
            linestyle="-",
            linewidth=2,
            label=f"Out Max: {current_out_max:.4f}",
        )

    ax.set_xlabel("Float Intensity (denoised)")
    ax.set_ylabel("Count (log)")

    title = f"Channel {stats.get('channel', '?')} Float Distribution"
    if channel_name:
        title = f"{channel_name}"
    ax.set_title(title)

    ax.legend(loc="upper right", fontsize=6)

    # Set x-axis limits to show main distribution without outlier compression
    # For float data, use P99.9 * 1.5 or max_val, whichever is smaller
    x_right_limit = min(p999 * 1.5, max_val * 1.1) if p999 > 0 else max_val * 1.1
    # But ensure out_max is visible if provided
    if current_out_max is not None:
        x_right_limit = max(x_right_limit, current_out_max * 1.1)
    # For float data, typically 0-1 or 0-2 range, ensure reasonable display
    x_right_limit = max(x_right_limit, 0.1)  # Minimum display range
    # Label-free model heads can produce signed floats; let the left edge
    # follow the actual minimum (or out_min) so users can see the negative
    # tail and verify their thresholds visually.
    x_left_candidates = [0.0, float(stats.get("trim_lo", min_val))]
    if current_out_min is not None:
        x_left_candidates.append(float(current_out_min) * 1.1)
    x_left_limit = min(x_left_candidates)
    ax.set_xlim(left=x_left_limit, right=x_right_limit)

    plt.tight_layout()
    _apply_figure_theme(fig, ax, theme)
    return fig, pixel_stats


def compute_float_stats(volume: np.ndarray) -> dict[str, Any]:
    """Compute float statistics from a float32 volume.

    Returns the same stats dict format used by denoise's float_stats.json,
    so that ``create_float_histogram_figure`` works for both denoise and
    label-free outputs.

    Parameters
    ----------
    volume : np.ndarray
        Float32 volume (e.g. raw model output before uint16 rescaling).

    Returns
    -------
    dict
        Keys: min, max, mean, p99, p99.9, mode, histogram {counts, bin_edges, bin_centers}.
    """
    flat = volume.ravel()
    # fp16 inference can emit a few inf/NaN voxels; one NaN turns every
    # percentile below into NaN and an inf breaks np.histogram's auto-range.
    finite = np.isfinite(flat)
    if not finite.all():
        flat = flat[finite]
    if flat.size == 0:
        return {"error": "Prediction contains no finite values (all NaN/inf); cannot compute float stats."}

    min_val = float(np.min(flat))
    max_val = float(np.max(flat))
    mean_val = float(np.mean(flat))

    # Trim outliers on BOTH tails before percentiles and histogram so the
    # displayed distribution and the recommended thresholds reflect the real
    # signal. Label-free output is signed, and a handful of extreme negative
    # voxels (e.g. from fp16 inference) would otherwise stretch the 400 bins
    # so far that the whole modal peak collapses into one or two bins.
    trimmed, trim_hi = _trim_high_outliers(flat)
    trimmed_hi_count = flat.size - trimmed.size
    trim_lo = float(np.percentile(trimmed, 100.0 - OUTLIER_TRIM_HI_PERCENTILE))
    n_before_lo = trimmed.size
    if trim_lo > float(trimmed.min()):
        trimmed = trimmed[trimmed >= trim_lo]
    trimmed_lo_count = n_before_lo - trimmed.size
    p99 = float(np.percentile(trimmed, 99))
    p999 = float(np.percentile(trimmed, 99.9))

    hist_counts, hist_edges = np.histogram(trimmed, bins=400)
    bin_centers = [(hist_edges[i] + hist_edges[i + 1]) / 2 for i in range(len(hist_counts))]

    mode_idx = int(np.argmax(hist_counts))
    mode_val = float(bin_centers[mode_idx])

    tile_low, tile_high = tile_norm_levels(volume)
    return {
        "min": min_val,
        "max": max_val,
        "mean": mean_val,
        "p99": p99,
        "p99.9": p999,
        "mode": mode_val,
        "tile_low": tile_low,
        "tile_high": tile_high,
        "trim_hi": float(trim_hi),
        "trim_hi_percentile": float(OUTLIER_TRIM_HI_PERCENTILE),
        "trim_lo": trim_lo,
        "trimmed_lo_count": int(trimmed_lo_count),
        "trimmed_hi_count": int(trimmed_hi_count),
        "histogram": {
            "counts": hist_counts.tolist(),
            "bin_edges": hist_edges.tolist(),
            "bin_centers": [float(c) for c in bin_centers],
        },
    }


def get_scene_directories(preprocessed_dir: Path, denoise_input_source: str = "auto") -> list[Path]:
    """
    Find scene subdirectories in a preprocessed folder.

    Parameters
    ----------
    preprocessed_dir : Path
        Path to preprocessed folder (e.g., project/FixedOffsetCorrected_Crop)
    denoise_input_source : str
        Input source setting to determine which folder to look in

    Returns
    -------
    list[Path]
        List of scene subdirectory paths
    """
    if not preprocessed_dir.exists():
        return []

    # Find scene subdirectories (named like *_S0, *_S1, etc.)
    scene_dirs = [d for d in preprocessed_dir.iterdir() if d.is_dir() and re.search(r"_S\d+$", d.name)]

    return sorted(scene_dirs)


def parse_channel_list(channels_str: str) -> list[int]:
    """
    Parse channel specification string to list of integers.

    Parameters
    ----------
    channels_str : str
        Channel specification: "0", "0,1", "all", etc.

    Returns
    -------
    list[int]
        List of channel indices
    """
    if not channels_str or channels_str.strip().lower() == "all":
        # Default to channels 0 and 1 if "all"
        return [0, 1]

    channels = []
    for part in str(channels_str).split(","):
        part = part.strip()
        if part.isdigit():
            channels.append(int(part))

    return channels if channels else [0]
