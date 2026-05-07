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

    results = {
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
    all_pixels_sampled: list[int] = []  # For combined histogram

    for tiff_path in sampled_files:
        try:
            img = imread(str(tiff_path))

            # Extract timepoint from filename
            tp_match = re.search(r"_T(\d+)", tiff_path.name)
            tp_name = f"T{tp_match.group(1)}" if tp_match else tiff_path.stem

            # Compute statistics
            img_flat = img.flatten()
            stats = {
                "timepoint": tp_name,
                "file": tiff_path.name,
                "min": int(img.min()),
                "max": int(img.max()),
                "mean": round(float(img.mean()), 1),
                "median": int(np.median(img)),
                "p95": int(np.percentile(img_flat, 95)),
                "p99": int(np.percentile(img_flat, 99)),
                "p99.9": int(np.percentile(img_flat, 99.9)),
            }
            results["timepoints"].append(stats)

            all_min.append(stats["min"])
            all_max.append(stats["max"])
            all_p99.append(stats["p99"])
            all_p999.append(stats["p99.9"])

            # Sample pixels for histogram (subsample to limit memory)
            # Take ~10000 pixels per image max
            step = max(1, len(img_flat) // 10000)
            all_pixels_sampled.extend(img_flat[::step].tolist())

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
    }

    # Compute histogram from sampled pixels
    if all_pixels_sampled:
        # Use 100 bins, auto-range
        hist_counts, hist_edges = np.histogram(all_pixels_sampled, bins=100)
        results["histogram"] = {
            "counts": hist_counts.tolist(),
            "bin_edges": hist_edges.tolist(),
            "bin_centers": [(hist_edges[i] + hist_edges[i + 1]) / 2 for i in range(len(hist_counts))],
        }

    # Recommendations with 2x mitotic headroom
    p99_max = results["overall"]["p99_max"]
    p999_max = results["overall"]["p99.9_max"]
    actual_max = results["overall"]["max"]

    results["recommendations"] = {
        "raw_max_p99_2x": int(p99_max * 2),
        "raw_max_p999_2x": int(p999_max * 2),
        "raw_max_max": actual_max,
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


def create_intensity_histogram_figure(
    stats: dict[str, Any],
    current_raw_max: int | None = None,
    channel_name: str | None = None,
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
        return fig

    fig, ax = plt.subplots(figsize=(6, 3))

    hist_data = stats["histogram"]
    counts = hist_data["counts"]
    bin_centers = hist_data["bin_centers"]
    bin_width = bin_centers[1] - bin_centers[0] if len(bin_centers) > 1 else 1

    # Bar chart with log scale for counts
    ax.bar(bin_centers, counts, width=bin_width * 0.9, alpha=0.7, color="steelblue")
    ax.set_yscale("log")

    # Get overall stats for markers
    overall = stats["overall"]
    p99 = overall["p99_max"]
    p999 = overall["p99.9_max"]
    max_val = overall["max"]

    # Mark percentiles with vertical lines
    ax.axvline(p99, color="orange", linestyle="--", linewidth=1.5, label=f"P99: {p99:,}")
    ax.axvline(p999, color="red", linestyle="--", linewidth=1.5, label=f"P99.9: {p999:,}")
    ax.axvline(max_val, color="darkred", linestyle=":", linewidth=1.5, label=f"Max: {max_val:,}")

    # Mark current raw_max if provided
    if current_raw_max:
        ax.axvline(current_raw_max, color="green", linestyle="-", linewidth=2, label=f"Raw Max: {current_raw_max:,}")

    # Mark recommended (P99 × 2)
    rec = stats["recommendations"]["recommended"]
    ax.axvline(rec, color="blue", linestyle="-.", linewidth=1.5, label=f"Rec (P99×2): {rec:,}")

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
    return fig


def create_output_histogram_figure(
    stats: dict[str, Any],
    current_out_min: float | None = None,
    current_out_max: float | None = None,
    channel_name: str | None = None,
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
    pixel_stats = {"below_min": 0, "in_range": 0, "above_max": 0, "total": int(np.sum(counts))}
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
    ax.axvline(mode_val, color="purple", linestyle="-", linewidth=2, label=f"Mode: {mode_val:,}")

    # Mark min, max, p99.9 with vertical lines
    ax.axvline(min_val, color="blue", linestyle=":", linewidth=1.5, label=f"Min: {min_val:,}")
    ax.axvline(p999, color="orange", linestyle="--", linewidth=1.5, label=f"P99.9: {p999:,}")
    ax.axvline(max_val, color="red", linestyle="--", linewidth=1.5, label=f"Max: {max_val:,}")

    # Mark current out_min/out_max if provided
    if current_out_min is not None:
        ax.axvline(current_out_min, color="green", linestyle="-", linewidth=2, label=f"Out Min: {current_out_min:,.0f}")
    if current_out_max is not None:
        ax.axvline(
            current_out_max, color="darkgreen", linestyle="-", linewidth=2, label=f"Out Max: {current_out_max:,.0f}"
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

    Returns
    -------
    tuple[matplotlib.figure.Figure, dict]
        (Histogram figure, pixel_stats dict with below_min, in_range, above_max counts)
    """
    import matplotlib.pyplot as plt

    if "histogram" not in stats:
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.text(0.5, 0.5, "No histogram data available", ha="center", va="center", transform=ax.transAxes)
        return fig, {}

    fig, ax = plt.subplots(figsize=(6, 3))

    hist_data = stats["histogram"]
    counts = np.array(hist_data["counts"])
    bin_centers = np.array(hist_data["bin_centers"])
    bin_edges = np.array(hist_data.get("bin_edges", []))
    bin_width = bin_centers[1] - bin_centers[0] if len(bin_centers) > 1 else 0.01

    # Calculate pixel counts in each region using bin edges for accuracy
    pixel_stats = {"below_min": 0, "in_range": 0, "above_max": 0, "total": int(np.sum(counts))}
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
    ax.axvline(mode_val, color="purple", linestyle="-", linewidth=2, label=f"Mode: {mode_val:.4f}")
    ax.axvline(min_val, color="blue", linestyle=":", linewidth=1.5, label=f"Min: {min_val:.4f}")
    ax.axvline(p99, color="orange", linestyle="--", linewidth=1.5, label=f"P99: {p99:.4f}")
    ax.axvline(p999, color="darkorange", linestyle="-.", linewidth=1.5, label=f"P99.9: {p999:.4f}")
    ax.axvline(max_val, color="red", linestyle="--", linewidth=1.5, label=f"Max: {max_val:.4f}")

    # Mark current out_min/out_max if provided
    if current_out_min is not None:
        ax.axvline(current_out_min, color="green", linestyle="-", linewidth=2, label=f"Out Min: {current_out_min:.4f}")
    if current_out_max is not None:
        ax.axvline(
            current_out_max, color="darkgreen", linestyle="-", linewidth=2, label=f"Out Max: {current_out_max:.4f}"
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
    ax.set_xlim(left=0, right=x_right_limit)

    plt.tight_layout()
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
    # Subsample for histogram if very large
    step = max(1, len(flat) // 500_000)
    sampled = flat[::step]

    min_val = float(np.min(flat))
    max_val = float(np.max(flat))
    mean_val = float(np.mean(flat))
    p99 = float(np.percentile(flat, 99))
    p999 = float(np.percentile(flat, 99.9))

    hist_counts, hist_edges = np.histogram(sampled, bins=200)
    bin_centers = [(hist_edges[i] + hist_edges[i + 1]) / 2 for i in range(len(hist_counts))]

    mode_idx = int(np.argmax(hist_counts))
    mode_val = float(bin_centers[mode_idx])

    return {
        "min": min_val,
        "max": max_val,
        "mean": mean_val,
        "p99": p99,
        "p99.9": p999,
        "mode": mode_val,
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
