"""Out-of-core ROI detection: ``detect_roi_smart(..., gpu_roi_detection=True, return_mask=True)`` streamed.

The in-RAM path uploads the whole downsampled volume to the GPU (``detect_roi_gpu``) and, when its box
covers 85-95 % of the volume, labels the whole thresholded volume on the CPU
(``detect_roi_connected_components``). Both hold several bytes per voxel. :func:`detect_roi` returns the
same ``(roi, mask2d)`` reading the volume a slab of planes at a time:

* **Thresholds.** ``_compute_robust_threshold_cp`` (and ``calculate_robust_threshold``, used for an extra
  z channel by the CPU branch) only ever look at the sample ``volume[::3, ::4, ::4]`` through operations
  that depend on its multiset of values: ``np.percentile`` / ``np.median`` (order statistics combined with
  numpy's own ``_lerp``, :mod:`bfs2.utils.order_stats`), fractions ``(samp > t).mean()`` (a count over n),
  ``np.histogram`` and skimage's ``threshold_otsu`` (each value's bin depends on the value alone, so a
  histogram of the distinct values weighted by their counts is the same histogram), the modal stretch (a
  per-value map). :class:`Multiset` holds the sample as a 65,536-bin histogram and the threshold twins
  below repeat the originals' steps on it.
* **GPU path.** ``fg = vol > thr`` is summed over z into the 2-D ``z_count`` one slab at a time; the 2-D
  opening, labelling and component filter are the same cupyx calls (no CuPy or no device: refused, as the
  in-RAM run would detect on the CPU then -- :func:`gpu_roi_unavailable`); the per-slice
  counts inside the XY box are a second pass; ``_flat_threshold_z_bounds`` and
  ``_extend_z_bounds_for_dim_slices`` are called as they are (the latter reads 5 strided slices and at most
  20 planes of the volume).
* **CPU connected-component branch.** ``ndi.label`` (6-connectivity) per slab, components joined across slab
  faces by a union of the labels that touch, sizes and bounding boxes summed / merged per component. The
  filter keeps components of at least ``max(0.5 % of the largest, 1000)`` voxels, so only components of at
  least 1000 voxels (and those still open at the slab's last plane) are kept; the rest only count.
  scipy numbers labels in raster order of their first voxel, so ``(slab, label)`` orders components as the
  original's stable sort does when it breaks ties.

Branches the out-of-core path does not reproduce raise :class:`ROINotReproduced`: a threshold method other
than ``robust``, BR-subtracted input, no foreground above the threshold, and every exception fallback
(those re-threshold with the CPU robust method on the whole volume).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import numpy as np

from bfs2.utils.order_stats import _lerp, _percentile_plan

logger = logging.getLogger(__name__)

_HIST_BINS = 1 << 16


class ROINotReproduced(ValueError):
    """The ROI branch this input takes is not reproduced out of core."""


# --------------------------------------------------------------------------------------------------
# The ROI threshold sample as a multiset
# --------------------------------------------------------------------------------------------------


class Multiset:
    """A float64 sample held as its distinct values (ascending) with their counts.

    Every method returns what the numpy / skimage call named in it returns on the expanded sample.
    """

    __slots__ = ("_cum", "counts", "n", "values")

    def __init__(self, values: np.ndarray, counts: np.ndarray):
        values = np.asarray(values, np.float64)
        counts = np.asarray(counts, np.int64)
        keep = counts > 0
        values, counts = values[keep], counts[keep]
        order = np.argsort(values, kind="stable")
        self.values = values[order]
        self.counts = counts[order]
        self.n = int(self.counts.sum())
        self._cum = np.cumsum(self.counts)

    @classmethod
    def from_histogram(cls, hist: np.ndarray) -> Multiset:
        idx = np.flatnonzero(hist)
        return cls(idx.astype(np.float64), hist[idx])

    def __len__(self) -> int:
        return self.n

    def _kth(self, k: int) -> np.float64:
        return self.values[int(np.searchsorted(self._cum, k, side="right"))]

    def percentile(self, q: float) -> Any:
        """``np.percentile(samp, q)``."""
        prev, nxt, gamma = _percentile_plan(q, self.n)
        return _lerp(self._kth(prev), self._kth(nxt), gamma)

    def median(self) -> np.float64:
        """``np.median(samp)``: the middle element, or the mean of the two middle ones."""
        half = self.n // 2
        if self.n % 2:
            return np.float64(self._kth(half))
        return np.float64(self._kth(half - 1) + self._kth(half)) / 2

    def min(self) -> np.float64:
        return self.values[0]

    def max(self) -> np.float64:
        return self.values[-1]

    def frac_gt(self, threshold: float) -> float:
        """``float((samp > threshold).mean())``."""
        return float(np.float64(int(self.counts[self.values > threshold].sum())) / self.n)

    def select_le(self, threshold: float) -> Multiset:
        """``samp[samp <= threshold]``."""
        keep = self.values <= threshold
        return Multiset(self.values[keep], self.counts[keep])

    def map(self, fn: Callable[[np.ndarray], np.ndarray]) -> Multiset:
        """The multiset of ``fn(samp)`` for an elementwise ``fn``."""
        return Multiset(fn(self.values), self.counts)

    def histogram(self, bins: int, range: tuple[float, float] | None = None) -> tuple[np.ndarray, np.ndarray]:  # noqa: A002
        """``np.histogram(samp, bins=bins, range=range)``."""
        return np.histogram(self.values, bins=bins, range=range, weights=self.counts)


def sample_multiset(volume: np.ndarray) -> Multiset:
    """``volume[::3, ::4, ::4]`` as a multiset (as uint16: what ``cp.asarray(volume, dtype=cp.uint16)`` holds).

    Reads only the planes the sample takes, one at a time.
    """
    hist = np.zeros(_HIST_BINS, np.int64)
    for z in range(0, volume.shape[0], 3):
        plane = np.asarray(volume[z, ::4, ::4]).astype(np.uint16, copy=False)
        hist += np.bincount(plane.reshape(-1), minlength=_HIST_BINS)
    return Multiset.from_histogram(hist)


def threshold_otsu(samp: Multiset) -> np.float64:
    """``skimage.filters.threshold_otsu(samp)`` (nbins=256) of the expanded sample."""
    if len(samp.values) == 1:  # every pixel equals the first one
        return samp.values[0]
    counts, edges = samp.histogram(256)  # skimage.exposure.histogram(source_range='image') of a float image
    bin_centers = (edges[:-1] + edges[1:]) / 2.0
    counts = counts.astype("float32", copy=False)
    weight1 = np.cumsum(counts)
    weight2 = np.cumsum(counts[::-1])[::-1]
    mean1 = np.cumsum(counts * bin_centers) / weight1
    mean2 = (np.cumsum((counts * bin_centers)[::-1]) / weight2[::-1])[::-1]
    variance12 = weight1[:-1] * weight2[1:] * (mean1[:-1] - mean2[1:]) ** 2
    return bin_centers[np.argmax(variance12)]


def _modal_stretch_params(
    samp: Multiset, high_percentile: float = 99.9, n_bins: int = 256
) -> tuple[float, float, bool]:
    """roi_detection._compute_modal_stretch_params."""
    if len(samp) == 0:
        return 0.0, 0.0, False
    p1 = float(samp.percentile(1))
    p999 = float(samp.percentile(99.9))
    if p999 <= p1:
        return p1, p1, False
    hist, bin_edges = samp.histogram(n_bins, range=(p1, p999))
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    mode_value = float(bin_centers[int(np.argmax(hist))])
    high_value = float(samp.percentile(high_percentile))
    return mode_value, high_value, (high_value - mode_value) > (p999 - p1) * 0.05


def _gap_threshold(samp: Multiset, n_samples: int) -> float | None:
    """The histogram-valley candidate of both robust thresholds."""
    from scipy.ndimage import gaussian_filter1d
    from scipy.signal import find_peaks

    data_min, data_max = float(samp.min()), float(samp.max())
    if not data_max > data_min:
        return None
    n_bins = min(256, max(64, int((data_max - data_min) / 100)))
    hist, bin_edges = samp.histogram(n_bins)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    hist_smooth = gaussian_filter1d(hist.astype(float), sigma=2)
    peaks, _ = find_peaks(hist_smooth, height=n_samples * 0.001)
    if len(peaks) < 2:
        return None
    peak_heights = hist_smooth[peaks]
    sorted_peak_indices = np.argsort(peak_heights)[::-1]
    top_two_peaks = sorted(peaks[sorted_peak_indices[:2]])
    valley_region = hist_smooth[top_two_peaks[0] : top_two_peaks[1] + 1]
    if len(valley_region) == 0:
        return None
    return float(bin_centers[top_two_peaks[0] + np.argmin(valley_region)])


def robust_threshold(
    samp: Multiset,
    *,
    cpu: bool,
    min_foreground_fraction: float = 0.0001,
    max_foreground_fraction: float = 0.20,
    target_foreground_fraction: float = 0.12,
    mad_multiplier: float = 5.0,
    modal_stretch_high_percentile: float = 99.9,
    roi_percentile_value: float | None = None,
    low_contrast_percentiles: bool = True,
) -> tuple[float | None, str]:
    """``_compute_robust_threshold_cp`` (``cpu=False``) or ``calculate_robust_threshold`` (``cpu=True``) of a
    sample, with ``br_subtracted=False`` and modal stretch on (their defaults on the segmentation path)."""
    from bfs2.segmentation.roi_detection import _select_robust_threshold_candidate, _validate_roi_percentile_value

    if roi_percentile_value is not None:
        _validate_roi_percentile_value(roi_percentile_value)
    n_samples = len(samp)
    if n_samples == 0:
        return (None if cpu else 0.0), "failed"
    low_contrast = False
    mode_value, _high, valid = _modal_stretch_params(samp, high_percentile=modal_stretch_high_percentile)
    if valid:
        mv = mode_value
        samp = samp.map(lambda v: np.maximum(v.astype(np.float64) - mv, 0))
        if cpu:
            low_contrast = float(samp.percentile(99.9)) < 100
    else:
        mode_value = 0.0

    p50 = float(samp.percentile(50))
    background = samp.select_le(p50)
    if len(background) > 0:
        bg_median = float(background.median())
        bg_mad = float(background.map(lambda v: np.abs(v - bg_median)).median())
        bg_stats_threshold = bg_median + mad_multiplier * bg_mad
    else:
        bg_median, bg_mad, bg_stats_threshold = p50, 0.0, p50

    mad_too_small = bg_mad < (bg_median * 0.01) if bg_median > 0 else bg_mad < 5
    percentile_threshold = None
    if mad_too_small:
        if roi_percentile_value is not None:
            user_pct = _validate_roi_percentile_value(roi_percentile_value)
            user_thr = float(samp.percentile(user_pct))
            user_fg_frac = samp.frac_gt(user_thr)
            if user_fg_frac > max_foreground_fraction:
                max_foreground_fraction = min(0.6, user_fg_frac + 0.01)
            percentile_threshold = user_thr
        else:
            for pct in [97.0, 98.0, 99.0, 99.5]:
                pct_thr = float(samp.percentile(pct))
                if samp.frac_gt(pct_thr) <= max_foreground_fraction:
                    percentile_threshold = pct_thr
                    break
            if percentile_threshold is None:
                percentile_threshold = float(samp.percentile(99.5))

    try:
        otsu_threshold = float(threshold_otsu(samp))
    except Exception:  # noqa: BLE001 - the originals fall back the same way
        otsu_threshold = float(samp.percentile(95))
    try:
        gap_threshold = _gap_threshold(samp, n_samples)
    except Exception:  # noqa: BLE001
        gap_threshold = None

    candidates: list[tuple[str, float, float]] = []
    if cpu and low_contrast_percentiles and low_contrast:
        for pct in [85.0, 80.0, 75.0, 70.0]:
            pct_thr = float(samp.percentile(pct))
            pct_fg = samp.frac_gt(pct_thr)
            if min_foreground_fraction <= pct_fg <= max_foreground_fraction:
                candidates.append(("low_contrast_percentile", pct_thr, pct_fg))
                break
    if gap_threshold is not None and gap_threshold > bg_stats_threshold:
        candidates.append(("gap_detection", gap_threshold, samp.frac_gt(gap_threshold)))
    if percentile_threshold is not None:
        candidates.append(("percentile", percentile_threshold, samp.frac_gt(percentile_threshold)))
    candidates.append(("otsu", otsu_threshold, samp.frac_gt(otsu_threshold)))
    if not mad_too_small:
        candidates.append(("background_stats", bg_stats_threshold, samp.frac_gt(bg_stats_threshold)))
    selected, method, frac = _select_robust_threshold_candidate(
        candidates=candidates,
        min_foreground_fraction=min_foreground_fraction,
        max_foreground_fraction=max_foreground_fraction,
        target_foreground_fraction=target_foreground_fraction,
    )
    logger.info(
        f"out-of-core ROI threshold ({'CPU' if cpu else 'GPU'} robust): {method} = {selected:.1f} "
        f"(fg {frac * 100:.2f}% of {n_samples:,} samples; candidates "
        + ", ".join(f"{n} {t:.1f}" for n, t, _ in candidates)
        + f"){f'; + mode {mode_value:.1f}' if mode_value > 0 else ''}"
    )
    if mode_value > 0:
        selected = selected + mode_value
    return selected, method


# --------------------------------------------------------------------------------------------------
# Streaming passes over the volume
# --------------------------------------------------------------------------------------------------


def _slabs(volume: Any, planes: int, z0: int = 0, z1: int | None = None) -> Iterator[tuple[int, np.ndarray]]:
    z1 = volume.shape[0] if z1 is None else z1
    for z in range(z0, z1, max(1, planes)):
        yield z, np.asarray(volume[z : min(z1, z + max(1, planes))])


def _planes_per_slab(volume: Any, budget: int, bytes_per_voxel: int) -> int:
    plane = int(volume.shape[1]) * int(volume.shape[2])
    return max(1, int(budget // max(1, plane * bytes_per_voxel)))


def _per_slice_counts(volume: Any, thr: float, box: tuple[int, int, int, int], planes: int) -> np.ndarray:
    """``cp.sum(volume[:, y0:y1, x0:x1] > thr, axis=(1, 2))`` (int64)."""
    y0, y1, x0, x1 = box
    out = np.zeros(volume.shape[0], np.int64)
    for z, slab in _slabs(volume, planes):
        out[z : z + slab.shape[0]] = (slab[:, y0:y1, x0:x1] > thr).sum(axis=(1, 2))
    return out


def gpu_roi_unavailable() -> str | None:
    """Why ``detect_roi_smart`` would leave its GPU path here (None when it would take it).

    Its GPU path needs ``import cupy`` and ``cupyx.scipy.ndimage`` to succeed and its first upload
    (``cp.asarray``) to reach a device; any of these failing sends the in-RAM run to its CPU detection, which
    this module does not reproduce.
    """
    try:
        import cupy as cp
        import cupyx.scipy.ndimage  # noqa: F401
    except ImportError as e:
        return f"CuPy is not importable ({e})"
    try:
        cp.asarray(np.zeros(1, np.uint16))
    except Exception as e:  # noqa: BLE001 - CUDARuntimeError and friends: what detect_roi_smart catches
        return f"CuPy reaches no CUDA device ({type(e).__name__}: {e})"
    return None


def _xp2d() -> tuple[Any, Any, Callable[[Any], np.ndarray]]:
    """cupy / cupyx.scipy.ndimage, which the 2-D steps of detect_roi_gpu run on (see :func:`gpu_roi_unavailable`)."""
    reason = gpu_roi_unavailable()
    if reason:
        raise ROINotReproduced(f"detect_roi_smart's GPU path needs CuPy on a CUDA device: {reason}")
    import cupy as cp
    import cupyx.scipy.ndimage as cp_nd

    return cp, cp_nd, cp.asnumpy


# --------------------------------------------------------------------------------------------------
# Connected components by slab (detect_roi_connected_components' labelling)
# --------------------------------------------------------------------------------------------------


class _Components:
    """3-D 6-connected components of ``volume > thr``: count, largest, and those of >= ``keep`` voxels."""

    def __init__(self, keep: int):
        self.keep = keep
        self.count = 0
        self.kept: list[tuple[int, int, tuple[int, ...]]] = []  # (size, first, bbox z0 z1 y0 y1 x0 x1)
        self.best: tuple[int, int, tuple[int, ...]] | None = None  # the largest, first-in-raster on ties

    def finalize(self, sizes: np.ndarray, firsts: np.ndarray, boxes: np.ndarray) -> None:
        if sizes.size == 0:
            return
        self.count += int(sizes.size)
        top = sizes.max()
        cand = np.flatnonzero(sizes == top)
        i = int(cand[np.argmin(firsts[cand])])
        if self.best is None or (int(top), -int(firsts[i])) > (self.best[0], -self.best[1]):
            self.best = (int(top), int(firsts[i]), tuple(int(v) for v in boxes[i]))
        for j in np.flatnonzero(sizes >= self.keep).tolist():
            self.kept.append((int(sizes[j]), int(firsts[j]), tuple(int(v) for v in boxes[j])))


def connected_components(volume: Any, thr: float, planes: int, keep: int = 1000) -> _Components:
    """Streaming ``ndi.label(volume > thr)`` statistics (default structure: 6-connectivity)."""
    from scipy import ndimage as ndi
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components as graph_components

    comps = _Components(keep)
    Y, X = int(volume.shape[1]), int(volume.shape[2])
    # open components: those with a voxel on the previous slab's last plane
    open_map = np.full((Y, X), -1, np.int64)
    open_size = np.zeros(0, np.int64)
    open_first = np.zeros(0, np.int64)
    open_box = np.zeros((0, 6), np.int64)
    for slab_idx, (z0, slab) in enumerate(_slabs(volume, planes)):
        lab, n = ndi.label(slab > thr)
        m = open_size.size
        if n == 0:
            comps.finalize(open_size, open_first, open_box)
            open_map[:] = -1
            open_size, open_first, open_box = (np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros((0, 6), np.int64))
            continue
        sizes = np.bincount(lab.reshape(-1), minlength=n + 1)[1:].astype(np.int64)
        boxes = np.empty((n, 6), np.int64)
        for k, sl in enumerate(ndi.find_objects(lab)):
            boxes[k] = (sl[0].start + z0, sl[0].stop + z0, sl[1].start, sl[1].stop, sl[2].start, sl[2].stop)
        # (slab, label) as one ordered key: scipy numbers labels in raster order of their first voxel
        firsts = (np.int64(slab_idx) << 40) + np.arange(1, n + 1, dtype=np.int64)
        first_plane = lab[0]
        touch = (open_map >= 0) & (first_plane > 0)
        a = open_map[touch]
        b = first_plane[touch].astype(np.int64) - 1 + m
        graph = coo_matrix((np.ones(a.size, np.int8), (a, b)), shape=(m + n, m + n))
        ng, group = graph_components(graph, directed=False)
        all_size = np.concatenate([open_size, sizes])
        all_first = np.concatenate([open_first, firsts])
        all_box = np.concatenate([open_box, boxes])
        g_size = np.bincount(group, weights=all_size, minlength=ng).astype(np.int64)
        order = np.argsort(group, kind="stable")
        starts = np.flatnonzero(np.r_[True, group[order][1:] != group[order][:-1]])
        g_first = np.minimum.reduceat(all_first[order], starts)
        g_box = np.empty((ng, 6), np.int64)
        for c, red in enumerate((np.minimum, np.maximum) * 3):
            g_box[:, c] = red.reduceat(all_box[order, c], starts)
        last_plane = lab[-1]
        still_open = np.zeros(ng, bool)
        last_labels = np.unique(last_plane[last_plane > 0])
        still_open[group[last_labels.astype(np.int64) - 1 + m]] = True
        done = ~still_open
        comps.finalize(g_size[done], g_first[done], g_box[done])
        new_index = np.full(ng, -1, np.int64)
        new_index[still_open] = np.arange(int(still_open.sum()))
        open_map = np.where(last_plane > 0, new_index[group[np.maximum(last_plane.astype(np.int64), 1) - 1 + m]], -1)
        open_size, open_first, open_box = g_size[still_open], g_first[still_open], g_box[still_open]
    comps.finalize(open_size, open_first, open_box)
    return comps


def roi_connected_components(
    volume: Any,
    threshold: float,
    padding: Sequence[int],
    *,
    roi_top_z_include_margin: int,
    min_component_pct: float,
    z_extra_volumes: Sequence[Any] | None,
    planes: int,
) -> tuple[int, int, int, int, int, int]:
    """``detect_roi_connected_components(volume, threshold, padding, ...)`` with a given threshold."""
    from bfs2.segmentation.roi_detection import (
        _extend_z_bounds_for_dim_slices,
        _flat_threshold_z_bounds,
        check_roi_time_budget,
    )

    check_roi_time_budget("the CPU 3D connected components")

    t0 = time.perf_counter()
    comps = connected_components(volume, threshold, planes)
    if comps.count == 0:
        raise ROINotReproduced(
            "ROI: no voxel above the threshold (the in-RAM path then retries at the 75th percentile, "
            "which the out-of-core path does not reproduce)"
        )
    largest = comps.best[0] if comps.best else 0
    min_valid_size = max(largest * (min_component_pct / 100.0), 1000)
    valid = [c for c in comps.kept if c[0] >= min_valid_size]
    if valid:
        boxes = np.array([c[2] for c in valid], np.int64)
    else:
        assert comps.best is not None
        boxes = np.array([comps.best[2]], np.int64)
        logger.warning(
            f"out-of-core ROI: no component above {min_valid_size:.0f} voxels; using the largest ({largest:,})"
        )
    rz0, rz1 = int(boxes[:, 0].min()), int(boxes[:, 1].max())
    ry0, ry1 = int(boxes[:, 2].min()), int(boxes[:, 3].max())
    rx0, rx1 = int(boxes[:, 4].min()), int(boxes[:, 5].max())
    logger.info(
        f"out-of-core CPU ROI: {comps.count} 3D components, largest {largest:,}, keeping {len(valid)} "
        f"(>= {min_valid_size:.0f}); raw bounds Z[{rz0}:{rz1}] Y[{ry0}:{ry1}] X[{rx0}:{rx1}] "
        f"({time.perf_counter() - t0:.1f}s)"
    )
    if z_extra_volumes:
        xy_pixels = max((ry1 - ry0) * (rx1 - rx0), 1)
        nz_per_slice = _per_slice_counts(volume, threshold, (ry0, ry1, rx0, rx1), planes).astype(float)
        for z_vol in z_extra_volumes:
            z_thr, _ = robust_threshold(sample_multiset(z_vol), cpu=True, roi_percentile_value=95.0)
            if z_thr is not None:
                extra = _per_slice_counts(z_vol, z_thr, (ry0, ry1, rx0, rx1), planes).astype(float)
                nz_per_slice = np.maximum(nz_per_slice, extra)
        bounds = _flat_threshold_z_bounds(nz_per_slice / xy_pixels, label="CPU ROI")
        if bounds is not None:
            rz0, rz1 = bounds
    rz0, rz1 = _extend_z_bounds_for_dim_slices(volume, rz0, rz1, ry0, ry1, rx0, rx1)
    Z, Y, X = (int(n) for n in volume.shape)
    z_min, z_max = max(0, rz0 - padding[0]), min(Z, rz1 + padding[0])
    y_min, y_max = max(0, ry0 - padding[1]), min(Y, ry1 + padding[1])
    x_min, x_max = max(0, rx0 - padding[2]), min(X, rx1 + padding[2])
    if roi_top_z_include_margin > 0 and (Z - z_max) <= roi_top_z_include_margin:
        z_max = Z
    return z_min, z_max, y_min, y_max, x_min, x_max


# --------------------------------------------------------------------------------------------------
# detect_roi_smart's GPU path
# --------------------------------------------------------------------------------------------------


def detect_roi(
    volume: Any,
    *,
    padding: Sequence[int],
    method: str,
    roi_percentile_value: float,
    roi_top_z_include_margin: int,
    z_extra_volumes: Sequence[Any] | None = None,
    budget: int = 1 << 30,
    min_component_pct: float = 0.5,
    extend_dim_edges: bool = True,
) -> tuple[tuple[int, int, int, int, int, int], np.ndarray | None]:
    """``detect_roi_smart(volume, method=..., padding=..., gpu_roi_detection=True, return_mask=True, ...)``.

    The box from :func:`_detect_roi_unextended`, grown through dim tissue at the specimen's edges
    exactly as ``detect_roi_smart`` grows its own (unless ``extend_dim_edges`` is False), so the two
    paths keep returning the same ROI.
    """
    from bfs2.segmentation.roi_detection import _extend_bounds_for_dim_edges

    roi, mask2d = _detect_roi_unextended(
        volume,
        padding=padding,
        method=method,
        roi_percentile_value=roi_percentile_value,
        roi_top_z_include_margin=roi_top_z_include_margin,
        z_extra_volumes=z_extra_volumes,
        budget=budget,
        min_component_pct=min_component_pct,
    )
    return (_extend_bounds_for_dim_edges(volume, *roi) if extend_dim_edges else roi), mask2d


def _detect_roi_unextended(
    volume: Any,
    *,
    padding: Sequence[int],
    method: str,
    roi_percentile_value: float,
    roi_top_z_include_margin: int,
    z_extra_volumes: Sequence[Any] | None = None,
    budget: int = 1 << 30,
    min_component_pct: float = 0.5,
) -> tuple[tuple[int, int, int, int, int, int], np.ndarray | None]:
    """The GPU path's box before :func:`detect_roi` grows it through dim edges.

    ``volume`` and ``z_extra_volumes`` are (Z, Y, X) arrays read a slab of planes at a time (memory maps);
    ``budget`` bounds the slab buffers.

    This is the GPU path's ROI at every size. The in-RAM ``detect_roi_gpu`` uploads the whole downsampled
    volume (about 3 B per voxel with its foreground mask) and falls back to the CPU detection on ANY exception,
    a CuPy out-of-memory included -- so on a volume whose upload does not fit the device, the unswitched code
    would take another ROI. Equality with it holds wherever that upload fits; this function never uploads more
    than a slab.
    """
    from bfs2.segmentation.roi_detection import (
        _extend_z_bounds_for_dim_slices,
        _flat_threshold_z_bounds,
        check_roi_time_budget,
    )

    if method != "robust":
        raise ROINotReproduced(f"seg_memfix ooc reproduces the robust ROI threshold only (got {method!r})")
    t0 = time.perf_counter()
    Z, Y, X = (int(n) for n in volume.shape)
    planes = _planes_per_slab(volume, budget, 12)  # slab copy, bool, int32 labels, int64 plane maps
    thr, how = robust_threshold(sample_multiset(volume), cpu=False, roi_percentile_value=roi_percentile_value)
    assert thr is not None
    logger.info(f"out-of-core ROI using robust threshold: {thr:.1f} (via {how})")
    check_roi_time_budget("the foreground z-projection")

    def cpu_branch(mask2d: np.ndarray | None) -> tuple[tuple[int, int, int, int, int, int], np.ndarray | None]:
        roi = roi_connected_components(
            volume,
            thr,
            padding,
            roi_top_z_include_margin=roi_top_z_include_margin,
            min_component_pct=min_component_pct,
            z_extra_volumes=z_extra_volumes,
            planes=planes,
        )
        return roi, mask2d

    z_count = np.zeros((Y, X), np.int64)
    fg_total = 0
    for _z, slab in _slabs(volume, planes):
        fg = slab > thr
        z_count += fg.sum(axis=0)
        fg_total += int(fg.sum())
        del fg
    if fg_total / float(Z * Y * X) < 0.0001:
        logger.warning(
            f"out-of-core ROI found very little foreground (fg_fraction={fg_total / (Z * Y * X) * 100:.4f}%)"
        )
    if fg_total == 0:
        return cpu_branch(None)

    xp, nd, to_host = _xp2d()
    min_z_slices = max(3, int(Z * 0.05))
    zmax = xp.asarray(z_count >= min_z_slices)
    del z_count
    try:
        zmax = nd.binary_opening(zmax, iterations=1)
    except Exception:  # noqa: BLE001 - as detect_roi_gpu
        pass
    lbl2, n2 = nd.label(zmax)
    if n2 == 0:
        return cpu_branch(None)
    sizes2_cpu = to_host(xp.bincount(lbl2.ravel().astype(xp.int64))[1:])
    sorted_sizes = sorted(enumerate(sizes2_cpu), key=lambda x: x[1], reverse=True)
    largest_size = sorted_sizes[0][1]
    min_valid_size = max(largest_size * (min_component_pct / 100.0), 1000)
    valid_labels = [idx + 1 for idx, size in sorted_sizes if size >= min_valid_size] or [sorted_sizes[0][0] + 1]
    mask2 = xp.isin(lbl2, xp.asarray(valid_labels))
    mask2d = to_host(mask2)
    del lbl2, mask2, zmax
    ys = np.flatnonzero(mask2d.any(axis=1))
    xs = np.flatnonzero(mask2d.any(axis=0))
    y0, y1, x0, x1 = int(ys[0]), int(ys[-1]) + 1, int(xs[0]), int(xs[-1]) + 1
    logger.info(f"out-of-core ROI: {n2} 2D components, {len(valid_labels)} kept; XY box Y[{y0}:{y1}] X[{x0}:{x1}]")

    check_roi_time_budget("the per-slice foreground counts")
    nz_per_slice = _per_slice_counts(volume, thr, (y0, y1, x0, x1), planes)
    for z_vol in z_extra_volumes or ():
        z_thr, z_how = robust_threshold(sample_multiset(z_vol), cpu=False)
        logger.info(f"out-of-core ROI: extra z-channel threshold {z_thr:.1f} (via {z_how})")
        nz_per_slice = np.maximum(nz_per_slice, _per_slice_counts(z_vol, z_thr, (y0, y1, x0, x1), planes))
    nz_fracs = nz_per_slice.astype(float) / ((y1 - y0) * (x1 - x0))
    bounds = _flat_threshold_z_bounds(nz_fracs, label="GPU ROI")
    if bounds is None:
        return cpu_branch(mask2d)
    z0, z1 = bounds
    z0, z1 = _extend_z_bounds_for_dim_slices(volume, z0, z1, y0, y1, x0, x1)
    z0 = max(0, z0 - padding[0])
    detected_z_frac = (z1 - z0) / Z
    if roi_top_z_include_margin > 0 and (Z - z1) <= roi_top_z_include_margin and detected_z_frac > 0.7:
        z1 = Z
    z1 = min(Z, z1 + padding[0])
    y0, y1 = max(0, y0 - padding[1]), min(Y, y1 + padding[1])
    x0, x1 = max(0, x0 - padding[2]), min(X, x1 + padding[2])
    cov = ((z1 - z0) * (y1 - y0) * (x1 - x0)) / (Z * Y * X)
    logger.info(
        f"out-of-core GPU-path ROI {(z0, z1, y0, y1, x0, x1)} covers {cov:.1%} ({time.perf_counter() - t0:.1f}s)"
    )
    if 0.85 < cov <= 0.95:
        logger.info("out-of-core ROI: coverage in (85%, 95%]: CPU 3D connected components, as the in-RAM path")
        return cpu_branch(mask2d)
    return (z0, z1, y0, y1, x0, x1), mask2d
