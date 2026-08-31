"""
Volumetric (3D) per-object evaluation for fine-tuned Cellpose models.

The fine-tuned model is ultimately used at inference with ``do_3D=True``, so the most
representative accuracy metric runs the model on held-out *whole* 3D volumes and matches
predicted objects to ground-truth objects in 3D. Beyond an aggregate score, this records
per-object outcomes (matched + best IoU) and joins each ground-truth object to two
covariates the user cares about — its **z-centroid** (depth, bottom→top) and **CNR**
(contrast-to-noise) — so detection accuracy can be plotted as a function of depth and
contrast.

The matching / binning / CNR functions here are pure (numpy/pandas) and unit-testable;
running the model (``model.eval(..., do_3D=True)``) lives in ``trainer.finetune``.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from bfs2.utils.logging_setup import get_logger

if TYPE_CHECKING:
    from bfs2.training.class_filter import ObjectClassLut

logger = get_logger(__name__)


def match_objects_3d(gt: np.ndarray, pred: np.ndarray, iou_threshold: float = 0.5) -> pd.DataFrame:
    """Match ground-truth objects to predictions by 3D IoU.

    Returns one row per ground-truth label with ``gt_label``, ``best_pred_label``,
    ``best_iou`` and ``matched`` (``best_iou >= iou_threshold``).
    """
    gt = np.asarray(gt)
    pred = np.asarray(pred)
    gt_flat = gt.ravel()
    pred_flat = pred.ravel()
    empty = pd.DataFrame(columns=["gt_label", "best_pred_label", "best_iou", "matched"])
    if gt_flat.size == 0 or pred_flat.size == 0:
        return empty
    # bincount needs non-negative integers; a float or signed mask would either
    # raise here or silently truncate labels.
    if not np.issubdtype(gt_flat.dtype, np.integer):
        gt_flat = gt_flat.astype(np.int64)
    if not np.issubdtype(pred_flat.dtype, np.integer):
        pred_flat = pred_flat.astype(np.int64)
    if gt_flat.min() < 0 or pred_flat.min() < 0:
        raise ValueError("label masks must be non-negative; found a negative label")

    n_gt = int(gt_flat.max())
    if n_gt == 0:
        return empty
    n_pred = int(pred_flat.max())

    # Areas by accumulation over the whole volume; index 0 is background.
    gt_area = np.bincount(gt_flat.ravel(), minlength=n_gt + 1).astype(np.int64)
    pred_area = np.bincount(pred_flat.ravel(), minlength=n_pred + 1).astype(np.int64)
    gt_labels = np.flatnonzero(gt_area)
    gt_labels = gt_labels[gt_labels != 0]
    if gt_labels.size == 0:
        return empty

    # Overlaps for foreground GT voxels, keyed as gt*(n_pred+1)+pred. bincount
    # rather than unique: the key space is (n_gt+1)*(n_pred+1) -- a few hundred
    # thousand for a typical stack -- while unique SORTS one key per foreground
    # voxel, which was 20 s of a 38 s per-object evaluation on a 483 M-voxel
    # volume. Falls back to unique if the label counts make the table too large
    # to hold, which is the only case sorting wins.
    stride = n_pred + 1
    fg = gt_flat != 0
    keys = gt_flat[fg].astype(np.int64) * stride + pred_flat[fg].astype(np.int64)
    # Budget the temporary in BYTES. bincount returns intp (8 bytes here), so a
    # 200 M-entry allowance was really 1.6 GB -- fine on a workstation, not on a
    # small runner, and invisible in the number itself. 256 MB keeps the table
    # comfortably bounded and still covers a stack with thousands of objects in
    # each mask.
    table_size = (n_gt + 1) * stride
    max_table_bytes = 256 * 1024 * 1024
    if table_size * np.dtype(np.intp).itemsize <= max_table_bytes:
        counts_flat = np.bincount(keys, minlength=table_size)
        nz = np.flatnonzero(counts_flat)
        inter = counts_flat[nz]
    else:  # pragma: no cover - only for pathological label counts
        # Indexed rather than `nz, inter = np.unique(...)`. mypy 2.1.0 crashes on that
        # form here (INTERNAL ERROR in check_multi_assignment_from_tuple: it reinfers
        # the overloaded np.unique rvalue and asserts the result is a TupleType, which
        # it is not once `nz`/`inter` already have types from the if-branch above).
        # Behaviour is identical -- np.unique(..., return_counts=True) returns a
        # 2-tuple either way. Annotating the names does NOT avoid the crash; only
        # splitting the unpack does.
        uniq_keys_counts = np.unique(keys, return_counts=True)
        nz = uniq_keys_counts[0]
        inter = uniq_keys_counts[1]
    overlap_g = (nz // stride).astype(np.int64)
    overlap_p = (nz % stride).astype(np.int64)

    # Drop background overlaps, then take the best IoU per GT label by sorting
    # candidates and reducing -- no Python loop over objects.
    keep = overlap_p != 0
    overlap_g, overlap_p, inter = overlap_g[keep], overlap_p[keep], inter[keep]
    best_pred = np.zeros(n_gt + 1, dtype=np.int64)
    best_iou = np.zeros(n_gt + 1, dtype=np.float64)
    if overlap_g.size:
        union = gt_area[overlap_g] + pred_area[overlap_p] - inter
        iou = np.where(union > 0, inter / np.maximum(union, 1), 0.0)
        order = np.argsort(iou, kind="stable")
        g_sorted, p_sorted, iou_sorted = overlap_g[order], overlap_p[order], iou[order]
        # Ascending IoU, so the LAST write per label is its maximum.
        best_iou[g_sorted] = iou_sorted
        best_pred[g_sorted] = p_sorted

    return pd.DataFrame(
        {
            "gt_label": gt_labels.astype(int),
            "best_pred_label": best_pred[gt_labels].astype(int),
            "best_iou": best_iou[gt_labels].astype(float),
            "matched": best_iou[gt_labels] >= iou_threshold,
        }
    )


def object_z_centroids(gt: np.ndarray) -> dict[int, float]:
    """Compute the mean z index (depth) of each ground-truth object."""
    gt = np.asarray(gt)
    nz = gt.shape[0]
    n_lab = int(gt.max())
    if n_lab == 0:
        return {}
    # Accumulate plane by plane. Materialising a per-voxel z index cost a
    # float64 copy of the whole volume (3.8 GB on a 483 M-voxel stack) to carry
    # one number per plane.
    counts = np.zeros(n_lab + 1, dtype=np.float64)
    z_sum = np.zeros(n_lab + 1, dtype=np.float64)
    for z in range(nz):
        c = np.bincount(gt[z].ravel(), minlength=n_lab + 1).astype(np.float64)
        counts += c
        z_sum += c * z
    return {int(label): float(z_sum[label] / counts[label]) for label in range(1, n_lab + 1) if counts[label] > 0}


def plane_background_stats(intensity, gt, xp=None):
    """Per-z-plane background count, sum and sum-of-squares, outside every mask.

    One pass, plane by plane: the whole-volume masked temporaries this replaces
    were ~4 GB on a 483 M-voxel stack, while a plane is 2 M and stays in cache.
    """
    if xp is None:
        from bfs2.utils.xp import get_array_module_from_array

        xp = get_array_module_from_array(intensity)
    nz = intensity.shape[0]
    n = xp.zeros(nz, dtype=xp.float64)
    s = xp.zeros(nz, dtype=xp.float64)
    sq = xp.zeros(nz, dtype=xp.float64)
    for z in range(nz):
        bg = intensity[z][gt[z] == 0].astype(xp.float64)
        if bg.size:
            n[z] = bg.size
            s[z] = bg.sum()
            sq[z] = (bg * bg).sum()
    return n, s, sq


def object_z_extent(gt, n_labels: int, xp=None):
    """First and last z plane each label appears on.

    From a per-plane bincount rather than a min/max reduction over voxels:
    ``np.minimum.at`` over 100 M elements takes tens of seconds, while 200
    bincounts over one plane each take under a second.
    """
    if xp is None:
        from bfs2.utils.xp import get_array_module_from_array

        xp = get_array_module_from_array(gt)
    nz = gt.shape[0]
    present = xp.zeros((n_labels + 1, nz), dtype=bool)
    for z in range(nz):
        counts = xp.bincount(gt[z].ravel(), minlength=n_labels + 1)
        present[:, z] = counts > 0
    any_z = present.any(axis=1)
    z_min = present.argmax(axis=1)
    z_max = nz - 1 - present[:, ::-1].argmax(axis=1)
    return z_min, z_max, any_z


def local_object_cnr(intensity, gt, min_bg_voxels: int = 20000, span_object: bool = True, xp=None):
    """Per-object CNR against the background of the planes the object occupies.

    A whole-volume background is depth-biased in a thick specimen. Out-of-focus
    and scattered light reaching the detector comes from fluorescence beyond the
    focal plane, so the diffuse haze is largest where the most tissue lies beyond
    it -- measured here, background SD falls from 17.4 near the coverslip, with
    the whole spheroid above it, to 4.7 at 95 um. A single global background
    therefore overstates contrast at one end of the stack and understates it at
    the other: global CNR varies fivefold across depth on these data where the
    local measure varies by a quarter.

    The background is taken from voxels in no mask, on the planes the object
    itself spans (``span_object``) or on its centroid plane. The window widens
    symmetrically until it holds ``min_bg_voxels``, so a plane too sparse to
    estimate a standard deviation borrows from its neighbours rather than
    returning a noisy one.
    """
    if xp is None:
        from bfs2.utils.xp import get_array_module_from_array

        xp = get_array_module_from_array(intensity)
    intensity = xp.asarray(intensity)
    gt = xp.asarray(gt)
    nz = gt.shape[0]
    n_labels = int(gt.max())
    if n_labels == 0:
        return {}

    n, s, sq = plane_background_stats(intensity, gt, xp=xp)
    # Cumulative sums make any z window an O(1) lookup, so widening the window
    # per object costs nothing.
    cn = xp.concatenate([xp.zeros(1), xp.cumsum(n)])
    cs = xp.concatenate([xp.zeros(1), xp.cumsum(s)])
    cq = xp.concatenate([xp.zeros(1), xp.cumsum(sq)])

    z_min, z_max, any_z = object_z_extent(gt, n_labels, xp=xp)
    flat = gt.ravel()
    sel = xp.flatnonzero(flat)
    lab = flat[sel]
    vals = intensity.ravel()[sel].astype(xp.float64)
    counts = xp.bincount(lab, minlength=n_labels + 1)
    sums = xp.bincount(lab, weights=vals, minlength=n_labels + 1)

    out: dict[int, float] = {}
    for label in range(1, n_labels + 1):
        if not any_z[label] or counts[label] == 0:
            continue
        lo = int(z_min[label]) if span_object else int((z_min[label] + z_max[label]) // 2)
        hi = int(z_max[label]) + 1 if span_object else lo + 1
        while (cn[hi] - cn[lo]) < min_bg_voxels and (lo > 0 or hi < nz):
            lo = max(0, lo - 1)
            hi = min(nz, hi + 1)
        n_bg = float(cn[hi] - cn[lo])
        if n_bg <= 1:
            continue
        mean_bg = float(cs[hi] - cs[lo]) / n_bg
        var_bg = max(float(cq[hi] - cq[lo]) / n_bg - mean_bg * mean_bg, 0.0)
        sd_bg = var_bg**0.5
        obj_mean = float(sums[label]) / float(counts[label])
        out[label] = (obj_mean - mean_bg) / (sd_bg if sd_bg > 0 else 1.0)
    return out


def compute_object_cnr(intensity: np.ndarray, gt: np.ndarray) -> dict[int, float]:
    """Per-object contrast-to-noise ratio vs the background-noise floor.

    ``CNR = (object_mean - background_median) / background_std``, where background is all
    voxels not assigned to any object. Mirrors the fixed-noise-floor CNR concept in
    ``bfs2/preprocessing/z_attenuation.py``.
    """
    intensity = np.asarray(intensity)
    gt = np.asarray(gt)
    # No float64 cast anywhere on the whole volume: that allocated 3.8 GB on a
    # 483 M-voxel stack. numpy already accumulates integer input in float64 for
    # median and std, so the native dtype is both correct and cheaper.
    background = intensity.ravel()[gt.ravel() == 0]
    bg_median = float(np.median(background)) if background.size else 0.0
    bg_std = float(np.std(background)) if background.size else 0.0
    denom = bg_std if bg_std > 0 else 1.0

    # Sum over FOREGROUND voxels only. Weighting the whole volume cast every
    # voxel, four fifths of which are background contributing to bin 0 and then
    # discarded.
    flat = gt.ravel()
    sel = np.flatnonzero(flat)
    n_lab = int(flat.max()) if flat.size else 0
    counts = np.bincount(flat[sel], minlength=n_lab + 1)
    sums = np.bincount(flat[sel], weights=intensity.ravel()[sel].astype(np.float64), minlength=n_lab + 1)
    out: dict[int, float] = {}
    for label in range(1, len(counts)):
        if counts[label] > 0:
            obj_mean = sums[label] / counts[label]
            out[int(label)] = float((obj_mean - bg_median) / denom)
    return out


def compute_object_pearson(pred: np.ndarray, real: np.ndarray, gt: np.ndarray, *, margin: int = 4) -> dict[int, float]:
    """Per-object Pearson correlation of ``pred`` vs ``real`` fluorescence, keyed by GT label.

    For each object the correlation is taken over its bounding box expanded by ``margin`` voxels --
    i.e. the nucleus PLUS a shell of local background. That captures the object-vs-background
    contrast the model has to reproduce, so this per-object fidelity tracks the whole-volume Pearson
    (empirically ~global) and can be sliced by z-depth / CNR / phenotype. ``margin=0`` restricts to
    the object's own voxels (intra-object *texture* only -- much lower, since a nucleus is nearly
    uniform inside). NaN for regions with <2 voxels or zero variance in either image.
    """
    pred = np.asarray(pred, dtype=np.float64)
    real = np.asarray(real, dtype=np.float64)
    gt = np.asarray(gt)
    out: dict[int, float] = {}
    if pred.shape != gt.shape or real.shape != gt.shape or gt.size == 0:
        return out

    def _corr(p: np.ndarray, r: np.ndarray) -> float:
        if p.size < 2 or p.std() == 0 or r.std() == 0:
            return float("nan")
        return float(np.corrcoef(p, r)[0, 1])

    if margin <= 0:  # intra-object voxels only (texture); label-sort grouping is O(n log n)
        flat_p, flat_r, lab = pred.ravel(), real.ravel(), gt.ravel().astype(np.int64)
        order = np.argsort(lab, kind="stable")
        lab_s, p_s, r_s = lab[order], flat_p[order], flat_r[order]
        uniq, starts = np.unique(lab_s, return_index=True)
        bounds = list(starts) + [len(lab_s)]
        for i, label in enumerate(uniq):
            if label != 0:
                out[int(label)] = _corr(p_s[bounds[i] : bounds[i + 1]], r_s[bounds[i] : bounds[i + 1]])
        return out

    from scipy import ndimage as ndi

    for label, sl in enumerate(ndi.find_objects(gt.astype(np.intp)), start=1):
        if sl is None:
            continue
        exp = tuple(
            slice(max(0, s.start - margin), min(dim, s.stop + margin)) for s, dim in zip(sl, gt.shape, strict=False)
        )
        out[int(label)] = _corr(pred[exp].ravel(), real[exp].ravel())
    return out


def per_object_eval(
    gt: np.ndarray,
    pred: np.ndarray,
    intensity: np.ndarray | None = None,
    *,
    iou_threshold: float = 0.5,
    z_centroids: dict[int, float] | None = None,
    cnr: dict[int, float] | None = None,
    reference_intensity: np.ndarray | None = None,
    pred_intensity: np.ndarray | None = None,
    class_lut: ObjectClassLut | Mapping[tuple[str, int], str] | None = None,
    skip_classes: set[str] | None = None,
    volume: str = "",
    voxel_z_um: float = 0.0,
) -> pd.DataFrame:
    """Build the per-object eval table joining matches to z-centroid and CNR.

    ``z_centroids``/``cnr`` may be supplied (e.g. from ``features.csv``); otherwise they
    are computed from the GT mask (and ``intensity`` for CNR). When ``voxel_z_um`` > 0 a
    physical ``z_centroid_um`` column is added so depth accuracy can be compared across
    acquisitions with different z sampling.

    ``cnr`` is the CNR of the *evaluated* image. ``intrinsic_cnr`` is the CNR on a common
    reference image (``reference_intensity``, e.g. the raw acquisition) when given — so the
    same nucleus has the same CNR across conditions and accuracy-vs-CNR is comparable raw vs
    preprocessed. With no reference, ``intrinsic_cnr`` equals ``cnr`` (the evaluated image is
    its own intrinsic reference, as in a raw-only eval).
    """
    df = match_objects_3d(gt, pred, iou_threshold=iou_threshold)
    if df.empty:
        return df.assign(
            volume=volume, z_centroid=[], z_centroid_um=[], cnr=[], intrinsic_cnr=[], local_cnr=[], gt_class=[]
        )

    zc = z_centroids if z_centroids is not None else object_z_centroids(gt)
    df["z_centroid"] = df["gt_label"].map(lambda label: zc.get(int(label), float("nan")))
    df["z_centroid_um"] = df["z_centroid"] * float(voxel_z_um) if voxel_z_um and voxel_z_um > 0 else float("nan")

    if cnr is not None:
        df["cnr"] = df["gt_label"].map(lambda label: cnr.get(int(label), float("nan")))
    elif intensity is not None:
        cnr_map = compute_object_cnr(intensity, gt)
        df["cnr"] = df["gt_label"].map(lambda label: cnr_map.get(int(label), float("nan")))
    else:
        df["cnr"] = float("nan")

    # Intrinsic CNR: measured on a common reference image (e.g. raw) so it is identical for a
    # given nucleus across conditions; falls back to the evaluated-image CNR when no reference.
    ref = np.asarray(reference_intensity) if reference_intensity is not None else None
    if ref is not None and ref.shape == np.asarray(gt).shape:
        ref_map = compute_object_cnr(ref, gt)
        df["intrinsic_cnr"] = df["gt_label"].map(lambda label: ref_map.get(int(label), float("nan")))
    else:
        df["intrinsic_cnr"] = df["cnr"]

    # LOCAL CNR: background from the planes each object occupies, not the whole
    # volume. Out-of-focus and scattered light comes from fluorescence beyond the
    # focal plane, so the haze is largest where the most tissue lies beyond it --
    # measured, background SD falls from 17.4 near the coverslip to 4.7 at 95 um.
    # A single global background therefore mis-ranks difficulty by depth: global
    # CNR swings fivefold across a stack where the local measure varies by a
    # quarter. Computed on the same reference image as intrinsic_cnr so it stays
    # comparable across conditions.
    local_source = ref if ref is not None and ref.shape == np.asarray(gt).shape else intensity
    if local_source is not None:
        local_map = local_object_cnr(local_source, gt)
        df["local_cnr"] = df["gt_label"].map(lambda label: local_map.get(int(label), float("nan")))
    else:
        df["local_cnr"] = float("nan")

    # Per-object FL-prediction fidelity: Pearson(predicted FL, real FL) over each object's voxels
    # (``intensity`` is the real/target FL; ``pred_intensity`` the synthesized FL), so fidelity can
    # be sliced by z / CNR / class (plot_pearson_vs_by_class). Absent when no prediction is supplied.
    if intensity is not None and pred_intensity is not None:
        gt_arr = np.asarray(gt)
        pred_arr = np.asarray(pred_intensity)
        if pred_arr.shape == gt_arr.shape and np.asarray(intensity).shape == gt_arr.shape:
            pear = compute_object_pearson(pred_arr, np.asarray(intensity), gt_arr)
            df["pearson"] = df["gt_label"].map(lambda label: pear.get(int(label), float("nan")))

    df.insert(0, "volume", volume)
    # Tag each object with its phenotype class and optionally drop skipped classes (e.g.
    # apoptotic) so they are excluded from accuracy / IoU / CNR aggregation.
    if class_lut is not None:
        from bfs2.training.class_filter import apply_object_classes

        df = apply_object_classes(df, class_lut, skip_classes=skip_classes)
    return df


def accuracy_by_bins(
    df: pd.DataFrame,
    column: str,
    n_bins: int = 10,
    x_min: float | None = None,
    min_n: int = 0,
    bin_width: float | None = None,
) -> pd.DataFrame:
    """Aggregate detection accuracy and mean IoU over equal-width bins of ``column``.

    Returns one row per non-empty bin with ``bin_center``, ``n``, ``accuracy``
    (fraction matched) and ``mean_iou``. ``x_min`` drops objects below that value before
    binning (e.g. CNR < 0.1) so the informative range is not compressed. ``min_n`` drops bins
    with fewer than that many objects, so a sparse tail (e.g. the few brightest nuclei) does
    not show noisy, unreliable accuracy.
    """
    valid = df[df[column].notna()]
    if x_min is not None:
        valid = valid[valid[column] >= x_min]
    if valid.empty:
        return pd.DataFrame(columns=["bin_center", "n", "accuracy", "mean_iou"])
    values = valid[column].to_numpy(dtype=float)
    lo, hi = float(values.min()), float(values.max())
    if hi <= lo:
        if len(valid) < min_n:
            return pd.DataFrame(columns=["bin_center", "n", "accuracy", "mean_iou"])
        return pd.DataFrame(
            [
                {
                    "bin_center": lo,
                    "n": len(valid),
                    "accuracy": float(valid["matched"].mean()),
                    "mean_iou": float(valid["best_iou"].mean()),
                }
            ]
        )
    if bin_width and bin_width > 0:
        # Fixed-width bins: 10 bins spread over the whole CNR range made each one
        # several CNR units wide, which smears the steep low-CNR rise where the
        # interesting behaviour is. A width in CNR units keeps resolution there.
        # Anchor the grid at an absolute multiple of bin_width, NOT at this
        # frame's own minimum: anchoring at lo gave every condition and arm its
        # own bin centres, so overlaid curves were compared at slightly
        # different CNR values on a shared axis.
        start = np.floor(lo / bin_width) * bin_width
        n_bins = max(1, int(np.ceil((hi - start) / bin_width)))
        edges = start + np.arange(n_bins + 1) * bin_width
    else:
        edges = np.linspace(lo, hi, n_bins + 1)
    idx = np.clip(np.digitize(values, edges) - 1, 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        sel = idx == b
        if sel.sum() < max(1, min_n):
            continue
        sub = valid.iloc[sel]
        rows.append(
            {
                "bin_center": float((edges[b] + edges[b + 1]) / 2),
                "n": int(sel.sum()),
                "accuracy": float(sub["matched"].mean()),
                "mean_iou": float(sub["best_iou"].mean()),
            }
        )
    return pd.DataFrame(rows)


def encode_per_object_value(gt_mask: np.ndarray, per_object_df: pd.DataFrame, column: str) -> np.ndarray:
    """Paint each GT object's voxels with its per-object ``column`` value (e.g. best_iou, cnr).

    Returns a float32 volume the same shape as ``gt_mask`` where every ground-truth
    nucleus' voxels hold that object's value and the background is NaN (so napari can
    overlay per-object IoU/CNR on the source image). Uses a label->value LUT for speed.
    """
    gt = np.asarray(gt_mask)
    max_label = int(gt.max()) if gt.size else 0
    lut = np.full(max_label + 1, np.nan, dtype=np.float32)
    if not per_object_df.empty and "gt_label" in per_object_df.columns and column in per_object_df.columns:
        for label, val in zip(per_object_df["gt_label"], per_object_df[column], strict=False):
            ilabel = int(label)
            if 0 <= ilabel <= max_label and val == val:  # skip NaN
                lut[ilabel] = np.float32(val)
    return lut[gt.astype(np.int64)]


def write_volumetric_object_eval_csv(df: pd.DataFrame, path: Path) -> Path:
    """Write the per-object volumetric eval record CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    logger.info("Wrote volumetric per-object eval (%d objects) to %s", len(df), path)
    return path


def drop_small_objects(pred, min_size: int, xp=None):
    """Remove predicted objects below ``min_size`` voxels.

    Surviving objects keep their original label values -- nothing is relabelled,
    so a filtered mask still lines up with the per-object records.

    Ground truth in BFS is produced by the segmentation stage, which applies
    ``seg_cell_min_size``. Scoring RAW cellpose output against that filtered GT
    counts every sub-threshold speck as a false positive: on one 305x994x916
    stack, 196 of 492 predicted objects matched nothing and their median volume
    was 663 voxels against a GT minimum of 16,136. AP@0.5 read 0.556 unfiltered
    and 0.721 with the pipeline's own 2000-voxel gate -- the difference is an
    evaluation artefact, not segmentation quality.

    ``min_size <= 0`` returns the input untouched.
    """
    if min_size <= 0:
        return pred
    if xp is None:
        from bfs2.utils.xp import get_array_module_from_array

        xp = get_array_module_from_array(pred)

    labels, counts = xp.unique(pred[pred > 0], return_counts=True)
    too_small = labels[counts < min_size]
    if too_small.size == 0:
        return pred
    out = pred.copy()
    out[xp.isin(out, too_small)] = 0
    return out


def plot_accuracy_vs(
    df: pd.DataFrame,
    column: str,
    path: Path,
    *,
    n_bins: int = 10,
    xlabel: str | None = None,
    x_min: float | None = None,
    min_n: int = 0,
    bin_width: float | None = None,
) -> Path | None:
    """Plot detection accuracy and mean IoU vs binned ``column``. None on failure.

    Also writes the binned datapoints alongside the PNG as ``<path>.csv`` so accuracy
    curves from different runs / base-model weights can be compared quantitatively. ``min_n``
    drops bins below that object count (suppresses a noisy sparse tail).
    """
    binned = accuracy_by_bins(df, column, n_bins=n_bins, x_min=x_min, min_n=min_n, bin_width=bin_width)
    if binned.empty:
        return None
    csv_path = path.with_suffix(".csv")
    binned.to_csv(csv_path, index=False)
    logger.info("Wrote accuracy-vs-%s datapoints to %s", column, csv_path)
    try:  # pragma: no cover - plotting is environment-dependent
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 4))
        # n per bin as faint background bars on a second axis, matching
        # plot_accuracy_vs_by_class. Without it a bin of 30 objects looks as
        # authoritative as one of 1200, and the sparse tail bins are exactly
        # where these curves bend most.
        xs = binned["bin_center"]
        ax2 = ax.twinx()
        width = (float(xs.max() - xs.min()) / max(1, len(xs)) * 0.85) if len(xs) > 1 else 1.0
        ax2.bar(xs, binned["n"], width=width or 1.0, color="0.85", zorder=0)
        ax2.set_ylabel("n (objects per bin)", fontsize=9, color="0.55")
        ax2.tick_params(labelsize=8, colors="0.55")
        ax2.set_zorder(0)
        ax.set_zorder(1)
        ax.patch.set_visible(False)
        ax.plot(xs, binned["accuracy"], "o-", label="accuracy (matched)")
        ax.plot(xs, binned["mean_iou"], "s--", label="mean IoU")
        ax.set_xlabel(xlabel or column)
        ax.set_ylabel("score")
        ax.set_ylim(0, 1)
        ax.set_title(f"Volumetric accuracy vs {xlabel or column}\n(gray bars = number of objects per bin)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(path, dpi=120)
        plt.close(fig)
        return path
    except Exception as e:  # pragma: no cover
        logger.warning("Could not render accuracy-vs-%s plot: %s", column, e)
        return None


def binned_metrics(
    df: pd.DataFrame,
    column: str,
    value_cols: list[str],
    *,
    n_bins: int = 10,
    x_min: float | None = None,
    min_n: int = 0,
    bin_width: float | None = None,
) -> pd.DataFrame:
    """Mean of each ``value_cols`` over equal-width bins of ``column``, with per-bin ``n``.

    Generalizes :func:`accuracy_by_bins` (which is ``value_cols=['matched','best_iou']`` renamed)
    to any per-object metric (e.g. per-object ``pearson``). Returns tidy rows with ``bin_center``,
    ``n`` and one column per entry in ``value_cols`` (the bin mean).
    """
    cols = ["bin_center", "n", *value_cols]
    valid = df[df[column].notna()]
    if x_min is not None:
        valid = valid[valid[column] >= x_min]
    valid = valid[valid[value_cols].notna().all(axis=1)] if value_cols else valid
    if valid.empty:
        return pd.DataFrame(columns=cols)
    values = valid[column].to_numpy(dtype=float)
    lo, hi = float(values.min()), float(values.max())
    if hi <= lo:
        if len(valid) < max(1, min_n):
            return pd.DataFrame(columns=cols)
        return pd.DataFrame([{"bin_center": lo, "n": len(valid), **{c: float(valid[c].mean()) for c in value_cols}}])
    if bin_width and bin_width > 0:
        # Fixed-width bins: 10 bins spread over the whole CNR range made each one
        # several CNR units wide, which smears the steep low-CNR rise where the
        # interesting behaviour is. A width in CNR units keeps resolution there.
        # Anchor the grid at an absolute multiple of bin_width, NOT at this
        # frame's own minimum: anchoring at lo gave every condition and arm its
        # own bin centres, so overlaid curves were compared at slightly
        # different CNR values on a shared axis.
        start = np.floor(lo / bin_width) * bin_width
        n_bins = max(1, int(np.ceil((hi - start) / bin_width)))
        edges = start + np.arange(n_bins + 1) * bin_width
    else:
        edges = np.linspace(lo, hi, n_bins + 1)
    idx = np.clip(np.digitize(values, edges) - 1, 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        sel = idx == b
        if sel.sum() < max(1, min_n):
            continue
        sub = valid.iloc[sel]
        rows.append(
            {
                "bin_center": float((edges[b] + edges[b + 1]) / 2),
                "n": int(sel.sum()),
                **{c: float(sub[c].mean()) for c in value_cols},
            }
        )
    return pd.DataFrame(rows)


def _render_by_class_grid(
    per_class: list[tuple[str, pd.DataFrame]],
    path: Path,
    value_specs: list[tuple[str, str, str]],
    *,
    column: str,
    xlabel: str,
    ylabel: str,
    ylim: tuple[float, float] | None,
    title: str,
    n_agg: str = "sum",
) -> Path | None:  # pragma: no cover - plotting is environment-dependent
    """One SUBPLOT per class (grid), each plotting ``value_specs`` vs ``bin_center`` with the per-bin
    ``n`` drawn as light background bars on a twin axis (so low-n / noisy points are obvious). Text
    is kept small so it does not obscure the panels. ``value_specs`` = list of (col, style, label).
    ``n_agg`` controls the count shown in each panel title: ``"sum"`` (objects partitioned across
    bins, e.g. accuracy vs depth) or ``"max"`` (same objects recur in every bin, e.g. recall vs IoU)."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.ticker import MultipleLocator

        k = len(per_class)
        ncols = min(3, k)
        nrows = (k + ncols - 1) // ncols
        fig, axes = plt.subplots(nrows, ncols, figsize=(6.0 * ncols, 4.4 * nrows), squeeze=False)
        flat = list(axes.flat)
        for i, (cls, binned) in enumerate(per_class):
            ax = flat[i]
            xs = binned["bin_center"].to_numpy(dtype=float)
            ax2 = ax.twinx()  # n as faint background bars
            width = (float(xs.max() - xs.min()) / max(1, len(xs)) * 0.85) if len(xs) > 1 else 1.0
            ax2.bar(xs, binned["n"], width=width or 1.0, color="0.85", zorder=0)
            ax2.set_ylabel("n (objects per bin)", fontsize=9, color="0.55")
            ax2.tick_params(labelsize=8, colors="0.55")
            for col, style, lbl in value_specs:
                if col in binned:
                    ax.plot(xs, binned[col], style, label=lbl, zorder=3, markersize=5, linewidth=1.6)
            if ylim is not None:
                ax.set_ylim(*ylim)
                ax.yaxis.set_major_locator(MultipleLocator(0.1))  # y ticks every 0.1
            ax.set_zorder(ax2.get_zorder() + 1)
            ax.patch.set_visible(False)  # let the n-bars show through
            n_shown = int(binned["n"].max() if n_agg == "max" else binned["n"].sum())
            ax.set_title(f"{cls} (n={n_shown})", fontsize=11)
            ax.set_xlabel(xlabel, fontsize=10)
            ax.set_ylabel(ylabel, fontsize=10)
            ax.grid(True, axis="y", alpha=0.25, zorder=1)
            ax.tick_params(labelsize=9)
            if i == 0:
                ax.legend(fontsize=9, loc="best")
        for j in range(k, nrows * ncols):
            flat[j].axis("off")
        fig.suptitle(title, fontsize=13, fontweight="bold")
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        fig.savefig(path, dpi=130)
        plt.close(fig)
        return path
    except Exception as e:
        logger.warning("Could not render per-class %s plot: %s", ylabel, e)
        return None


def _per_class_groups(df: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
    """(class, subframe) groups; a single ('all', df) group when there is no ``gt_class`` column."""
    if "gt_class" not in df.columns:
        return [("all", df)]
    work = df.copy()
    work["gt_class"] = work["gt_class"].replace("", "unlabeled").fillna("unlabeled")
    return [(str(c), work[work["gt_class"] == c]) for c in sorted(work["gt_class"].unique())]


def plot_accuracy_vs_by_class(
    df: pd.DataFrame,
    column: str,
    path: Path,
    *,
    n_bins: int = 10,
    xlabel: str | None = None,
    x_min: float | None = None,
    min_n: int = 5,
    min_class_n: int = 5,
) -> Path | None:
    """Detection accuracy + mean IoU vs binned ``column``, one SUBPLOT per ``gt_class`` (one panel
    when there is no class column). Each point's sample count ``n`` is shown as background bars so
    the interphase population is inspectable on its own axis rather than buried in an overlay.
    Classes with fewer than ``min_class_n`` objects are dropped (their whole panel is too noisy to
    read). Writes the binned per-class datapoints alongside the PNG as ``<path>.csv``. None on failure.
    """
    if df is None or df.empty:
        return None
    has_classes = "gt_class" in df.columns  # never drop the single 'all' panel for being small
    per_class = []
    for cls, grp in _per_class_groups(df):
        if has_classes and len(grp) < min_class_n:  # suppress tiny-n class panels (e.g. metaphase n=2)
            continue
        binned = accuracy_by_bins(grp, column, n_bins=n_bins, x_min=x_min, min_n=min_n)
        if not binned.empty:
            per_class.append((cls, binned))
    if not per_class:
        return None
    csv_path = path.with_suffix(".csv")
    pd.concat([b.assign(gt_class=c) for c, b in per_class], ignore_index=True).to_csv(
        csv_path, index=False, lineterminator="\n"
    )
    logger.info("Wrote per-class accuracy-vs-%s datapoints to %s", column, csv_path)
    return _render_by_class_grid(
        per_class,
        path,
        [("accuracy", "o-", "accuracy (fraction matched)"), ("mean_iou", "s--", "mean IoU")],
        column=column,
        xlabel=xlabel or column,
        ylabel="score (accuracy / mean IoU)",
        ylim=(0, 1),
        title=(
            f"Segmentation accuracy vs {xlabel or column} — fraction of gold-standard objects "
            f"recovered (match at IoU≥0.5) and their mean IoU, per phenotype class\n"
            f"(gray bars = number of objects per bin)"
        ),
    )


def plot_pearson_vs_by_class(
    df: pd.DataFrame,
    column: str,
    path: Path,
    *,
    n_bins: int = 10,
    xlabel: str | None = None,
    x_min: float | None = None,
    min_n: int = 5,
    min_class_n: int = 5,
) -> Path | None:
    """Per-object Pearson(pred FL, real FL) vs binned ``column``, one SUBPLOT per ``gt_class`` (one
    panel with no classes). Needs a per-object ``pearson`` column (see :func:`per_object_eval`).
    Per-bin ``n`` is drawn as background bars; classes with fewer than ``min_class_n`` objects with a
    valid pearson are dropped. Writes ``<path>.csv``. None when pearson is absent.
    """
    if df is None or df.empty or "pearson" not in df.columns or not df["pearson"].notna().any():
        return None
    has_classes = "gt_class" in df.columns  # never drop the single 'all' panel for being small
    per_class = []
    for cls, grp in _per_class_groups(df):
        if has_classes and int(grp["pearson"].notna().sum()) < min_class_n:  # suppress tiny-n class panels
            continue
        binned = binned_metrics(grp, column, ["pearson"], n_bins=n_bins, x_min=x_min, min_n=min_n)
        if not binned.empty:
            per_class.append((cls, binned))
    if not per_class:
        return None
    csv_path = path.with_suffix(".csv")
    pd.concat([b.assign(gt_class=c) for c, b in per_class], ignore_index=True).to_csv(
        csv_path, index=False, lineterminator="\n"
    )
    logger.info("Wrote per-class pearson-vs-%s datapoints to %s", column, csv_path)
    return _render_by_class_grid(
        per_class,
        path,
        [("pearson", "o-", "Pearson r (pred vs real FL)")],
        column=column,
        xlabel=xlabel or column,
        ylabel="Pearson r (predicted vs real FL)",
        ylim=(-0.1, 1.0),
        title=(
            f"Fluorescence-prediction fidelity vs {xlabel or column} — per-object Pearson r between "
            f"predicted and real FL intensity, per phenotype class\n"
            f"(gray bars = number of objects per bin)"
        ),
    )


def plot_recall_vs_iou_by_class(
    df: pd.DataFrame,
    path: Path,
    *,
    model: str | None = None,
    condition: str | None = None,
    min_class_n: int = 5,
) -> Path | None:
    """Detection recall as a function of the IoU match threshold, one SUBPLOT per ``gt_class`` (one
    panel with no classes). This is the per-class analog of the global AP-vs-IoU curve: predicted
    objects carry no class label, so per-class average precision is ill-defined, but per-class
    *recall* (fraction of that class's gold objects matched at each IoU cutoff) is well-defined.

    Expects the rows written by :func:`build_class_recall_vs_iou_rows`
    (columns ``gt_class``, ``iou_threshold``, ``recall``, ``n_objects``; optionally ``model`` /
    ``condition`` to select a single arm). Classes with fewer than ``min_class_n`` gold objects are
    dropped. Unlike the accuracy/Pearson plotters this writes no sidecar CSV -- the plotted
    datapoints already live in the caller's ``recall_vs_iou_by_class.csv``. None when nothing to plot.
    """
    if df is None or df.empty:
        return None
    work = df.copy()
    if model is not None and "model" in work.columns:
        work = work[work["model"] == model]
    if condition is not None and "condition" in work.columns:
        work = work[work["condition"] == condition]
    if work.empty:
        return None
    has_classes = "gt_class" in work.columns
    groups = (
        [(str(c), work[work["gt_class"] == c]) for c in sorted(work["gt_class"].astype(str).unique())]
        if has_classes
        else [("all", work)]
    )
    per_class = []
    for cls, grp in groups:
        binned = (
            grp.groupby("iou_threshold", as_index=False)
            .agg(recall=("recall", "mean"), n=("n_objects", "max"))
            .rename(columns={"iou_threshold": "bin_center"})
            .sort_values("bin_center")
        )
        if binned.empty:
            continue
        if has_classes and int(binned["n"].max()) < min_class_n:  # too few gold objects to read
            continue
        per_class.append((cls, binned))
    if not per_class:
        return None
    # No sidecar CSV here: the plotted datapoints already live in the caller's
    # recall_vs_iou_by_class.csv (same stem), so writing one would clobber it.
    return _render_by_class_grid(
        per_class,
        path,
        [("recall", "o-", "recall (fraction matched)")],
        column="iou_threshold",
        xlabel="IoU match threshold",
        ylabel="recall",
        ylim=(0, 1),
        title=(
            "Detection recall vs IoU threshold — fraction of gold-standard objects matched at each "
            "IoU cutoff, per phenotype class\n(gray bars = number of gold objects in that class)"
        ),
        n_agg="max",  # the same gold objects recur at every IoU threshold; don't sum across bins
    )
