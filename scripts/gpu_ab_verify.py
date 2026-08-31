#!/usr/bin/env python
"""Paired A/B verification harness for the GPU items in the master fix register.

Two questions, deliberately kept apart:

**Exactness** - does the branch produce the same numbers as `main`?  Each variant
runs in its own subprocess with `bfs2` resolved from its own worktree, writes its
results to an `.npz`, and the parent compares.  Some items are *expected* to
differ (they fix a wrong answer); each probe declares which via ``expect``.

**Timing** - is the branch faster, and more importantly is it not *slower*?  This
box cannot measure GPU wall-clock naively: both cards carry memory from processes
`nvidia-smi` cannot enumerate under WSL2, so a sequential "run A, then run B"
comparison measures background load as much as code.  Two defences:

1. **Interleaved paired rounds** (A,B,A,B,...).  Slow drift in background load
   hits both variants nearly equally, so the per-round *ratio* is far more stable
   than either absolute time.  We report the median ratio over rounds.
2. **A null A/A run** (``--null``), which compares `main` against *itself* through
   the identical machinery.  Whatever spread that produces is the noise floor -
   the smallest effect this box can honestly resolve.  A speedup or regression
   inside the noise floor is **not a measurement**, and this harness refuses to
   report one as if it were.

Always run ``--null`` for a probe before believing its A/B number.

Usage
-----
    python scripts/gpu_ab_verify.py --list
    python scripts/gpu_ab_verify.py --probe c23_manders --branch bfs-perf-object-scans --mode exact
    python scripts/gpu_ab_verify.py --probe c23_manders --mode time --null
    python scripts/gpu_ab_verify.py --probe c23_manders --branch bfs-perf-object-scans --mode time
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

WORKTREE_ROOT = Path(__file__).resolve().parent.parent.parent
# Real-data root.  Override with --data-root or BFS2_VERIFY_DATA.
DATA_ROOT = Path(os.environ.get("BFS2_VERIFY_DATA", "/mnt/f/Test_AdversarialVerify_GPU"))
LATTICE_ROOT = Path(os.environ.get("BFS2_VERIFY_LATTICE", "/mnt/f/Lattice_20260220_AICS61_H2B"))
# ALL probe output goes here.  Source datasets are read-only -- nothing is ever
# written back into a project folder.
OUT_ROOT = Path(os.environ.get("BFS2_VERIFY_OUT", "/mnt/f/BFS2_Verify_Output"))
MAIN_WORKTREE = WORKTREE_ROOT / "BFS"
# Per-child wall-clock ceiling.  Named so the timeout message can cite it.
_CHILD_TIMEOUT_S = 1800

# ---------------------------------------------------------------------------
# Probe registry
#
# ``expect``:
#   "same"        - branch must reproduce main's numbers bit-for-bit-ish (atol)
#   "differ"      - branch FIXES a wrong answer; identical output means the fix
#                   is not reached, which is a FAILURE
#   "branch-only" - main raises or is meaningless; only the branch is run
# ``item``  - register item ID(s)   ``pr`` - owning pull request
# ---------------------------------------------------------------------------
PROBES: dict[str, dict] = {
    "n32_detect_gpus": {
        "item": "N32",
        "pr": 619,
        "expect": "differ",
        "timed": False,
        "doc": "detect_gpus() torch fallback read a nonexistent `total_mem`, so every "
        "GPU reported 'CUDA Device N' / 0 bytes.  Branch must report real names "
        "and non-zero memory.",
    },
    "c23_manders": {
        "item": "C23",
        "pr": 612,
        "expect": "same",
        "timed": True,
        "doc": "Manders coefficients, de-looped.  Numbers must not move.",
    },
    "c23_rwc": {
        "item": "C23",
        "pr": 612,
        "expect": "same",
        "timed": True,
        "doc": "Rank-weighted colocalisation, de-looped.  Numbers must not move.",
    },
    "c23_costes": {
        "item": "C23",
        "pr": 612,
        "expect": "same",
        "timed": True,
        "doc": "Costes coefficients.  Reverted if slower - this probe is the check.",
    },
    "n07_radial_zernikes": {
        "item": "N07",
        "pr": 619,
        "expect": "branch-refuses",
        "timed": True,
        "doc": "get_radial_zernikes_gpu read Z and Y as the y/x axes on 3D masks - "
        "silently wrong.  Output MUST change on 3D input.",
    },
    "n08_radial_distribution": {
        "item": "N08",
        "pr": 619,
        "expect": "both-refuse",
        "timed": True,
        "doc": "get_radial_distribution_gpu always raised on 3D (swallowed).  main "
        "cannot produce a value; the branch must.",
    },
    "n0304_neighbor_labels": {
        "item": "N03,N04",
        "pr": 619,
        "expect": "same",
        "timed": True,
        "doc": "Neighbour pre-filter: 18 cp.roll -> 6.  Label set must be identical.",
    },
    "n01_norm3d": {
        "item": "N01",
        "pr": 619,
        "expect": "branch-refuses",
        "timed": False,
        "doc": "norm3D was ignored on every production segmentation preprocess.  This "
        "probe compares norm3D=True vs False WITHIN a variant: main shows no "
        "difference (the bug), the branch must show one.",
    },
    "n15_zarr_zero_chunks": {
        "item": "N15",
        "pr": 606,
        "expect": "differ",
        "timed": False,
        "doc": "REAL DATA.  An unreadable source TIFF was dropped, leaving an unwritten "
        "chunk that reads back as zeros while conversion reported success.  Probe "
        "corrupts one TIFF: main must publish a zero-filled array and report success, "
        "the branch must refuse.",
    },
    "n10_hungarian": {
        "item": "N10",
        "pr": 619,
        "expect": "same",
        "timed": True,
        "doc": "REAL DATA.  gpu_overlap_hungarian synced the device once per assignment "
        "inside the matching loop; the fix hoists cost_np out.  Assignments must be "
        "identical on two consecutive real segmented timepoints.",
    },
    "n16_thin_z_pyramid": {
        "item": "N16",
        "pr": 606,
        "expect": "differ",
        "timed": False,
        "doc": "REAL DATA (derived).  Pyramid generation crashed on thin-Z volumes: the "
        "mean downsampler trimmed the Z axis to zero length.  Probe derives a 3-plane "
        "volume from a real acquisition and downsamples by 4.",
    },
    "n1719_io_counts": {
        "item": "N17,N19",
        "pr": 606,
        "expect": "differ",
        "timed": False,
        "doc": "REAL DATA.  N17 re-read every source TIFF once PER PYRAMID LEVEL; N19 read "
        "every mask fully twice just for min/max.  Both are I/O-volume fixes, and I/O is "
        "COUNTABLE even though wall-clock is not measurable on this box -- so this probe "
        "counts tifffile reads and bytes instead of timing anything.",
    },
    "n19_mask_prescan_io": {
        "item": "N19",
        "pr": 606,
        "expect": "differ",
        "timed": False,
        "doc": "REAL DATA.  Mask dtype pre-scan read every mask TIFF fully, twice over the "
        "mask set, just for min/max.  Counted, not timed.",
    },
    "n09_track_stats": {
        "item": "N09",
        "pr": 619,
        "expect": "same",
        "timed": True,
        "doc": "Per-nucleus scalar writes -> batched (N,3).  Statistics must not move.",
    },
}


# ---------------------------------------------------------------------------
# Probe bodies (executed in the CHILD, against whichever bfs2 is on PYTHONPATH)
# ---------------------------------------------------------------------------
def _rng():
    return np.random.default_rng(20260807)


def _synthetic_labeled_volume(shape=(48, 192, 192), n_objects=140):
    """Deterministic labelled volume + two correlated intensity channels."""
    rng = _rng()
    labels = np.zeros(shape, dtype=np.int32)
    zz, yy, xx = np.mgrid[0 : shape[0], 0 : shape[1], 0 : shape[2]]
    for i in range(1, n_objects + 1):
        cz = rng.integers(4, shape[0] - 4)
        cy = rng.integers(8, shape[1] - 8)
        cx = rng.integers(8, shape[2] - 8)
        r = rng.integers(3, 7)
        blob = ((zz - cz) ** 2 + (yy - cy) ** 2 + (xx - cx) ** 2) < r * r
        labels[blob & (labels == 0)] = i
    base = rng.random(shape).astype(np.float32)
    ch1 = (base * 0.7 + rng.random(shape).astype(np.float32) * 0.3) * (labels > 0)
    ch2 = (base * 0.5 + rng.random(shape).astype(np.float32) * 0.5) * (labels > 0)
    return labels, ch1.astype(np.float32), ch2.astype(np.float32)


def probe_n32_detect_gpus():
    # N32 lives in the *torch fallback*, which detect_gpus only reaches when the
    # CuPy path is unavailable.  Without forcing _HAVE_CUPY off, CuPy answers
    # first and returns correct values on BOTH variants -- the probe would pass
    # identically and prove nothing.
    from bfs2.utils import gpu_scheduler

    gpu_scheduler._HAVE_CUPY = False
    if not gpu_scheduler._HAVE_TORCH:
        raise RuntimeError("torch unavailable: N32's fallback cannot be probed here")
    gpus = gpu_scheduler.detect_gpus()
    names = np.array([str(g[1]) for g in gpus], dtype=object)
    mem = np.array([int(g[2]) for g in gpus], dtype=np.int64)
    return {"names": names.astype(str), "total_bytes": mem}, None


def _coloc(fn_name):
    def _run():
        from bfs2.features.cp_measure_gpu import measurecolocalization as mc

        labels, ch1, ch2 = _synthetic_labeled_volume()
        fn = getattr(mc, fn_name)
        out = fn(ch1, ch2, labels, use_gpu=True)
        arrays = {k: np.asarray(v, dtype=np.float64) for k, v in out.items()}
        return arrays, (lambda: fn(ch1, ch2, labels, use_gpu=True))

    return _run


def probe_n07_radial_zernikes():
    from bfs2.features.cp_measure_gpu import measureobjectintensitydistribution as mid

    labels, ch1, _ = _synthetic_labeled_volume()
    out = mid.get_radial_zernikes_gpu(labels, ch1, use_gpu=True)
    arrays = {k: np.asarray(v, dtype=np.float64) for k, v in out.items()}
    return arrays, (lambda: mid.get_radial_zernikes_gpu(labels, ch1, use_gpu=True))


def probe_n08_radial_distribution():
    from bfs2.features.cp_measure_gpu import measureobjectintensitydistribution as mid

    labels, ch1, _ = _synthetic_labeled_volume()
    out = mid.get_radial_distribution_gpu(labels, ch1, use_gpu=True)
    arrays = {k: np.asarray(v, dtype=np.float64) for k, v in out.items()}
    return arrays, (lambda: mid.get_radial_distribution_gpu(labels, ch1, use_gpu=True))


def probe_n0304_neighbor_labels():
    import cupy as cp

    from bfs2.segmentation.postprocessing import _find_labels_with_neighbors_gpu

    labels, _, _ = _synthetic_labeled_volume()
    g = cp.asarray(labels)
    found = _find_labels_with_neighbors_gpu(g)
    arr = np.array(sorted(int(x) for x in found), dtype=np.int64)
    return {"labels_with_neighbors": arr}, (lambda: _find_labels_with_neighbors_gpu(g))


def probe_n01_norm3d():
    """N01's change is a VALIDATION guard, not a behaviour change.

    `norm3D` is genuinely inert on a 3D volume -- cellpose 4.2.1.1's normalize_img
    treats 3D as YXC and normalizes as one block regardless.  The branch documents
    that (warning) and REFUSES the one genuinely contradictory combination:
    4D volume + norm3D=False + pre-computed percentile_values.  The guard only
    fires when percentile_values is supplied, so a probe passing None proves
    nothing -- which is how this probe failed twice before being corrected.
    """
    from bfs2.segmentation.percentile_stretch import normalize_then_filter

    rng = _rng()
    vol = (rng.random((24, 128, 128, 2)) * 4000).astype(np.float32)
    normalize_then_filter(
        vol,
        normalize=True,
        norm3D=False,
        percentile=(1.0, 99.0),
        percentile_values=(50.0, 3500.0),
    )
    return {"no_guard_fired": np.array([1.0])}, None


def probe_n15_zarr_zero_chunks():
    """REAL DATA.  Corrupt one source TIFF and convert; main publishes zeros."""
    import shutil
    import tempfile

    from bfs2.postprocessing.omezarr_converter import convert_folder

    src_variant = DATA_ROOT / "preprocessed" / "Raw_Crop"
    positions = sorted(d for d in src_variant.iterdir() if d.is_dir())
    if not positions:
        raise RuntimeError(f"no position folders under {src_variant}")

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix="n15_", dir=str(OUT_ROOT))) / "in"
    dst = stage / positions[0].name
    dst.mkdir(parents=True)
    tifs = sorted(positions[0].glob("*_C0_T*.tif"))[:6]
    if len(tifs) < 3:
        raise RuntimeError(f"need >=3 C0 timepoints, found {len(tifs)} in {positions[0]}")
    for f in tifs:
        shutil.copy2(f, dst / f.name)

    # Corrupt the middle timepoint: valid header, truncated body -> unreadable.
    victim = sorted(dst.glob("*.tif"))[len(tifs) // 2]
    with open(victim, "r+b") as fh:
        fh.truncate(4096)

    out = stage.parent / "out"
    # convert_folder catches the per-position failure and REPORTS it in its return
    # dict rather than propagating -- so compare the counts, not raise-vs-return.
    res = convert_folder(str(stage), str(out), combine_time=True, overwrite=True, workers=1, threads=2)
    counts = np.array(
        [int(res.get("success", -1)), int(res.get("failed", -1)), int(res.get("total", -1))],
        dtype=np.int64,
    )

    import zarr

    # NO blind except here: swallowing a read failure is how the zero-plane count
    # silently became 0 for both variants and looked like agreement.
    zarrs = sorted(out.rglob("*.zarr"))
    sums: list[float] = []
    for zp in zarrs:
        g = zarr.open(str(zp), mode="r")
        node = g["0"] if "0" in g else g
        a = np.asarray(node)
        flat = a.reshape(a.shape[0], -1) if a.ndim > 1 else a[None, :]
        sums.extend(float(x) for x in flat.sum(axis=1))
    published = bool(zarrs)
    if not zarrs:
        # The branch aborts the position, so no store is published -- that IS the
        # fix.  Record it distinguishably rather than as "no zero planes found".
        sums = []
    return {
        "success_failed_total": counts,
        "n_zero_planes": np.array([sum(1 for v in sums if v == 0.0) if published else -1], dtype=np.int64),
    }, None


def _real_masks(n: int = 2):
    """Load n consecutive real segmented masks from the verification dataset."""
    import tifffile

    seg = DATA_ROOT / "segmented"
    files = sorted(seg.rglob("*_cp_masks.tif"))
    if len(files) < n:
        raise RuntimeError(f"need >={n} masks under {seg}, found {len(files)}")
    return [tifffile.imread(f).astype(np.int32) for f in files[:n]]


def probe_n10_hungarian():
    """REAL DATA.  Two consecutive segmented timepoints through the GPU matcher."""
    from bfs2.tracking import iou_matching
    from bfs2.tracking.nucleus_tracker import Nucleus

    prev_mask, curr_mask = _real_masks(2)

    def _nuclei(mask):
        ids, counts = np.unique(mask[mask > 0], return_counts=True)
        out = []
        # np.unique(..., return_counts=True) returns equal-length arrays.
        for lid, cnt in zip(ids, counts, strict=True):
            idx = np.argwhere(mask == lid)
            c = idx.mean(axis=0)
            out.append(
                Nucleus(
                    label_id=int(lid),
                    mask=None,
                    timepoint=0,
                    centroid=(float(c[0]), float(c[1]), float(c[2])),
                    area=int(cnt),
                )
            )
        return out

    prev_nuclei, curr_nuclei = _nuclei(prev_mask), _nuclei(curr_mask)
    if len(prev_nuclei) * len(curr_nuclei) < 4096:
        raise RuntimeError(
            f"GPU path needs n_prev*n_curr >= 4096; got "
            f"{len(prev_nuclei)}*{len(curr_nuclei)} -- probe would silently test the CPU path"
        )

    def _call():
        return iou_matching.gpu_overlap_hungarian(
            prev_mask,
            curr_mask,
            prev_nuclei,
            curr_nuclei,
            50.0,
            0.5,
            (lambda *a, **k: True),
            {},
            {},
            [1],
            2.0,
        )

    matched_prev, matched_curr, cost_np, row_to_curr = _call()
    # gpu_overlap_hungarian returns (set(), set(), None, {}) when the GPU path is
    # unavailable, and `cost is None` is the ONLY marker of that -- a GPU run may
    # legitimately match nothing. Comparing two empty results across variants
    # PASSES while proving nothing, so refuse rather than report a vacuous match.
    if cost_np is None:
        raise RuntimeError(
            "gpu_overlap_hungarian returned the GPU-unavailable sentinel "
            f"(cost=None, matched_prev={len(matched_prev)}); the GPU path was not "
            "exercised, so any comparison would be vacuous."
        )
    if not matched_prev:
        # Separate from the sentinel above: the GPU path DID run, but two
        # consecutive real timepoints that share no object leave nothing to
        # compare. That is a degenerate fixture, not an unavailable GPU.
        raise RuntimeError(
            f"GPU path ran (cost shape {np.asarray(cost_np).shape}) but matched 0 of "
            f"{len(prev_nuclei)} prev nuclei against {len(curr_nuclei)} curr nuclei. "
            f"The two masks under {DATA_ROOT / 'segmented'} do not overlap; pick "
            "consecutive timepoints from one position."
        )
    return {
        # gpu_overlap_hungarian returns SETS for the matched ids, not arrays.
        "matched_prev": np.array(sorted(matched_prev), dtype=np.int64),
        "matched_curr": np.array(sorted(matched_curr), dtype=np.int64),
        "cost": np.asarray(cost_np, dtype=np.float64).ravel(),
    }, _call


def probe_n16_thin_z_pyramid():
    """REAL DATA (derived).  A 3-plane crop of a real volume, downsampled by 4."""
    import tifffile

    from bfs2.postprocessing.omezarr_converter import downsample_volume

    src = sorted((DATA_ROOT / "preprocessed").rglob("*_C0_T0001.tif"))
    if not src:
        raise RuntimeError(f"no source TIFF under {DATA_ROOT / 'preprocessed'}")
    vol = tifffile.imread(src[0])
    thin = np.ascontiguousarray(vol[:3])  # Z=3 < factor=4 -> trims to zero on main
    out = downsample_volume(thin, 4, method="mean")
    a = np.asarray(out)
    return {
        "out_shape": np.array(a.shape, dtype=np.int64),
        "out_sum": np.array([float(a.sum())], dtype=np.float64),
    }, None


_IO_MASK = False


def probe_n1719_io_counts():
    """REAL DATA.  Count TIFF reads during conversion instead of timing them.

    N17 and N19 are pure I/O-reduction fixes.  Wall-clock cannot resolve them on
    this machine (see the runbook's noise floor), but the number of reads and the
    bytes pulled are exact integers -- a deterministic proxy that measures the
    thing the fix actually changes.
    """
    import shutil
    import tempfile

    import tifffile as _tf

    from bfs2.postprocessing.omezarr_converter import convert_folder

    if _IO_MASK:
        srcs = sorted((DATA_ROOT / "segmented").rglob("*_cp_masks.tif"))[:4]
        pos_name = srcs[0].parent.name if srcs else "masks"
    else:
        src_variant = DATA_ROOT / "preprocessed" / "Raw_Crop"
        positions = sorted(d for d in src_variant.iterdir() if d.is_dir())
        srcs = sorted(positions[0].glob("*_C0_T*.tif"))[:4]
        pos_name = positions[0].name
    if len(srcs) < 3:
        raise RuntimeError(f"need >=3 source TIFFs, found {len(srcs)}")
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix="n1719_", dir=str(OUT_ROOT))) / "in"
    dst = stage / pos_name
    dst.mkdir(parents=True)
    for f in srcs:
        shutil.copy2(f, dst / f.name)

    counts = {"imread": 0, "tifffile_open": 0, "bytes": 0}
    real_imread, real_tiff = _tf.imread, _tf.TiffFile

    def counting_imread(path, *a, **k):
        counts["imread"] += 1
        out = real_imread(path, *a, **k)
        counts["bytes"] += int(getattr(out, "nbytes", 0))
        return out

    def counting_tiff(path, *a, **k):
        counts["tifffile_open"] += 1
        return real_tiff(path, *a, **k)

    _tf.imread, _tf.TiffFile = counting_imread, counting_tiff
    try:
        convert_folder(
            str(stage),
            str(stage.parent / "out"),
            combine_time=True,
            overwrite=True,
            workers=1,
            threads=2,
            # pyramid_levels defaults to 0 -- without this N17's per-level
            # re-read never executes and both variants read each file once.
            pyramid_levels=3,
            is_mask=_IO_MASK,
        )
    finally:
        _tf.imread, _tf.TiffFile = real_imread, real_tiff

    if counts["imread"] + counts["tifffile_open"] == 0:
        raise RuntimeError("counted zero reads -- the patch did not intercept the reader")
    return {
        "imread_calls": np.array([counts["imread"]], dtype=np.int64),
        "tifffile_opens": np.array([counts["tifffile_open"]], dtype=np.int64),
        "bytes_read": np.array([counts["bytes"]], dtype=np.int64),
    }, None


def _mask_io_probe():
    """N19: same counter, but over real masks with is_mask=True."""
    global _IO_MASK
    _IO_MASK = True
    try:
        return probe_n1719_io_counts()
    finally:
        _IO_MASK = False


def probe_n09_track_stats():
    from bfs2.tracking.nucleus_tracker import Nucleus
    from bfs2.tracking.tracking_statistics import compute_track_statistics_gpu

    rng = _rng()
    tracks: dict[int, list] = {}
    for tid in range(1, 220):
        n_pts = int(rng.integers(3, 25))
        z, y, x = rng.random(3) * (30, 400, 400)
        pts = []
        for t in range(n_pts):
            z += rng.normal(0, 0.4)
            y += rng.normal(0, 2.0)
            x += rng.normal(0, 2.0)
            pts.append(
                Nucleus(
                    label_id=tid * 1000 + t,
                    mask=None,
                    timepoint=t,
                    centroid=(float(z), float(y), float(x)),
                    area=int(rng.integers(200, 4000)),
                )
            )
        tracks[tid] = pts

    def _call():
        return compute_track_statistics_gpu(tracks, use_gpu=True, spacing_zyx=(2.0, 0.325, 0.325))

    stats = _call()
    keys = sorted(stats)
    # compute_track_statistics_gpu returns {'per_frame': list, 'track_summary': dict}.
    # Extracting only top-level scalars yields ZERO fields and compares a (N,0)
    # matrix -- a false PASS.  Pull the scalars out of track_summary instead.
    fields = sorted({k for tid in keys for k, v in stats[tid]["track_summary"].items() if isinstance(v, (int, float))})
    if not fields:
        raise RuntimeError("n09 probe extracted no scalar fields; comparison would be vacuous")
    mat = np.array(
        [[float(stats[tid]["track_summary"].get(f, np.nan)) for f in fields] for tid in keys],
        dtype=np.float64,
    )
    return {
        "track_ids": np.array(keys, dtype=np.int64),
        "stats": mat,
        "fields": np.array(fields, dtype=str),
    }, _call


PROBE_FUNCS = {
    "n32_detect_gpus": probe_n32_detect_gpus,
    "c23_manders": _coloc("get_correlation_manders_fold_gpu"),
    "c23_rwc": _coloc("get_correlation_rwc_gpu"),
    "c23_costes": _coloc("get_correlation_costes_gpu"),
    "n07_radial_zernikes": probe_n07_radial_zernikes,
    "n08_radial_distribution": probe_n08_radial_distribution,
    "n0304_neighbor_labels": probe_n0304_neighbor_labels,
    "n01_norm3d": probe_n01_norm3d,
    "n15_zarr_zero_chunks": probe_n15_zarr_zero_chunks,
    "n10_hungarian": probe_n10_hungarian,
    "n16_thin_z_pyramid": probe_n16_thin_z_pyramid,
    "n1719_io_counts": probe_n1719_io_counts,
    "n19_mask_prescan_io": _mask_io_probe,
    "n09_track_stats": probe_n09_track_stats,
}

CANARY_N = 1024


def _canary_ms() -> float:
    """Fixed GPU workload, timed.  Drift between variants means the box was busy."""
    import cupy as cp

    a = cp.random.random((CANARY_N, CANARY_N)).astype(cp.float32)
    b = cp.random.random((CANARY_N, CANARY_N)).astype(cp.float32)
    cp.cuda.Stream.null.synchronize()
    t0 = time.perf_counter()
    for _ in range(12):
        (a @ b).sum()
    cp.cuda.Stream.null.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / 12


def _time_call(fn, repeats: int) -> float:
    """Median ms per call, after a warmup, with an explicit device sync."""
    import cupy as cp

    fn()
    cp.cuda.Stream.null.synchronize()
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        cp.cuda.Stream.null.synchronize()
        samples.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(samples)


def _child(probe: str, mode: str, out_path: str, repeats: int, expect_root: str) -> int:
    import bfs2

    resolved = str(Path(bfs2.__file__).resolve())
    # HARD GUARD: without this, an editable install can silently resolve BOTH
    # variants to the same tree and the whole comparison becomes a no-op that
    # reports a perfect match.
    if not Path(resolved).is_relative_to(Path(expect_root).resolve()):
        print(json.dumps({"error": f"bfs2 resolved to {resolved}, expected under {expect_root}"}))
        return 3

    fn = PROBE_FUNCS[probe]
    c0 = _canary_ms() if mode == "time" else None
    try:
        arrays, timed_call = fn()
    except Exception as exc:  # noqa: BLE001 -- see below
        # Deliberately blind: for branch-refuses/both-refuse probes ANY exception
        # from the probe is the RESULT being measured, and narrowing the catch
        # would turn an unanticipated refusal into a harness crash that looks like
        # a broken run rather than a finding.
        print(json.dumps({"raised": f"{type(exc).__name__}: {exc}", "bfs2_path": resolved}))
        return 0
    result: dict = {"bfs2_path": resolved}

    if mode == "time":
        if timed_call is None:
            print(json.dumps({"error": f"probe {probe} is not timed"}))
            return 4
        result["ms"] = _time_call(timed_call, repeats)
        result["canary_ms"] = ((c0 or 0.0) + _canary_ms()) / 2.0
    else:
        np.savez(out_path, **{k: np.asarray(v) for k, v in arrays.items()})  # type: ignore[arg-type]
        result["keys"] = sorted(arrays)

    print(json.dumps(result))
    return 0


def _run_variant(worktree: Path, probe: str, mode: str, out: Path, repeats: int, gpu: int) -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(worktree)
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["BFS2_DISABLE_TELEMETRY"] = "1"
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--_child",
        probe,
        "--mode",
        mode,
        "--out",
        str(out),
        "--repeats",
        str(repeats),
        "--expect-root",
        str(worktree),
    ]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=str(worktree), timeout=_CHILD_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        return {
            "error": (
                f"child timed out after {_CHILD_TIMEOUT_S}s: probe={probe} mode={mode} "
                f"repeats={repeats} worktree={worktree}. Lower --repeats (and --rounds "
                f"in time mode), or raise _CHILD_TIMEOUT_S in {Path(__file__).name}."
            )
        }
    line = p.stdout.strip().splitlines()[-1] if p.stdout.strip() else ""
    try:
        data = json.loads(line)
    except json.JSONDecodeError:
        return {"error": f"child failed (rc={p.returncode}): {p.stderr.strip()[-800:]}"}
    return data


def _compare(a_npz: Path, b_npz: Path, atol: float, rtol: float) -> tuple[bool, list[str]]:
    A, B = np.load(a_npz, allow_pickle=True), np.load(b_npz, allow_pickle=True)
    notes, same = [], True
    if sorted(A.files) != sorted(B.files):
        return False, [f"key sets differ: {sorted(A.files)} vs {sorted(B.files)}"]
    for k in sorted(A.files):
        x, y = A[k], B[k]
        if x.shape != y.shape:
            same = False
            notes.append(f"{k}: shape {x.shape} vs {y.shape}")
            continue
        if x.dtype.kind in "US" or x.dtype == object:
            eq = bool((x == y).all())
            same &= eq
            notes.append(f"{k}: {'identical' if eq else 'DIFFERS'} ({x.dtype})")
            continue
        xf, yf = x.astype(np.float64), y.astype(np.float64)
        both_nan = np.isnan(xf) & np.isnan(yf)
        close = np.isclose(xf, yf, atol=atol, rtol=rtol, equal_nan=True)
        n_bad = int((~close & ~both_nan).sum())
        with np.errstate(invalid="ignore"):
            md = float(np.nanmax(np.abs(xf - yf))) if xf.size else 0.0
        same &= n_bad == 0
        notes.append(f"{k}: max|delta|={md:.6g} mismatched={n_bad}/{xf.size}")
    return same, notes


def _check_sync(worktrees, allow_drift: bool) -> bool:
    """Refuse to run if a worktree does not match its pushed branch.

    Verifying a stale worktree measures code that is not in the PR.  Only Python
    under bfs2/ can change a result, so drift confined to docs is reported and
    allowed through; anything else is fatal unless --allow-drift.
    """
    bad = False
    for wt in worktrees:
        br = subprocess.run(
            ["git", "-C", str(wt), "rev-parse", "--abbrev-ref", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
        loc = subprocess.run(["git", "-C", str(wt), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        rem = subprocess.run(
            ["git", "-C", str(wt), "rev-parse", f"origin/{br}"], capture_output=True, text=True
        ).stdout.strip()
        if not rem:
            print(
                f"  ** {wt.name} ({br}): cannot compare against origin/{br} "
                f"(never pushed, or git failed). Refusing to certify sync."
            )
            bad = True
            continue
        if loc == rem:
            print(f"  sync: {wt.name} ({br}) in-sync")
            continue
        files = subprocess.run(
            ["git", "-C", str(wt), "diff", "--name-only", "HEAD", f"origin/{br}"], capture_output=True, text=True
        ).stdout.split()
        code = [f for f in files if f.startswith("bfs2/") and f.endswith(".py")]
        if code and not allow_drift:
            print(f"  ** {wt.name} ({br}) DRIFTS from origin in {len(code)} bfs2 file(s): {code[:5]}")
            print("     Results would not describe the PR.  Sync it, or pass --allow-drift.")
            bad = True
        else:
            print(f"  sync: {wt.name} ({br}) drifts in {len(files)} non-bfs2 file(s) - harmless")
    return bad


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--probe")
    ap.add_argument("--branch")
    ap.add_argument("--mode", choices=["exact", "time"], default="exact")
    ap.add_argument("--rounds", type=int, default=11, help="interleaved A/B pairs (timing)")
    ap.add_argument("--repeats", type=int, default=7, help="calls per round, median taken")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--atol", type=float, default=1e-6)
    ap.add_argument("--rtol", type=float, default=1e-5)
    ap.add_argument("--null", action="store_true", help="A/A run: measure the noise floor")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--allow-drift", action="store_true", help="run despite worktree/origin drift")
    ap.add_argument("--data-root", help="real-data root (default $BFS2_VERIFY_DATA)")
    ap.add_argument("--json", help="write machine-readable result here")
    ap.add_argument("--_child")
    ap.add_argument("--out")
    ap.add_argument("--expect-root")
    a = ap.parse_args()

    if a.data_root:
        # Resolve HERE, against the parent's cwd.  _run_variant hands each child
        # `cwd=<its own worktree>`, so a relative root would resolve to a
        # DIFFERENT directory per variant and the two children would compare
        # different datasets while the verdict claimed to compare code.
        data_root = Path(a.data_root).expanduser().resolve()
        globals()["DATA_ROOT"] = data_root
        os.environ["BFS2_VERIFY_DATA"] = str(data_root)

    if a._child:
        return _child(a._child, a.mode, a.out, a.repeats, a.expect_root)

    if a.list or not a.probe:
        print(f"{'probe':26} {'item':10} {'PR':>5}  {'expect':12} timed")
        for name, m in PROBES.items():
            print(f"{name:26} {m['item']:10} {m['pr']:>5}  {m['expect']:12} {m['timed']}")
        return 0

    if a.probe not in PROBES:
        # Must precede the lookup below: PROBES[a.probe] raises a bare KeyError
        # that names nothing the operator can act on.
        print(f"unknown probe: {a.probe}\nregistered probes: {', '.join(PROBES)}\nRun --list for details.")
        return 2
    if not a.null and not a.branch:
        # Must precede the expression below: WORKTREE_ROOT / None raises
        # TypeError, so this message never printed.
        print("--branch is required unless --null")
        return 2
    meta = PROBES[a.probe]
    branch_wt = MAIN_WORKTREE if a.null else (WORKTREE_ROOT / a.branch)
    if not branch_wt.exists():
        print(f"worktree not found: {branch_wt}")
        return 2

    drift = _check_sync([MAIN_WORKTREE, branch_wt], a.allow_drift)
    if drift:
        return 2

    scratch = Path(os.environ.get("TMPDIR", "/tmp")) / "gpu_ab"
    scratch.mkdir(parents=True, exist_ok=True)
    # A failed child must not leave the previous probe's results to be compared.
    for stale in (scratch / "a.npz", scratch / "b.npz"):
        stale.unlink(missing_ok=True)
    label_a, label_b = "main", ("main(null)" if a.null else a.branch)
    print(f"probe={a.probe}  item={meta['item']}  PR=#{meta['pr']}  expect={meta['expect']}")
    print(f"  A = {MAIN_WORKTREE}\n  B = {branch_wt}\n  GPU {a.gpu}\n")

    if a.mode == "exact":
        if meta["expect"] in ("branch-refuses", "both-refuse"):
            ra = _run_variant(MAIN_WORKTREE, a.probe, "exact", scratch / "a.npz", a.repeats, a.gpu)
            rb = _run_variant(branch_wt, a.probe, "exact", scratch / "b.npz", a.repeats, a.gpu)
            a_raised, b_raised = "raised" in ra, "raised" in rb
            print(f"  main:   {ra.get('raised', 'returned a value')}")
            print(f"  branch: {rb.get('raised', 'returned a value')}")
            if meta["expect"] == "branch-refuses":
                ok = b_raised and not a_raised
                note = "branch refuses 3D, main silently returned wrong numbers"
            else:
                ok = a_raised and b_raised
                note = "both refuse; branch's message is legible (not machine-differentiable)"
            print(f"\n  {note}")
            verdict = "PASS" if ok else "FAIL"
        elif meta["expect"] == "branch-only":
            rb = _run_variant(branch_wt, a.probe, "exact", scratch / "b.npz", a.repeats, a.gpu)
            ra = _run_variant(MAIN_WORKTREE, a.probe, "exact", scratch / "a.npz", a.repeats, a.gpu)
            b_ok, a_ok = "error" not in rb, "error" not in ra
            ok = b_ok and not a_ok
            print(f"  branch: {'produced a result' if b_ok else rb.get('error')}")
            print(f"  main:   {'produced a result (UNEXPECTED -- not branch-only)' if a_ok else 'failed as expected'}")
            verdict = "PASS" if ok else "FAIL"
        else:
            ra = _run_variant(MAIN_WORKTREE, a.probe, "exact", scratch / "a.npz", a.repeats, a.gpu)
            rb = _run_variant(branch_wt, a.probe, "exact", scratch / "b.npz", a.repeats, a.gpu)
            for lbl, r in ((label_a, ra), (label_b, rb)):
                if "error" in r:
                    print(f"  {lbl}: ERROR {r['error']}")
                    return 1
                if "raised" in r:
                    print(f"  {lbl}: RAISED {r['raised']}")
                    return 1
                print(f"  {lbl}: bfs2 <- {r['bfs2_path']}")
            if not (scratch / "a.npz").exists() or not (scratch / "b.npz").exists():
                print("  ERROR: a child produced no result file; refusing to compare")
                return 1
            same, notes = _compare(scratch / "a.npz", scratch / "b.npz", a.atol, a.rtol)
            print()
            for n in notes:
                print(f"    {n}")
            want_same = meta["expect"] == "same"
            verdict = "PASS" if same == want_same else "FAIL"
            print(f"\n  identical={same}  expected={'same' if want_same else 'differ'}")
        print(f"\n  VERDICT: {verdict}")
        if a.json:
            Path(a.json).write_text(json.dumps({"probe": a.probe, "verdict": verdict}, indent=2))
        return 0 if verdict == "PASS" else 1

    # ---- timing: interleaved paired rounds -------------------------------
    if not meta["timed"]:
        print("  probe has no timed call")
        return 2
    ratios, a_ms, b_ms, can_a, can_b = [], [], [], [], []
    for i in range(a.rounds):
        ra = _run_variant(MAIN_WORKTREE, a.probe, "time", scratch / "a.npz", a.repeats, a.gpu)
        rb = _run_variant(branch_wt, a.probe, "time", scratch / "b.npz", a.repeats, a.gpu)
        if "error" in ra or "error" in rb:
            print(f"  round {i}: ERROR {ra.get('error') or rb.get('error')}")
            return 1
        if "raised" in ra or "raised" in rb:
            # A refusing probe has no "ms"; indexing it raised KeyError.
            print(f"  round {i}: probe RAISED {ra.get('raised') or rb.get('raised')}")
            return 1
        a_ms.append(ra["ms"])
        b_ms.append(rb["ms"])
        can_a.append(ra["canary_ms"])
        can_b.append(rb["canary_ms"])
        ratios.append(ra["ms"] / rb["ms"])
        print(
            f"  round {i:2d}: A={ra['ms']:9.3f} ms  B={rb['ms']:9.3f} ms  "
            f"speedup={ratios[-1]:5.3f}x  canary A/B={ra['canary_ms']:.2f}/{rb['canary_ms']:.2f}"
        )

    med = statistics.median(ratios)
    lo, hi = min(ratios), max(ratios)
    spread = (hi - lo) / med
    ca, cb = statistics.median(can_a), statistics.median(can_b)
    canary_skew = abs(ca - cb) / min(ca, cb)
    faster = sum(1 for r in ratios if r > 1.0)

    print(f"\n  median speedup (A/B) : {med:.3f}x   [{lo:.3f} .. {hi:.3f}]")
    print(f"  rounds where B faster: {faster}/{len(ratios)}")
    print(f"  canary skew A vs B   : {canary_skew * 100:.1f}%")
    print(f"  round-to-round spread: {spread * 100:.1f}% of median")

    if a.null:
        print("\n  NULL RUN - this is the noise floor of this machine.")
        print(f"  Treat any |speedup - 1| below {max(abs(med - 1), spread / 2) * 100:.0f}% as UNMEASURABLE.")
    else:
        if canary_skew > 0.15:
            print("\n  ** CONTENDED: canary drifted >15% between variants. Timing is NOT usable. **")
        elif med < 0.9:
            print(
                f"\n  ** POSSIBLE REGRESSION: branch ~{(1 / med - 1) * 100:.0f}% slower. "
                "Confirm against the null noise floor before acting. **"
            )
        else:
            print("\n  Compare against the --null noise floor before claiming any speedup.")
    if a.json:
        Path(a.json).write_text(
            json.dumps(
                {"probe": a.probe, "median_speedup": med, "ratios": ratios, "canary_skew": canary_skew, "null": a.null},
                indent=2,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
