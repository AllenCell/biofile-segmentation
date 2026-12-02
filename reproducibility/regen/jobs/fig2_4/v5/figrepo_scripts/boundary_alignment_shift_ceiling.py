"""Empirical edge ceiling: every saved mask grown and shrunk by 1-2 px in XY.

The achievable-edge fraction (surface edge response / nearest significant edge) of a
mask that already sits on the edge is below 1 because texture and residual noise put
local maxima beside the edge; how far below depends on the image, not the mask. So
the ceiling is measured on the image itself: for each reference object, the highest
fraction that any of its masks (4 models x 2 inputs) reaches when grown or shrunk in
XY by up to SHIFTS pixels. A mask at that ceiling cannot be improved by moving its
boundary in or out.

Scored on the restored image with the same edge map, noise estimate (from the
reference mask) and normal-offset settings as matched_benchmark_results; shift 0 is
that run's own file. Writes <OUT_ROOT>/<stack>/<model>_<input>_shift<k>.csv.

Usage (bfs2 env):  python scripts/boundary_alignment_shift_ceiling.py <stack> [<stack> ...]
                   CUDA_VISIBLE_DEVICES=<n> python ... --gpu <CAAX stacks>   (Meijering on GPU)
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage
from skimage.segmentation import expand_labels

ROOT = Path("/mnt/f/seg_boundary_alignment_score")
sys.path.insert(0, str(ROOT / "optimized"))
import boundary_alignment_metric as bam  # noqa: E402

OUT_ROOT = ROOT / "matched_benchmark_results_shifts"
SPACING = (0.5, 0.1625, 0.1625)
SHIFTS = (-2, -1, 1, 2)  # pixels in XY; negative shrinks
METHOD = {"nuclei": "sobel", "membrane": "meijering"}
SEARCH_UM = 1.5
# the GPU is shared; never take more than this (BA_GPU_CAP_GB overrides, e.g. for the
# largest stack, whose smallest Meijering slab needs ~26 GB)
GPU_CAP_BYTES = int(float(os.environ.get("BA_GPU_CAP_GB", 22)) * 2**30)


def shifted(lab: np.ndarray, k: int) -> np.ndarray:
    """Grow (k > 0) each label by k pixels into background, or shrink it (k < 0) by
    removing every voxel within k pixels of another label or background, per plane."""
    out = np.empty_like(lab)
    for z in range(lab.shape[0]):
        if k > 0:
            out[z] = expand_labels(lab[z], distance=k)
        else:
            size = 2 * -k + 1
            same = ndimage.minimum_filter(lab[z], size=size) == ndimage.maximum_filter(
                lab[z], size=size
            )
            out[z] = np.where(same, lab[z], 0)
    return out


def meijering_capped(image: np.ndarray) -> np.ndarray:
    """The metric's GPU Meijering (float32, sigmas 1-3), held under GPU_CAP_BYTES.

    The GPU is shared with other jobs, so the Y-slab size comes from this cap, not from
    whatever memory happens to be free, and the CuPy pool refuses to grow past it: if
    anything runs out of memory it is this process. Slabs reproduce the full-volume
    result exactly (the per-sigma max normalisation stays global).
    """
    import fcntl

    import cupy as cp

    # several workers may share the GPU: one gradient at a time keeps the total under
    # the cap
    lock = open(OUT_ROOT / ".gpu.lock", "w")  # noqa: SIM115
    fcntl.flock(lock, fcntl.LOCK_EX)
    cp.get_default_memory_pool().set_limit(size=GPU_CAP_BYTES)
    full = 3 * image.size * 4  # image, running max, one sigma's output (float32)
    block = max(1, (GPU_CAP_BYTES - full) // (14 * 4))
    out = bam.meijering_gpu(
        image, sigmas=range(1, 4), mode="reflect", dtype=np.float32, max_block_voxels=block
    )
    result = cp.asnumpy(out)
    del out
    cp.get_default_memory_pool().free_all_blocks()
    fcntl.flock(lock, fcntl.LOCK_UN)
    lock.close()
    return result


def run(stack: str, gpu: bool = False) -> None:
    manifest = {e["stack"]: e for e in json.loads((ROOT / "optimized/manifest.json").read_text())}
    e = manifest[stack]
    out = OUT_ROOT / stack
    out.mkdir(parents=True, exist_ok=True)
    only = os.environ.get("BA_MODELS")  # comma-separated model_input keys, to split a stack
    keys = sorted(e["predictions"]) if not only else sorted(only.split(","))
    todo = [(key, k) for key in keys for k in SHIFTS if not (out / f"{key}_shift{k}.csv").exists()]
    if not todo:
        print(f"[{stack}] done", flush=True)
        return
    t0 = time.time()
    image = tifffile.imread(e["restored"])
    if gpu and METHOD[e["channel"]] == "meijering":
        gradient = meijering_capped(image)
    else:
        gradient = bam.to_cpu(
            bam.compute_3d_gradient_magnitude(
                image, SPACING, method=METHOD[e["channel"]], use_gpu=gpu, dtype=np.float32
            )
        )
    del image
    sigma = bam.estimate_gradient_noise_per_z(gradient, tifffile.imread(e["reference"]), SPACING)
    print(f"[{stack}] gradient {time.time() - t0:.0f}s", flush=True)
    masks: dict[str, np.ndarray] = {}
    for key, k in todo:
        t0 = time.time()
        if key not in masks:
            masks.clear()
            masks[key] = tifffile.imread(e["predictions"][key]).astype(np.int32)
        no = bam.compute_normal_offset_metrics(
            gradient, shifted(masks[key], k), SPACING, noise_sigma_z=sigma, search_um=SEARCH_UM
        )
        no.to_csv(out / f"{key}_shift{k}.csv", index=False)
        print(
            f"[{stack}] {key} shift {k:+d}: edge fraction "
            f"{no.no_ridge_fraction_median.median():.3f}, {time.time() - t0:.0f}s",
            flush=True,
        )


if __name__ == "__main__":
    gpu = "--gpu" in sys.argv
    for s in [a for a in sys.argv[1:] if a != "--gpu"]:
        run(s, gpu=gpu)
