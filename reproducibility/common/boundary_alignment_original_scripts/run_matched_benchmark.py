"""Boundary-alignment scores for the matched Fig 2 / Fig 3 benchmark subset.

For each stack the restored (BR + attenuation + denoised) image is loaded and
its gradient computed ONCE; every prediction for that stack (4 models x
raw/restored input) is then scored against that same gradient, so methods are
compared on identical edges.

Usage:
    python run_matched_benchmark.py manifest.json OUT_DIR [--gpu] [--dtype float32]

Resumable: a (stack, model, input) whose CSV already exists is skipped.
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

import boundary_alignment_metric as bam

# Voxel spacing (z, y, x) in um, from the benchmark metadata
SPACING = {
    "F2-H": (0.5, 0.161888, 0.161888),
    "F3-H": (0.5, 0.161888, 0.161888),
    "F2-L": (0.5, 0.1625, 0.1625),
    "F3-L": (0.5, 0.1625, 0.1625),
}
GRADIENT_METHOD = {"nuclei": "sobel", "membrane": "meijering"}

SUMMARY_COLS = [
    "alignment_score",
    "percentile_rank",
    "sphericity",
    "solidity",
    "sa_volume_ratio",
    "local_cnr",
    "profile_sharpness",
    "intensity_offset_um",
]


def claim(stack_dir: Path) -> bool:
    """Atomically claim a stack for this worker; a dead worker's claim is taken over."""
    path = stack_dir / ".claim"
    for _ in range(2):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
            return True
        except FileExistsError:
            try:
                pid = int(path.read_text().strip() or 0)
                if pid == os.getpid():
                    return True
                os.kill(pid, 0)
                return False  # owner alive
            except (ProcessLookupError, ValueError):
                path.unlink(missing_ok=True)  # stale claim
            except PermissionError:
                return False
    return False


def mem_available_gb() -> float:
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 2**20
    return float("inf")


def wait_for_memory(min_gb: float, what: str) -> None:
    """Block until the system has ``min_gb`` available, so parallel jobs cannot OOM the VM."""
    warned = False
    while (avail := mem_available_gb()) < min_gb:
        if not warned:
            print(f"  waiting for memory before {what}: {avail:.0f} GB available, need {min_gb:.0f}", flush=True)
            warned = True
        time.sleep(30)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("manifest", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--dtype", choices=["float32", "float64"], default="float32")
    ap.add_argument("--stacks", nargs="*", default=None, help="Only these stack ids")
    ap.add_argument("--min-free-gb", type=float, default=60.0,
                    help="Wait before each stack/mask until this much RAM is available")
    ap.add_argument("--seed", type=int, default=0, help="RNG seed for profile rays (per run)")
    ap.add_argument("--image", choices=["restored", "raw"], default="restored",
                    help="Image whose gradient every scored mask is judged against")
    ap.add_argument("--inputs", nargs="*", default=["raw", "restored"],
                    help="Score only predictions made on these inputs")
    ap.add_argument("--offsets-only", action="store_true",
                    help="Compute only the normal-offset CSVs (alignment CSVs not required)")
    ap.add_argument("--search-um", type=float, default=1.5,
                    help="Half-length of the normal profile; must cover the axial PSF (1.19 um H2B)")
    args = ap.parse_args()

    if args.gpu:
        bam.set_gpu_mode(True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    entries = json.loads(args.manifest.read_text())
    if args.stacks:
        by_id = {e["stack"]: e for e in entries}
        entries = [by_id[s] for s in args.stacks]  # run in the order given

    for e in entries:
        stack, group, channel = e["stack"], e["group"], e["channel"]
        spacing = SPACING[group]
        method = GRADIENT_METHOD[channel]
        out = args.out_dir / stack
        todo = {
            k: p
            for k, p in sorted(e["predictions"].items())
            if k.rsplit("_", 1)[1] in args.inputs
            and ((not args.offsets_only and not (out / f"{k}.csv").exists())
                 or not (out / f"{k}_normal_offset.csv").exists())
        }
        if not todo:
            print(f"[{stack}] all done, skipping")
            continue
        (args.out_dir / stack).mkdir(exist_ok=True)
        if not claim(out):
            print(f"[{stack}] claimed by another live worker, skipping")
            continue
        wait_for_memory(args.min_free_gb, f"loading {stack}")

        t0 = time.time()
        image = tifffile.imread(e[args.image])
        t_load = time.time() - t0
        t0 = time.time()
        gradient = bam.to_cpu(
            bam.compute_3d_gradient_magnitude(
                image, spacing, method=method, use_gpu=args.gpu, dtype=np.dtype(args.dtype)
            )
        )
        bam.free_gpu_memory()
        print(f"[{stack}] image {image.shape} loaded {t_load:.1f}s, {method} gradient {time.time() - t0:.1f}s")
        # Gradient noise per z from the common reference mask, so every mask of
        # this stack is judged against the same resolvability threshold
        noise_sigma_z = bam.estimate_gradient_noise_per_z(gradient, tifffile.imread(e["reference"]), spacing)

        for key, mask_path in todo.items():
            model, inp = key.rsplit("_", 1)
            t0 = time.time()
            wait_for_memory(args.min_free_gb * 0.5, f"{stack} {key}")
            mask = tifffile.imread(mask_path).astype(np.int32)
            if not (out / f"{key}_normal_offset.csv").exists():
                no = bam.compute_normal_offset_metrics(
                    gradient, mask, spacing, noise_sigma_z=noise_sigma_z, seed=args.seed,
                    search_um=args.search_um
                )
                no.to_csv(out / f"{key}_normal_offset.csv", index=False)
                print(
                    f"[{stack}] {key}: normal offsets for {len(no)} objects, median |offset| "
                    f"{no.no_abs_offset_median_um.median():.3f} um, {time.time() - t0:.1f}s"
                )
            if args.offsets_only or (out / f"{key}.csv").exists():
                continue
            np.random.seed(args.seed)
            result = bam.compute_boundary_alignment(
                image=image,
                mask=mask,
                spacing=spacing,
                extended=True,
                use_gpu=args.gpu,
                source_image=e[args.image],
                source_mask=mask_path,
                gradient_method=method,
                normalization_region="dilated",
                gradient_mag=gradient,
            )
            df = result.to_dataframe(voxel_spacing=spacing)
            df.insert(0, "input", inp)
            df.insert(0, "model", model)
            df.insert(0, "channel", channel)
            df.insert(0, "group", group)
            df.insert(0, "stack", stack)
            df["global_alignment_score"] = result.global_alignment_score
            df["global_percentile_rank"] = result.global_percentile_rank
            df["z_attenuation_slope"] = result.z_attenuation_slope
            df["z_attenuation_r2"] = result.z_attenuation_r2
            df.to_csv(args.out_dir / stack / f"{key}.csv", index=False)
            print(
                f"[{stack}] {key}: {len(result.label_ids)} objects, "
                f"global score {result.global_alignment_score:.3f}, {time.time() - t0:.1f}s"
            )
            del mask, result
        del image, gradient

    # Per-run summary table (mean / median of each metric per stack x method)
    frames = [pd.read_csv(p) for p in sorted(args.out_dir.glob("*/*.csv")) if not p.name.endswith("_normal_offset.csv")]
    if frames:
        allobj = pd.concat(frames, ignore_index=True)
        cols = [c for c in SUMMARY_COLS if c in allobj.columns]
        keys = ["stack", "group", "channel", "model", "input"]
        summary = allobj.groupby(keys)[cols].agg(["mean", "median"])
        summary.columns = [f"{a}_{b}" for a, b in summary.columns]
        summary["n_objects"] = allobj.groupby(keys).size()
        summary["frac_score_gt_1"] = allobj.assign(g=allobj["alignment_score"] > 1).groupby(keys)["g"].mean()
        glob_cols = ["global_alignment_score", "global_percentile_rank", "z_attenuation_slope", "z_attenuation_r2"]
        summary = summary.join(allobj.groupby(keys)[glob_cols].first())
        summary.reset_index().to_csv(args.out_dir / "summary_by_stack_method.csv", index=False)
        print(f"Summary written: {args.out_dir / 'summary_by_stack_method.csv'}")


if __name__ == "__main__":
    main()
