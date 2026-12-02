"""Compare the denoise determinism arms pairwise: selfcal recast components and denoised T0102 voxels."""

import json
import sys
from pathlib import Path

import numpy as np
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "common"))
import repro_settings  # noqa: E402

O = Path(sys.argv[1])
F = "stitched_with_metadata_S0/stitched_with_metadata_S0_C1_T0102.tif"
OTHER = {
    "v2_run": Path(
        "/mnt/d/BFS_repro_main_20261027/republish_v5/fig5_from_raw_v2/preprocessed/FixedOffsetCorrected_AttenuationCorrected_Denoised_Crop"
    ),
    "probe_b": Path(
        "/tmp/claude-1000/-mnt-c-dev-BFS-main-local-github-runners-BFS/d7f6cf80-576c-483d-99a9-c2f6ade0f65d/scratchpad/zatt_wf/denoise-probe/out/b"
    ),
    "published": repro_settings.to_vast(
        "/mnt/f/Lattice_20260626_AICS61_H2B_2.34_3.13/preprocessed/FixedOffsetCorrected_AttenuationCorrected_Denoised_Crop"
    ),
}
arms = {p.name: p for p in sorted(O.iterdir()) if (p / F).is_file()}
arms.update(OTHER)
cache = {}


def vol(name):
    if name not in cache:
        cache[name] = tifffile.imread(arms[name] / F).astype(np.int32)
    return cache[name]


def recast(name):
    p = arms[name] / "stitched_with_metadata_S0" / "selfcal_recast.json"
    if not p.is_file():
        p = arms[name] / "selfcal_recast.json"
    return json.loads(p.read_text())["1"]["components"] if p.is_file() else None


PAIRS = [
    ("eager_bench_a", "eager_bench_b", "eager, cudnn.benchmark on: two processes, GPU 0"),
    ("eager_bench_a", "eager_bench_gpu1", "eager, cudnn.benchmark on: GPU 0 vs GPU 1"),
    ("eager_nobench_a", "eager_nobench_b", "eager, cudnn.benchmark off: two processes, GPU 0"),
    ("eager_bench_a", "eager_nobench_a", "eager: benchmark on vs off"),
    ("trt_build", "trt_reuse", "TensorRT: same plan, two processes"),
    ("trt_build", "trt_rebuild", "TensorRT: two independently built plans"),
    ("eager_bench_a", "trt_build", "eager bf16 vs TensorRT"),
    ("eager_bench_a", "v2_run", "this test vs the fig5_from_raw_v2 run"),
    ("eager_bench_a", "probe_b", "this test vs probe b (2026-11-09 00:47)"),
    ("v2_run", "probe_b", "fig5_from_raw_v2 vs probe b"),
    ("eager_bench_a", "published", "this test vs published (2026-09-11, native Windows)"),
]
print(f"arms found: {', '.join(arms)}")
for a, b, what in PAIRS:
    if a not in arms or b not in arms:
        print(f"{what}: missing {a if a not in arms else b}")
        continue
    ra, rb = recast(a), recast(b)
    same_recast = ra is not None and ra == rb
    d = np.abs(vol(a) - vol(b))
    print(
        f"{what}\n    {a} vs {b}: recast identical {same_recast}"
        + (f" (out_max {ra[2]:.7f} vs {rb[2]:.7f})" if ra and rb else "")
        + f"; voxels identical {np.mean(d == 0):.6f}, |d| mean {d.mean():.3f}, p99 {np.percentile(d, 99):.0f}, max {d.max()}",
        flush=True,
    )
