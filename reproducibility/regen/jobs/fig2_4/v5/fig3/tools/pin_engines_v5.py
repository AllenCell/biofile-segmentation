"""Pin the Figure 3 v5 engines (built by build_engine_v5.py, or by a Figure 2 case for the shared nuclei cpdino).

Writes /mnt/d/BFS_repro_main_20261027/republish_v5/fig3/engines.json in the v4 layout republish_case.py reads
(weights, weights_sha256, engine_dir, plan, plan_sha256, timing, timing_sha256). Refuses a missing plan.
usage: python3 pin_engines_v5.py
"""

import hashlib
import json
import time
from pathlib import Path

DST = Path("/mnt/d/BFS_repro_main_20261027/republish_v5/engines")
GPU_SUB = "trt_engines_NVIDIA_RTX_PRO_5000_Blackwell_sm120"
OUT = Path("/mnt/d/BFS_repro_main_20261027/republish_v5/fig3/engines.json")
MODELS = {  # role -> (weights path, in_channels)
    "nuclei": ("/mnt/c/dev/BFS2_2.30.1_3.13/BFS/models/segmentation_models/nuclei/H2B_3D_compare_cpdino", 1),
    "cell:cpsam": (
        "/mnt/f/CAAX_FineTuning/training/training/CAAX_cell_3D_compare_cpsam/models/models/CAAX_cell_3D_compare_cpsam",
        2,
    ),
    "cell:cpsam_v2": (
        "/mnt/f/CAAX_FineTuning/training/training/CAAX_cell_3D_compare_models/model_cpsam_v2/models/models/CAAX_cell_3D_compare_cpsam_v2",
        2,
    ),
    "cell:cpdino": (
        "/mnt/f/CAAX_FineTuning/training/training/CAAX_cell_3D_compare_cpdino/models/models/CAAX_cell_3D_compare_cpdino",
        2,
    ),
    "cell:cpdino-vitb": (
        "/mnt/f/CAAX_FineTuning/training/training/CAAX_cell_3D_compare_models/model_cpdino-vitb/models/models/CAAX_cell_3D_compare_cpdino-vitb",
        2,
    ),
}
PLAN = {  # plan file names: the v4 names with _v4 -> _v5 (same batch, channels and tile)
    "nuclei": "H2B_3D_compare_cpdino_c1_b32_384x384_fp16_v5.plan",
    "cell:cpsam": "CAAX_cell_3D_compare_cpsam_c2_b32_256x256_fp16_v5.plan",
    "cell:cpsam_v2": "CAAX_cell_3D_compare_cpsam_v2_c2_b32_256x256_fp16_v5.plan",
    "cell:cpdino": "CAAX_cell_3D_compare_cpdino_c2_b32_384x384_fp16_v5.plan",
    "cell:cpdino-vitb": "CAAX_cell_3D_compare_cpdino-vitb_c2_b32_384x384_fp16_v5.plan",
}


def digest(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    record = {"created": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "built_by": "BFS main defadd9e6", "engines": {}}
    for role, (weights, _channels) in MODELS.items():
        wsha = digest(weights)
        folder = DST / Path(weights).name
        side = folder / "weights.sha256"
        if side.exists():
            assert side.read_text().split()[0] == wsha, f"{folder} holds engines of other weights"
        else:
            side.write_text(f"{wsha}  {weights}\n")
        plan = folder / GPU_SUB / PLAN[role]
        timing = plan.with_suffix(".timing")
        assert plan.exists(), f"{role}: {plan} is missing; run build_engine_v5.py --role {role}"
        record["engines"][role] = {
            "weights": weights,
            "weights_sha256": wsha,
            "engine_dir": str(folder),
            "plan": str(plan),
            "plan_sha256": digest(plan),
            "timing": str(timing) if timing.exists() else None,
            "timing_sha256": digest(timing) if timing.exists() else None,
        }
        print(role, record["engines"][role]["plan_sha256"][:16], plan)
    OUT.write_text(json.dumps(record, indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
