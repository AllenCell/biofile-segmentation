"""Figure S10 C from the Beaker arms: the published comparison, recomputed, beside the published table.

    python -I s10c_compare.py --dntest <s10c_denoise copy>/s10c/repro_dntest --segtest <s10c_segment copy>/s10c/repro_segtest
                              --out <folder> [--published <comparisons.csv>]

The same voxelwise comparisons as bfs-paper-figures scripts/stage_trt_reproducibility.py (which made the published
trt_reproducibility_2026-10-22/comparisons.csv from the 2026-10-13 arms), on the arms s10c_trt.sh ran: three
Liberali frames per arm, denoise arms a-g (C0 of FixedOffsetCorrected_Denoised_Crop) and segmentation arms s1-s4
(FixedOffsetCorrected_Crop_3d_flows masks). Writes <out>/comparisons.csv (the published columns) and
<out>/summary.md, which puts each condition's changed voxels beside the published ones.

What must hold, as in the published table: "Same saved engine", "Timing-cache replay" and "Strict cache replay" change
0 voxels (exit 1 otherwise). What is reported, not required: a fresh engine's changes (published 7.92-8.15 M denoised
voxels per frame and 1-3 label voxels; a fresh TensorRT build on another GPU picks other kernels, so the count is
expected to differ and may be 0), and the published arm outputs' hashes against these (another GPU and TensorRT
build: not expected to match). Needs numpy, pandas, tifffile.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "common"))
import repro_settings  # noqa: E402

PUBLISHED = repro_settings.figrepo() / "data/trt_reproducibility_2026-10-22/comparisons.csv"  # FIGREPO_COMMIT
COMPARISONS = {
    "denoise": [
        ("a", "b", "Same saved engine"),
        ("a", "c", "Fresh engine"),
        ("c", "d", "Fresh engine"),
        ("d", "e", "Timing-cache replay"),
        ("d", "f", "Timing-cache replay"),
        ("d", "g", "Strict cache replay"),
    ],
    "segmentation": [
        ("s1", "s2", "Fresh engine"),
        ("s2", "s3", "Timing-cache replay"),
        ("s2", "s4", "Strict cache replay"),
    ],
}
SUBDIR = {
    "denoise": "preprocessed/FixedOffsetCorrected_Denoised_Crop/fused.ome_S0",
    "segmentation": "segmented/FixedOffsetCorrected_Crop_3d_flows/fused.ome_S0",
}
EXACT = ["Same saved engine", "Timing-cache replay", "Strict cache replay"]


def frames(arm_dir: Path, stage: str) -> list[Path]:
    d = arm_dir / SUBDIR[stage]
    pat = "*_C0_T000[123]_cp_masks.tif" if stage == "segmentation" else "*_C0_T000[123].tif"
    files = sorted(d.glob(pat))
    if len(files) != 3:
        raise SystemExit(f"{d}: {len(files)} frames matching {pat}, expected 3")
    return files


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dntest", type=Path, required=True)
    ap.add_argument("--segtest", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--published", type=Path, default=PUBLISHED)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for stage, root in (("denoise", a.dntest), ("segmentation", a.segtest)):
        arrays = {}
        for arm in sorted({x for pair in COMPARISONS[stage] for x in pair[:2]}):
            files = frames(root / arm, stage)
            arrays[arm] = [tifffile.imread(p) for p in files]
            log = (root / arm / "run.log").read_text(errors="replace")
            if arm in ("s3", "s4") and "saved TensorRT timing cache" not in log:  # as the published staging script
                raise SystemExit(f"{root / arm}/run.log has no timing-cache replay line")
            for i, x in enumerate(arrays[arm]):
                rows.append(
                    {
                        "stage": stage,
                        "kind": "output",
                        "arm": arm,
                        "timepoint": i + 1,
                        "array_sha256": hashlib.sha256(x.tobytes()).hexdigest(),
                        "objects": int(np.count_nonzero(np.unique(x))) if stage == "segmentation" else None,
                    }
                )
        for base, arm, cond in COMPARISONS[stage]:
            for i, (x, y) in enumerate(zip(arrays[base], arrays[arm], strict=True)):
                assert x.shape == y.shape and x.dtype == y.dtype, (base, arm, x.shape, y.shape, x.dtype, y.dtype)
                r = {
                    "stage": stage,
                    "kind": "comparison",
                    "arm": arm,
                    "baseline": base,
                    "condition": cond,
                    "timepoint": i + 1,
                    "changed_voxels": int(np.count_nonzero(x != y)),
                    "voxels": int(x.size),
                    "changed_percent": 100 * float(np.mean(x != y)),
                }
                if stage == "denoise":
                    r["max_abs_difference"] = int(np.abs(x.astype("int64") - y.astype("int64")).max())
                else:
                    r["foreground_changed_voxels"] = int(np.count_nonzero((x > 0) != (y > 0)))
                    r["baseline_objects"] = int(np.count_nonzero(np.unique(x)))
                    r["objects"] = int(np.count_nonzero(np.unique(y)))
                rows.append(r)
    pub = pd.read_csv(a.published)
    cols = list(pub.columns)
    table = pd.DataFrame(rows).reindex(columns=cols)
    table.to_csv(a.out / "comparisons.csv", index=False)
    cmp = table[table.kind == "comparison"]
    pc = pub[pub.kind == "comparison"]
    key = ["stage", "arm", "baseline", "condition", "timepoint"]
    both = cmp.merge(pc, on=key, how="outer", suffixes=("_beaker", "_published"), indicator=True)
    both.to_csv(a.out / "beside_published.csv", index=False)
    bad = cmp[cmp.condition.isin(EXACT) & (cmp.changed_voxels != 0)]
    outs = table[table.kind == "output"].merge(
        pub[pub.kind == "output"], on=["stage", "arm", "timepoint"], suffixes=("_beaker", "_published")
    )
    same_hash = int((outs.array_sha256_beaker == outs.array_sha256_published).sum())
    md = ["# Figure S10 C on Beaker: TensorRT rebuild reproducibility", ""]
    md += [f"- denoise arms: `{a.dntest}`", f"- segmentation arms: `{a.segtest}`", f"- published: `{a.published}`", ""]
    md += [
        "| stage | arm vs baseline | condition | changed voxels per frame (Beaker) | published |",
        "|---|---|---|---|---|",
    ]
    for (stage, arm, base, cond), g in both.groupby(["stage", "arm", "baseline", "condition"], sort=False):
        md.append(
            f"| {stage} | {arm} vs {base} | {cond} | "
            f"{', '.join(str(int(v)) for v in g.changed_voxels_beaker.dropna())} | "
            f"{', '.join(str(int(v)) for v in g.changed_voxels_published.dropna())} |"
        )
    md += [
        "",
        f"- exact conditions ({', '.join(EXACT)}): "
        + (
            "**all 0 changed voxels, as published**"
            if bad.empty
            else f"**{len(bad)} frame(s) changed**: {bad[key].values.tolist()}"
        ),
        f"- output arrays byte-identical to the published arms': {same_hash}/{len(outs)} (another GPU and TensorRT"
        " build: not expected)",
    ]
    (a.out / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return 0 if bad.empty else 1


if __name__ == "__main__":
    sys.exit(main())
