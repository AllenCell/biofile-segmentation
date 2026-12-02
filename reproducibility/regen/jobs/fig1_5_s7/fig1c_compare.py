"""Post step of route fig1c_classify: Figure 1 panel C's masks and phenotype predictions from the Beaker run beside the
published ones (F:\\CAAX_FineTuning, the 2.30.1 segmentation and 2.31.0 features/classification runs), read from their
archive copies in the VAST archive (../../../common/repro_settings.env), or from --published, a local copy of the
published project.

    python -I fig1c_compare.py <run folder> <out folder> [--published <published project>]

<run folder> is a project folder (the route's delivered local copy, or the published project itself for the dry run,
which must give identical everything). For scenes S0 and S8 (the two the figure draws):

  * masks: segmented/BROffsetCorrected_AttenuationCorrected_Denoised_Crop_3d_flows/<scene>/<scene>_C{0,1}_T0001_cp_masks.tif
    (C1 nuclei, C0 cells) against the published masks with regen_main/beaker/tools/cmp_masks.py's label_stats:
    object counts, one-to-one IoU > 0.5 matches, mean IoU, foreground Dice, owner-changed voxels -> masks.tsv;
  * predictions: classification/predictions.csv rows of the two scenes (one per cell label; nuclei_by_cell gives a
    nucleus its cell's id): class counts per scene, and for cells matched one-to-one (IoU > 0.5) the share whose
    predicted class is the same -> predictions.tsv, class_counts.tsv.

Masks from another build (2.30.1 Windows against the release on an L40S) are not expected to be voxel-identical;
the numbers say how far they are. Writes summary.json. Exit 0 if every mask and prediction is identical, else 1.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "regen_main/beaker/tools"))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "common"))
import repro_settings  # noqa: E402
from cmp_masks import label_stats  # noqa: E402

PUBLISHED = "F:\\CAAX_FineTuning"  # the published project, as the runs' records name it

SCENES = ["3500008161_20251118_Nikon1_25.23_40.6_S0", "3500008161_20251118_Nikon1_25.23_40.6_S8"]
SEG = "segmented/BROffsetCorrected_AttenuationCorrected_Denoised_Crop_3d_flows"
CHANNELS = {"C1": "nuclei", "C0": "cells"}


def matches(x: np.ndarray, y: np.ndarray) -> dict[int, int]:
    """y label -> x label for the one-to-one IoU > 0.5 pairs."""
    x, y = x.ravel(), y.ravel()
    both = (x > 0) & (y > 0)
    pairs, inter = np.unique(np.stack([x[both], y[both]]).astype(np.int64), axis=1, return_counts=True)
    sx, sy = np.bincount(x.astype(np.intp)), np.bincount(y.astype(np.intp))
    iou = inter / (sx[pairs[0]] + sy[pairs[1]] - inter)
    keep = iou > 0.5
    return {int(b): int(a) for a, b in zip(pairs[0][keep], pairs[1][keep], strict=True)}


def predictions(path: Path) -> dict[tuple[str, int], str]:
    if not path.exists():
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        return {(r["scene_id"], int(r["object_id"])): r["predicted_class"] for r in csv.DictReader(f)
                if r["scene_id"] in SCENES}  # fmt: skip


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--published", type=Path, default=None, help="default: the archive copies of F:\\CAAX_FineTuning")
    a = ap.parse_args()

    def published(rel: str) -> Path:
        return a.published / rel if a.published else repro_settings.to_vast(f"{PUBLISHED}\\{rel}")

    a.out.mkdir(parents=True, exist_ok=True)
    rows, nuc_map, identical = [], {}, True
    for scene in SCENES:
        for ch, what in CHANNELS.items():
            name = f"{scene}/{scene}_{ch}_T0001_cp_masks.tif"
            pa, pb = published(f"{SEG}/{name}"), a.run / SEG / name
            row = dict(scene=scene[-2:].lstrip("_"), channel=ch, objects=what)
            if not pb.exists():
                row["status"] = "missing in the run"
                identical = False
                rows.append(row)
                continue
            x, y = tifffile.imread(pa), tifffile.imread(pb)
            row.update(label_stats(x, y), byte_identical=pa.read_bytes() == pb.read_bytes())
            identical &= row["differing_voxels"] == 0
            if ch == "C0":  # predictions.csv has one row per cell label (385 S8, 332 S0; nuclei share them)
                nuc_map[scene] = matches(x, y)
            rows.append(row)
            print(row, flush=True)
    with open(a.out / "masks.tsv", "w", newline="") as f:
        cols = list(dict.fromkeys(k for r in rows for k in r))
        w = csv.DictWriter(f, fieldnames=cols, delimiter="\t")
        w.writeheader()
        w.writerows(rows)

    pub = predictions(published("classification/predictions.csv"))
    new = predictions(a.run / "classification/predictions.csv")
    counts, agree = [], []
    for scene in SCENES:
        cp = Counter(v for (s, _), v in pub.items() if s == scene)
        cn = Counter(v for (s, _), v in new.items() if s == scene)
        for cls in sorted(set(cp) | set(cn)):
            counts.append(dict(scene=scene, cls=cls, published=cp.get(cls, 0), rerun=cn.get(cls, 0)))
        m = nuc_map.get(scene, {})
        pairs = [(pub.get((scene, a_id)), new.get((scene, b_id))) for b_id, a_id in m.items()]
        pairs = [(p, q) for p, q in pairs if p is not None and q is not None]
        agree.append(dict(scene=scene, published_rows=sum(cp.values()), rerun_rows=sum(cn.values()),
                          matched_cells=len(m), matched_with_both_predictions=len(pairs),
                          same_class=sum(p == q for p, q in pairs),
                          same_class_frac=(sum(p == q for p, q in pairs) / len(pairs)) if pairs else None))  # fmt: skip
        identical &= pairs != [] and all(p == q for p, q in pairs) and sum(cp.values()) == sum(cn.values())
    for name, table in (("class_counts.tsv", counts), ("predictions.tsv", agree)):
        with open(a.out / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(table[0]), delimiter="\t")
            w.writeheader()
            w.writerows(table)
    summary = dict(
        run=str(a.run), published=str(a.published or PUBLISHED), masks=rows, predictions=agree, identical=identical
    )
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1, default=str) + "\n")
    for r in agree:
        print(r)
    print("identical" if identical else "DIFFERS (see masks.tsv, predictions.tsv)")
    return 0 if identical else 1


if __name__ == "__main__":
    sys.exit(main())
