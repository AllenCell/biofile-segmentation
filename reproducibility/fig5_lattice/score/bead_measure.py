"""p99 intensity of every small (<600 um3) detection of one run, with BFS's own helper.

Port of work/lathoct/bead_measure.py with the image folder, mask folder and output as arguments.
The mask label of a detection is its CTC label (hoct: RES/maskFFF.tif) or its track id (bfs:
*_tracked.tif in the run folder). Output: {"tp:label": p99}, the input of bead_filter.py.

    python score/bead_measure.py --run <lattice_hoct>/hoct/conv --kind hoct --masks <lattice_hoct>/hoct/RES \
        --images <Denoised_Crop>/stitched_with_metadata_S0 --out beads/hoct_p99.json
"""

import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

_REPO = Path(__file__).resolve().parents[3]
if (_REPO / "bfs2").is_dir():
    sys.path.insert(0, str(_REPO))

V3 = 0.14499219272808386**3


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True, help="dir holding stitched_with_metadata_S0/tracking_data.json")
    ap.add_argument("--kind", choices=["hoct", "bfs"], required=True)
    ap.add_argument("--masks", type=Path, default=None, help="hoct: CTC RES folder")
    ap.add_argument(
        "--images", type=Path, required=True, help="denoised image folder (stitched_with_metadata_S0_C1_TNNNN.tif)"
    )
    ap.add_argument("--first-tp", type=int, default=100)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    import bfs2
    from bfs2.tracking.bead_filter import label_percentiles

    print(bfs2.__file__, flush=True)
    tr = json.loads((a.run / "stitched_with_metadata_S0" / "tracking_data.json").read_text())["tracks"]
    if a.kind == "hoct":
        mask_for = {p_t: a.masks / f"mask{p_t - a.first_tp:03d}.tif" for p_t in range(a.first_tp, a.first_tp + 1000)}
    else:
        g = a.run / "stitched_with_metadata_S0"
        mask_for = {int(re.search(r"_T(\d+)_tracked", p.name).group(1)): p for p in g.glob("*_tracked.tif")}
    by_tp = {}
    for tid, v in tr.items():
        for d in v:
            if d["area"] * V3 < 600:
                lab = int(d["label_id"]) if a.kind == "hoct" else int(tid)
                by_tp.setdefault(int(d["timepoint"]), {})[lab] = (tuple(d["centroid"][:3]), int(d["area"]))

    def one(tp):
        return tp, label_percentiles(mask_for[tp], a.images / f"stitched_with_metadata_S0_C1_T{tp:04d}.tif", by_tp[tp])

    out = {}
    with ThreadPoolExecutor(a.workers) as ex:
        for i, (tp, r) in enumerate(ex.map(one, sorted(by_tp))):
            out.update({f"{tp}:{lab}": v for lab, v in r.items()})
            if i % 20 == 0:
                print(tp, len(out), flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out))
    print("DONE", len(out))


if __name__ == "__main__":
    main()
