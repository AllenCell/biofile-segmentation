"""Export a bead-filtered tracking_data.json to a CTC result folder (port of work/lathoct/filt_to_ctc.py).

Masks: the arm's own label masks -- HOCT's RES/maskFFF.tif (--kind hoct) or a BFS run's
*_tracked.tif (--kind bfs); a node is (t, mask_label). A node whose label has no voxels in its mask
(painted over by another track) gets a radius-2 cube at its centroid so the CTC validator accepts
the lineage; the lineage itself is unchanged. Needed only for the full py-ctcmetrics evaluation
(ctc_partial_eval.py); partial_ctc_eval.py reads HOCT's RES directly.

    python score/filt_to_ctc.py --filtered beadfilt/hoct --kind hoct --masks <lattice_hoct>/hoct/RES --out beadfilt/hoct/RES
"""

import argparse
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import tifffile

_REPO = Path(__file__).resolve().parents[3]
if (_REPO / "bfs2").is_dir():
    sys.path.insert(0, str(_REPO))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--filtered", type=Path, required=True, help="bead_filter.py output dir")
    ap.add_argument("--kind", choices=["hoct", "bfs"], required=True)
    ap.add_argument("--masks", type=Path, required=True, help="hoct: RES folder; bfs: run's stitched_with_metadata_S0")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--first-tp", type=int, default=100)
    ap.add_argument("--n", type=int, default=200)
    a = ap.parse_args()
    import bfs2
    from bfs2.tracking.ctc_export import write_ctc_results

    print(bfs2.__file__)
    tj = json.loads((a.filtered / "stitched_with_metadata_S0" / "tracking_data.json").read_text())["tracks"]
    tracks = {
        int(t): [
            SimpleNamespace(
                timepoint=int(e["timepoint"]) - a.first_tp, label_id=int(e["mask_label"]), parent_id=e["parent_id"]
            )
            for e in v
        ]
        for t, v in tj.items()
    }
    if a.kind == "hoct":
        mp = {t: a.masks / f"mask{t:03d}.tif" for t in range(a.n)}
    else:
        mp = {
            int(re.search(r"_T(\d+)_tracked", p.name).group(1)) - a.first_tp: p for p in a.masks.glob("*_tracked.tif")
        }
    cent = {}
    for v in tj.values():
        for e in v:
            cent.setdefault(int(e["timepoint"]) - a.first_tp, []).append((int(e["mask_label"]), e["centroid"]))
    patched = []

    def load_mask(t):
        m = tifffile.imread(mp[t])
        present = set(np.flatnonzero(np.bincount(m.ravel())).tolist())
        for lab, c in cent.get(t, []):
            if lab not in present:
                z, y, x = (int(round(v)) for v in c)
                m[z - 2 : z + 3, y - 2 : y + 3, x - 2 : x + 3] = lab
                patched.append((t + a.first_tp, lab))
        return m

    write_ctc_results(tracks, load_mask, a.n, a.out)
    print("patched", patched)


if __name__ == "__main__":
    main()
