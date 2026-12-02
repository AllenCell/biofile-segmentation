"""Which Figure 2 ROIs does #825's dim-edge growth change? (CPU only; reads F: read-only.)

For every (scene, input) whose published run used the automatic ROI, take the box the PUBLISHED run logged
("ROI detected: (...)" after "Loading nuclei channel from override: <input>" in the job's logs/inference.log; the
box must be the same for all four models), load the input, downsample it with the tree's own resize_volume (as
run_segmentation does before ROI detection), and apply the tree's roi_detection._extend_bounds_for_dim_edges, the
only change #825 made to detect_roi_smart's result. changed=True means main with seg_roi_extend_dim_edges=True
(the default) crops a different network input for every model of that scene and input; with False (#857) the
detector returns the published box. Same method as regen_main/fig3/predict_roi.py.

  cd <tree> && CUDA_VISIBLE_DEVICES= PYTHONPATH=<tree> python -B roi_census.py --tree <tree> --out roi_census.csv
"""

import argparse
import csv
import re
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

CASES = Path("/mnt/d/BFS_repro_main_20261027/republish/fig2/cases.csv")


def win_to_wsl(p):
    p = p.strip().replace("\\", "/")
    return "/mnt/" + p[0].lower() + p[2:] if len(p) > 2 and p[1] == ":" else p


def published_box(case):
    log = Path(case["published_mask"]).parents[2] / "logs" / "inference.log"
    want = case["input_path"]
    boxes, current = [], None
    for line in log.read_text(errors="replace").splitlines():
        m = re.search(r"Loading nuclei channel from override: (.+)$", line)
        if m:
            current = win_to_wsl(m.group(1))
            continue
        m = re.search(r"ROI detected: \((\d+), (\d+), (\d+), (\d+), (\d+), (\d+)\)", line)
        if m and current == want:
            boxes.append(tuple(int(v) for v in m.groups()))
            current = None
    assert len(set(boxes)) == 1, (case["case_id"], log, boxes)
    return boxes[0]


def one(job):
    (rec, cond, path, downsample), box = job
    import numpy as np
    import tifffile

    from bfs2.segmentation import roi_detection
    from bfs2.segmentation.orchestrator import resize_volume

    vol = resize_volume(tifffile.imread(path, maxworkers=4), downsample)
    assert isinstance(vol, np.ndarray)
    grown = tuple(int(v) for v in roi_detection._extend_bounds_for_dim_edges(vol, *box))

    def size(b):
        return (b[1] - b[0]) * (b[3] - b[2]) * (b[5] - b[4])

    return dict(
        record=rec,
        input=cond,
        downsampled_shape="x".join(map(str, vol.shape)),
        published_roi=list(box),
        roi_if_extended=list(grown),
        changed_by_825=grown != box,
        roi_volume_ratio=round(size(grown) / size(box), 4),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    import bfs2

    assert bfs2.__file__.startswith(a.tree), (bfs2.__file__, a.tree)
    groups = defaultdict(list)
    for c in csv.DictReader(open(CASES, newline="")):
        p = {r["Parameter"]: r["Value"] for r in csv.DictReader(open(c["published_params_csv"], encoding="utf-8-sig"))}
        if p["seg_roi_enable"].lower() != "true":
            continue
        groups[(c["record"], c["input"], c["input_path"], int(p.get("seg_downsample", "2") or 2))].append(
            c
        )
    jobs = []
    for key, cases in sorted(groups.items()):
        boxes = {published_box(c) for c in cases}
        assert len(boxes) == 1, (key, boxes)
        jobs.append((key, boxes.pop()))
    print(len(jobs), "(scene, input) pairs with the automatic ROI", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(one, jobs))
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    ch = [r for r in rows if r["changed_by_825"]]
    print(f"{len(ch)} of {len(rows)} (scene, input) ROIs change with the #825 growth on (default)")
    for r in ch:
        print(r["record"], r["input"], r["published_roi"], "->", r["roi_if_extended"], r["roi_volume_ratio"])


if __name__ == "__main__":
    main()
