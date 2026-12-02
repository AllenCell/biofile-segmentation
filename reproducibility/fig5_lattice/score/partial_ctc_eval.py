"""Strict CTC division recall on the 39-event partial reference, for a BFS run or a CTC result.

Port of bfs-paper-figures scripts/score_lattice_partial_ctc.py (the source of Figure 5's
"BFS 37/39, HOCT 24/39"), parameterized and extended to CTC result folders (HOCT RES). Only z
planes holding reference markers are read, which is exact for the strict-majority division metric
(no other voxel can enter it). It does not compute TRA/DET/BIO: the reference is partial.

    # BFS run (tracked masks + tracking_data.json; fiducial tracks are left out of the lineage)
    python score/partial_ctc_eval.py --gt <ctc_gt_partial> --bfs-run <run>/stitched_with_metadata_S0 --out <dir>
    # CTC result folder (maskTTT.tif + res_track.txt), e.g. the bead-filtered HOCT RES
    python score/partial_ctc_eval.py --gt <ctc_gt_partial> --ctc-res <lattice_hoct>/beadfilt/hoct/RES --out <dir>

--official checks every tolerance against py-ctcmetrics' raw_division_metrics (bfs2 env).
--gt is the folder build_partial_gt.py writes (TRA/man_trackFFF.tif, TRA/man_track.txt, events.json).
Writes marker_overlaps.csv, reference_lineage.txt, prediction_lineage.txt, division_scores.csv,
division_matches.csv and receipt.json into --out. Frames: F = T - first_tp (T100 -> 000).
"""

import argparse
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parent))

# Import bfs2 from the BFS checkout that contains this package (not whatever the editable install points at).
_REPO = Path(__file__).resolve().parents[3]
if (_REPO / "bfs2").is_dir():
    sys.path.insert(0, str(_REPO))
from fig5_lib import division_scores  # noqa: E402


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def bfs_prediction(run, first_tp):
    """CTC lineage of a BFS run via bfs2's own exporter; mask value = track id."""
    from bfs2.tracking.ctc_export import build_ctc_lineage

    raw = json.loads((run / "tracking_data.json").read_text())
    fid = run / "fiducials.csv"
    beads = set(pd.read_csv(fid).track_id.astype(int)) if fid.exists() else set()
    tracks = {
        int(tid): [
            SimpleNamespace(timepoint=int(e["timepoint"]) - first_tp, label_id=int(tid), parent_id=e["parent_id"])
            for e in values
        ]
        for tid, values in raw["tracks"].items()
        if values and int(tid) not in beads
    }
    node_map, prediction = build_ctc_lineage(tracks)
    masks = {int(re.search(r"_T(\d+)_tracked", p.name).group(1)) - first_tp: p for p in run.glob("*_tracked.tif")}
    return node_map, np.asarray(prediction, dtype=int), masks, beads


def ctc_prediction(res):
    prediction = np.loadtxt(res / "res_track.txt", dtype=int, ndmin=2)
    masks = {int(p.stem[4:]): p for p in res.glob("mask*.tif")}
    return None, prediction, masks, set()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", type=Path, required=True)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--bfs-run", type=Path)
    src.add_argument("--ctc-res", type=Path)
    ap.add_argument("--first-tp", type=int, default=100)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--official", action="store_true", help="cross-check with py-ctcmetrics raw_division_metrics")
    a = ap.parse_args()
    if a.bfs_run:
        node_map, prediction, masks, beads = bfs_prediction(a.bfs_run, a.first_tp)
    else:
        node_map, prediction, masks, beads = ctc_prediction(a.ctc_res)
    events = json.loads((a.gt / "events.json").read_text())["events"]
    reference = np.loadtxt(a.gt / "TRA" / "man_track.txt", dtype=int)
    planes = defaultdict(set)
    for e in events:
        f = e["t"] - a.first_tp
        for frame, coords in [(f, e["mc"])] + [(f + 1, c) for c in e["dcs"]]:
            z = round(coords[0])
            planes[frame].update(range(z - 3, z + 4))
    rows, inputs = [], []
    for frame, zs in sorted(planes.items()):
        gt_path = a.gt / "TRA" / f"man_track{frame:03d}.tif"
        mask_path = masks[frame]
        counts = defaultdict(lambda: defaultdict(int))
        with tifffile.TiffFile(gt_path) as gt, tifffile.TiffFile(mask_path) as mask:
            if gt.series[0].shape != mask.series[0].shape:
                raise ValueError(f"frame {frame}: GT {gt.series[0].shape} vs result {mask.series[0].shape}")
            for z in sorted(zs):
                g = gt.pages[z].asarray()
                fg = g > 0
                if not fg.any():
                    continue
                r = mask.pages[z].asarray()[fg]
                labels = g[fg]
                for label in np.unique(labels):
                    values, n = np.unique(r[labels == label], return_counts=True)
                    for value, count in zip(values, n, strict=True):
                        if node_map is None:
                            mapped = int(value)
                        else:
                            mapped = node_map.get((frame, int(value)), 0)
                            if value and mapped == 0 and int(value) not in beads:
                                raise ValueError(f"Mask label absent from tracking JSON: frame {frame}, label {value}")
                        counts[int(label)][mapped] += int(count)
        for label, overlaps in sorted(counts.items()):
            total = sum(overlaps.values())
            for result, n in sorted(overlaps.items()):
                rows.append(
                    dict(
                        frame=frame,
                        timepoint=frame + a.first_tp,
                        reference_label=label,
                        result_label=result,
                        overlap_voxels=n,
                        reference_voxels=total,
                    )
                )
        for role, path in (("reference_mask", gt_path), ("prediction_mask", mask_path)):
            inputs.append(dict(role=role, path=str(path), sha256=sha(path)))
        print(f"T{frame + a.first_tp}: marker overlaps done", flush=True)
    overlaps = pd.DataFrame(rows)
    n_markers = sum(1 + len(e["dcs"]) for e in events)
    if len(overlaps.groupby(["frame", "reference_label"])) != n_markers:
        raise ValueError("Not every reference marker was found in its frame")
    scores, details = division_scores(overlaps, reference, prediction)
    official = []
    if a.official:
        from ctc_metrics.metrics.biological.bc import raw_division_metrics

        n_frames = max(masks) + 1
        mapped_ref, mapped_comp = [[] for _ in range(n_frames)], [[] for _ in range(n_frames)]
        for (f, lab), group in overlaps.groupby(["frame", "reference_label"]):
            hits = group[(group.result_label > 0) & (2 * group.overlap_voxels > group.reference_voxels)]
            if len(hits):
                mapped_ref[int(f)].append(int(lab))
                mapped_comp[int(f)].append(int(hits.result_label.iloc[0]))
        for row in scores.itertuples():
            tp, fp, fn = raw_division_metrics(np.array(prediction), reference, mapped_ref, mapped_comp, row.tolerance)
            if (int(tp), int(fn)) != (row.passed, row.missed):
                raise ValueError(f"Portable division score differs from py-ctcmetrics at tolerance {row.tolerance}")
            official.append(dict(tolerance=row.tolerance, tp=int(tp), fp=int(fp), fn=int(fn)))
    a.out.mkdir(parents=True, exist_ok=True)
    np.savetxt(a.out / "reference_lineage.txt", reference, fmt="%d")
    np.savetxt(a.out / "prediction_lineage.txt", prediction, fmt="%d")
    overlaps.to_csv(a.out / "marker_overlaps.csv", index=False)
    scores.to_csv(a.out / "division_scores.csv", index=False)
    details.to_csv(a.out / "division_matches.csv", index=False)
    (a.out / "receipt.json").write_text(
        json.dumps(
            dict(
                source=str(a.bfs_run or a.ctc_res),
                gt=str(a.gt),
                official_metrics=official,
                excluded_fiducial_tracks=sorted(beads),
                inputs=inputs,
            ),
            indent=1,
        )
        + "\n"
    )
    print(scores.to_string(index=False))


if __name__ == "__main__":
    main()
