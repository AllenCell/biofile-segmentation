"""BFS Data Viewer project for the figure's lineage (build_final_lineage.py output), T1-T_FIG.

    python build_final_viewer_project.py [run] [T_FIG]     (default sweeps/seg/B2_bfs_mitotic_group 600)

Writes <run>/lineage_edits/final/viewer_project/:
  tracked/FixedOffsetCorrected_Crop_3d_flows_tracked/fused.ome_S0/
    tracking_data.json          the run's detections regrouped into the final tracks, BFS convention (parent_id on
                                a daughter's first detection, children_ids on the parent's last); a fragment merged
                                into its nucleus is folded into that nucleus's detection (volumes summed, centroid
                                volume-weighted, merged_object_ids listed), so every track has one nucleus per frame;
                                T1-T6 detections (progenitor block, G_seg_a masks) from the hand tree
    object_id_to_track_id.csv   the final table (every object, including the folded fragments)
    tracking_statistics.csv     the run's rows with track_id remapped, plus T1-T6
    frame_statistics.csv        new / split / lost recomputed from the final tracks
  features/features.parquet     one row per final detection: centroid (voxels, um), volume, founder (1-4, 0 =
                                progenitor block, 5 = does not trace to the progenitor), generation, source
  configs/processing_parameters.csv  the run's, for frame_interval_min
"""

import os
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("CURATION_ROOT") or Path(__file__).resolve().parents[1])  # work root: $CURATION_ROOT, else the folder above this script
RUN = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "sweeps/seg/B2_bfs_mitotic_group")
T_FIG = int(sys.argv[2]) if len(sys.argv) > 2 else 600
NAME = "FixedOffsetCorrected_Crop_3d_flows_tracked"
SRC = RUN / "tracked" / NAME / "fused.ome_S0"
FIN = RUN / "lineage_edits/final"
OUT = FIN / "viewer_project"
DST = OUT / "tracked" / NAME / "fused.ome_S0"
HANDP = ROOT / "sweeps/seg/H4_minv100/lineage_edits/corrected_t400/viewer_project/tracked" / NAME / "fused.ome_S0"
SC = np.array([2.0, 0.26, 0.26])

final = pd.read_csv(FIN / "object_id_to_track_id.csv")
lin = pd.read_csv(FIN / "lineage.csv").set_index("track_id")
run_tracks = json.load(open(SRC / "tracking_data.json"))["tracks"]
det_of = {(int(d["timepoint"]), int(k)): d for k, v in run_tracks.items() for d in v}  # (t, run track) -> detection
hand_tracks = json.load(open(HANDP / "tracking_data.json"))["tracks"]
early_det = {
    (int(d["timepoint"]), int(d["object_id"])): d for v in hand_tracks.values() for d in v if d["timepoint"] < 7
}

tracks: dict[int, list[dict]] = {}
for (tid, t), g in final.groupby(["track_id", "timepoint"]):
    tid, t = int(tid), int(t)
    # the run's own detection where it tracked the frame; the hand tree's for T1-T6 rows the run did not have
    parts = [
        det_of[(t, int(k))] if k >= 0 and (t, int(k)) in det_of else early_det[(t, int(o))]
        for k, o in zip(g.old_track, g.object_id)
    ]
    owner = g[g.absorbed_into.isna()]
    main = parts[list(g.index).index(owner.index[0])] if len(owner) else parts[0]
    vols = np.array([float(p["volume_um3"]) for p in parts])
    cen = np.average(np.array([p["centroid"] for p in parts], float), axis=0, weights=vols)
    d = {
        **{k: v for k, v in main.items() if k not in ("track_id", "parent_id", "children_ids")},
        "timepoint": t,
        "centroid": [float(x) for x in cen],
        "volume_um3": float(vols.sum()),
        "area": int(sum(int(p.get("area", 0)) for p in parts)),
        "track_id": tid,
        "parent_id": None,
        "children_ids": [],
    }
    if len(parts) > 1:
        d["merged_object_ids"] = [int(p["object_id"]) for p in parts]
    tracks.setdefault(tid, []).append(d)
parent = {int(k): (int(v) if v == v else None) for k, v in lin["parent_id"].items()}
for tid, ds in tracks.items():
    ds.sort(key=lambda d: d["timepoint"])
    ds[0]["parent_id"] = parent.get(tid)
for child, p in sorted(parent.items()):
    if p is not None and p in tracks and child in tracks:
        tracks[p][-1]["children_ids"].append(child)

DST.mkdir(parents=True, exist_ok=True)
json.dump(
    {"tracks": {str(t): ds for t, ds in sorted(tracks.items())}, "next_track_id": max(tracks) + 1},
    open(DST / "tracking_data.json", "w"),
)
final.to_csv(DST / "object_id_to_track_id.csv", index=False)

# tracking statistics: the run's rows remapped (one per object), plus T1-T6
ts = pd.read_csv(SRC / "tracking_statistics.csv")
ts = ts[ts.timepoint <= T_FIG]
new_of = {(int(t), int(o)): int(k) for t, o, k in zip(final.timepoint, final.old_track, final.track_id)}
ts["track_id"] = [new_of.get((int(t), int(o)), -1) for t, o in zip(ts.timepoint, ts.track_id)]
early_rows = [
    dict(
        position="fused.ome_S0_C0",
        timepoint=d["timepoint"],
        object_id=d["object_id"],
        track_id=int(k),
        centroid_z=d["centroid"][0],
        centroid_y=d["centroid"][1],
        centroid_x=d["centroid"][2],
        area=d["area"],
        volume_um3=d["volume_um3"],
        units="voxel",
    )
    for k, ds in tracks.items()
    for d in ds
    if d["timepoint"] < 7
]
ts = pd.concat([pd.DataFrame(early_rows), ts], ignore_index=True)
ts.to_csv(DST / "tracking_statistics.csv", index=False)

# frame statistics from the final tracks
start = {k: ds[0]["timepoint"] for k, ds in tracks.items()}
end = {k: ds[-1]["timepoint"] for k, ds in tracks.items()}
divided = {p for p in parent.values() if p is not None}
frames = range(1, T_FIG + 1)
fs = pd.DataFrame(
    dict(
        timepoint=list(frames),
        position="fused.ome_S0_C0",
        total_objects=[sum(1 for ds in tracks.values() for d in ds if d["timepoint"] == t) for t in frames],
        new_object_count=[sum(s == t and parent.get(k) is None for k, s in start.items()) for t in frames],
        split_object_count=[sum(s == t and parent.get(k) is not None for k, s in start.items()) for t in frames],
        lost_object_count=[sum(e == t - 1 and k not in divided for k, e in end.items()) for t in frames],
        merged_object_count=0,
    )
)
fs.to_csv(DST / "frame_statistics.csv", index=False)

rows = []
for tid, ds in tracks.items():
    f = int(lin.loc[tid, "founder"]) if tid in lin.index else 5
    g = int(lin.loc[tid, "generation"]) if tid in lin.index else 0
    src = str(lin.loc[tid, "source"]) if tid in lin.index else "run"
    for d in ds:
        z, y, x = d["centroid"]
        rows.append(
            dict(
                scene_id="fused.ome_S0",
                timepoint=d["timepoint"],
                object_id=d["object_id"],
                track_id=tid,
                centroid_z=z,
                centroid_y=y,
                centroid_x=x,
                centroid_z_um=z * SC[0],
                centroid_y_um=y * SC[1],
                centroid_x_um=x * SC[2],
                volume_um3=d["volume_um3"],
                founder=f,
                generation=g,
                source=src,
                merged_pieces=len(d.get("merged_object_ids", [])) or 1,
            )
        )
feat = pd.DataFrame(rows).sort_values(["timepoint", "object_id"])
(OUT / "features").mkdir(exist_ok=True)
feat.to_parquet(OUT / "features/features.parquet", index=False)
(OUT / "configs").mkdir(exist_ok=True)
(OUT / "configs/processing_parameters.csv").write_bytes((RUN / "configs/processing_parameters.csv").read_bytes())

last = feat[feat.timepoint == T_FIG]
print(
    f"{len(tracks)} tracks, {int(sum(1 for p in parent.values() if p is not None))} daughter tracks; "
    f"{len(feat)} detections T1-T{T_FIG} ({int((feat.merged_pieces > 1).sum())} with merged fragments)"
)
print(f"T{T_FIG}: {len(last)} nuclei, founders {last.founder.value_counts().sort_index().to_dict()} -> {OUT}")
