"""Turn the hand-corrected lineage (H4_minv100 + edits.csv) into a project the BFS Data Viewer can open.

    python build_viewer_project.py [project root]

Reads H4_minv100's tracking output and lineage_edits/corrected_t400/object_id_to_track_id.csv and
writes lineage_edits/corrected_t400/viewer_project/:
  tracked/FixedOffsetCorrected_Crop_3d_flows_tracked/fused.ome_S0/
    tracking_data.json        H4 detections regrouped into the corrected tracks, in BFS's own convention:
                              parent_id on a daughter's first detection, children_ids on the parent's last;
                              plus the hand-assigned T1-T6 progenitor tree (see below), so the 4 founders
                              at T7 hang off one root
    object_id_to_track_id.csv the corrected table plus the T1-T6 rows
    tracking_statistics.csv   H4's rows with track_id remapped (per-track motion columns are H4's)
    frame_statistics.csv      new/lost/split recomputed from the corrected tracks; merge columns are H4's
  features/features.parquet   one row per tracked detection: centroid (voxels and um), volume, founder (1-4,
                              0 = progenitor and its daughters, 5 = orphan), generation, h4_track (-1 = T1-T6)
  configs/processing_parameters.csv  H4's, for frame_interval_min (the Data Viewer's Minutes/Hours units)
No image or mask data is copied; the Data Viewer's plots and lineage panel only need these tables.
"""

import os
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(os.environ.get("CURATION_ROOT") or Path(__file__).resolve().parents[1])
H4 = ROOT / "sweeps/seg/H4_minv100"
RUN = "FixedOffsetCorrected_Crop_3d_flows_tracked"
SRC = H4 / "tracked" / RUN / "fused.ome_S0"
CORR = H4 / "lineage_edits/corrected_t400"
OUT = CORR / "viewer_project"
DST = OUT / "tracked" / RUN / "fused.ome_S0"
SC = np.array([2.0, 0.26, 0.26])

h4 = json.load(open(SRC / "tracking_data.json"))["tracks"]
cor = pd.read_csv(CORR / "object_id_to_track_id.csv")
cor["parent_id"] = pd.to_numeric(cor["parent_id"], errors="coerce").astype("Int64")
key = {(int(r.timepoint), int(r.object_id)): (int(r.track_id), r.parent_id) for r in cor.itertuples()}

tracks: dict[int, list[dict]] = {}
for h4_tid, ds in h4.items():
    for d in ds:
        tid, _ = key[(d["timepoint"], d["object_id"])]
        tracks.setdefault(tid, []).append(
            {**d, "track_id": tid, "parent_id": None, "children_ids": [], "h4_track": int(h4_tid)}
        )
assert sum(map(len, tracks.values())) == len(cor), "detection count changed"
parent = cor.groupby("track_id")["parent_id"].first().dropna().astype(int).to_dict()
for tid, ds in tracks.items():
    ds.sort(key=lambda d: d["timepoint"])
    if tid in parent:
        ds[0]["parent_id"] = parent[tid]

# T1-T6 (a separate acquisition block: 26 z planes instead of 51, interval unknown) were never tracked. They were
# assigned by hand from the C0/C1 images, on the v4 masks (G_seg_a, the same segmentation as T7+). The assignment is
# the graft rows of liberali_curation_annotations.csv, one row per T1-T6 detection, with the evidence for each
# (exploded to lineage_edits/progenitor_graft.csv): node P/X/Y = the progenitor and its two daughters (new tracks),
# node 1-4 = the T7 founder (H4 track) the T6 nucleus becomes, mask_label = its G_seg_a label, parent_node = its mother.
MASKS = ROOT / "sweeps/seg/G_seg_a/segmented/FixedOffsetCorrected_Crop_3d_flows/fused.ome_S0"
GRAFT = pd.read_csv(Path(os.environ.get("PROGENITOR_GRAFT") or H4 / "lineage_edits/progenitor_graft.csv"), dtype=str)
FOUNDERS = sorted({int(n) for n in GRAFT["node"] if n.isdigit()})


def detection(t: int, label: int, tid: int) -> dict:
    import tifffile

    m = tifffile.imread(MASKS / f"fused.ome_S0_C0_T{t:04d}_cp_masks.tif")
    zyx = np.argwhere(m == label)
    assert len(zyx), (t, label)
    return dict(
        timepoint=t,
        object_id=label,
        label_id=label,
        centroid=[float(v) for v in zyx.mean(0)],
        area=int(len(zyx)),
        volume_um3=float(len(zyx) * SC.prod()),
        track_id=tid,
        parent_id=None,
        children_ids=[],
        parent_object_number=None,
        parent_image_number=None,
        h4_track=-1,
    )


new_nodes = list(dict.fromkeys(n for n in GRAFT["node"] if not n.isdigit()))  # the progenitor block's own tracks
node_id = {n: max(tracks) + i for i, n in enumerate(new_nodes, 1)} | {str(f): f for f in FOUNDERS}
for g in GRAFT.itertuples():
    tid = node_id[g.node]
    d = detection(int(g.frame), int(g.mask_label), tid)
    if g.node in new_nodes:
        tracks.setdefault(tid, []).append(d)
    else:  # a T7 founder: its T6 nucleus goes before its first T7 detection
        tracks[tid].insert(0, d)
    if isinstance(g.parent_node, str) and g.parent_node:
        parent[tid] = node_id[g.parent_node]
P = node_id[next(n for n in new_nodes if GRAFT.loc[GRAFT.node == n, "parent_node"].isna().all())]
for tid in (*(node_id[n] for n in new_nodes), *FOUNDERS):
    if tid in parent:
        tracks[tid][0]["parent_id"] = parent[tid]
early = [d for t in (*(node_id[n] for n in new_nodes), *FOUNDERS) for d in tracks[t] if d["timepoint"] < 7]
cor = pd.concat(
    [
        pd.DataFrame(
            [
                dict(
                    scene_id="fused.ome_S0",
                    timepoint=d["timepoint"],
                    object_id=d["object_id"],
                    track_id=d["track_id"],
                    parent_id=d["parent_id"],
                )
                for d in early
            ]
        ),
        cor,
    ],
    ignore_index=True,
)
cor["parent_id"] = cor.groupby("track_id")["parent_id"].transform("first").astype("Int64")
key.update({(d["timepoint"], d["object_id"]): (d["track_id"], d["parent_id"]) for d in early})

for child, p in sorted(parent.items()):
    tracks[p][-1]["children_ids"].append(child)
    assert tracks[p][-1]["timepoint"] < tracks[child][0]["timepoint"], (p, child)

DST.mkdir(parents=True, exist_ok=True)
json.dump(
    {
        "tracks": {
            str(t): [{k: v for k, v in d.items() if k != "h4_track"} for d in ds] for t, ds in sorted(tracks.items())
        },
        "next_track_id": max(tracks) + 1,
    },
    open(DST / "tracking_data.json", "w"),
)
cor.to_csv(DST / "object_id_to_track_id.csv", index=False)

ts = pd.read_csv(SRC / "tracking_statistics.csv")
ts["track_id"] = [key[(t, o)][0] for t, o in zip(ts["timepoint"], ts["object_id"])]
ts = pd.concat(
    [pd.DataFrame([dict(position="fused.ome_S0_C0", timepoint=d["timepoint"], object_id=d["object_id"],
                        track_id=d["track_id"], centroid_z=d["centroid"][0], centroid_y=d["centroid"][1],
                        centroid_x=d["centroid"][2], area=d["area"], volume_um3=d["volume_um3"], units="voxel")
                   for d in early]), ts],
    ignore_index=True,
)
ts.to_csv(DST / "tracking_statistics.csv", index=False)

# frame statistics: new = tracks starting without a parent, split = daughters born, lost = tracks whose last
# frame was the previous one and that did not divide
start = {t: ds[0]["timepoint"] for t, ds in tracks.items()}
end = {t: ds[-1]["timepoint"] for t, ds in tracks.items()}
divided = set(parent.values())
fs = pd.read_csv(SRC / "frame_statistics.csv")
fs = pd.concat([pd.DataFrame({"timepoint": range(1, 7), "merged_object_count": 0, "position": "fused.ome_S0_C0"}), fs])
fs.loc[fs["timepoint"] < 7, "total_objects"] = [sum(d["timepoint"] == t for d in early) for t in range(1, 7)]
fs["new_object_count"] = [sum(s == t and k not in parent for k, s in start.items()) for t in fs["timepoint"]]
fs["split_object_count"] = [sum(s == t and k in parent for k, s in start.items()) for t in fs["timepoint"]]
fs["lost_object_count"] = [sum(e == t - 1 and k not in divided for k, e in end.items()) for t in fs["timepoint"]]
fs.to_csv(DST / "frame_statistics.csv", index=False)


def lineage(t: int) -> tuple[int, int]:
    """(founder class, generation): founder 1-4 for its descendants, 0 for the progenitor and its two
    daughters, 5 for an orphan; generation counts divisions from the progenitor (or the orphan's own root)."""
    chain = [t]
    while chain[-1] in parent:
        chain.append(parent[chain[-1]])
    f = next((c for c in chain if c in FOUNDERS), None)
    return (f if f is not None else 0 if chain[-1] == P else 5), len(chain) - 1


founders = FOUNDERS
rows = []
for tid, ds in tracks.items():
    fclass, gen = lineage(tid)
    for d in ds:
        z, y, x = d["centroid"]
        rows.append(
            dict(
                scene_id="fused.ome_S0",
                timepoint=d["timepoint"],
                object_id=d["object_id"],
                centroid_z=z,
                centroid_y=y,
                centroid_x=x,
                centroid_z_um=z * SC[0],
                centroid_y_um=y * SC[1],
                centroid_x_um=x * SC[2],
                volume_um3=d["volume_um3"],
                founder=fclass,
                generation=gen,
                h4_track=d["h4_track"],
            )
        )
feat = pd.DataFrame(rows).sort_values(["timepoint", "object_id"])
(OUT / "features").mkdir(exist_ok=True)
feat.to_parquet(OUT / "features/features.parquet", index=False)

n_div = len(divided)
in_tree = feat["founder"] < 5
cfg = OUT / "configs"
cfg.mkdir(exist_ok=True)
(cfg / "processing_parameters.csv").write_bytes((H4 / "configs/processing_parameters.csv").read_bytes())
print(f"{len(tracks)} tracks, {n_div} divisions, {len(parent)} daughters, founders {founders}")
print(
    f"founder-descended detections {in_tree.mean():.3f}; last frame {in_tree[feat.timepoint == feat.timepoint.max()].mean():.3f}"
)
print(f"max generation {feat['generation'].max()}; wrote {OUT}")
