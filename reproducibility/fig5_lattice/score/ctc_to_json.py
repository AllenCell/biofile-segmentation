# Ported verbatim from /mnt/d/BFS_tracking_figure/work/lathoct/ctc_to_json.py (already parameterized by its CLI).
"""Convert a CTC result folder (maskTTT.tif + res_track.txt) into a BFS-like tracking_data.json.

Usage: python ctc_to_json.py <ctc_res_dir> <out_dir> [--t0 100] [--voxel 0.145] [--no-merge]

Writes <out_dir>/stitched_with_metadata_S0/tracking_data.json with, per track, a list of
{timepoint, centroid (z,y,x voxels), area (voxels), volume_um3, track_id, parent_id, children_ids}.

CTC splits a track into segments at every frame gap (a gap-closed track becomes a parent with ONE
child). A single-child link therefore means "same object, linked across a gap" in CTC, so by
default every single-child chain is merged back into one track id, which is how BFS's own JSON
represents gap closing. Parents with >=2 children are divisions. --no-merge keeps CTC segments as-is.
Also writes ctc_links.json: the raw single-child links (gap closings) and division rows.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import tifffile

ap = argparse.ArgumentParser()
ap.add_argument("res")
ap.add_argument("out")
ap.add_argument("--t0", type=int, default=100)
ap.add_argument("--voxel", type=float, default=0.14499219272808386)
ap.add_argument("--no-merge", action="store_true")
ap.add_argument("--workers", type=int, default=4)
a = ap.parse_args()
res = Path(a.res)

rows = [tuple(int(v) for v in ln.split()) for ln in (res / "res_track.txt").read_text().splitlines() if ln.strip()]
span = {L: (B, E) for L, B, E, P in rows}
parent = {L: P for L, B, E, P in rows}
children = {}
for L, _B, _E, P in rows:
    if P:
        children.setdefault(P, []).append(L)

masks = sorted(res.glob("mask*.tif"), key=lambda p: int(p.stem[4:]))


def frame_stats(path):
    t = int(path.stem[4:])
    m = tifffile.imread(path)
    n = int(m.max()) + 1
    cnt = np.zeros(n, np.int64)
    sz, sy, sx = (np.zeros(n) for _ in range(3))
    yy, xx = np.mgrid[0 : m.shape[1], 0 : m.shape[2]]
    yy, xx = yy.ravel().astype(float), xx.ravel().astype(float)
    for z in range(m.shape[0]):
        pl = m[z].ravel()
        if not pl.any():
            continue
        c = np.bincount(pl, minlength=n)
        cnt += c
        sz += c * z
        sy += np.bincount(pl, weights=yy, minlength=n)
        sx += np.bincount(pl, weights=xx, minlength=n)
    out = {}
    for L in np.flatnonzero(cnt[1:]) + 1:
        k = cnt[L]
        out[int(L)] = (int(k), [sz[L] / k, sy[L] / k, sx[L] / k])
    return t, out


with ThreadPoolExecutor(a.workers) as ex:
    stats = dict(ex.map(frame_stats, masks))

# Track id for every CTC label: merge single-child chains into the head segment.
tid = {}
for L, _B, _E, P in sorted(rows, key=lambda r: r[1]):
    if not a.no_merge and P and len(children.get(P, [])) == 1:
        tid[L] = tid[P]
    else:
        tid[L] = L

V3 = a.voxel**3
tracks = {}
missing = []
for L, B, E, P in rows:
    T = tid[L]
    for t in range(B, E + 1):
        s = stats.get(t, {}).get(L)
        if s is None:
            missing.append((L, t))
            continue
        tracks.setdefault(T, []).append(
            dict(
                timepoint=t + a.t0,
                label_id=L,
                centroid=s[1],
                area=s[0],
                volume_um3=s[0] * V3,
                track_id=T,
                parent_id=None,
                children_ids=[],
            )
        )
for T, v in tracks.items():
    v.sort(key=lambda d: d["timepoint"])
# parent/children at divisions (and unmerged single-child links with --no-merge)
for P, ks in children.items():
    if not a.no_merge and len(ks) == 1:
        continue
    pt = tid[P]
    if pt not in tracks:
        continue
    tracks[pt][-1]["children_ids"] = sorted({tid[k] for k in ks})
    for k in ks:
        if tid[k] in tracks:
            tracks[tid[k]][0]["parent_id"] = pt

od = Path(a.out) / "stitched_with_metadata_S0"
od.mkdir(parents=True, exist_ok=True)
(od / "tracking_data.json").write_text(json.dumps({"tracks": {str(k): v for k, v in sorted(tracks.items())}}))
single = [
    dict(parent=P, child=ks[0], parent_end=span[P][1] + a.t0, child_begin=span[ks[0]][0] + a.t0)
    for P, ks in children.items()
    if len(ks) == 1
]
(Path(a.out) / "ctc_links.json").write_text(
    json.dumps(
        dict(
            n_ctc_segments=len(rows),
            n_tracks=len(tracks),
            single_child_links=sorted(single, key=lambda d: d["child_begin"]),
            n_divisions=sum(1 for ks in children.values() if len(ks) >= 2),
            n_multi_child=[len(ks) for ks in children.values() if len(ks) > 2],
            missing_label_frames=missing[:50],
            n_missing=len(missing),
        ),
        indent=1,
    )
)
print(
    f"segments={len(rows)} tracks={len(tracks)} single_child_links={len(single)} "
    f"divisions={sum(1 for ks in children.values() if len(ks) >= 2)} missing={len(missing)}"
)
