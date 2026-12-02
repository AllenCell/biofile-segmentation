"""Apply hand-verified lineage edits to a tracked object_id_to_track_id.csv.

python apply_lineage_edits.py <tracked pos dir> <edits.csv> <out dir>
edits.csv columns: kind,orphan,parent,t,confidence,note
  kind=child: orphan becomes a daughter of parent at frame t. If parent still has
              detections at >= t, those become a new track (the other daughter) that
              inherits parent's children born at >= t.
  kind=cont:  orphan is parent's own nucleus resuming after parent ended: orphan's
              detections take parent's id, and orphan's children follow. The orphan may
              already have a parent (a false division whose daughter is really a resumed track).
  kind=move:  detections of track `orphan` in frames t..t_end are reassigned to track `parent`.
"""

import sys
from pathlib import Path

import pandas as pd

src, edits_csv, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
csv = pd.read_csv(src / "object_id_to_track_id.csv")
csv["parent_id"] = pd.to_numeric(csv["parent_id"], errors="coerce")
parent = csv.groupby("track_id")["parent_id"].first()
parent = {int(k): (int(v) if v == v else None) for k, v in parent.items()}
edits = pd.read_csv(edits_csv).sort_values("t", kind="stable")
next_id = int(csv["track_id"].max()) + 1
log = []
cont_of: dict[int, int] = {}  # track -> new track holding its continuation after a split


def born(tid: int) -> int:
    return int(csv.loc[csv["track_id"] == tid, "timepoint"].min())


for e in edits.itertuples():
    o, p, t = int(e.orphan), int(e.parent), int(e.t)
    while p in cont_of and born(cont_of[p]) < t:  # an earlier edit split p: use the segment alive at t
        p = cont_of[p]
    if e.kind == "move":
        rows = (csv["track_id"] == o) & csv["timepoint"].between(t, int(e.t_end))
        assert not csv.loc[(csv["track_id"] == p) & csv["timepoint"].between(t, int(e.t_end))].shape[0], f"{p} overlaps"
        csv.loc[rows, "track_id"] = p
        log.append(f"move: {o} T{t}-T{int(e.t_end)} -> {p} ({int(rows.sum())} detections)")
        continue
    assert e.kind == "cont" or parent.get(o) is None, f"orphan {o} already has parent {parent.get(o)}"
    if e.kind == "cont":
        assert csv.loc[csv["track_id"] == p, "timepoint"].max() < born(o), f"{p} overlaps {o}"
        csv.loc[csv["track_id"] == o, "track_id"] = p
        for k, v in list(parent.items()):
            if v == o:
                parent[k] = p
        was = parent.pop(o)
        log.append(f"cont: {o} -> {p} (T{t})" + (f"; detached from false parent {was}" if was not in (None, p) else ""))
        continue
    late = (csv["track_id"] == p) & (csv["timepoint"] >= t)
    if late.any():
        n = next_id
        next_id += 1
        csv.loc[late, "track_id"] = n
        born_n = born(n)
        for k, v in list(parent.items()):
            if v == p and born(k) > born_n:  # a child born before the new segment exists stays with p
                parent[k] = n
        parent[n] = p
        cont_of[p] = n
        log.append(f"child: {o} <- {p} at T{t}; {p}'s continuation from T{t} is new track {n}")
    else:
        log.append(f"child: {o} <- {p} at T{t} ({p} had ended)")
    parent[o] = p

csv["parent_id"] = csv["track_id"].map(parent)
csv.to_csv(out / "object_id_to_track_id.csv", index=False)
(out / "edits_applied.txt").write_text("\n".join(log) + "\n")
print("\n".join(log))
