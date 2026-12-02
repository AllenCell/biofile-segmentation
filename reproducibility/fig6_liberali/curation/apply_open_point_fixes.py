"""Resolve the lineage figure's open points (mothers with more than two daughters) on the final lineage.

    python apply_open_point_fixes.py <source run> <output run>
        e.g. sweeps/seg/B2_bfs_mitotic_group sweeps/seg/B2_op

Reads <source run>/lineage_edits/final/ (build_final_lineage.py) and the edits that encode the reviewer's answers
(<source run>/lineage_edits/open_point_edits.csv, or $OPEN_POINT_EDITS), and writes the same files to
<output run>/lineage_edits/final/. The output run directory links the source run's tracked masks and configs, so
transplant_lineage.py, build_final_viewer_project.py and plot_lineage_tree.py run on it unchanged.

The edits (final track ids; a run track that took no hand identity keeps its run id) are the rows of
open_point_edits.csv, the open_point_edit rows of liberali_curation_annotations.csv. They come from the
reviewer's answers (open points 2026-10-12, follow-up, origins and origins2 rounds 2026-10-13) plus the
frame-by-frame position and volume checks that pin each identity:
  Q1 founder 3, T228   3 and 54 at T229 are two pieces of ONE daughter (55 is the other). Both T229 pieces continue as
                       track 3 at T230 (3.0 / 4.7 um) and 54 at T230 is 10 um away: fold the T229 piece of 54 into the
                       daughter; 54 from T230 is a nucleus of unknown origin (new root).
  Q2 186, T529         330 stays a fragment of 186. 333 (T529-530) is 284 + 297 merged: both end at T526 3 um away and
                       333 splits back at T531 into 338 (2.4 um from 284) and 339 (3.0 um from 297). 332 holds 420 um3
                       to T580 and divides, so it is not a fragment; 185 (17 um away) is not it: new root.
  Q3 88, T437-440      88 divides at T405/406 into 88 and 180 (892 um3 -> 381 + 216); the two merge in 88's mask at
                       T437-439 and split at T440 into 238 (0.7 um from 88 at T436) and 239 (2.0 um from 180).
                       236 and 237 (born T437) are not 180's daughters; nothing ends near them: new roots.
  26, T339             decided 2026-10-12: 103 merges into 26 at T336 and resumes as 129, not a third daughter.
  Q4 53, T548          279 is not a fragment of 53: one nucleus T467-538, merged with 321 at T539-547 (321 ends beside
                       it at T538, 279 jumps 763 -> 1195 um3), split at T548 into 348 (2.0 um from 321) and 349.
                       279 has no clear mother at T467: new root. 53's own division at T568 (363 + 364) stays.
Origins of the nuclei left without a mother (reviewer, 2026-10-13, review_queue_origins.bat):
  O2 236               133 and 208 merge in 133's mask at T434-437 (208 ends at T433 beside it; 133 doubles to
                       652 um3); when they come apart at T438, 133's id went to 208's nucleus and 133's nucleus became
                       236. 236's T437 detection is a piece beside the 88/180 merge, not this nucleus (it jumps 13 um
                       at T438).
  O3 237               a division of 101 the tracker missed -- at T437 101 shrinks 237 -> 169 um3 and jumps 7 um while
                       237 appears beside it; one daughter kept the mother's id.
Second origins round (reviewer, 2026-10-13, review_queue_origins2.bat). New ids 8000xx are nuclei a run track
switched onto after a merge split; their origin is unknown.
  P1                   186's mask was 186 + 330 merged until they split at T524; 330 (and 332 after it) is 245, which
                       ended at T509 beside 186 when its mask doubled.
  P2                   257 merges into 187 at T459 (187 +190 um3, about 257's volume), splits out as 265 at T460 and
                       merges back at T461; it re-emerges as 279 at T468 (O4: 279's T467 detection is a piece of 53).
                       Run 257 jumps 9 um at T459: from there it is another nucleus.
  P3                   214 at T424 is the nucleus 111's lineage (100110) became (reviewer, earlier: 214 continues
                       111); it divides at T425 into 215 + 216, symmetric about it. Run 111 from T424 is another
                       nucleus.
  P4                   341's own mask is missing at T567 and it continues as 368 from T568; the object holding 341's
                       id from T567 is another nucleus. 371 continues 342, which had been folded into 341.
  P5 (393/394, T587) is not applied: still pending with the reviewer.
"""

import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(os.environ.get("CURATION_ROOT") or Path(__file__).resolve().parents[1])  # work root: $CURATION_ROOT, else the folder above this script
SRC, DST = ROOT / sys.argv[1], ROOT / sys.argv[2]
HAND = 100000
FOUNDERS = (1, 2, 3, 4)
DECISIONS = Path(os.environ.get("OPEN_POINT_EDITS") or SRC / "lineage_edits/open_point_edits.csv")

o = pd.read_csv(SRC / "lineage_edits/final/object_id_to_track_id.csv")


def doubled(df: pd.DataFrame) -> set:
    """(track, frame) pairs holding two whole (non-fragment) detections."""
    n = df[df.absorbed_into.isna()].groupby(["track_id", "timepoint"]).size()
    return set(n[n > 1].index)


doubled_before = doubled(o)
lin = pd.read_csv(SRC / "lineage_edits/final/lineage.csv").set_index("track_id")
parent: dict[int, int | None] = {int(k): (int(v) if v == v else None) for k, v in lin["parent_id"].items()}
log: list[str] = []


def rows(old_track: int, t0: int = 0, t1: int = 10**6) -> pd.Series:
    return (o.old_track == old_track) & o.timepoint.between(t0, t1)


def assign(old_track: int, track: int, t0: int = 0, t1: int = 10**6, absorbed: int | None = None) -> None:
    """Give the detections of run track `old_track` in [t0, t1] to final track `track` (as a fragment if absorbed)."""
    m = rows(old_track, t0, t1)
    assert m.any(), f"run track {old_track} has no detection in T{t0}-T{t1}"
    o.loc[m, "track_id"] = track
    o.loc[m, "absorbed_into"] = absorbed if absorbed is not None else pd.NA
    log.append(
        f"run {old_track} T{o.timepoint[m].min()}-{o.timepoint[m].max()} -> track {track}"
        + (" (fragment)" if absorbed else "")
    )


def merge_track(src: int, dst: int) -> None:
    """Final track `src` continues as `dst`: its rows and its children move to `dst`."""
    o.loc[o.track_id == src, "track_id"] = dst
    for k, p in list(parent.items()):
        if p == src:
            parent[k] = dst
    parent.pop(src, None)
    log.append(f"track {src} continues as {dst}")


def split_track(track: int, t: int, new: int) -> None:
    """Final track `track` divides before frame `t`: its rows from `t` on become daughter `new`."""
    assert new not in set(o.track_id), f"track id {new} is taken"
    m = (o.track_id == track) & (o.timepoint >= t)
    assert m.any() and ((o.track_id == track) & (o.timepoint < t)).any(), f"track {track} does not span T{t}"
    o.loc[m, "track_id"] = new
    parent[new] = track
    log.append(f"track {track} divides at T{t}: its rows from T{t} become daughter {new}")


def set_parent(track: int, p: int | None, why: str) -> None:
    parent[track] = p
    log.append(f"track {track}: parent {p} ({why})")


def move_children(src: int, dst: int, why: str) -> None:
    """Final track `src`'s daughters become `dst`'s; `src` keeps its rows and loses its parent link."""
    for k, p in list(parent.items()):
        if p == src:
            parent[k] = dst
    parent.pop(src, None)
    log.append(why)


# The edits, one per row, applied in `step` order: lineage_edits/open_point_edits.csv, exploded from the
# open_point_edit rows of liberali_curation_annotations.csv. There, each row names its question, who made the
# decision, and the reviewer answer it encodes (annotator, related).
OPS = {
    "assign": lambda e: assign(e.track, e.to, e.t0, e.t1, absorbed=e.absorbed_into),
    "set_parent": lambda e: set_parent(e.track, e.to, e.why),
    "merge_track": lambda e: merge_track(e.track, e.to),
    "split_track": lambda e: split_track(e.track, e.t0, e.to),
    "move_children": lambda e: move_children(e.track, e.to, e.why),
}
edits = pd.read_csv(DECISIONS, keep_default_na=False, dtype=str).sort_values("step", key=lambda s: s.astype(int))
for e in edits.itertuples():
    as_int = {c: (int(getattr(e, c)) if getattr(e, c) != "" else None) for c in ("track", "to", "t0", "t1", "absorbed_into")}
    OPS[e.op](e._replace(**as_int))

# no edit may put two whole nuclei in one frame of a track (the source already has a few, from the hand tree)
new_doubled = doubled(o) - doubled_before
assert not new_doubled, f"edits put two whole nuclei in one frame of a track: {sorted(new_doubled)[:10]}"
first = o.groupby("track_id").timepoint.min().to_dict()
last = o.groupby("track_id").timepoint.max().to_dict()
parent = {k: parent.get(k) for k in first}
# a mother must end before its daughter starts; flag only links the edits made worse (the source has a few already)
outlived_before = {
    int(k) for k, r in lin.iterrows() if r.parent_id == r.parent_id and lin.loc[r.parent_id, "last"] >= r["first"]
}
for k, p in parent.items():
    assert p is None or p in first, f"track {k}: parent {p} has no detections"
    if p is not None and last[p] >= first[k] and k not in outlived_before:
        raise SystemExit(f"track {k} (from T{first[k]}) has parent {p} still alive to T{last[p]}")
o["parent_id"] = o.track_id.map(parent)

kids: dict[int, list[int]] = {}
for k, p in parent.items():
    if p is not None:
        kids.setdefault(p, []).append(k)
over = {p: ks for p, ks in kids.items() if len(ks) > 2}


def chain(k: int) -> list[int]:
    c = [k]
    while parent.get(c[-1]) is not None and parent[c[-1]] not in c:
        c.append(parent[c[-1]])
    return c


founder_ids = {HAND + f: f for f in FOUNDERS}
out_lin = []
for k in first:
    c = chain(k)
    f = next((founder_ids[x] for x in c if x in founder_ids), 0 if first[c[-1]] < 7 else 5)
    out_lin.append(
        dict(
            track_id=k,
            first=first[k],
            last=last[k],
            parent_id=parent[k],
            founder=f,
            generation=len(c) - 1,
            root=c[-1],
            source="hand" if k >= HAND else "run",
        )
    )
out_lin = pd.DataFrame(out_lin)

OUT = DST / "lineage_edits/final"
OUT.mkdir(parents=True, exist_ok=True)
for name in ("tracked", "configs", "paths_csv"):
    if (SRC / name).exists() and not (DST / name).exists():
        (DST / name).symlink_to((SRC / name).resolve())
o.to_csv(OUT / "object_id_to_track_id.csv", index=False)
out_lin.to_csv(OUT / "lineage.csv", index=False)
prog = out_lin.loc[out_lin["first"] == 1, "track_id"].tolist()
li = out_lin.set_index("track_id")
lines = [f"open-point fixes on {SRC.name}: " + "; ".join(log)]
lines.append(
    f"tracks {len(out_lin)}; divisions {sum(len(v) == 2 for v in kids.values())}; mothers with >2 daughters {over or 'none'}"
)
for tf in (7, 100, 200, 300, 400, 500, 600):
    ks = o[(o.timepoint == tf) & o.absorbed_into.isna()].track_id.unique()
    lines.append(
        f"T{tf}: {len(ks)} nuclei; {li.loc[ks, 'root'].isin(prog).mean():.1%} trace to the progenitor; "
        f"founders {li.loc[ks, 'founder'].value_counts().sort_index().to_dict()}"
    )
(OUT / "summary.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
