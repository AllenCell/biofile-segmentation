"""Compare two tracking outputs (local run A, Beaker run B): tracking_data.json bytes, and an object-level graph diff
keyed by (timepoint, segmentation object id), independent of track-id renumbering.

    python track_compare.py <project A> <project B> [--masks]

graph / rekey / object_diff are copied verbatim from republish_v5/tables3/compare.py (which cannot be imported
without the figures repo). --masks also checks every tracked mask TIFF pair for voxel identity."""

import hashlib
import json
import sys
from itertools import pairwise
from pathlib import Path


def graph(raw):
    """Detections, links, divisions, later starts and early ends, keyed by (timepoint, segmentation object id)."""
    key = lambda r: (int(r["timepoint"]), int(r.get("object_id", r["label_id"])))  # noqa: E731
    tracks = {t: sorted(rows, key=lambda r: int(r["timepoint"])) for t, rows in raw["tracks"].items()}
    first_t = min(int(r["timepoint"]) for rows in tracks.values() for r in rows)
    last_t = max(int(r["timepoint"]) for rows in tracks.values() for r in rows)
    det = {
        key(r): (r.get("area"), tuple(round(float(c), 3) for c in r["centroid"]))
        for rows in tracks.values()
        for r in rows
    }
    links, divisions, starts, ends = set(), set(), set(), set()
    for rows in tracks.values():
        links |= {(key(a), key(b)) for a, b in pairwise(rows)}
        children = [c for c in {int(c) for r in rows for c in (r.get("children_ids") or [])} if str(c) in tracks]
        for c in children:
            links.add((key(rows[-1]), key(tracks[str(c)][0])))
        if len(children) >= 2:
            divisions.add((key(rows[-1]), tuple(sorted(key(tracks[str(c)][0]) for c in children))))
        if rows[0].get("parent_id") in (None, 0, -1, "") and int(rows[0]["timepoint"]) > first_t:
            starts.add(key(rows[0]))
        if not children and int(rows[-1]["timepoint"]) < last_t:
            ends.add(key(rows[-1]))
    terminal = sum(1 for rows in tracks.values() for r in rows if r.get("terminal_merge"))
    return dict(
        det=det, links=links, divisions=divisions, starts=starts, ends=ends, tracks=len(tracks), terminal_merge=terminal
    )


def rekey(g, mapping):
    """Rename detection keys (relabelled objects) throughout one graph."""
    m = lambda k: mapping.get(k, k)  # noqa: E731
    return dict(
        g,
        det={m(k): v for k, v in g["det"].items()},
        links={(m(x), m(y)) for x, y in g["links"]},
        divisions={(m(p), tuple(sorted(m(c) for c in cs))) for p, cs in g["divisions"]},
        starts={m(k) for k in g["starts"]},
        ends={m(k) for k in g["ends"]},
    )


def object_diff(new, old):
    """Graph difference keyed by (timepoint, object id). A detection whose object id changed but whose frame, area
    and centroid did not (merge/split steps renumber labels; fig5_main had 2) counts as relabelled, not added/removed."""
    a, b = graph(new), graph(old)
    by_geometry = {}
    for k in set(b["det"]) - set(a["det"]):
        by_geometry.setdefault((k[0], b["det"][k]), []).append(k)
    relabel = {}
    for k in set(a["det"]) - set(b["det"]):
        hits = by_geometry.get((k[0], a["det"][k]), [])
        if len(hits) == 1:
            relabel[k] = hits[0]
    a = rekey(a, relabel)
    shared = set(a["det"]) & set(b["det"])

    def delta(name):
        return dict(added=sorted(a[name] - b[name]), removed=sorted(b[name] - a[name]))

    out = dict(
        tracks=dict(rerun=a["tracks"], original=b["tracks"]),
        detections=dict(
            rerun=len(a["det"]),
            original=len(b["det"]),
            added=sorted(set(a["det"]) - set(b["det"])),
            removed=sorted(set(b["det"]) - set(a["det"])),
            geometry_changed=sorted(k for k in shared if a["det"][k] != b["det"][k]),
            relabelled=sorted(relabel.items()),
        ),
        links=dict(rerun=len(a["links"]), original=len(b["links"]), **{k: len(v) for k, v in delta("links").items()}),
        divisions=delta("divisions"),
        later_parentless_starts=delta("starts"),
        ends_without_children=delta("ends"),
        terminal_merge_records=dict(rerun=a["terminal_merge"], original=b["terminal_merge"]),
    )
    out["identical_graph"] = not any(
        [
            out["detections"]["added"],
            out["detections"]["removed"],
            out["detections"]["geometry_changed"],
            out["links"]["added"],
            out["links"]["removed"],
        ]
    )
    return out


def main():
    a, b = Path(sys.argv[1]), Path(sys.argv[2])
    ja = sorted(a.glob("tracked/*/tracking_data.json")) + sorted(a.glob("tracked/*/*/tracking_data.json"))
    jb = sorted(b.glob("tracked/*/tracking_data.json")) + sorted(b.glob("tracked/*/*/tracking_data.json"))
    print("A:", [str(p) for p in ja])
    print("B:", [str(p) for p in jb])
    pa, pb = ja[0], jb[0]
    ha, hb = (hashlib.sha256(p.read_bytes()).hexdigest() for p in (pa, pb))
    print(f"tracking_data.json sha256 A {ha} B {hb} {'IDENTICAL BYTES' if ha == hb else 'bytes differ'}")
    ra, rb = (json.loads(p.read_text()) for p in (pa, pb))
    print(f"tracks key equal: {ra['tracks'] == rb['tracks']}; top-level keys A {sorted(ra)} B {sorted(rb)}")
    d = object_diff(rb, ra)  # B (Beaker) as the rerun, A (local) as the original
    summ = {
        "tracks": d["tracks"],
        "detections": {k: (v if isinstance(v, int) else len(v)) for k, v in d["detections"].items()},
        "links": d["links"],
        "divisions": {k: len(v) for k, v in d["divisions"].items()},
        "later_parentless_starts": {k: len(v) for k, v in d["later_parentless_starts"].items()},
        "ends_without_children": {k: len(v) for k, v in d["ends_without_children"].items()},
        "terminal_merge_records": d["terminal_merge_records"],
        "identical_graph": d["identical_graph"],
    }
    print("object_diff (rerun = Beaker B, original = local A):", json.dumps(summ))
    for name in ("added", "removed", "geometry_changed"):
        if d["detections"][name]:
            print(f"  detections {name} (first 10):", d["detections"][name][:10])
    for name in ("divisions", "later_parentless_starts", "ends_without_children"):
        for side in ("added", "removed"):
            if d[name][side]:
                print(f"  {name} {side} (first 10):", d[name][side][:10])
    if "--masks" in sys.argv:
        import numpy as np
        import tifffile

        fa = {p.relative_to(a): p for p in a.glob("tracked/**/*.tif")}
        fb = {p.relative_to(b): p for p in b.glob("tracked/**/*.tif")}
        common = sorted(set(fa) & set(fb))
        same = sum(np.array_equal(tifffile.imread(fa[k]), tifffile.imread(fb[k])) for k in common)
        print(f"tracked masks: {same}/{len(common)} voxel-identical, {len(set(fa) ^ set(fb))} unpaired")


if __name__ == "__main__":
    main()
