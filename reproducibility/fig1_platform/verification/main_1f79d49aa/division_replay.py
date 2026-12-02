"""Replay Figure 1C's division selection on two candidate tracking files (standard library only).

    python3 -I division_replay.py <published candidate .json.gz> <main candidate .json.gz> \
        <exclusion_transfer.csv> <platform_division.json> [<tracked mask> ...]

The selection is the rule of the figures repo's ``scripts/stage_platform_division.py``: drop the
applied reviewed exclusions, then take the earliest-ending parent with exactly two daughters, each
track with >= 5 observations. It prints, for each file, the chosen parent, daughters and end frame,
the number of qualifying divisions, and the three selected observations (track id, frame, z plane
and the 256 x 256 crop the stager cuts), then whether the two files agree on all of it and on the
staged ``platform_division.json``. Any further arguments are tracked masks whose sha256 is compared
with the hashes recorded in ``platform_division.json``.
"""

import csv
import gzip
import hashlib
import json
import sys
from pathlib import Path


def select(path, excluded):
    with gzip.open(path, "rt") as f:
        tracks = json.load(f)["tracks"]
    tracks = {k: [o for o in obs if (int(k), o["timepoint"]) not in excluded] for k, obs in tracks.items()}
    tracks = {k: v for k, v in tracks.items() if v}
    choices = []
    for k, obs in tracks.items():
        children = {c for o in obs for c in o.get("children_ids", [])}
        if (
            len(obs) >= 5
            and len(children) == 2
            and all(str(c) in tracks and len(tracks[str(c)]) >= 5 for c in children)
        ):
            choices.append((max(o["timepoint"] for o in obs), int(k), sorted(children)))
    end, parent, children = min(choices)
    selected = [
        max(tracks[str(parent)], key=lambda o: o["timepoint"]),
        *[min(tracks[str(c)], key=lambda o: o["timepoint"]) for c in children],
    ]
    center = [sum(o["centroid"][i] for o in selected) / 3 for i in range(3)]
    y, x = round(center[1]), round(center[2])
    y0, x0 = max(0, y - 128), max(0, x - 128)
    rows = [
        dict(
            track_id=o["track_id"],
            timepoint=o["timepoint"],
            z_index=round(o["centroid"][0]),
            crop_yx=[y0, y0 + 256, x0, x0 + 256],
            centroid=o["centroid"],
        )
        for o in selected
    ]
    return dict(parent=parent, children=children, end=end, qualifying=len(choices), rows=rows)


def main():
    pub, main_, excl, staged = sys.argv[1:5]
    with open(excl, newline="") as f:
        excluded = {
            (int(r["candidate_track_id"]), int(r["timepoint"])) for r in csv.DictReader(f) if r["applied"] == "True"
        }
    print(f"applied exclusions: {len(excluded)}")
    out = {}
    for name, path in (("published", pub), ("main", main_)):
        sha = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        out[name] = select(path, excluded)
        s = out[name]
        print(
            f"{name}: {sha[:16]} parent {s['parent']} -> {s['children']}, parent ends T{s['end']}, "
            f"{s['qualifying']} qualifying divisions"
        )
        for r in s["rows"]:
            print(
                f"  track {r['track_id']} T{r['timepoint']} z {r['z_index']} crop {r['crop_yx']} "
                f"centroid {[round(v, 4) for v in r['centroid']]}"
            )
    same = out["published"] == out["main"]
    print(f"selection, frames, planes, crops and centroids equal: {same}")
    info = json.loads(Path(staged).read_text())
    staged_rows = [(r["track_id"], r["timepoint"], r["z_index"], r["crop_yx"]) for r in info["rows"]]
    for name in out:
        s = out[name]
        rows = [(r["track_id"], r["timepoint"], r["z_index"], r["crop_yx"]) for r in s["rows"]]
        ok = s["parent"] == info["parent"] and s["children"] == info["children"] and rows == staged_rows
        print(f"{name} equals platform_division.json (parent, daughters, rows): {ok}")
    recorded = {Path(src["path"]).name: src["sha256"] for r in info["rows"] for src in r["sources"]}
    for mask in sys.argv[5:]:
        sha = hashlib.sha256(Path(mask).read_bytes()).hexdigest()
        print(
            f"{Path(mask).name}: {sha[:16]} recorded {recorded.get(Path(mask).name, '-')[:16]} "
            f"equal: {sha == recorded.get(Path(mask).name)}"
        )


if __name__ == "__main__":
    main()
