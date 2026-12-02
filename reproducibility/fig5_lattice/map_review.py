"""Transfer track-ID-keyed review verdicts from the reviewed run onto a NEW tracking output.

Every Figure 5 review file names cases by track ID of the run that was reviewed (BFS pr777_lattice,
HOCT beadfilt/hoct): `T<birth>:parent<P>:children<A>,<B>`, `T<t>:unlinked<X>`, `T<t>:terminal<X>`.
A new run (re-tracked, or re-segmented from raw) numbers its tracks differently, so the verdicts
are carried over by DETECTION membership, never by id:

1. Each detection of the reviewed run is matched to a detection of the new run:
     exact     same timepoint, same input-segmentation label and same centroid; or same timepoint
               and same centroid (merge/split steps renumber labels of identical objects).
     overlap   otherwise, by voxel IoU >= --min-iou (0.5) between the two runs' label masks at that
               timepoint (BFS: *_tracked.tif, value = track id; HOCT/CTC: maskTTT.tif, value = label).
   --mode exact never reads masks; --mode overlap matches every detection by IoU (re-segmented
   masks); --mode auto (default) uses exact where it holds and IoU for the rest.
2. Each reviewed track maps to the new track holding the majority of its matched detections.
   one-to-one = every detection matched and the new track has exactly that detection set.
3. Each review case is transferred only if the new run still contains the same event:
     division     P'->{A', B'} with the same daughter birth frame
     parentless   X' starts at the same frame with no parent
     terminal     X' ends at the same frame with no children
   Transferred rows are rewritten (case_id, track_ids, track_id, mask_label, label, seg_label,
   z/y/x, and author-supplied corrected ids where they map); the original id is kept in
   `source_case_id`. Cases that cannot be transferred are DROPPED from both the annotation and the
   template file and listed in map_report/case_map.csv.
4. coverage_audit.csv is rebuilt for the new run: every binary division and later parentless start
   of the new run is either the image of a reviewed case (disposition carried over) or
   `needs_review`. map_report/needs_review.csv is the re-review queue.

Run once per tracker; the second run reads the first one's output as --review:

    python map_review.py --tracker BFS --reviewed-run /mnt/d/BFS_tracking_figure/exp/pr777_lattice \
        --new-run <new>/stitched_with_metadata_S0 --review review --out mapped/<arm>
    python map_review.py --tracker HOCT --reviewed-run .../beadfilt/hoct --new-run <new hoct> \
        --old-masks .../hoct/RES --new-masks <new hoct RES> --review mapped/<arm> --out mapped/<arm>
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

FILES = {
    "bfs": ["annotations.csv", "template.csv", "coverage_audit.csv", "reviewed_noncell_exclusions.csv"],
    "hoct": [
        "annotations.csv",
        "template.csv",
        "prior_hoct_annotations.csv",
        "prior_hoct_template.csv",
        "deduplication.csv",
        "deduplication_receipt.json",
    ],
    "remaining": ["annotations.csv", "template.csv"],
}
CASE_FILES = [  # (folder, annotations, template)
    ("bfs", "annotations.csv", "template.csv"),
    ("hoct", "annotations.csv", "template.csv"),
    ("hoct", "prior_hoct_annotations.csv", "prior_hoct_template.csv"),
    ("remaining", "annotations.csv", "template.csv"),
]
CASE_RE = re.compile(r"^T(\d+):(?:parent(\d+):children(\d+),(\d+)|unlinked(\d+)|terminal(\d+))$")


def ids(value):
    return [int(float(x)) for x in re.split(r"[,\s]+", str(value).strip()) if x]


def load_run(run):
    run = Path(run)
    path = run if run.is_file() else next(run.rglob("tracking_data.json"))
    raw = json.loads(path.read_text())["tracks"]
    tracks = {int(t): sorted(v, key=lambda d: int(d["timepoint"])) for t, v in raw.items() if v}
    return path, tracks


def det_index(tracks):
    by_tp_label, by_tp_centroid, by_key = {}, {}, {}
    for tid, recs in tracks.items():
        for d in recs:
            tp = int(d["timepoint"])
            key = (tp, tid)
            by_key[key] = d
            by_tp_label[(tp, int(d.get("label_id", tid)))] = (key, d)
            by_tp_centroid[(tp, tuple(round(float(c), 6) for c in d["centroid"]))] = key
    return by_tp_label, by_tp_centroid, by_key


def mask_files(folder, kind):
    folder = Path(folder)
    if kind == "bfs":
        return {int(re.search(r"_T(\d+)_tracked", p.name).group(1)): p for p in folder.glob("*_tracked.tif")}
    return {int(p.stem[4:]): p for p in folder.glob("mask*.tif")}


def overlap_frame(old_path, new_path, old_values):
    """IoU of each requested old label with every new label it touches, at one timepoint."""
    old = tifffile.imread(old_path)
    new = tifffile.imread(new_path)
    if old.shape != new.shape:
        raise ValueError(f"mask shapes differ: {old_path} {old.shape} vs {new_path} {new.shape}")
    sel = np.isin(old, np.fromiter(old_values, dtype=old.dtype)) if old_values is not None else old > 0
    pairs = old[sel].astype(np.uint64) << np.uint64(32) | new[sel].astype(np.uint64)
    keys, counts = np.unique(pairs, return_counts=True)
    old_size = np.bincount((keys >> np.uint64(32)).astype(np.int64), weights=counts)
    new_size = np.bincount(new.ravel())
    out = defaultdict(list)
    for k, n in zip(keys, counts, strict=True):
        o, w = int(k >> np.uint64(32)), int(k & np.uint64(0xFFFFFFFF))
        if w == 0:
            continue
        iou = n / (old_size[o] + new_size[w] - n)
        out[o].append((w, float(iou)))
    return out


def match_detections(old, new, a):
    """{(tp, old_track): ((tp, new_track) | None, method, iou)} for every reviewed-run detection."""
    o_lab, _, _ = det_index(old)
    n_lab, n_cent, _ = det_index(new)
    kind = "bfs" if a.tracker == "BFS" else "ctc"
    result, pending = {}, defaultdict(dict)
    for tid, recs in old.items():
        for d in recs:
            tp, key = int(d["timepoint"]), (int(d["timepoint"]), tid)
            cent = tuple(round(float(c), 6) for c in d["centroid"])
            hit = n_lab.get((tp, int(d.get("label_id", tid))))
            if a.mode != "overlap" and hit and tuple(round(float(c), 6) for c in hit[1]["centroid"]) == cent:
                result[key] = (hit[0], "exact", 1.0)
            elif a.mode != "overlap" and (tp, cent) in n_cent:
                result[key] = (n_cent[(tp, cent)], "exact_centroid", 1.0)
            else:
                mask_value = tid if kind == "bfs" else int(d.get("label_id", tid))
                pending[tp][mask_value] = key
    if pending and a.mode != "exact":
        old_dir = a.old_masks or (
            Path(a.reviewed_run) if Path(a.reviewed_run).is_dir() else Path(a.reviewed_run).parent
        )
        new_dir = a.new_masks or (Path(a.new_run) if Path(a.new_run).is_dir() else Path(a.new_run).parent)
        pattern = "*_tracked.tif" if kind == "bfs" else "mask*.tif"
        om = mask_files(next(Path(old_dir).rglob(pattern)).parent, kind)
        nm = mask_files(next(Path(new_dir).rglob(pattern)).parent, kind)
        _, _, n_key = det_index(new)
        for tp, wanted in sorted(pending.items()):
            f = tp if kind == "bfs" else tp - a.first_tp
            fo, fn = om.get(f), nm.get(f)
            if fo is None or fn is None:
                continue
            ious = overlap_frame(fo, fn, None if a.mode == "overlap" else set(wanted))
            for value, key in wanted.items():
                cands = sorted(ious.get(value, []), key=lambda x: -x[1])
                if cands and cands[0][1] >= a.min_iou:
                    w = cands[0][0]
                    if kind == "bfs":
                        hit = (tp, w) if (tp, w) in n_key else None
                    else:
                        found = n_lab.get((tp, w))
                        hit = found[0] if found else None
                    result[key] = (hit, "overlap", cands[0][1])
            print(f"T{tp}: IoU-matched {sum(1 for k in wanted.values() if k in result)}/{len(wanted)}", flush=True)
    for wanted in pending.values():
        for key in wanted.values():
            result.setdefault(key, (None, "unmatched", 0.0))
    return result


def map_tracks(old, new, det_map):
    per_track = defaultdict(list)
    for (tp, tid), (hit, method, _iou) in det_map.items():
        per_track[tid].append((tp, hit, method))
    new_members = Counter()
    for (_tp, _tid), (hit, _m, _i) in det_map.items():
        if hit:
            new_members[hit] += 1
    rows, tmap = [], {}
    for tid, dets in per_track.items():
        votes = Counter(hit[1] for _tp, hit, _m in dets if hit)
        if not votes:
            rows.append(dict(old_track=tid, new_track=None, status="unmapped", n_old=len(dets), n_matched=0, n_new=0))
            continue
        best, n = votes.most_common(1)[0]
        if 2 * n <= len(dets):
            rows.append(
                dict(
                    old_track=tid, new_track=best, status="unmapped", n_old=len(dets), n_matched=n, n_new=len(new[best])
                )
            )
            continue
        same_set = n == len(dets) and len(new[best]) == len(dets)
        methods = {m for _tp, hit, m in dets}
        if same_set:
            status = "exact" if methods <= {"exact", "exact_centroid"} else "one_to_one_overlap"
        else:
            status = "partial"
        tmap[tid] = best
        rows.append(
            dict(old_track=tid, new_track=best, status=status, n_old=len(dets), n_matched=n, n_new=len(new[best]))
        )
    frame = pd.DataFrame(rows)
    dup = frame[frame.new_track.notna()].new_track.duplicated(keep=False)
    frame.loc[frame.new_track.notna() & dup.reindex(frame.index, fill_value=False), "status"] += "+shared_new_track"
    return frame, tmap


def children(tracks, tid):
    return sorted({int(k) for d in tracks[tid] for k in (d.get("children_ids") or []) if k and int(k) in tracks})


def is_later_start(tracks, tid, first):
    recs = tracks[tid]
    return int(recs[0]["timepoint"]) > first and not recs[0].get("parent_id")


def transfer_case(case_id, new, tmap, status_of):
    """(new_case_id, anchor (tp, new_track), status, reason) for one reviewed case."""
    m = CASE_RE.match(case_id)
    if not m:
        return None, None, "unparsed", "case id not understood"
    t = int(m.group(1))
    if m.group(2):
        old_ids = [int(m.group(2)), int(m.group(3)), int(m.group(4))]
    else:
        old_ids = [int(m.group(5) or m.group(6))]
    missing = [x for x in old_ids if x not in tmap]
    if missing:
        return None, None, "track_unmapped", f"tracks {missing} have no majority image"
    new_ids = [tmap[x] for x in old_ids]
    statuses = {status_of[x] for x in old_ids}
    tag = "exact" if statuses == {"exact"} else "overlap" if statuses <= {"exact", "one_to_one_overlap"} else "partial"
    if m.group(2):
        p, *kids = new_ids
        actual = children(new, p)
        born = min(int(new[k][0]["timepoint"]) for k in kids) if all(k in new for k in kids) else None
        if sorted(kids) != actual or born != t:
            return (
                None,
                None,
                "event_not_reproduced",
                f"new P{p} children {actual} (want {sorted(kids)}), birth {born} (want {t})",
            )
        k1, k2 = sorted(kids)
        prev = [d for d in new[p] if int(d["timepoint"]) < t]
        return f"T{t}:parent{p}:children{k1},{k2}", (int(prev[-1]["timepoint"]), p) if prev else None, tag, ""
    x = new_ids[0]
    recs = new[x]
    if "unlinked" in case_id:
        if int(recs[0]["timepoint"]) != t or recs[0].get("parent_id"):
            return (
                None,
                None,
                "event_not_reproduced",
                f"new track {x} starts T{recs[0]['timepoint']} parent {recs[0].get('parent_id')}",
            )
        return f"T{t}:unlinked{x}", (t, x), tag, ""
    if int(recs[-1]["timepoint"]) != t or children(new, x):
        return (
            None,
            None,
            "event_not_reproduced",
            f"new track {x} ends T{recs[-1]['timepoint']} children {children(new, x)}",
        )
    return f"T{t}:terminal{x}", (t, x), tag, ""


def rewrite_row(row, new_case, anchor, new, tmap, kind, case_type):
    """Rewrite the identity fields of one review row into the new run's namespace."""
    m = CASE_RE.match(new_case)
    tp, tid = anchor
    det = next(d for d in new[tid] if int(d["timepoint"]) == tp)
    new_ids = [int(m.group(2)), int(m.group(3)), int(m.group(4))] if m.group(2) else [int(m.group(5) or m.group(6))]
    old_ids = ids(row.get("track_ids", ""))
    old_track = old_ids[0] if old_ids else None
    out = dict(row)
    out["source_case_id"] = row["case_id"]
    out["case_id"] = new_case
    sep = "," if "," in str(row.get("track_ids", "")) else " "
    if row.get("track_ids", "") != "":
        # Keep the reviewer's order (mother first, daughters as displayed); map each id.
        out["track_ids"] = sep.join(str(tmap[i]) for i in old_ids)
    if row.get("track_id", "") != "":
        out["track_id"] = str(new_ids[0])
    for field in ("mask_label", "label"):
        v = str(row.get(field, ""))
        if v != "" and old_track is not None and int(float(v)) == old_track:
            out[field] = str(new_ids[0]) if "." not in v else f"{float(new_ids[0])}"
        elif v != "" and field == "mask_label":
            out[field] = str(int(det.get("label_id", tid)))
    if row.get("seg_label", "") != "":
        out["seg_label"] = str(int(det.get("label_id", tid)))
    for axis, value in zip(("z", "y", "x"), det["centroid"], strict=True):
        if axis in out and str(out[axis]) != "":
            out[axis] = repr(float(value))
    for field in ("confirmed_parent_track_id", "confirmed_daughter_track_ids", "previous_identity_track_id"):
        v = str(row.get(field, "")).strip()
        if v and kind_namespace(row, field) == kind:
            try:
                out[field] = (
                    ",".join(str(tmap[i]) for i in ids(v)) if "," in v else " ".join(str(tmap[i]) for i in ids(v))
                )
            except KeyError:
                out[f"{field}_unmapped"] = v
    return out


def kind_namespace(row, field):
    """Author-supplied corrected ids are in the row's own tracker namespace unless notes say BFS."""
    if (
        row.get("tracker") == "HOCT"
        and field == "confirmed_parent_track_id"
        and re.search(r"\bbfs\b", str(row.get("notes", "")), re.I)
    ):
        return "BFS"
    return row.get("tracker")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tracker", choices=["BFS", "HOCT"], required=True)
    ap.add_argument("--reviewed-run", required=True, help="run the review was made on (dir or tracking_data.json)")
    ap.add_argument("--new-run", required=True, help="new run (dir or tracking_data.json)")
    ap.add_argument("--review", type=Path, required=True, help="review dir with bfs/, hoct/, remaining/")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--mode", choices=["auto", "exact", "overlap"], default="auto")
    ap.add_argument(
        "--old-masks", type=Path, default=None, help="label masks of the reviewed run (default: its run dir)"
    )
    ap.add_argument("--new-masks", type=Path, default=None, help="label masks of the new run (default: its run dir)")
    ap.add_argument("--min-iou", type=float, default=0.5)
    ap.add_argument("--first-tp", type=int, default=100, help="CTC frame 000 = this timepoint (HOCT masks)")
    a = ap.parse_args()
    old_path, old = load_run(a.reviewed_run)
    new_path, new = load_run(a.new_run)
    det_map = match_detections(old, new, a)
    track_frame, tmap = map_tracks(old, new, det_map)
    status_of = dict(zip(track_frame.old_track, track_frame.status, strict=True))
    first_new = min(int(d["timepoint"]) for v in new.values() for d in v)
    staging = a.out.with_name(a.out.name + ".tmp")
    if staging.exists():
        shutil.rmtree(staging)
    for folder, names in FILES.items():
        (staging / folder).mkdir(parents=True, exist_ok=True)
        for name in names:
            if (a.review / folder / name).exists():
                shutil.copy(a.review / folder / name, staging / folder / name)
    case_rows, case_map = [], {}
    for folder, ann_name, tpl_name in CASE_FILES:
        ann = pd.read_csv(a.review / folder / ann_name, dtype=str, keep_default_na=False)
        tpl = pd.read_csv(a.review / folder / tpl_name, dtype=str, keep_default_na=False)
        new_frames = {}
        for which, frame in (("annotations", ann), ("template", tpl)):
            keep = []
            for row in frame.to_dict("records"):
                if row["tracker"] != a.tracker:
                    keep.append(row)
                    continue
                if row["case_id"] not in case_map:
                    case_map[row["case_id"]] = transfer_case(row["case_id"], new, tmap, status_of)
                new_case, anchor, status, reason = case_map[row["case_id"]]
                if which == "annotations" or not (ann.case_id == row["case_id"]).any():
                    case_rows.append(
                        dict(
                            file=f"{folder}/{ann_name if which == 'annotations' else tpl_name}",
                            case_type=row["case_type"],
                            source_case_id=row["case_id"],
                            new_case_id=new_case,
                            status=status,
                            reason=reason,
                            verdict=row.get("verdict", ""),
                            annotation_class=row.get("annotation_class", ""),
                        )
                    )
                if new_case is None:
                    continue
                keep.append(rewrite_row(row, new_case, anchor, new, tmap, a.tracker, row["case_type"]))
            new_frames[which] = pd.DataFrame(keep)
        new_frames["annotations"].to_csv(staging / folder / ann_name, index=False)
        new_frames["template"].to_csv(staging / folder / tpl_name, index=False)
    # Coverage: every new binary division / later parentless start, reviewed (carried) or not.
    coverage = pd.read_csv(a.review / "bfs" / "coverage_audit.csv", dtype=str, keep_default_na=False)
    keep = coverage[coverage.tracker.ne(a.tracker)].to_dict("records")
    carried = {}
    for row in coverage[coverage.tracker.eq(a.tracker)].to_dict("records"):
        if row["case_id"] not in case_map:
            case_map[row["case_id"]] = transfer_case(row["case_id"], new, tmap, status_of)
        new_case, _anchor, status, reason = case_map[row["case_id"]]
        if new_case:
            carried[new_case] = row
        else:
            case_rows.append(
                dict(
                    file="bfs/coverage_audit.csv",
                    case_type=row["case_type"],
                    source_case_id=row["case_id"],
                    new_case_id=None,
                    status=status,
                    reason=reason,
                    verdict=row["disposition"],
                    annotation_class="",
                )
            )
    needs = []
    new_cases = []
    for tid in sorted(new):
        kids = children(new, tid)
        if len(kids) == 2:
            born = min(int(new[k][0]["timepoint"]) for k in kids)
            new_cases.append((f"T{born}:parent{tid}:children{kids[0]},{kids[1]}", "division_candidate"))
        if (
            is_later_start(new, tid, first_new)
            and len(new[tid])
            and not (a.tracker == "BFS" and tid in fiducial_ids(new_path))
        ):
            new_cases.append((f"T{new[tid][0]['timepoint']}:unlinked{tid}", "new_id_without_parent"))
    for case_id, case_type in new_cases:
        if case_id in carried:
            keep.append({**carried[case_id], "case_id": case_id, "source_case_id": carried[case_id]["case_id"]})
        else:
            keep.append(
                dict(
                    tracker=a.tracker,
                    case_id=case_id,
                    case_type=case_type,
                    disposition="needs_review",
                    nearby_human_rows="",
                    nearby_unreviewed_workbook_categories="",
                    source_case_id="",
                )
            )
            needs.append(
                dict(
                    tracker=a.tracker,
                    case_id=case_id,
                    case_type=case_type,
                    reason="new-run case with no transferable verdict",
                )
            )
    lost = [r for r in case_rows if r["new_case_id"] is None]
    for r in lost:
        needs.append(
            dict(
                tracker=a.tracker,
                case_id=r["source_case_id"],
                case_type=r["case_type"],
                reason=f"reviewed case not transferable ({r['status']}: {r['reason']})",
            )
        )
    pd.DataFrame(keep).to_csv(staging / "bfs" / "coverage_audit.csv", index=False)
    # Deduplication ledger ids (HOCT case ids / BFS cross-references).
    dd_path = staging / "hoct" / "deduplication.csv"
    if dd_path.exists():
        dd = pd.read_csv(dd_path, dtype=str, keep_default_na=False)
        if a.tracker == "HOCT":
            mapped_ids = dd.case_id.map(lambda c: (case_map.get(c) or transfer_case(c, new, tmap, status_of))[0])
            dd["source_case_id"] = dd.case_id
            dd["hoct_track_id"] = [
                f"{float(CASE_RE.match(m).group(5))}" if m and h != "" and "unlinked" in m else h
                for m, h in zip(mapped_ids, dd.hoct_track_id, strict=True)
            ]
            dropped = dd[mapped_ids.isna() & dd.case_id.str.contains(":unlinked")]
            for r in dropped.itertuples():
                needs.append(
                    dict(
                        tracker="HOCT",
                        case_id=r.case_id,
                        case_type="deduplication",
                        reason="biological-label transfer not mappable",
                    )
                )
            dd["case_id"] = mapped_ids.fillna(dd.case_id)
            dd = dd[~dd.index.isin(dropped.index)]
        else:
            dd["bfs_track_id"] = [
                f"{float(tmap[int(float(v))])}" if v and int(float(v)) in tmap else v for v in dd.bfs_track_id
            ]
            dd["bfs_case_id"] = [
                (case_map.get(c) or transfer_case(c, new, tmap, status_of))[0] or c if c else c for c in dd.bfs_case_id
            ]
        dd.to_csv(dd_path, index=False)
    report = staging / "map_report"
    report.mkdir(exist_ok=True)
    track_frame.to_csv(report / f"track_map_{a.tracker}.csv", index=False)
    pd.DataFrame(
        [
            dict(tp=k[0], old_track=k[1], new_track=v[0][1] if v[0] else None, method=v[1], iou=v[2])
            for k, v in sorted(det_map.items())
        ]
    ).query("method != 'exact'").to_csv(report / f"detection_map_nonexact_{a.tracker}.csv", index=False)
    pd.DataFrame(case_rows).to_csv(report / f"case_map_{a.tracker}.csv", index=False)
    pd.DataFrame(needs, columns=["tracker", "case_id", "case_type", "reason"]).drop_duplicates(["tracker", "case_id"]).to_csv(
        report / f"needs_review_{a.tracker}.csv", index=False
    )
    for old_report in (a.review / "map_report").glob("*.csv") if (a.review / "map_report").exists() else []:
        if not (report / old_report.name).exists():
            shutil.copy(old_report, report / old_report.name)
    methods = Counter(v[1] for v in det_map.values())
    summary = dict(
        tracker=a.tracker,
        reviewed_run=str(old_path),
        new_run=str(new_path),
        mode=a.mode,
        min_iou=a.min_iou,
        detections=dict(methods),
        tracks=track_frame.status.value_counts().to_dict(),
        cases=pd.DataFrame(case_rows).status.value_counts().to_dict() if case_rows else {},
        needs_review=len({(n["tracker"], n["case_id"]) for n in needs}),
    )
    (report / f"summary_{a.tracker}.json").write_text(json.dumps(summary, indent=1) + "\n")
    run_file = staging / "review_run.json"
    prior = json.loads((a.review / "review_run.json").read_text()) if (a.review / "review_run.json").exists() else {}
    if prior.get(a.tracker, {}).get("tracking_data_sha256") not in (None, sha256(old_path)):
        raise ValueError(f"--review is keyed to a different {a.tracker} run than --reviewed-run ({old_path})")
    prior[a.tracker] = dict(tracking_data_sha256=sha256(new_path), run=str(new_path), mapped_from=str(old_path))
    run_file.write_text(json.dumps(prior, indent=1) + "\n")
    if a.out.exists():
        shutil.rmtree(a.out)
    staging.rename(a.out)
    print(json.dumps(summary, indent=1))


def sha256(path):
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fiducial_ids(tracking_path):
    fid = Path(tracking_path).parent / "fiducials.csv"
    return set(pd.read_csv(fid).track_id.astype(int)) if fid.exists() else set()


if __name__ == "__main__":
    main()
