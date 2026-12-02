"""Build the PARTIAL (event-local) CTC TRA ground truth: 39 divisions + 3 identity links.

Port of work/lathoct/build_partial_gt.py. Two ways to run it:

  default          rebuild the GT from the frozen event list truth/partial_ctc/events.json (no F:
                   access, ~10 min): marker balls of radius 3 voxels at the stored centroids.
  --from-annotations
                   the original construction from the curator's napari verdicts, reading each
                   sheet's historical run (testing/<run>/stitched_with_metadata_S0/tracking_data.json)
                   and the shared segmentation (testing/ruleE_bridgefix_merged) on F: read-only
                   (~1 h). Writes the same events.json.

Every event below is one the user confirmed in napari, with the mother/daughter ids of the run the
sheet pointed at (its open_mask column). Positions come from THAT run, never from an arm under test.

    python score/build_partial_gt.py --out <gt_dir>                     # from truth/partial_ctc/events.json
    python score/build_partial_gt.py --out <gt_dir> --from-annotations --testing-dir /mnt/f/.../testing

Output: <out>/TRA/man_trackFFF.tif (frames 000.. = T100..), <out>/TRA/man_track.txt, <out>/events.json.
"""

import argparse
import json
import sys as _sys
from pathlib import Path

import numpy as np
import tifffile

_sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))
import repro_settings  # noqa: E402  (the archive copy of a recorded workstation path)

# F:\\Lattice_20260626_AICS61_H2B_2.34_3.13\\testing, where the VAST archive files it
TESTING = repro_settings.resolve("/mnt/f/Lattice_20260626_AICS61_H2B_2.34_3.13/testing")

HERE = Path(__file__).resolve().parent.parent
V = 0.14499219272808386
R = 3
G, TP, CF, F3, C2 = "VALIDATE_2PASS_GUARDED", "VALIDATE_TWOPASS", "CORRECT_FULL", "FOLLOWUP3_FULL", "VALIDATE_COMPOSED2"
DIV = [
    # ANNOTATE_DIVISION_RECOVERY "ALREADY CONFIRMED by you" (run VALIDATE_2PASS_GUARDED)
    (G, 145, 108, [154, 155], "DIVISION_RECOVERY confirmed"),
    (G, 56, 110, [159, 160], "DIVISION_RECOVERY confirmed"),
    (G, 206, 160, [215, 216], "DIVISION_RECOVERY confirmed / v4 yes"),
    (G, 73, 167, [229, 230], "DIVISION_RECOVERY confirmed"),
    (G, 6, 171, [244, 245], "DIVISION_RECOVERY confirmed"),
    (G, 47, 181, [263, 264], "DIVISION_RECOVERY confirmed / v4 yes"),
    (G, 66, 193, [303, 304], "DIVISION_RECOVERY confirmed"),
    (G, 37, 197, [318, 319], "DIVISION_RECOVERY confirmed / v4 yes"),
    (G, 311, 199, [326, 327], "DIVISION_RECOVERY confirmed"),
    (G, 21, 201, [331, 332], "DIVISION_RECOVERY confirmed / v4 yes"),
    (G, 39, 205, [340, 342], "DIVISION_RECOVERY confirmed / v4 yes"),
    (G, 45, 222, [390, 392], "DIVISION_RECOVERY confirmed"),
    (G, 12, 223, [396, 397], "DIVISION_RECOVERY confirmed (v4 note names 412/414 -- geometry decides)"),
    (G, 12, 226, [412, 414], "v4 note: mitotic 12 split into 412 414"),
    (G, 389, 226, [412, 414], "DIVISION_RECOVERY confirmed (v4 note names 396/397 -- geometry decides)"),
    (G, 389, 223, [396, 397], "v4 note: mitotic 389 split into 396 397"),
    (G, 256, 225, [405, 406], "DIVISION_RECOVERY confirmed / v4 yes"),
    (G, 408, 231, [430, 431], "DIVISION_RECOVERY confirmed / v4 yes"),
    (G, 67, 235, [440, 441], "DIVISION_RECOVERY confirmed / v4 yes"),
    (G, 38, 275, [482, 483], "DIVISION_RECOVERY confirmed / v4 yes"),
    (G, 138, 285, [505, 506], "DIVISION_RECOVERY confirmed"),
    (G, 63, 288, [512, 513], "DIVISION_RECOVERY confirmed"),
    (G, 225, 168, [236, 238], "v4 division_lost_by_continuation yes"),
    (G, 18, 297, [522, 524], "v4 dangling_child_ref yes"),
    # ANNOTATE_RECOVERY_FINAL yes (run VALIDATE_TWOPASS)
    (TP, 44, 130, [173, 174], "RECOVERY_FINAL yes"),
    (TP, 64, 142, [188, 189], "RECOVERY_FINAL yes"),
    (TP, 11, 147, [194, 195], "RECOVERY_FINAL yes"),
    (TP, 127, 148, [200, 201], "RECOVERY_FINAL yes"),
    (TP, 97, 198, [322, 323], "RECOVERY_FINAL yes"),
    (TP, 119, 206, [344, 345], "RECOVERY_FINAL yes"),
    (TP, 61, 228, [418, 419], "RECOVERY_FINAL yes"),
    (TP, 26, 284, [496, 497], "RECOVERY_FINAL yes"),
    # ANNOTATE_REVIEW_CORRECT division_unreviewed yes (run CORRECT_FULL)
    (CF, 48, 138, [185, 189], "REVIEW_CORRECT yes"),
    (CF, 50, 166, [235, 237], "REVIEW_CORRECT yes"),
    # ANNOTATE_UNEXPLAINED_37 'cell division' notes (run VALIDATE_COMPOSED2); a daughter may keep the mother id
    (C2, 124, 100, [139, 140], "UNEXPLAINED_37 cell division"),
    (C2, 77, 101, [141, 142], "UNEXPLAINED_37 cell division"),
    (C2, 48, 138, [48, 181], "UNEXPLAINED_37 cell division"),
    (C2, 57, 156, [207, 208], "UNEXPLAINED_37 cell division"),
    (C2, 50, 166, [50, 227], "UNEXPLAINED_37 cell division"),
    (C2, 71, 181, [267, 269], "UNEXPLAINED_37 cell division"),
    (C2, 16, 189, [284, 285], "UNEXPLAINED_37 cell division"),
    (C2, 135, 192, [135, 299], "UNEXPLAINED_37 cell division"),
    (C2, 34, 198, [34, 321], "UNEXPLAINED_37 cell division"),
    (C2, 137, 199, [328, 253], "UNEXPLAINED_37 cell division"),
    (C2, 117, 204, [337, 338], "UNEXPLAINED_37 cell division"),
    (C2, 30, 226, [409, 410], "UNEXPLAINED_37 cell division"),
    (C2, 147, 289, [147, 511], "UNEXPLAINED_37 cell division"),
    (C2, 35, 289, [35, 512], "UNEXPLAINED_37 cell division"),
    # ANNOTATE_FOLLOWUP3 crossed sisters (daughters resolved from that run's lineage) and series-end division
    (F3, 71, None, None, "FOLLOWUP3 crossed_sisters_repaired yes"),
    (F3, 88, None, None, "FOLLOWUP3 crossed_sisters_repaired yes"),
    (F3, 18, 297, None, "FOLLOWUP3 division_at_series_end yes"),
]
IDENT = [
    (G, 156, 187, 279, "v4 fragmentation_unlinked yes"),
    (G, 340, 229, 425, "v4 continuation_merge_applied yes"),
    (G, 426, 269, 478, "v4 continuation_merge_applied yes"),
    (C2, 156, 187, 279, "UNEXPLAINED_37 fragmented track"),
]


def from_annotations(testing):
    """The original construction; returns (final events, dropped, mask shape)."""
    seg_dir = testing / "ruleE_bridgefix_merged"
    runs, seg_cache = {}, {}

    def run(name):
        if name not in runs:
            raw = json.loads((testing / name / "stitched_with_metadata_S0" / "tracking_data.json").read_text())[
                "tracks"
            ]
            runs[name] = {int(k): {int(d["timepoint"]): d for d in v} for k, v in raw.items()}
        return runs[name]

    def seg_label(tp, c):
        if tp not in seg_cache:
            seg_cache.clear()
            seg_cache[tp] = tifffile.imread(seg_dir / f"stitched_with_metadata_S0_C1_T{tp:04d}_cp_masks.tif")
        z, y, x = (int(round(v)) for v in c)
        return int(seg_cache[tp][z, y, x])

    events, dropped = [], []
    for rn, m, t, ds, src in DIV:
        tr = run(rn)
        if m not in tr:
            dropped.append((rn, m, t, ds, src, "mother id not in run"))
            continue
        if ds is None:
            last = max(tr[m])
            kids = sorted({k for d in tr[m].values() for k in (d.get("children_ids") or []) if k in tr})
            t = last if t is None else t
            ds = kids
        if t not in tr[m]:
            dropped.append((rn, m, t, ds, src, "mother has no detection at T"))
            continue
        mc = np.asarray(tr[m][t]["centroid"])
        dcs, ok = [], True
        for dd in ds:
            det = tr.get(dd, {}).get(t + 1)
            if det is None:
                ok = False
                break
            dcs.append(np.asarray(det["centroid"]))
        if not ok or len(dcs) != 2:
            dropped.append((rn, m, t, ds, src, "daughters not both present at T+1"))
            continue
        d_um = [float(np.linalg.norm((c - mc) * V)) for c in dcs]
        if max(d_um) > 15.0:
            dropped.append((rn, m, t, ds, src, f"daughter {max(d_um):.1f} um from mother"))
            continue
        events.append(
            dict(
                kind="division",
                run=rn,
                mother=m,
                t=t,
                daughters=ds,
                src=src,
                mc=mc.tolist(),
                dcs=[c.tolist() for c in dcs],
                dist_um=[round(x, 1) for x in d_um],
            )
        )
    for rn, a_id, t, b_id, src in IDENT:
        tr = run(rn)
        da, db = tr.get(a_id, {}).get(t), tr.get(b_id, {}).get(t + 1)
        if da is None or db is None:
            dropped.append((rn, a_id, t, [b_id], src, "identity endpoints missing"))
            continue
        ca, cb = np.asarray(da["centroid"]), np.asarray(db["centroid"])
        events.append(
            dict(
                kind="identity",
                run=rn,
                mother=a_id,
                t=t,
                daughters=[b_id],
                src=src,
                mc=ca.tolist(),
                dcs=[cb.tolist()],
                dist_um=[round(float(np.linalg.norm((cb - ca) * V)), 1)],
            )
        )
    kept = []
    for e in events:  # same event reviewed in two sheets / runs: same kind, same T, mother within 5 um
        dup = next(
            (
                k
                for k in kept
                if k["kind"] == e["kind"]
                and k["t"] == e["t"]
                and np.linalg.norm(np.subtract(k["mc"], e["mc"]) * V) < 5.0
            ),
            None,
        )
        if dup:
            dup.setdefault("also", []).append(f"{e['run']}:{e['mother']} ({e['src']})")
        else:
            kept.append(e)
    res = []
    for e in sorted(kept, key=lambda e: sum(e["dist_um"])):  # two mothers claiming the same daughters: keep the closer
        clash = next(
            (
                k
                for k in res
                if k["kind"] == e["kind"] == "division"
                and k["t"] == e["t"]
                and any(np.linalg.norm(np.subtract(p, q) * V) < 2.0 for p in k["dcs"] for q in e["dcs"])
            ),
            None,
        )
        if clash:
            dropped.append(
                (
                    e["run"],
                    e["mother"],
                    e["t"],
                    e["daughters"],
                    e["src"],
                    f"daughters already claimed by mother {clash['mother']} (closer)",
                )
            )
        else:
            res.append(e)
    kept = res
    for e in kept:
        e["seg_mother"] = seg_label(e["t"], e["mc"])
    for e in sorted(kept, key=lambda e: e["t"]):
        e["seg_daughters"] = [seg_label(e["t"] + 1, c) for c in e["dcs"]]
    final = []
    for e in kept:  # every marker must fall inside an object of the shared input segmentation
        if e["seg_mother"] == 0 or 0 in e["seg_daughters"]:
            dropped.append(
                (
                    e["run"],
                    e["mother"],
                    e["t"],
                    e["daughters"],
                    e["src"],
                    f"marker in background {e['seg_mother']} {e['seg_daughters']}",
                )
            )
            continue
        e["daughters_same_input_object"] = e["kind"] == "division" and e["seg_daughters"][0] == e["seg_daughters"][1]
        final.append(e)
    shape = tifffile.TiffFile(seg_dir / "stitched_with_metadata_S0_C1_T0100_cp_masks.tif").series[0].shape
    return final, [list(map(str, d)) for d in dropped], shape


def write_gt(final, dropped, shape, out, first_tp, n_frames):
    rows, markers, lab = [], {}, 0
    for e in sorted(final, key=lambda e: e["t"]):
        f = e["t"] - first_tp
        lab += 1
        if e["kind"] == "identity":
            rows.append((lab, f, f + 1, 0))
            markers.setdefault(f, []).append((lab, e["mc"]))
            markers.setdefault(f + 1, []).append((lab, e["dcs"][0]))
            e["gt_labels"] = [lab]
            continue
        mlab = lab
        rows.append((mlab, f, f, 0))
        markers.setdefault(f, []).append((mlab, e["mc"]))
        e["gt_labels"] = [mlab]
        for c in e["dcs"]:
            lab += 1
            rows.append((lab, f + 1, f + 1, mlab))
            markers.setdefault(f + 1, []).append((lab, c))
            e["gt_labels"].append(lab)
    tra = out / "TRA"
    tra.mkdir(parents=True, exist_ok=True)
    zz, yy, xx = np.mgrid[-R : R + 1, -R : R + 1, -R : R + 1]
    ball = zz**2 + yy**2 + xx**2 <= R * R
    for f in range(n_frames):
        m = np.zeros(shape, np.uint16)
        for L, c in markers.get(f, []):
            z, y, x = (int(round(v)) for v in c)
            sub = m[z - R : z + R + 1, y - R : y + R + 1, x - R : x + R + 1]
            sub[ball & (sub == 0)] = L
        tifffile.imwrite(tra / f"man_track{f:03d}.tif", m, compression="zlib")
    (tra / "man_track.txt").write_text("".join(" ".join(map(str, r)) + "\n" for r in rows))
    (out / "events.json").write_text(json.dumps(dict(events=final, dropped=dropped), indent=1))
    nd = sum(e["kind"] == "division" for e in final)
    print(
        f"divisions={nd} identity={len(final) - nd} gt_tracks={len(rows)} markers={sum(len(v) for v in markers.values())} frames_with_markers={len(markers)} dropped={len(dropped)}"
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--events", type=Path, default=HERE / "truth" / "partial_ctc" / "events.json")
    ap.add_argument("--from-annotations", action="store_true")
    ap.add_argument("--testing-dir", type=Path, default=TESTING)
    ap.add_argument("--shape", type=int, nargs=3, default=[702, 970, 1014], help="z y x of every frame")
    ap.add_argument("--first-tp", type=int, default=100)
    ap.add_argument("--n-frames", type=int, default=200)
    a = ap.parse_args()
    if a.from_annotations:
        final, dropped, shape = from_annotations(a.testing_dir)
    else:
        stored = json.loads(a.events.read_text())
        final, dropped, shape = stored["events"], stored["dropped"], tuple(a.shape)
        expected = [list(e["gt_labels"]) for e in final]
    write_gt(final, dropped, shape, a.out, a.first_tp, a.n_frames)
    if not a.from_annotations and [e["gt_labels"] for e in final] != expected:
        raise SystemExit("Rebuilt GT labels differ from the frozen events.json")


if __name__ == "__main__":
    main()
