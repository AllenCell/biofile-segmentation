"""Prepare the S3/S5 regeneration on the republish_v5 masks (CPU only; writes only under this folder).

1. optimized/manifest.json and optimized/manifest_preharmonization.json: the published edge-metric manifests
   (/mnt/f/seg_boundary_alignment_score/optimized, read only) with every reference and prediction repointed to
   the republish_v5 masks; images unchanged. Every new path is checked against the sha256 that the figures
   repo's regenerated source_masks.json records.
2. exclusion_remap_candidates.csv: for every hand-reviewed exclusion in the 16 S3/S5 stacks, the new reference
   label that best overlaps the published one (boundary_alignment.best_matches, both directions), the IoU,
   whether the match is mutual and whether the new label is retained. Nothing is applied here.

Run from the figures checkout: cd /home/derekt/bfs_wt/figures-review && uv run --frozen python -I <this file>
"""

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

FIG = Path("/home/derekt/bfs_wt/figures-review")
sys.path.insert(0, str(FIG / "src"))
from bfs_figures.workflows.production import boundary_alignment as ba  # noqa: E402

HERE = Path(__file__).resolve().parent
O = Path("/mnt/f/seg_boundary_alignment_score/optimized")
R5 = Path("/mnt/d/BFS_repro_main_20261027/republish_v5")


def digest(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def new_paths(entry, preharm=False):
    stack = entry["stack"]
    if stack.startswith("F2-"):
        ref = R5 / "fig2" / f"{stack}_cpdino_restored" / "nuclei.tif"
        preds = {
            k: R5 / "fig2" / f"{stack}_{k.rsplit('_', 1)[0]}_{k.rsplit('_', 1)[1]}" / "nuclei.tif"
            for k in entry["predictions"]
        }
    else:
        ref = R5 / "fig3" / f"{stack}__cpdino__restored" / "cell.tif"
        name = "cell_before_harmonization.tif" if preharm else "cell.tif"
        preds = {
            k: R5 / "fig3" / f"{stack}__{k.rsplit('_', 1)[0]}__{k.rsplit('_', 1)[1]}" / name
            for k in entry["predictions"]
        }
    return ref, preds


def recorded_hashes():
    out = {}
    for n in (2, 3):
        sm = json.loads((FIG / f"data/figure{n}_reference_options_2026-09-23/matched_cpdino/source_masks.json").read_text())
        for r in sm.values():
            out[str(Path(r["reference_path"]))] = r["reference_sha256"]
            for c in r["cases"]:
                if c.get("prediction_path") and c.get("prediction_sha256"):
                    out[str(Path(c["prediction_path"]))] = c["prediction_sha256"]
    return out


def main():
    (HERE / "optimized").mkdir(exist_ok=True)
    recorded = recorded_hashes()
    checked = unverified = 0
    for name, preharm in (("manifest.json", False), ("manifest_preharmonization.json", True)):
        entries = json.loads((O / name).read_text())
        for e in entries:
            ref, preds = new_paths(e, preharm)
            assert ref.exists(), ref
            e["reference"] = str(ref)
            for k, p in preds.items():
                assert p.exists(), p
                e["predictions"][k] = str(p)
            for p in [ref, *preds.values()]:
                if str(p) in recorded:
                    assert digest(p) == recorded[str(p)], f"{p} differs from source_masks.json"
                    checked += 1
                else:
                    unverified += 1
        (HERE / "optimized" / name).write_text(json.dumps(entries, indent=1))
        print("wrote", HERE / "optimized" / name, len(entries), "entries")
    print(
        f"sha256 checked against source_masks.json: {checked}; paths not listed there (pre-harmonization etc.): {unverified}"
    )

    old = {e["stack"]: e["reference"] for e in json.loads((O / "manifest.json").read_text())}
    new = {e["stack"]: e["reference"] for e in json.loads((HERE / "optimized/manifest.json").read_text())}
    excl = pd.read_csv(FIG / "data/boundary_alignment_2026-10-15/excluded_objects.csv")
    excl = excl[excl["stack"].isin(list(old))]
    retained = {}
    for n in (2, 3):
        t = pd.read_csv(FIG / f"data/figure{n}_reference_options_2026-09-23/matched_cpdino/reference_object_scores.csv.gz")
        for st, gl, rt in t[["stack", "gt_label", "retained"]].drop_duplicates().itertuples(index=False):
            retained[(st, int(gl))] = bool(rt)
    rows = []
    for stack, group in excl.groupby("stack"):
        fwd = ba.best_matches(old[stack], new[stack]).set_index("gt_label")   # old id -> best new id
        back = ba.best_matches(new[stack], old[stack]).set_index("gt_label")  # new id -> best old id
        for fig, gl, reason, reviewed in group[["figure", "gt_label", "reason", "reviewed_in"]].itertuples(index=False):
            old_id = int(gl)
            new_id = int(fwd.at[old_id, "best_prediction_id"]) if old_id in fwd.index else 0
            iou = float(fwd.at[old_id, "best_iou"]) if old_id in fwd.index else 0.0
            mutual = new_id > 0 and new_id in back.index and int(back.at[new_id, "best_prediction_id"]) == old_id
            rows.append(dict(figure=fig, stack=stack, old_gt_label=old_id, new_gt_label=new_id or None, iou=round(iou, 4),
                             mutual=mutual, new_retained=retained.get((stack, new_id)), reason=reason, reviewed_in=reviewed,
                             auto_accept=bool(mutual and iou >= 0.5)))
    out = pd.DataFrame(rows)
    out.to_csv(HERE / "exclusion_remap_candidates.csv", index=False)
    print(out.groupby("figure").agg(n=("auto_accept", "size"), auto=("auto_accept", "sum")).to_string())
    print("needs a decision:")
    print(out[~out.auto_accept].to_string(index=False))


if __name__ == "__main__":
    main()
