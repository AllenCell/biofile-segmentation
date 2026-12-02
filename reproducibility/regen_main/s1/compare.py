"""Compare the S1 rerun on BFS main with the published Figure S1 sources and the frozen figure assets.

usage: <python with numpy, scipy, scikit-image, tifffile, imagecodecs> compare.py
           [--rerun DIR] [--megaseg DIR] [--out DIR] [--timepoints 1] [--mask-timepoints 1-6]
           [--no-surfaces] [--strict]

--rerun is the rerun's BFS project (default s1/project); --megaseg the project the MegaSeg runner wrote into
(default s1/megaseg_project). Pointing both at /mnt/f/Tom20_str compares the published data with itself, which must
give no DIFF line (the self-test this script was validated with).

Read-only on the published project (/mnt/f/Tom20_str), the figures repo and the reproducibility guide; writes only
--out (default s1/compare): compare.out (every line), differences.tsv (every DIFF/MISSING line), compare.json.
Exit status 0, or 1 with --strict when anything differs or is missing.

What it compares (T0001 is what the figure draws):
  A  the published inputs this comparison trusts: the 11 F: sources (size + sha256 from the guide) and the two frozen
     JSONs (sha256 from the guide), and every frozen .npz it reads against the hash its JSON records
  B  run receipts: the rerun's provenance receipts against the published ones (every request/extra param that differs)
  C  the crop box (configs/detected_crops.csv) and D the black-reference median cache, array by array
  E  every preprocessing stage image of --timepoints (raw C0/C1, black reference, z-attenuation, denoise, label-free
     C2/C3): voxel identity and |difference| statistics; F the z-attenuation QC tables, denoise float stats and the
     selfcal recast against the published run-1 log
  G  label-free nuclei (C2) and cell (C3) masks of --mask-timepoints (the published T0001-T0006 masks are the
     2026-09-24 run): counts, voxels, Dice, IoU matching
  H  the 15 render inputs of the figure, recomputed from the rerun the way the figures repo stages them: the brightfield
     plane, label-free volumes, planes and instance surfaces, display limits, instance counts and voxels, the TOM20
     overview/detail volumes and their display limits, and the MegaSeg overview/detail surfaces and voxel counts.
     Nellie is not rerun (no record of how it was run); its published labels are reused, so its rows are reported as such.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))
import repro_settings  # noqa: E402  (the guide's settings; repro_settings.resolve: a recorded path's archive copy)

REPO = Path(__file__).resolve().parents[3]  # the BFS checkout this file is in
S1 = Path(__file__).resolve().parent
PUB = repro_settings.resolve("F:\\Tom20_str")  # the published project, archived
FIG = repro_settings.figrepo() / "data/platform_examples"
GUIDE = REPO / "reproducibility/supp_s1_labelfree"
STEM = "3500008832_20260623_F7_10"
SCENE = f"{STEM}_S0"
DEN = "BROffsetCorrected_AttenuationCorrected_Denoised_Crop"
NELLIE_REL = f"preprocessed/{DEN}/{SCENE}/nellie_output/nellie_necessities/{SCENE}_C1_T0001-ZYX-Z0p3_Y0p16_X0p16-ch0-im_instance_label.ome.tif"
MEGASEG_REL = f"segmented/structure_megaseg_denoised/{SCENE}/{SCENE}_C1_T0001_megaseg_masks.tif"
# README "Expected outputs and numbers": the F: sources the figure was staged from
GUIDE_SOURCES = {
    f"preprocessed/Raw_Crop/{SCENE}/{SCENE}_C0_T0001.tif": (
        71431142,
        "51e3b15899e90cfa28ded1981cc5a876a569a173d3d6bad189b0eeb475e2cf19",
    ),
    f"preprocessed/LabelFree_Crop/{SCENE}/{SCENE}_C2_T0001.tif": (
        10678165,
        "3a42bee40bb43f7811047619208f7ebb578302a8603eea248b82add432b14a18",
    ),
    f"preprocessed/LabelFree_Crop/{SCENE}/{SCENE}_C3_T0001.tif": (
        13828477,
        "ce7c9a78377fa564ff946a3bb086cd6e58686699f5f7fd672d536e40262b8cc4",
    ),
    f"segmented/LabelFree_Crop_3d_flows/{SCENE}/{SCENE}_C2_T0001_cp_masks.tif": (
        216631,
        "3e1b27562d82b931b62034e7b4de7095fffcad766559636f3535e98791802532",
    ),
    f"segmented/LabelFree_Crop_3d_flows/{SCENE}/{SCENE}_C3_T0001_cp_masks.tif": (
        374743,
        "a0deb97f453acb2654e6f4150ce16b3a75e91327b73d0d10376d245bf9f0fb36",
    ),
    f"preprocessed/{DEN}/{SCENE}/{SCENE}_C1_T0001.tif": (
        11176207,
        "9666cbf0acaa1b0edf2aeb9756ab42a42e5c18fd6dcdcdeff1208ca6397e169c",
    ),
    MEGASEG_REL: (524490, "c664537552f68ce251c049e80dfafd49315f53a22a6a837f25fef51ba7578839"),
    NELLIE_REL: (147541683, "32175bf8f586ca6290ab01f55d679a29013216b69f26c9b3ce7276568f846356"),
    f"segmented/structure_megaseg_denoised/{SCENE}/first_timepoint_receipt.json": (
        3210,
        "a793dbc39ed6c344c50b5837ecc489bf0e3aca3dcfccc92cbdeddc782bbe6855",
    ),
    f"performance_reports/provenance_run/{SCENE}/provenance_segmentation_run_20260924_132653_79cd0e1d.json": (
        34968,
        "79eb998068a082a59a358b2c5512793850d16615c28784e0c3aa16aad119b96b",
    ),
    "configs/detected_crops.csv": (123, "3ea69332854b760efc980f09d03566f465bc419c6e02472b591b30ec1d7fd0ef"),
}
GUIDE_JSON = {
    "tom20_label_free.json": "b2bd983cb2e8ce590a281ae17b6eccbca27188173ccd64fff3eaac6018122449",
    "metadata.json": "c97a864e2b56195ea60121a5789c4828da2dce84672e349895f214124796a57b",
}
PUB_RECEIPTS = {
    "preprocess run 1": f"performance_reports/provenance_run/{STEM}/provenance_preprocess_run_20260922_151550_979159aa.json",
    "preprocess run 3": f"performance_reports/provenance_run/{STEM}/provenance_preprocess_run_20260922_155909_2033dd10.json",
    "segmentation T0001": f"performance_reports/provenance_run/{SCENE}/provenance_segmentation_run_20260924_132653_79cd0e1d.json",
}
# Run-1 log line (verification/s1_log_extract.out): the selfcal recast the published denoise froze
PUB_SELFCAL = {"mode": 0.0210, "sigma_bg": 0.0053, "out_max": 0.9386, "out_min": 0.0370}
STAGES = [
    ("Raw_Crop", 0),
    ("Raw_Crop", 1),
    ("BROffsetCorrected_Crop", 0),
    ("BROffsetCorrected_Crop", 1),
    ("BROffsetCorrected_AttenuationCorrected_Crop", 1),
    (DEN, 1),
    ("LabelFree_Crop", 2),
    ("LabelFree_Crop", 3),
]
BATCH_SET = {"raw", "file_list_csv", "input_mode"}  # bfs batch overwrites these at load


class Report:
    def __init__(self, out: Path):
        self.out = out
        self.rows: list[dict] = []
        self.lines: list[str] = []

    def add(self, section, item, status, published=None, rerun=None, detail=None):
        row = dict(section=section, item=item, status=status, published=published, rerun=rerun, detail=detail)
        self.rows.append(row)
        text = f"[{status:7s}] {section} | {item}"
        if published is not None or rerun is not None:
            text += f" | published={_fmt(published)} rerun={_fmt(rerun)}"
        if detail:
            text += f" | {_fmt(detail)}"
        self.lines.append(text)
        print(text, flush=True)

    def header(self, title):
        self.lines.append(f"\n== {title}")
        print(f"\n== {title}", flush=True)

    def write(self):
        self.out.mkdir(parents=True, exist_ok=True)
        counts = {s: sum(r["status"] == s for r in self.rows) for s in ("OK", "DIFF", "MISSING", "INFO")}
        summary = f"\n== SUMMARY {json.dumps(counts)}"
        self.lines.append(summary)
        print(summary)
        (self.out / "compare.out").write_text("\n".join(self.lines) + "\n", encoding="utf-8")
        with (self.out / "differences.tsv").open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, delimiter="\t", lineterminator="\n")
            w.writerow(["section", "item", "status", "published", "rerun", "detail"])
            for r in self.rows:
                if r["status"] in ("DIFF", "MISSING"):
                    w.writerow([r[k] if isinstance(r[k], str) else _fmt(r[k]) for k in w_cols()])
        (self.out / "compare.json").write_text(
            json.dumps({"counts": counts, "rows": self.rows}, indent=1, default=_json_default) + "\n",
            encoding="utf-8",
        )
        return counts


def w_cols():
    return ["section", "item", "status", "published", "rerun", "detail"]


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def _fmt(v):
    if v is None:
        return "-"
    if isinstance(v, float | np.floating):
        return f"{float(v):.6g}"
    if isinstance(v, dict):
        return "{" + ", ".join(f"{k}: {_fmt(x)}" for k, x in v.items()) + "}"
    if isinstance(v, list | tuple):
        return "[" + ", ".join(_fmt(x) for x in v) + "]"
    return str(v)


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def image_diff(pub: np.ndarray, new: np.ndarray) -> dict:
    if pub.shape != new.shape:
        return {"shape_published": list(pub.shape), "shape_rerun": list(new.shape)}
    d = new.astype(np.float64) - pub.astype(np.float64)
    a = np.abs(d)
    n = int(np.count_nonzero(a))
    out = {
        "voxels": int(d.size),
        "voxels_differing": n,
        "fraction_differing": n / d.size,
        "max_abs": float(a.max()),
        "mean_abs": float(a.mean()),
        "p99_9_abs": float(np.percentile(a, 99.9)),
        "mean_signed": float(d.mean()),
    }
    if n:
        p, q = pub.astype(np.float64).ravel(), new.astype(np.float64).ravel()
        out["pearson_r"] = float(np.corrcoef(p, q)[0, 1]) if p.std() > 0 and q.std() > 0 else None
    if pub.dtype != new.dtype:
        out["dtype"] = f"{pub.dtype} vs {new.dtype}"
    return out


def mask_stats(pub: np.ndarray, new: np.ndarray) -> dict:
    """Instance agreement: counts, voxels, Dice, IoU matching (one-to-one, IoU >= 0.5)."""
    ids_p, ids_n = np.unique(pub[pub > 0]), np.unique(new[new > 0])
    fg_p, fg_n = pub > 0, new > 0
    out = {
        "objects": [int(ids_p.size), int(ids_n.size)],
        "foreground_voxels": [int(fg_p.sum()), int(fg_n.sum())],
        "foreground_dice": float(2 * np.logical_and(fg_p, fg_n).sum() / max(1, fg_p.sum() + fg_n.sum())),
        "identical": bool(np.array_equal(pub, new)),
        "same_label_ids": bool(np.array_equal(ids_p, ids_n)),
    }
    union = fg_p | fg_n
    a, b = pub[union].astype(np.int64), new[union].astype(np.int64)
    out["voxels_with_different_id_in_union"] = int(np.count_nonzero(a != b))
    nb = int(b.max()) + 1 if b.size else 1
    codes, inter = np.unique(a * nb + b, return_counts=True)
    pa, pb = codes // nb, codes % nb
    area_a = dict(zip(*np.unique(a[a > 0], return_counts=True), strict=True))
    area_b = dict(zip(*np.unique(b[b > 0], return_counts=True), strict=True))
    pairs = []
    for i, j, n in zip(pa, pb, inter, strict=True):
        if i > 0 and j > 0:
            pairs.append((n / (area_a[i] + area_b[j] - n), int(i), int(j)))
    pairs.sort(reverse=True)
    used_a, used_b, matched = set(), set(), []
    for iou, i, j in pairs:
        if iou < 0.5:
            break
        if i not in used_a and j not in used_b:
            used_a.add(i)
            used_b.add(j)
            matched.append(iou)
    best = {}
    for iou, i, _ in pairs:
        best[i] = max(best.get(i, 0.0), iou)
    best_iou = np.array([best.get(int(i), 0.0) for i in ids_p]) if ids_p.size else np.array([])
    tp = len(matched)
    out.update(
        matched_iou50=tp,
        unmatched_published=int(ids_p.size - tp),
        unmatched_rerun=int(ids_n.size - tp),
        f1_iou50=2 * tp / max(1, ids_p.size + ids_n.size),
        mean_iou_matched=float(np.mean(matched)) if matched else None,
        min_iou_matched=float(np.min(matched)) if matched else None,
        median_best_iou_published=float(np.median(best_iou)) if best_iou.size else None,
    )
    return out


def surfaces(labels: np.ndarray, spacing) -> dict:
    """Per-label vertex and face counts, by the figures repo's stage_instance_surfaces recipe."""
    from scipy.ndimage import find_objects
    from skimage.measure import marching_cubes

    per = {}
    for label_id, region in enumerate(find_objects(labels), start=1):
        if region is None:
            continue
        binary = np.pad(labels[region] == label_id, 1)
        verts, tris, _, _ = marching_cubes(
            binary, level=0.5, spacing=tuple(spacing), step_size=1, allow_degenerate=False
        )
        per[label_id] = (int(len(verts)), int(len(tris)))
    return {
        "labels": len(per),
        "vertices": sum(v for v, _ in per.values()),
        "faces": sum(t for _, t in per.values()),
        "per_label": per,
    }


def read_csv_table(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def numeric_table_diff(pub: list[dict], new: list[dict]) -> dict:
    out = {"rows": [len(pub), len(new)]}
    if not pub or not new:
        return out
    cols = [c for c in pub[0] if c in new[0]]
    worst = {}
    text_diff = 0
    for rp, rn in zip(pub, new, strict=False):
        for c in cols:
            try:
                x, y = float(rp[c]), float(rn[c])
            except (TypeError, ValueError):
                text_diff += rp[c] != rn[c]
                continue
            if np.isfinite(x) and np.isfinite(y):
                worst[c] = max(worst.get(c, 0.0), abs(x - y))
            elif not (np.isnan(x) and np.isnan(y)) and x != y:
                worst[c] = float("inf")
    out["max_abs_diff_by_column"] = {c: v for c, v in worst.items() if v > 0}
    out["text_cells_differing"] = int(text_diff)
    out["columns_only_published"] = [c for c in pub[0] if c not in new[0]]
    out["columns_only_rerun"] = [c for c in new[0] if c not in pub[0]]
    return out


def flat_numbers(obj, prefix=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from flat_numbers(v, f"{prefix}{k}.")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from flat_numbers(v, f"{prefix}{i}.")
    elif isinstance(obj, int | float) and not isinstance(obj, bool):
        yield prefix[:-1], float(obj)


def parse_tp_list(spec: str) -> list[int]:
    out = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part.strip():
            out.append(int(part))
    return out


def receipt_param_diff(pub: dict, new: dict) -> dict:
    out = {}
    for block in ("request_params", "extra_params"):
        p = (
            pub.get("request_params", {})
            if block == "request_params"
            else pub["request_params"].get("extra_params", {})
        )
        n = (
            new.get("request_params", {})
            if block == "request_params"
            else new["request_params"].get("extra_params", {})
        )
        p = {k: v for k, v in p.items() if k != "extra_params"}
        n = {k: v for k, v in n.items() if k != "extra_params"}
        out[block] = {
            "differing": {k: [p[k], n[k]] for k in sorted(p) if k in n and str(p[k]) != str(n[k])},
            "only_published": sorted(k for k in p if k not in n),
            "only_rerun": sorted(k for k in n if k not in p),
        }
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rerun", type=Path, default=S1 / "project")
    ap.add_argument("--megaseg", type=Path, default=S1 / "megaseg_project")
    ap.add_argument("--out", type=Path, default=S1 / "compare")
    ap.add_argument("--timepoints", default="1", help="stage images to compare (default 1; e.g. 1-100)")
    ap.add_argument(
        "--mask-timepoints", default="1-6", help="label-free masks to compare (published 2026-09-24 run: 1-6)"
    )
    ap.add_argument("--no-surfaces", action="store_true", help="skip the marching-cubes surface recount")
    ap.add_argument("--strict", action="store_true")
    args = ap.parse_args()
    R, M = args.rerun, args.megaseg
    rep = Report(args.out)
    rep.add(
        "setup",
        "paths",
        "INFO",
        detail={"published": str(PUB), "rerun": str(R), "megaseg": str(M), "figures": str(FIG)},
    )

    # ------------------------------------------------------------------ A
    rep.header("A. Published inputs this comparison trusts")
    for rel, (nbytes, digest) in GUIDE_SOURCES.items():
        p = PUB / rel
        if not p.is_file():
            rep.add("A", rel, "MISSING", detail="published source missing")
            continue
        got = (p.stat().st_size, sha256(p))
        rep.add(
            "A",
            rel,
            "OK" if got == (nbytes, digest) else "DIFF",
            published=[nbytes, digest[:16]],
            rerun=None,
            detail=None if got == (nbytes, digest) else f"now {got[0]} bytes {got[1][:16]}",
        )
    frozen = {}
    for name, digest in GUIDE_JSON.items():
        p = FIG / name
        got = sha256(p)
        rep.add("A", f"figures {name}", "OK" if got == digest else "DIFF", detail=None if got == digest else got)
        frozen[name] = json.loads(p.read_text())
    lf = frozen["tom20_label_free.json"]
    meta = {e["id"]: e for e in frozen["metadata.json"]["examples"]}
    rows = {r["id"]: r for r in lf["rows"]}
    asset_hash = {}
    for r in lf["rows"]:
        for k, v in r.get("asset_hashes", {}).items():
            asset_hash[r[k]] = v
    for key in ("tom20_denoised",):
        asset_hash[meta[key]["overview"]["asset"]] = meta[key]["overview"]["asset_sha256"]
        asset_hash[meta[key]["detail"]["asset"]] = meta[key]["detail"]["asset_sha256"]
    for key in ("megaseg", "nellie"):
        for part in ("overview", "detail"):
            asset_hash[meta[key][part]["surface_asset"]] = meta[key][part]["surface_asset_sha256"]
    for name, digest in sorted(asset_hash.items()):
        got = sha256(FIG / name)
        rep.add("A", f"figures {name}", "OK" if got == digest else "DIFF", detail=None if got == digest else got)

    def npz(name):
        return np.load(FIG / name)

    # ------------------------------------------------------------------ B
    rep.header("B. Run receipts (rerun against published)")
    receipts = (
        sorted((R / "performance_reports").rglob("provenance_*_run_*.json"))
        if (R / "performance_reports").is_dir()
        else []
    )
    if not receipts:
        rep.add(
            "B", "rerun receipts", "MISSING", detail=f"no provenance_*_run_*.json under {R / 'performance_reports'}"
        )
    # main names them provenance_<stage>[_T<tp>]_run_<id>.json; 2.34.0 wrote no _T<tp>
    pre = [p for p in receipts if p.name.startswith("provenance_preprocess_")]
    seg = [p for p in receipts if p.name.startswith("provenance_segmentation_")]
    rep.add(
        "B",
        "rerun receipts",
        "INFO",
        detail={"preprocess": [p.name for p in pre], "segmentation": [p.name for p in seg]},
    )
    loaded = [(p, json.loads(p.read_text())) for p in pre + seg]
    failed = [p.name for p, d in loaded if not d.get("success")]
    # (the published project itself holds 49 failed 2026-09-22 segmentation receipts, so a self-test lists them here)
    rep.add("B", f"receipts with success=false ({len(failed)})", "DIFF" if failed else "OK", detail=failed or None)
    receipt_keys = (
        "success",
        "bfs2_version",
        "git_commit",
        "started_at",
        "completed_at",
        "duration_seconds",
        "platform",
    )

    def pick_pre(lf_max):
        hits = [
            (p, d)
            for p, d in loaded
            if "preprocess" in p.name
            and str(d["request_params"].get("extra_params", {}).get("lf_ch0_out_max")) == lf_max
        ]
        return hits[-1] if hits else None

    pairs = [
        ("preprocess run 1", PUB / PUB_RECEIPTS["preprocess run 1"], pick_pre("0.16515088081359863")),
        ("preprocess run 3", PUB / PUB_RECEIPTS["preprocess run 3"], pick_pre("5.0")),
    ]
    seg_new = [(p, d) for p, d in loaded if "segmentation" in p.name]
    # A receipt naming T0001's input (the published run passed it as an override) wins; bfs batch passes no override.
    seg_t1 = [
        (p, d)
        for p, d in seg_new
        if str(d["request_params"].get("nuclei_input_override", "")).endswith("_T0001.tif") or "_T0001_" in p.name
    ]
    seg_ok = [x for x in (seg_t1 or seg_new) if x[1].get("success")]
    pairs.append(
        ("segmentation", PUB / PUB_RECEIPTS["segmentation T0001"], (seg_ok or seg_t1 or seg_new or [None])[-1])
    )
    for label, pub_path, new in pairs:
        if new is None:
            rep.add("B", f"{label} params", "MISSING", detail="no matching rerun receipt")
            continue
        rep.add(
            "B",
            f"{label} receipt {new[0].name}",
            "OK" if new[1].get("success") else "DIFF",
            detail={k: new[1].get(k) for k in receipt_keys},
        )
        diff = receipt_param_diff(json.loads(pub_path.read_text()), new[1])
        for block, dd in diff.items():
            for k, (a, b) in dd["differing"].items():
                status = "INFO" if (block == "extra_params" and k in BATCH_SET) else "DIFF"
                rep.add("B", f"{label} {block}.{k}", status, published=a, rerun=b)
            if dd["only_published"]:
                rep.add("B", f"{label} {block} keys only in published", "INFO", detail=dd["only_published"])
            if dd["only_rerun"]:
                rep.add(
                    "B",
                    f"{label} {block} keys only in rerun ({len(dd['only_rerun'])})",
                    "INFO",
                    detail=dd["only_rerun"],
                )

    # ------------------------------------------------------------------ C, D
    rep.header("C. Crop box")
    pub_crop = read_csv_table(PUB / "configs/detected_crops.csv")
    new_crop_path = R / "configs/detected_crops.csv"
    crop_cols = ["crop_z_min", "crop_z_max", "crop_y_min", "crop_y_max", "crop_x_min", "crop_x_max"]
    pc = [int(pub_crop[0][c]) for c in crop_cols]
    nc = None
    if new_crop_path.is_file():
        t = [r for r in read_csv_table(new_crop_path) if r.get("file_stem") == STEM]
        nc = [int(float(t[-1][c])) for c in crop_cols] if t else None
    rep.add(
        "C", "detected_crops.csv", "MISSING" if nc is None else ("OK" if nc == pc else "DIFF"), published=pc, rerun=nc
    )

    rep.header("D. Black-reference median cache")
    pub_br = sorted((PUB / "preprocessed/cache").glob("br_median_br_20260622_*.npz"))
    new_br = sorted((R / "preprocessed/cache").glob("br_median_br_20260622_*.npz"))
    if not new_br:
        rep.add("D", "br_median npz", "MISSING")
    else:
        a, b = np.load(pub_br[0]), np.load(new_br[-1])
        for k in sorted(set(a.files) | set(b.files)):
            if k not in a.files or k not in b.files:
                rep.add("D", f"br_median[{k}]", "DIFF", detail="key on one side only")
                continue
            dd = image_diff(a[k], b[k])
            rep.add("D", f"br_median[{k}]", "OK" if dd.get("voxels_differing") == 0 else "DIFF", detail=dd)
    for name in ("BR_info.txt",):
        p, q = (
            PUB / "preprocessed/BROffsetCorrected_Crop" / SCENE / name,
            R / "preprocessed/BROffsetCorrected_Crop" / SCENE / name,
        )
        if q.is_file():
            same = p.read_text(errors="replace") == q.read_text(errors="replace")
            rep.add(
                "D", name, "OK" if same else "INFO", detail=None if same else "text differs (paths/timestamps expected)"
            )

    # ------------------------------------------------------------------ E, F
    rep.header("E. Preprocessing stage images")
    for t in parse_tp_list(args.timepoints):
        for folder, ch in STAGES:
            rel = f"preprocessed/{folder}/{SCENE}/{SCENE}_C{ch}_T{t:04d}.tif"
            p, q = PUB / rel, R / rel
            if not p.is_file():
                if q.is_file():
                    rep.add("E", rel, "INFO", detail="rerun only")
                continue
            if not q.is_file():
                rep.add("E", rel, "MISSING")
                continue
            same_file = sha256(p) == sha256(q)
            dd = image_diff(tifffile.imread(p), tifffile.imread(q))
            dd["file_identical"] = same_file
            rep.add("E", rel, "OK" if dd.get("voxels_differing") == 0 else "DIFF", detail=dd)

    rep.header("F. Z-attenuation QC tables, denoise float stats, selfcal recast")
    qc = f"preprocessed/BROffsetCorrected_AttenuationCorrected_Crop/{SCENE}/QC_Diagnostics"
    for name in ("z_fit_params.csv", "time_model_params.csv", "z_time_gains.csv", "time_model_series.csv"):
        p, q = PUB / qc / name, R / qc / name
        if not q.is_file():
            rep.add("F", f"{qc}/{name}", "MISSING")
            continue
        dd = numeric_table_diff(read_csv_table(p), read_csv_table(q))
        same = (
            not dd.get("max_abs_diff_by_column")
            and not dd.get("text_cells_differing")
            and dd["rows"][0] == dd["rows"][1]
        )
        rep.add("F", f"{qc}/{name}", "OK" if same else "DIFF", detail=dd)
    for name in ("float_stats_ch1.json", "float_stats.json"):
        p, q = PUB / "preprocessed" / DEN / SCENE / name, R / "preprocessed" / DEN / SCENE / name
        if not q.is_file():
            rep.add("F", name, "MISSING")
            continue
        a, b = dict(flat_numbers(json.loads(p.read_text()))), dict(flat_numbers(json.loads(q.read_text())))
        diff = {k: [a[k], b[k]] for k in a if k in b and a[k] != b[k]}
        rep.add("F", name, "OK" if not diff else "DIFF", detail=diff or None)
    sc = R / "preprocessed" / DEN / SCENE / "selfcal_recast.json"
    if sc.is_file():
        vals = dict(flat_numbers(json.loads(sc.read_text())))
        rep.add("F", "selfcal_recast.json (published: run-1 log line)", "INFO", published=PUB_SELFCAL, rerun=vals)
        for key, ref in PUB_SELFCAL.items():
            hits = {k: v for k, v in vals.items() if k.split(".")[-1] == key}
            for k, v in hits.items():
                rep.add("F", f"selfcal {k}", "OK" if round(v, 4) == ref else "DIFF", published=ref, rerun=v)
    else:
        rep.add(
            "F",
            "selfcal_recast.json",
            "INFO",
            detail="no sidecar in the rerun; compare the run log's 'selfcal ch1' line with the published one by hand",
        )

    # ------------------------------------------------------------------ G
    rep.header("G. Label-free masks (published 2026-09-24 run)")
    seg_dir = f"segmented/LabelFree_Crop_3d_flows/{SCENE}"
    pinned_seg = {
        r[0]: r[1]
        for r in csv.reader(open(GUIDE / "paper_params/processing_parameters_20260924_132637.csv", encoding="utf-8"))
        if r
    }
    pub_seg_receipts = {}
    for p in sorted(
        (PUB / "performance_reports/provenance_run" / SCENE).glob("provenance_segmentation_run_20260924_*.json")
    ):
        d = json.loads(p.read_text())
        m = re.search(r"_T(\d{4})\.tif$", d["request_params"].get("nuclei_input_override", ""))
        if m:
            extra = d["request_params"]["extra_params"]
            differs = sorted(
                k
                for k in set(pinned_seg) | set(extra)
                if k not in ("Parameter", "_seg_allow_compartment_split")
                and str(extra.get(k)) != str(pinned_seg.get(k))
            )
            pub_seg_receipts[int(m.group(1))] = (p.name, d.get("success"), differs)
    for t in parse_tp_list(args.mask_timepoints):
        rec = pub_seg_receipts.get(t)
        rep.add(
            "G",
            f"T{t:04d} published receipt",
            "INFO" if rec and rec[1] and not rec[2] else "DIFF",
            detail={"receipt": rec[0], "success": rec[1], "params_differing_from_pin": rec[2]}
            if rec
            else "no 2026-09-24 receipt",
        )
        for ch, name in ((2, "nuclei"), (3, "cells")):
            rel = f"{seg_dir}/{SCENE}_C{ch}_T{t:04d}_cp_masks.tif"
            p, q = PUB / rel, R / rel
            if not q.is_file():
                rep.add("G", rel, "MISSING")
                continue
            ms = mask_stats(tifffile.imread(p), tifffile.imread(q))
            rep.add("G", f"T{t:04d} {name} (C{ch})", "OK" if ms["identical"] else "DIFF", detail=ms)

    # ------------------------------------------------------------------ H
    rep.header("H. Figure render inputs recomputed from the rerun (T0001)")
    spacing = lf["spacing_zyx_um"]
    plane = lf["z_index"]
    zb = lf["crop_zyx"]
    region = (slice(zb[0], zb[1]), slice(zb[2], zb[3]), slice(zb[4], zb[5]))
    for key, folder, ch in (
        ("brightfield", "Raw_Crop", 0),
        ("nuclei", "LabelFree_Crop", 2),
        ("cells", "LabelFree_Crop", 3),
    ):
        q = R / f"preprocessed/{folder}/{SCENE}/{SCENE}_C{ch}_T0001.tif"
        row = rows[key]
        if not q.is_file():
            rep.add("H", f"{key} image", "MISSING")
            continue
        img = tifffile.imread(q)
        shape_ok = list(img.shape) == lf["native_shape_zyx"]
        rep.add(
            "H",
            f"{key} native shape",
            "OK" if shape_ok else "DIFF",
            published=lf["native_shape_zyx"],
            rerun=list(img.shape),
        )
        if not shape_ok:
            continue
        lim = [float(v) for v in np.percentile(img[region], (1, 99.5))]
        rep.add(
            "H",
            f"{key} display_limits",
            "OK" if lim == row["display_limits"] else "DIFF",
            published=row["display_limits"],
            rerun=lim,
        )
        planes = npz(row["plane_asset"])
        dd = image_diff(planes["image"], img[plane, region[1], region[2]])
        rep.add(
            "H",
            f"{row['plane_asset']}:image (z={plane})",
            "OK" if dd.get("voxels_differing") == 0 else "DIFF",
            detail=dd,
        )
        if "volume_asset" in row:
            dd = image_diff(npz(row["volume_asset"])["image"], img[region])
            rep.add("H", f"{row['volume_asset']}:image", "OK" if dd.get("voxels_differing") == 0 else "DIFF", detail=dd)
        if "surface_asset" not in row:
            continue
        mq = R / f"{seg_dir}/{SCENE}_C{ch}_T0001_cp_masks.tif"
        if not mq.is_file():
            rep.add("H", f"{key} masks", "MISSING")
            continue
        labels = tifffile.imread(mq)[region]
        ms = mask_stats(planes["labels"], labels[plane])
        rep.add("H", f"{row['plane_asset']}:labels (z={plane})", "OK" if ms["identical"] else "DIFF", detail=ms)
        ids, counts = np.unique(labels[labels > 0], return_counts=True)
        rep.add(
            "H",
            f"{key} instance_count",
            "OK" if ids.size == row["instance_count"] else "DIFF",
            published=row["instance_count"],
            rerun=int(ids.size),
        )
        rep.add(
            "H",
            f"{key} foreground_voxels",
            "OK" if int(counts.sum()) == row["foreground_voxels"] else "DIFF",
            published=row["foreground_voxels"],
            rerun=int(counts.sum()),
        )
        surf = npz(row["surface_asset"])
        same_counts = np.array_equal(surf["label_ids"], ids) and np.array_equal(surf["label_voxel_counts"], counts)
        rep.add(
            "H",
            f"{row['surface_asset']}:label_ids+label_voxel_counts",
            "OK" if same_counts else "DIFF",
            published=[int(surf["label_ids"].size), int(surf["label_voxel_counts"].sum())],
            rerun=[int(ids.size), int(counts.sum())],
        )
        if not args.no_surfaces:
            s = surfaces(labels, spacing)
            pub_tot = [int(surf["vertices_xyz_um"].shape[0]), int(surf["faces"].shape[0])]
            rep.add(
                "H",
                f"{row['surface_asset']} vertices/faces",
                "OK" if pub_tot == [s["vertices"], s["faces"]] else "DIFF",
                published=pub_tot,
                rerun=[s["vertices"], s["faces"]],
            )

    den_q = R / f"preprocessed/{DEN}/{SCENE}/{SCENE}_C1_T0001.tif"
    den = tifffile.imread(den_q) if den_q.is_file() else None
    td = meta["tom20_denoised"]
    if den is None:
        rep.add("H", "denoised TOM20 C1 T0001", "MISSING")
    elif list(den.shape) != td["volume_shape_zyx"]:
        rep.add("H", "denoised TOM20 shape", "DIFF", published=td["volume_shape_zyx"], rerun=list(den.shape))
        den = None
    if den is not None:
        lim = [0.0, float(np.percentile(den, 99.5))]
        rep.add(
            "H",
            "tom20_denoised display_limits",
            "OK" if lim == td["display_limits"] else "DIFF",
            published=td["display_limits"],
            rerun=lim,
        )
        z = den.shape[0] // 2
        side = 512
        y0, x0 = (den.shape[1] - side) // 2, (den.shape[2] - side) // 2
        mlim = [float(v) for v in np.percentile(den[z, y0 : y0 + side, x0 : x0 + side], (1, 99.5))]
        rep.add(
            "H",
            "megaseg/nellie display_limits",
            "OK" if mlim == meta["megaseg"]["display_limits"] else "DIFF",
            published=meta["megaseg"]["display_limits"],
            rerun=mlim,
        )
        for part in ("overview", "detail"):
            b = td[part]["source_crop_zyx"]
            crop = den[b[0] : b[1], b[2] : b[3], b[4] : b[5]]
            dd = image_diff(npz(td[part]["asset"])["image"], crop)
            rep.add("H", f"{td[part]['asset']}:image", "OK" if dd.get("voxels_differing") == 0 else "DIFF", detail=dd)

    mq = M / MEGASEG_REL
    if not mq.is_file():
        rep.add("H", "MegaSeg mask", "MISSING", detail=str(mq))
    else:
        mr = M / f"segmented/structure_megaseg_denoised/{SCENE}/first_timepoint_receipt.json"
        if mr.is_file():
            r = json.loads(mr.read_text())
            pr = json.loads(
                (PUB / f"segmented/structure_megaseg_denoised/{SCENE}/first_timepoint_receipt.json").read_text()
            )
            rep.add(
                "H",
                "MegaSeg receipt",
                "OK" if r.get("status") == "complete" else "DIFF",
                detail={k: r.get(k) for k in ("status", "seconds", "foreground_voxels", "settings", "device")},
            )
            for k in ("input", "checkpoint", "source_config", "source_code", "runner", "nellie_reference"):
                same = r.get(k, {}).get("sha256") == pr.get(k, {}).get("sha256")
                rep.add(
                    "H",
                    f"MegaSeg receipt {k}.sha256",
                    "OK" if same else ("INFO" if k in ("source_code",) else "DIFF"),
                    published=pr.get(k, {}).get("sha256", "")[:16],
                    rerun=r.get(k, {}).get("sha256", "")[:16],
                )
            rep.add("H", "MegaSeg runtime", "INFO", published=pr.get("runtime"), rerun=r.get("runtime"))
        new = tifffile.imread(mq)
        pub = tifffile.imread(PUB / MEGASEG_REL)
        ms = mask_stats(pub, new)
        rep.add("H", "MegaSeg full volume", "OK" if ms["identical"] else "DIFF", detail=ms)
        rep.add(
            "H",
            "MegaSeg foreground_voxels",
            "OK" if int((new > 0).sum()) == meta["megaseg"]["foreground_voxels"] else "DIFF",
            published=meta["megaseg"]["foreground_voxels"],
            rerun=int((new > 0).sum()),
        )
        for part in ("overview", "detail"):
            b = meta["megaseg"][part]["source_crop_zyx"]
            crop = new[b[0] : b[1], b[2] : b[3], b[4] : b[5]]
            fg = int((crop > 0).sum())
            rep.add(
                "H",
                f"MegaSeg {part} foreground_voxels",
                "OK" if fg == meta["megaseg"][part]["foreground_voxels"] else "DIFF",
                published=meta["megaseg"][part]["foreground_voxels"],
                rerun=fg,
            )
            if not args.no_surfaces:
                surf = npz(meta["megaseg"][part]["surface_asset"])
                s = surfaces(crop, spacing)
                pub_tot = [int(surf["vertices_xyz_um"].shape[0]), int(surf["faces"].shape[0])]
                rep.add(
                    "H",
                    f"{meta['megaseg'][part]['surface_asset']} vertices/faces",
                    "OK" if pub_tot == [s["vertices"], s["faces"]] else "DIFF",
                    published=pub_tot,
                    rerun=[s["vertices"], s["faces"]],
                )
        if den is not None:
            z, y0, x0 = den.shape[0] // 2, (den.shape[1] - 512) // 2, (den.shape[2] - 512) // 2
            dd = mask_stats(npz("megaseg.npz")["labels"], new[z, y0 : y0 + 512, x0 : x0 + 512])
            rep.add(
                "H",
                "megaseg.npz:labels (z=35 plane, not a render input)",
                "OK" if dd["identical"] else "DIFF",
                detail=dd,
            )
    nq = M / NELLIE_REL
    if nq.is_file():
        same = sha256(nq) == GUIDE_SOURCES[NELLIE_REL][1]
        rep.add("H", "Nellie labels (not rerun: the published labels are reused)", "OK" if same else "DIFF")
    rep.add(
        "H",
        "nellie_overview_3d.npz / nellie_detail_3d.npz",
        "INFO",
        detail="not rerun (no record of the Nellie run, guide open issue 2); the detail crop anchored on Nellie id 387 is unchanged",
    )

    counts = rep.write()
    sys.exit(1 if args.strict and (counts["DIFF"] or counts["MISSING"]) else 0)


if __name__ == "__main__":
    main()
