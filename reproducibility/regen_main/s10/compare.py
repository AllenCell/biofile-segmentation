"""Figure S10 A/B rerun on main: put the new numbers beside the published ones. CPU only, run after run_s10.sh.

    python -I compare.py                                   # rerun in ./results -> ./compare
    python -I compare.py --rerun-dir DIR --out-dir DIR
    python -I compare.py --selftest                        # reduce the OCTOBER run itself; must equal the published table

What the published S10 A/B table is
-----------------------------------
bfs-paper-figures `data/performance/results.csv` (11 rows = Table S4 "Single-stack throughput"), reduced by
`scripts/reduce_october_throughput.py` from the October 22 run (F:\\BFS2_perf_benchmark_20261022, BFS 2f8bea617):
segmentation `inference_total_s` = nuclei + cyto `*_cellpose_inference` timers, mean over run1/run2 for A/E/F/G and
one run for B/C/D; label counts from the saved masks; denoise = the `Resolved cp3_python` -> `[Denoise] Complete`
span, P cold, P2 warm, Q, R = mean of R and R2 (the engine-build run is excluded). This script applies the same
reduction to the rerun, so the two tables have the same columns.

What "reproduces" means here
----------------------------
A timing can only reproduce up to run-to-run variation, and the only measured variation is the published run's own
repeats: A/E/F/G were timed twice and R twice, on one machine, one commit, one session. TOLERANCE for a quantity is
the largest relative difference |x1 - x2| / mean(x1, x2) between the two repeats of any configuration of that stage,
taken from the published per-run receipts (computed below, not assumed). A rerun value reproduces when
|rerun / published - 1| <= that tolerance. Ratios (speedups, the legend's E/F and P2/R) get the sum of the two
relative tolerances. Only the repeat pairs exist, so the tolerance is a small-sample estimate (4 segmentation
pairs, 1 denoise pair) and is reported with the variant it came from.

The rerun changes things the published repeats never varied: the code (df2b8ce56 vs 2f8bea617; #864 changed the
TensorRT export), the platform (WSL2 vs native Windows), torch 2.15/TensorRT 11.4 vs 2.14.1/11.1, and the driver.
A value outside tolerance is therefore reported with its size and direction, not hidden; it is most expected for the
TensorRT rows (F, G, R). Separately, three things should hold exactly, as they did in October: every row succeeded
with the intended backend engaged; repeat runs and engine-build vs cached-engine runs give identical arrays; and
saved-mask label counts are compared with the published ones (equal, or the difference is listed). Mask and denoised
array agreement with the October outputs is reported for context; it is not a timing criterion.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import statistics
import sys
from pathlib import Path

import numpy as np
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))
import repro_settings  # noqa: E402  (the guide's settings; repro_settings.resolve: a recorded path's archive copy)

REPO = Path(__file__).resolve().parents[3]  # the BFS checkout this file is in
HERE = Path(__file__).resolve().parent
FIG = repro_settings.figrepo() / "data/performance"
OCT_RESULTS = repro_settings.resolve("/mnt/f/BFS2_perf_benchmark_20261022/results")  # archived
SCENE = "3500008816_20260624_B2_1_S0"
COMP = {"nuclei": "C4", "cell": "C5"}
SEG = ["A_cp_default", "B_bf16", "C_roi", "D_ds2", "E_roi_ds2", "F_trt_roi_ds2", "G_trt_only"]
DEN = [("P", ["den_P_cold"], "PyTorch", "fp32"), ("P2", ["den_P_warm"], "PyTorch", "fp32"),
       ("Q", ["den_Q"], "PyTorch", "bf16"), ("R", ["den_R", "den_R2"], "TensorRT", "fp16")]  # fmt: skip
TABLE_COLS = [
    "variant", "stage", "backend", "precision", "roi_crop", "downsample", "dims_processed", "n_stacks",
    "n_timed_runs", "nuclei_inference_s", "cyto_inference_s", "nuclei_objects", "cyto_objects",
    "inference_total_s", "wall_s", "inference_min_s", "inference_max_s", "wall_min_s", "wall_max_s",
    "speedup_vs_cellpose_default", "notes",
]  # fmt: skip
WT_BFS2 = str(REPO / "bfs2/__init__.py")


def read_rows(path: Path) -> list[dict[str, str]]:
    # The archived receipts in the figures repo keep escaped CRLF separators (see reduce_october_throughput.py).
    text = path.read_bytes().decode("utf-8-sig").replace("\\r\\n", "\n")
    return list(csv.DictReader(io.StringIO(text, newline="")))


def run_rows(root: Path, sub: str) -> list[dict[str, str]]:
    p = root / sub / "results.csv"
    return read_rows(p) if p.exists() else []


def ok(row: dict[str, str]) -> bool:
    return row.get("succeeded") == "True" and row.get("returncode") == "0"


def mask_path(root: Path, run: str, variant: str, comp: str) -> Path:
    return root / run / "outputs" / variant / SCENE / f"{SCENE}_{COMP[comp]}_T0001_cp_masks.tif"


def label_count(a: np.ndarray) -> int:
    if a.max() < 50_000_000:
        return int(np.count_nonzero(np.bincount(a.ravel())[1:]))
    return int(np.unique(a[a > 0]).size)


def match(a: np.ndarray, b: np.ndarray) -> dict:
    """Object matching, as the October compare_s10.py: one-to-one at IoU > 0.5, plus foreground Dice."""
    a, b = a.ravel(), b.ravel()
    fg = (a > 0) | (b > 0)
    av, bv = a[fg].astype(np.int64), b[fg].astype(np.int64)
    ids_a, area_a = np.unique(a[a > 0], return_counts=True)
    ids_b, area_b = np.unique(b[b > 0], return_counts=True)
    both = (av > 0) & (bv > 0)
    m = int(b.max()) + 1
    pair, inter = np.unique(av[both] * m + bv[both], return_counts=True)
    pa, pb = pair // m, pair % m
    iou = inter / (area_a[np.searchsorted(ids_a, pa)] + area_b[np.searchsorted(ids_b, pb)] - inter)
    tp = int((iou > 0.5).sum())
    n = len(ids_a) + len(ids_b)
    fa, fb = a > 0, b > 0
    return {
        "n_a": len(ids_a),
        "n_b": len(ids_b),
        "f1_0_5": round(2 * tp / n, 4) if n else 1.0,
        "mean_matched_iou": round(float(iou[iou > 0.5].mean()), 4) if tp else float("nan"),
        "fg_dice": round(2 * int((fa & fb).sum()) / (int(fa.sum()) + int(fb.sum())), 6),
        "label_voxels_differ": int((a != b).sum()),
    }


def reduce(root: Path, note: str) -> tuple[list[dict], dict]:
    """The reduce_october_throughput.py reduction, with label counts read from the saved masks."""
    counts: dict[tuple[str, str], int | None] = {}
    for v in SEG:
        for comp in COMP:
            p = mask_path(root, "run1", v, comp)
            counts[v, comp] = label_count(tifffile.imread(p)) if p.exists() else None
    runs = run_rows(root, "run1") + run_rows(root, "run2")
    good = [r for r in runs if ok(r) and r["nuclei_inference_s"] and r["cyto_inference_s"]]
    a_times = [
        float(r["nuclei_inference_s"]) + float(r["cyto_inference_s"]) for r in good if r["variant"] == "A_cp_default"
    ]
    baseline = statistics.mean(a_times) if a_times else float("nan")
    rows, failures = [], []
    for variant in SEG:
        group = [r for r in good if r["variant"] == variant]
        failures += [f"{r['variant']} rc={r['returncode']}" for r in runs if r["variant"] == variant and not ok(r)]
        if not group:
            continue
        code = variant[0]
        times = [float(r["nuclei_inference_s"]) + float(r["cyto_inference_s"]) for r in group]
        walls = [float(r["wall_s"]) for r in group]
        rows.append(
            dict(
                variant=code, stage="segment", backend="TensorRT" if code in "FG" else "PyTorch",
                precision="fp16/fp32" if code in "FG" else ("bf16" if code == "B" else "fp32"),
                roi_crop="on" if code in "CEF" else "off", downsample=2 if code in "DEF" else 1,
                dims_processed=group[0]["dims"], n_stacks=1, n_timed_runs=len(group),
                nuclei_inference_s=statistics.mean(float(r["nuclei_inference_s"]) for r in group),
                cyto_inference_s=statistics.mean(float(r["cyto_inference_s"]) for r in group),
                nuclei_objects=counts[variant, "nuclei"], cyto_objects=counts[variant, "cell"],
                inference_total_s=statistics.mean(times), wall_s=statistics.mean(walls),
                inference_min_s=min(times), inference_max_s=max(times), wall_min_s=min(walls), wall_max_s=max(walls),
                speedup_vs_cellpose_default=f"{baseline / statistics.mean(times):.6f}x", notes=note,
            )
        )  # fmt: skip
    cold_rows = [r for r in run_rows(root, "den_P_cold") if ok(r) and r["denoise_phase_s"]]
    cold = float(cold_rows[0]["denoise_phase_s"]) if cold_rows else float("nan")
    for code, folders, backend, precision in DEN:
        group = [r for f in folders for r in run_rows(root, f) if ok(r) and r["denoise_phase_s"]]
        failures += [f"{f} rc={r['returncode']}" for f in folders for r in run_rows(root, f) if not ok(r)]
        if not group:
            continue
        times = [float(r["denoise_phase_s"]) for r in group]
        walls = [float(r["wall_s"]) for r in group]
        rows.append(
            dict(
                variant=code, stage="denoise", backend=backend, precision=precision, roi_crop="-", downsample="-",
                dims_processed="197x810x803 x2ch", n_stacks=1, n_timed_runs=len(group), nuclei_inference_s="",
                cyto_inference_s="", nuclei_objects="", cyto_objects="", inference_total_s=statistics.mean(times),
                wall_s=statistics.mean(walls), inference_min_s=min(times), inference_max_s=max(times),
                wall_min_s=min(walls), wall_max_s=max(walls),
                speedup_vs_cellpose_default=f"{cold / statistics.mean(times):.6f}x", notes=note,
            )
        )  # fmt: skip
    return rows, {"failed_rows": failures, "label_counts_run1": {f"{v}/{c}": n for (v, c), n in counts.items()}}


def tolerances(pub_runs: Path) -> dict:
    """Largest relative repeat difference per stage and metric, from the published per-run receipts."""
    seg = run_rows(pub_runs, "run1") + run_rows(pub_runs, "run2")
    metrics = {
        ("segment", "inference_total_s"): lambda r: float(r["nuclei_inference_s"]) + float(r["cyto_inference_s"]),
        ("segment", "nuclei_inference_s"): lambda r: float(r["nuclei_inference_s"]),
        ("segment", "cyto_inference_s"): lambda r: float(r["cyto_inference_s"]),
        ("segment", "wall_s"): lambda r: float(r["wall_s"]),
    }
    tol: dict = {}
    for (stage, metric), get in metrics.items():
        per = {}
        for v in SEG:
            xs = [get(r) for r in seg if r["variant"] == v]
            if len(xs) == 2:
                per[v[0]] = abs(xs[0] - xs[1]) / statistics.mean(xs)
        worst = max(per, key=per.get)
        tol[stage, metric] = {"tol": per[worst], "from": worst, "per_variant": per}
    den = run_rows(pub_runs, "den_R") + run_rows(pub_runs, "den_R2")
    for metric, col in (("inference_total_s", "denoise_phase_s"), ("wall_s", "wall_s")):
        xs = [float(r[col]) for r in den]
        rel = abs(xs[0] - xs[1]) / statistics.mean(xs)
        tol["denoise", metric] = {"tol": rel, "from": "R", "per_variant": {"R": rel}}
    return tol


def side_by_side(pub: list[dict], new: list[dict], tol: dict) -> list[dict]:
    new_by = {(r["variant"], r["stage"]): r for r in new}
    out = []
    for p in pub:
        n = new_by.get((p["variant"], p["stage"]))
        metrics = ["inference_total_s", "wall_s"]
        if p["stage"] == "segment":
            metrics += ["nuclei_inference_s", "cyto_inference_s"]
        for m in metrics:
            t = tol[p["stage"], m]
            pv = float(p[m])
            nv = float(n[m]) if n else None
            rel = (nv / pv - 1) if nv is not None else None
            out.append(
                {
                    "variant": p["variant"], "stage": p["stage"], "metric": m, "published": pv, "rerun": nv,
                    "rerun_minus_published": None if nv is None else nv - pv,
                    "rel_diff_pct": None if rel is None else round(100 * rel, 2),
                    "published_n": p["n_timed_runs"], "rerun_n": n["n_timed_runs"] if n else 0,
                    "own_repeat_spread_pct": round(100 * t["per_variant"][p["variant"]], 3) if p["variant"] in t["per_variant"] else "",
                    "tolerance_pct": round(100 * t["tol"], 3), "tolerance_from": f"{p['stage']} {m} repeat of {t['from']}",
                    "verdict": "missing" if rel is None else ("within" if abs(rel) <= t["tol"] else ("slower" if rel > 0 else "faster")),
                }
            )  # fmt: skip
        pv_s = float(p["speedup_vs_cellpose_default"].rstrip("x"))
        nv_s = float(n["speedup_vs_cellpose_default"].rstrip("x")) if n else None
        t = 2 * tol[p["stage"], "inference_total_s"]["tol"]
        rel = None if nv_s is None else nv_s / pv_s - 1
        out.append(
            {
                "variant": p["variant"], "stage": p["stage"], "metric": "speedup_vs_cellpose_default", "published": pv_s,
                "rerun": nv_s, "rerun_minus_published": None if nv_s is None else nv_s - pv_s,
                "rel_diff_pct": None if rel is None else round(100 * rel, 2), "published_n": p["n_timed_runs"],
                "rerun_n": n["n_timed_runs"] if n else 0, "own_repeat_spread_pct": "", "tolerance_pct": round(100 * t, 3),
                "tolerance_from": "2 x the stage's inference tolerance (ratio of two timings)",
                "verdict": "missing" if rel is None else ("within" if abs(rel) <= t else ("higher" if rel > 0 else "lower")),
            }
        )  # fmt: skip
        for m in ("nuclei_objects", "cyto_objects", "dims_processed"):
            if p["stage"] != "segment":
                continue
            pv_, nv_ = str(p[m]).removesuffix(".0"), (str(n[m]) if n else None)
            out.append(
                {
                    "variant": p["variant"], "stage": p["stage"], "metric": m, "published": pv_, "rerun": nv_,
                    "rerun_minus_published": (int(nv_) - int(pv_)) if (nv_ not in (None, "None") and m != "dims_processed") else "",
                    "rel_diff_pct": "", "published_n": p["n_timed_runs"], "rerun_n": n["n_timed_runs"] if n else 0,
                    "own_repeat_spread_pct": "", "tolerance_pct": 0, "tolerance_from": "exact",
                    "verdict": "missing" if nv_ is None else ("equal" if nv_ == pv_ else "differs"),
                }
            )  # fmt: skip
    return out


def legend_ratios(table: list[dict], tol: dict) -> list[dict]:
    """The comparisons the S10 legend states: E vs F (ROI + ds2 fixed) and P2 vs R (warm PyTorch vs TensorRT)."""
    by = {r["variant"]: r for r in table}
    out = []
    for num, den, stage in (("E", "F", "segment"), ("P2", "R", "denoise")):
        for m in ("inference_total_s", "wall_s"):
            if num in by and den in by:
                out.append(
                    {
                        "ratio": f"{num}/{den} {m}", "value": float(by[num][m]) / float(by[den][m]),
                        "tolerance": 2 * tol[stage, m]["tol"],
                    }
                )  # fmt: skip
    return out


def exact_checks(root: Path) -> list[dict]:
    checks = []
    # every row: success, intended backend, the guarded bfs2
    for sub in ("warmup", "run1", "run2", "den_P_cold", "den_P_warm", "den_Q", "den_R_build", "den_R", "den_R2"):
        for r in run_rows(root, sub):
            want_trt = r["variant"] in ("F_trt_roi_ds2", "G_trt_only", "R_trt")
            checks.append(
                {"check": f"{sub}/{r['variant']} succeeded", "expected": "True rc=0", "observed": f"{r['succeeded']} rc={r['returncode']}", "pass": ok(r)}
            )  # fmt: skip
            checks.append(
                {"check": f"{sub}/{r['variant']} TensorRT engaged", "expected": str(want_trt), "observed": r["trt_engaged"], "pass": r["trt_engaged"] == str(want_trt)}
            )  # fmt: skip
            if r["stage"] == "preprocess":
                checks.append(
                    {"check": f"{sub}/{r['variant']} no TensorRT fallback", "expected": "False", "observed": r["trt_fell_back"], "pass": r["trt_fell_back"] == "False"}
                )  # fmt: skip
            log = root / sub / "logs" / f"{r['variant']}.log"
            if root.resolve() != OCT_RESULTS.resolve():
                txt = log.read_text(errors="replace") if log.exists() else ""
                checks.append(
                    {"check": f"{sub}/{r['variant']} ran bfs2 from main_now", "expected": WT_BFS2, "observed": "yes" if f"from {WT_BFS2}" in txt else "NOT FOUND", "pass": f"from {WT_BFS2}" in txt}
                )  # fmt: skip
    # determinism, as October: repeats and engine-build vs cached engine are array-identical
    for ra, rb, v in [("run1", "run2", v) for v in ("A_cp_default", "E_roi_ds2", "F_trt_roi_ds2", "G_trt_only")] + [
        ("warmup", "run1", "F_trt_roi_ds2"),
        ("warmup", "run1", "G_trt_only"),
    ]:
        for comp in COMP:
            pa, pb = mask_path(root, ra, v, comp), mask_path(root, rb, v, comp)
            if not (pa.exists() and pb.exists()):
                checks.append(
                    {
                        "check": f"masks {ra} = {rb} {v} {comp}",
                        "expected": "identical",
                        "observed": "missing",
                        "pass": False,
                    }
                )
                continue
            a, b = tifffile.imread(pa), tifffile.imread(pb)
            same = a.shape == b.shape and bool(np.array_equal(a, b))
            obs = "identical" if same else json.dumps(match(a, b))
            checks.append(
                {"check": f"masks {ra} = {rb} {v} {comp}", "expected": "identical", "observed": obs, "pass": same}
            )
    for na, nb in (("R", "R2"), ("R_build", "R")):
        for c in ("C0", "C1"):
            pa = root / "den_outputs" / na / SCENE / f"{SCENE}_{c}_T0001.tif"
            pb = root / "den_outputs" / nb / SCENE / f"{SCENE}_{c}_T0001.tif"
            if not (pa.exists() and pb.exists()):
                checks.append(
                    {
                        "check": f"denoised {na} = {nb} {c}",
                        "expected": "identical",
                        "observed": "missing",
                        "pass": False,
                    }
                )
                continue
            same = bool(np.array_equal(tifffile.imread(pa), tifffile.imread(pb)))
            checks.append(
                {
                    "check": f"denoised {na} = {nb} {c}",
                    "expected": "identical",
                    "observed": "identical" if same else "differ",
                    "pass": same,
                }
            )
    return checks


def agreement_with_october(root: Path) -> tuple[list[dict], list[dict]]:
    """Context only: rerun run1 masks and denoised outputs against the October ones (not a timing criterion)."""
    seg, den = [], []
    if not OCT_RESULTS.exists() or root.resolve() == OCT_RESULTS.resolve():
        return seg, den
    for v in SEG:
        for comp in COMP:
            pa, pb = mask_path(OCT_RESULTS, "run1", v, comp), mask_path(root, "run1", v, comp)
            row = {"variant": v, "compartment": comp}
            if pa.exists() and pb.exists():
                a, b = tifffile.imread(pa), tifffile.imread(pb)
                row["array_identical"] = a.shape == b.shape and bool(np.array_equal(a, b))
                if a.shape == b.shape:
                    row.update(match(a, b))
                else:
                    row["note"] = f"shape {a.shape} vs {b.shape}"
            else:
                row["note"] = "missing"
            seg.append(row)
    for name in ("P_cold", "P_warm", "Q", "R"):
        for c in ("C0", "C1"):
            pa = OCT_RESULTS / "den_outputs" / name / SCENE / f"{SCENE}_{c}_T0001.tif"
            pb = root / "den_outputs" / name / SCENE / f"{SCENE}_{c}_T0001.tif"
            row = {"output": name, "channel": c}
            if pa.exists() and pb.exists():
                a, b = tifffile.imread(pa).astype(np.float64), tifffile.imread(pb).astype(np.float64)
                if a.shape == b.shape:
                    d = np.abs(a - b)
                    lo, hi = np.percentile(a, [0.01, 99.99])
                    row.update(
                        identical=bool(d.max() == 0), max_abs=float(d.max()), p9999_abs=float(np.percentile(d, 99.99)),
                        max_abs_frac_range=round(float(d.max()) / (float(hi - lo) or 1.0), 6),
                        voxels_differ_frac=float((d > 0).mean()),
                        pearson_r=round(float(np.corrcoef(a.ravel(), b.ravel())[0, 1]), 7) if d.max() > 0 else 1.0,
                    )  # fmt: skip
                else:
                    row["note"] = f"shape {a.shape} vs {b.shape}"
            else:
                row["note"] = "missing"
            den.append(row)
    return seg, den


def write(rows: list[dict], path: Path, cols: list[str] | None = None) -> None:
    keys = cols or list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def md_table(rows: list[dict], cols: list[str]) -> str:
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        lines.append("| " + " | ".join("" if r.get(c) is None else str(r.get(c)) for c in cols) + " |")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rerun-dir", type=Path, default=HERE / "results")
    ap.add_argument("--out-dir", type=Path, default=HERE / "compare")
    ap.add_argument("--published-table", type=Path, default=FIG / "results.csv")
    ap.add_argument("--published-runs", type=Path, default=FIG / "october_2026" / "results")
    ap.add_argument("--selftest", action="store_true", help="reduce the October run; it must equal the published table")
    args = ap.parse_args()
    if args.selftest:
        args.rerun_dir = OCT_RESULTS
    args.out_dir.mkdir(parents=True, exist_ok=True)

    pub = read_rows(args.published_table)
    tol = tolerances(args.published_runs)
    receipt = args.rerun_dir.parent / "receipt" / "env.txt"
    head = receipt.read_text().splitlines()[:2] if receipt.exists() else []
    note = "rerun on BFS main df2b8ce56 (WSL2); saved-mask label counts; timed cached engines; " + (
        "; ".join(head) if head else "no receipt found"
    )
    new, meta = reduce(args.rerun_dir, note)
    write(new, args.out_dir / "results_rerun.csv", TABLE_COLS)

    print("# Figure S10 A/B: rerun vs published\n")
    print(f"published table: {args.published_table}\nrerun: {args.rerun_dir}\n")
    print("## Tolerance (largest relative difference between the two published repeats of one configuration)\n")
    tol_rows = [
        {"stage": s, "metric": m, "tolerance_pct": round(100 * t["tol"], 3), "from": t["from"],
         "per_variant_pct": {k: round(100 * x, 3) for k, x in t["per_variant"].items()}}
        for (s, m), t in tol.items()
    ]  # fmt: skip
    print(md_table(tol_rows, ["stage", "metric", "tolerance_pct", "from", "per_variant_pct"]) + "\n")

    sbs = side_by_side(pub, new, tol)
    write(sbs, args.out_dir / "side_by_side.csv")
    show = [
        r
        for r in sbs
        if r["metric"]
        in ("inference_total_s", "wall_s", "speedup_vs_cellpose_default", "nuclei_objects", "cyto_objects")
    ]
    print("## Side by side (the figure plots inference_total_s; the legend quotes wall_s and the speedups)\n")
    cols = [
        "variant",
        "stage",
        "metric",
        "published",
        "rerun",
        "rel_diff_pct",
        "own_repeat_spread_pct",
        "tolerance_pct",
        "verdict",
    ]
    print(md_table(show, cols) + "\n")

    ratios = []
    for name, table in (("published", pub), ("rerun", new)):
        for r in legend_ratios(table, tol):
            ratios.append({"source": name, **r})
    pr = {r["ratio"]: r["value"] for r in ratios if r["source"] == "published"}
    for r in ratios:
        if r["source"] == "rerun" and r["ratio"] in pr:
            rel = r["value"] / pr[r["ratio"]] - 1
            r["rel_diff_pct"] = round(100 * rel, 2)
            r["verdict"] = "within" if abs(rel) <= r["tolerance"] else "outside"
        r["value"] = round(r["value"], 4)
        r["tolerance"] = round(100 * r["tolerance"], 3)
    write(ratios, args.out_dir / "legend_ratios.csv")
    print("## The legend's speedups (E/F: ROI + 2x downsample, PyTorch vs TensorRT; P2/R: warm PyTorch vs TensorRT)\n")
    print(md_table(ratios, ["source", "ratio", "value", "tolerance", "rel_diff_pct", "verdict"]) + "\n")

    order_pub = [
        r["variant"]
        for r in sorted((r for r in pub if r["stage"] == "segment"), key=lambda r: -float(r["inference_total_s"]))
    ]
    order_new = [
        r["variant"]
        for r in sorted((r for r in new if r["stage"] == "segment"), key=lambda r: -float(r["inference_total_s"]))
    ]
    print(
        f"## Ordering of panel A (slowest first)\npublished {order_pub}\nrerun     {order_new}\nsame: {order_pub == order_new}\n"
    )

    checks = exact_checks(args.rerun_dir)
    write(checks, args.out_dir / "exact_checks.csv")
    failed_checks = [c for c in checks if not c["pass"]]
    print(f"## Exact checks: {len(checks) - len(failed_checks)}/{len(checks)} pass\n")
    if failed_checks:
        print(md_table(failed_checks, ["check", "expected", "observed"]) + "\n")

    seg_agree, den_agree = agreement_with_october(args.rerun_dir)
    if seg_agree:
        write(seg_agree, args.out_dir / "masks_vs_october.csv")
        print("## Context: rerun run1 masks vs the October run1 masks\n")
        print(
            md_table(
                seg_agree,
                [
                    "variant",
                    "compartment",
                    "array_identical",
                    "n_a",
                    "n_b",
                    "f1_0_5",
                    "mean_matched_iou",
                    "fg_dice",
                    "note",
                ],
            )
            + "\n"
        )
    if den_agree:
        write(den_agree, args.out_dir / "denoised_vs_october.csv")
        print("## Context: rerun denoised outputs vs the October ones\n")
        print(
            md_table(
                den_agree,
                [
                    "output",
                    "channel",
                    "identical",
                    "max_abs",
                    "max_abs_frac_range",
                    "voxels_differ_frac",
                    "pearson_r",
                    "note",
                ],
            )
            + "\n"
        )

    timing = [r for r in sbs if r["metric"] in ("inference_total_s",)]
    verdict = {
        "rerun_dir": str(args.rerun_dir),
        "rows_failed": meta["failed_rows"],
        "inference_within_tolerance": [f"{r['variant']}" for r in timing if r["verdict"] == "within"],
        "inference_outside_tolerance": {r["variant"]: r["rel_diff_pct"] for r in timing if r["verdict"] in ("slower", "faster")},
        "label_counts_differ": {f"{r['variant']} {r['metric']}": [r["published"], r["rerun"]] for r in sbs if r["metric"].endswith("_objects") and r["verdict"] != "equal"},
        "legend_ratios": {r["ratio"]: r.get("verdict") for r in ratios if r["source"] == "rerun"},
        "panel_a_order_same": order_pub == order_new,
        "exact_checks_failed": [c["check"] for c in failed_checks],
        "tolerances_pct": {f"{s} {m}": round(100 * t["tol"], 3) for (s, m), t in tol.items()},
    }  # fmt: skip
    (args.out_dir / "verdict.json").write_text(json.dumps(verdict, indent=2) + "\n", encoding="utf-8")
    print("## Verdict\n" + json.dumps(verdict, indent=2))

    if args.selftest:
        bad = []
        for p in pub:
            n = next((r for r in new if r["variant"] == p["variant"] and r["stage"] == p["stage"]), None)
            if n is None:
                bad.append(f"{p['variant']}: missing")
                continue
            for c in TABLE_COLS:
                if c == "notes":
                    continue
                pv, nv = str(p[c]), str(n[c])
                try:
                    same = abs(float(pv.rstrip("x")) - float(nv.rstrip("x"))) < 1e-9
                except ValueError:
                    same = pv == nv
                if not same:
                    bad.append(f"{p['variant']} {c}: published {pv} vs reduced {nv}")
        print(
            "\nSELFTEST:", "PASS (the reduction of the October run equals the published table)" if not bad else "FAIL"
        )
        for b in bad:
            print("  ", b)
        return 1 if bad else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
