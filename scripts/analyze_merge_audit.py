"""Analyse merge-fragments audit CSVs across a timelapse run.

Reads every ``*_audit.csv`` in a directory, aggregates per-timepoint
statistics, flags outliers using a rolling local mean / std baseline,
and writes a summary CSV plus a console report.

Usage (PowerShell or CMD):

    python scripts/analyze_merge_audit.py ^
        "F:\Lattice_20260220_AICS61_H2B\segmented\FixedOffsetCorrected_Denoised_Crop_3d_flows\20260220_H2B lumenoid_concatenated_4 stacks_5min_tp100-399_S0_merged_v2"

Optional flags:
    --window N      Rolling window size for baseline stats (default: 11).
    --z-threshold F Z-score threshold for outlier flagging (default: 2.5).
    --min-rel F     The --min-volume-rel used at run time (informational only,
                    helps the script comment on whether the filter is biting).
    --summary-name  Filename for the summary CSV (default: _summary.csv).
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import StatisticsError, mean, median, stdev

RULE_BUCKETS = ("A", "B", "C", "AC", "C-miss", "filtered")
TP_REGEX = re.compile(r"T(\d{4})", re.IGNORECASE)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("directory", type=Path, help="Directory containing *_audit.csv files")
    p.add_argument("--window", type=int, default=11, help="Rolling baseline window (default 11)")
    p.add_argument("--z-threshold", type=float, default=2.5, help="Z-score flag threshold (default 2.5)")
    p.add_argument("--min-rel", type=float, default=None, help="Informational: the --min-volume-rel used at run time")
    p.add_argument("--summary-name", type=str, default="_summary.csv", help="Summary CSV filename")
    return p.parse_args()


def extract_tp(stem: str) -> int | None:
    m = TP_REGEX.search(stem)
    return int(m.group(1)) if m else None


def aggregate_audit(path: Path) -> dict:
    """One row per audit CSV: rule counts, volume stats, fragment-size stats."""
    counts: dict[str, int] = dict.fromkeys(RULE_BUCKETS, 0)
    filtered_vols: list[int] = []
    merged_pair_vols: list[int] = []
    c_miss_psi_mins: list[float] = []
    c_miss_vol_maxes: list[int] = []
    total_rows = 0
    with path.open("r", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            total_rows += 1
            rule = (row.get("rule") or "").strip()
            counts[rule] = counts.get(rule, 0) + 1
            try:
                vol_a = int(float(row.get("vol_a", 0) or 0))
                vol_b = int(float(row.get("vol_b", 0) or 0))
                psi_a = float(row.get("psi_a", 0) or 0)
                psi_b = float(row.get("psi_b", 0) or 0)
            except (TypeError, ValueError):
                continue
            if rule == "filtered":
                filtered_vols.append(vol_a)
            elif rule in ("A", "B", "C", "AC"):
                merged_pair_vols.append(max(vol_a, vol_b))
            elif rule == "C-miss":
                c_miss_psi_mins.append(min(psi_a, psi_b))
                c_miss_vol_maxes.append(max(vol_a, vol_b))

    return {
        "path": path,
        "tp": extract_tp(path.stem),
        "rows": total_rows,
        "ruleA": counts["A"] + counts["AC"],
        "ruleB": counts["B"],
        "ruleC": counts["C"] + counts["AC"],
        "ruleAC": counts["AC"],
        "cmiss": counts["C-miss"],
        "filtered": counts["filtered"],
        "filtered_vols": filtered_vols,
        "merged_pair_vol_max": max(merged_pair_vols, default=0),
        "merged_pair_vol_median": median(merged_pair_vols) if merged_pair_vols else 0,
        "cmiss_psi_min_median": median(c_miss_psi_mins) if c_miss_psi_mins else None,
        "cmiss_vol_max_median": median(c_miss_vol_maxes) if c_miss_vol_maxes else None,
    }


def rolling_stats(values: list[float], window: int) -> list[tuple[float, float]]:
    """Return (mean, stdev) per index using a centred rolling window."""
    out: list[tuple[float, float]] = []
    half = window // 2
    for i in range(len(values)):
        lo = max(0, i - half)
        hi = min(len(values), i + half + 1)
        chunk = values[lo:hi]
        try:
            out.append((mean(chunk), stdev(chunk) if len(chunk) > 1 else 0.0))
        except StatisticsError:
            out.append((0.0, 0.0))
    return out


def z_outliers(values: list[float], window: int, threshold: float) -> list[bool]:
    stats = rolling_stats(values, window)
    flags: list[bool] = []
    for v, (m, s) in zip(values, stats, strict=False):
        if s <= 0:
            flags.append(False)
            continue
        z = abs(v - m) / s
        flags.append(z >= threshold)
    return flags


def fmt_int_list(xs: list[int]) -> str:
    return f"[{min(xs)}-{max(xs)}] median={int(median(xs))}" if xs else "empty"


def main() -> int:
    args = parse_args()
    audit_dir: Path = args.directory
    if not audit_dir.is_dir():
        print(f"Error: {audit_dir} is not a directory", file=sys.stderr)
        return 1

    audit_files = sorted(audit_dir.glob("*_audit.csv"))
    if not audit_files:
        print(f"Error: no *_audit.csv files in {audit_dir}", file=sys.stderr)
        return 1

    print(f"Found {len(audit_files)} audit files in {audit_dir}")
    print(f"Window={args.window}  z_threshold={args.z_threshold}")
    print()

    # Aggregate each CSV.
    rows = []
    for p in audit_files:
        try:
            rows.append(aggregate_audit(p))
        except Exception as exc:
            print(f"WARN: failed to parse {p.name}: {exc}", file=sys.stderr)

    rows = [r for r in rows if r["tp"] is not None]
    rows.sort(key=lambda r: r["tp"])
    if not rows:
        print("No timepoints could be parsed (no Tnnnn pattern in filenames)", file=sys.stderr)
        return 1

    # Continuity check: warn on missing timepoints.
    tps = [r["tp"] for r in rows]
    expected = set(range(min(tps), max(tps) + 1))
    missing = sorted(expected - set(tps))
    if missing:
        print(f"!! Missing timepoints between T{min(tps):04d} and T{max(tps):04d}: {len(missing)} gaps")
        if len(missing) <= 20:
            print(f"   Missing: {[f'T{m:04d}' for m in missing]}")
        else:
            print(f"   First 20: {[f'T{m:04d}' for m in missing[:20]]} ...")
        print()

    # Rolling outlier detection on the four signals most likely to flag a glitch.
    series = {
        "ruleA": [r["ruleA"] for r in rows],
        "ruleC": [r["ruleC"] for r in rows],
        "filtered": [r["filtered"] for r in rows],
        "rows": [r["rows"] for r in rows],
    }
    flags: dict[str, list[bool]] = {k: z_outliers(v, args.window, args.z_threshold) for k, v in series.items()}

    # Per-TP outlier consolidation.
    outliers_by_tp: dict[int, list[str]] = defaultdict(list)
    for k, vals in flags.items():
        for r, fl in zip(rows, vals, strict=False):
            if fl:
                outliers_by_tp[r["tp"]].append(k)

    # Summary CSV.
    summary_path = audit_dir / args.summary_name
    with summary_path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "tp",
                "audit_rows",
                "ruleA",
                "ruleB",
                "ruleC",
                "ruleAC",
                "ruleC_only",
                "cmiss",
                "filtered",
                "filtered_vol_min",
                "filtered_vol_max",
                "filtered_vol_median",
                "merged_pair_vol_max",
                "merged_pair_vol_median",
                "cmiss_psi_min_median",
                "cmiss_vol_max_median",
                "outlier_flags",
            ]
        )
        for r in rows:
            fv = r["filtered_vols"]
            w.writerow(
                [
                    r["tp"],
                    r["rows"],
                    r["ruleA"],
                    r["ruleB"],
                    r["ruleC"],
                    r["ruleAC"],
                    r["ruleC"] - r["ruleAC"],
                    r["cmiss"],
                    r["filtered"],
                    min(fv) if fv else "",
                    max(fv) if fv else "",
                    int(median(fv)) if fv else "",
                    r["merged_pair_vol_max"],
                    r["merged_pair_vol_median"],
                    r["cmiss_psi_min_median"] if r["cmiss_psi_min_median"] is not None else "",
                    r["cmiss_vol_max_median"] if r["cmiss_vol_max_median"] is not None else "",
                    "|".join(outliers_by_tp.get(r["tp"], [])),
                ]
            )
    print(f"Wrote per-TP summary: {summary_path}")
    print()

    # Aggregate stats across the whole run.
    n_tps = len(rows)
    total = {k: sum(r[k] for r in rows) for k in ("ruleA", "ruleB", "ruleC", "ruleAC", "cmiss", "filtered")}

    def stats(key: str) -> tuple[float, float, float, float]:
        vals = [r[key] for r in rows]
        return (min(vals), max(vals), mean(vals), median(vals))

    print("=" * 70)
    print(f"OVERALL — {n_tps} timepoints (T{tps[0]:04d}-T{tps[-1]:04d})")
    print("=" * 70)
    print(f"{'signal':<10} {'min':>6} {'max':>6} {'mean':>8} {'median':>8} {'total':>10}")
    for k in ("ruleA", "ruleB", "ruleC", "ruleAC", "cmiss", "filtered"):
        mn, mx, mu, med = stats(k)
        print(f"{k:<10} {mn:>6.0f} {mx:>6.0f} {mu:>8.1f} {med:>8.0f} {total[k]:>10}")

    # Param-tuning heuristics.
    print()
    print("=" * 70)
    print("PARAMETER-TUNING ASSESSMENT")
    print("=" * 70)
    issues: list[str] = []

    if total["ruleB"] == 0:
        issues.append(
            "Rule B never fired. Not a bug -- the sphericity floor "
            "(--sphericity-min 0.60) is hard to clear post-merge on label "
            "masks. Lower to 0.55 or drop --sphericity-gain-min to 0.01 if "
            "you want shape-validated merges to appear in audits."
        )
    elif total["ruleB"] < n_tps * 0.5:
        issues.append(
            f"Rule B fired only {total['ruleB']} times in {n_tps} timepoints. "
            "Lower --sphericity-min from 0.60 to 0.55 if you expect more "
            "sphericity-improving mitotic merges."
        )

    # C-miss heuristic (only if --audit-misses was on).
    if total["cmiss"] > 0:
        cmiss_pairs_with_low_psi = sum(
            1 for r in rows if r["cmiss_psi_min_median"] is not None and r["cmiss_psi_min_median"] < 0.50
        )
        if cmiss_pairs_with_low_psi > n_tps * 0.10:
            issues.append(
                f"{cmiss_pairs_with_low_psi} timepoints have C-miss rows with "
                "median min(psi) < 0.50 -- pairs that look fragment-like but "
                "still got rejected. Likely the psi_drop_max guard biting. "
                "Try raising --cross-contact-psi-drop-max from 0.15 to 0.20."
            )

    # Filtered-volume sanity.
    high_filter_tps = [r["tp"] for r in rows if r["filtered"] > 25]
    if high_filter_tps:
        issues.append(
            f"{len(high_filter_tps)} timepoints have >25 filtered labels "
            f"(TPs {high_filter_tps[:5]}...). Check whether these are real "
            "apoptotic debris or whether the segmentation degraded. "
            "Look at the 'filtered_vol_median' column in the summary CSV: "
            "real debris is typically <5%% of median nucleus volume; lost "
            "real cells would be 20%%+."
        )

    # Filtered-volume distribution check (run-wide).
    all_fv = [v for r in rows for v in r["filtered_vols"]]
    if all_fv:
        fv_med = median(all_fv)
        fv_max = max(all_fv)
        median_nucleus_vol = median([r["merged_pair_vol_median"] for r in rows if r["merged_pair_vol_median"] > 0])
        if median_nucleus_vol and fv_med > median_nucleus_vol * 0.30:
            issues.append(
                f"Median filtered volume ({fv_med:.0f}) is >30%% of typical "
                f"merged-pair volume ({median_nucleus_vol:.0f}). The filter "
                "may be removing legitimate small nuclei. Consider lowering "
                "--min-volume-rel from {0.15} to 0.10."
            )

    if not issues:
        print("No parameter-tuning issues detected. Settings look healthy across the run.")
    else:
        for i, msg in enumerate(issues, start=1):
            print(f"{i}. {msg}")
            print()

    # Flagged timepoints for human inspection.
    print()
    print("=" * 70)
    print("TIMEPOINTS FLAGGED FOR HUMAN INSPECTION")
    print("=" * 70)
    if not outliers_by_tp:
        print("No outliers flagged.")
    else:
        print(f"{'TP':>6}  {'flags':<28}  {'rows':>5}  {'ruleA':>5}  {'ruleC':>5}  {'filt':>5}")
        for tp in sorted(outliers_by_tp):
            r = next(rr for rr in rows if rr["tp"] == tp)
            fl = ",".join(outliers_by_tp[tp])
            print(f"T{tp:04d}  {fl:<28}  {r['rows']:>5}  {r['ruleA']:>5}  {r['ruleC']:>5}  {r['filtered']:>5}")
        print()
        print(f"Total flagged: {len(outliers_by_tp)}/{n_tps} ({100 * len(outliers_by_tp) / n_tps:.1f}%%)")
        print("Open the top-flagged TPs in napari to verify the merged output is sensible.")

    # Filter-volume diagnostic: are filtered labels real debris or lost cells?
    # Compares each TP's median filtered-label volume against its median
    # merged-pair volume (a proxy for typical nucleus size). Real debris
    # sits well below 10 % of nucleus median; loss of real cells shows up
    # at 20 %+. Always print for TPs with notable filter counts so the
    # diagnostic doesn't depend on shell-specific filter syntax.
    high_filter_rows = [
        r for r in rows if r["filtered"] > 25 and r["filtered_vols"] and r["merged_pair_vol_median"] > 0
    ]
    if high_filter_rows:
        print()
        print("=" * 70)
        print("FILTER-VOLUME DIAGNOSTIC — high-filtered timepoints (>25 labels)")
        print("=" * 70)
        print("ratio = filtered_vol_median / merged_pair_vol_median")
        print("  <0.05 = clear debris (filter correct)")
        print("  0.05-0.20 = borderline (worth eyeballing in napari)")
        print("  >0.20 = possibly losing real small cells (lower --min-volume-rel)")
        print()
        header = f"{'TP':>6}  {'filt':>4}  {'vol_min':>8}  {'vol_med':>8}  {'vol_max':>8}  {'nuc_med':>8}  {'ratio':>6}"
        print(header)
        for r in high_filter_rows:
            fv = r["filtered_vols"]
            ratio = median(fv) / r["merged_pair_vol_median"]
            print(
                f"T{r['tp']:04d}  {r['filtered']:>4}  {min(fv):>8}  "
                f"{int(median(fv)):>8}  {max(fv):>8}  "
                f"{int(r['merged_pair_vol_median']):>8}  {ratio:>6.3f}"
            )
        # One-line verdict.
        all_ratios = [median(r["filtered_vols"]) / r["merged_pair_vol_median"] for r in high_filter_rows]
        med_ratio = median(all_ratios)
        if med_ratio < 0.05:
            verdict = "VERDICT: filter is removing genuine debris. --min-volume-rel is correct."
        elif med_ratio < 0.20:
            verdict = (
                f"VERDICT: median ratio {med_ratio:.3f} is borderline. "
                "Eyeball a few of these TPs in napari before locking the setting."
            )
        else:
            verdict = (
                f"VERDICT: median ratio {med_ratio:.3f} is too high. "
                "Consider lowering --min-volume-rel from 0.15 to 0.10."
            )
        print()
        print(verdict)

    return 0


if __name__ == "__main__":
    sys.exit(main())
