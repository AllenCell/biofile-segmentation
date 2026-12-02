"""Find the project CSV snapshot(s) whose rows equal a preprocessing run log's CSV-parameter block.

A BFS ProcessingLogs/*.log carries '--- Extra Parameters from CSV (N params) ---': the CSV values the
run used. This script compares that block with every candidate CSV (Parameter,Value,...) and prints
the number of differing values (case-insensitive) for each, best first.

usage: python -I match_snapshots.py <run log> <csv> [<csv> ...]
"""

import csv
import hashlib
import sys


def block(log):
    out, on = {}, False
    for line in open(log, encoding="utf-8", errors="replace"):
        if line.startswith("--- Extra Parameters"):
            on = True
            continue
        if on and line.startswith("---"):
            break
        if on and " = " in line:
            k, v = line.rstrip("\n").split(" = ", 1)
            out[k] = v
    return out


log, *candidates = sys.argv[1:]
logged = block(log)
print("log", log, "params", len(logged), "sha256", hashlib.sha256(open(log, "rb").read()).hexdigest())
rows = []
for c in candidates:
    try:
        with open(c, encoding="utf-8-sig", newline="") as f:
            cand = {r["Parameter"]: r["Value"] for r in csv.DictReader(f)}
    except (KeyError, UnicodeDecodeError, csv.Error) as e:
        print("skip", c, type(e).__name__)
        continue
    diff = sorted(k for k in logged if k in cand and logged[k].strip().lower() != cand[k].strip().lower())
    rows.append((len(diff), len(set(logged) - set(cand)), len(set(cand) - set(logged)), c, diff))
rows.sort()
for n, only_log, only_csv, c, diff in rows[:8]:
    print(f"{n:4d} differing, {only_log} only in log, {only_csv} only in csv: {c}  {diff[:12]}")
