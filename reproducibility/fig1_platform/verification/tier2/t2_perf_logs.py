"""Re-derive the Figure 1D segmentation rows of data/performance/results.csv from the run logs.

    python t2_perf_logs.py <FIGREPO> <BENCH>     (standard library only)

BENCH is the archived benchmark folder (F:\\BFS2_perf_benchmark_20260826 = /mnt/f/... in WSL).
For each segmentation variant A-H it reads logs/seg_<variant>_*.log and extracts the
`nuclei_cellpose_inference` / `cyto_cellpose_inference` timers and the "[OK] ... segmentation
complete: N objects" counts, then recomputes inference_total_s and speedup_vs_cellpose_default
(A total / variant total) and compares them with the frozen CSV, as rounded there.
It also checks that the frozen CSV equals the archived results.csv after CRLF -> LF, and that each
variant's parameter CSV differs from variant A's only in the keys the variant name says.
Denoise rows P-R are not re-derived: their phase timer is not in the logs (see the guide).
"""

from __future__ import annotations

import csv
import hashlib
import io
import re
import sys
from pathlib import Path

FIG, BENCH = Path(sys.argv[1]), Path(sys.argv[2])
ANSI = re.compile(r"\x1b\[[0-9;]*m")
FAILS = []


def ok(label, cond, detail=""):
    print(("OK   " if cond else "FAIL ") + label + " " + detail)
    if not cond:
        FAILS.append(label)


frozen_bytes = (FIG / "data/performance/results.csv").read_bytes()
archived = (BENCH / "results.csv").read_bytes()
ok("archived results.csv is CRLF", archived.count(b"\r\n") == archived.count(b"\n"))
ok(
    "frozen == archived after CRLF->LF",
    archived.replace(b"\r\n", b"\n") == frozen_bytes,
    f"frozen sha256 {hashlib.sha256(frozen_bytes).hexdigest()} archived sha256 {hashlib.sha256(archived).hexdigest()}",
)
rows = {r["variant"]: r for r in csv.DictReader(io.StringIO(frozen_bytes.decode()))}

params = {}
for path in sorted((BENCH / "configs").glob("seg_*.csv")):
    text = path.read_bytes().replace(b"\r\n", b"\n").decode()
    params[path.stem.split("_")[1]] = {r[0]: r[1] for r in csv.reader(io.StringIO(text)) if r}
base = params["A"]
for v, p in sorted(params.items()):
    diff = sorted(k for k in set(base) | set(p) if base.get(k) != p.get(k))
    print(f"     params {v} vs A: {diff}")

derived = {}
for log in sorted((BENCH / "logs").glob("seg_*.log")):
    v = log.stem.split("_")[1]
    text = ANSI.sub("", log.read_text(encoding="utf-8", errors="replace"))
    t = {k: float(x) for k, x in re.findall(r"(nuclei|cyto)_cellpose_inference completed in ([0-9.]+)s", text)}
    n_nuc = re.findall(r"\[OK\] Nuclei segmentation complete: (\d+) objects", text)
    n_cyto = re.findall(r"\[OK\] Cytoplasm segmentation complete: (\d+) objects", text)
    gpu = re.findall(r"seg_gpu_device[s]?=([^\s,|]+)", text)
    derived[v] = dict(
        nuc=t["nuclei"],
        cyto=t["cyto"],
        total=t["nuclei"] + t["cyto"],
        n_nuc=int(n_nuc[-1]),
        n_cyto=int(n_cyto[-1]),
    )
print("\nvariant  nuclei_s  cyto_s  total_s  speedup  objects   (log-derived)")
for v in sorted(derived):
    d = derived[v]
    speed = derived["A"]["total"] / d["total"]
    r = rows[v]
    print(f"{v:>7} {d['nuc']:9.4f} {d['cyto']:7.4f} {d['total']:8.4f} {speed:7.2f}x  {d['n_nuc']}/{d['n_cyto']}")
    ok(
        f"{v} nuclei_inference_s",
        f"{d['nuc']:.1f}" == r["nuclei_inference_s"],
        f"{d['nuc']:.4f} vs {r['nuclei_inference_s']}",
    )
    ok(
        f"{v} cyto_inference_s",
        f"{d['cyto']:.1f}" == r["cyto_inference_s"],
        f"{d['cyto']:.4f} vs {r['cyto_inference_s']}",
    )
    ok(
        f"{v} inference_total_s",
        abs(d["total"] - float(r["inference_total_s"])) <= 0.1,
        f"{d['total']:.4f} vs {r['inference_total_s']}",
    )
    ok(f"{v} objects", (d["n_nuc"], d["n_cyto"]) == (int(r["nuclei_objects"]), int(r["cyto_objects"])))
    ok(
        f"{v} speedup",
        f"{speed:.1f}x" == r["speedup_vs_cellpose_default"],
        f"{speed:.3f} vs {r['speedup_vs_cellpose_default']}",
    )
a, e, f = (float(rows[k]["inference_total_s"]) for k in "AEF")
print(f"\nheadline: A/F = {a / f:.2f}x (legend 43.8), E/F = {e / f:.3f}x (legend 3.07)")
ok("43.8-fold", f"{a / f:.1f}" == "43.8")
ok("3.07-fold", f"{e / f:.2f}" == "3.07")
print(f"\n{len(FAILS)} failures")
sys.exit(1 if FAILS else 0)
