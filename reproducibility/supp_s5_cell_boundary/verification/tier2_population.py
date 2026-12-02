"""Tier 2 CPU replay of the S5 population tables (pages 1-2, panels A-E).

Re-runs the reduction behind `bfs-figures boundary-alignment-reviewed` for Figure 3
(CAAX) from the archived per-object metric CSVs (their VAST copy), and compares the result with
data/boundary_alignment_2026-10-15/figure3/{reference_objects.csv.gz, curves.csv,
summary.csv}. The workflow normally also writes full tables into
F:\\seg_boundary_alignment_score\\matched_benchmark_tables; here FULL_TABLES is
redirected to WORK, after copying in the two caches it reads (shape and
pre-harmonisation matches), so nothing in the archive is written. No GPU metric is re-run.

usage: FIGREPO=<checkout> WORK=<new empty folder> $FIGREPO/.venv/bin/python -I tier2_population.py
"""

import hashlib
import os
import shutil
import sys
from pathlib import Path

FIG = Path(os.environ["FIGREPO"]).resolve()
WORK = Path(os.environ["WORK"]).resolve()
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))
import repro_settings  # noqa: E402

# The boundary-metric folder the published tables (figures repository, FIGREPO_COMMIT) were reduced from: the
# main defadd9e6 republish (republish_v5/s3s5), which replaced F:\\seg_boundary_alignment_score (not archived).
F = repro_settings.to_vast("D:\\BFS_repro_main_20261027\\republish_v5\\s3s5")
os.environ["CUDA_VISIBLE_DEVICES"] = ""


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


WORK.mkdir(parents=True, exist_ok=False)
tables = WORK / "matched_benchmark_tables"
tables.mkdir()
for name in ["figure3_shape.csv.gz", "figure3_preharmonization_best_matches.csv"]:
    shutil.copy2(F / "matched_benchmark_tables" / name, tables / name)
    print(f"cache {name} sha256 {sha(tables / name)}")
frozen = FIG / "data/boundary_alignment_2026-10-15"
out = WORK / "boundary_alignment_2026-10-15"
(out / "figure3").mkdir(parents=True)
shutil.copy2(frozen / "excluded_objects.csv", out / "excluded_objects.csv")
shutil.copy2(frozen / "figure3/membrane_shell.csv", out / "figure3/membrane_shell.csv")

import bfs_figures  # noqa: E402
from bfs_figures.workflows.production import boundary_alignment as ba  # noqa: E402

assert bfs_figures.__file__.startswith(str(FIG)), bfs_figures.__file__
print("bfs_figures", bfs_figures.__file__)
print("metric script", ba.METRIC_SCRIPT, sha(ba.METRIC_SCRIPT))
ba.FULL_TABLES = tables
print(ba.main(output_dir=out, exclusions=out / "excluded_objects.csv", ceiling=True, figures=(3,)))
failed = 0
for name in ["reference_objects.csv.gz", "curves.csv", "summary.csv", "provenance.json"]:
    a, b = sha(out / "figure3" / name), sha(frozen / "figure3" / name)
    failed += a != b
    print(f"{'BYTE-IDENTICAL' if a == b else 'DIFFERENT'} figure3/{name} rebuilt={a[:16]} frozen={b[:16]}")
sys.exit(1 if failed else 0)
