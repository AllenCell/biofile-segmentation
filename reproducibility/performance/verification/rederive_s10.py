"""Re-derive Figure S10 A/B numbers from the archived benchmark logs.

Usage: python -I rederive_s10.py <benchmark dir> <figures_repo>/data/performance/results.csv

<benchmark dir> is F:\\BFS2_perf_benchmark_20260826 (/mnt/f/... in WSL); it is
only read. For every segmentation variant A-H the script takes the
`nuclei_cellpose_inference` and `cyto_cellpose_inference` timer lines and the
"Found N objects" lines from logs/seg_<V>_*.log and compares them with the
results.csv row (times to the 0.1 s the table carries, counts exactly). For the
denoise variants it prints the `preprocessing_total` timer and the span from
the first `[Parallel Denoise]`/channel line to the end of that timer, because
results.csv calls its column "denoise phase" without defining the window.
"""

import re
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

ANSI = re.compile(r"\x1b\[[0-9;]*m")
TIMER = re.compile(r"^(\S+) .*?(\w+) completed in ([\d.]+)s")
FOUND = re.compile(r"3D flows segmentation complete\. Found (\d+) objects")


def lines(path: Path):
    return [ANSI.sub("", line) for line in path.read_text(errors="replace").splitlines()]


def main(bench: str, results: str) -> int:
    table = pd.read_csv(results, dtype={"variant": str})
    logs = Path(bench) / "logs"
    bad = 0
    for row in table[table.stage == "segment"].itertuples():
        (log,) = logs.glob(f"seg_{row.variant}_*.log")
        timers, found = {}, []
        for line in lines(log):
            m = TIMER.match(line)
            if m:
                timers[m.group(2)] = float(m.group(3))
            f = FOUND.search(line)
            if f:
                found.append(int(f.group(1)))
        nuc, cyto = timers["nuclei_cellpose_inference"], timers["cyto_cellpose_inference"]
        ok = (
            round(nuc, 1) == row.nuclei_inference_s
            and round(cyto, 1) == row.cyto_inference_s
            and round(round(nuc, 1) + round(cyto, 1), 1) == row.inference_total_s
            and found == [row.nuclei_objects, row.cyto_objects]
        )
        bad += not ok
        print(
            f"{row.variant} {log.name}: nuclei {nuc:.4f} s (table {row.nuclei_inference_s}), "
            f"cell {cyto:.4f} s (table {row.cyto_inference_s}), total table "
            f"{row.inference_total_s}; objects {found} (table "
            f"{[row.nuclei_objects, row.cyto_objects]}) -> {'MATCH' if ok else 'MISMATCH'}"
        )
    for log in sorted(logs.glob("den_*.log")):
        text = lines(log)
        stamps = [datetime.fromisoformat(t.split()[0]) for t in text if re.match(r"^\d{4}-\d\d-\d\dT", t)]
        start = next(
            datetime.fromisoformat(t.split()[0]) for t in text if "- Channel 0:" in t and re.match(r"^\d{4}-", t)
        )
        total = [
            (datetime.fromisoformat(t.split()[0]), float(TIMER.match(t).group(3)))
            for t in text
            if TIMER.match(t) and "preprocessing_total" in t
        ]
        end, seconds = total[-1]
        print(
            f"{log.name}: preprocessing_total {seconds:.2f} s; first channel line -> end of "
            f"preprocessing_total {(end - start).total_seconds():.2f} s; log spans "
            f"{(stamps[-1] - stamps[0]).total_seconds():.1f} s"
        )
    print(table[table.stage == "denoise"][["variant", "inference_total_s", "wall_s", "notes"]].to_string(index=False))
    print("segmentation rows:", "ALL MATCH" if not bad else f"{bad} MISMATCH")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
