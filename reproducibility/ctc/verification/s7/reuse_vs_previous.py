"""Check the S7 score files against the previous run whose scores they reused, cell by cell (CPU, seconds).

    <bfs2 env python> -I reuse_vs_previous.py [<S7 run bfs_ctc dir> [<previous run dir>]]

Defaults: /mnt/d/BFS_tracking_figure/supp7_validation_20261022/bfs_ctc and
/mnt/d/BFS_tracking_figure/repro_main_d41/ctc_lodo_cpu. The S7 scoring script (score_ctc_reusing_identical.py)
ran from a worktree that no longer exists, so its exact bytes cannot be checked. This tests what it was meant to
do instead: every row of the four scores_*.csv files must equal the previous run's row as text in all columns,
except the sequences whose outputs changed (PhC-C2DL-PSC 01). That one is re-scored from its result files by
rescore_changed_sequence.py. The previous rows first go through the same pandas round trip the scorer applied
(``pd.read_csv(..., dtype={"sequence": str})`` then ``to_csv``; the default float parser moves some values by
1 ulp). The comparison without that round trip is printed too. Exit 1 if any other row differs or a row is missing.
"""

import io
import sys
from pathlib import Path

import pandas as pd

NEW = Path(sys.argv[1] if len(sys.argv) > 1 else "/mnt/d/BFS_tracking_figure/supp7_validation_20261022/bfs_ctc")
OLD = Path(sys.argv[2] if len(sys.argv) > 2 else "/mnt/d/BFS_tracking_figure/repro_main_d41/ctc_lodo_cpu")
CHANGED = {("PhC-C2DL-PSC", "01")}
bad = 0
for name in ("scores_training.csv", "scores_dev.csv", "scores_heldout.csv", "scores_tric.csv"):
    a = pd.read_csv(NEW / name, dtype=str, keep_default_na=False).set_index(["dataset", "sequence"])
    raw = pd.read_csv(OLD / name, dtype=str, keep_default_na=False).set_index(["dataset", "sequence"])
    buf = io.StringIO()
    pd.read_csv(OLD / name, dtype={"sequence": str}).to_csv(buf, index=False)
    b = pd.read_csv(io.StringIO(buf.getvalue()), dtype=str, keep_default_na=False).set_index(["dataset", "sequence"])
    if list(a.columns) != list(b.columns) or set(a.index) != set(b.index):
        print(f"{name}: columns or sequences differ")
        bad += 1
        continue
    raw_same = sum(a.loc[k].equals(raw.loc[k]) for k in a.index)
    diff = [k for k in a.index if not a.loc[k].equals(b.loc[k])]
    unexpected = [k for k in diff if k not in CHANGED]
    bad += len(unexpected)
    print(f"{name}: {len(a)} sequences x {a.shape[1]} columns; equal to the previous run as text: {raw_same} rows, "
          f"{len(a) - len(diff)} after the round trip; differing after it: {[' '.join(k) for k in diff] or 'none'}"
          + (f"; UNEXPECTED: {unexpected}" if unexpected else ""))
    for k in diff:
        cols = [c for c in a.columns if a.loc[k, c] != b.loc[k, c]]
        print(f"  {' '.join(k)}: {len(cols)} columns differ, OP_CLB(0) {b.loc[k, 'OP_CLB(0)']} -> {a.loc[k, 'OP_CLB(0)']}")
print(f"{bad} unexpected difference(s)")
sys.exit(1 if bad else 0)
