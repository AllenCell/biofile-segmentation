"""Freshly re-score the one Figure S7 sequence whose BFS output changed (PhC-C2DL-PSC 01).

    python rescore_changed_sequence.py <supp7 bfs_ctc dir> <CTC data root holding dev/>

Checks the 301 result files against the run's receipt (validated_scores/PhC-C2DL-PSC_01.json),
scores them with py-ctcmetrics (the metrics and threads the S7 run used), and compares every
metric (after the same pandas CSV round trip the run used) with the archived validated_scores/PhC-C2DL-PSC_01.csv. Exit 1 on any difference.
CPU only; reads both folders without writing to them.
"""

import hashlib
import io
import json
import sys
from pathlib import Path

import pandas as pd

METRICS = ["Valid", "TRA", "DET", "LNK", "CT", "TF", "BC", "CCA", "BIO", "OP_CLB"]


def main():
    run, data = Path(sys.argv[1]), Path(sys.argv[2])
    res = run / "bfs/PhC-C2DL-PSC/01_RES"
    gt = data / "dev/PhC-C2DL-PSC/01_GT"
    receipt = json.loads((run / "validated_scores/PhC-C2DL-PSC_01.json").read_text())
    bad = sum(
        hashlib.sha256((res / name).read_bytes()).hexdigest() != digest
        for name, digest in receipt["output_hashes"].items()
    )
    print(f"result files: {len(receipt['output_hashes'])} in receipt, {bad} hash mismatches")
    from ctc_metrics import evaluate_sequence

    got = evaluate_sequence(str(res), str(gt), metrics=METRICS, threads=3)
    got.update(method="bfs", dataset="PhC-C2DL-PSC", sequence="01")
    # The S7 run wrote each result with pd.DataFrame([result]).to_csv and the tables read it back with
    # pd.read_csv, whose float parser is not round-trip exact (1 ulp on some values). Do the same here.
    buf = io.StringIO()
    pd.DataFrame([got]).to_csv(buf, index=False)
    fresh = pd.read_csv(io.StringIO(buf.getvalue())).iloc[0].to_dict()
    want = pd.read_csv(run / "validated_scores/PhC-C2DL-PSC_01.csv").iloc[0].to_dict()
    if set(fresh) != set(want):
        print("column sets differ:", sorted(set(fresh) ^ set(want)))
        bad += 1
    for key in sorted(set(fresh) & set(want)):
        a, b = fresh[key], want[key]
        same = (pd.isna(a) and pd.isna(b)) or a == b
        bad += not same
        if not same or key in ("OP_CLB(0)", "LNK", "BIO(0)", "CT", "TF", "BC(0)", "CCA", "TRA", "DET"):
            print(f"{'OK  ' if same else 'DIFF'} {key:12} fresh={a!r} archived={b!r}")
    print("RESULT:", "IDENTICAL" if not bad else f"{bad} differences")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
