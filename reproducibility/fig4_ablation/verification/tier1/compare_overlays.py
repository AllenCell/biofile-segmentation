"""Compare re-staged Figure 4 overlay archives with the committed ones.

usage: python -I compare_overlays.py <committed data/figure4_overlays> <re-staged folder>
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

committed, restaged = (Path(p) for p in sys.argv[1:3])
ok = True
for name in ["F2-H-S24.npz", "F2-L-S21.npz", "F3-H-S00.npz", "F3-L-S00.npz", "metadata.json"]:
    a, b = (hashlib.sha256((d / name).read_bytes()).hexdigest() for d in (committed, restaged))
    print(f"{name} committed={a} restaged={b} {'BYTE-IDENTICAL' if a == b else 'DIFFER'}")
    ok &= a == b
    if name.endswith(".npz"):
        with np.load(committed / name) as x, np.load(restaged / name) as y:
            same = set(x.files) == set(y.files) and all(
                x[k].dtype == y[k].dtype and np.array_equal(x[k], y[k]) for k in x.files
            )
            print(f"  {len(x.files)} arrays, dtype and values equal: {same}")
            ok &= same
meta = json.loads((committed / "metadata.json").read_text())
print("metadata examples", list(meta["examples"]), "scores_sha256", meta["scores_sha256"])
print("ALL IDENTICAL" if ok else "MISMATCH")
sys.exit(0 if ok else 1)
