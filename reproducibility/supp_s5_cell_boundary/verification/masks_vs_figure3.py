"""Are the masks the S5 boundary metric read the published Figure 3 masks?

For the 8 CAAX stacks in F:\\seg_boundary_alignment_score\\optimized\\manifest.json
(the mask/image list `run_matched_benchmark.py` fed to boundary_alignment_metric.py),
hash every reference and prediction cell.tif and compare it with the Figure 3
`stack_scores.csv` (prediction_sha256 / reference_sha256) of the figures repo.
Also records size + sha256 of the raw and restored C0 images the metric read.

usage: FIGREPO=<checkout> python -I masks_vs_figure3.py      (read only)
"""

import hashlib
import json
import os
from pathlib import Path

import pandas as pd

FIG = Path(os.environ["FIGREPO"])
MANIFEST = Path("/mnt/f/seg_boundary_alignment_score/optimized/manifest.json")
scores = pd.read_csv(FIG / "data/figure3_reference_options_2026-09-23/matched_cpdino/stack_scores.csv")


def sha(p, cache={}):
    if p not in cache:
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for block in iter(lambda: f.read(1 << 24), b""):
                h.update(block)
        cache[p] = h.hexdigest()
    return cache[p]


print("manifest", MANIFEST, sha(MANIFEST))
entries = [e for e in json.loads(MANIFEST.read_text()) if e["stack"].startswith("F3-")]
same = differ = 0
for e in entries:
    s = scores[scores["stack"] == e["stack"]]
    ref = s.reference_sha256.unique()
    assert len(ref) == 1
    ok = sha(e["reference"]) == ref[0]
    same, differ = same + ok, differ + (not ok)
    print(
        f"{e['stack']} reference {'SAME' if ok else 'DIFFERENT'} metric={e['reference']}  figure3={s.reference_path.iloc[0]}"
    )
    for key, path in e["predictions"].items():
        model, inp = key.rsplit("_", 1)
        row = s[(s.model == model) & (s.input == inp)]
        assert len(row) == 1, (e["stack"], key)
        ok = sha(path) == row.prediction_sha256.iloc[0]
        same, differ = same + ok, differ + (not ok)
        where = "same path" if path == row.prediction_path.iloc[0] else f"figure3 path {row.prediction_path.iloc[0]}"
        print(f"  {key:22s} {'SAME' if ok else 'DIFFERENT'} sha256 {sha(path)[:16]} ({where})")
    for kind in ["raw", "restored"]:
        p = Path(e[kind])
        print(f"  image {kind:8s} {p.stat().st_size:>12,d} B sha256 {sha(str(p))} {p}")
print(f"masks with the published Figure 3 sha256: {same}; different: {differ}")
