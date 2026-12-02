"""Re-extract the Figure 2 E/F and Figure S2 native sections from the F: volumes (CPU, read-only).

For each irradiance (high F2-H-S24, low F2-L-S21) and each source recorded in
data/figure2_matched/metadata.json (raw image, restored image, restored cpdino
reference, CPSAM raw/restored masks) and alternative_models.json (CPSAM v2, cpdino,
cpdino-ViT-B raw/restored masks):
  - hash the source file and compare with the recorded sha256;
  - read the sections with the repository's own read_sections() at the recorded
    z/y/x and crop, and compare every array with the frozen .npz (exact equality,
    same dtype and shape).
Nothing is written. restage.py goes one step further for the six alternative-model
files and rewrites them, byte for byte.
usage (from a bfs-paper-figures checkout): uv run --extra images python -I sections.py <checkout>
"""

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

repo = Path(sys.argv[1])
sys.path[:0] = [str(repo / "src"), str(repo / "scripts")]
from render_figure2_orthogonal_preview import read_sections  # noqa: E402


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


d = repo / "data/figure2_matched"
meta = json.loads((d / "metadata.json").read_text())
alt = json.loads((d / "alternative_models.json").read_text())
t0 = time.time()
total = bad = 0
for power, saved in meta["powers"].items():
    info = saved["metadata"]
    jobs = [(saved["asset"], key, src["path"], src["sha256"]) for key, src in info["sources"].items()]
    for model, by_power in alt["models"].items():
        s = by_power[power]
        assert s["scene"] == info["scene"]
        for key, src in s["sources"].items():
            jobs.append((s["asset"], key, src["path"], src["sha256"]))
    for asset, key, path, want in jobs:
        got = sha(path)
        views = read_sections(Path(path), info["sections"], info["shape_zyx"])
        with np.load(d / asset) as z:
            same = all(
                np.array_equal(z[f"{key}_{i}_{plane}"], views[i][plane])
                and z[f"{key}_{i}_{plane}"].dtype == views[i][plane].dtype
                for i in range(len(views))
                for plane in ("xy", "xz", "yz")
            )
        total += 1
        bad += (got != want) or not same
        print(f"{power} {info['scene']} {asset} {key}: source sha256 {'OK' if got == want else 'CHANGED'}, "
              f"6 sections {'EQUAL' if same else 'DIFFERENT'}  ({Path(path).parent.parent.name}/{Path(path).name})")
print(f"{total} sources checked, {bad} mismatches, {time.time() - t0:.0f} s")
sys.exit(1 if bad else 0)
