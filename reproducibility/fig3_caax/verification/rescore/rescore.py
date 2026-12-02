"""Re-score chosen Figure 3 scenes from the published masks and compare with the archive.

Calls the figure repository's own `score_figure3_reference_options.score_scene` for each
scene, writing ONLY into a new output directory, then compares every per-scene output
with the archived run in /mnt/f/BFS_figure3_reference_options_20260923/scenes/<scene>/:
stack_scores.csv and ap.csv byte for byte, objects.csv.gz after decompression (the gzip
header carries a timestamp).

usage: CUDA_VISIBLE_DEVICES= <figrepo>/.venv/bin/python -I rescore.py <figrepo> <new empty dir> SCENE...
"""

import gzip
import hashlib
import json
import sys
from pathlib import Path

FIGREPO, OUT = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
SCENES = sys.argv[3:]
ROOT = Path("/mnt/f/BFS_final_figures_20260921")
ARCHIVE = Path("/mnt/f/BFS_figure3_reference_options_20260923/scenes")
sys.path.insert(0, str(FIGREPO / "scripts"))
from score_figure3_reference_options import score_scene  # noqa: E402

assert not OUT.exists() or not any(OUT.iterdir()), "use a new, empty output directory"
OUT.mkdir(parents=True, exist_ok=True)
study = json.loads((ROOT / "study.json").read_text())
records = {r["id"]: r for r in study["figure3"]["records"]}
h = lambda b: hashlib.sha256(b).hexdigest()  # noqa: E731
bad = 0
for sid in SCENES:
    result = score_scene(ROOT, OUT, records[sid])
    print(sid, "scored in", result["seconds"], "s", flush=True)
    for name in ("stack_scores.csv", "ap.csv", "objects.csv.gz"):
        new, old = (OUT / "scenes" / sid / name).read_bytes(), (ARCHIVE / sid / name).read_bytes()
        if name.endswith(".gz"):
            raw_same = new == old
            new, old = gzip.decompress(new), gzip.decompress(old)
            note = f" (gzip bytes {'identical' if raw_same else 'differ'})"
        else:
            note = ""
        same = new == old
        bad += not same
        print(f"  {name}: {'IDENTICAL' if same else 'DIFFER'} sha256 {h(new)[:16]}{note}", flush=True)
print("ALL IDENTICAL" if not bad else f"{bad} DIFFER")
sys.exit(1 if bad else 0)
