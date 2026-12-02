"""Re-export every Figure 3 table from the 50 archived scene folders and compare.

Builds <new dir>/scenes/<scene> as symbolic links to the archived per-scene outputs in
/mnt/f/BFS_figure3_reference_options_20260923/scenes (read only), calls the figure
repository's own `score_figure3_reference_options.export` (which writes <new dir>/tables),
and compares each table with the committed copy in
data/figure3_reference_options_2026-09-23/matched_cpdino/ (.gz after decompression).

usage: CUDA_VISIBLE_DEVICES= <figrepo>/.venv/bin/python -I export_tables.py <figrepo> <new empty dir>
"""

import gzip
import hashlib
import json
import sys
from pathlib import Path

FIGREPO, OUT = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
ROOT = Path("/mnt/f/BFS_final_figures_20260921")
ARCHIVE = Path("/mnt/f/BFS_figure3_reference_options_20260923/scenes")
COMMITTED = FIGREPO / "data/figure3_reference_options_2026-09-23/matched_cpdino"
sys.path.insert(0, str(FIGREPO / "scripts"))
from score_figure3_reference_options import export  # noqa: E402

assert not OUT.exists(), "use a new output directory"
(OUT / "scenes").mkdir(parents=True)
records = json.loads((ROOT / "study.json").read_text())["figure3"]["records"]
for r in records:
    (OUT / "scenes" / r["id"]).symlink_to(ARCHIVE / r["id"], target_is_directory=True)
export(OUT, records)
bad = 0
for p in sorted((OUT / "tables").iterdir()):
    if p.name == "provenance.json":
        continue
    new, old = p.read_bytes(), (COMMITTED / p.name).read_bytes()
    if p.name.endswith(".gz"):
        new, old = gzip.decompress(new), gzip.decompress(old)
    same = new == old
    bad += not same
    print(f"{p.name}: {'IDENTICAL' if same else 'DIFFER'} sha256 {hashlib.sha256(new).hexdigest()[:16]}")
print("ALL IDENTICAL" if not bad else f"{bad} DIFFER")
sys.exit(1 if bad else 0)
