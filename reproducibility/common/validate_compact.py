"""Exactness check for compact_ctc.py: score original vs compacted sequences, every metric must match.

The ground truth is the public CTC training data ($DATA_ROOT, laid out as ctc/run_bfs.sh reads it), the results
are the archived BFS and HOCT runs in the VAST archive (../common/repro_settings.env)."""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from ctc_metrics import evaluate_sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))
import repro_settings  # noqa: E402

M = ["Valid", "TRA", "DET", "LNK", "CT", "TF", "BC", "CCA", "BIO", "OP_CLB"]
DATA = os.environ.get("DATA_ROOT") or sys.exit("set DATA_ROOT to the CTC training data (ctc/run_bfs.sh)")
BFS = "CTC_Tracking_Data/BFS_tracking_figure/exp/merged_guards_final/bfs"  # D:\BFS_tracking_figure\exp\...
HOCT = "Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/BFS_tracking_figure"  # F:\BFS_tracking_figure
cases = [
    ("bfs CE 01", f"{DATA}/training/Fluo-N3DH-CE/01_GT", repro_settings.vast(f"{BFS}/Fluo-N3DH-CE/01_RES")),
    ("hoct CE 01", f"{DATA}/training/Fluo-N3DH-CE/01_GT", repro_settings.vast(f"{HOCT}/final/hoct/hoct/Fluo-N3DH-CE/01_RES")),
    ("bfs HeLa2D 02", f"{DATA}/dev/Fluo-N2DL-HeLa/02_GT", repro_settings.vast(f"{BFS}/Fluo-N2DL-HeLa/02_RES")),
    ("hoct HeLa2D 02", f"{DATA}/dev/Fluo-N2DL-HeLa/02_GT", repro_settings.vast(f"{HOCT}/dev2d/hoct/hoct/Fluo-N2DL-HeLa/02_RES")),
]
bad = 0
for name, gt, res in cases:
    a = evaluate_sequence(str(res), gt, metrics=M, threads=2)
    with tempfile.TemporaryDirectory(dir=repro_settings.local_root()) as td:
        cg, cr = Path(td) / "01_GT", Path(td) / "01_RES"
        subprocess.run([sys.executable, str(Path(__file__).with_name("compact_ctc.py")), gt, str(res), str(cg), str(cr)], check=True, stdout=subprocess.DEVNULL)
        b = evaluate_sequence(str(cr), str(cg), metrics=M, threads=2)
    diff = {k: (a[k], b.get(k)) for k in a if a[k] != b.get(k) and not (a[k] is None and b.get(k) is None)}
    bad += bool(diff)
    print(name, "IDENTICAL" if not diff else f"DIFF {diff}", {k: a[k] for k in ("OP_CLB(0)", "LNK", "BIO(0)", "TRA", "DET")}, flush=True)
print("ALL_IDENTICAL" if not bad else f"MISMATCH in {bad} case(s)")
sys.exit(1 if bad else 0)
