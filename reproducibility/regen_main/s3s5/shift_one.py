"""Edge ceiling for one stack (figures-repo scripts/boundary_alignment_shift_ceiling.py, ROOT/OUT_ROOT repointed here).

usage: python shift_one.py <stack> <gpu: 0|1>   (BA_MODELS / BA_GPU_CAP_GB honoured as in the published runs)
"""

import importlib.util
import sys
from pathlib import Path

FIG = Path("/home/derekt/bfs_wt/figures-review")
N = Path(__file__).resolve().parent
sp = importlib.util.spec_from_file_location("sc", FIG / "scripts/boundary_alignment_shift_ceiling.py")
sc = importlib.util.module_from_spec(sp)
sp.loader.exec_module(sc)
sc.ROOT = N
sc.OUT_ROOT = N / "matched_benchmark_results_shifts"
sc.OUT_ROOT.mkdir(parents=True, exist_ok=True)
stack, gpu = sys.argv[1], sys.argv[2] == "1"
sc.run(stack, gpu=gpu)
print("done", stack, flush=True)
