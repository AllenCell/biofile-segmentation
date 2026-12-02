#!/bin/bash
# CPU steps of the S3/S5 regeneration on the republish_v5 masks. Writes only under this folder (N).
#   2. shape table (figures repo boundary-alignment-shape, MANIFEST/FULL_TABLES repointed)        -> N/matched_benchmark_tables
#   3. S3 edge ceiling, H2B on CPU as published (shift script, ROOT/OUT_ROOT repointed)            -> N/matched_benchmark_results_shifts
#   4. S5 membrane-shell CNR (MANIFEST/OUT repointed)                                              -> N/boundary_alignment_2026-10-15/figure3
# SPACING in the shift script stays (0.5, 0.1625, 0.1625) for every stack, as in the published method
# (PR #841 S3 discrepancy 11).
set -u
N=/mnt/d/BFS_repro_main_20261027/republish_v5/s3s5
FIG=/home/derekt/bfs_wt/figures-review
PY=/home/derekt/miniforge3/envs/bfs2/bin/python
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=
mkdir -p $N/logs $N/matched_benchmark_tables $N/matched_benchmark_results_shifts $N/boundary_alignment_2026-10-15/figure3
cd $FIG
versions() { "$1" -c "import sys, numpy, scipy, skimage; print('python', sys.version.split()[0], 'numpy', numpy.__version__, 'scipy', scipy.__version__, 'skimage', skimage.__version__)"; }

( echo "== $(date '+%F %T') shape"; versions "$(uv run --frozen which python)"; uv run --frozen python -c "
from pathlib import Path
from bfs_figures.workflows.production import boundary_alignment_shape as s
s.MANIFEST = Path('$N/optimized/manifest.json'); s.FULL_TABLES = Path('$N/matched_benchmark_tables')
print(s.main())"; echo "== $(date '+%F %T') shape rc=$?" ) > $N/logs/shape.log 2>&1 &

( echo "== $(date '+%F %T') membrane cnr"; uv run --frozen python -c "
import importlib.util
from pathlib import Path
sp = importlib.util.spec_from_file_location('m', 'scripts/boundary_alignment_membrane_cnr.py'); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
m.MANIFEST = Path('$N/optimized/manifest.json'); m.OUT = Path('$N/boundary_alignment_2026-10-15/figure3/membrane_shell.csv')
m.main()"; echo "== $(date '+%F %T') membrane cnr rc=$?" ) > $N/logs/membrane_cnr.log 2>&1 &

shift_cpu() {
  tag=$1; shift
  ( echo "== $(date '+%F %T') shift $tag: $*"; versions $PY; $PY - "$@" <<'EOF'
import importlib.util, sys
from pathlib import Path
sp = importlib.util.spec_from_file_location("sc", "scripts/boundary_alignment_shift_ceiling.py"); sc = importlib.util.module_from_spec(sp); sp.loader.exec_module(sc)
N = Path("/mnt/d/BFS_repro_main_20261027/republish_v5/s3s5")
sc.ROOT = N; sc.OUT_ROOT = N / "matched_benchmark_results_shifts"
for stack in sys.argv[1:]:
    sc.run(stack, gpu=False)
    print("done", stack, flush=True)
EOF
  echo "== $(date '+%F %T') shift $tag rc=$?" ) > $N/logs/shift_$tag.log 2>&1 &
}
shift_cpu h2b_a F2-H-S24 F2-H-S17 F2-H-S00 F2-H-S05
shift_cpu h2b_b F2-L-S21 F2-L-S14 F2-L-S11 F2-L-S05
wait
echo "cpu steps finished $(date '+%F %T')"
grep -h ' rc=' $N/logs/shape.log $N/logs/membrane_cnr.log $N/logs/shift_h2b_*.log
