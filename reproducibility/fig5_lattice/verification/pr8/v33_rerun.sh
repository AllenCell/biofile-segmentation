#!/usr/bin/env bash
# v33_rerun.sh -- re-run the PR #841 v33 Figure 5 check (published arm) and compare it with the record.
#
#   bash v33_rerun.sh <new empty folder> [python]
#
# [python] defaults to ~/miniforge3/envs/bfs2/bin/python (pandas 2.3.3, numpy 2.4.6). The script changes
# into the BFS checkout that contains it, so compute_fig5_numbers.py imports that checkout's bfs2 and
# prints its path. It reads the two runs and verification/published/ only, and writes only <folder>/numbers/.
# BFS_RUN and HOCT_RUN name the two runs (defaults: their folders under D:\BFS_tracking_figure). That folder
# moved to the VAST archive on 2026-11-09, so on DT100426 pass copies: the figures repo holds both JSONs and the
# BFS fiducials.csv with the recorded sha256 (README, "Status on BFS main 1f79d49aa", has the staging commands).
# CPU only, about 1 min. Exit 1 if the CSV is not byte-identical to verification/published/fig5_numbers.csv
# or if verify_numbers.py finds a difference in either mode.
# Local paths are printed as <BFS checkout> and <out>; verify_numbers.py's per-value OK lines are left out.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "$HERE/../../../.." && pwd)
OUT=$(mkdir -p "$1" && cd "$1" && pwd)
PY=${2:-$HOME/miniforge3/envs/bfs2/bin/python}
BFS_RUN=${BFS_RUN:-/mnt/d/BFS_tracking_figure/exp/pr777_lattice}
HOCT_RUN=${HOCT_RUN:-/mnt/d/BFS_tracking_figure/lattice_hoct/beadfilt/hoct}
export CUDA_VISIBLE_DEVICES=""
cd "$ROOT" || exit 1
norm() { sed -e "s|$OUT|<out>|g" -e "s|$ROOT|<BFS checkout>|g"; }
P=reproducibility/fig5_lattice
rc=0
echo "# v33 check, published arm. BFS checkout at $(git rev-parse --short=9 HEAD); python $("$PY" -c 'import sys; print(sys.version.split()[0])')"
echo "# $PY $P/compute_fig5_numbers.py --arm published --bfs-run $BFS_RUN --hoct-run $HOCT_RUN --bfs-partial-ctc $P/verification/published/partial_ctc_bfs --hoct-partial-ctc $P/verification/published/partial_ctc_hoct --out-dir <out>/numbers" | sed "s|$PY|<python>|"
"$PY" "$P/compute_fig5_numbers.py" --arm published \
  --bfs-run "$BFS_RUN" \
  --hoct-run "$HOCT_RUN" \
  --bfs-partial-ctc "$P/verification/published/partial_ctc_bfs" \
  --hoct-partial-ctc "$P/verification/published/partial_ctc_hoct" \
  --out-dir "$OUT/numbers" 2>&1 | norm
echo "compute exit ${PIPESTATUS[0]}"
echo "# cmp <out>/numbers/fig5_numbers.csv $P/verification/published/fig5_numbers.csv"
if cmp -s "$OUT/numbers/fig5_numbers.csv" "$P/verification/published/fig5_numbers.csv"; then echo BYTE_IDENTICAL; else echo DIFFERS; rc=1; fi
for mode in figure frozen; do
  "$PY" "$P/verify_numbers.py" "$OUT/numbers/fig5_numbers.csv" --mode $mode 2>&1 | grep -v '^OK ' | norm
  s=${PIPESTATUS[0]}; echo "verify $mode exit $s"; [ "$s" -eq 0 ] || rc=1
done
exit $rc
