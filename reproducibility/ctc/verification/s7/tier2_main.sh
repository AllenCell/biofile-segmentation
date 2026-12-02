#!/usr/bin/env bash
# tier2_main.sh -- CPU checks that tie the S7 published on 2026-11-11 (BFS main 1f79d49aa, figures #27) to its run.
#
#   PY=<bfs2 env python> bash tier2_main.sh <figrepo> <empty scratch dir>
#
# <figrepo> is a bfs-paper-figures checkout at a503df4 (the #27 merge) or later; only
# <figrepo>/data/ctc_review_2026-11-11_main/ is read, so a folder holding that path, extracted with
# `git show`, works as well. Reads, never writes:
#   RUN   the run's bfs_ctc folder        (default /mnt/d/BFS_s7_main_20261111/bfs_ctc)
#   PREV  the 2026-10-22 S7 run's bfs_ctc (default /mnt/d/BFS_regen_inputs_20261111/supp7_validation_20261022/bfs_ctc,
#         a local copy: D:\BFS_tracking_figure moved to the VAST archive on 2026-11-09)
#   HOCT  the published HOCT runs on F:   (default the three folders build_tables.py's README names)
#   TRIF  the folder holding out/{bfs,hoct}/scores.csv of the TRIF compact scoring
#         (default /mnt/d/BFS_repro_main_20261111/_inputs/BFS_tracking_figure/trif_compact, a copy of the moved D: folder)
#  1. the four source score CSVs equal the copies in the figures repo and the hashes in source_audit.json;
#  2. build_tables.py on them, with the published HOCT and TRIF scores, reproduces the published paired_scores.csv
#     and metric_summary.csv value by value; negative control: the 2026-10-22 scores (BFS 2f8bea617) must not match.
# Seconds, CPU. Exit 1 if a check fails.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd) PKG=$(cd "$HERE/../.." && pwd)
FIG=$(cd "$1" && pwd) S=$2 PY=${PY:-python3}
F=/mnt/f/BFS_tracking_figure
RUN=${RUN:-/mnt/d/BFS_s7_main_20261111/bfs_ctc}
PREV=${PREV:-/mnt/d/BFS_regen_inputs_20261111/supp7_validation_20261022/bfs_ctc}
TRIF=${TRIF:-/mnt/d/BFS_repro_main_20261111/_inputs/BFS_tracking_figure/trif_compact}
HOCT=${HOCT:-"$F/final/hoct $F/dev2d/hoct $F/final_heldout/hoct_clean"}
C=$FIG/data/ctc_review_2026-11-11_main
export CUDA_VISIBLE_DEVICES=""
mkdir -p "$S"
rc=0
norm() { sed -e "s|$S|<scratch>|g" -e "s|$FIG|<figrepo>|g"; }
echo "# python $("$PY" -c 'import sys, pandas; print(sys.version.split()[0], "pandas", pandas.__version__)')"

echo; echo "== 1. source score hashes (figures repo copy, run folder, source_audit.json)"
for f in scores_dev scores_heldout scores_training scores_tric; do
  a=$(sha256sum < "$C/source_scores/$f.csv" | cut -d' ' -f1)
  b=$(sha256sum < "$RUN/$f.csv" | cut -d' ' -f1)
  r=$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['validation']['source_scores'][sys.argv[2]])" "$C/source_audit.json" "$f.csv")
  if [ "$a" = "$b" ] && [ "$a" = "$r" ]; then echo "OK   $f.csv $a"; else echo "DIFF $f.csv repo=$a run=$b audit=$r"; rc=1; fi
done

echo; echo "== 2. build_tables.py on the run's scores vs the published S7 tables"
# shellcheck disable=SC2086  # HOCT is a list of folders
(cd "$PKG" && "$PY" -I build_tables.py --bfs-dir "$RUN" --hoct-dir $HOCT \
  --trif-bfs "$TRIF/out/bfs/scores.csv" --trif-hoct "$TRIF/out/hoct/scores.csv" --out "$S/s7_main" | tail -4 | norm)
"$PY" -I "$HERE/compare_s7_tables.py" "$S/s7_main" "$C"; s=$?
if [ $s -eq 0 ]; then echo "exit 0 (as expected)"; else echo "UNEXPECTED exit $s (wanted 0)"; rc=1; fi
echo "-- negative control: the 2026-10-22 S7 scores (BFS 2f8bea617)"
# shellcheck disable=SC2086
(cd "$PKG" && "$PY" -I build_tables.py --bfs-dir "$PREV" --hoct-dir $HOCT \
  --trif-bfs "$TRIF/out/bfs/scores.csv" --trif-hoct "$TRIF/out/hoct/scores.csv" --out "$S/s7_prev" > /dev/null)
"$PY" -I "$HERE/compare_s7_tables.py" "$S/s7_prev" "$C" > "$S/neg.out"; s=$?
tail -n 1 "$S/neg.out"
if [ $s -eq 1 ]; then echo "exit 1 (as expected)"; else echo "UNEXPECTED exit $s (wanted 1)"; rc=1; fi
echo
echo "ALL: $([ $rc -eq 0 ] && echo PASS || echo FAIL)"
exit $rc
