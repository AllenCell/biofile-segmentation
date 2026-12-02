#!/bin/bash
# Post step of route s7_ctc: score the Beaker tracking results the way S7 was scored and put every number beside the
# published S7 (regen_main/s7/compare.py score + report, unmodified).
#
#   s7_score.sh <run folder> <out> <scratch>
#
# <run folder> holds s7/bfs_ctc/bfs/<dataset>/<seq>_RES/ (the delivered local copy, or republish_v5 for the dry run).
# compare.py works inside the folder it sits in, so a copy of it (and of guard.py) goes into <scratch>/s7 with a copy
# of the results (<scratch>/s7/bfs_ctc, ~0.8 GB; the run's own copy is never written to). Scoring runs the
# reproduction package's score.sh commands (py-ctcmetrics 1.3.3, pandas 2.3.3: the bfs2 environment,
# BFS_REPRO_ENV_BFS2) against the public CTC ground truth (the same files the job hash-checked against
# data_manifest.sha256; regen_main/s7/compare.py says where it reads them),
# then `report --inputs none` (the job checked the inputs; the staged copies are not delivered). Results, score
# logs and the report go to <out>. Exit: compare.py's (0 identical, 1 differences listed in report.txt).
set -uo pipefail
RUN=${1:?run folder}; OUT=${2:?out}; SCR=${3:?scratch}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SRC=$(cd "$HERE/../../../regen_main/s7" && pwd)
. "$HERE/../../../common/repro_settings.sh"
PY=${S7_SCORE_PY:-}; [ -n "$PY" ] || PY=$(repro_python BFS2) || exit 2
W="$SCR/s7"
[ -d "$RUN/s7/bfs_ctc/bfs" ] || { echo "no s7/bfs_ctc/bfs under $RUN"; exit 2; }
[ -e "$W" ] && { echo "$W exists; use a new scratch folder"; exit 2; }
mkdir -p "$W" "$OUT"
cp "$SRC/compare.py" "$SRC/guard.py" "$W/"
# the results only: <seq>_RES (what the scorer reads) and timings; never the staged inputs
mkdir -p "$W/bfs_ctc/bfs"
rsync -a --prune-empty-dirs --include='*/' --include='*_RES/**' --exclude='*' "$RUN/s7/bfs_ctc/bfs/" "$W/bfs_ctc/bfs/" || exit 2
[ -f "$RUN/s7/bfs_ctc/timings.csv" ] && cp "$RUN/s7/bfs_ctc/timings.csv" "$W/bfs_ctc/"
# A Beaker run records its LODO link models as /data/<run>/inputs/lodo/... (the job's MODEL_DIR), which report's
# settings section hashes; point the scratch copy at the same files in the repo (s7_local_models.py has the details).
export BFS_TREE=${BFS_TREE:-$(cd "$HERE/../../../.." && pwd)}   # compare.py's copy finds the checkout through it
"$PY" -I "$HERE/s7_local_models.py" rewrite "$W/bfs_ctc" "$HERE/../../../ctc/models/lodo" "$OUT/link_model_paths.tsv" || exit 2
export CUDA_VISIBLE_DEVICES=
cd "$W" || exit 2
"$PY" -I compare.py score > "$OUT/score.log" 2>&1; src=$?
echo "score exit $src"; tail -n 5 "$OUT/score.log"
rc=$src
if [ "$src" -eq 0 ]; then
  "$PY" -I compare.py report --rerun "$W/bfs_ctc" --out "$W/compare" --inputs none > "$OUT/report.log" 2>&1; rc=$?
  echo "report exit $rc"; tail -n 3 "$OUT/report.log"
fi
cp -r "$W/compare" "$OUT/" 2>/dev/null
mkdir -p "$OUT/scores" "$OUT/receipts" "$OUT/commands"
cp "$W"/bfs_ctc/scores_*.csv "$OUT/scores/" 2>/dev/null
cp "$W"/score_*.log "$OUT/" 2>/dev/null
cp -r "$W"/receipts/. "$OUT/receipts/" 2>/dev/null
cp -r "$W"/commands/. "$OUT/commands/" 2>/dev/null
exit $rc
