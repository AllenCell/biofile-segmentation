#!/bin/bash
# run_line.sh <case_id>: one Figure 4 republish line (a published job, or a registered F3-H-S10 correction).
# The scheduler sets CUDA_VISIBLE_DEVICES; the worker uses the first visible device (--gpu 0).
# Idempotent: exits 0 at once when <case>/DONE exists; the worker resumes a partial case (it skips every record whose
# result.json is complete) and writes DONE only after every record of the case finished and was checked.
# Everything (stdout, stderr, the worker's logging) is appended to <case>/run.log.
set -u -o pipefail
R=/mnt/d/BFS_repro_main_20261027/republish_v5
FIG=$R/fig4
TREE=/home/derekt/bfs_wt/main_v5
HEAD_EXPECTED=defadd9e6cc561e2b37fd8c3c4d491e2b65c4849   # BFS main at the #864 merge (TensorRT 11.4, TRT_ENGINE_VERSION 5)
PY=/home/derekt/envs/bfs2-t114/bin/python
CASE=${1:?usage: run_line.sh <case_id>}
D=$FIG/$CASE
[ -e "$D/DONE" ] && exit 0
[ -f "$D/case.json" ] || { echo "no $D/case.json" >&2; exit 2; }
exec >>"$D/run.log" 2>&1
t0=$(date +%s)
echo "=== $(date '+%F %T') START $CASE CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-<unset>} pid=$$"
nvidia-smi --query-gpu=index,uuid,memory.used,memory.free,utilization.gpu --format=csv,noheader
head=$(git -C "$TREE" rev-parse HEAD)
[ "$head" = "$HEAD_EXPECTED" ] || { echo "REFUSED: $TREE is at $head, expected $HEAD_EXPECTED"; exit 3; }
dirty=$(git -C "$TREE" status --porcelain --untracked-files=no)
[ -z "$dirty" ] || { echo "REFUSED: $TREE has local modifications:"; echo "$dirty"; exit 3; }
cd "$TREE" || exit 2
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export F4_TREE=$TREE PYTHONPATH="$TREE:$FIG/bin/workers"
"$PY" "$FIG/bin/republish_worker.py" --case "$D/case.json" --root "$D" --tree "$TREE" --engines "$R/engines" --gpu 0
rc=$?
if [ $rc -eq 0 ] && [ ! -e "$D/DONE" ]; then echo "worker exited 0 without writing DONE"; rc=4; fi
echo "=== $(date '+%F %T') END $CASE rc=$rc seconds=$(( $(date +%s) - t0 ))"
exit $rc
