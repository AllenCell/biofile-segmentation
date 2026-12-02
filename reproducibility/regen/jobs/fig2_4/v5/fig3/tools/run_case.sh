#!/bin/bash
# run_case.sh <case_id>: run one Figure 3 republish case (republish_case.py) with BFS main defadd9e6 (#864).
# Idempotent: exits 0 at once if the case's DONE file exists. DONE is written by the harness only after the masks are
# written and every check passed. Logs (appended) to /mnt/d/BFS_repro_main_20261027/republish_v5/fig3/<case_id>/run.log.
# CUDA_VISIBLE_DEVICES is set by the scheduler (one GPU, an nvidia-smi index); this script refuses to run without it
# and sets CUDA_DEVICE_ORDER=PCI_BUS_ID so that index means the same GPU to CUDA as to nvidia-smi.
set -u
case_id=$1
T=/mnt/d/BFS_repro_main_20261027/republish_v5/fig3/tools
OUT=/mnt/d/BFS_repro_main_20261027/republish_v5/fig3/$case_id
TREE=/home/derekt/bfs_wt/main_v5
PY=/home/derekt/envs/bfs2-t114/bin/python
[ -e "$OUT/DONE" ] && exit 0
mkdir -p "$OUT"
if [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
  echo "=== $(date '+%F %T') refused $case_id: CUDA_VISIBLE_DEVICES is not set (the scheduler must pick the GPU)" >> "$OUT/run.log"
  exit 2
fi
echo "=== $(date '+%F %T') start $case_id host=$(hostname) pid=$$ CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES" >> "$OUT/run.log"
cd "$TREE" || exit 2
CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONPATH="$TREE" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 "$PY" "$T/republish_case.py" --case "$case_id" >> "$OUT/run.log" 2>&1
rc=$?
echo "=== $(date '+%F %T') end $case_id rc=$rc" >> "$OUT/run.log"
exit $rc
