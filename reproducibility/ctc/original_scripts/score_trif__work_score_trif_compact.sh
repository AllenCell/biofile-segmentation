#!/bin/bash
# TRIF held-out scoring via compact_ctc.py (exactness validated in validate_compact.log first).
set -u
G=/mnt/d/BFS_tracking_figure/CTC/dev/Fluo-N3DL-TRIF; C=/mnt/d/BFS_tracking_figure/trif_compact
compact_one() { m=$1; s=$2; res=$3
  mkdir -p $C/ctc/$m/Fluo-N3DL-TRIF $C/out/$m/$m/Fluo-N3DL-TRIF
  python /mnt/d/BFS_tracking_figure/work/compact_ctc.py $G/${s}_GT $res $C/ctc/$m/Fluo-N3DL-TRIF/${s}_GT $C/out/$m/$m/Fluo-N3DL-TRIF/${s}_RES > $C/compact_${m}_${s}.log 2>&1 || echo "FAIL compact $m $s"; }
mkdir -p $C
compact_one bfs 01 /mnt/d/BFS_tracking_figure/final_trif_merged/bfs_run/bfs/Fluo-N3DL-TRIF/01_RES &
compact_one bfs 02 /mnt/d/BFS_tracking_figure/final_trif_merged/bfs_run/bfs/Fluo-N3DL-TRIF/02_RES &
wait
compact_one hoct 01 /mnt/d/BFS_tracking_figure/final_trif/hoct_run/hoct/Fluo-N3DL-TRIF/01_RES &
compact_one hoct 02 /mnt/d/BFS_tracking_figure/final_trif/hoct_run/hoct/Fluo-N3DL-TRIF/02_RES &
wait
cd /mnt/c/dev/BFS_main_local_github_runners/BFS
for m in bfs hoct; do
  python scripts/benchmark_ctc_tracking.py score --ctc-root $C/ctc/$m --out $C/out/$m --methods $m --threads 2 --datasets Fluo-N3DL-TRIF || echo "FAIL score $m"
  cat $C/out/$m/scores.csv
done
echo TRIF_SCORED
