#!/bin/bash
# trif_cpu.sh <tree> <out> -- final_trif_merged/run.sh's BFS command (dd9e9218 figure run) on CPU, then the figure's scoring
# (work/score_trif_compact.sh: compact_ctc.py exact compaction + harness score). Watchdog: kill by PID if MemAvailable < 42 GB.
WT=$1; O=$2; PY=/home/derekt/miniforge3/envs/bfs2/bin/python; G=/mnt/d/BFS_tracking_figure/CTC/dev/Fluo-N3DL-TRIF
export CUDA_VISIBLE_DEVICES=
cd $WT && $PY -c "import bfs2,sys; print(bfs2.__file__); sys.exit(0 if bfs2.__file__.startswith('$WT') else 1)" || exit 1
git -C $WT log --oneline -1 | cat; mkdir -p $O
for s in ${SEQS:-01 02}; do
  free -g | sed -n 2p; echo "start $s $(date) load $(cut -d' ' -f1-3 /proc/loadavg)"
  timeout 43200 $PY scripts/benchmark_ctc_tracking.py run --ctc-root /mnt/d/BFS_tracking_figure/CTC/dev --out $O --methods bfs --datasets Fluo-N3DL-TRIF --sequences $s --scale 0.38 0.38 0.38 > $O/run_$s.log 2>&1 &
  pid=$!
  while kill -0 $pid 2>/dev/null; do
    a=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
    if [ $a -lt 42 ]; then echo "WATCHDOG: MemAvailable ${a} GB -> kill $pid $(date)"; kill $pid; fi
    sleep 10
  done
  wait $pid; echo "end $s rc=$? $(date)"
done
C=$O/compact
for s in ${SEQS:-01 02}; do
  mkdir -p $C/ctc/bfs/Fluo-N3DL-TRIF $C/out/bfs/bfs/Fluo-N3DL-TRIF
  $PY /mnt/d/BFS_tracking_figure/work/compact_ctc.py $G/${s}_GT $O/bfs/Fluo-N3DL-TRIF/${s}_RES $C/ctc/bfs/Fluo-N3DL-TRIF/${s}_GT $C/out/bfs/bfs/Fluo-N3DL-TRIF/${s}_RES > $C/compact_bfs_$s.log 2>&1 || echo "FAIL compact $s"
done
$PY scripts/benchmark_ctc_tracking.py score --ctc-root $C/ctc/bfs --out $C/out/bfs --methods bfs --threads 2 --datasets Fluo-N3DL-TRIF || echo "FAIL score"
cat $C/out/bfs/scores.csv
echo TRIF_DONE $(date)
