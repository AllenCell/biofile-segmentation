#!/bin/bash
# Waits for the perf agent's QUEUE7_DONE, then: lattice truth check (GPU 1, alone, for clean wall/RAM/GPU), then the
# full LODO CTC regression (GPU 0). Logs: work/combined/lat.out, work/combined/regress.out. Done = ALL_DONE in run_all.out.
W=/mnt/d/BFS_tracking_figure/work/combined; WT=/home/derekt/bfs_wt/combined
until grep -q QUEUE7_DONE /mnt/d/BFS_tracking_figure/work/perf2/queue7.out; do sleep 60; done
echo "QUEUE7_DONE seen $(date)"
until [ $(free -g | awk '/Mem:/{print $7}') -ge 75 ]; do sleep 30; done
$W/lat.sh $WT combined_r6_lattice 1 > $W/lat.out 2>&1
echo "lattice done $(date)"
until [ $(free -g | awk '/Mem:/{print $7}') -ge 60 ]; do sleep 30; done
bash /mnt/d/BFS_tracking_figure/work/regress.sh $WT combined_r6 0 /mnt/d/BFS_tracking_figure/exp/r5_model/lodo > $W/regress.out 2>&1
echo "regression done $(date)"
cd $WT && python $W/compare3.py /mnt/d/BFS_tracking_figure/exp/combined_r6 > $W/compare3.out 2>&1
echo ALL_DONE
