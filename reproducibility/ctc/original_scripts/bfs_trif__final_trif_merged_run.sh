#!/bin/bash
# Fair BFS TRIF rerun on the merged tree (dd9e9218), started only once the lattice queue + scoring are done.
until grep -q FINISHED /mnt/d/BFS_tracking_figure/lattice_hoct/finish.log; do sleep 60; done
cd /tmp/claude-1000/-mnt-c-dev-BFS-main-local-github-runners-BFS/64defd66-1c75-437b-8ba4-c01798ac8fa9/scratchpad/wt_port780
python -c "import bfs2; print(bfs2.__file__)"; git log --oneline -1
O=/mnt/d/BFS_tracking_figure/final_trif_merged/bfs_run
for s in 01 02; do
  timeout 15 nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader; free -g | sed -n 2p
  echo "start $s $(date)"
  CUDA_VISIBLE_DEVICES=1 timeout 14400 python scripts/benchmark_ctc_tracking.py run --ctc-root /mnt/d/BFS_tracking_figure/CTC/dev --out $O --methods bfs --datasets Fluo-N3DL-TRIF --sequences $s --scale 0.38 0.38 0.38 || echo "FAIL bfs $s"
  echo "end $s $(date)"
done
python scripts/benchmark_ctc_tracking.py score --ctc-root /mnt/d/BFS_tracking_figure/CTC/dev --out $O --methods bfs --threads 6 --datasets Fluo-N3DL-TRIF
python scripts/benchmark_ctc_tracking.py score --ctc-root /mnt/d/BFS_tracking_figure/CTC/dev --out /mnt/d/BFS_tracking_figure/final_trif/hoct_run --methods hoct --threads 6 --datasets Fluo-N3DL-TRIF
echo TRIF_DONE
