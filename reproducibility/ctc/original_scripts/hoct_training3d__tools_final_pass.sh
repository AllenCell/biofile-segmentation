# Final pass: one tracker x one sequence per fresh process, GPU 0 only, nothing else running.
export CUDA_VISIBLE_DEVICES=0
run() { tree=$1; out=$2; shift 2
  for ds in Fluo-C3DH-A549 Fluo-N3DH-CHO Fluo-C3DL-MDA231 Fluo-N3DH-SIM+ Fluo-N3DH-CE; do for s in 01 02; do
    (cd $tree && python scripts/benchmark_ctc_tracking.py run --ctc-root /mnt/f/BFS_tracking_figure/CTC/training --out /mnt/f/BFS_tracking_figure/final/$out --datasets $ds --sequences $s --overwrite "$@") || echo "FAIL $out $ds $s"
  done; done; echo "RUN_DONE $out"; }
run /mnt/c/dev/BFS_main_local_github_runners/BFS main --methods bfs
run ~/bench_pr764 pr764 --methods bfs
run ~/exp_764 bfs_fixed --methods bfs
run /mnt/c/dev/BFS_main_local_github_runners/BFS hoct --methods hoct --hoct-cmd "/home/derekt/miniforge3/envs/hoct/bin/python /mnt/f/BFS_tracking_figure/tools/hoct_cuda_first.py"
echo FINAL_DONE
