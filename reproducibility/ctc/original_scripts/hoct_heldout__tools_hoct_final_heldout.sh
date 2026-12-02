# HOCT final runs on GPU 0: held-out (3D, 2D, TRIC) then scaling 9x/16x. One process per sequence.
export CUDA_VISIBLE_DEVICES=0
cd ~/exp_764
H="python scripts/benchmark_ctc_tracking.py run --methods hoct --hoct-cmd \"/home/derekt/miniforge3/envs/hoct/bin/python /mnt/f/BFS_tracking_figure/tools/hoct_cuda_first.py\""
for ds in Fluo-C3DH-A549-SIM Fluo-C3DH-H157 Fluo-N3DL-DRO BF-C2DL-MuSC DIC-C2DH-HeLa Fluo-C2DL-Huh7 Fluo-C2DL-MSC Fluo-N2DH-GOWT1; do for s in 01 02; do
  timeout 10800 python scripts/benchmark_ctc_tracking.py run --ctc-root /mnt/f/BFS_tracking_figure/CTC/heldout --out /mnt/f/BFS_tracking_figure/final_heldout/hoct_clean --methods hoct --datasets $ds --sequences $s --hoct-cmd "/home/derekt/miniforge3/envs/hoct/bin/python /mnt/f/BFS_tracking_figure/tools/hoct_cuda_first.py" || echo "FAIL hoct $ds $s (exit $?)"
done; done
for s in 01 02; do
  timeout 10800 python scripts/benchmark_ctc_tracking.py run --ctc-root /mnt/d/BFS_tracking_figure/CTC/heldout --out /mnt/f/BFS_tracking_figure/final_heldout/hoct_clean --methods hoct --datasets Fluo-N3DL-TRIC --sequences $s --scale 1 1 1 --hoct-cmd "/home/derekt/miniforge3/envs/hoct/bin/python /mnt/f/BFS_tracking_figure/tools/hoct_cuda_first.py" || echo "FAIL hoct TRIC $s (exit $?)"
done
echo HELDOUT_DONE
for x in 9 16; do
  timeout 10800 python scripts/benchmark_ctc_tracking.py run --ctc-root /mnt/f/BFS_tracking_figure/CTC/scaled --out /mnt/f/BFS_tracking_figure/scaling/hoct_clean --methods hoct --datasets Fluo-N3DH-CE-x$x --scale 1.0 0.09 0.09 --hoct-cmd "/home/derekt/miniforge3/envs/hoct/bin/python /mnt/f/BFS_tracking_figure/tools/hoct_cuda_first.py" || echo "FAIL hoct scaling x$x (exit $?)"
done
echo HOCT_FINAL_DONE
