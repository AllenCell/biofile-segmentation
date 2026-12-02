#!/bin/bash
# finish_arms.sh: the Figure 6 fine-tuned 2 x 2 after both segmentations (fig6_ft_dn, fig6_ft_raw) have finished.
# BFS tracking of each run's own masks, then HOCT on the same images and masks, every step under monrun.py
# (wall, peak tree RSS, whole-device GPU memory), as sweeps/ablation/run_ablation.sh ran the stock arms.
# A step that already wrote its DONE marker is skipped. ARM=dn or ARM=raw finishes one arm (default: both), so each
# arm starts as soon as its own segmentation has finished.
set -u
R=/mnt/d/BFS2_Projects/Project_Liberali_Organoid/sweeps/finetune/regen
A=/mnt/d/BFS2_Projects/Project_Liberali_Organoid/sweeps/ablation
WT=/home/derekt/bfs_wt/mitotic-fix
PY=/home/derekt/miniforge3/envs/bfs2-trt11/bin/python
HOCT_PY=/home/derekt/miniforge3/envs/hoct/bin/python
HOCT=/mnt/f/BFS_tracking_figure/tools/hoct_cuda_first.py
GPU=${GPU:-0}
ARM=${ARM:-both}
case $ARM in dn) BFS_ARMS=fig6_ft_dn;; raw) BFS_ARMS=fig6_ft_raw;; *) BFS_ARMS="fig6_ft_dn fig6_ft_raw";; esac
LOG=$R/finish_arms.log
say() { echo "$(date '+%F %T') $*" | tee -a $LOG; }
wait_free() {  # at least $2 MiB free on the GPU (results run: the GPUs are shared tonight)
  local g=$1 need=$2
  while [ $(nvidia-smi -i $g --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ') -lt $need ]; do sleep 30; done
}
wait_idle() {  # util < 10% on the GPU for 30 s (timing runs only: IDLE_WAIT=1)
  local g=$1 n=0
  while [ $n -lt 6 ]; do
    u=$(nvidia-smi -i $g --query-gpu=utilization.gpu --format=csv,noheader,nounits | tr -d ' ')
    if [ "${u:-100}" -lt 10 ]; then n=$((n+1)); else n=0; fi
    sleep 5
  done
}
step() {  # step <dir> <log name> <workdir> -- cmd...
  local d=$1 name=$2 wd=$3; shift 4
  if [ -f $d/DONE_$name ]; then say "skip $d $name (DONE)"; return 0; fi
  if [ "${IDLE_WAIT:-0}" = 1 ]; then wait_idle $GPU; else wait_free $GPU 30000; fi
  nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader > $d/gpu_apps_before_$name.txt 2>&1
  say "start $d $name on GPU $GPU"
  ( cd $wd && CUDA_VISIBLE_DEVICES=$GPU $PY $A/monrun.py $d/resources.json $GPU -- "$@" > $d/run_$name.log 2>&1 )
  local rc=$?
  say "end $d $name rc=$rc"
  [ $rc -eq 0 ] && date > $d/DONE_$name
  return $rc
}
for arm in $BFS_ARMS; do
  grep -q "exit=0" $R/$arm/started_preprocess_segment.txt || { say "$arm segmentation not finished"; exit 1; }
done
(cd $WT && $PY -c "import bfs2,sys; sys.exit(0 if bfs2.__file__.startswith('$WT/') else 1)") || { say "bfs2 does not resolve to $WT"; exit 1; }
(cd $WT && git rev-parse HEAD && git diff --stat) > $R/code_base_tracking.txt
# fig6_ft_dn started before the model was copied into the project: its CSV named the model's training folder and
# the default denoise engine folder. Same bytes (models/SHA256SUMS); the final CSV names the project copies.
# Only those two rows may differ from the window CSV, which ran the whole pipeline with the copies.
[ $ARM = raw ] || $PY - $R/fig6_ft_dn/configs/processing_parameters.csv $R/window_headless/configs/processing_parameters.csv <<'PYEOF' || { say "fig6_ft_dn CSV differs beyond the model rows"; exit 1; }
import csv, shutil, sys
a, b = ({r[0]: r[1] for r in csv.reader(open(p, encoding="utf-8")) if r} for p in sys.argv[1:3])
diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
assert set(diff) <= {"seg_model_nuc", "denoise_trt_cache_dir"}, diff
if diff:
    shutil.copy2(sys.argv[1], sys.argv[1] + ".as_run_preprocess_segment")
    shutil.copy2(sys.argv[2], sys.argv[1])
print("fig6_ft_dn CSV rows replaced:", diff)
PYEOF
for arm in $BFS_ARMS; do
  step $R/$arm track $WT -- $PY -m bfs2.cli batch $R/$arm/configs/processing_parameters.csv $R/$arm/paths_csv/file_list.csv --stages track --output-dir $R/$arm
  grep -aq "Batch Complete" $R/$arm/run_track.log || { say "$arm tracking incomplete"; exit 1; }
done
# HOCT stage: t000..t599 links to the BFS arm's own images and segmentation masks (T1-T600), as setup_arms.hoct_stage.
for pair in "hoct_ft_dn fig6_ft_dn FixedOffsetCorrected_Denoised_Crop" "hoct_ft_raw fig6_ft_raw FixedOffsetCorrected_Crop"; do
  set -- $pair; name=$1; src=$R/$2; pre=$3; d=$R/$name
  case " $BFS_ARMS " in *" $2 "*) ;; *) continue;; esac
  mkdir -p $d/stage/images $d/stage/masks $d/RES
  : > $d/frame_map.txt
  for t in $(seq 1 600); do
    i=$(printf %03d $((t-1))); T=$(printf %04d $t)
    ln -sfn $src/preprocessed/$pre/fused.ome_S0/fused.ome_S0_C0_T$T.tif $d/stage/images/t$i.tif
    ln -sfn $src/segmented/${pre}_3d_flows/fused.ome_S0/fused.ome_S0_C0_T${T}_cp_masks.tif $d/stage/masks/t$i.tif
    echo "t$i T$T" >> $d/frame_map.txt
  done
  [ $(ls $d/stage/images | wc -l) -eq 600 ] && [ $(ls $d/stage/masks | wc -l) -eq 600 ] || { say "$name staging incomplete"; exit 1; }
  step $d hoct $d -- $HOCT_PY $HOCT track $d/stage/images $d/stage/masks -o $d/RES -f ctc --overwrite -d cuda --scale 1 --scale 2.0 --scale 0.26 --scale 0.26
done
say "=== finish_arms done ($ARM)"
