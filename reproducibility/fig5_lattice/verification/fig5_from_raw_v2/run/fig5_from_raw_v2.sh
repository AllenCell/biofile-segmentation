#!/usr/bin/env bash
# Figure 5 from raw, run 2 (2026-11-09): the fig5_from_raw.sh command on main f0dec5b6e plus two fixes, in a detached
# worktree (TREE) that cherry-picks them:
#   fix/zatt-debris-clamp-occupancy-floor (PR #900): the z-attenuation debris clamp without the occupancy floor that
#     #764 added; with it removed compute_z_gain reproduces all 200 published z_fit_params rows.
#   feat/denoise-selfcal-reference-tp: selfcal_reference_tp, the timepoint the selfcal recast is measured on.
# Project CSV = fig5_from_raw's processing_parameters_as_prepared.csv with the project rows pointed at $P and two
# denoise rows set to what the published run actually executed:
#   denoise_use_tensorrt false  the published CSV says true, but its TensorRT plan failed to load (engine version 240
#                               vs 243) and it ran eager PyTorch with bf16 autocast; main turns bf16 off under TensorRT.
#   selfcal_reference_tp 102    the published recast came from T102 (the first to finish); main measures on the first
#                               timepoint (T100). The denoise probe reproduced the published recast exactly from T102.
# Everything else is the pinned CSV, both GPUs as it asks. TensorRT engines for segmentation are built fresh in
# $P/trt_cache. GPU use and D: free space are sampled every 60 s into gpu_util.csv and disk_free_d.csv.
set -euo pipefail
P=/mnt/d/BFS_repro_main_20261027/republish_v5/fig5_from_raw_v2
TREE=/home/derekt/bfs_wt/fig5-rerun
HEAD_EXPECTED=cf593eaf450f404aa9849ed39b3e96467d6ef23e
PY=/home/derekt/envs/bfs2-t114/bin/python
[ "$HEAD_EXPECTED" != __FILL__ ]
[ "$(git -C $TREE rev-parse HEAD)" = $HEAD_EXPECTED ] && [ -z "$(git -C $TREE status --porcelain --untracked-files=no)" ]
[ ! -e $P/preprocessed ] && [ ! -e $P/segmented ] && [ ! -e $P/tracked ] && [ ! -e $P/.checkpoints ]
grep -qx 'denoise_use_tensorrt,false,denoise,.*' $P/configs/processing_parameters.csv
grep -q '^selfcal_reference_tp,102,denoise,' $P/configs/processing_parameters.csv
free=$(df -B1 --output=avail /mnt/d | tail -1)
[ "$free" -ge 350000000000 ] || { echo "D: has $free B free, under 350 GB; not starting"; exit 4; }
cd $TREE
unset CUDA_VISIBLE_DEVICES
export PYTHONPATH=$TREE PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 CUDA_DEVICE_ORDER=PCI_BUS_ID BFS2_TRT_CACHE_DIR=$P/trt_cache
$PY -c "import bfs2, sys; print('bfs2', bfs2.__file__, sys.version.split()[0]); sys.exit(0 if bfs2.__file__.startswith('$TREE/bfs2/') else 3)"
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 60 > $P/gpu_util.csv &
SMI=$!
(while :; do echo "$(date '+%F %T'),$(df -B1 --output=avail /mnt/d | tail -1)"; sleep 60; done) > $P/disk_free_d.csv &
DF=$!
trap 'kill $SMI $DF 2>/dev/null' EXIT
t0=$(date +%s); echo "start $(date -u +%FT%TZ) D: free $free"
rc=0
$PY -m bfs2.cli batch $P/configs/processing_parameters.csv $P/paths_csv/file_list.csv \
    --stages preprocess,segment,track --output-dir $P --gpu > $P/run.log 2>&1 || rc=$?
echo "end $(date -u +%FT%TZ) rc=$rc seconds=$(( $(date +%s) - t0 ))"
[ $rc -eq 0 ] || exit $rc
ls -l $P/tracked/FixedOffsetCorrected_AttenuationCorrected_Denoised_Crop_3d_flows_tracked/stitched_with_metadata_S0/tracking_data.json
