#!/usr/bin/env bash
# Figure 5 from raw, attempt 2: the same `bfs batch` command as fig5_from_raw.sh, resumed after attempt 1 ran D: out of
# space. D: hit 0 B free at 13:02 (another process took ~230 GB between 10:09 and 13:06, then released it), so 67 of the
# 200 denoise timepoints failed (4 left as truncated TIFFs), segmentation fell back to PyTorch when its TensorRT build hit
# the same I/O error, and the batch still tracked the 129 frames it had (rc=1, "Segmentation partially failed: 129/133").
# Before this script, everything attempt 1 produced after the disk filled was moved, not deleted, into
# fig5_from_raw/_attempt1_20261107_diskfull/: the 4 truncated denoised TIFFs (T221, T228, T231, T232), segmented/,
# tracked/, trt_cache/segmentation (an engine written during the I/O errors), .checkpoints (the preprocess checkpoint
# read success despite "Partial: 133/200", so it would have skipped the missing denoise), performance_reports, run.log,
# gpu_util.csv. Kept: Raw_Crop, FixedOffsetCorrected_Crop, FixedOffsetCorrected_AttenuationCorrected_Crop (200 each, all
# written by 11:52, before the disk filled), the 129 denoised TIFFs that decode in full at (702, 970, 1014) uint16, the
# denoise sidecars (selfcal_recast.json: the recast frozen at T100, which a resume reuses; denoise_dynamic_baseline=none,
# so no timepoint depends on another), and trt_cache/denoise (built 11:53). skip-if-exists then redoes only the 71
# missing denoise timepoints, and segmentation and tracking run over all 200.
# D: free space is sampled every 60 s into disk_free_d.csv, so a recurrence shows when it started.
set -euo pipefail
P=/mnt/d/BFS_repro_main_20261027/republish_v5/fig5_from_raw
TREE=/home/derekt/bfs_wt/main_now
HEAD_EXPECTED=df2b8ce56281106ed1968f6f6c7e757db0f6409c
PY=/home/derekt/envs/bfs2-t114/bin/python
[ "$(git -C $TREE rev-parse HEAD)" = $HEAD_EXPECTED ] && [ -z "$(git -C $TREE status --porcelain --untracked-files=no)" ]
[ ! -e $P/.checkpoints ] && [ ! -e $P/segmented ] && [ ! -e $P/tracked ]
free=$(df -B1 --output=avail /mnt/d | tail -1)
[ "$free" -ge 100000000000 ] || { echo "D: has $free B free, under 100 GB; not starting"; exit 4; }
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
