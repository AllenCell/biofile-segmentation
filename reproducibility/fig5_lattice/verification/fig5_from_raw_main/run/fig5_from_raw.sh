#!/usr/bin/env bash
# Figure 5, a new run from raw on main df2b8ce56 (v2.39.0): fig5_lattice/README.md "A new run from raw", the headless
# route. The pinned lattice_training_cellpose.csv (sha256 afbb9a6f...) with the 7 project rows of step 1 pointed at
# $P (configs/processing_parameters_as_prepared.csv; bfs batch migrates the CSV in place), the pinned file list with
# its folder written as /mnt/f/..., both GPUs as the CSV asks (gpu_devices 0,1; seg/track auto). TensorRT engines
# are built fresh in $P/trt_cache. GPU use is sampled every 60 s into gpu_util.csv for the record.
set -euo pipefail
P=/mnt/d/BFS_repro_main_20261027/republish_v5/fig5_from_raw
TREE=/home/derekt/bfs_wt/main_now
HEAD_EXPECTED=df2b8ce56281106ed1968f6f6c7e757db0f6409c
PY=/home/derekt/envs/bfs2-t114/bin/python
[ "$(git -C $TREE rev-parse HEAD)" = $HEAD_EXPECTED ] && [ -z "$(git -C $TREE status --porcelain --untracked-files=no)" ]
cd $TREE
unset CUDA_VISIBLE_DEVICES
export PYTHONPATH=$TREE PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 CUDA_DEVICE_ORDER=PCI_BUS_ID BFS2_TRT_CACHE_DIR=$P/trt_cache
$PY -c "import bfs2, sys; print('bfs2', bfs2.__file__, sys.version.split()[0]); sys.exit(0 if bfs2.__file__.startswith('$TREE/bfs2/') else 3)"
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 60 > $P/gpu_util.csv &
SMI=$!
trap 'kill $SMI 2>/dev/null' EXIT
t0=$(date +%s); echo "start $(date -u +%FT%TZ)"
rc=0
$PY -m bfs2.cli batch $P/configs/processing_parameters.csv $P/paths_csv/file_list.csv \
    --stages preprocess,segment,track --output-dir $P --gpu > $P/run.log 2>&1 || rc=$?
echo "end $(date -u +%FT%TZ) rc=$rc seconds=$(( $(date +%s) - t0 ))"
[ $rc -eq 0 ] || exit $rc
ls -l $P/tracked/FixedOffsetCorrected_AttenuationCorrected_Denoised_Crop_3d_flows_tracked/stitched_with_metadata_S0/tracking_data.json
