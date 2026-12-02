#!/usr/bin/env bash
# Figure 5 segmentation decomposition (2026-11-10). fig5_from_raw_v2 differs from the published lineage by a few
# events, and some of them do not appear in re-segmentations of the PUBLISHED denoised images with other engines. This
# asks whether they come from v2's denoise or from its segmentation: v2's exact segment stage (same tree, env, project
# CSV, and a byte-identical copy of v2's TensorRT plan) is run on
#   pub  the published denoised T0120 T0155 T0156 T0159 T0160 T0175 T0209 T0210 T0289 (the event frames)
#   ctl  v2's own denoised T0120 T0175 T0210 (control: must reproduce v2's masks voxel for voxel)
# Only the project paths differ from v2's CSV. Writes only under the scratchpad folder $S. Expected ~15 min.
set -euo pipefail
S=/tmp/claude-1000/-mnt-c-dev-BFS-main-local-github-runners-BFS/d7f6cf80-576c-483d-99a9-c2f6ade0f65d/scratchpad/why_diff/segtest
TREE=/home/derekt/bfs_wt/fig5-rerun
HEAD_EXPECTED=cf593eaf450f404aa9849ed39b3e96467d6ef23e
PY=/home/derekt/envs/bfs2-t114/bin/python
APY=/home/derekt/miniforge3/envs/bfs2/bin/python
PLAN=$S/trt_cache/segmentation/trt_engines_NVIDIA_RTX_PRO_5000_Blackwell_sm120/cpdino_c1_b32_384x384_fp16_v5.plan
PLAN_SHA=2f354699bfbf683ef425431008114a51acf4a8150d3f3a490197872e02115c67
[ "$(git -C $TREE rev-parse HEAD)" = $HEAD_EXPECTED ] && [ -z "$(git -C $TREE status --porcelain --untracked-files=no)" ]
[ "$(sha256sum < $PLAN | cut -d' ' -f1)" = $PLAN_SHA ]
cd $TREE
unset CUDA_VISIBLE_DEVICES
export PYTHONPATH=$TREE PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 CUDA_DEVICE_ORDER=PCI_BUS_ID BFS2_TRT_CACHE_DIR=$S/trt_cache
# WSL workaround (2026-11-10): since the 06:10 unattended-upgrades ldconfig created libnvidia-gpucomp.so.615.71.08
# (the Windows driver was updated on 10-29 under this WSL session), every CUDA runtime init deadlocks loading it.
# An empty file of that name first on the path makes the load fail, as it did before 06:10.
export LD_LIBRARY_PATH=$S/cuda_wsl_workaround${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
$PY -c "import bfs2, sys; print('bfs2', bfs2.__file__); sys.exit(0 if bfs2.__file__.startswith('$TREE/bfs2/') else 3)"
for arm in pub ctl; do
  P=$S/$arm
  if ls $P/segmented/*/stitched_with_metadata_S0/*_cp_masks.tif >/dev/null 2>&1; then echo "skip $arm (done)"; continue; fi
  t0=$(date +%s)
  $PY -m bfs2.cli batch $P/configs/processing_parameters.csv $P/paths_csv/file_list.csv \
      --stages segment --output-dir $P --gpu > $P/run.log 2>&1
  echo "$arm rc=0 $(( $(date +%s) - t0 )) s, masks: $(ls $P/segmented/*/stitched_with_metadata_S0/*_cp_masks.tif | wc -l)"
  grep -q 'Loading cached TRT engine' $P/run.log && ! grep -q 'No cached engine found' $P/run.log
done
[ "$(sha256sum < $PLAN | cut -d' ' -f1)" = $PLAN_SHA ] && [ "$(find $S/trt_cache -name '*.plan' | wc -l)" = 1 ]
echo "engine reused unchanged"
CUDA_VISIBLE_DEVICES="" $APY -I -B $S/../compare_seg.py | tee $S/report.txt
