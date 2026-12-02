#!/usr/bin/env bash
# Figure 5 denoise determinism test (2026-11-09). fig5_from_raw_v2's denoised T0100/T0102 differ from the denoise
# probe's (b) outputs by as much as either differs from the published ones (|d| mean 1.5 counts, 14% of voxels), with
# the same tree's runner math, the same env (bfs2-cp3-t114, torch 2.15.0+cu134) and byte-identical input. This asks
# which settings make one run repeat another: T0102 alone (the selfcal reference, as in probe b step 1), each arm in
# its own process, one slot, the probe's runner flags.
#   eager bf16, cudnn.benchmark on    x2 on GPU 0, x1 on GPU 1   (what v2 and the published run did)
#   eager bf16, cudnn.benchmark off   x2 on GPU 0
#   TensorRT (bf16 off, as main runs it): build an engine, reuse that plan, build a second engine in a fresh cache
# Then compare.py (CPU) compares every output pair, plus v2, probe b and the published T0102.
# Writes only under the scratchpad folder $O. Expected ~25 min.
set -uo pipefail
S=/tmp/claude-1000/-mnt-c-dev-BFS-main-local-github-runners-BFS/d7f6cf80-576c-483d-99a9-c2f6ade0f65d/scratchpad
D=$S/zatt_wf/denoise-probe
O=$S/why_diff/determinism
TREE=/home/derekt/bfs_wt/fig5-rerun
HEAD_EXPECTED=cf593eaf450f404aa9849ed39b3e96467d6ef23e
RUNNER=$TREE/bfs2/preprocessing/denoise_cp3_runner.py
CP3PY=/home/derekt/envs/bfs2-cp3-t114/bin/python
APY=/home/derekt/miniforge3/envs/bfs2/bin/python
SCENE=stitched_with_metadata_S0
BASE=(--channels 1 --max_workers 2 --file_workers 2 --eval_mode 3d --denoise_model denoise_cyto3
  --tp_stride 1 --tp_offset 0 --threaded --compression zstd
  --mode selfcal --norm percentile --p_low 1.0 --p_high 99.0 --selfcal_headroom 0.2 --selfcal_black_point_frac 0.1
  --selfcal_bright_k 3.0 --selfcal_area_max 951 --selfcal_black_k 3.0
  --ch1_raw_max_mult 3.13 --ch1_out_min_pct 0.0 --ch1_out_max_pct 99.99 --stream never)
[ "$(git -C $TREE rev-parse HEAD)" = $HEAD_EXPECTED ] && [ -z "$(git -C $TREE status --porcelain --untracked-files=no)" ] \
  || { echo "tree $TREE is not clean at $HEAD_EXPECTED"; exit 4; }
(cd $D/src && sha256sum --quiet -c SHA256SUMS) || { echo "probe inputs do not match SHA256SUMS"; exit 4; }
cmp -s $D/src/attn/${SCENE}_C1_T0102.tif $D/in/t102/$SCENE/${SCENE}_C1_T0102.tif || { echo "T0102 input differs"; exit 4; }
[ "$(ls $D/in/t102/$SCENE | wc -l)" = 1 ] || { echo "t102 input folder must hold one file"; exit 4; }
mkdir -p $O
unset BFS2_TRT_CACHE_DIR
run() {
  local name=$1; shift
  if [ -s $O/$name/$SCENE/${SCENE}_C1_T0102.tif ]; then echo "skip $name (done)"; return; fi
  rm -f $O/$name.log; mkdir -p $O/$name
  local t=$(date +%s)
  (cd $TREE && timeout 900 $CP3PY -B $RUNNER --raw $D/in/t102/$SCENE --out $O/$name/$SCENE "${BASE[@]}" "$@") \
    > $O/$name.log 2>&1
  echo "$name rc=$? $(( $(date +%s) - t )) s  args: $*"
}
run eager_bench_a     --device 0 --cudnn_benchmark true  --use_bfloat16
run eager_bench_b     --device 0 --cudnn_benchmark true  --use_bfloat16
run eager_bench_gpu1  --device 1 --cudnn_benchmark true  --use_bfloat16
run eager_nobench_a   --device 0 --cudnn_benchmark false --use_bfloat16
run eager_nobench_b   --device 0 --cudnn_benchmark false --use_bfloat16
run trt_build         --device 0 --cudnn_benchmark true  --use_tensorrt --trt_cache_dir $O/trt_cache_1
run trt_reuse         --device 0 --cudnn_benchmark true  --use_tensorrt --trt_cache_dir $O/trt_cache_1
run trt_rebuild       --device 0 --cudnn_benchmark true  --use_tensorrt --trt_cache_dir $O/trt_cache_2
ls -l $O/trt_cache_1 $O/trt_cache_2 2>/dev/null | grep -E '\.plan' ; find $O/trt_cache_1 $O/trt_cache_2 -name '*.plan' -exec sha256sum {} \;
CUDA_VISIBLE_DEVICES="" $APY -I -B $S/why_diff/compare_determinism.py $O | tee $O/report.txt
