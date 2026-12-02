#!/bin/bash
# Two workers (one per GPU) over the matched subset; stacks are claimed, so they never overlap.
O=/mnt/f/seg_boundary_alignment_score/optimized
R=/mnt/f/seg_boundary_alignment_score/matched_benchmark_results
L=/mnt/f/seg_boundary_alignment_score/matched_benchmark_logs
cd "$O"
export MPLBACKEND=Agg PYTHONPATH="$O"
CUDA_VISIBLE_DEVICES=0 python -u run_matched_benchmark.py manifest.json "$R" --gpu --dtype float32 --min-free-gb 60 \
  --stacks F2-H-S24 F2-H-S17 F2-H-S00 F2-H-S05 F2-L-S21 F2-L-S14 F2-L-S11 F2-L-S05 \
           F3-H-S00 F3-H-S17 F3-H-S13 F3-H-S07 F3-L-S18 F3-L-S12 F3-L-S08 F3-L-S00 > "$L/gpu0.log" 2>&1 &
sleep 120   # stagger: let worker 0 claim its first stacks before worker 1 starts
CUDA_VISIBLE_DEVICES=1 python -u run_matched_benchmark.py manifest.json "$R" --gpu --dtype float32 --min-free-gb 60 \
  --stacks F3-L-S00 F3-L-S08 F3-L-S12 F3-L-S18 F3-H-S07 F3-H-S13 > "$L/gpu1.log" 2>&1 &
wait
echo "both workers finished"
