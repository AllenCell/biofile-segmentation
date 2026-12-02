#!/bin/bash
# Wait for the current workers, keep v1 offsets as a backup, recompute offsets (with shared/exterior split).
R=/mnt/f/seg_boundary_alignment_score/matched_benchmark_results
B=/mnt/f/seg_boundary_alignment_score/matched_benchmark_results_offsets_v1
while pgrep -f "run_matched_benchmark.py manifest.json" >/dev/null; do sleep 60; done
echo "$(date +%T) alignment workers finished; alignment CSVs: $(ls $R/*/*.csv | grep -vc normal_offset)/128"
for f in $R/*/*_normal_offset.csv; do d=$B/$(basename $(dirname $f)); mkdir -p $d; mv "$f" "$d/"; done
rm -f $R/*/.claim
echo "$(date +%T) v1 offsets moved to $B; recomputing"
/mnt/f/seg_boundary_alignment_score/optimized/run_workers.sh
echo "$(date +%T) done: offsets $(ls $R/*/*_normal_offset.csv | wc -l)/128, alignment $(ls $R/*/*.csv | grep -vc normal_offset)/128"
