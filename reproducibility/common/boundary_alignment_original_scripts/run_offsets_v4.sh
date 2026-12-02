#!/bin/bash
# Offsets only, nearest-significant-edge rule, +/-1.5 um, for all three scorings (no inference).
O=/mnt/f/seg_boundary_alignment_score/optimized; F=/mnt/f/seg_boundary_alignment_score; L=$F/matched_benchmark_logs
cd "$O"; export MPLBACKEND=Agg PYTHONPATH="$O"
stacks() { python3 -c "import json; print(' '.join(e['stack'] for e in json.load(open('$1'))))"; }
backup() { for f in $1/*/*_normal_offset.csv; do d=$2/$(basename $(dirname $f)); mkdir -p $d; mv "$f" "$d/"; done; }
pair() {
  local tag=$1 man=$2 out=$3; shift 3
  local fwd=$(stacks $man); local rev=$(echo $fwd | tr ' ' '\n' | tac | tr '\n' ' ')
  echo "$(date +%T) start $tag"
  CUDA_VISIBLE_DEVICES=0 python -u run_matched_benchmark.py $man "$out" --gpu --dtype float32 --min-free-gb 60 --offsets-only --search-um 1.5 "$@" --stacks $fwd > "$L/v4_${tag}_gpu0.log" 2>&1 &
  sleep 90
  CUDA_VISIBLE_DEVICES=1 python -u run_matched_benchmark.py $man "$out" --gpu --dtype float32 --min-free-gb 60 --offsets-only --search-um 1.5 "$@" --stacks $rev > "$L/v4_${tag}_gpu1.log" 2>&1 &
  wait; rm -f "$out"/*/.claim
  echo "$(date +%T) done $tag: $(ls "$out"/*/*_normal_offset.csv 2>/dev/null | wc -l) offset CSVs"
}
backup $F/matched_benchmark_results $F/_offsets_v3_strongest_peak/restored_image
backup $F/matched_benchmark_results_raw_image $F/_offsets_v3_strongest_peak/raw_image
backup $F/matched_benchmark_results_preharmonization $F/_offsets_v3_strongest_peak/preharmonization
pair A manifest.json $F/matched_benchmark_results
pair B manifest.json $F/matched_benchmark_results_raw_image --image raw --inputs raw
pair C manifest_preharmonization.json $F/matched_benchmark_results_preharmonization
echo "$(date +%T) all done"
