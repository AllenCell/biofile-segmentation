#!/usr/bin/env bash
# Score Figure 5 from raw, run 2 (republish_v5/fig5_from_raw_v2: main f0dec5b6e + #900 + #902, cf593eaf4) exactly as
# fig5_from_raw_main was scored (verification/fig5_from_raw_main/run/score.sh): the review mapped by voxel overlap
# (map_review --mode auto), the numbers checked in frozen and figure mode, HOCT the published run unchanged. Then the
# preprocessed stages are compared voxel by voxel with the published F: folder on the same six timepoints.
# CPU only, not a GPU-queue job. Run from anywhere; it changes into the reprodoc checkout.
set -uo pipefail
ROOT=/home/derekt/bfs_wt/reprodoc
PY=$HOME/miniforge3/envs/bfs2/bin/python
NEW=/mnt/d/BFS_repro_main_20261027/republish_v5/fig5_from_raw_v2
O=/mnt/d/BFS_repro_main_20261027/republish_v5/fig5_from_raw_v2_score
RUN=$NEW/tracked/FixedOffsetCorrected_AttenuationCorrected_Denoised_Crop_3d_flows_tracked/stitched_with_metadata_S0
PUB_PRE=/mnt/f/Lattice_20260626_AICS61_H2B_2.34_3.13/preprocessed
P=reproducibility/fig5_lattice
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
[ -s "$RUN/tracking_data.json" ] || { echo "no tracking_data.json in $RUN"; exit 4; }
mkdir -p "$O"
cd "$ROOT" || exit 1
echo "reprodoc $(git rev-parse --short=9 HEAD); python $("$PY" -c 'import sys; print(sys.version.split()[0])'); start $(date '+%F %T')"
( t=$(date +%s)
  "$PY" -I $P/verification/fig5_from_raw_main/run/compare_stages.py "$NEW/preprocessed" "$PUB_PRE" 100,150,200,221,250,299 \
      > "$O/stage_compare.csv" 2> "$O/stage_compare.log"
  echo "compare_stages exit $? $(( $(date +%s) - t )) s" ) &
CMP=$!
( t=$(date +%s)
  "$PY" $P/map_review.py --tracker BFS --reviewed-run /mnt/d/BFS_tracking_figure/exp/pr777_lattice/stitched_with_metadata_S0 \
      --new-run "$RUN" --review $P/review --out "$O/review" > "$O/map_review.log" 2>&1
  echo "map_review exit $? $(( $(date +%s) - t )) s" ) &
MAP=$!
t=$(date +%s)
"$PY" $P/score/build_partial_gt.py --out "$O/gt" > "$O/build_partial_gt.log" 2>&1; echo "build_partial_gt exit $? $(( $(date +%s) - t )) s"
t=$(date +%s)
"$PY" $P/score/partial_ctc_eval.py --gt "$O/gt" --bfs-run "$RUN" --out "$O/partial_bfs" --official > "$O/partial_bfs.log" 2>&1
echo "partial_ctc_eval exit $? $(( $(date +%s) - t )) s"
wait $MAP
t=$(date +%s)
"$PY" $P/compute_fig5_numbers.py --arm fig5_from_raw_v2 --bfs-run "$RUN" \
    --hoct-run /mnt/d/BFS_tracking_figure/lattice_hoct/beadfilt/hoct --review "$O/review" \
    --bfs-partial-ctc "$O/partial_bfs" --hoct-partial-ctc $P/verification/published/partial_ctc_hoct \
    --out-dir "$O/numbers" > "$O/compute.log" 2>&1
echo "compute_fig5_numbers exit $? $(( $(date +%s) - t )) s"
for mode in frozen figure; do
  "$PY" $P/verify_numbers.py "$O/numbers/fig5_numbers.csv" --mode $mode > "$O/verify_$mode.log" 2>&1
  echo "verify $mode exit $?: $(grep -vc '^OK ' "$O/verify_$mode.log") non-OK lines"
done
wait $CMP
echo "end $(date '+%F %T')"
