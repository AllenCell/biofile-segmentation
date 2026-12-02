#!/usr/bin/env bash
# Score the Figure 5 run from raw on main df2b8ce56 (republish_v5/fig5_from_raw) with the v33 scorer, as the README's
# "3. Score" step and the win236_resegmented arm do: a re-segmented run, so the review is mapped by voxel overlap
# (map_review --mode auto) and the numbers are checked in frozen mode. HOCT is the published run, unchanged.
# CPU only. Run from anywhere; it changes into the reprodoc checkout so compute_fig5_numbers.py imports that bfs2.
set -uo pipefail
ROOT=/home/derekt/bfs_wt/reprodoc
PY=$HOME/miniforge3/envs/bfs2/bin/python
O=/mnt/d/BFS_repro_main_20261027/republish_v5/fig5_from_raw_score
RUN=/mnt/d/BFS_repro_main_20261027/republish_v5/fig5_from_raw/tracked/FixedOffsetCorrected_AttenuationCorrected_Denoised_Crop_3d_flows_tracked/stitched_with_metadata_S0
P=reproducibility/fig5_lattice
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
cd "$ROOT" || exit 1
echo "reprodoc $(git rev-parse --short=9 HEAD); python $("$PY" -c 'import sys; print(sys.version.split()[0])'); start $(date '+%F %T')"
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
"$PY" $P/compute_fig5_numbers.py --arm fig5_from_raw_main --bfs-run "$RUN" \
    --hoct-run /mnt/d/BFS_tracking_figure/lattice_hoct/beadfilt/hoct --review "$O/review" \
    --bfs-partial-ctc "$O/partial_bfs" --hoct-partial-ctc $P/verification/published/partial_ctc_hoct \
    --out-dir "$O/numbers" > "$O/compute.log" 2>&1
echo "compute_fig5_numbers exit $? $(( $(date +%s) - t )) s"
for mode in frozen figure; do
  "$PY" $P/verify_numbers.py "$O/numbers/fig5_numbers.csv" --mode $mode > "$O/verify_$mode.log" 2>&1
  echo "verify $mode exit $?: $(grep -vc '^OK ' "$O/verify_$mode.log") non-OK lines"
done
echo "end $(date '+%F %T')"
