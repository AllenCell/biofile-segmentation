#!/bin/bash
# One Figure 6 / S11 BFS arm from Beaker against the local regeneration on the same main code (republish_v5/s11,
# df2b8ce56) and against the published arm (172e3ef74), as ../../../regen_main/beaker/fig6_ft_dn/commands.sh compared
# the 2026-11-01 Beaker run (a regen.py post command, through post_to_run.sh, so $OUT is a new folder delivered into
# the route's run folder):
#   fig6_arm_compare.sh <dn|raw> <the arm's delivered local copy>
# The raw crop (no GPU step) was byte-identical to the published arm on 2026-11-01; masks, mitotic-corrected masks and
# tracks are compared with cmp_masks.py (counts, IoU>0.5 matches, Dice, owner-changed voxels) and track_compare.py.
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../../.." && pwd)
: "${OUT:?run through post_to_run.sh}"
arm=${1:?dn or raw}; copy=${2:?the local copy of the arm}
. "$here/../../../common/repro_settings.sh"
PY=${S11_PY:-}; [ -n "$PY" ] || PY=$(repro_python BFS2_TRT11) || exit 2
T="$repo/reproducibility/regen_main/beaker/tools"
# the local regeneration on main df2b8ce56 (republish_v5/s11) and the published arms (D:\BFS2_Projects\
# Project_Liberali_Organoid\sweeps\finetune\regen), in the VAST archive (the published arms are not archived yet)
LR=${S11_LR:-$VAST_ARCHIVE/Fig6_S1_S8-S11_TableS4_organoid_and_scaling/regen_run_outputs/BFS_repro_main_20261027/republish_v5/s11}
PUB=$VAST_ARCHIVE/Fig6_S1_S8-S11_TableS4_organoid_and_scaling/inputs/BFS2_Projects/Project_Liberali_Organoid/sweeps/finetune/regen
case $arm in dn) pre=FixedOffsetCorrected_Denoised_Crop ;; raw) pre=FixedOffsetCorrected_Crop ;; *) exit 2 ;; esac
o="$OUT"
echo "== $arm: the CPU-only raw crop against the published arm (byte-identical on 2026-11-01)"
"$PY" -I "$T/cmp_masks.py" images "$PUB/fig6_ft_$arm/preprocessed/FixedOffsetCorrected_Crop" \
  "$copy/preprocessed/FixedOffsetCorrected_Crop" > "$o/raw_crop_vs_PUB.out" 2>&1; tail -n 1 "$o/raw_crop_vs_PUB.out"
for ref in LR PUB; do
  if [ $ref = LR ]; then R=$LR/fig6_ft_$arm; else R=$PUB/fig6_ft_$arm; fi
  echo "== $arm vs $ref ($R)"
  [ $arm = dn ] && { "$PY" -I "$T/cmp_masks.py" images "$R/preprocessed/$pre" "$copy/preprocessed/$pre" > "$o/${pre}_vs_$ref.out" 2>&1; tail -n 1 "$o/${pre}_vs_$ref.out"; }
  for d in "${pre}_3d_flows" "${pre}_3d_flows_corrected"; do
    "$PY" -I "$T/cmp_masks.py" labels "$R/segmented/$d" "$copy/segmented/$d" > "$o/${d}_vs_$ref.out" 2>&1; tail -n 2 "$o/${d}_vs_$ref.out"
  done
  "$PY" -I "$T/cmp_masks.py" tracked "$R/tracked" "$copy/tracked" > "$o/tracked_vs_$ref.out" 2>&1; tail -n 2 "$o/tracked_vs_$ref.out" | cut -c1-400
  "$PY" -I "$T/track_compare.py" "$R" "$copy" > "$o/track_compare_vs_$ref.out" 2>&1; tail -n 3 "$o/track_compare_vs_$ref.out" | cut -c1-600
done
