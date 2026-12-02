#!/bin/bash
# Figure 1 panel B against the published stage images: the eight S21 C0/C1 TIFFs the panel draws (raw crop, black
# reference, + z-attenuation, + denoise; fig1_platform README panel B) of a preprocessing run of the F2-L pin, compared
# pixel for pixel with the published run_20260624_163345 images (regen_main/beaker/tools/img_stats.py: byte and voxel
# identity, max/mean/p99.99 |diff|, correlation). For the validation route fig1_panel_b (validation.yaml), which has
# no post step: run it by hand on its delivered folder, e.g.
#
#   python -I reproducibility/regen/jobs/fig1_5_s7/post_into.py --run-dir '<\\allen\...\reproduction_runs\<date>_fig1_panel_b_<release>>' \
#       --local <its local copy> --sub post_fig1b_compare -- bash reproducibility/regen/jobs/fig1_5_s7/fig1b_compare.sh {local} {post_out}
#
#   fig1b_compare.sh <run folder> <out> [<published project>]
# CPU only; reads both folders, writes <out>/<stage>.out and <out>/SUMMARY.tsv (C0/C1 byte identity). Exit 0 if all 8
# are byte-identical (on main the z-attenuation and denoised stages are not expected to be: Figure 2 guide).
# Without <published project>, the published C0 and C1 stacks are read from their archive copies (the archive holds
# them in two figure groups, so they are linked into one temporary folder per stage; C3 is not archived).
set -uo pipefail
RUN=${1:?run folder}; OUT=${2:?out}; PUB=${3:-}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
. "$HERE/../../../common/repro_settings.sh"
TOOLS=$(cd "$HERE/../../../regen_main/beaker/tools" && pwd)
PY=${FIG1B_PY:-}; [ -n "$PY" ] || PY=$(repro_python BFS2_TRT11) || exit 2
SC=3500008568_20260501_25_5_S21
TMPD=$(mktemp -d); trap 'rm -rf "$TMPD"' EXIT
published() {  # <stage>: the folder holding the published S21 stacks of that stage
  [ -n "$PUB" ] && { echo "$PUB/preprocessed/$1/$SC"; return; }
  mkdir -p "$TMPD/$1"
  for c in C0 C1; do
    ln -s "$(repro_vast "F:\\single_tp_3500008568_20260501_25_5\\preprocessed\\$1\\$SC\\${SC}_${c}_T0001.tif")" "$TMPD/$1/" || return 2
  done
  echo "$TMPD/$1"
}
mkdir -p "$OUT"
printf 'stage\tfiles\tbyte_identical\n' > "$OUT/SUMMARY.tsv"
rc=0
for st in Raw_Crop BROffsetCorrected_Crop BROffsetCorrected_AttenuationCorrected_Crop BROffsetCorrected_AttenuationCorrected_Denoised_Crop; do
  a=$(published "$st") || exit 2; b="$RUN/preprocessed/$st/$SC"   # every TIFF of S21 (C3 too where it exists)
  CUDA_VISIBLE_DEVICES= "$PY" -I "$TOOLS/img_stats.py" "$a" "$b" > "$OUT/$st.out" 2>&1 || rc=1
  same=0; for c in C0 C1; do cmp -s "$a/${SC}_${c}_T0001.tif" "$b/${SC}_${c}_T0001.tif" && same=$((same + 1)); done
  printf '%s\t2\t%s\n' "$st" "$same" >> "$OUT/SUMMARY.tsv"
  [ "$same" -eq 2 ] || rc=1
done
cat "$OUT/SUMMARY.tsv"
exit $rc
