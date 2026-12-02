#!/bin/bash
# Figure 6 / S11 comparison of the four Beaker arms (fig6_hoct's post command, through post_to_run.sh, so $OUT is a
# new folder delivered into fig6_hoct's run folder as s11_compare/):
#   fig6_compare.sh <fig6_ft_dn local copy> <fig6_ft_raw local copy> <fig6_hoct local copy>
# 1. s11_view.py lays the delivered copies out as the S11 arm folders (links; $OUT_view, beside $OUT, not delivered);
# 2. ../../../regen_main/s11/compare.py --part all: the S11 rerun's own comparison against the published arms
#    (masks, BFS tracks, HOCT tracks) and the published v9 figure pipeline re-run on these arms, every scored CSV
#    diffed, the manuscript text diffed (summary.md; the job receipts it looks for are the workstation run's, so its
#    Provenance section lists them as missing for Beaker arms);
# (fig6_arm_compare.sh compares each BFS arm with the local regeneration and the published arm.)
# CPU only (CUDA_VISIBLE_DEVICES is empty in regen.py posts). Reads everything else read-only.
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../../.." && pwd)
: "${OUT:?run through post_to_run.sh}"
DN=${1:?dn copy}; RAW=${2:?raw copy}; HOCT=${3:?hoct copy}
. "$here/../../../common/repro_settings.sh"
PY=${S11_PY:-}; [ -n "$PY" ] || PY=$(repro_python BFS2_TRT11) || exit 2   # numpy, pandas, tifffile (compare.py's FIG_PY)
VIEW="${OUT}_view"
rc=0
"$PY" -I "$here/s11_view.py" "$VIEW" --dn "$DN" --raw "$RAW" --hoct "$HOCT" || exit 2
cp "$VIEW/VIEW.tsv" "$OUT/VIEW.tsv"
echo "== compare.py --part ${S11_PART:-all} (published arms vs the Beaker arms)"
"$PY" -B "$repo/reproducibility/regen_main/s11/compare.py" --part "${S11_PART:-all}" --regen "$VIEW" \
  --out "$OUT/s11_compare" ${S11_FRAMES:+--frames "$S11_FRAMES"} > "$OUT/s11_compare.stdout" 2>&1 || rc=$?
echo "compare.py rc=$rc"; tail -n 5 "$OUT/s11_compare.stdout"
exit $rc
