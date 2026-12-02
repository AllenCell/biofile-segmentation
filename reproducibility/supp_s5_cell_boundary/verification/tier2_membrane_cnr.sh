#!/usr/bin/env bash
# Tier 2: replay scripts/boundary_alignment_membrane_cnr.py (CPU) in a scratch copy of the
# repo layout, then compare with data/boundary_alignment_2026-10-15/figure3/membrane_shell.csv.
# Reads raw C0 images and reference masks listed in F:\seg_boundary_alignment_score\optimized\manifest.json.
# usage: FIGREPO=... WORK=<new empty folder> bash tier2_membrane_cnr.sh
set -eu
FIGREPO=${FIGREPO:?}; WORK=${WORK:?}
export CUDA_VISIBLE_DEVICES=""
mkdir "$WORK"
mkdir -p "$WORK/scripts" "$WORK/data/figure3_reference_options_2026-09-23/matched_cpdino" "$WORK/data/boundary_alignment_2026-10-15/figure3"
cp "$FIGREPO/scripts/boundary_alignment_membrane_cnr.py" "$WORK/scripts/"
cp "$FIGREPO/data/figure3_reference_options_2026-09-23/matched_cpdino/reference_object_scores.csv.gz" \
   "$WORK/data/figure3_reference_options_2026-09-23/matched_cpdino/"
cd "$WORK"
start=$(date +%s)
"$FIGREPO/.venv/bin/python" -I scripts/boundary_alignment_membrane_cnr.py
echo "wall $(( $(date +%s) - start )) s"
a=$(sha256sum data/boundary_alignment_2026-10-15/figure3/membrane_shell.csv | cut -c1-64)
b=$(sha256sum "$FIGREPO/data/boundary_alignment_2026-10-15/figure3/membrane_shell.csv" | cut -c1-64)
echo "membrane_shell.csv rebuilt=$a frozen=$b $([ "$a" = "$b" ] && echo BYTE-IDENTICAL || echo DIFFERENT)"
[ "$a" = "$b" ]
