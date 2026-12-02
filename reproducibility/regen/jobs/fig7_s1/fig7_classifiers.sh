#!/usr/bin/env bash
# Post step of the last Figure 7 route (CPU, about an hour): steps 4 and 5 of reproducibility/fig7_mitotic/README.md
# on the four regenerated tables, checked against the published ones.
#   bash fig7_classifiers.sh <raw local copy> <+BR local copy> <+z att local copy> <+denoise local copy>
# Run it through post_checks.sh, which sets OUT (filed in the run folder on VAST). Needs: PY (pandas and
# scikit-learn: the ablation venv), git, the VAST share (mounted at $BFS_REPRO_VAST_MOUNT, or robocopy.exe from
# \\allen) and network access to GitHub.
#   1. a classifier project of its own under $BFS_REGEN_CHECKS_ROOT/work/: features/ links to the four delivered
#      tables; annotations/ the headline's export (20261110_150913, with the reviewed sisters) and the bad-mask
#      review, copied from the VAST archive (the source of record; the workstation folder
#      D:\classifier annotations_8816_nikon_mitotic is never read or written) and checked against input_hashes.tsv;
#   2. a clone of the figures repository (FIGREPO_URL) at FIGREPO_COMMIT, read only (Figure 7 was first published
#      from the earlier figures repository's PR #13; FIGREPO_COMMIT holds the same scripts and tables, and its
#      figure_7.pdf has the same bytes);
#   3. step 4, filter_classifier_features.py -> $OUT/intensity_texture/, each table's sha256 against the published one;
#   4. step 5 through the guide's tier-2 script (verification/tier2/classifiers.sh): rebuild the headline data
#      version, sisters_reviewed 2026-11-10, from the regenerated tables and compare every table with the committed one.
# Exit 0 only when everything matches; post_checks.sh files the outputs either way.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
guide="$here/../../../fig7_mitotic"
. "$here/../../../common/repro_settings.sh"
: "${OUT:?run through post_checks.sh}" "${PY:?a Python with pandas and scikit-learn}"
[ $# -eq 4 ] || { echo "usage: $0 <raw> <br> <zatt> <denoised> (local copies)"; exit 2; }
repro_need FIGREPO_URL FIGREPO_COMMIT
COMMIT=$FIGREPO_COMMIT
NAME=sisters_reviewed DATE=2026-11-10 EXPORT=mitotic_annotations_20261110_150913
REPO_URL=$FIGREPO_URL
ANN_REL='Fig7_mitotic_phase_classifier/annotations/classifier annotations_8816_nikon_mitotic/annotations'
hashes="$guide/verification/runs/input_hashes.tsv"
sha_of() { awk -F'\t' -v k="$1" '$1 == k {print $5}' "$hashes"; }
work_root=${BFS_REGEN_CHECKS_ROOT:-}
[ -n "$work_root" ] || { repro_need BFS_REPRO_LOCAL_ROOT; work_root=$BFS_REPRO_LOCAL_ROOT/regen_checks; }
work_root=$work_root/work
mkdir -p "$work_root"
W=$(mktemp -d "$work_root/fig7_classifiers.XXXXXX")
echo "work folder $W (kept)" | tee "$OUT/SUMMARY.txt"
ROOT="$W/root"
mkdir -p "$ROOT/features" "$ROOT/annotations"
i=0
for stage in Raw_Crop BROffsetCorrected_Crop BROffsetCorrected_AttenuationCorrected_Crop \
             BROffsetCorrected_AttenuationCorrected_Denoised_Crop; do
  i=$((i + 1))
  t="${!i}/features/${stage}_features.csv"
  [ -s "$t" ] || { echo "missing table $t"; exit 2; }
  ln -s "$t" "$ROOT/features/${stage}_features.csv"
done
if [ -d "$VAST_ARCHIVE" ]; then
  cp "$VAST_ARCHIVE/$ANN_REL/$EXPORT.csv" "$VAST_ARCHIVE/$ANN_REL/mitotic_annotations_review.csv" "$ROOT/annotations/"
else  # the share is not mounted here: robocopy reads it from Windows
  win_root=$(wslpath -w "$ROOT/annotations")
  ann_unc='\\allen\aics\bfs\BFS_paper_2026\'$(printf '%s' "$ANN_REL" | tr '/' '\\')
  robocopy.exe "$ann_unc" "$win_root" "$EXPORT.csv" mitotic_annotations_review.csv \
    /COPY:DAT /R:3 /W:10 /NP /NFL /NDL > "$W/robocopy_annotations.log" || [ $? -lt 8 ]
fi
for f in "$EXPORT" mitotic_annotations_review; do
  got=$(sha256sum "$ROOT/annotations/$f.csv" | cut -c1-64)
  [ "$got" = "$(sha_of "annotations/$f")" ] || { echo "annotations/$f.csv is $got, not the recorded sha256"; exit 2; }
done
echo "annotations: $EXPORT.csv and the review, from the VAST archive, sha256 as recorded" | tee -a "$OUT/SUMMARY.txt"

# only what steps 4-5 read: the scripts, the package and the committed tables of the rebuilt version
git clone -q --filter=blob:none --no-checkout "$REPO_URL" "$W/figrepo"
git -C "$W/figrepo" sparse-checkout set --no-cone /scripts/ /src/ /pyproject.toml \
  "/data/mitotic_ablation_leaf3_${NAME}_${DATE}/" "/data/mitotic_ablation_leaf1_${NAME}_${DATE}/"
git -C "$W/figrepo" -c advice.detachedHead=false checkout -q "$COMMIT"
echo "figures repo $REPO_URL at $(git -C "$W/figrepo" rev-parse HEAD)" | tee -a "$OUT/SUMMARY.txt"

status=0
# step 4: the intensity-and-texture tables
(cd "$W/figrepo" && PYTHONPATH=src "$PY" scripts/filter_classifier_features.py "$ROOT/features" \
  --out-dir "$OUT/intensity_texture") > "$OUT/filter_classifier_features.out" 2>&1
for f in "$OUT"/intensity_texture/*.csv; do
  n=$(basename "$f" .csv)
  key="features_filtered/${n%_features}"
  [ "$n" = feature_verdicts ] && key=features_filtered/feature_verdicts
  got=$(sha256sum "$f" | cut -c1-64) expect=$(sha_of "$key")
  verdict=DIFFER
  [ "$got" = "$expect" ] && verdict=BYTE-IDENTICAL
  [ "$verdict" = BYTE-IDENTICAL ] || status=1
  echo "step 4 $n: $got (published $expect) $verdict" | tee -a "$OUT/SUMMARY.txt"
done
# step 5: the headline data version, rebuilt and compared table by table (tier 2)
rc=0
log="$OUT/tier2_$NAME.out"
FIGREPO="$W/figrepo" SCRATCH="$W/tier2_$NAME" ROOT="$ROOT" \
  ANN="$ROOT/annotations/$EXPORT.csv" NAME="$NAME" DATE="$DATE" PY="$PY" \
  bash "$guide/verification/tier2/classifiers.sh" > "$log" 2>&1 || rc=$?
echo "step 5 (tier 2, $NAME $DATE): exit $rc; $(grep -c IDENTICAL "$log") identical," \
  "$(grep -c 'EQUAL WITHIN' "$log") equal within 1e-12, $(grep -c 'DIFFER$' "$log") differ" \
  | tee -a "$OUT/SUMMARY.txt"
[ "$rc" -eq 0 ] || status=1
# file the rebuilt tables and the build log (not the rebuild's copies of the committed scripts)
mkdir -p "$OUT/tier2_$NAME"
cp -a "$W/tier2_$NAME/data" "$W/tier2_$NAME/build.log" "$OUT/tier2_$NAME/" 2>/dev/null || true
echo "status $status" | tee -a "$OUT/SUMMARY.txt"
exit $status
