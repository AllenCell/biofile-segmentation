#!/usr/bin/env bash
# Tier 2 (classifiers): rebuild one Figure 7 data version from the feature tables and the pinned annotation
# export, in a scratch copy of the committed scripts, and compare every table with the committed one.
#   FIGREPO  AllenCell/bfs2-paper-figures checkout at FIGREPO_COMMIT (read only)
#   SCRATCH  an empty folder for the rebuild
#   ROOT     the classifier project folder that holds features/: its VAST copy is
#            $VAST_ARCHIVE/Fig7_mitotic_phase_classifier/regen_run_outputs/classifier annotations_8816_nikon_mitotic
#            (the annotation exports for ANN are in $VAST_ARCHIVE/Fig7_mitotic_phase_classifier/annotations/<same folder>/annotations)
#   ANN      the annotation export the version was built from
#   NAME, DATE  the version, e.g. features_rerun 2026-11-07
#   PY       a Python with pandas and scikit-learn (the figures env has no scikit-learn by default)
#   COMPARE_ONLY=1  skip the rebuild and compare a build already in SCRATCH
# Tables are compared byte for byte (a gzipped table by its decompressed bytes: gzip stores a timestamp). Where
# the bytes differ, they are compared value by value: every non-numeric column equal and every number within
# 1e-12. The rendered depth plot (.pdf/.png) is not compared.
set -euo pipefail
: "${FIGREPO:?}" "${SCRATCH:?}" "${ROOT:?}" "${ANN:?}" "${NAME:?}" "${DATE:?}" "${PY:?}"
echo "figure repo $(git -C "$FIGREPO" rev-parse HEAD); annotations $(sha256sum "$ANN" | cut -c1-64)"
if [ -z "${COMPARE_ONLY:-}" ]; then
  mkdir -p "$SCRATCH"
  git -C "$FIGREPO" archive HEAD scripts src | tar -x -C "$SCRATCH"
  cd "$SCRATCH"
  start=$(date +%s)
  PY="$PY" bash scripts/build_figure7_data.sh "$ROOT" "$ANN" "$NAME" "$DATE" > build.log 2>&1
  echo "build minutes: $(( ($(date +%s) - start) / 60 ))"
fi
cd "$SCRATCH"
status=0
for leaf in 3 1; do
  d="data/mitotic_ablation_leaf${leaf}_${NAME}_${DATE}"
  for path in "$FIGREPO/$d"/*; do
    f=$(basename "$path")
    case "$f" in
      *.csv) a=$(sha256sum < "$path"); b=$(sha256sum < "$d/$f") ;;
      *.csv.gz) a=$(zcat "$path" | sha256sum); b=$(zcat "$d/$f" | sha256sum) ;;
      *) echo "$d/$f: not compared (rendered plot)"; continue ;;
    esac
    if [ "$a" = "$b" ]; then
      echo "$d/$f: IDENTICAL"
      continue
    fi
    # the forest's threaded predict_proba sums trees in a varying order, so a probability (and anything
    # averaged from it) can move by an ulp or two; labels and counts must still match exactly
    echo -n "$d/$f: "
    "$PY" -c 'import sys, numpy as np, pandas as pd
a, b = pd.read_csv(sys.argv[1]), pd.read_csv(sys.argv[2])
if list(a.columns) != list(b.columns) or len(a) != len(b):
    print("bytes differ; columns or row count differ DIFFER")
    sys.exit(1)
num = a.select_dtypes("number").columns
text = [c for c in a.columns if c not in num]
same_text = all((a[c].astype(str) == b[c].astype(str)).all() for c in text)
d = np.abs(a[num].to_numpy() - b[num].to_numpy())
print(f"bytes differ; non-numeric columns equal: {same_text}; {int((d > 0).sum())} numeric values differ, max abs {d.max():.2e}",
      "EQUAL WITHIN 1e-12" if same_text and d.max() <= 1e-12 else "DIFFER")
sys.exit(0 if same_text and d.max() <= 1e-12 else 1)' "$path" "$d/$f" || status=1
  done
done
exit $status
