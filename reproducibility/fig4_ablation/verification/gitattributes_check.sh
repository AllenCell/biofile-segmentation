#!/bin/bash
# Will git store the CRLF parameter pins byte-exact? Read-only: git check-attr and git hash-object (nothing is staged).
# For each CRLF pin, the blob git would store (`--path`, attributes applied) must equal the raw bytes
# (`--no-filters`). The control hashes the same file as if it sat one folder up, outside the `-text` rule.
#   bash gitattributes_check.sh            (from anywhere inside the BFS repo)
set -u
R=$(git rev-parse --show-toplevel) || exit 1
cd "$R" || exit 1
bad=0
for f in reproducibility/fig4_ablation/paper_params/preprocessing/*.csv reproducibility/fig2_h2b/paper_params/preprocessing/*.csv \
         reproducibility/fig3_caax/paper_params/preprocessing/*.csv reproducibility/supp_s1_labelfree/paper_params/*.csv; do
  stored=$(git hash-object --path="$f" "$f"); raw=$(git hash-object --no-filters "$f")
  ctrl=$(git hash-object --path="$(dirname "$(dirname "$f")")/control.csv" "$f")
  crlf=$(grep -c $'\r$' "$f")
  [ "$stored" = "$raw" ] && v=BYTE-EXACT || { v=CONVERTED; bad=$((bad + 1)); }
  printf '%-10s %s crlf_lines=%s text=%s control_would_convert=%s\n' "$v" "${f#reproducibility/}" "$crlf" \
    "$(git check-attr text -- "$f" | awk '{print $NF}')" "$([ "$ctrl" != "$raw" ] && echo yes || echo no)"
done
echo "converted: $bad"
[ "$bad" = 0 ]
