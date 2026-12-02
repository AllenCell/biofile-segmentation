#!/usr/bin/env bash
# Post step of a Figure 7 feature route (CPU): compare the delivered table with the published one.
#   bash fig7_post_table.sh <the route's kept local copy, {local}> <stage> <published table>
# Writes $OUT/compare_<stage>.out and compare_<stage>_columns.tsv (run it through post_checks.sh, which sets OUT
# and files the folder in the run folder on VAST). The published table's sha256 is the one the guide records
# (fig7_mitotic/verification/runs/input_hashes.tsv, key features/<stage>). PY: a Python with pandas.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
local_copy=$1 stage=$2 ref=$3
: "${OUT:?run through post_checks.sh}"
hashes="$here/../../../fig7_mitotic/verification/runs/input_hashes.tsv"
expect=$(awk -F'\t' -v k="features/$stage" '$1 == k {print $5}' "$hashes")
[ -n "$expect" ] || { echo "no recorded sha256 for features/$stage in $hashes"; exit 2; }
"${PY:-python3}" "$here/compare_tables.py" "$local_copy/features/${stage}_features.csv" "$ref" \
  --expect-sha256 "$expect" --tsv "$OUT/compare_${stage}_columns.tsv" > "$OUT/compare_${stage}.out" 2>&1 || rc=$?
cat "$OUT/compare_${stage}.out"
exit "${rc:-0}"   # 0 identical or within tolerance, 1 differs, 2 structure; post_checks.sh files the output either way
