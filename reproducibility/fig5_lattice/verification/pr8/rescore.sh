#!/usr/bin/env bash
# rescore.sh -- re-score the archived PR #8 Figure 5 BFS run with the figures repo's own comparison
# script and compare every table it writes with the archived rejoin_fix_full_2026-10-22/ copies.
#
#   bash rescore.sh <figrepo> <empty scratch dir>
#
# This is the command the archive's README gives. It reads only <figrepo>/data and writes only
# <scratch>. CPU, about 1 min. Exit 1 if any archived table is not reproduced byte for byte.
# uv runs with --frozen --extra images, so the shared figures environment keeps scikit-image
# (a plain `uv sync --frozen` would remove it and break the Figure 1-4, S2-S6 and abstract builds).
set -euo pipefail
mkdir -p "$2"
FIG=$(cd "$1" && pwd) OUT=$(cd "$2" && pwd)  # absolute before the cd into the figures repo
export CUDA_VISIBLE_DEVICES=""
D=$FIG/data/lattice_tracking_2026-10-06
mkdir -p "$OUT"
python3 -c "import gzip,sys; open(sys.argv[2],'wb').write(gzip.decompress(open(sys.argv[1],'rb').read()))" \
  "$D/rejoin_fix_full_2026-10-22/candidate_tracking_data.json.gz" "$OUT/candidate.json"
cd "$FIG"
uv run --frozen --extra images python scripts/compare_tracking_merge_fix.py --candidate-json "$OUT/candidate.json" --label 'BFS rejoin fix' \
  --baseline-metrics "$D/merge_fix_full_2026-10-21/comparison_metrics.csv" --output "$OUT/rescore" > "$OUT/rescore.log"
rc=0 n=0
for a in "$OUT"/rescore/*; do
  f=$(basename "$a") n=$((n + 1))
  if cmp -s "$a" "$D/rejoin_fix_full_2026-10-22/$f"; then echo "IDENTICAL $f"; else echo "DIFFERS $f"; rc=1; fi
done
echo "$n tables compared with rejoin_fix_full_2026-10-22/"
exit $rc
