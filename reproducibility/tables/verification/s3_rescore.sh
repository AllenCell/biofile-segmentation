#!/usr/bin/env bash
# Table S3 tier-2 check: re-score the two Table S3 BFS reruns from their archived tracking JSON
# (D:\BFS_tracking_figure, now on VAST) with the figures repo's own scorer, and compare every output with the
# frozen folders.
#
#   FIGREPO=<AllenCell/bfs2-paper-figures checkout at FIGREPO_COMMIT>  OUT=<new empty dir>  bash s3_rescore.sh
#
# CPU only; reads the VAST archive and the figures repo, writes only under $OUT.
set -euo pipefail
. "$(cd "$(dirname "$0")/../../common" && pwd)/repro_settings.sh"
: "${FIGREPO:?set FIGREPO}" "${OUT:?set OUT}"
mkdir -p "$OUT"
[ -z "$(ls -A "$OUT")" ] || { echo "OUT must be empty"; exit 1; }
OUT=$(cd "$OUT" && pwd)  # absolute before the cd
cd "$FIGREPO"
L=data/lattice_tracking_2026-10-06
declare -A RUN=(
  [merge_fix_full_2026-10-21]=$VAST_NOT_RELEASED/CTC_Tracking_Data/BFS_tracking_figure/exp/rerun_terminal_merge_fix_20261021
  [rejoin_fix_full_2026-10-22]=$VAST_NOT_RELEASED/CTC_Tracking_Data/BFS_tracking_figure/exp/rerun_rejoin_lineage_fix_20261022_v2
)
declare -A LABEL=([merge_fix_full_2026-10-21]="BFS merge fix" [rejoin_fix_full_2026-10-22]="BFS rejoin fix")
declare -A BASE=(
  [merge_fix_full_2026-10-21]=""
  [rejoin_fix_full_2026-10-22]="--baseline-metrics $L/merge_fix_full_2026-10-21/comparison_metrics.csv"
)
for name in merge_fix_full_2026-10-21 rejoin_fix_full_2026-10-22; do
  json=${RUN[$name]}/tracked/stitched_with_metadata_S0/tracking_data.json
  echo "== $name  (${LABEL[$name]})"
  echo "D: tracking_data.json        $(sha256sum "$json" | cut -c1-64)"
  echo "frozen candidate (gunzip)    $(gzip -dc $L/$name/candidate_tracking_data.json.gz | sha256sum | cut -c1-64)"
  echo "comparison_receipt candidate $(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['candidate_sha256'])" $L/$name/comparison_receipt.json)"
  # shellcheck disable=SC2086
  CUDA_VISIBLE_DEVICES="" uv run --frozen python scripts/compare_tracking_merge_fix.py \
    --candidate-json "$json" --label "${LABEL[$name]}" ${BASE[$name]} --output "$OUT/$name" > "$OUT/$name.log"
  for f in "$OUT/$name"/*; do
    b=$(basename "$f")
    if [ "$b" = candidate_tracking_data.json.gz ]; then
      same=$(cmp -s <(gzip -dc "$f") <(gzip -dc "$L/$name/$b") && echo identical-decompressed || echo DIFFER)
    else
      same=$(cmp -s "$f" "$L/$name/$b" && echo byte-identical || echo DIFFER)
    fi
    echo "  $b: $same"
  done
done
