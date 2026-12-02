#!/bin/bash
# assemble.sh: after the shared scheduler has finished, turn the regenerated masks into the republished Figure 4 data.
#
#   1. checks that all 48 Figure 4 lines (jobs/fig4.jobs) wrote DONE;
#   2. bin/assemble.py: resolves all 800 scored predictions and 100 references (404 from this figure's cases, 396 +
#      the references from the Figure 2/3 republish, matched by the published mask's sha256 in
#      republish/fig2/cases.csv and republish/fig3/tools/cases.jsonl; each needs its case's DONE), re-scores every
#      case with the published scoring code (bfs-paper-figures 958e372), and writes the six tables, cases_compare.csv
#      and change_report.csv into assembly/final/;
#   3. bin/stage.py: stages stage/figure4_ablation_2026-09-23/ and stage/figure4_overlays/ (shaped like the figures
#      repo's data/<dataset>/; never written into a figures repo) and runs the figure code's own input checks.
#
# Needs: CPU only (~30-60 min with 6 workers, ~15 GB RAM per worker on the largest F3-L stacks), read access to F:
# (study.json, stage images, published masks for the voxel comparison, Fig 2/3 reference caches' metadata), the
# Python env ~/miniforge3/envs/bfs2 (numpy 2.4.6, pandas 2.3.3, scipy 1.18.0, tifffile, scikit-image, matplotlib: the
# scoring env of the published guide). Re-running is safe: scored cases are cached under assembly/final/work.
# Self-test of the scorer (published masks -> the published tables byte for byte): see VALIDATION.md.
# usage: bash assemble.sh            (WORKERS=6 by default; PARTIAL=1 to assemble whatever is finished, never staged)
set -euo pipefail
FIG=/mnt/d/BFS_repro_main_20261027/republish_v5/fig4
JOBS=/mnt/d/BFS_repro_main_20261027/republish_v5/jobs/fig4.jobs
PY=/home/derekt/miniforge3/envs/bfs2/bin/python
WORKERS=${WORKERS:-6}
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=
cd "$FIG/bin"

missing=0
while IFS=$'\t' read -r prio case model input est gb done cmd; do
  [ "$prio" = priority ] && continue
  [ -e "$done" ] || { echo "not done: $case"; missing=$((missing + 1)); }
done < "$JOBS"
if [ "${PARTIAL:-0}" = 1 ]; then
  out=$FIG/assembly/partial_$(date +%Y%m%d_%H%M%S)
  echo "PARTIAL assembly ($missing Figure 4 lines not done) -> $out"
  "$PY" -I assemble.py --out "$out" --partial --workers "$WORKERS"
  exit 0
fi
[ "$missing" -eq 0 ] || { echo "$missing Figure 4 lines are not done; rerun when the scheduler has finished"; exit 1; }

out=$FIG/assembly/final
mkdir -p "$out"
"$PY" -I assemble.py --out "$out" --workers "$WORKERS" 2>&1 | tee -a "$out/assemble.log"
[ -e "$FIG/stage" ] && { echo "$FIG/stage exists; move it aside to restage"; exit 1; }
"$PY" -I stage.py --assembly "$out" --stage "$FIG/stage" 2>&1 | tee -a "$out/stage.log"
echo "tables:        $out/tables"
echo "per case:      $out/cases_compare.csv"
echo "change report: $out/change_report.csv"
echo "staged:        $FIG/stage  (figure4_ablation_2026-09-23/, figure4_overlays/, STAGE_SHA256.json)"
# Draw the three figures from the staged data (isolated copy of bfs-paper-figures 958e372; never the repo itself)
bash "$FIG/bin/build_figures.sh" "$FIG/stage" "$out/figbuild" 2>&1 | tee -a "$out/figbuild.log"
