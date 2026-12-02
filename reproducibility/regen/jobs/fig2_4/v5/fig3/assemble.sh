#!/bin/bash
# assemble.sh [--partial] [--workers N]
#
# After all 400 Figure 3 republish cases are DONE (jobs/fig3.jobs), gather the regenerated masks, re-score with
# bfs-paper-figures' own scorer, stage the frozen figure data into
#   /mnt/d/BFS_repro_main_20261027/republish_v5/fig3/stage/
#       figure3_reference_options_2026-09-23/matched_cpdino/   (-> data/ of the figures repo, same name)
#       figure3_matched_review/                                (-> data/ of the figures repo, same name)
# run the renderers' own data checks against it (read-only), and write
#   change_report.csv / change_summary.md / republish_vs_main_trt11.csv   (beside this script).
# --partial is for testing before the run is finished: missing cases use the PUBLISHED masks and everything goes to
# assembly_partial_test/, stage_partial_test/, *_partial_test.* instead.
#
# Needs: a bfs-paper-figures checkout at PR #8 head 958e372ae with `uv sync --frozen --extra images` done
#   (FIGREPO, default /home/derekt/bfs_wt/figrep_fig3); read access to F:\BFS_final_figures_20260921 (study.json,
#   published receipts and masks, raw images), F:\BFS_figure3_reference_options_20260923 (only with --partial) and
#   the regenerated cases; CPU only (~6 GB RAM per worker; ~2,700 scene-seconds for a full rescore).
set -euo pipefail
FIGREPO=${FIGREPO:-/home/derekt/bfs_wt/figrep_fig3}
HERE=/mnt/d/BFS_repro_main_20261027/republish_v5/fig3
cd "$HERE"
export FIGREPO
CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 "$FIGREPO/.venv/bin/python" -I "$HERE/tools/assemble.py" --figrepo "$FIGREPO" "$@" 2>&1 \
  | tee "$HERE/assemble$( [[ " $* " == *" --partial "* ]] && echo _partial_test ).log"
