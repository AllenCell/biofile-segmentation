#!/usr/bin/env bash
# Build a fresh check workspace for the scripts in this folder.
#   FIGREPO   a bfs-paper-figures checkout (read with `git show` only; nothing in it is modified)
#   FIGREF    the commit whose committed Figure 4 data the checks read (PR #8 head: 958e372ae927)
#   WORKSPACE a new, empty folder you own
# Then run each check as `WORKSPACE=... FIGREPO=... FIGREF=... bash verification/run.sh <script>.py`.
set -euo pipefail
: "${FIGREPO:?set FIGREPO}" "${FIGREF:?set FIGREF}" "${WORKSPACE:?set WORKSPACE}"
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$WORKSPACE/src"
cp "$here"/*.py "$here"/*.sh "$WORKSPACE"/
for p in \
  data/figure4_ablation_2026-09-23/stack_scores.csv \
  data/figure4_ablation_2026-09-23/ap_per_stack.csv \
  data/figure4_ablation_2026-09-23/miss_volume_by_depth.csv \
  data/figure4_ablation_2026-09-23/model_summary.csv \
  data/figure4_ablation_2026-09-23/coverage.csv \
  data/figure4_ablation_2026-09-23/mask_manifest.csv \
  data/figure4_ablation_2026-09-23/superseded_stack_scores.csv \
  data/figure4_ablation_2026-09-23/crop_corrections.json \
  figures/provenance/figure_4.json \
  scripts/audit_figure4_current.py \
  scripts/score_figure4_ablation.py \
  scripts/score_matched_benchmark.py \
  src/bfs_figures/workflows/figures/figure_4.py; do
  git -C "$FIGREPO" show "$FIGREF:$p" > "$WORKSPACE/src/${p//\//_}"
done
git -C "$FIGREPO" rev-parse "$FIGREF" > "$WORKSPACE/src/FIGREF"
echo "workspace $WORKSPACE built from $(cat "$WORKSPACE/src/FIGREF")"
