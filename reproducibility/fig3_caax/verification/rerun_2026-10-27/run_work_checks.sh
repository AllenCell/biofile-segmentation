#!/usr/bin/env bash
# Re-run the original verification/work/ checks against bfs-paper-figures PR #8 head.
#
# usage: FIGREPO=<bfs-paper-figures checkout> WORKSPACE=<new empty dir> bash run_work_checks.sh
#   FIGREPO only has to contain commit 958e372ae; files are read with `git show`, never checked out.
#   PY defaults to ~/miniforge3/envs/bfs2/bin/python (needs numpy and tifffile; u.py reads masks).
# Writes only into WORKSPACE. Reads F:/D: and two Windows-side BFS clones, all read-only.
# b.sh runs `git status`; GIT_OPTIONAL_LOCKS=0 keeps it from refreshing that clone's index.
set -u
: "${FIGREPO:?}" "${WORKSPACE:?}"
REF=${REF:-958e372ae92762d2ba15a16d0a063737fad42f5e}
PY=${PY:-$HOME/miniforge3/envs/bfs2/bin/python}
HERE=$(cd "$(dirname "$0")" && pwd)
export CUDA_VISIBLE_DEVICES="" GIT_OPTIONAL_LOCKS=0
mkdir -p "$WORKSPACE/src" && cd "$WORKSPACE" || exit 1
cp "$HERE"/../work/* .
MC=data/figure3_reference_options_2026-09-23/matched_cpdino
git -C "$FIGREPO" show "$REF:$MC/source_masks.json" > src/data_figure3_reference_options_2026-09-23_matched_cpdino_source_masks.json
for t in stack_scores.csv figure_3_cell_by_nuclei_expand_ap.csv figure_3_cell_by_nuclei_expand_depth_and_cnr.csv; do
  git -C "$FIGREPO" show "$REF:$MC/$t" > "src/mc_$t"
done
git -C "$FIGREPO" show "$REF:data/figure3_matched_review/metadata.json" > src/f3mr_metadata.json
for s in c d e f g h i j k m n o q r s t u v w x; do
  "$PY" -I "$s.py" > "$s.out" 2>&1; echo "$s.py exit=$?"
done
for s in a b l p; do bash "$s.sh" > "$s.out" 2>&1; echo "$s.sh exit=$?"; done
