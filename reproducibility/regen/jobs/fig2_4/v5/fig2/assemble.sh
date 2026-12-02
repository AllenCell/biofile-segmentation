#!/bin/bash
# assemble.sh: after every case of republish_v5/jobs/fig2.jobs is done, build the republished Figure 2 / S2 data.
#
#   bash /mnt/d/BFS_repro_main_20261027/republish_v5/fig2/assemble.sh            # the real run: all 400 cases
#   bash /mnt/d/BFS_repro_main_20261027/republish_v5/fig2/assemble.sh --partial  # plumbing test: published masks
#        stand in for cases not done yet; writes assembly_partial_test/, stage_partial_test/,
#        change_report_partial_test.csv instead, so a test never mixes with the real outputs
# Needs (all read-only): a bfs-paper-figures checkout at 958e372ae9 with its uv environment (FIGREPO, default
# /home/derekt/bfs_wt/figrep_fig2; its .venv is used directly, never `uv run`, so nothing in it is rewritten),
# the published study F:/BFS_final_figures_20260921 (study.json, analysis/cases receipts, raw images for CNR),
# republish/fig2/{cases.csv,roi_census.csv} and the case folders. CPU only, ~10-20 min with 8 workers.
# Writes only republish/fig2/{assembly,stage}/ and republish/fig2/change_report.csv:
#   assembly/collected.csv        one row per case: republished mask, sha256, objects, engine plan, ROI box
#   assembly/study_root/          shadow study: study.json + analysis/cases/.../nuclei/complete.json -> new masks
#   assembly/scoring/             score_figure2_reference_options.py output (scenes/, tables/)
#   stage/figure2_reference_options_2026-09-23/matched_cpdino/   = data/<same> in the figures repo
#   stage/figure2_matched/                                       = data/figure2_matched (Figure 2 E/F + S2)
#   stage/SHA256SUMS
#   change_report.csv             every number Figure 2 / S2 show: published vs republished
# Figure S3 is NOT assembled here: its per-object edge metrics need a GPU metric run first (see README.md here).
set -euo pipefail
FIG=/mnt/d/BFS_repro_main_20261027/republish_v5/fig2
FIGREPO=${FIGREPO:-/home/derekt/bfs_wt/figrep_fig2}
PY=$FIGREPO/.venv/bin/python
WORKERS=${WORKERS:-8}
PARTIAL=""; SUF=""
[ "${1:-}" = "--partial" ] && { PARTIAL="--partial"; SUF="_partial_test"; }
ASM=$FIG/assembly$SUF
export FIGREPO PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg CUDA_VISIBLE_DEVICES=
[ "$(git -C "$FIGREPO" rev-parse HEAD)" = 958e372ae92762d2ba15a16d0a063737fad42f5e ] || { echo "FIGREPO is not at 958e372ae9"; exit 2; }
[ -z "$(git -C "$FIGREPO" status --porcelain -- scripts src data)" ] || { echo "FIGREPO has local changes"; exit 2; }
mkdir -p $ASM
log=$ASM/assemble.log
exec > >(tee -a "$log") 2>&1
echo "== $(date '+%F %T') assemble.sh $PARTIAL (FIGREPO $FIGREPO)"
cd $FIG/scripts
$PY -I -B assemble_fig2.py prepare $PARTIAL --workers $WORKERS
echo "== $(date '+%F %T') scoring (figures repo scorer, 50 scenes)"
rm -rf $ASM/scoring
( cd $FIGREPO/scripts && PYTHONPATH=$FIGREPO/src $PY -B score_figure2_reference_options.py \
    --root $ASM/study_root --output $ASM/scoring --workers $WORKERS > $ASM/scoring.log 2>&1 )
tail -1 $ASM/scoring.log
echo "== $(date '+%F %T') staging"
$PY -I -B assemble_fig2.py stage $PARTIAL
echo "== $(date '+%F %T') change report"
$PY -I -B assemble_fig2.py report $PARTIAL
echo "== $(date '+%F %T') done"
