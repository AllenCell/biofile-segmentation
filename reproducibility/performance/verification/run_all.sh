#!/bin/bash
# Run every check behind the performance guide (Figures S8, S9, S10, Table S4).
#
#   FIGREPO=<AllenCell/bfs2-paper-figures checkout at FIGREPO_COMMIT> \
#   PUBLISHED=<folder holding the published figures/ files> \
#   SCRATCH=<empty folder you own> \
#   bash <BFS checkout>/reproducibility/performance/verification/run_all.sh
#
# Every input is only read: the VAST archive, and S10_BENCH below. The tier-1 build
# writes results/<today>/ and results/supp_tables/ inside FIGREPO; everything else
# goes under SCRATCH. No GPU is used (CUDA_VISIBLE_DEVICES is emptied).
#
# Each step's output goes to $SCRATCH/out/<step>.out (or $OUT/<step>.out if OUT is set),
# never beside this script: the *.out files here are the recorded evidence, and the last
# step compares every new output with them (diff in $OUT/<step>.diff). Wall times are
# expected to differ; see EVIDENCE.md.
#
# The figures-repo environment is synced with --extra images. S8-S10 do not need
# scikit-image, but a plain `uv sync --frozen` uninstalls it, and the Figure 1-4, S2-S6
# and graphical-abstract builds in the same checkout then fail with
# "No module named 'skimage'". Syncing the extra keeps one environment valid for all.
#
# TRACKING_FIGURE is where the source tree the frozen data were indexed from is read: by
# default its VAST copy, $VAST_NOT_RELEASED/CTC_Tracking_Data/BFS_tracking_figure (D:\BFS_tracking_figure
# was moved there whole in November 2026). verify_sources.py reads the recorded D: paths from
# there and reports every source it still cannot find as a failure. The figures repository's
# stagers that reexport.py runs read the same archive by default.
# S10_BENCH is the August S10 A/B benchmark folder rederive_s10.py re-derives the committed
# data/performance/results_august_2026.csv from (the published S10 reads the October benchmark,
# whose folder has no logs/ for this script). The August folder was copied to the VAST archive on
# 2026-11-17 (all 47 files), so the default is its archive copy.
set -u
. "$(cd "$(dirname "$0")/../../common" && pwd)/repro_settings.sh"
: "${FIGREPO:?set FIGREPO to an AllenCell/bfs2-paper-figures checkout at FIGREPO_COMMIT}"
: "${PUBLISHED:=$FIGREPO/figures}"
: "${SCRATCH:?set SCRATCH to an empty folder for the re-export and the outputs}"
: "${TRACKING_FIGURE:=$VAST_NOT_RELEASED/CTC_Tracking_Data/BFS_tracking_figure}"
: "${S10_BENCH:=$(repro_vast /mnt/f/BFS2_perf_benchmark_20260826)}"
OUT=${OUT:-$SCRATCH/out}
export CUDA_VISIBLE_DEVICES=""
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT" || exit 1
FIGREPO=$(cd "$FIGREPO" && pwd) SCRATCH=$(cd "$SCRATCH" && pwd) PUBLISHED=$(cd "$PUBLISHED" && pwd) OUT=$(cd "$OUT" && pwd)
cd "$FIGREPO" || exit 1
PY="$FIGREPO/.venv/bin/python -I"
DAY=$(date +%F)
status=0
# Replace local checkout and scratch paths with placeholders, so outputs can be compared and committed.
norm() { sed -e "s|$PUBLISHED|<PUBLISHED>|g" -e "s|$FIGREPO|<FIGREPO>|g" -e "s|$SCRATCH|<SCRATCH>|g" -e "s|$TRACKING_FIGURE|<TRACKING_FIGURE>|g"; }

{
  echo "figures repo: $(git log -1 --format='%H %s')"
  echo "uv: $(uv --version)"
  uv sync --frozen --extra images 2>&1 | tail -2
  $PY -c "import sys, matplotlib, numpy, pandas, scipy; print('python', sys.version.split()[0], 'matplotlib', matplotlib.__version__, 'numpy', numpy.__version__, 'pandas', pandas.__version__, 'scipy', scipy.__version__)"
  for cmd in supp-figure-8 supp-figure-9 supp-figure-10 build-supp-tables; do
    s=$(date +%s)
    uv run --frozen --extra images bfs-figures $cmd > /dev/null 2>&1
    echo "bfs-figures $cmd: exit $? in $(( $(date +%s) - s )) s"
  done
} 2>&1 | norm > "$OUT/tier1_build.out"

{
  R="$FIGREPO/results/$DAY"
  $PY "$HERE/compare_outputs.py" "$PUBLISHED" "$R/supp_figure_8" supp_figure_8.pdf supp_figure_8_page1.pdf \
    supp_figure_8_page2.pdf supp_figure_8_page3.pdf supp_figure_8.ai supp_figure_8.svg \
    supp_figure_8_page2.svg supp_figure_8_page3.svg || echo "STATUS 1"
  $PY "$HERE/compare_outputs.py" "$PUBLISHED" "$R/supp_figure_9" supp_figure_9.pdf supp_figure_9.ai \
    supp_figure_9.svg || echo "STATUS 1"
  $PY "$HERE/compare_outputs.py" "$PUBLISHED" "$R/supp_figure_10" supp_figure_10.pdf supp_figure_10.ai \
    supp_figure_10.svg || echo "STATUS 1"
  $PY "$HERE/compare_outputs.py" "$PUBLISHED" "$FIGREPO/results/supp_tables" table_S4.csv \
    supplementary_tables.md supplementary_tables.xlsx || echo "STATUS 1"
} 2>&1 | norm > "$OUT/tier1_compare.out"
grep -q "^STATUS 1" "$OUT/tier1_compare.out" && status=1

$PY "$HERE/check_legend_numbers.py" "$FIGREPO" "$FIGREPO/results/$DAY" 2>&1 | norm > "$OUT/legend_numbers.out"
[ "${PIPESTATUS[0]}" -eq 0 ] || status=1

MAP=(--map "/mnt/d/BFS_tracking_figure=$TRACKING_FIGURE")
ionice -c3 nice -n 19 $PY "$HERE/verify_sources.py" "$FIGREPO" --masks "${MAP[@]}" 2>&1 | norm > "$OUT/verify_sources.out"

{
  $PY "$HERE/reexport.py" "$FIGREPO" stage_fresh_queue_tracking tracking_fresh_2026-10-24 "$SCRATCH"
  echo "CRLF check of the 4 differing files (source on D: with CR removed vs committed):"
  for f in ladder.csv fits.csv; do
    src=$TRACKING_FIGURE/fresh_2026-10-22/job5/$f
    echo "  $f: source $(wc -c < $src) bytes, $(grep -c $'\r' $src) CRLF lines; CR-stripped sha256 $(tr -d '\r' < $src | sha256sum | cut -c1-16); committed $(sha256sum data/tracking_fresh_2026-10-24/$f | cut -c1-16), job5/$f $(sha256sum data/tracking_fresh_2026-10-24/job5/$f | cut -c1-16)"
  done
  $PY "$HERE/reexport.py" "$FIGREPO" stage_ooc_tracking_scaling tracking_ooc_2026-10-22 "$SCRATCH"
  $PY "$HERE/reexport.py" "$FIGREPO" stage_trt_reproducibility trt_reproducibility_2026-10-22 "$SCRATCH"
} 2>&1 | norm > "$OUT/reexport.out"

{
  $PY "$HERE/rederive_s10.py" "$S10_BENCH" data/performance/results_august_2026.csv || echo "STATUS 1"
  src=$S10_BENCH/results.csv
  echo "results.csv in S10_BENCH: $(wc -c < $src) bytes, CR-stripped sha256 $(tr -d '\r' < $src | sha256sum | cut -c1-16); committed results_august_2026.csv $(sha256sum data/performance/results_august_2026.csv | cut -c1-16)"
} 2>&1 | norm > "$OUT/rederive_s10.out"
grep -q "^STATUS 1" "$OUT/rederive_s10.out" && status=1

{
  echo "pytest tests/test_performance_scaling.py:"
  uv run --frozen --extra images python -m pytest -q -p no:cacheprovider tests/test_performance_scaling.py 2>&1 | tail -3
  echo "scripts/verify_segmentation_scaling_reproduction.py (compares with reviews/performance-scaling-2026-10-05):"
  cp docs/segmentation-scaling-reproduction.json "$SCRATCH/segmentation-scaling-reproduction.json.before"
  uv run --frozen --extra images python scripts/verify_segmentation_scaling_reproduction.py 2>&1 | tail -4
  echo "exit ${PIPESTATUS[0]}"
  echo "review copy vs rebuilt S9 page and tables:"
  for f in segmentation_scaling.pdf segmentation_scaling_companion.pdf segmentation_points_audited.csv native_windows_points.csv; do
    echo "  $f review $(sha256sum reviews/performance-scaling-2026-10-05/$f | cut -c1-16) rebuilt $(sha256sum results/$DAY/supp_figure_9/$f | cut -c1-16)"
  done
  grep -v -E ',F3,|,F5,' reviews/performance-scaling-2026-10-05/segmentation_scaling_exponents.csv \
    | diff -q - results/$DAY/supp_figure_9/completed_point_exponents.csv > /dev/null \
    && echo "  exponents: rebuilt table == review table minus its F3/F5 rows" \
    || echo "  exponents: DIFFER beyond the F3/F5 rows"
  echo "git log of the review PDF and of scaling_panels.py:"
  git log -1 --format='  %h %ad %s' --date=short -- reviews/performance-scaling-2026-10-05/segmentation_scaling.pdf
  git log -3 --format='  %h %ad %s' --date=short -- src/bfs_figures/library/visualize/scaling_panels.py
} 2>&1 | norm > "$OUT/existing_checks.out"
if cmp -s docs/segmentation-scaling-reproduction.json "$SCRATCH/segmentation-scaling-reproduction.json.before"; then
  echo "docs/segmentation-scaling-reproduction.json: unchanged by the run"
else
  echo "docs/segmentation-scaling-reproduction.json: CHANGED by the run; restore it with git"
  status=1
fi

echo "Outputs in $OUT. Compared with the recorded files beside this script:"
for f in tier1_build tier1_compare legend_numbers verify_sources reexport rederive_s10 existing_checks; do
  if diff "$HERE/$f.out" "$OUT/$f.out" > "$OUT/$f.diff"; then
    echo "  $f.out: equal"
  else
    echo "  $f.out: $(grep -c '^[<>]' "$OUT/$f.diff") lines differ (see $OUT/$f.diff)"
  fi
done
echo "exit $status (1 is expected: legend_numbers.out has 6 FAIL lines for the S8 division-rate wording and one for"
echo "the S9 attempt count; at FIGREPO_COMMIT verify_sources.out and existing_checks.out differ from their records,"
echo "which were made against the earlier figures repository's layout: see ../EVIDENCE.md)"
exit $status
