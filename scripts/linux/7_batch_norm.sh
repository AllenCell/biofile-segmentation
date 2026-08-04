#!/usr/bin/env bash
# ============================================================================
#  7_batch_norm.sh  (Linux/macOS)
#  Per-plate DENOISE batch normalization. From each plate's denoise output it
#  computes per FL channel:  out_min = the modal background (--nuclei-low-pct 0),
#  out_max = P99.99 x (1 + headroom) (--out-max-percentile 99.99), raw_max =
#  mult x median-per-slice-p99 of the pre-denoise step (--raw-max-mult-nuclei 3.13
#  / --raw-max-mult-cyto 5.87) -- and writes these
#  const_ch{ch}_* values (+ denoise_method=Constant Rescaling) into each plate's
#  processing_parameters.csv so a denoise RE-RUN lands every plate in a consistent
#  range (stable label-free training). Brightfield is report-only.
#
#  Flow:  process (3/5)  ->  7_batch_norm  ->  re-run denoise (3/5).
#  Writes batch_norm_report.csv (+ _zscore.csv) with every chosen value (auditable).
# ============================================================================
set -uo pipefail

SRC="${SRC:-$HOME/BFS2_main_source_aicsfiles/BFS}"
BFS="${BFS:-$HOME/BFS2_2.26.1_3.14/BFS}"

PROJ_ROOT="$BFS/project"
[ -f "$HOME/.bfs_labelfree_root" ] && PROJ_ROOT="$(cat "$HOME/.bfs_labelfree_root")"
[ -d "$PROJ_ROOT/no_batch_norm" ] && PROJ_ROOT="$PROJ_ROOT/no_batch_norm"

PY="$BFS/.venv/bin/python"; [ -x "$PY" ] || PY="$(command -v python3 || true)"
[ -n "$PY" ] && [ -x "$PY" ] || { echo "ERROR: no python found"; exit 1; }
[ -f "$SRC/scripts/batch_norm.py" ] || { echo "ERROR: batch_norm.py not found under $SRC/scripts"; exit 1; }

read -rp "Project root [$PROJ_ROOT]: " x; PROJ_ROOT="${x:-$PROJ_ROOT}"
echo "Which plates (barcodes)?  blank = all processed plates"
read -rp "  Barcodes [all]: " BARCODES; BARCODES="${BARCODES:-all}"
echo "Headroom above P99 (fraction; 0.20 = 20%). Higher leaves more range above P99"
echo "for mitotic DNA so its predicted probability stays above interphase."
read -rp "  Headroom [0.20]: " HEADROOM; HEADROOM="${HEADROOM:-0.20}"
read -rp "Dry run (compute + report only, do NOT edit params)? [y/N] " DRY
DRY_ARG=(); [ "${DRY,,}" = "y" ] && DRY_ARG=(--dry-run)
# batch_norm.py refuses to run on fewer than 2 barcodes without --allow-single, since
# "normalizing" one plate against itself is a no-op the caller probably did not intend.
# Without this prompt a single-plate project root could never be run at all.
echo "Normalize even if only ONE plate is found? (single-plate runs are a no-op unless"
echo "you are deliberately re-casting that plate's range) [y/N]"
read -rp "  Allow single [N]: " ALLOW_SINGLE
SINGLE_ARG=(); [ "${ALLOW_SINGLE,,}" = "y" ] && SINGLE_ARG=(--allow-single)

"$PY" "$SRC/scripts/batch_norm.py" --project-root "$PROJ_ROOT" --barcodes "$BARCODES" \
    --headroom "$HEADROOM" "${DRY_ARG[@]}" "${SINGLE_ARG[@]}" || { echo "Batch-norm reported problems"; exit 1; }
echo "Done. See $PROJ_ROOT/batch_norm_report.csv and $PROJ_ROOT/batch_norm_zscore.csv"
echo "If applied, RE-RUN denoise (3 or 5) so the new const_ch recast takes effect."
