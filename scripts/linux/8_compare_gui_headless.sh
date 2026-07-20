#!/usr/bin/env bash
# ============================================================================
#  8_compare_gui_headless.sh  (Linux/macOS)
#  Verify GUI-mode processing and this headless bfs-batch path produce IDENTICAL
#  outputs. Point it at the two project roots (one processed in the GUI, one by
#  3/5). Per step (raw -> black-ref -> attenuation -> denoise), per scene, per
#  channel it reports max/mean abs diff, MSE, Pearson r + identical flag, and
#  compares the ProcessingLogs (normalized). Writes compare_report.csv (+ _logs.csv).
# ============================================================================
set -uo pipefail

SRC="${SRC:-$HOME/BFS2_main_source_aicsfiles/BFS}"
BFS="${BFS:-$HOME/BFS2_2.26.1_3.14/BFS}"

ROOT="$BFS/project"
[ -f "$HOME/.bfs_labelfree_root" ] && ROOT="$(cat "$HOME/.bfs_labelfree_root")"
# Default: compare the no_batch_norm run vs the batch_norm run (or point GUI at a GUI-processed root).
GUI="$ROOT/no_batch_norm"
HEADLESS="$ROOT/batch_norm"

PY="$BFS/.venv/bin/python"; [ -x "$PY" ] || PY="$(command -v python3 || true)"
[ -n "$PY" ] && [ -x "$PY" ] || { echo "ERROR: no python found"; exit 1; }
[ -f "$SRC/scripts/compare_processing.py" ] || { echo "ERROR: compare_processing.py not found under $SRC/scripts"; exit 1; }

read -rp "GUI-processed project root [$GUI]: " x; GUI="${x:-$GUI}"
read -rp "Headless (3/5) project root [$HEADLESS]: " x; HEADLESS="${x:-$HEADLESS}"
echo "Which plates (barcodes)?  blank = all common plates"
read -rp "  Barcodes [all]: " BARCODES; BARCODES="${BARCODES:-all}"
read -rp "  Tolerance (max abs diff still a match; 0 = bit-identical) [0]: " TOL; TOL="${TOL:-0}"

"$PY" "$SRC/scripts/compare_processing.py" --gui "$GUI" --headless "$HEADLESS" --barcodes "$BARCODES" --tol "$TOL"
rc=$?
[ "$rc" -eq 2 ] && { echo "Outputs DIFFER (see compare_report.csv)"; exit 2; }
[ "$rc" -ne 0 ] && { echo "Compare reported a problem"; exit 1; }
echo "Done. See $HEADLESS/compare_report.csv and $HEADLESS/compare_report_logs.csv"
