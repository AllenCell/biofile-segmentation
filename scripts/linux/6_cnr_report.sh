#!/usr/bin/env bash
# ============================================================================
#  6_cnr_report.sh  (Linux/macOS)
#  Cross-batch QC: compare FL-channel CNR and brightfield intensity ranges across
#  the preprocessing steps (raw -> black-ref -> attenuation -> denoise) and across
#  plates, to decide empirically whether batch normalization is needed before
#  label-free training. Run AFTER processing (3 or 5). Writes cnr_report.csv +
#  cnr_report_summary.csv under the project root.
# ============================================================================
set -uo pipefail

SRC="${SRC:-$HOME/BFS2_main_source_aicsfiles/BFS}"
BFS="${BFS:-$HOME/BFS2_2.26.1_3.14/BFS}"

PROJ_ROOT="$BFS/project"
[ -f "$HOME/.bfs_labelfree_root" ] && PROJ_ROOT="$(cat "$HOME/.bfs_labelfree_root")"
[ -d "$PROJ_ROOT/no_batch_norm" ] && PROJ_ROOT="$PROJ_ROOT/no_batch_norm"

PY="$BFS/.venv/bin/python"; [ -x "$PY" ] || PY="$(command -v python3 || true)"
[ -n "$PY" ] && [ -x "$PY" ] || { echo "ERROR: no python found"; exit 1; }
[ -f "$SRC/scripts/cnr_report.py" ] || { echo "ERROR: cnr_report.py not found under $SRC/scripts"; exit 1; }

read -rp "Project root [$PROJ_ROOT]: " x; PROJ_ROOT="${x:-$PROJ_ROOT}"
echo "Which plates (barcodes)?  blank = all processed plates"
read -rp "  Barcodes [all]: " BARCODES; BARCODES="${BARCODES:-all}"
read -rp "  Stride-Z (higher=faster, 1=every slice) [4]: " STRIDE; STRIDE="${STRIDE:-4}"

"$PY" "$SRC/scripts/cnr_report.py" --project-root "$PROJ_ROOT" --barcodes "$BARCODES" --stride-z "$STRIDE" \
    || { echo "CNR report reported problems"; exit 1; }
echo "Done. See $PROJ_ROOT/cnr_report.csv and $PROJ_ROOT/cnr_report_summary.csv"
echo "(the summary flags per step/role whether batch normalization is recommended)."
