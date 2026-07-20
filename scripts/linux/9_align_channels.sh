#!/usr/bin/env bash
# ============================================================================
#  9_align_channels.sh  (Linux/macOS)
#  Camera/channel alignment for label-free training. Per barcode: loads the bead
#  calibration image (from <barcode>.beads_source.json written by 2), registers each
#  FL channel (default 488,640) to the pristine BRIGHTFIELD reference, saves the
#  transform (configs/channel_alignment.json), reports pre/post stats + radial residual
#  profile + before/after images, and applies it to the DENOISED FL TIFFs of every stack
#  (brightfield untouched).  Run AFTER 3/5 and BEFORE 4_train_labelfree.
# ============================================================================
set -uo pipefail

SRC="${SRC:-$HOME/BFS2_main_source_aicsfiles/BFS}"
BFS="${BFS:-$HOME/BFS2_2.26.1_3.14/BFS}"

PROJ_ROOT="$BFS/project"
[ -f "$HOME/.bfs_labelfree_root" ] && PROJ_ROOT="$(cat "$HOME/.bfs_labelfree_root")"
[ -d "$PROJ_ROOT/batch_norm" ] && PROJ_ROOT="$PROJ_ROOT/batch_norm" || { [ -d "$PROJ_ROOT/no_batch_norm" ] && PROJ_ROOT="$PROJ_ROOT/no_batch_norm"; }

PY="$BFS/.venv/bin/python"; [ -x "$PY" ] || PY="$(command -v python3 || true)"
[ -n "$PY" ] && [ -x "$PY" ] || { echo "ERROR: no python found"; exit 1; }
[ -f "$SRC/scripts/align_channels.py" ] || { echo "ERROR: align_channels.py not found under $SRC/scripts"; exit 1; }

echo "Inspect calibration straight from GitHub issues? Enter a range/list (e.g. 69-76) to load"
echo "each issue's bead image and score it (no processing needed). Blank = align processed projects."
read -rp "  Issues [blank=processed]: " ISSUES
ISSUES_ARG=()
if [ -n "$ISSUES" ]; then
  ISSUES_ARG=(--issues "$ISSUES")
  if [ -z "${GITHUB_TOKEN:-}" ]; then read -rsp "GitHub SSO token: " GITHUB_TOKEN; echo; export GITHUB_TOKEN; fi
fi
read -rp "Project root [$PROJ_ROOT]: " x; PROJ_ROOT="${x:-$PROJ_ROOT}"
read -rp "Barcodes [all]: " BARCODES; BARCODES="${BARCODES:-all}"
echo "FL channels to align to brightfield (names, comma-separated)"
read -rp "  Channels [488,640]: " CHANNELS; CHANNELS="${CHANNELS:-488,640}"
echo "Transform: translation (rigid, default) | affine (full 3D)"
read -rp "  Transform [translation]: " TRANSFORM; TRANSFORM="${TRANSFORM:-translation}"
read -rp "Dry run (compute + report only, do NOT modify TIFFs)? [y/N] " DRY
DRY_ARG=(); [ "${DRY,,}" = "y" ] && DRY_ARG=(--dry-run)

# From WSL2, hand off FMS/bead-image work to the Windows/pyenv Python (set BFS_WIN_PYTHON).
WINPY_ARG=(); [ -n "${BFS_WIN_PYTHON:-}" ] && WINPY_ARG=(--python "$BFS_WIN_PYTHON")
"$PY" "$SRC/scripts/align_channels.py" "${WINPY_ARG[@]}" --project-root "$PROJ_ROOT" --barcodes "$BARCODES" "${ISSUES_ARG[@]}" \
    --align-channels "$CHANNELS" --transform "$TRANSFORM" --check-all-beads "${DRY_ARG[@]}" \
    || { echo "Alignment reported problems"; exit 1; }
echo "Done. See $PROJ_ROOT/alignment_report.csv + per-barcode configs/channel_alignment.json,"
echo "configs/alignment_images/ (before/after) and configs/alignment_radial_*.json."
