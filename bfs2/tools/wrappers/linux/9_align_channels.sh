#!/usr/bin/env bash
# ============================================================================
#  9_align_channels.sh  (Linux/macOS)
#  Camera/channel alignment for label-free training. Per barcode: loads the bead
#  calibration image (from <barcode>.beads_source.json written by 2), splits the channels
#  into the REFERENCE CAMERA (never warped) and everything else, registers each remaining
#  channel onto the reference with an affine transform, saves it
#  (configs/channel_alignment.json + configs/channel_alignment.csv), writes bead QC once per
#  bead dataset (configs/bead_qc/), and applies it to the DENOISED TIFFs of every stack,
#  cropping all preprocessing outputs to the same dims.
#  Run AFTER 3/5 and BEFORE 4_train_labelfree.
# ============================================================================
set -uo pipefail

BFS="${BFS:-$HOME/BFS2_2.26.1_3.14/BFS}"

PROJ_ROOT="$BFS/project"
[ -f "$HOME/.bfs_labelfree_root" ] && PROJ_ROOT="$(cat "$HOME/.bfs_labelfree_root")"
[ -d "$PROJ_ROOT/batch_norm" ] && PROJ_ROOT="$PROJ_ROOT/batch_norm" || { [ -d "$PROJ_ROOT/no_batch_norm" ] && PROJ_ROOT="$PROJ_ROOT/no_batch_norm"; }

PY="$BFS/.venv/bin/python"; [ -x "$PY" ] || PY="$(command -v python3 || true)"
[ -n "$PY" ] && [ -x "$PY" ] || { echo "ERROR: no python found"; exit 1; }
# The normal (processed-projects) path runs the INSTALLED console. Issues mode does not, so the
# check that it exists lives in that branch rather than gating both.
BFSEXE="$BFS/.venv/bin/bfs"; [ -x "$BFSEXE" ] || BFSEXE="$(command -v bfs || true)"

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
echo "Channels to transform (names, comma-separated). 'auto' = every channel NOT on the reference"
echo "camera. Names come from image metadata, so any naming convention works."
read -rp "  Channels [auto]: " CHANNELS; CHANNELS="${CHANNELS:-auto}"
echo "Reference-camera channels - never warped (blank = auto-detect)"
read -rp "  Reference camera [auto]: " REFCAM
REFCAM_ARG=(); [ -n "$REFCAM" ] && REFCAM_ARG=(--ref-camera-channels "$REFCAM")
echo "Reference channel the fit registers against - a FLUORESCENCE channel on the reference camera"
read -rp "  Reference channel [auto]: " REFCH
REFCH_ARG=(); [ -n "$REFCH" ] && REFCH_ARG=(--ref-channel "$REFCH")
echo "Transform: affine (default, corrects rotation/scale/shear) | translation (rigid)"
read -rp "  Transform [affine]: " TRANSFORM; TRANSFORM="${TRANSFORM:-affine}"
echo "Bead QC (detection overlay, Z-binned zoom montages, before/after) is written once per bead"
echo "dataset and skipped afterwards."
read -rp "Skip QC entirely? [y/N] " NOQC
QC_ARG=(); [ "${NOQC,,}" = "y" ] && QC_ARG=(--no-qc)
read -rp "Dry run (compute + report only, do NOT modify TIFFs)? [y/N] " DRY
DRY_ARG=(); [ "${DRY,,}" = "y" ] && DRY_ARG=(--dry-run)

if [ -n "$ISSUES" ]; then
  # Issue-inspection mode: scores bead images straight from GitHub issues. Ships with the package
  # like everything else, so no source checkout is needed — it just needs FMS/GitHub access.
  # From WSL2, hand off FMS/bead-image work to the Windows/pyenv Python (set BFS_WIN_PYTHON).
  WINPY_ARG=(); [ -n "${BFS_WIN_PYTHON:-}" ] && WINPY_ARG=(--python "$BFS_WIN_PYTHON")
  "$PY" -m bfs2.tools.align_channels "${WINPY_ARG[@]}" "${ISSUES_ARG[@]}" \
      --align-channels "$CHANNELS" "${REFCAM_ARG[@]}" "${REFCH_ARG[@]}" --transform "$TRANSFORM" \
      --check-all-beads "${QC_ARG[@]}" \
      || { echo "Alignment reported problems"; exit 1; }
else
  # Normal path: the installed console. No source checkout required.
  [ -n "$BFSEXE" ] && [ -x "$BFSEXE" ] || { echo "ERROR: bfs console not found (is BFS2 installed?)"; exit 1; }
  "$BFSEXE" align --project-root "$PROJ_ROOT" --barcodes "$BARCODES" \
      --align-channels "$CHANNELS" "${REFCAM_ARG[@]}" "${REFCH_ARG[@]}" --transform "$TRANSFORM" \
      --check-all-beads "${QC_ARG[@]}" "${DRY_ARG[@]}" \
      || { echo "Alignment reported problems"; exit 1; }
fi
echo "Done. See $PROJ_ROOT/alignment_report.csv, and per barcode:"
echo "  configs/channel_alignment.json  (applied by the pipeline)"
echo "  configs/channel_alignment.csv   (readable record of the fitted equations)"
echo "  configs/bead_qc/                (detection overlay, zoom montages, before/after)"
