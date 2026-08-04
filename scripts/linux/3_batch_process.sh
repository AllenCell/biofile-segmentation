#!/usr/bin/env bash
# ============================================================================
#  3_batch_process.sh  (Linux/macOS)
#  After tuning each plate's params in the GUI, run headless `bfs batch` over a
#  set of plates, each with its own tuned params + filelist.
# ============================================================================
set -uo pipefail

SRC="${SRC:-$HOME/BFS2_main_source_aicsfiles/BFS}"
BFS="${BFS:-$HOME/BFS2_2.26.1_3.14/BFS}"
# BFS_STAGES, not STAGES: a bare STAGES is generic enough that an unrelated value
# already exported in the user's environment would silently change the pipeline.
STAGES="${BFS_STAGES:-preprocess,segment,features,track,plugins,postprocess}"

PROJ_ROOT="$BFS/project"
[ -f "$HOME/.bfs_labelfree_root" ] && PROJ_ROOT="$(cat "$HOME/.bfs_labelfree_root")"

PY="$BFS/.venv/bin/python"; [ -x "$PY" ] || PY="$(command -v python3 || true)"
export PATH="$BFS/.venv/bin:$PATH"
[ -n "$PY" ] && [ -x "$PY" ] || { echo "ERROR: no python found"; exit 1; }
[ -f "$SRC/scripts/process_and_train.py" ] || { echo "ERROR: process_and_train.py not found under $SRC/scripts"; exit 1; }

read -rp "Project root [$PROJ_ROOT]: " x; PROJ_ROOT="${x:-$PROJ_ROOT}"
echo "Which plates (barcodes)?  blank=all built plates under $PROJ_ROOT"
read -rp "  Barcodes [all]: " BARCODES; BARCODES="${BARCODES:-all}"
echo "Which params to run with:  default (canonical) | no_batch_norm | batch_norm"
read -rp "  Params [no_batch_norm]: " PARAMS_VARIANT; PARAMS_VARIANT="${PARAMS_VARIANT:-no_batch_norm}"
echo "Target:  local (GPU here) | beaker (cloud; uses the beaker/ S3 filelist)"
read -rp "  Target [local]: " TARGET; TARGET="${TARGET:-local}"
read -rp "  Stacks per plate [all]: " LIMIT
BEAKER_ARG=()
if [ "$TARGET" = "beaker" ]; then
  BEAKER_ARG=(--target beaker --beaker-cluster "${BEAKER_CLUSTER:-ai2/jupiter-cirrascale-2}" \
    --beaker-budget "${BEAKER_BUDGET:-ai2/bfs2}" --beaker-workspace "${BEAKER_WORKSPACE:-ai2/bfs2}" --beaker-submit)
fi
# Nest outputs by run-type so no_batch_norm / batch_norm runs don't overwrite each other.
RUN_TYPE="$PARAMS_VARIANT"; [ "$RUN_TYPE" = "default" ] && RUN_TYPE="no_batch_norm"
RUNTYPE_ARG=(--run-type "$RUN_TYPE")
[ "$RUN_TYPE" = "batch_norm" ] && RUNTYPE_ARG=(--run-type batch_norm --scaffold-from-run no_batch_norm)

# Detect the CP3 (Cellpose 3) denoise env so denoise doesn't need conda on PATH.
CP3_PY=""
[ -x "$BFS/.venv-cp3/bin/python" ] && CP3_PY="$BFS/.venv-cp3/bin/python"
[ -z "$CP3_PY" ] && [ -x "$HOME/miniforge3/envs/bfs2-cp3/bin/python" ] && CP3_PY="$HOME/miniforge3/envs/bfs2-cp3/bin/python"
CP3_ARG=(); [ -n "$CP3_PY" ] && { CP3_ARG=(--cp3-python "$CP3_PY"); echo "Using CP3 denoise python: $CP3_PY"; }
LIMIT_ARG=(); [ -n "$LIMIT" ] && LIMIT_ARG=(--limit-stacks "$LIMIT")
echo "Optimize denoise contrast per-plate from float-stats (y) or use processing_parameters.csv as-is (N)?"
read -rp "  Optimize contrast [y]: " OPT_CONTRAST; OPT_CONTRAST="${OPT_CONTRAST:-y}"
OPT_ARG=(); [ "${OPT_CONTRAST,,}" = "y" ] && OPT_ARG=(--optimize-contrast)

echo "Stages (comma list). Valid: preprocess,segment,features,classify,track,plugins,postprocess"
echo "  classify needs a trained phenotype classifier; plugins run optional analysis plugins."
read -rp "  Stages [$STAGES]: " x; STAGES="${x:-$STAGES}"
# When classify is selected, point the run at a trained classifier (blank clears it -> train new).
# Match classify as an exact comma token, tolerant of spaces around commas.
CLS_ARG=()
STAGES_NS="$(printf '%s' "$STAGES" | tr '[:upper:]' '[:lower:]')"; STAGES_NS="${STAGES_NS// /}"
case ",${STAGES_NS}," in
  *,classify,*) read -rp "  Classifier model .pkl for classify (blank=train new) []: " CLASSIFIER_MODEL
    CLS_ARG=(--classifier-model "$CLASSIFIER_MODEL") ;;
esac

"$PY" "$SRC/scripts/process_and_train.py" --project-root "$PROJ_ROOT" --barcodes "$BARCODES" \
    --variant linux --params-variant "$PARAMS_VARIANT" "${RUNTYPE_ARG[@]}" --stages "$STAGES" --gpu "${LIMIT_ARG[@]}" "${CP3_ARG[@]}" "${CLS_ARG[@]}" "${OPT_ARG[@]}" "${BEAKER_ARG[@]}" \
    || { echo "Processing reported failures"; exit 1; }
echo "Done. Run 4_train_labelfree.sh next to fine-tune."
