#!/usr/bin/env bash
# ============================================================================
#  5_process_and_train.sh  (Linux/macOS)
#  All-in-one: headless `bfs batch` over the chosen plates, then AUTO-kick-off
#  label-free fine-tuning (nuclei + cell). Always writes the training recipe and
#  the training report (metrics + seg-eval vs the FL segmentation ground truth).
# ============================================================================
set -uo pipefail

BFS="${BFS:-$HOME/BFS2_2.26.1_3.14/BFS}"
ZOO="${ZOO:-$BFS/models/labelfree}"
# BFS_STAGES, not STAGES: a bare STAGES is generic enough that an unrelated value
# already exported in the user's environment would silently change the pipeline.
STAGES="${BFS_STAGES:-preprocess,segment,features,track,plugins,postprocess}"
N_EPOCHS="${N_EPOCHS:-5}"
SCOPE="${SCOPE:-per-barcode}"
# Auto-detect GPUs: dual -> train nuclei+cell in PARALLEL (0,1); single -> SEQUENTIAL (0).
# `|| true`, not `|| echo 0`: grep -c already prints 0 on no match and then exits 1, so
# `echo 0` appends a SECOND line and NGPU becomes "0\n0" -- the -ge test below then dies
# with "integer expression expected" on every machine without an NVIDIA GPU.
NGPU="$(nvidia-smi -L 2>/dev/null | grep -c GPU || true)"
[ "$NGPU" -ge 2 ] && GPU_DEVICES="${GPU_DEVICES:-0,1}" || GPU_DEVICES="${GPU_DEVICES:-0}"

PROJ_ROOT="$BFS/project"
[ -f "$HOME/.bfs_labelfree_root" ] && PROJ_ROOT="$(cat "$HOME/.bfs_labelfree_root")"
TRAIN_OUT="$BFS/training"

PY="$BFS/.venv/bin/python"; [ -x "$PY" ] || PY="$(command -v python3 || true)"
export PATH="$BFS/.venv/bin:$PATH"
[ -n "$PY" ] && [ -x "$PY" ] || { echo "ERROR: no python found"; exit 1; }
[ -f "$ZOO/Nikon_40x_WI_case1/nuclei/epoch_590.ckpt" ] || { echo "ERROR: base checkpoints not found under $ZOO"; exit 1; }

read -rp "Project root [$PROJ_ROOT]: " x; PROJ_ROOT="${x:-$PROJ_ROOT}"
read -rp "Training output dir [$TRAIN_OUT]: " x; TRAIN_OUT="${x:-$TRAIN_OUT}"
echo "Which plates (barcodes)?  blank=all built plates"
read -rp "  Barcodes [all]: " BARCODES; BARCODES="${BARCODES:-all}"
echo "Which params to run with:  default (canonical) | no_batch_norm | batch_norm"
read -rp "  Params [no_batch_norm]: " PARAMS_VARIANT; PARAMS_VARIANT="${PARAMS_VARIANT:-no_batch_norm}"
echo "Target:  local (GPU here) | beaker (cloud processing only; uses beaker/ S3 filelist)"
read -rp "  Target [local]: " TARGET; TARGET="${TARGET:-local}"
read -rp "  Stacks per plate [all]: " STACKS
BEAKER_ARG=()
if [ "$TARGET" = "beaker" ]; then
  BEAKER_ARG=(--target beaker --beaker-cluster "${BEAKER_CLUSTER:-ai2/jupiter-cirrascale-2}" \
    --beaker-budget "${BEAKER_BUDGET:-ai2/bfs2}" --beaker-workspace "${BEAKER_WORKSPACE:-ai2/bfs2}" --beaker-submit)
fi
RUN_TYPE="$PARAMS_VARIANT"; [ "$RUN_TYPE" = "default" ] && RUN_TYPE="no_batch_norm"
RUNTYPE_ARG=(--run-type "$RUN_TYPE")
[ "$RUN_TYPE" = "batch_norm" ] && RUNTYPE_ARG=(--run-type batch_norm --scaffold-from-run no_batch_norm)
read -rp "  Test split (eval held-out fraction) [0.2]: " TEST_SPLIT; TEST_SPLIT="${TEST_SPLIT:-0.2}"

CP3_PY=""
[ -x "$BFS/.venv-cp3/bin/python" ] && CP3_PY="$BFS/.venv-cp3/bin/python"
[ -z "$CP3_PY" ] && [ -x "$HOME/miniforge3/envs/bfs2-cp3/bin/python" ] && CP3_PY="$HOME/miniforge3/envs/bfs2-cp3/bin/python"
CP3_ARG=(); [ -n "$CP3_PY" ] && { CP3_ARG=(--cp3-python "$CP3_PY"); echo "Using CP3 denoise python: $CP3_PY"; }
LIMIT_ARG=(); [ -n "$STACKS" ] && LIMIT_ARG=(--limit-stacks "$STACKS")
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

"$PY" -m bfs2.tools.process_and_train --project-root "$PROJ_ROOT" --barcodes "$BARCODES" \
    --variant linux --params-variant "$PARAMS_VARIANT" "${RUNTYPE_ARG[@]}" --stages "$STAGES" --gpu "${LIMIT_ARG[@]}" "${CP3_ARG[@]}" "${CLS_ARG[@]}" "${OPT_ARG[@]}" "${BEAKER_ARG[@]}" --train \
    --init-nuclei "$ZOO/Nikon_40x_WI_case1/nuclei/epoch_590.ckpt" \
    --init-cell   "$ZOO/Nikon_40x_WI_case1/cell/epoch_707.ckpt" \
    --compartments nuclei,cell --scope "$SCOPE" --n-epochs "$N_EPOCHS" --test-split "$TEST_SPLIT" \
    --training-output "$TRAIN_OUT" --gpu-devices "$GPU_DEVICES" || { echo "Process/train reported failures"; exit 1; }
echo "Done. Recipes + training report + seg-eval under $TRAIN_OUT/training/<model>_selection/model_selection.csv"
