#!/usr/bin/env bash
# ============================================================================
#  4_train_labelfree.sh  (Linux/macOS)
#  Headless label-free training (nuclei + cell) over the PROCESSED plates.
#  Only projects with configs/processing_parameters.csv are trained.
# ============================================================================
set -uo pipefail

SRC="${SRC:-$HOME/BFS2_main_source_aicsfiles/BFS}"
BFS="${BFS:-$HOME/BFS2_2.26.1_3.14/BFS}"
ZOO="${ZOO:-$BFS/models/labelfree}"
N_EPOCHS="${N_EPOCHS:-5}"
TEST_SPLIT="${TEST_SPLIT:-0.2}"
SCOPE="${SCOPE:-per-barcode}"
# Auto-detect GPUs: dual -> train nuclei+cell in PARALLEL (0,1); single -> SEQUENTIAL (0).
NGPU="$(nvidia-smi -L 2>/dev/null | grep -c GPU || echo 0)"
[ "$NGPU" -ge 2 ] && GPU_DEVICES="${GPU_DEVICES:-0,1}" || GPU_DEVICES="${GPU_DEVICES:-0}"

PROJ_ROOT="$BFS/project"
[ -f "$HOME/.bfs_labelfree_root" ] && PROJ_ROOT="$(cat "$HOME/.bfs_labelfree_root")"
# Train on the batch_norm run if present (normalized data), else no_batch_norm.
[ -d "$PROJ_ROOT/batch_norm" ] && PROJ_ROOT="$PROJ_ROOT/batch_norm" || { [ -d "$PROJ_ROOT/no_batch_norm" ] && PROJ_ROOT="$PROJ_ROOT/no_batch_norm"; }
OUTPUT_DIR="$BFS/training"

PY="$BFS/.venv/bin/python"; [ -x "$PY" ] || PY="$(command -v python3 || true)"
export PATH="$BFS/.venv/bin:$PATH"
[ -n "$PY" ] && [ -x "$PY" ] || { echo "ERROR: no python found"; exit 1; }
[ -f "$SRC/scripts/labelfree_train.py" ] || { echo "ERROR: labelfree_train.py not found under $SRC/scripts"; exit 1; }
[ -f "$ZOO/Nikon_40x_WI_case1/nuclei/epoch_590.ckpt" ] || { echo "ERROR: base checkpoints not found under $ZOO"; exit 1; }

read -rp "Project root [$PROJ_ROOT]: " x; PROJ_ROOT="${x:-$PROJ_ROOT}"
read -rp "Training output dir [$OUTPUT_DIR]: " x; OUTPUT_DIR="${x:-$OUTPUT_DIR}"
echo "Which params to train on:  default (canonical) | no_batch_norm | batch_norm"
read -rp "  Params [default]: " PARAMS_VARIANT; PARAMS_VARIANT="${PARAMS_VARIANT:-default}"

# Build --projects "bc=dir,..." from every processed project (has configs/ params).
# Activate the chosen params variant onto the canonical CSV so training reads it.
PROJECTS=""
for d in "$PROJ_ROOT"/*/; do
  [ -f "$d/configs/processing_parameters.csv" ] || continue
  if [ "$PARAMS_VARIANT" != "default" ] && [ -f "$d/configs/processing_parameters_${PARAMS_VARIANT}.csv" ]; then
    cp -f "$d/configs/processing_parameters_${PARAMS_VARIANT}.csv" "$d/configs/processing_parameters.csv"
  fi
  bc="$(basename "$d")"; PROJECTS="${PROJECTS:+$PROJECTS,}$bc=${d%/}"
done
[ -n "$PROJECTS" ] || { echo "No processed projects under $PROJ_ROOT (run 3_batch_process.sh first)"; exit 1; }
echo "Training over: $PROJECTS"

"$PY" "$SRC/scripts/labelfree_train.py" --projects "$PROJECTS" \
    --init-nuclei "$ZOO/Nikon_40x_WI_case1/nuclei/epoch_590.ckpt" \
    --init-cell   "$ZOO/Nikon_40x_WI_case1/cell/epoch_707.ckpt" \
    --compartments nuclei,cell --scope "$SCOPE" --n-epochs "$N_EPOCHS" --test-split "$TEST_SPLIT" \
    --output-dir "$OUTPUT_DIR" --gpu-devices "$GPU_DEVICES" || { echo "Training failed"; exit 1; }
echo "Done. Rankings + recipes under $OUTPUT_DIR/training/<model>_selection/model_selection.csv"
