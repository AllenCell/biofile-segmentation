#!/usr/bin/env bash
# ============================================================================
# Train label-free (nuclei + cell) on the 5 barcodes whose pass-A denoise
# COMPLETED before the 2026-07-12 crash, so you get a training run today
# without waiting on the ~85-min convergence.
#
# CAVEAT — these 5 use the CURRENT (pass-A) denoise, which has the converged
# per-plate raw_max but NOT the batch_norm out_min/out_max recast (pass B never
# ran). So each plate's FL target sits at its own pass-A contrast (~49-90% across
# plates), not a uniform ~80%. That's fine for PER-BARCODE models (each plate is
# self-consistent) — which is why SCOPE defaults to per-barcode. Do NOT pool
# these into one model; pool only after convergence (converge_resume.sh).
#
# Label-free training predicts fluorescence from brightfield and reads
# <project>/preprocessed/ (BF input, FL target) + <project>/configs/params.csv.
# It does NOT need segmentation, so preprocess-only barcodes are trainable.
# ============================================================================
set -uo pipefail

WINPY='/mnt/c/dev/BFS2_2.26.1_3.14/BFS/.venv/Scripts/python.exe'
SRC=/mnt/c/dev/BFS2_main_source_aicsfiles/BFS
ZOO=/mnt/c/dev/BFS2_2.26.1_3.14/BFS/models/labelfree
NBNL=/mnt/c/dev/BFS2_2.26.1_3.14/BFS/project/no_batch_norm
TRAIN_OUT=/mnt/c/dev/BFS2_2.26.1_3.14/BFS/training

# ---- knobs ----
N_EPOCHS=5                 # quick validation run; raise for a real train
SCOPE=per-barcode          # per-barcode | pooled | both  (keep per-barcode until converged)
GPU_DEVICES=0              # single GPU = safest after the 07-12 GPU crash. Set "0,1" to train
                           # nuclei+cell in parallel (faster, more load).
DRYRUN=0                   # 1 = print the planned train commands and run nothing
BCS=(3500008771 3500008806 3500008807 3500008811 3500008816)

INIT_NUCLEI="$ZOO/Nikon_40x_WI_case1/nuclei/epoch_590.ckpt"
INIT_CELL="$ZOO/Nikon_40x_WI_case1/cell/epoch_707.ckpt"

# ---- GATE: bfs2 must be the editable SOURCE install (training shells out to `bfs`). ----
BFS2_FILE=$(cd /mnt/c && "$WINPY" -c "import bfs2,sys; sys.stdout.write(bfs2.__file__)" 2>/dev/null)
case "$BFS2_FILE" in
  *BFS2_main_source_aicsfiles*bfs2*__init__.py) echo "bfs2 = editable source ($BFS2_FILE)";;
  *) echo "!! bfs2 resolves to '$BFS2_FILE' — NOT the source repo (stale pinned copy)."
     echo "!! Reinstall editable:  $WINPY -m pip install -e $(wslpath -w "$SRC") --no-deps"
     exit 1;;
esac

# ---- SOFT WARN: the box had a GPU-driver bugcheck on 2026-07-12. ----
TDRHEX=$(reg.exe query 'HKLM\SYSTEM\CurrentControlSet\Control\GraphicsDrivers' /v TdrDelay 2>/dev/null | grep -oiE '0x[0-9a-f]+' | head -1)
TDR=$(( ${TDRHEX:-0} ))
if [ "$TDR" -lt 60 ]; then
  echo "** WARNING: WDDM TdrDelay=${TDR}s and the driver bugchecked on 07-12. Training is sustained"
  echo "**   GPU load too. Prefer GPU_DEVICES=0 (single) and ideally reinstall the NVIDIA driver +"
  echo "**   set_tdr_delay.bat + reboot first. Proceeding in 5s (Ctrl-C to abort)..."
  for _ in 1 2 3 4 5; do printf '.'; done; echo   # visible pause without a blocking sleep dependency
fi

# ---- build --projects "bc=winpath,..." from barcodes that have configs + preprocessed ----
PROJECTS=""
for bc in "${BCS[@]}"; do
  d="$NBNL/$bc"
  if [ ! -f "$d/configs/processing_parameters.csv" ]; then echo "  skip $bc: no configs/params"; continue; fi
  if ! ls "$d/preprocessed/BROffsetCorrected_AttenuationCorrected_Denoised_Crop"/*/*.tif >/dev/null 2>&1; then
    echo "  skip $bc: no denoised tifs"; continue; fi
  PROJECTS="${PROJECTS:+$PROJECTS,}$bc=$(wslpath -w "$d")"
done
[ -n "$PROJECTS" ] || { echo "!! no trainable projects among: ${BCS[*]}"; exit 1; }

echo "Training nuclei+cell (scope=$SCOPE, epochs=$N_EPOCHS, gpus=$GPU_DEVICES) over:"
echo "  $PROJECTS"

DRY_ARG=()
[ "$DRYRUN" = "1" ] && DRY_ARG=(--dry-run)

"$WINPY" "$(wslpath -w "$SRC/scripts/labelfree_train.py")" \
  --projects "$PROJECTS" \
  --init-nuclei "$(wslpath -w "$INIT_NUCLEI")" \
  --init-cell   "$(wslpath -w "$INIT_CELL")" \
  --compartments "nuclei,cell" --scope "$SCOPE" \
  --n-epochs "$N_EPOCHS" --test-split 0.2 \
  --output-dir "$(wslpath -w "$TRAIN_OUT")" --gpu-devices "$GPU_DEVICES" "${DRY_ARG[@]}"
rc=$?

echo "########## result ##########"
if [ "$rc" -eq 0 ]; then
  echo "TRAIN_DONE — rankings under $TRAIN_OUT/training/<model>_selection/model_selection.csv"
else
  echo "TRAIN_FAILED (rc=$rc) — see output above"
fi
exit "$rc"
