#!/usr/bin/env bash
# Label-free loss sweep: 3 loss arms + raw-vs-preprocessed, fine-tuning a nuclei base
# model on one 5-stack plate across 2 GPUs (one arm per GPU). Runs every --seg-eval so
# the winner is ranked by held-out AP@0.5. Requires this branch (l1grad_boundary +
# --tversky-gate exist here) and the plate's gold nuclei masks (boundary + mask-gate arms).
set -euo pipefail
# Load Conda's shell hook so `conda activate` works in this non-interactive script.
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate bfs2

# ========= EDIT THESE THREE (absolute paths) =========
PROJECT="/ABS/PATH/TO/single_plate_project"   # has configs/processing_parameters.csv + preprocessed/
BASE_CKPT="/ABS/PATH/TO/models/labelfree/Nikon_40x_WI_case1/nuclei/epoch_590.ckpt"
OUT="/ABS/PATH/TO/lf_loss_experiment"
# =====================================================
EPOCHS=20 ; BATCH=8 ; PCTL=99.5
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$OUT"

COMMON=(--project-dirs "$PROJECT" --compartment nuclei --init "$BASE_CKPT"
        --n-epochs "$EPOCHS" --batch-size "$BATCH" --early-stop-patience 5
        --seg-eval True --seg-eval-out-max-percentile "$PCTL" --output-dir "$OUT")

# arm id -> loss-specific flags
# Gold-dependent arms fail up front if a stack lacks gold masks (no silent intensity fallback).
declare -A FLAGS=(
  [l1]="--loss l1"
  [l1grad_boundary]="--loss l1grad_boundary --require-gold-masks True"
  [l1gb_dice_mask]="--loss l1grad_boundary --dice-weight 0.3 --tversky-gate mask --require-gold-masks True"
)

run () {  # model_name gpu fl_source flags...
  local name=$1 gpu=$2 fl=$3; shift 3
  echo ">> $name  (GPU $gpu, fl=$fl)  $*"
  CUDA_VISIBLE_DEVICES="$gpu" bfs train_labelfree "${COMMON[@]}" \
      --fl-source "$fl" --gpu-device 0 --model-name "$name" $* \
      > "$OUT/$name.log" 2>&1
}

# ---------- Phase 1: 3 losses on the PREPROCESSED target, one arm per GPU ----------
run p1_l1              0 preprocessed ${FLAGS[l1]}              &
run p1_l1grad_boundary 1 preprocessed ${FLAGS[l1grad_boundary]} &
wait
run p1_l1gb_dice_mask  0 preprocessed ${FLAGS[l1gb_dice_mask]} &
wait
python3 "$HERE/collate_ap.py" "$OUT" "phase1 (best loss on preprocessed)" \
  l1=p1_l1 l1grad_boundary=p1_l1grad_boundary l1gb_dice_mask=p1_l1gb_dice_mask

# ---------- Phase 2: the SAME 3 losses on the RAW target ----------
# ALL gold (training boundary/footprint masks AND eval gold + intensity ref) is sourced from the
# fully-denoised segmentation (--gold-fl-source preprocessed), so within each loss the ONLY
# difference vs its Phase-1 twin is the regression target (raw vs preprocessed).
run p2_raw_l1              0 raw ${FLAGS[l1]}              --gold-fl-source preprocessed &
run p2_raw_l1grad_boundary 1 raw ${FLAGS[l1grad_boundary]} --gold-fl-source preprocessed &
wait
run p2_raw_l1gb_dice_mask  0 raw ${FLAGS[l1gb_dice_mask]} --gold-fl-source preprocessed &
wait

# ---------- Collate the full 3x2 matrix (preprocessing gain, per loss) ----------
python3 "$HERE/collate_ap.py" "$OUT" "raw vs preprocessed (all 6 arms)" \
  l1_pre=p1_l1                 l1_raw=p2_raw_l1 \
  l1gb_pre=p1_l1grad_boundary  l1gb_raw=p2_raw_l1grad_boundary \
  l1gbdice_pre=p1_l1gb_dice_mask l1gbdice_raw=p2_raw_l1gb_dice_mask
echo "Preprocessing gain per loss = AP(*_pre) - AP(*_raw); a model-independent gain means all"
echo "three preprocessed arms beat their raw twins (deep-z stabilization)."
