#!/usr/bin/env bash
# Label-free DATA-SCALING sweep (learning curve): how many training z-stacks until held-out
# accuracy plateaus. Trains identical models on N = 1,2,4,8,... stacks, K replicate subsets each,
# ALL evaluated on ONE fixed held-out set, then fits the curve.
#
# Fixed-eval invariant: each run is passed --include-stems = {fixed holdout} + {N training stacks},
# so the trainer only ever SEES those stacks; --holdout-stems = {fixed holdout} makes exactly the
# holdout the test set. Excluded stacks are in NEITHER train nor eval, so the evaluated set is
# byte-identical for every N and replicate (a learning curve is meaningless otherwise).
#
# Fill LOSS + oversample with the WINNING config from the loss sweep (#542) and the
# mitotic-oversampling scan before running. Until then this documents the exact procedure.
set -euo pipefail
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate bfs2
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ========= EDIT THESE =========
PROJECTS="/ABS/p1,/ABS/p2,/ABS/p3,/ABS/p4"     # pooled project dirs (all stacks)
BASE_CKPT="/ABS/models/labelfree/Nikon_40x_WI_case1/nuclei/epoch_590.ckpt"
OUT="/ABS/lf_data_scaling"
FL="BROffsetCorrected_AttenuationCorrected_Denoised_Crop"
# FIXED held-out set: full stems (or unambiguous scene prefixes) never used for training. Pick a
# spread across plates/contrast so the eval is representative and stable. ~4 stacks is reasonable.
HOLDOUT="003_3500008807,004_3500008811,3500008816_20260624_B2_4,003_3500008817"
WIN_LOSS="l1"                # winning loss, e.g. l1grad_boundary
WIN_OVERSAMPLE="0.0"         # winning per-stack mitotic target, e.g. 0.3  (0.0 = off)
PREDICTIONS=""               # classification/predictions.csv (REQUIRED when WIN_OVERSAMPLE > 0)
N_LIST=(1 2 4 8 15)          # training-stack counts (each must be <= pool size after holdout)
REPLICATES=3                 # random training subsets per N (captures stack-to-stack variance)
EPOCHS=30                    # train each point to CONVERGENCE so the curve is data-limited
# ==============================

mkdir -p "$OUT"
PREDS_ARG=(); [ -n "$PREDICTIONS" ] && PREDS_ARG=(--predictions-csv "$PREDICTIONS")
OVER_ARG=()
if [ "$(python3 -c "print(float('$WIN_OVERSAMPLE') > 0)")" = "True" ]; then
  [ -z "$PREDICTIONS" ] && { echo "ERROR: WIN_OVERSAMPLE=$WIN_OVERSAMPLE needs PREDICTIONS set." >&2; exit 2; }
  OVER_ARG=(--oversample-fraction "$WIN_OVERSAMPLE")
fi

# Enumerate the pool once and VALIDATE config up front: every holdout token must match >=1 scene,
# and every requested N must be <= the trainable pool (pool = scenes not held out). Prints the
# pool size; exits non-zero on any problem so a typo fails fast instead of silently mis-training.
POOL_SIZE=$(python3 - "$PROJECTS" "$FL" "$HOLDOUT" "${N_LIST[*]}" <<'PY'
import sys
from pathlib import Path
projects, fl, holdout, nlist = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
held = [h for h in holdout.split(",") if h]
stems = []
for proj in projects.split(","):
    root = Path(proj) / "preprocessed" / fl
    if root.is_dir():
        stems += [s.name for s in sorted(root.iterdir()) if s.is_dir()]
if len(stems) != len(set(stems)):
    sys.exit("ERROR: duplicate scene names across projects; stems must be unique for a clean split.")
unmatched = [h for h in held if not any(h in s for s in stems)]
if unmatched:
    sys.exit(f"ERROR: holdout token(s) match no scene: {unmatched}")
pool = [s for s in stems if not any(h in s for h in held)]
ns = [int(x) for x in nlist.split()]
if max(ns) > len(pool):
    sys.exit(f"ERROR: max N={max(ns)} exceeds trainable pool={len(pool)} (after holdout).")
print(len(pool))
PY
)
echo "=== data-scaling: loss=$WIN_LOSS oversample=$WIN_OVERSAMPLE epochs=$EPOCHS pool=$POOL_SIZE $(date) ==="

# select_include <N> <replicate> -> comma list = fixed HOLDOUT + N training stems (seeded per run).
select_include () {
  python3 - "$PROJECTS" "$FL" "$HOLDOUT" "$1" "$2" <<'PY'
import sys, random
from pathlib import Path
projects, fl, holdout, n, rep = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
held = [h for h in holdout.split(",") if h]
stems = []
for proj in projects.split(","):
    root = Path(proj) / "preprocessed" / fl
    if root.is_dir():
        stems += [s.name for s in sorted(root.iterdir()) if s.is_dir()]
pool = [s for s in stems if not any(h in s for h in held)]
random.Random(1000 * n + rep).shuffle(pool)
print(",".join(held + pool[:n]))
PY
}

fail=0
gpu=0
pids=()
for n in "${N_LIST[@]}"; do
  for rep in $(seq 0 $((REPLICATES - 1))); do
    name="N${n}_r${rep}"
    inc="$(select_include "$n" "$rep")"
    echo ">> $name (gpu $gpu) train_stacks=$n"
    CUDA_VISIBLE_DEVICES="$gpu" bfs train_labelfree \
      --project-dirs "$PROJECTS" --compartment nuclei --init "$BASE_CKPT" \
      --fl-source "$FL" --model-name "$name" --output-dir "$OUT" \
      --n-epochs "$EPOCHS" --batch-size 8 --early-stop-patience 0 --seed 0 \
      --loss "$WIN_LOSS" "${OVER_ARG[@]}" "${PREDS_ARG[@]}" \
      --include-stems "$inc" --holdout-stems "$HOLDOUT" \
      --seg-eval True --seg-eval-out-max-percentile 99.5 --gpu True --gpu-device 0 \
      >"$OUT/$name.log" 2>&1 &
    pids+=("$!:$name")
    gpu=$((1 - gpu))
    # Two arms per wave (one per GPU); drain the wave and surface any failure.
    if [ "$gpu" -eq 0 ]; then
      for entry in "${pids[@]}"; do
        p="${entry%%:*}"; nm="${entry#*:}"
        if ! wait "$p"; then echo "ERROR: $nm failed (see $OUT/$nm.log)" >&2; fail=1; fi
      done
      pids=()
    fi
  done
done
for entry in "${pids[@]}"; do
  p="${entry%%:*}"; nm="${entry#*:}"
  if ! wait "$p"; then echo "ERROR: $nm failed (see $OUT/$nm.log)" >&2; fail=1; fi
done
[ "$fail" -ne 0 ] && { echo "One or more training runs failed; not fitting a partial curve." >&2; exit 1; }

echo "=== fitting learning curve(s) $(date) ==="
python3 "$HERE/fit_learning_curve.py" "$OUT" 0.95 | tee "$OUT/learning_curve_summary.txt"
