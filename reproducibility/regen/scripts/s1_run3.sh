# Figure S1, run 3, inside the Beaker job (beaker_run.py plan --script): move run 1's label-free C2/C3 aside to
# LabelFree_Crop_run1/, as republish_v5/s1/bin/run_s1.sh preprocess_run3 and ../regen_main/beaker/s1/commands.sh do,
# then run the plan's stages with run 3's CSV (--batch-arg=--force). Env set by the job: PROJ CSV FILELIST STAGES
# BATCH_ARGS (and DATA JOB OUT).
set -euo pipefail
SC=3500008832_20260623_F7_10_S0
src="$PROJ/preprocessed/LabelFree_Crop/$SC"
keep="$PROJ/preprocessed/LabelFree_Crop_run1/$SC"
mkdir -p "$keep"
find "$src" -maxdepth 1 \( -name '*_C2_T0*.tif' -o -name '*_C3_T0*.tif' \) -exec mv -t "$keep" {} +
echo "run-1 label-free C2/C3 in LabelFree_Crop_run1: $(ls "$keep" | wc -l) files;" \
  "C2/C3 left in LabelFree_Crop: $(ls "$src" | grep -cE '_C[23]_T0' || true)"
for s in $STAGES; do
  # shellcheck disable=SC2086  # BATCH_ARGS is a list of flags
  bfs batch "$CSV" "$FILELIST" --stages "$s" --output-dir "$PROJ" $BATCH_ARGS
done
