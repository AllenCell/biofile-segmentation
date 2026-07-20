#!/usr/bin/env bash
# Re-run pipeline stage(s) for a specific subset of files (a dataset CSV) using THIS checkout,
# optionally forcing a real re-run by clearing the per-file checkpoints that would otherwise make
# the batch skip already-done work.
#
# Motivating case: regenerate the black-reference SensorQC for every position. Preprocess writes
# SensorQC keyed per position; if you only want to rebuild it after a code change, the batch would
# checkpoint-skip the files (`.checkpoints/<stage>/<stem>.done`) and nothing would regenerate. This
# script clears those markers (and, for preprocess, the BR outputs whose own skip_if_exists would
# short-circuit the QC write) so the stage actually runs again.
#
# Usage:
#   scripts/rerun_preprocess_scenes.sh <project_dir> <dataset_csv> [stages]
#     <project_dir>  BFS project root (contains configs/, preprocessed/, .checkpoints/)
#     <dataset_csv>  file list of ONLY the files to re-run (same format bfs batch consumes)
#     [stages]       comma-separated stages (default: preprocess)
#
#   Env:
#     FORCE=1           clear checkpoints + BR outputs first, so the stage(s) truly re-run
#     SKIP_RAW_CHECK=1  bypass the raw-reachability safety guard (only if the raw share IS
#                       mounted but this shell's path-existence test is unreliable, e.g. UNC)
#     GPU=--no-gpu      pass through to `bfs batch` (default: --gpu)
#
# Example (regenerate SensorQC for two positions):
#   FORCE=1 scripts/rerun_preprocess_scenes.sh /data/myproject /data/myproject/paths_csv/two.csv
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"   # this checkout (script lives in scripts/)

PROJECT="${1:?usage: rerun_preprocess_scenes.sh <project_dir> <dataset_csv> [stages]}"
DATASET_CSV="${2:?usage: rerun_preprocess_scenes.sh <project_dir> <dataset_csv> [stages]}"
STAGES="${3:-preprocess}"
CONFIG="$PROJECT/configs/processing_parameters.csv"
GPU="${GPU:---gpu}"

export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"   # so `python -m bfs2.cli` uses THIS tree
echo "[info] repo    : $REPO"
echo "[info] project : $PROJECT"
echo "[info] dataset : $DATASET_CSV"
echo "[info] stages  : $STAGES"

[ -f "$CONFIG" ]      || { echo "[error] config not found: $CONFIG" >&2; exit 1; }
[ -f "$DATASET_CSV" ] || { echo "[error] dataset CSV not found: $DATASET_CSV" >&2; exit 1; }

# Derive the per-file checkpoint stems + the first raw path straight from the dataset CSV,
# so this stays project-agnostic (the checkpoint stem is the raw file's basename sans extension).
STEMS=$(python - "$DATASET_CSV" <<'PY'
import csv, os, sys
rows = list(csv.DictReader(open(sys.argv[1])))
print(*sorted({os.path.splitext(os.path.basename(r["path"].replace("\\", "/")))[0] for r in rows}))
PY
)
# Every distinct raw source (one per line) — all must be reachable before a FORCE delete.
RAWS=$(python - "$DATASET_CSV" <<'PY'
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
for p in sorted({r["path"].replace("\\", "/") for r in rows}):
    print(p)
PY
)
echo "[info] $(echo "$STEMS" | wc -w) file stem(s) to (re)run"

if [ "${FORCE:-0}" = "1" ]; then
  # SAFETY: never delete outputs unless the raw data is reachable — otherwise the re-run cannot
  # rebuild them and you are left with nothing. Override with SKIP_RAW_CHECK=1 if the share is
  # mounted but the existence test is wrong for your shell (e.g. UNC paths).
  if [ "${SKIP_RAW_CHECK:-0}" != "1" ]; then
    UNREACHABLE=""
    while IFS= read -r raw; do
      [ -z "$raw" ] && continue
      [ -e "$raw" ] || UNREACHABLE+="  $raw"$'\n'
    done <<< "$RAWS"
    if [ -n "$UNREACHABLE" ]; then
      echo "[abort] FORCE=1 but these raw sources are not reachable from this shell:" >&2
      printf '%s' "$UNREACHABLE" >&2
      echo "        Refusing to delete outputs that can't be rebuilt. Mount the raw source(s), or set" >&2
      echo "        SKIP_RAW_CHECK=1 if they ARE mounted and this check is wrong for your shell." >&2
      exit 1
    fi
  fi
  IFS=',' read -ra STAGE_ARR <<< "$STAGES"
  for stem in $STEMS; do
    for st in "${STAGE_ARR[@]}"; do
      rm -f "$PROJECT/.checkpoints/$st/$stem.done"
    done
    # preprocess: the BR sub-step skips (and won't rewrite SensorQC) if its outputs already exist
    if [[ ",$STAGES," == *",preprocess,"* ]]; then
      rm -rf "$PROJECT/preprocessed/BROffsetCorrected_Crop/$stem"*/
      # SensorQC is a shared directory (aggregate BR_sensor_metrics.csv + per-position
      # artifacts). Clear only THIS stem's per-position files so scenes outside DATASET_CSV
      # keep their QC, and never delete the shared metrics CSV.
      QC_DIR="$PROJECT/preprocessed/BROffsetCorrected_Crop/SensorQC"
      [ -d "$QC_DIR" ] && find "$QC_DIR" -maxdepth 1 -name "*$stem*" ! -name "BR_sensor_metrics.csv" \
        -exec rm -rf {} + 2>/dev/null || true
    fi
  done
  echo "[force] cleared checkpoints + BR outputs for the listed files"
else
  echo "[note] FORCE not set — the batch checkpoint-SKIPS files already marked done, so outputs"
  echo "       will NOT regenerate. Re-run with FORCE=1 to clear checkpoints and rebuild."
fi

cd "$REPO"
python -m bfs2.cli batch "$CONFIG" "$DATASET_CSV" --stages "$STAGES" --output-dir "$PROJECT" "$GPU"

if [[ ",$STAGES," == *",preprocess,"* ]]; then
  echo "=== SensorQC after re-run ==="
  ls -1 "$PROJECT/preprocessed/BROffsetCorrected_Crop/SensorQC/"*BR_projection*.tif 2>/dev/null \
    || echo "(no projections — the stage likely checkpoint-skipped; use FORCE=1)"
fi
