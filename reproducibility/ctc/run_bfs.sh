#!/usr/bin/env bash
# run_bfs.sh [--dry-run] [ctc|trif|all]  --  track the CTC benchmark with BFS, exactly as the paper did.
#
#   ctc   the 38 sequences of the paired table (published run: work/regress.sh <tree> combined_r6 0
#         exp/r5_model/lodo, i.e. original_scripts/bfs_ctc__work_regress.sh)
#   trif  held-out Fluo-N3DL-TRIF 01 and 02 (published run: final_trif_merged/run.sh, i.e.
#         original_scripts/bfs_trif__final_trif_merged_run.sh)
#   all   both (default)
#
# Every sequence is one fresh process of the harness on main, scripts/benchmark_ctc_tracking.py run,
# with the app's default processing_parameters.csv plus ONE override: track_link_model, the
# leave-one-dataset-out division model listed in datasets.csv (models/lodo/lodo_<dataset>.json, or
# 'default' = the shipped bfs2/tracking/models/tracking_scorer.json). TRIF gets no override at all.
# Detections (ST masks or GT TRA markers) and voxel sizes come from the harness's own tables; only
# TRIC (--scale 1 1 1) and TRIF (--scale 0.38 0.38 0.38) pass --scale, as in the published run.
#
# Environment (required: DATA_ROOT, OUT, BFS_TREE)
#   DATA_ROOT  CTC training data laid out as $DATA_ROOT/{training,dev,heldout}/<dataset>/ (datasets.csv
#              column split_folder says which dataset goes where)
#   TRIC_ROOT  folder holding Fluo-N3DL-TRIC        (default $DATA_ROOT/heldout)
#   TRIF_ROOT  folder holding Fluo-N3DL-TRIF        (default $DATA_ROOT/dev)
#   OUT        results root; CTC -> $OUT/bfs_ctc, TRIF -> $OUT/bfs_trif (override with OUT_CTC / OUT_TRIF)
#   BFS_TREE   a BFS checkout (the commit you want to measure); the harness runs from it
#   PY         python of the bfs2 environment (default: python)
#   MODEL_DIR  LODO models (default: models/lodo next to this script)
#   PAR        sequences tracked concurrently for 'ctc' (default 2, as published). TRIF always runs
#              one sequence at a time (about 16 GB RAM each).
#   TIMEOUT / TRIF_TIMEOUT  per-sequence limits in s (default 10800 / 14400, as published; on CPU use
#              21600 / 43200)
#   CUDA_VISIBLE_DEVICES  passed through. BFS's CPU path writes byte-identical results to its GPU path
#              (checked on all 38 sequences), so '' (CPU) reproduces the GPU-made published numbers.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
DRY=0
if [ "${1:-}" = "--dry-run" ]; then DRY=1; shift; fi
STAGE=${1:-all}
case $STAGE in ctc | trif | all) ;; *) echo "usage: $0 [--dry-run] [ctc|trif|all]" >&2; exit 2 ;; esac

: "${DATA_ROOT:?set DATA_ROOT to the folder holding training/ dev/ heldout/}"
: "${BFS_TREE:?set BFS_TREE to a BFS checkout}"
if [ -z "${OUT_CTC:-}" ] || [ -z "${OUT_TRIF:-}" ]; then : "${OUT:?set OUT (or both OUT_CTC and OUT_TRIF)}"; fi
TRIC_ROOT=${TRIC_ROOT:-$DATA_ROOT/heldout}
TRIF_ROOT=${TRIF_ROOT:-$DATA_ROOT/dev}
OUT_CTC=${OUT_CTC:-$OUT/bfs_ctc}
OUT_TRIF=${OUT_TRIF:-$OUT/bfs_trif}
PY=${PY:-python}
MODEL_DIR=${MODEL_DIR:-$HERE/models/lodo}
PAR=${PAR:-2}
TIMEOUT=${TIMEOUT:-10800}
TRIF_TIMEOUT=${TRIF_TIMEOUT:-14400}

root_of() { # <dataset> <split_folder>
  case $1 in
    Fluo-N3DL-TRIC) echo "$TRIC_ROOT" ;;
    Fluo-N3DL-TRIF) echo "$TRIF_ROOT" ;;
    *) echo "$DATA_ROOT/$2" ;;
  esac
}

# One line per sequence: dataset seq split_folder scale_arg model_file model_sha256 (datasets.csv order).
rows() { awk -F, 'NR > 1 { print $1 "|" $2 "|" $4 "|" $10 "|" $11 "|" $12 }' "$HERE/datasets.csv"; }

ctc_commands() {
  while IFS='|' read -r ds seq folder scale_arg model sha; do
    [ "$ds" = Fluo-N3DL-TRIF ] && continue
    root=$(root_of "$ds" "$folder")
    if [ "$model" = default ]; then link=default; else link=$MODEL_DIR/$model; fi
    extra=""
    [ -n "$scale_arg" ] && extra=" --scale $scale_arg"
    echo "timeout $TIMEOUT $PY scripts/benchmark_ctc_tracking.py run --ctc-root $root --out $OUT_CTC --methods bfs" \
      "--datasets $ds --sequences $seq$extra --bfs-param track_link_model=$link > $OUT_CTC.$ds.$seq.log 2>&1" \
      "|| echo \"FAIL $ds $seq\""
  done < <(rows)
}

# Every CTC link model must match its datasets.csv sha256 before any job starts. 'default' is the
# model shipped in $BFS_TREE.
verify_models() {
  local bad=0 file
  while IFS='|' read -r ds seq folder scale_arg model sha; do
    [ "$ds" = Fluo-N3DL-TRIF ] && continue
    if [ "$model" = default ]; then file=$BFS_TREE/bfs2/tracking/models/tracking_scorer.json; else file=$MODEL_DIR/$model; fi
    echo "$sha  $file" | sha256sum -c --quiet - >&2 || { echo "model $file ($ds $seq) does not match datasets.csv" >&2; bad=1; }
  done < <(rows)
  return $bad
}

trif_commands() {
  while IFS='|' read -r ds seq folder scale_arg model sha; do
    [ "$ds" = Fluo-N3DL-TRIF ] || continue
    echo "timeout $TRIF_TIMEOUT $PY scripts/benchmark_ctc_tracking.py run --ctc-root $TRIF_ROOT --out $OUT_TRIF" \
      "--methods bfs --datasets $ds --sequences $seq --scale $scale_arg > $OUT_TRIF.$ds.$seq.log 2>&1" \
      "|| echo \"FAIL $ds $seq\""
  done < <(rows)
}

if [ $DRY = 1 ]; then
  echo "# cd $BFS_TREE"
  [ "$STAGE" != trif ] && ctc_commands
  [ "$STAGE" != ctc ] && trif_commands
  exit 0
fi

cd "$BFS_TREE"
# The bfs2 env may hold an editable install of a DIFFERENT checkout: refuse to measure it.
"$PY" -c "import bfs2, sys; f = bfs2.__file__; print('bfs2 from', f); sys.exit(0 if f.startswith('$BFS_TREE') else 1)" \
  || { echo "bfs2 does not import from $BFS_TREE; run from that tree's environment" >&2; exit 1; }
git -C "$BFS_TREE" log --oneline -1 2>/dev/null | cat || true
if [ "$STAGE" != trif ]; then
  verify_models || { echo "refusing to run: link models do not match datasets.csv" >&2; exit 1; }
  mkdir -p "$OUT_CTC"
  ctc_commands | xargs -P "$PAR" -d '\n' -I{} bash -c '{}'
  echo "CTC_RUNS_DONE $(date)"
fi
if [ "$STAGE" != ctc ]; then
  mkdir -p "$OUT_TRIF"
  trif_commands | xargs -P 1 -d '\n' -I{} bash -c '{}'
  echo "TRIF_RUNS_DONE $(date)"
fi
