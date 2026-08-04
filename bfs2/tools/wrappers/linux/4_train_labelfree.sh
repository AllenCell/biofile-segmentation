#!/usr/bin/env bash
# ============================================================================
#  4_train_labelfree.sh  (Linux/macOS)
#  Headless label-free training (nuclei + cell) over the PROCESSED plates.
#  Only projects with configs/processing_parameters.csv are trained.
# ============================================================================
set -uo pipefail

BFS="${BFS:-$HOME/BFS2_2.26.1_3.14/BFS}"
ZOO="${ZOO:-$BFS/models/labelfree}"
N_EPOCHS="${N_EPOCHS:-5}"
TEST_SPLIT="${TEST_SPLIT:-0.2}"
SCOPE="${SCOPE:-per-barcode}"
# Auto-detect GPUs: dual -> train nuclei+cell in PARALLEL (0,1); single -> SEQUENTIAL (0).
# `|| true`, not `|| echo 0`: grep -c already prints 0 on no match and then exits 1, so
# `echo 0` appends a SECOND line and NGPU becomes "0\n0" -- the -ge test below then dies
# with "integer expression expected" on every machine without an NVIDIA GPU.
NGPU="$(nvidia-smi -L 2>/dev/null | grep -c GPU || true)"
[ "$NGPU" -ge 2 ] && GPU_DEVICES="${GPU_DEVICES:-0,1}" || GPU_DEVICES="${GPU_DEVICES:-0}"

PROJ_ROOT="$BFS/project"
[ -f "$HOME/.bfs_labelfree_root" ] && PROJ_ROOT="$(cat "$HOME/.bfs_labelfree_root")"
# Train on the batch_norm run if present (normalized data), else no_batch_norm.
[ -d "$PROJ_ROOT/batch_norm" ] && PROJ_ROOT="$PROJ_ROOT/batch_norm" || { [ -d "$PROJ_ROOT/no_batch_norm" ] && PROJ_ROOT="$PROJ_ROOT/no_batch_norm"; }
OUTPUT_DIR="$BFS/training"

PY="$BFS/.venv/bin/python"; [ -x "$PY" ] || PY="$(command -v python3 || true)"
export PATH="$BFS/.venv/bin:$PATH"
[ -n "$PY" ] && [ -x "$PY" ] || { echo "ERROR: no python found"; exit 1; }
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
    # This overwrites the canonical CSV; back it up first so a wrong variant choice is
    # recoverable (nothing else restores it). Both copies are checked: this script runs
    # `set -uo pipefail` WITHOUT -e, so an unchecked failure would not stop the loop and
    # the next plate would be processed having already clobbered this one.
    #
    # Each copy goes to a temp file in the SAME directory, is verified, and is then moved
    # into place — `cp` truncates its destination before writing, so a failure part-way
    # leaves a partial file. A partial backup is worse than no backup: the `-f` guard
    # below would accept it on the next run and let the real canonical be overwritten.
    # mktemp in the same directory keeps the `mv` a rename, hence atomic.
    cfg="$d/configs"
    if [ ! -f "$cfg/processing_parameters.canonical_backup.csv" ]; then
      tmp="$(mktemp "$cfg/.canonical_backup.XXXXXX")" ||
        { echo "ERROR: could not create a temp file in $cfg"; exit 1; }
      chmod 644 "$tmp"   # mktemp is 600; the params CSVs are world-readable
      if ! cp -f "$cfg/processing_parameters.csv" "$tmp" ||
         ! cmp -s "$cfg/processing_parameters.csv" "$tmp" ||
         ! mv -f "$tmp" "$cfg/processing_parameters.canonical_backup.csv"; then
        rm -f "$tmp"
        echo "ERROR: could not back up $cfg/processing_parameters.csv"
        echo "       Refusing to overwrite it with the $PARAMS_VARIANT variant."
        exit 1
      fi
    fi
    tmp="$(mktemp "$cfg/.processing_parameters.XXXXXX")" ||
      { echo "ERROR: could not create a temp file in $cfg"; exit 1; }
    chmod 644 "$tmp"
    if ! cp -f "$cfg/processing_parameters_${PARAMS_VARIANT}.csv" "$tmp" ||
       ! cmp -s "$cfg/processing_parameters_${PARAMS_VARIANT}.csv" "$tmp" ||
       ! mv -f "$tmp" "$cfg/processing_parameters.csv"; then
      rm -f "$tmp"
      echo "ERROR: could not activate the $PARAMS_VARIANT variant in $cfg/"
      echo "       The canonical CSV is preserved at processing_parameters.canonical_backup.csv"
      exit 1
    fi
  elif [ "$PARAMS_VARIANT" = "default" ] && [ -f "$d/configs/processing_parameters.canonical_backup.csv" ]; then
    # "default" means the CANONICAL params, but a previous variant run replaced
    # processing_parameters.csv in place. Without restoring the backup, a "default" run
    # silently trains on whichever variant ran last while the console reports "default".
    # Same atomic temp-then-rename as above, and for the same reason.
    cfg="$d/configs"
    tmp="$(mktemp "$cfg/.processing_parameters.XXXXXX")" ||
      { echo "ERROR: could not create a temp file in $cfg"; exit 1; }
    chmod 644 "$tmp"
    if ! cp -f "$cfg/processing_parameters.canonical_backup.csv" "$tmp" ||
       ! cmp -s "$cfg/processing_parameters.canonical_backup.csv" "$tmp" ||
       ! mv -f "$tmp" "$cfg/processing_parameters.csv"; then
      rm -f "$tmp"
      echo "ERROR: could not restore the canonical params in $cfg/"
      echo "       Refusing to train on a stale variant labelled default."
      exit 1
    fi
  fi
  bc="$(basename "$d")"; PROJECTS="${PROJECTS:+$PROJECTS,}$bc=${d%/}"
done
[ -n "$PROJECTS" ] || { echo "No processed projects under $PROJ_ROOT (run 3_batch_process.sh first)"; exit 1; }
echo "Training over: $PROJECTS"

"$PY" -m bfs2.tools.labelfree_train --projects "$PROJECTS" \
    --init-nuclei "$ZOO/Nikon_40x_WI_case1/nuclei/epoch_590.ckpt" \
    --init-cell   "$ZOO/Nikon_40x_WI_case1/cell/epoch_707.ckpt" \
    --compartments nuclei,cell --scope "$SCOPE" --n-epochs "$N_EPOCHS" --test-split "$TEST_SPLIT" \
    --output-dir "$OUTPUT_DIR" --gpu-devices "$GPU_DEVICES" || { echo "Training failed"; exit 1; }
echo "Done. Rankings + recipes under $OUTPUT_DIR/training/<model>_selection/model_selection.csv"
