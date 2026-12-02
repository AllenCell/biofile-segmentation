#!/usr/bin/env bash
# run_hoct.sh [--dry-run] [ctc|trif|all]  --  track the CTC benchmark with HOCT, exactly as the paper did.
#
# The published HOCT results came from four launches (copies in original_scripts/):
#   3D training sets  tools/final_pass.sh         -> final/hoct
#   2D dev sets       dev2d/chain.sh              -> dev2d/hoct
#   held-out + TRIC   tools/hoct_final_heldout.sh -> final_heldout/hoct_clean
#   TRIF              final_trif/run_hoct.sh      -> final_trif/hoct_run
# All four ran the same harness command per sequence, which this script issues in one form:
#   benchmark_ctc_tracking.py run --methods hoct --datasets D --sequences S [--scale ...] --hoct-cmd "<HOCT>"
# and the harness turned it into the HOCT CLI call
#   <HOCT> track <images> <detections> -o <res> -f ctc --overwrite -d cuda --scale 1.0 --scale z|y --scale y|x ...
# HOCT itself is the unmodified PyPI hoct 0.2.0 CLI, default solver config, model general_v1. The
# wrapper common/hoct_cuda_first.py only creates the CUDA context before importing hoct (a WSL2
# driver workaround) and prints PyTorch's peak GPU memory. --dry-run also prints the HOCT CLI call
# the harness will make ('# hoct: ...'), for comparison with the 'Running:' lines of the original logs.
#
# Environment (required: DATA_ROOT, OUT, BFS_TREE, HOCT_PY)
#   DATA_ROOT, TRIC_ROOT, TRIF_ROOT, BFS_TREE, PY  as in run_bfs.sh (the harness runs in the bfs2 env)
#   OUT        results root; CTC -> $OUT/hoct_ctc, TRIF -> $OUT/hoct_trif (override with OUT_CTC / OUT_TRIF)
#   HOCT_PY    python of the HOCT environment (pip install "hoct[bioio]==0.2.0"; see README)
#   HOCT_WRAPPER  default: ../common/hoct_cuda_first.py
#   HOCT_DEVICE   cuda (published) or cpu
#   TIMEOUT / TRIF_TIMEOUT  per-sequence limits in s (default 10800 / 14400, as published)
# Sequences run one at a time, as published (each HOCT run uses the whole GPU).
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
DRY=0
if [ "${1:-}" = "--dry-run" ]; then DRY=1; shift; fi
STAGE=${1:-all}
case $STAGE in ctc | trif | all) ;; *) echo "usage: $0 [--dry-run] [ctc|trif|all]" >&2; exit 2 ;; esac

: "${DATA_ROOT:?set DATA_ROOT to the folder holding training/ dev/ heldout/}"
: "${BFS_TREE:?set BFS_TREE to a BFS checkout (for the harness)}"
: "${HOCT_PY:?set HOCT_PY to the python of the hoct environment}"
if [ -z "${OUT_CTC:-}" ] || [ -z "${OUT_TRIF:-}" ]; then : "${OUT:?set OUT (or both OUT_CTC and OUT_TRIF)}"; fi
TRIC_ROOT=${TRIC_ROOT:-$DATA_ROOT/heldout}
TRIF_ROOT=${TRIF_ROOT:-$DATA_ROOT/dev}
OUT_CTC=${OUT_CTC:-$OUT/hoct_ctc}
OUT_TRIF=${OUT_TRIF:-$OUT/hoct_trif}
PY=${PY:-python}
HOCT_WRAPPER=${HOCT_WRAPPER:-$(cd "$HERE/../common" && pwd)/hoct_cuda_first.py}
HOCT_DEVICE=${HOCT_DEVICE:-cuda}
TIMEOUT=${TIMEOUT:-10800}
TRIF_TIMEOUT=${TRIF_TIMEOUT:-14400}
HOCT="$HOCT_PY $HOCT_WRAPPER"

root_of() {
  case $1 in
    Fluo-N3DL-TRIC) echo "$TRIC_ROOT" ;;
    Fluo-N3DL-TRIF) echo "$TRIF_ROOT" ;;
    *) echo "$DATA_ROOT/$2" ;;
  esac
}

commands() { # <ctc|trif>
  while IFS='|' read -r ds seq folder voxel scale_arg; do
    if [ "$1" = trif ] && [ "$ds" != Fluo-N3DL-TRIF ]; then continue; fi
    if [ "$1" = ctc ] && [ "$ds" = Fluo-N3DL-TRIF ]; then continue; fi
    root=$(root_of "$ds" "$folder")
    if [ "$1" = trif ]; then out=$OUT_TRIF t=$TRIF_TIMEOUT; else out=$OUT_CTC t=$TIMEOUT; fi
    extra=""
    [ -n "$scale_arg" ] && extra=" --scale $scale_arg"
    dev=""
    [ "$HOCT_DEVICE" != cuda ] && dev=" --hoct-device $HOCT_DEVICE"
    echo "timeout $t $PY scripts/benchmark_ctc_tracking.py run --ctc-root $root --out $out --methods hoct" \
      "--datasets $ds --sequences $seq$extra$dev --hoct-cmd \"$HOCT\" > $out.$ds.$seq.log 2>&1 || echo \"FAIL $ds $seq\""
    if [ $DRY = 1 ]; then
      s=""
      for v in 1.0 $voxel; do s="$s --scale $v"; done
      echo "# hoct: $HOCT track $out/images/$ds/$seq $out/detections/$ds/$seq -o $out/hoct/$ds/${seq}_RES -f ctc" \
        "--overwrite -d $HOCT_DEVICE$s"
    fi
  done < <(awk -F, 'NR > 1 { print $1 "|" $2 "|" $4 "|" $9 "|" $10 }' "$HERE/datasets.csv")
}

if [ $DRY = 1 ]; then
  echo "# cd $BFS_TREE"
  [ "$STAGE" != trif ] && commands ctc
  [ "$STAGE" != ctc ] && commands trif
  exit 0
fi

cd "$BFS_TREE"
"$PY" -c "import bfs2, sys; f = bfs2.__file__; print('harness bfs2 from', f); sys.exit(0 if f.startswith('$BFS_TREE') else 1)"
"$HOCT_PY" -c "import importlib.metadata as m; print('hoct', m.version('hoct'))"
if [ "$STAGE" != trif ]; then
  mkdir -p "$OUT_CTC"
  commands ctc | xargs -P 1 -d '\n' -I{} bash -c '{}'
  echo "CTC_RUNS_DONE $(date)"
fi
if [ "$STAGE" != ctc ]; then
  mkdir -p "$OUT_TRIF"
  commands trif | xargs -P 1 -d '\n' -I{} bash -c '{}'
  echo "TRIF_RUNS_DONE $(date)"
fi
echo "Solver check: every 'Solver failed with Gurobi' line below means HOCT fell back to SCIP, as published."
grep -c "Solver failed with Gurobi" "$OUT_CTC".*.log "$OUT_TRIF".*.log 2>/dev/null || true
