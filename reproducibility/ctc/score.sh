#!/usr/bin/env bash
# score.sh [--dry-run] <bfs|hoct> [ctc|trif|all]  --  score tracking results with py-ctcmetrics 1.3.3.
#
# ctc   harness `score` per CTC root, exactly the published BFS scoring (work/regress.sh):
#         benchmark_ctc_tracking.py score --ctc-root <root> --out <out> --methods <m> --threads 3
#       written to <out>/scores_{training,dev,heldout,tric}.csv. The dataset list is passed explicitly so a
#       root that also holds Fluo-N3DL-TRIF never scores TRIF the full way (about 30 GB RAM per worker;
#       running it took WSL down once). The worker count does not change any score.
# trif  exact compaction then harness `score` (published: work/score_trif_compact.sh):
#         common/compact_ctc.py <TRIF>/<seq>_GT <res> <c>/ctc/<m>/Fluo-N3DL-TRIF/<seq>_GT <c>/out/<m>/<m>/Fluo-N3DL-TRIF/<seq>_RES
#         benchmark_ctc_tracking.py score --ctc-root <c>/ctc/<m> --out <c>/out/<m> --methods <m> --threads 2 --datasets Fluo-N3DL-TRIF
#       -> <c>/out/<m>/scores.csv, with <c> = <trif out>/compact. Per frame the compaction keeps exactly the
#       voxels where GT or RES is non-zero, which leaves DET/TRA/LNK/BIO and every count unchanged
#       (validated bit-identical to full scoring: common/validate_compact.py, ALL_IDENTICAL).
#
# Environment: DATA_ROOT, TRIC_ROOT, TRIF_ROOT, OUT (or OUT_CTC / OUT_TRIF), BFS_TREE, PY as in run_bfs.sh
# (results are read from $OUT/<m>_ctc and $OUT/<m>_trif). THREADS (default 3) for the CTC roots.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
DRY=0
if [ "${1:-}" = "--dry-run" ]; then DRY=1; shift; fi
M=${1:?usage: $0 [--dry-run] <bfs|hoct> [ctc|trif|all]}
STAGE=${2:-all}
case $M in bfs | hoct) ;; *) echo "method must be bfs or hoct" >&2; exit 2 ;; esac
case $STAGE in ctc | trif | all) ;; *) echo "stage must be ctc, trif or all" >&2; exit 2 ;; esac

: "${DATA_ROOT:?set DATA_ROOT}"
: "${BFS_TREE:?set BFS_TREE}"
if [ -z "${OUT_CTC:-}" ] || [ -z "${OUT_TRIF:-}" ]; then : "${OUT:?set OUT (or both OUT_CTC and OUT_TRIF)}"; fi
TRIC_ROOT=${TRIC_ROOT:-$DATA_ROOT/heldout}
TRIF_ROOT=${TRIF_ROOT:-$DATA_ROOT/dev}
OUT_CTC=${OUT_CTC:-$OUT/${M}_ctc}
OUT_TRIF=${OUT_TRIF:-$OUT/${M}_trif}
PY=${PY:-python}
THREADS=${THREADS:-3}
COMPACT=$(cd "$HERE/../common" && pwd)/compact_ctc.py
TRIF=Fluo-N3DL-TRIF

datasets_in() { # <split_folder> [include TRIC: yes|no|only]
  awk -F, -v f="$1" -v t="$2" 'NR > 1 && $1 != "Fluo-N3DL-TRIF" && $4 == f {
      tric = ($1 == "Fluo-N3DL-TRIC"); if ((t == "only" && tric) || (t == "no" && !tric)) print $1 }' \
    "$HERE/datasets.csv" | LC_ALL=C sort -u | tr '\n' ' '
}

cmds=()
if [ "$STAGE" != trif ]; then
  for spec in "training|$DATA_ROOT/training|no" "dev|$DATA_ROOT/dev|no" "heldout|$DATA_ROOT/heldout|no" "tric|$TRIC_ROOT|only"; do
    IFS='|' read -r name root tric <<< "$spec"
    folder=$name
    [ "$name" = tric ] && folder=heldout
    cmds+=("$PY scripts/benchmark_ctc_tracking.py score --ctc-root $root --out $OUT_CTC --methods $M --threads $THREADS --datasets $(datasets_in "$folder" "$tric")&& mv $OUT_CTC/scores.csv $OUT_CTC/scores_$name.csv")
  done
fi
if [ "$STAGE" != ctc ]; then
  C=$OUT_TRIF/compact
  for s in 01 02; do
    cmds+=("mkdir -p $C/ctc/$M/$TRIF $C/out/$M/$M/$TRIF && $PY $COMPACT $TRIF_ROOT/$TRIF/${s}_GT $OUT_TRIF/$M/$TRIF/${s}_RES $C/ctc/$M/$TRIF/${s}_GT $C/out/$M/$M/$TRIF/${s}_RES > $C/compact_${M}_$s.log 2>&1")
  done
  cmds+=("$PY scripts/benchmark_ctc_tracking.py score --ctc-root $C/ctc/$M --out $C/out/$M --methods $M --threads 2 --datasets $TRIF")
fi

if [ $DRY = 1 ]; then
  printf '%s\n' "# cd $BFS_TREE" "${cmds[@]}"
  exit 0
fi
cd "$BFS_TREE"
"$PY" -c "import ctc_metrics, importlib.metadata as m; print('py-ctcmetrics', m.version('py-ctcmetrics'))"
for c in "${cmds[@]}"; do
  echo "+ $c"
  bash -c "$c"
done
echo "SCORE_DONE $M $STAGE $(date)"
