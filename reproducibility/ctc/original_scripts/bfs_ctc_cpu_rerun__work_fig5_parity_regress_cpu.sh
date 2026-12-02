#!/bin/bash
# regress_cpu.sh <tree> <out dir> -- same jobs/params as work/regress.sh (combined_r6 used md=exp/r5_model/lodo),
# but CUDA hidden (CPU path; orig 175cfb187 CPU == its GPU output, checked on MDA231 01) and output under <out dir>.
tree=$1; O=$2; md=/mnt/d/BFS_tracking_figure/exp/r5_model/lodo; B=/mnt/f/BFS_tracking_figure
PY=/home/derekt/miniforge3/envs/bfs2/bin/python
export CUDA_VISIBLE_DEVICES=
cd $tree && $PY -c "import bfs2,sys; f=bfs2.__file__; print(f); sys.exit(0 if f.startswith('$tree') else 1)" || exit 1
git -C $tree log --oneline -1 | cat
model() { if [ -d "$md" ]; then [ -f $md/lodo_$1.json ] && echo $md/lodo_$1.json || echo default; else echo $md; fi; }
PAR=${PAR:-4}
job() { root=$1; extra=$2; ds=$3; s=$4
  [ -d $root/$ds/${s}_GT ] || return 0
  timeout 21600 $PY scripts/benchmark_ctc_tracking.py run --ctc-root $root --out $O --methods bfs --datasets $ds --sequences $s $extra --bfs-param track_link_model=$(model $ds) > $O.$ds.$s.log 2>&1 || echo "FAIL $ds $s"; }
export -f job model; export O md PY
jobs_for() { root=$1; extra=$2; shift 2; for ds in "$@"; do for s in 01 02; do printf '%s|%s|%s|%s\n' "$root" "$extra" "$ds" "$s"; done; done; }
mkdir -p $O
{ jobs_for $B/CTC/training "" Fluo-N3DH-CE Fluo-C3DH-A549 Fluo-N3DH-CHO Fluo-C3DL-MDA231 Fluo-N3DH-SIM+
  jobs_for $B/CTC/dev "" BF-C2DL-HSC Fluo-N2DH-SIM+ Fluo-N2DL-HeLa PhC-C2DH-U373 PhC-C2DL-PSC
  jobs_for $B/CTC/heldout "" Fluo-C3DH-A549-SIM Fluo-C3DH-H157 Fluo-N3DL-DRO BF-C2DL-MuSC DIC-C2DH-HeLa Fluo-C2DL-Huh7 Fluo-C2DL-MSC Fluo-N2DH-GOWT1
  jobs_for /mnt/d/BFS_tracking_figure/CTC/heldout "--scale 1 1 1" Fluo-N3DL-TRIC
} | xargs -P $PAR -d '\n' -I{} bash -c 'IFS='"'"'|'"'"' read -r r e d q <<< "{}"; job "$r" "$e" "$d" "$q"'
echo RUNS_DONE $(date)
for r in "training:$B/CTC/training" "dev:$B/CTC/dev" "heldout:$B/CTC/heldout" "tric:/mnt/d/BFS_tracking_figure/CTC/heldout"; do
  $PY scripts/benchmark_ctc_tracking.py score --ctc-root ${r#*:} --out $O --methods bfs --threads 3 && mv $O/scores.csv $O/scores_${r%%:*}.csv
done
$PY /mnt/f/BFS_tracking_figure/tools/compare_all.py $O
echo REGRESSION_DONE $(date)
