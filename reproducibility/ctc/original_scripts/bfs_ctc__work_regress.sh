# regress.sh <tree> <name> <gpu> <model dir|default|none>: full_regression.sh where each dataset is tracked with
# track_link_model=<model dir>/lodo_<ds>.json (the model trained without it; the shipped model for datasets that
# contributed no candidate), or with the literal value. Never touches TRIF.
# Rebuilt 2026-09-28 after the /tmp scratchpad was lost; scoring now --threads 3 (RAM safety).
tree=$1; name=$2; gpu=$3; md=$4; B=/mnt/f/BFS_tracking_figure; O=/mnt/d/BFS_tracking_figure/exp/$name
export CUDA_VISIBLE_DEVICES=$gpu
cd $tree && python -c "import bfs2;print(bfs2.__file__)"
model() { if [ -d "$md" ]; then [ -f $md/lodo_$1.json ] && echo $md/lodo_$1.json || echo default; else echo $md; fi; }
# PAR (default 2) sequences run concurrently on the same GPU: CTC sequences are small, and a serial
# regression left the GPU mostly idle. Keep PAR low: 7 concurrent GPU jobs once hung the WSL driver.
PAR=${PAR:-2}
job() { root=$1; extra=$2; ds=$3; s=$4
  [ -d $root/$ds/${s}_GT ] || return 0
  timeout 10800 python scripts/benchmark_ctc_tracking.py run --ctc-root $root --out $O --methods bfs --datasets $ds --sequences $s $extra --bfs-param track_link_model=$(model $ds) > $O.$ds.$s.log 2>&1 || echo "FAIL $ds $s"; }
export -f job model; export O md
jobs_for() { root=$1; extra=$2; shift 2; for ds in "$@"; do for s in 01 02; do printf '%s|%s|%s|%s\n' "$root" "$extra" "$ds" "$s"; done; done; }
mkdir -p $O
{ jobs_for $B/CTC/training "" Fluo-C3DH-A549 Fluo-N3DH-CHO Fluo-C3DL-MDA231 Fluo-N3DH-SIM+ Fluo-N3DH-CE
  jobs_for $B/CTC/dev "" BF-C2DL-HSC Fluo-N2DH-SIM+ Fluo-N2DL-HeLa PhC-C2DH-U373 PhC-C2DL-PSC
  jobs_for $B/CTC/heldout "" Fluo-C3DH-A549-SIM Fluo-C3DH-H157 Fluo-N3DL-DRO BF-C2DL-MuSC DIC-C2DH-HeLa Fluo-C2DL-Huh7 Fluo-C2DL-MSC Fluo-N2DH-GOWT1
  jobs_for /mnt/d/BFS_tracking_figure/CTC/heldout "--scale 1 1 1" Fluo-N3DL-TRIC
} | xargs -P $PAR -d '\n' -I{} bash -c 'IFS='"'"'|'"'"' read -r r e d q <<< "{}"; job "$r" "$e" "$d" "$q"'
echo RUNS_DONE
for r in "training:$B/CTC/training" "dev:$B/CTC/dev" "heldout:$B/CTC/heldout" "tric:/mnt/d/BFS_tracking_figure/CTC/heldout"; do
  python scripts/benchmark_ctc_tracking.py score --ctc-root ${r#*:} --out $O --methods bfs --threads 3 && mv $O/scores.csv $O/scores_${r%%:*}.csv
done
python /mnt/f/BFS_tracking_figure/tools/compare_all.py $O
echo REGRESSION_DONE
