# usage: chain.sh <method bfs|hoct> <outname> <tree> [extra harness args...]
# Runs each development 2D dataset as soon as download_phase3.log reports it done, then scores it.
method=$1; name=$2; tree=$3; shift 3
export CUDA_VISIBLE_DEVICES=1
ROOT=/mnt/f/BFS_tracking_figure/CTC/dev
OUT=/mnt/f/BFS_tracking_figure/dev2d/$name
cd $tree && python -c "import bfs2;print('bfs2 from', bfs2.__file__)"
for ds in ${DSETS:-Fluo-N2DH-SIM+ Fluo-N2DL-HeLa PhC-C2DH-U373 PhC-C2DL-PSC BF-C2DL-HSC}; do
  until grep -q "done $ds " /mnt/f/BFS_tracking_figure/CTC/download_phase3.log 2>/dev/null || [ -f "$ROOT/$ds/.ready" ]; do sleep 30; done
  echo "START $method $ds $(date)"
  extra=()
  [ "$method" = hoct ] && extra=(--hoct-cmd "$HOME/miniforge3/envs/hoct/bin/python /mnt/f/BFS_tracking_figure/tools/hoct_cuda_first.py")
  python scripts/benchmark_ctc_tracking.py run --ctc-root $ROOT --out $OUT --methods $method --datasets "$ds" "${extra[@]}" "$@" > $OUT.$ds.log 2>&1 || { echo "FAIL $method $ds"; continue; }
  python scripts/benchmark_ctc_tracking.py score --ctc-root $ROOT --out $OUT --methods $method --datasets "$ds" --threads 8 > $OUT.$ds.score.log 2>&1 && mv $OUT/scores.csv $OUT/scores_$ds.csv
  echo "DONE $method $ds $(date)"
done
echo CHAIN_DONE
