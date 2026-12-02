# score_heldout.sh <out dir> <method>
out=$1; m=$2
cd ~/exp_764
python scripts/benchmark_ctc_tracking.py score --ctc-root /mnt/d/BFS_tracking_figure/CTC/heldout --out $out --methods $m --threads 4 --datasets Fluo-N3DL-TRIC && mv $out/scores.csv $out/scores_tric.csv
python scripts/benchmark_ctc_tracking.py score --ctc-root /mnt/f/BFS_tracking_figure/CTC/heldout --out $out --methods $m --threads 6 && mv $out/scores.csv $out/scores_heldout.csv
echo SCORE_DONE $out
