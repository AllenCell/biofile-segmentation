get() { dir=$1; d=$2; cd "$dir" && curl -sSL --retry 10 -C - -o "$d.zip" "https://data.celltrackingchallenge.net/training-datasets/$d.zip" \
  && unzip -q -o "$d.zip" && rm "$d.zip" && echo "done $d $(date)" || echo "FAIL $d"; }
big() { dir=$1; d=$2; cd "$dir" && ~/miniforge3/bin/aria2c -q -x 8 -s 8 -k 64M --file-allocation=none -c -o "$d.zip" "https://data.celltrackingchallenge.net/training-datasets/$d.zip" \
  && unzip -q -o "$d.zip" && rm "$d.zip" && echo "done $d $(date)" || echo "FAIL $d"; }
big /mnt/d/BFS_tracking_figure/CTC/dev Fluo-N3DL-TRIF > /mnt/f/BFS_tracking_figure/CTC/download_trif.log 2>&1 &
big /mnt/d/BFS_tracking_figure/CTC/heldout Fluo-N3DL-TRIC > /mnt/f/BFS_tracking_figure/CTC/download_tric.log 2>&1 &
for d in BF-C2DL-HSC Fluo-N2DH-SIM+ Fluo-N2DL-HeLa PhC-C2DH-U373 PhC-C2DL-PSC; do get /mnt/f/BFS_tracking_figure/CTC/dev $d; done
for d in BF-C2DL-MuSC DIC-C2DH-HeLa Fluo-C2DL-Huh7 Fluo-C2DL-MSC Fluo-N2DH-GOWT1; do get /mnt/f/BFS_tracking_figure/CTC/heldout $d; done
echo DONE_2D
wait; echo ALLDONE
