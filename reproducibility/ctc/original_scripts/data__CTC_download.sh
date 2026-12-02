set -u
cd /mnt/f/BFS_tracking_figure/CTC/training
for d in Fluo-N3DH-CHO Fluo-C3DL-MDA231 Fluo-C3DH-A549 Fluo-N3DH-SIM+ Fluo-N3DH-CE; do
  curl -sSL --retry 5 -C - -o "$d.zip" "http://data.celltrackingchallenge.net/training-datasets/$d.zip" \
    && unzip -q -o "$d.zip" && rm "$d.zip" && echo "done $d $(date)" || echo "FAIL $d"
done
echo ALLDONE
