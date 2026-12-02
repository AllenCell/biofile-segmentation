cd /mnt/f/BFS_tracking_figure/CTC/heldout
for d in Fluo-C3DH-A549-SIM Fluo-C3DH-H157 Fluo-N3DL-DRO; do
  curl -sSL --retry 5 -C - -o "$d.zip" "http://data.celltrackingchallenge.net/training-datasets/$d.zip" \
    && unzip -q -o "$d.zip" && rm "$d.zip" && echo "done $d $(date)" || echo "FAIL $d"
done
echo ALLDONE
