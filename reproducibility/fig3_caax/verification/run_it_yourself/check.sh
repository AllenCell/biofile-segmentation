#!/bin/bash
# Checks behind the "Run it yourself" section of the Figure 3 guide. CPU only; reads F:/D: read-only;
# writes only $WORK. It runs no preprocessing or segmentation. The helper scripts are the Figure 2 guide's.
#   1. every file in paper_params/ equals its source (pin_sources.py);
#   2. the file lists' crop boxes against the archived stage-image shapes (crop_vs_stages.py);
#   3. every pinned CSV, and every arm CSV made from it with set_params.py, passes
#      `bfs tune analyze` against its file list on the BFS checkout in $BFS.
#
#   BFS=<BFS checkout> PY=<python with that checkout's dependencies> WORK=<new folder> bash check.sh
set -u
H=$(cd "$(dirname "$0")" && pwd); G=$(cd "$H/../.." && pwd); PP=$G/paper_params
T=$(cd "$G/../fig2_h2b/verification/run_it_yourself" && pwd)
: "${BFS:?set BFS}" "${PY:?set PY}" "${WORK:?set WORK}"
[ -e "$WORK" ] && { echo "WORK exists: $WORK"; exit 1; }
mkdir -p "$WORK"; export CUDA_VISIBLE_DEVICES=""
# The 8 segmentation pins' source folder, D:\BFS_tracking_figure\paper_params\fig3, was gone on 2026-11-12, so
# pin_sources.py cannot compare them any more. A pin that DIFFERS from an existing source still stops the check; a
# missing source does not. verification/main_1f79d49aa/pins_vs_republish.py ties those 8 copies to the receipts of
# the 400 cases regenerated on main instead.
out=$(python3 -I "$T/pin_sources.py" "$PP/SOURCES.tsv" 2>&1); rc=$?; echo "$out"
if [ "$rc" != 0 ]; then
  echo "$out" | grep -q '^DIFF' && exit 1
  echo "   (pin_sources: only missing sources, no pin differs from an existing one; continuing)"
fi
FH=$PP/file_lists/F3-H_file_list_20260325_181524_cloud_nd2path.csv; FL=$PP/file_lists/F3-L_file_list_20260419_055854.csv
echo "== crop boxes (C0)"
"$PY" -I "$T/crop_vs_stages.py" /mnt/f/CAAX_FineTuning/preprocessed 3500008161_20251118_Nikon1_25.23_40.6 0 "$FH" | tail -1
"$PY" -I "$T/crop_vs_stages.py" "/mnt/f/Project_3.13_single tp_3.15%_488_40.7%_640/preprocessed" \
  3500008161_20251118_Nikon1_3.15_40.6 0 "$FL" | tail -1
cd "$BFS" || exit 1
echo "== BFS $(git rev-parse HEAD)"
"$PY" -c "import bfs2, pathlib, sys; p = pathlib.Path(bfs2.__file__).resolve(); \
assert p.is_relative_to(pathlib.Path(sys.argv[1]).resolve()), p; print('bfs2 from', p)" "$BFS" || exit 1
# The F3-L ND2 is also public on S3; a copy of the list that names it there lets tune analyze read its metadata.
FLS3=$WORK/F3-L_file_list_s3.csv
python3 -I "$T/nd2_s3.py" "$FL" "$FLS3" | sed 's/^/   /' || exit 1
n=0; fails=0
an() {  # an <csv> <file list> <stages>
  n=$((n + 1))
  out=$("$PY" -m bfs2.cli tune analyze "$1" "$2" --stages "$3" 2>&1); rc=$?
  out=$(printf '%s\n' "$out" | grep -v '^CuPy imported' | sed 's/\x1b\[[0-9;]*m//g')  # CPU-only notice; colour codes
  [ "$rc" = 0 ] || fails=$((fails + 1))
  echo "-- $(basename "$1") | $(basename "$2") | --stages $3 | rc=$rc"
  echo "$out" | sed -e '/^$/d' -e 's/^/   /'
}
an "$PP/preprocessing/F3-H_nearest_snapshot_20260809_150911.csv" "$FH" preprocess
an "$PP/preprocessing/F3-L_raw_br_br_atten_run_20260419_063814.csv" "$FL" preprocess
an "$PP/preprocessing/F3-L_restored_run_20260419_071411.csv" "$FL" preprocess
an "$PP/preprocessing/F3-L_raw_br_br_atten_run_20260419_063814.csv" "$FLS3" preprocess
an "$PP/preprocessing/F3-L_restored_run_20260419_071411.csv" "$FLS3" preprocess
RAW="Raw (no preprocessing)"
for m in cpsam cpsam_v2 cpdino cpdino-vitb; do
  for i in restored raw; do
    pin=$PP/segmentation/F3_${m}_${i}_cellpose.csv; arm=$pin
    if [ "$i" = raw ]; then
      arm=$WORK/F3_${m}_raw_batch.csv
      python3 -I "$T/set_params.py" "$pin" "$arm" "seg_nuclei_input_source=$RAW" "seg_cell_input_source=$RAW" >/dev/null || exit 1
    fi
    an "$arm" "$FH" segment; an "$arm" "$FL" segment; an "$arm" "$FLS3" segment
    python3 -I "$T/set_params.py" "$arm" "$WORK/F3_${m}_${i}_L_noROI.csv" seg_roi_enable=false >/dev/null || exit 1
    an "$WORK/F3_${m}_${i}_L_noROI.csv" "$FL" segment
  done
done
echo "== $n tune analyze runs, $fails with errors"
[ "$fails" = 0 ]
