#!/bin/bash
# Checks behind the "Run it yourself" section of the Figure 2 guide. CPU only; reads F:/D: read-only;
# writes only $WORK. It runs no preprocessing or segmentation.
#   1. every file in paper_params/ equals its source (pin_sources.py);
#   2. the file lists' crop boxes reproduce the archived stage-image shapes (crop_vs_stages.py);
#   3. every pinned CSV, and every arm CSV made from it with set_params.py, passes
#      `bfs tune analyze` against its file list on the BFS checkout in $BFS.
#
#   BFS=<BFS checkout> PY=<python with that checkout's dependencies> WORK=<new folder> bash check.sh
set -u
H=$(cd "$(dirname "$0")" && pwd); G=$(cd "$H/../.." && pwd); PP=$G/paper_params
: "${BFS:?set BFS}" "${PY:?set PY}" "${WORK:?set WORK}"
[ -e "$WORK" ] && { echo "WORK exists: $WORK"; exit 1; }
mkdir -p "$WORK"; export CUDA_VISIBLE_DEVICES=""
python3 -I "$H/pin_sources.py" "$PP/SOURCES.tsv" || exit 1
echo "== crop boxes (F2-H: the study project and the project that wrote the images; F2-L)"
"$PY" -I "$H/crop_vs_stages.py" "/mnt/f/Project_3.13_single tp_25%_488_40.6%_640/preprocessed" \
  3500008161_20251118_Nikon1_25.23_40.6 1 "$PP/file_lists/F2-H_file_list_20260325_181524.csv" | tail -1
"$PY" -I "$H/crop_vs_stages.py" /mnt/f/Project_3.13_WinInstaller_allscenes_gui/preprocessed \
  3500008161_20251118_Nikon1_25.23_40.6 1 "$PP/file_lists/F2-H_file_list_20260325_181524.csv" | tail -1
"$PY" -I "$H/crop_vs_stages.py" /mnt/f/single_tp_3500008568_20260501_25_5/preprocessed \
  3500008568_20260501_25_5 1 "$PP/file_lists/F2-L_file_list_20260624_163324.csv" | tail -1
cd "$BFS" || exit 1
echo "== BFS $(git rev-parse HEAD)"
"$PY" -c "import bfs2, pathlib, sys; p = pathlib.Path(bfs2.__file__).resolve(); \
assert p.is_relative_to(pathlib.Path(sys.argv[1]).resolve()), p; print('bfs2 from', p)" "$BFS" || exit 1
FH=$PP/file_lists/F2-H_file_list_20260325_181524.csv; FL=$PP/file_lists/F2-L_file_list_20260624_163324.csv
n=0; fails=0
an() {  # an <csv> <file list> <stages>
  n=$((n + 1))
  out=$("$PY" -m bfs2.cli tune analyze "$1" "$2" --stages "$3" 2>&1); rc=$?
  out=$(printf '%s\n' "$out" | grep -v '^CuPy imported' | sed 's/\x1b\[[0-9;]*m//g')  # CPU-only notice; colour codes
  [ "$rc" = 0 ] || fails=$((fails + 1))
  echo "-- $(basename "$1") | $(basename "$2") | --stages $3 | rc=$rc"
  echo "$out" | sed -e '/^$/d' -e 's/^/   /'
}
for p in F2-H_raw_run_20260328_232002 F2-H_br_br_atten_run_20260329_094350 F2-H_restored_run_20260329_114406; do
  an "$PP/preprocessing/$p.csv" "$FH" preprocess
done
an "$PP/preprocessing/F2-L_all_stages_run_20260624_163345.csv" "$FL" preprocess
for m in cpsam cpsam_v2 cpdino cpdino-vitb; do
  for i in restored raw; do
    pin=$PP/segmentation/F2_${m}_${i}_cellpose.csv; arm=$pin
    if [ "$i" = raw ]; then
      arm=$WORK/F2_${m}_raw_batch.csv
      python3 -I "$H/set_params.py" "$pin" "$arm" "seg_nuclei_input_source=Raw (no preprocessing)" >/dev/null || exit 1
    fi
    an "$arm" "$FH" segment; an "$arm" "$FL" segment
    python3 -I "$H/set_params.py" "$arm" "$WORK/F2_${m}_${i}_H_repl.csv" seg_roi_enable=false \
      seg_flow_enable_percentile_stretch=false >/dev/null || exit 1
    python3 -I "$H/set_params.py" "$arm" "$WORK/F2_${m}_${i}_L_repl.csv" seg_flow_enable_percentile_stretch=false >/dev/null || exit 1
    an "$WORK/F2_${m}_${i}_H_repl.csv" "$FH" segment; an "$WORK/F2_${m}_${i}_L_repl.csv" "$FL" segment
    # The F2-H ND2 is also public on S3 (the Figure 3 list names it there), which lets tune analyze
    # read its metadata and check anisotropy and channel indices too.
    an "$arm" "$G/../fig3_caax/paper_params/file_lists/F3-H_file_list_20260325_181524_cloud_nd2path.csv" segment
  done
done
echo "== $n tune analyze runs, $fails with errors"
[ "$fails" = 0 ]
