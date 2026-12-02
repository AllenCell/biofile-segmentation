#!/bin/bash
# Checks behind the "Run it yourself" section of the Figure 4 guide. CPU only; reads F:/D: read-only;
# writes only $WORK. It runs no preprocessing or segmentation. The helper scripts are the Figure 2 guide's.
#   1. every file in paper_params/ named in SOURCES.tsv equals its source (pin_sources.py; the 10 segmentation
#      pins, whose D: sources are gone, against their published job CSVs: pins_vs_job_csvs.py);
#   2. the four file lists' crop boxes against the archived stage-image shapes (crop_vs_stages.py);
#   3. every preprocessing pin, and every segmentation pin as each of the four stage arms (set_params.py),
#      passes `bfs tune analyze` against the file lists of its compartment, on the BFS checkout in $BFS.
#
#   BFS=<BFS checkout> PY=<python with that checkout's dependencies> WORK=<new folder> bash check.sh
set -u
H=$(cd "$(dirname "$0")" && pwd); G=$(cd "$H/../.." && pwd); PP=$G/paper_params; FLS=$PP/file_lists
T=$(cd "$G/../fig2_h2b/verification/run_it_yourself" && pwd)
: "${BFS:?set BFS}" "${PY:?set PY}" "${WORK:?set WORK}"
[ -e "$WORK" ] && { echo "WORK exists: $WORK"; exit 1; }
mkdir -p "$WORK"; export CUDA_VISIBLE_DEVICES=""
# Step 1 changed on 2026-11-12 (check.out and check_df2b8ce56.out ran the previous step 1, pin_sources.py on the
# whole SOURCES.tsv). D:\BFS_tracking_figure is no longer on the workstation, so the 10 segmentation pins are
# compared with the published job CSVs they came from (pins_vs_job_csvs.py) and the other 11 rows as before.
awk -F'\t' -v pp="$PP" '!/^#/ && NF == 3 && $2 !~ /^\/mnt\/d\/BFS_tracking_figure\// {print pp "/" $1 "\t" $2 "\t" $3}' \
  "$PP/SOURCES.tsv" > "$WORK/SOURCES_F.tsv"
python3 -I "$T/pin_sources.py" "$WORK/SOURCES_F.tsv" || exit 1
python3 -I "$H/../main_1f79d49aa/pins_vs_job_csvs.py" "$PP" || exit 1
F2H=$FLS/F2-H_file_list_20260325_181524.csv; F2L=$FLS/F2-L_file_list_20260624_163324.csv
F3H=$FLS/F3-H_file_list_20260325_181524_cloud_nd2path.csv; F3L=$FLS/F3-L_file_list_20260419_055854.csv
echo "== crop boxes"
"$PY" -I "$T/crop_vs_stages.py" "/mnt/f/Project_3.13_single tp_25%_488_40.6%_640/preprocessed" 3500008161_20251118_Nikon1_25.23_40.6 1 "$F2H" | tail -1
"$PY" -I "$T/crop_vs_stages.py" /mnt/f/single_tp_3500008568_20260501_25_5/preprocessed 3500008568_20260501_25_5 1 "$F2L" | tail -1
"$PY" -I "$T/crop_vs_stages.py" /mnt/f/CAAX_FineTuning/preprocessed 3500008161_20251118_Nikon1_25.23_40.6 0 "$F3H" | tail -1
"$PY" -I "$T/crop_vs_stages.py" "/mnt/f/Project_3.13_single tp_3.15%_488_40.7%_640/preprocessed" 3500008161_20251118_Nikon1_3.15_40.6 0 "$F3L" | tail -1
cd "$BFS" || exit 1
echo "== BFS $(git rev-parse HEAD)"
"$PY" -c "import bfs2, pathlib, sys; p = pathlib.Path(bfs2.__file__).resolve(); \
assert p.is_relative_to(pathlib.Path(sys.argv[1]).resolve()), p; print('bfs2 from', p)" "$BFS" || exit 1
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
  an "$PP/preprocessing/$p.csv" "$F2H" preprocess
done
an "$PP/preprocessing/F2-L_all_stages_run_20260624_163345.csv" "$F2L" preprocess
an "$PP/preprocessing/F3-H_nearest_snapshot_20260809_150911.csv" "$F3H" preprocess
an "$PP/preprocessing/F3-L_raw_br_br_atten_run_20260419_063814.csv" "$F3L" preprocess
an "$PP/preprocessing/F3-L_restored_run_20260419_071411.csv" "$F3L" preprocess
label() { case $1 in raw) echo "Raw (no preprocessing)";; br) echo "Black Ref Subtracted";;
          br_atten) echo "Black Ref + Attenuation Corrected";; restored) echo "Black Ref + Attenuation + Denoised";; esac; }
for pin in "$PP"/F4_*_cellpose.csv; do
  b=$(basename "$pin" .csv)
  case $b in F4_H2B_*) lists="$F2H $F2L";; *) lists="$F3H $F3L";; esac
  for stage in raw br br_atten restored; do
    arm=$WORK/${b}_$stage.csv; l=$(label $stage)
    case $b in
      F4_H2B_*) python3 -I "$T/set_params.py" "$pin" "$arm" "seg_nuclei_input_source=$l" >/dev/null || exit 1;;
      *) python3 -I "$T/set_params.py" "$pin" "$arm" "seg_nuclei_input_source=$l" "seg_cell_input_source=$l" >/dev/null || exit 1;;
    esac
    for fl in $lists; do an "$arm" "$fl" segment; done
  done
done
echo "== $n tune analyze runs, $fails with errors"
[ "$fails" = 0 ]
