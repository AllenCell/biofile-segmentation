#!/bin/bash
# Checks behind the "Run it yourself" section of the tables guide (Table S3's BFS tracking rows). CPU only;
# reads D: read-only; writes only $WORK. It runs no BFS stage. The helper scripts are the Figure 2 guide's.
#   BFS=<BFS checkout> PY=<python with that checkout's dependencies> WORK=<new folder> bash check.sh
set -u
H=$(cd "$(dirname "$0")" && pwd); G=$(cd "$H/../.." && pwd); PP=$G/paper_params
T=$(cd "$G/../fig2_h2b/verification/run_it_yourself" && pwd)
: "${BFS:?set BFS}" "${PY:?set PY}" "${WORK:?set WORK}"
[ -e "$WORK" ] && { echo "WORK exists: $WORK"; exit 1; }
mkdir -p "$WORK"; export CUDA_VISIBLE_DEVICES=""
python3 -I "$T/pin_sources.py" "$PP/SOURCES.tsv" || exit 1
echo "== rows that differ between the three tracking CSVs"
for b in merge_fix_20261021 rejoin_fix_20261022_v2; do
  echo "rerun_2.37.2_dualgpu vs $b: $(diff <(cut -d, -f1,2 "$PP/tracking/rerun_2.37.2_dualgpu_processing_parameters.csv") \
    <(cut -d, -f1,2 "$PP/tracking/${b}_processing_parameters.csv") | grep '^[<>]' | cut -c3- | cut -d, -f1 | sort -u | tr '\n' ' ')"
done
cd "$BFS" || exit 1
echo "== BFS $(git rev-parse HEAD)"
"$PY" -c "import bfs2, pathlib, sys; p = pathlib.Path(bfs2.__file__).resolve(); \
assert p.is_relative_to(pathlib.Path(sys.argv[1]).resolve()), p; print('bfs2 from', p)" "$BFS" || exit 1
FL=$PP/file_lists/lattice_filelist_full.csv
# The list names the TIFF folder as F:\...; a copy with its WSL path lets tune analyze read the metadata.
FLW=$WORK/lattice_filelist_full_wsl.csv
sed 's#^F:\\Lattice_20260626_AICS61_H2B_2.34_3.13\\stitched_with_metadata,#/mnt/f/Lattice_20260626_AICS61_H2B_2.34_3.13/stitched_with_metadata,#' "$FL" > "$FLW"
echo "WSL copy of the list, path column: $(sed -n 2p "$FLW" | cut -d, -f1)"
n=0; fails=0
an() {  # an <csv> <file list> <stages>
  n=$((n + 1))
  out=$("$PY" -m bfs2.cli tune analyze "$1" "$2" --stages "$3" 2>&1); rc=$?
  out=$(printf '%s\n' "$out" | grep -v '^CuPy imported' | sed 's/\x1b\[[0-9;]*m//g')  # CPU-only notice; colour codes
  [ "$rc" = 0 ] || fails=$((fails + 1))
  echo "-- $(basename "$1") | $(basename "$2") | --stages $3 | rc=$rc"
  echo "$out" | sed -e '/^$/d' -e 's/^/   /'
}
an "$PP/tracking/rerun_2.37.2_dualgpu_processing_parameters.csv" "$FL" segment,track
an "$PP/tracking/merge_fix_20261021_processing_parameters.csv" "$FL" track
an "$PP/tracking/rejoin_fix_20261022_v2_processing_parameters.csv" "$FL" track
an "$PP/tracking/rerun_2.37.2_dualgpu_processing_parameters.csv" "$FLW" segment,track
an "$PP/tracking/rejoin_fix_20261022_v2_processing_parameters.csv" "$FLW" track
echo "== $n tune analyze runs, $fails with errors"
[ "$fails" = 0 ]
