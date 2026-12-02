#!/bin/bash
# Checks behind the "Run it yourself" section of the Figure S1 guide. CPU only; reads F: read-only; writes only
# $WORK. It runs no BFS stage. The helper scripts are the Figure 2 guide's.
#   BFS=<BFS checkout> PY=<python with that checkout's dependencies> WORK=<new folder> bash check.sh
set -u
H=$(cd "$(dirname "$0")" && pwd); G=$(cd "$H/../.." && pwd); PP=$G/paper_params
T=$(cd "$G/../fig2_h2b/verification/run_it_yourself" && pwd)
: "${BFS:?set BFS}" "${PY:?set PY}" "${WORK:?set WORK}"
[ -e "$WORK" ] && { echo "WORK exists: $WORK"; exit 1; }
mkdir -p "$WORK"; export CUDA_VISIBLE_DEVICES=""
python3 -I "$T/pin_sources.py" "$PP/SOURCES.tsv" || exit 1
cd "$BFS" || exit 1
echo "== BFS $(git rev-parse HEAD)"
"$PY" -c "import bfs2, pathlib, sys; p = pathlib.Path(bfs2.__file__).resolve(); \
assert p.is_relative_to(pathlib.Path(sys.argv[1]).resolve()), p; print('bfs2 from', p)" "$BFS" || exit 1
FL=$PP/file_lists/file_list_20260922_150745.csv
# The ND2 is also public on S3; a copy of the list that names it there lets tune analyze read its metadata.
FLS3=$WORK/file_list_s3.csv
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
an "$PP/processing_parameters_20260922_151550.csv" "$FL" preprocess
an "$PP/processing_parameters_20260922_155909.csv" "$FL" preprocess
an "$PP/processing_parameters_20260924_132637.csv" "$FL" segment
an "$PP/megaseg_source_processing_parameters_20260922.csv" "$FL" segment
for f in processing_parameters_20260922_151550 processing_parameters_20260922_155909; do an "$PP/$f.csv" "$FLS3" preprocess; done
an "$PP/processing_parameters_20260924_132637.csv" "$FLS3" segment
echo "== $n tune analyze runs, $fails with errors"
[ "$fails" = 0 ]
