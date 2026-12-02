#!/usr/bin/env bash
# tune_analyze_pins.sh -- validate every pinned parameter CSV of a guide with `bfs tune analyze`.
#
#   cd <BFS checkout> && PY=<python of an env that runs that checkout> \
#       bash reproducibility/common/tune_analyze_pins.sh <guide>/paper_params/PINS.tsv
#
# PINS.tsv rows: <params CSV>\t<file list, or ->\t<comma-separated stages>\t<what it is>, paths relative
# to the TSV; '#' lines are comments. For each row this runs, from the current directory,
#     $PY -m bfs2.cli tune analyze <csv> [<file list>] --stages <stages>
# which reports missing required values per stage and, when a file list is given, checks the first
# input's metadata (anisotropy, channel indices). If that first input is a Windows drive path
# (F:\..., D:\...), the row is run a second time with a copy of the file list whose drive paths are
# rewritten to their copies in the VAST archive (repro_settings.py vast; a path the archive does not hold is
# left as it is), so the metadata check can read the file. Network paths (\\allen\...) are left as they
# are. Nothing is written except that temporary copy. The CuPy no-GPU
# warning and BFS's timestamped INFO log lines are left out of the output.
# The script refuses to run unless bfs2 is imported from the current directory. CPU only.
set -uo pipefail
PINS=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
DIR=$(dirname "$PINS")
PY=${PY:-python}
export CUDA_VISIBLE_DEVICES=""
ROOT=$(pwd)
got=$("$PY" -c 'import bfs2, os; print(os.path.dirname(os.path.dirname(os.path.abspath(bfs2.__file__))))' 2>/dev/null)
if [ "$got" != "$ROOT" ]; then echo "bfs2 is imported from '$got', not from $ROOT; cd to the checkout under test" >&2; exit 2; fi
echo "# BFS $(git -C "$ROOT" rev-parse --short=9 HEAD) ($(git -C "$ROOT" status --porcelain --untracked-files=no | wc -l) modified tracked files); bfs2 imported from the checkout root; python $("$PY" -c 'import sys; print(sys.version.split()[0])')"
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
rc=0
while IFS=$'\t' read -r csv fl stages what; do
  case "$csv" in ''|'#'*) continue ;; esac
  args=("$DIR/$csv"); shown="$csv"
  if [ "$fl" != "-" ]; then args+=("$DIR/$fl"); shown="$shown $fl"; fi
  echo
  echo "## $what"
  echo "\$ python -m bfs2.cli tune analyze $shown --stages $stages"
  "$PY" -m bfs2.cli tune analyze "${args[@]}" --stages "$stages" 2>&1 | grep -v -e "^CuPy imported but the CUDA runtime is unusable" -e $'^\e\\[2m20'
  s=${PIPESTATUS[0]}; echo "exit $s"; [ "$s" -eq 0 ] || rc=1
  if [ "$fl" != "-" ]; then
    first=$("$PY" -c 'import csv,sys; r=next(csv.DictReader(open(sys.argv[1],newline="",encoding="utf-8-sig"))); print(next((r[c] for c in ("scene_path","path","file_path","input_path") if c in r),""))' "$DIR/$fl")
    if [[ "$first" =~ ^[A-Za-z]:\\ ]]; then
      "$PY" -c 'import re,sys; sys.path.insert(0,sys.argv[3]); import repro_settings as rs
def vast(m):
    try: return str(rs.to_vast(m.group(0)))
    except SystemExit: return m.group(0)
t=open(sys.argv[1],encoding="utf-8-sig").read(); t=re.sub(r"(?<![\w\\])[A-Za-z]:\\[^,\n\"]*", vast, t); open(sys.argv[2],"w").write(t)' "$DIR/$fl" "$TMP/$(basename "$fl")" "$(dirname "${BASH_SOURCE[0]}")"
      echo "\$ (same, with the file list's drive paths rewritten to their VAST archive copies)"
      "$PY" -m bfs2.cli tune analyze "$DIR/$csv" "$TMP/$(basename "$fl")" --stages "$stages" 2>&1 | grep -v -e "^CuPy imported but the CUDA runtime is unusable" -e $'^\e\\[2m20'
      s=${PIPESTATUS[0]}; echo "exit $s"; [ "$s" -eq 0 ] || rc=1
    fi
  fi
done < "$PINS"
exit $rc
