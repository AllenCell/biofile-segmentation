#!/usr/bin/env bash
# The published (regenerated) S5 and review tables on a figures-repo ref, read with `git show` (no checkout):
# hash them, compare the five S5 reduction files with the run of record on D:, and recompute the legend numbers
# with legend_numbers_s5.py (panels A-E) and legend_numbers.py (both documents). CPU only, read only.
#   FIGREPO  a bfs-paper-figures clone (only `git show` is run in it) with a .venv holding pandas
#   REF      the ref to read (default origin/main)
#   WORK     a new, empty scratch folder (refused if it exists)
#   RECORD   the run of record's reduction (default D:\BFS_repro_main_20261027\republish_v5\s3s5\boundary_alignment_s5)
# usage: FIGREPO=... WORK=... bash main_tables.sh
set -u
FIGREPO=${FIGREPO:?set FIGREPO to a bfs-paper-figures clone}
WORK=${WORK:?set WORK to a new scratch folder}
REF=${REF:-origin/main}
RECORD=${RECORD:-/mnt/d/BFS_repro_main_20261027/republish_v5/s3s5/boundary_alignment_s5}
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-$FIGREPO/.venv/bin/python}
export CUDA_VISIBLE_DEVICES=""
[ -e "$WORK" ] && { echo "$WORK exists; give a new folder"; exit 1; }
mkdir -p "$WORK"
echo "figrepo $REF = $(git -C "$FIGREPO" rev-parse "$REF")"
BA=data/boundary_alignment_2026-10-15
FILES="$BA/figure3/reference_objects.csv.gz $BA/figure3/provenance.json $BA/figure3/curves.csv
  $BA/figure3/summary.csv $BA/figure3/membrane_shell.csv $BA/excluded_objects.csv
  data/figure3_reference_options_2026-09-23/matched_cpdino/reference_object_scores.csv.gz
  data/boundary_paired_2026-10-22/summary.csv data/boundary_paired_2026-10-22/stack_summary.csv
  data/perimeter_human_2026-10-23/provenance.json data/perimeter_human_2026-10-23/all_edges.csv
  data/perimeter_human_2026-10-23/boundary_cells.csv data/perimeter_human_2026-10-23/examples.json"
for p in $FILES; do
  mkdir -p "$WORK/$(dirname "$p")"
  git -C "$FIGREPO" show "$REF:$p" > "$WORK/$p" || exit 1
  echo "$(sha256sum "$WORK/$p" | cut -c1-64)  $p"
done
status=0
for f in curves.csv summary.csv reference_objects.csv.gz provenance.json membrane_shell.csv; do
  a=$(sha256sum "$RECORD/figure3/$f" | cut -c1-64)
  b=$(sha256sum "$WORK/$BA/figure3/$f" | cut -c1-64)
  if [ "$a" = "$b" ]; then echo "IDENTICAL to the run of record: figure3/$f"; else echo "DIFFERENT: figure3/$f"; status=1; fi
done
echo "== legend_numbers_s5.py (regen_main/s3s5) =="
"$PY" -I "$HERE/../../regen_main/s3s5/legend_numbers_s5.py" "$WORK/$BA/figure3" "$WORK/data/boundary_paired_2026-10-22" || status=1
echo "== legend_numbers.py =="
FIGREPO=$WORK "$PY" -I "$HERE/legend_numbers.py" || status=1
echo "exit=$status"
exit $status
