#!/bin/bash
# The exact prep_runs.py and match_snapshots.py calls behind runs_2026-10-27/prep_runs_*.out and
# match_snapshots_*.out (read-only on F:, CPU, standard library). Writes $OUT/<name>.out and reports whether
# each equals its record.
#   OUT=<new folder> bash prep_checks.sh
set -u
V=$(cd "$(dirname "$0")" && pwd); R=$V/runs_2026-10-27
: "${OUT:?set OUT to a new folder}"; mkdir -p "$OUT"
F2L=/mnt/f/single_tp_3500008568_20260501_25_5
F3L="/mnt/f/Project_3.13_single tp_3.15%_488_40.7%_640"
F3H=/mnt/f/CAAX_FineTuning
F2HP=/mnt/f/Project_3.13_WinInstaller_allscenes_gui
S3L=3500008161_20251118_Nikon1_3.15_40.6; S3H=3500008161_20251118_Nikon1_25.23_40.6
bad=0
run() {  # run <name> <script> <args...>
  local name=$1; shift
  python3 -I "$@" > "$OUT/$name.out" 2>&1; local rc=$?
  if cmp -s "$OUT/$name.out" "$R/$name.out"; then v="equals the record"; else v="DIFFERS from $R/$name.out"; bad=$((bad + 1)); fi
  echo "$name rc=$rc: $v"
}
# prep_runs.py <project root> <file stem> <channel Figure 4 reads> [candidate csv] [record folder]
run prep_runs_F2-L "$V/prep_runs.py" "$F2L" 3500008568_20260501_25_5 1 \
  "$F2L/configs/processing_parameters_20260624_163345.csv" file_list_20260624_163324
run prep_runs_F3-L "$V/prep_runs.py" "$F3L" "$S3L" 0 "$F3L/configs/processing_parameters_20260419_063814.csv"
run prep_runs_F3-H "$V/prep_runs.py" "$F3H" "$S3H" 0 "$F3H/processing_parameters_20260809_150911.csv"
# match_snapshots.py <run log> <every processing_parameters*.csv of the project>; one call per log,
# and the record of a cohort is the calls concatenated in log order.
L=$F2HP/performance_reports/ProcessingLogs
for log in preprocessing_20260328T232002440620_d7b877 preprocessing_20260329T094350735300_0fcbe3 preprocessing_20260329T114406934806_612cba; do
  python3 -I "$V/match_snapshots.py" "$L/$log.log" "$F2HP"/configs/processing_parameters*.csv
done > "$OUT/match_snapshots_F2-H.out" 2>&1
L="$F3L/performance_reports/ProcessingLogs/$S3L"
for log in preprocessing_20260419T063814418153_8ccf04 preprocessing_20260419T071411272406_b66dab; do
  python3 -I "$V/match_snapshots.py" "$L/$log.log" "$F3L"/configs/processing_parameters*.csv
done > "$OUT/match_snapshots_F3-L.out" 2>&1
python3 -I "$V/match_snapshots.py" "$F3H/performance_reports/ProcessingLogs/$S3H/preprocessing_20260809T154154985193_ee56c9.log" \
  "$F3H"/processing_parameters*.csv > "$OUT/match_snapshots_F3-H.out" 2>&1
for c in F2-H F3-L F3-H; do
  if cmp -s "$OUT/match_snapshots_$c.out" "$R/match_snapshots_$c.out"; then v="equals the record"
  else v="DIFFERS from $R/match_snapshots_$c.out"; bad=$((bad + 1)); fi
  echo "match_snapshots_$c: $v"
done
echo "differing: $bad"
[ "$bad" = 0 ]
