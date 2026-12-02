# Table S3 / Figure 5 tracking reruns inside the Beaker job (beaker_run.py plan --script; route tableS3_cases in
# ../../routes/fig1_5_s7.yaml). Env from the job: DATA JOB PROJ OUT (and CSV FILELIST STAGES BATCH_ARGS, unused:
# the plan's CSV is only a record here; each case builds its own CSV from the uploaded source CSVs).
# Runs tables3_cases.py (uploaded as inputs/tables3_cases.py): `check` hashes every input against its pin once, then
# the five cases of republish_v5/tables3 one after another, each into $PROJ/tables3/<case>/ with its own log.
# T3_5 (the Figure 5 commit 8ec5ffe75, uploaded as inputs/tree_8ec5ffe75) imports bfs2 from that tree. A failing
# main case (T3_1-T3_4) fails the job; a failing control is recorded in its receipt and in tables3/SUMMARY.tsv.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg   # never write __pycache__ into /data inputs
W="$DATA/inputs/tables3_cases.py"
mkdir -p "$PROJ/tables3"
python "$W" check 2>&1 | tee "$PROJ/tables3/input_check.log"
printf 'case\texit\tseconds\n' > "$PROJ/tables3/SUMMARY.tsv"
fail=0
for c in T3_1_rejoin_fix_main T3_2_merge_fix_main T3_3_rerun_track_main T3_4_original_pubmasks_main \
         T3_5_ctl_rejoin_fix_8ec5ffe75; do
  t0=$(date +%s); rc=0
  if [ "$c" = T3_5_ctl_rejoin_fix_8ec5ffe75 ]; then
    PYTHONPATH="$DATA/inputs/tree_8ec5ffe75" python "$W" run "$c" > "$PROJ/tables3/$c.run.log" 2>&1 || rc=$?
  else
    python "$W" run "$c" > "$PROJ/tables3/$c.run.log" 2>&1 || rc=$?
  fi
  printf '%s\t%s\t%s\n' "$c" "$rc" "$(( $(date +%s) - t0 ))" >> "$PROJ/tables3/SUMMARY.tsv"
  echo "case $c exit $rc"; tail -n 3 "$PROJ/tables3/$c.run.log"
  if [ "$rc" -ne 0 ] && [ "$c" != T3_5_ctl_rejoin_fix_8ec5ffe75 ]; then fail=1; fi
done
cat "$PROJ/tables3/SUMMARY.tsv"
exit "$fail"
