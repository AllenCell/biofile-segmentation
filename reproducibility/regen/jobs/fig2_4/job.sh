# Figures 2-4, S2-S6 republish on Beaker: the body of one job (beaker_run.py plan --script; embedded in job.sh).
#
# Env set by the job: DATA (/data/<run>), JOB (node scratch), PROJ (the delivered project, on node scratch), OUT,
# STAGES (this plan's --stages values, space separated). Each value is <kind>:<route>, and the job runs every item
# of cases/<route>.txt with the run of record's own harness (vendored in v5/, byte for byte):
#   fig2   republish_v5/fig2/scripts/regen_case.py, one process per case (as jobs/fig2.jobs)
#   fig3   tools/build_engine_v5.py for the five engines, pin_engines_v5.py, then tools/republish_case.py per case
#   fig4   bin/republish_worker.py per line (as bin/run_line.sh)
#   s3s5   run_matched_benchmark.py (A restored image, B raw image, C pre-harmonization offsets) and shift_one.py
#          (the S5 edge ceiling, GPU), with the published job lines' arguments (jobs/s3s5.jobs, s5retry.jobs)
#
# Paths. The harnesses, the case tables, the published receipts and project.json files name workstation paths
# (/mnt/f/..., /mnt/c/..., F:/... through their own local()): inside this container those are only names. Every
# file a route reads was uploaded from the VAST archive with --upload-tree to $DATA/inputs/vast/<its archive path>
# (lists/<route>.txt), and is linked here at the path the harnesses name it by (lists/harness_paths.tsv), so they
# run unchanged; an input that is not there stops the job. The run of record wrote to
# /mnt/d/BFS_repro_main_20261027/republish_v5/<fig>/; here that folder
# links each <fig> to $PROJ/republish_v5/<fig> (delivered) and engines/ to $JOB/engines (TensorRT plans: not
# delivered; kept in $DATA/engines_cache for the next route of the chain, so every case of a chain loads the same
# plan). No symlink is left in $PROJ.
#
# Items are idempotent (each harness skips a case whose DONE exists), so a chain's later routes and a retry start
# where the last one stopped. A failing item is recorded in $PROJ/beaker/items_<route>.tsv and the job goes on; the
# job fails (exit 4) only when every item of a stage value failed, or when the setup fails.
set -euo pipefail
H="$JOB/fig2_4"
VAST_INPUTS="$DATA/inputs/vast"
R5=/mnt/d/BFS_repro_main_20261027/republish_v5
REC="$PROJ/beaker"
PY=/app/.venv/bin/python
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
log() { echo "[fig2_4 $(date -u +%FT%TZ)] $*"; }
# Only ever in a fresh container: on the workstation these paths are the run of record and a figures checkout.
for p in /mnt/d/BFS_repro_main_20261027 /home/derekt/bfs_wt; do
  [ -e "$p" ] && { echo "refused: $p exists, so this is not a fresh job container"; exit 2; }
done
[ -n "${DATA:-}" ] && [ -n "${JOB:-}" ] && [ -n "${PROJ:-}" ] || { echo "refused: DATA, JOB and PROJ must be set"; exit 2; }

mkdir -p "$H" "$REC" "$JOB/engines"
cp -a "$DATA/inputs/fig2_4/." "$H/"
nvidia-smi --query-gpu=index,name,uuid,memory.total,driver_version --format=csv,noheader | sed 's/^/gpu: /' || true

# 1. every input of this plan's routes and of the chain's earlier routes (uploaded by their plans into the same run
#    folder) at the path the harnesses read it from; a missing one is an error, and a later route's list is not read
"$PY" "$H/shim.py" link-inputs "$H" "$VAST_INPUTS" $STAGES || { echo "refused: inputs missing (see above)"; exit 2; }
log "linked the uploaded inputs at the paths the harnesses name"

# 2. the run of record's output folder: delivered figure folders, node-local engines
mkdir -p "$R5"
for sub in fig2 fig3 fig4 s3s5; do
  mkdir -p "$PROJ/republish_v5/$sub"
  ln -sfn "$PROJ/republish_v5/$sub" "$R5/$sub"
done
ln -sfn "$JOB/engines" "$R5/engines"
# the vendored harness and tables beside the outputs, as on the workstation (never over a previous route's files)
(cd "$H/v5" && find . -type f ! -name SHA256SUMS ! -path './figrepo_scripts/*' -print0 | while IFS= read -r -d '' f; do
  [ -e "$PROJ/republish_v5/$f" ] || { mkdir -p "$PROJ/republish_v5/$(dirname "$f")"; cp -a "$f" "$PROJ/republish_v5/$f"; }
done)
cp "$H/v5/SHA256SUMS" "$REC/vendored_SHA256SUMS"
mkdir -p /home/derekt/bfs_wt/figures-review/scripts   # shift_one.py loads the ceiling script from that checkout
cp "$H/v5/figrepo_scripts/boundary_alignment_shift_ceiling.py" /home/derekt/bfs_wt/figures-review/scripts/
if [ -d "$DATA/engines_cache" ]; then
  cp -a "$DATA/engines_cache/." "$JOB/engines/"
  log "engines from the chain's earlier routes: $(find "$JOB/engines" -name '*.plan' | wc -l) plans"
fi
(cd /app && "$PY" "$H/shim.py" image-info > "$REC/image_$(date -u +%Y%m%dT%H%M%SZ).json")

record() {  # <route> <item> <rc> <seconds>
  printf '%s\t%s\t%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "$2" "$3" "$4" "$(hostname)" >> "$REC/items_$1.tsv"
}

run_fig2() {
  local route=$1 case d t0 rc
  (cd /app && "$PY" "$H/shim.py" fig2-prep "$H/cases/$route.txt" "$REC/fig2_inputs_$route.tsv")
  while IFS= read -r case <&3; do
    d="$R5/fig2/$case"
    [ -f "$d/DONE" ] && continue
    mkdir -p "$d"
    t0=$(date +%s); rc=0
    (cd /app && PYTHONPATH=/app "$PY" "$R5/fig2/scripts/regen_case.py" --tree /app --cases "$R5/fig2/cases_beaker.csv" \
      --case-id "$case" --out "$d" --engines "$R5/engines" --set seg_roi_extend_dim_edges=False >> "$d/run.log" 2>&1) || rc=$?
    [ -f "$d/DONE" ] || [ "$rc" -ne 0 ] || rc=99
    record "$route" "$case" "$rc" $(( $(date +%s) - t0 ))
    log "fig2 $case rc=$rc"
  done 3< "$H/cases/$route.txt"   # fd 3: the harnesses never see the list on stdin
}

run_fig3() {
  local route=$1 case role t0 rc
  for role in nuclei cell:cpsam cell:cpsam_v2 cell:cpdino cell:cpdino-vitb; do   # builds once per chain, then loads
    (cd /app && PYTHONPATH=/app "$PY" "$H/shim.py" fig3-build "$role") >> "$REC/fig3_engines.log" 2>&1
  done
  (cd /app && PYTHONPATH=/app "$PY" "$H/shim.py" fig3-pin "$REC/fig3_engines_pins.log") >> "$REC/fig3_engines.log" 2>&1
  while IFS= read -r case <&3; do
    [ -e "$R5/fig3/$case/DONE" ] && continue
    mkdir -p "$R5/fig3/$case"
    t0=$(date +%s); rc=0
    (cd /app && PYTHONPATH=/app "$PY" "$H/shim.py" fig3-case "$case" >> "$R5/fig3/$case/run.log" 2>&1) || rc=$?
    [ -e "$R5/fig3/$case/DONE" ] || [ "$rc" -ne 0 ] || rc=99
    record "$route" "$case" "$rc" $(( $(date +%s) - t0 ))
    log "fig3 $case rc=$rc"
  done 3< "$H/cases/$route.txt"   # fd 3: the harnesses never see the list on stdin
}

run_fig4() {
  local route=$1 line d t0 rc
  while IFS= read -r line <&3; do
    d="$R5/fig4/$line"
    [ -e "$d/DONE" ] && continue
    [ -f "$d/case.json" ] || { record "$route" "$line" 2 0; continue; }
    t0=$(date +%s); rc=0
    (cd /app && OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 F4_TREE=/app \
      PYTHONPATH="/app:$R5/fig4/bin/workers:$R5/fig4/bin" "$PY" "$H/shim.py" fig4-line --case "$d/case.json" \
      --root "$d" --tree /app --engines "$R5/engines" --gpu 0 >> "$d/run.log" 2>&1) || rc=$?
    "$PY" "$H/shim.py" strip-links "$d" >> "$d/run.log" 2>&1 || rc=98   # engine_root/<sub> -> shared engines
    [ -e "$d/DONE" ] || [ "$rc" -ne 0 ] || rc=99
    record "$route" "$line" "$rc" $(( $(date +%s) - t0 ))
    log "fig4 $line rc=$rc"
  done 3< "$H/cases/$route.txt"   # fd 3: the harnesses never see the list on stdin
}

run_s3s5() {
  local route=$1 kind stack models id fig n="$R5/s3s5" t0 rc
  local code=/mnt/f/seg_boundary_alignment_score/optimized
  local common=(--gpu --dtype float32 --min-free-gb 60 --search-um 1.5)
  mkdir -p "$n/done" "$n/logs"
  while read -r kind stack models <&3; do
    case "$stack" in F2-*) fig=S3 ;; *) fig=S5 ;; esac
    id="${fig}_${kind}_${stack}"
    if [ "$kind" = shift ] && [ -n "$models" ]; then
      case "$models" in cpsam_raw*) id="${id}a" ;; *) id="${id}b" ;; esac
    fi
    [ -e "$n/done/$id" ] && continue
    t0=$(date +%s); rc=0
    (
      cd /tmp
      "$PY" -c "import sys,numpy,scipy,skimage,cupy;print('python',sys.version.split()[0],'numpy',numpy.__version__,'scipy',scipy.__version__,'skimage',skimage.__version__,'cupy',cupy.__version__)"
      case "$kind" in
        A) "$PY" -u "$code/run_matched_benchmark.py" "$n/optimized/manifest.json" "$n/matched_benchmark_results" "${common[@]}" --stacks "$stack" ;;
        B) "$PY" -u "$code/run_matched_benchmark.py" "$n/optimized/manifest.json" "$n/matched_benchmark_results_raw_image" "${common[@]}" --image raw --inputs raw --stacks "$stack" ;;
        C) "$PY" -u "$code/run_matched_benchmark.py" "$n/optimized/manifest_preharmonization.json" "$n/matched_benchmark_results_preharmonization" "${common[@]}" --offsets-only --stacks "$stack" ;;
        shift)
          if [ -n "$models" ]; then BA_GPU_CAP_GB=32 BA_MODELS="$models" "$PY" -u "$n/shift_one.py" "$stack" 1
          else BA_GPU_CAP_GB=22 "$PY" -u "$n/shift_one.py" "$stack" 1; fi ;;
        *) echo "unknown item $kind"; exit 2 ;;
      esac
    ) >> "$n/logs/$id.log" 2>&1 && touch "$n/done/$id" || rc=$?
    record "$route" "$id" "$rc" $(( $(date +%s) - t0 ))
    log "s3s5 $id rc=$rc"
  done 3< "$H/cases/$route.txt"   # fd 3: the harnesses never see the list on stdin
}

status=0
for token in $STAGES; do
  kind=${token%%:*}; route=${token#*:}
  [ -f "$H/cases/$route.txt" ] || { echo "no case list for $token"; exit 2; }
  log "stage $kind: $(wc -l < "$H/cases/$route.txt") items of $route"
  "run_$kind" "$route"
  ok=$(awk -F'\t' '$3 == 0' "$REC/items_$route.tsv" 2>/dev/null | wc -l)
  bad=$(awk -F'\t' '$3 != 0' "$REC/items_$route.tsv" 2>/dev/null | wc -l)
  log "stage $kind $route: $ok items ran clean, $bad failed (beaker/items_$route.tsv)"
  if [ "$bad" -gt 0 ]; then
    awk -F'\t' -v r="$route" '$3 != 0 {print r "\t" $2 "\t" $3}' "$REC/items_$route.tsv" >> "$REC/FAILED_ITEMS.tsv"
    [ "$ok" -eq 0 ] && status=4
  fi
done

# TensorRT plans for the chain's next route (the run's own storage folder, deleted with it), their record here
mkdir -p "$DATA/engines_cache"
cp -a --update=none "$JOB/engines/." "$DATA/engines_cache/"
"$PY" "$H/shim.py" engines-record "$JOB/engines" "$PROJ/republish_v5/engines_record" >> "$REC/engines_record.log" 2>&1
"$PY" "$H/shim.py" strip-links "$PROJ" >> "$REC/strip_links.log" 2>&1   # nothing may be delivered as a link
log "done, status $status"
exit "$status"
