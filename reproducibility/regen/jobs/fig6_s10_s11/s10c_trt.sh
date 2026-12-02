# Figure S10 C (TensorRT rebuild reproducibility) inside the Beaker job (beaker_run.py plan --script).
# The 2026-10-13 arms (D:\BFS2_Projects\Project_Liberali_Organoid\sweeps\repro_{dntest,segtest}\<arm>), each one
# `bfs batch` of its own published CSV (performance/paper_params/s10c/; the plan rewrote paths) on Liberali T1-T3,
# differing only in the state of its TensorRT cache folder when it starts:
#   STAGES=preprocess (denoise arms a-g, Cellpose 3 denoise_cyto3 TensorRT fp16):
#     a  empty cache A: a fresh build (saves the plan and its .timing)      [10-13: a saved engine, engine_orig]
#     b  cache A again: the same saved engine                               -> vs a "Same saved engine": 0 voxels
#     c  empty cache C: a fresh build                                       -> vs a "Fresh engine"
#     d  empty cache D: a fresh build                                       -> vs c "Fresh engine"
#     e  cache E holding only d's .timing: the build replays it             -> vs d "Timing-cache replay": 0
#     f  the same, cache F                                                  -> vs d "Timing-cache replay": 0
#     g  the same, cache G                                                  -> vs d "Strict cache replay": 0
#   STAGES=segment (segmentation arms s1-s4, built-in cpsam TensorRT fp16, the 3 published input frames):
#     s1 empty cache: a fresh build [10-13: a cached engine]; s2 empty cache: a fresh build (vs s1 "Fresh engine");
#     s3, s4 caches holding only s2's .timing (vs s2 "Timing-cache replay" / "Strict cache replay": 0)
# On main a saved timing cache is always replayed strictly (bfs2/utils/trt_cache.py: ERROR_ON_TIMING_CACHE_MISS;
# a miss or a cache from another GPU logs a warning and times afresh), so g and s4 repeat e and s3: the 10-13 code
# (PR #834 before merge) had a strict and a lenient replay. The log line "Building with the saved TensorRT timing
# cache" must appear in the segmentation replay arms s3 and s4 (as the published staging script requires; the denoise
# engine is built in the Cellpose 3 subprocess, whose log the 10-13 run.log files do not carry either, so for e-g the
# count is only recorded) and in no fresh or saved-engine arm; the job stops otherwise.
# Outputs: $PROJ/s10c/repro_{dntest,segtest}/<arm>/{run.log, configs/, the arm's output frames,
# engine.sha256 (plan and .timing hashes), *.timing}. Engine plans stay on the node (600 MB each for cpsam).
set -euo pipefail
ENG="$JOB/s10c_engines"
case "$STAGES" in
  preprocess) group=repro_dntest; arms="a b c d e f g"
              outdir=preprocessed/FixedOffsetCorrected_Denoised_Crop ;;
  segment)    group=repro_segtest; arms="s1 s2 s3 s4"
              outdir=segmented/FixedOffsetCorrected_Crop_3d_flows ;;
  *) echo "s10c_trt.sh: STAGES must be preprocess or segment, not '$STAGES'"; exit 2 ;;
esac
cache_of() {  # the arm's cache folder, and which arm's .timing it starts from (empty: none)
  case "$1" in
    a|b) echo "A -" ;; c) echo "C -" ;; d) echo "D -" ;; e) echo "E D" ;; f) echo "F D" ;; g) echo "G D" ;;
    s1) echo "S1 -" ;; s2) echo "S2 -" ;; s3) echo "S3 S2" ;; s4) echo "S4 S2" ;;
  esac
}
replay_arm() { case "$1" in e|f|g|s3|s4) return 0 ;; *) return 1 ;; esac; }
must_log_replay() { case "$1" in s3|s4) return 0 ;; *) return 1 ;; esac; }
for arm in $arms; do
  read -r cache from <<< "$(cache_of "$arm")"
  P="$JOB/s10c_projects/$arm"
  O="$PROJ/s10c/$group/$arm"
  mkdir -p "$P/configs" "$P/paths_csv" "$O" "$ENG/$cache"
  if [ "$from" != - ] && [ -z "$(ls -A "$ENG/$cache")" ]; then
    find "$ENG/$from" -name '*.timing' -printf '%P\n' | while read -r rel; do
      mkdir -p "$(dirname "$ENG/$cache/$rel")"; cp "$ENG/$from/$rel" "$ENG/$cache/$rel"; done
    echo "$arm: cache $cache starts from $from's timing cache: $(find "$ENG/$cache" -name '*.timing' | wc -l) file(s), no plan"
  fi
  # the plan's CSV and file list with this arm's project folder and cache folder; nothing else changes
  python - "$CSV" "$P/configs/processing_parameters.csv" "$P" "$ENG/$cache" <<'S10C_PY'
import csv, sys
src, dst, proj, cache = sys.argv[1:]
rows = list(csv.reader(open(src, newline="", encoding="utf-8")))
new = {"project_root": proj, "raw": f"{proj}/paths_csv/file_list.csv", "file_list_csv": f"{proj}/paths_csv/file_list.csv"}
for r in rows:
    if r and r[0] in new and r[1]:
        r[1] = new[r[0]]
    if r and r[0] == "denoise_trt_cache_dir" and r[1]:
        r[1] = f"{cache}/denoise"
with open(dst, "w", newline="", encoding="utf-8") as f:
    csv.writer(f, lineterminator="\n").writerows(rows)
S10C_PY
  cp "$FILELIST" "$P/paths_csv/file_list.csv"
  [ -d "$PROJ/preprocessed" ] && cp -a "$PROJ/preprocessed" "$P/"   # segment arms: the 3 published input frames
  echo "== $arm: bfs batch --stages $STAGES (cache $cache)"
  set +e
  BFS2_TRT_CACHE_DIR="$ENG/$cache" bfs batch "$P/configs/processing_parameters.csv" "$P/paths_csv/file_list.csv" \
    --stages "$STAGES" --output-dir "$P" $BATCH_ARGS > "$O/run.log" 2>&1
  rc=$?
  set -e
  tail -n 2 "$O/run.log"
  cp -a "$P/configs" "$O/"
  mkdir -p "$O/$outdir"
  cp -a "$P/$outdir/." "$O/$outdir/"
  (cd "$ENG/$cache" && find . -type f \( -name '*.plan' -o -name '*.timing' \) -print0 | sort -z | xargs -0 -r sha256sum) > "$O/engine.sha256"
  find "$ENG/$cache" -name '*.timing' -exec cp {} "$O/" \;
  n=$(find "$O/$outdir" -name "*_T000[123]*.tif" | wc -l)
  replayed=$(sed 's/\x1b\[[0-9;]*m//g' "$O/run.log" | grep -c "Building with the saved TensorRT timing cache" || true)
  echo "$arm: rc=$rc, $n output frames, timing-cache replays logged: $replayed"
  cat "$O/engine.sha256"
  [ "$rc" -eq 0 ] && [ "$n" -ge 3 ] || { echo "$arm FAILED"; exit 6; }
  if must_log_replay "$arm"; then [ "$replayed" -ge 1 ] || { echo "$arm: no timing-cache replay logged"; exit 7; }
  elif ! replay_arm "$arm"; then
    [ "$replayed" -eq 0 ] || { echo "$arm: a replay was logged in a fresh or saved-engine arm"; exit 7; }; fi
done
