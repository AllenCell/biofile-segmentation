#!/usr/bin/env bash
# watcher_tick.sh — one unattended tick of the /process-datasets watcher.
#
# This is the "durable OS timer" tier of the /process-datasets skill: it runs
# Steps 1->7 headless on the GPU/data host (where bfs, the \\allen mounts, and
# the GPU live), with NO Claude session — so GitHub state goes through
# scripts/github_issue_state.py (REST + GITHUB_TOKEN) instead of the MCP tools,
# and every interactive stop-and-ask is replaced by an auto-skip policy.
#
# REVIEW BEFORE INSTALLING. The skill emits this for you to read; wire it into
# cron / a systemd --user timer yourself. Guard against overlapping ticks with
# flock (a long batch must not let the next tick double-launch):
#
#   0 6 * * * flock -n ~/.bfs-issue-watcher/.lock \
#       ~/.bfs-issue-watcher/watcher_tick.sh >> ~/.bfs-issue-watcher/watcher.log 2>&1
#
# Requires: GITHUB_TOKEN (SSO-authorized PAT, issues:read+write), the bfs CLI on
# PATH, aicsfiles reachable for FMS, and a config.json (see
# scripts/templates/bfs-issue-watcher.config.json).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG="${1:-$HOME/.bfs-issue-watcher/config.json}"
[ -f "$CONFIG" ] || { echo "no config at $CONFIG (copy scripts/templates/bfs-issue-watcher.config.json)"; exit 1; }
: "${GITHUB_TOKEN:?set GITHUB_TOKEN (SSO-authorized PAT) before running the watcher}"

# Export the config's keys as CFG_* shell vars. Every value is shlex.quote()'d,
# so we `source` the generated assignments rather than `eval` a string.
source /dev/stdin < <(python3 - "$CONFIG" <<'PY'
import json, sys, shlex
d = json.load(open(sys.argv[1]))
def emit(k, v): print(f"CFG_{k.upper()}={shlex.quote('' if v is None else str(v))}")  # JSON null -> empty, not "None"
for k in ("repo","label","params_csv","stages","output_root","target","file_types",
          "exclude_channels","variants","state_mode","state_file"):
    emit(k, d.get(k, ""))
emit("skip_done", "1" if d.get("skip_done") else "")
emit("train_enabled", "1" if d.get("training", {}).get("enabled") else "")
t = d.get("training", {})
for k in ("target","compartments","scope","init_nuclei","init_cell","output_dir","gpu_devices"):
    emit("train_"+k, t.get(k, ""))
b = d.get("beaker", {})
for k in ("cluster","budget","workspace","gpu_count","gpu_type","num_nodes",
          "projects_source","zoo_source"):
    emit("beaker_"+k, b.get(k, ""))
a = d.get("auto_skip", {})
for k in ("zero_position","validation_error","missing_role"):
    emit("auto_skip_"+k, a.get(k, "flag"))
PY
)

STATE_FILE="${CFG_STATE_FILE/#\~/$HOME}"
LOG_PREFIX="[watcher $(date -u +%FT%TZ)]"
echo "$LOG_PREFIX start repo=$CFG_REPO label=$CFG_LABEL target=$CFG_TARGET"

# 1. Discover the processable queue (label filter minus already-handled issues).
LIST_ARGS=(list --repo "$CFG_REPO" --label "$CFG_LABEL")
[ -n "$CFG_SKIP_DONE" ] && LIST_ARGS+=(--skip-done)
[ -n "$STATE_FILE" ] && LIST_ARGS+=(--state-file "$STATE_FILE")
QUEUE_JSON="$(python3 "$REPO_ROOT/scripts/github_issue_state.py" "${LIST_ARGS[@]}")"
N=$(python3 -c "import json,sys; print(len(json.load(sys.stdin)))" <<<"$QUEUE_JSON")
echo "$LOG_PREFIX $N processable issue(s)"
[ "$N" -eq 0 ] && { echo "$LOG_PREFIX nothing to do"; exit 0; }

record() {  # record <number> <outcome> <comment>
  [ "$CFG_STATE_MODE" = "local" ] && return 0  # local-only: no label write-back
  python3 "$REPO_ROOT/scripts/github_issue_state.py" record \
    --repo "$CFG_REPO" --number "$1" --outcome "$2" --comment "${3:-}" || \
    echo "$LOG_PREFIX WARN: could not record $2 on #$1"
}

# Apply the configured auto_skip policy for a failure case. 'flag' records
# bfs-failed + a comment; 'skip' drops the issue silently (for shared trackers
# where noisy comments aren't wanted). Usage: policy <case> <number> <comment>.
policy() {  # <case: zero_position|validation_error|missing_role> <number> <comment>
  local var="CFG_AUTO_SKIP_${1^^}"
  if [ "${!var:-flag}" = "skip" ]; then
    echo "$LOG_PREFIX #$2 $1 — auto-skip (silent)"
  else
    echo "$LOG_PREFIX #$2 $1 — auto-skip (flagged)"
    record "$2" "failed" "$3"
  fi
}

# Reduce an issue title to a safe path segment: titles are meant to carry the
# plate barcode, but a raw title with '/' or '..' would escape CFG_OUTPUT_ROOT.
# Slashes become '_' (single segment, so no traversal) and a dots-only result
# (".", "..") is rejected outright.
safe_slug() {
  local s="${1//[^A-Za-z0-9._-]/_}"
  [[ "$s" =~ ^\.+$ ]] && s=""
  printf '%s' "${s:-untitled}"
}

# 2. Process each issue: parse -> filelist -> validate -> batch -> (train) -> record.
python3 -c "import json,sys; [print(i['number'], i['title'], sep='\t') for i in json.load(sys.stdin)]" <<<"$QUEUE_JSON" |
while IFS=$'\t' read -r NUM TITLE; do
  echo "$LOG_PREFIX #$NUM '$TITLE'"
  BODY="$(python3 -c "import json,sys; print(next(i['body'] for i in json.load(open('/dev/stdin')) if i['number']==$NUM))" <<<"$QUEUE_JSON")"
  OUT="$CFG_OUTPUT_ROOT"
  SLUG=$(safe_slug "$TITLE")  # safe directory segment; the real barcode comes from the params filename

  record "$NUM" "claim" ""

  # Build filelists + per-barcode params from FMS (auto-skip on 0 positions).
  FMS_ARGS=(--issue-title "$TITLE" --issue-body "$BODY"
    --file-type "$CFG_FILE_TYPES" --variants "$CFG_VARIANTS"
    --base-params "$CFG_PARAMS_CSV" --output-dir "$OUT/$SLUG")
  [ -n "$CFG_EXCLUDE_CHANNELS" ] && FMS_ARGS+=(--exclude-channel-names "$CFG_EXCLUDE_CHANNELS")
  if ! python3 "$REPO_ROOT/scripts/fms_barcode_filelist.py" "${FMS_ARGS[@]}"; then
    policy zero_position "$NUM" "filelist build failed (0 positions or unresolved barcode)"
    continue
  fi

  PARAMS=$(find "$OUT/$SLUG" -maxdepth 1 -name '*.processing_parameters.csv' | head -1)
  [ -z "$PARAMS" ] && { policy zero_position "$NUM" "no per-barcode params CSV emitted"; continue; }
  BC=$(basename "$PARAMS" .processing_parameters.csv)
  case "$CFG_TARGET" in linux|beaker) VARIANT=linux ;; *) VARIANT=windows ;; esac
  FILELIST="$OUT/$SLUG/$VARIANT/$BC.csv"

  # Pre-flight validation — auto-skip on ERROR (no human to hand-fix headless).
  if ! bfs tune analyze "$PARAMS" --dataset-csv "$FILELIST" --stages "$CFG_STAGES"; then
    policy validation_error "$NUM" "bfs tune analyze reported ERRORs; skipped (fix params and reopen)"
    continue
  fi

  # Process.
  if [ "$CFG_TARGET" = "beaker" ]; then
    SPEC_ARGS=("$PARAMS" "$OUT/$SLUG/beaker/$BC.csv" --stages "$CFG_STAGES"
      --output "$OUT/$SLUG/beaker-spec.yaml")
    [ -n "$CFG_BEAKER_CLUSTER" ] && SPEC_ARGS+=(--cluster "$CFG_BEAKER_CLUSTER")
    [ -n "$CFG_BEAKER_BUDGET" ] && SPEC_ARGS+=(--budget "$CFG_BEAKER_BUDGET")
    [ -n "$CFG_BEAKER_GPU_COUNT" ] && SPEC_ARGS+=(--gpu-count "$CFG_BEAKER_GPU_COUNT")
    [ -n "$CFG_BEAKER_GPU_TYPE" ] && SPEC_ARGS+=(--gpu-type "$CFG_BEAKER_GPU_TYPE")
    [ -n "$CFG_BEAKER_NUM_NODES" ] && SPEC_ARGS+=(--num-nodes "$CFG_BEAKER_NUM_NODES")
    bfs beaker spec "${SPEC_ARGS[@]}" || { record "$NUM" "failed" "beaker spec failed"; continue; }
    echo "$LOG_PREFIX #$NUM beaker spec written (submit separately)"
  else
    if ! bfs batch "$PARAMS" "$FILELIST" --stages "$CFG_STAGES" --output-dir "$OUT/$SLUG" --gpu; then
      record "$NUM" "failed" "bfs batch failed"; continue
    fi
  fi

  # Chain label-free training (Step 6c) when enabled.
  if [ -n "$CFG_TRAIN_ENABLED" ]; then
    TRAIN_ARGS=(--projects "$BC=$OUT/$SLUG" --compartments "$CFG_TRAIN_COMPARTMENTS" \
      --scope "$CFG_TRAIN_SCOPE" --target "$CFG_TRAIN_TARGET" --output-dir "$CFG_TRAIN_OUTPUT_DIR" \
      --params-csv "$PARAMS")
    [ -n "$CFG_TRAIN_INIT_NUCLEI" ] && TRAIN_ARGS+=(--init-nuclei "$CFG_TRAIN_INIT_NUCLEI")
    [ -n "$CFG_TRAIN_INIT_CELL" ] && TRAIN_ARGS+=(--init-cell "$CFG_TRAIN_INIT_CELL")
    [ -n "$CFG_TRAIN_GPU_DEVICES" ] && TRAIN_ARGS+=(--gpu-devices "$CFG_TRAIN_GPU_DEVICES")
    if [ "$CFG_TRAIN_TARGET" = "beaker" ]; then
      [ -n "$CFG_BEAKER_CLUSTER" ] && TRAIN_ARGS+=(--beaker-cluster "$CFG_BEAKER_CLUSTER")
      [ -n "$CFG_BEAKER_BUDGET" ] && TRAIN_ARGS+=(--beaker-budget "$CFG_BEAKER_BUDGET")
      [ -n "$CFG_BEAKER_WORKSPACE" ] && TRAIN_ARGS+=(--beaker-workspace "$CFG_BEAKER_WORKSPACE" --beaker-submit)
      [ -n "$CFG_BEAKER_GPU_COUNT" ] && TRAIN_ARGS+=(--beaker-gpu-count "$CFG_BEAKER_GPU_COUNT")
      [ -n "$CFG_BEAKER_GPU_TYPE" ] && TRAIN_ARGS+=(--beaker-gpu-type "$CFG_BEAKER_GPU_TYPE")
      [ -n "$CFG_BEAKER_PROJECTS_SOURCE" ] && TRAIN_ARGS+=(--beaker-projects-source "$CFG_BEAKER_PROJECTS_SOURCE")
      [ -n "$CFG_BEAKER_ZOO_SOURCE" ] && TRAIN_ARGS+=(--beaker-zoo-source "$CFG_BEAKER_ZOO_SOURCE")
    fi
    python3 "$REPO_ROOT/scripts/labelfree_train.py" "${TRAIN_ARGS[@]}" || \
      echo "$LOG_PREFIX #$NUM WARN: training step failed (processing still succeeded)"
  fi

  record "$NUM" "done" "processed -> $OUT/$SLUG"
  echo "$LOG_PREFIX #$NUM done"
done

echo "$LOG_PREFIX tick complete"
