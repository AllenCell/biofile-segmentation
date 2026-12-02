#!/usr/bin/env bash
# Local GPU queue for the 2026-11-07 reproducibility work. One job at a time; a job may use both GPUs, so it starts
# only after BOTH GPUs have been idle (utilization <= 10 % and memory used <= 4096 MiB on each) for IDLE_CHECKS
# consecutive checks 60 s apart, so a gap between another session's jobs does not count as idle.
# jobs.tsv: name<TAB>command, re-read before every start; '#' lines are ignored. A name in done.txt or failed.txt is
# not started again. PAUSE holds new starts; STOP exits (after the running job, which is never killed).
# Every event goes to queue_log.tsv; each job's output to logs/<name>.log.
set -uo pipefail
Q=$(cd "$(dirname "$0")" && pwd)
IDLE_CHECKS=${IDLE_CHECKS:-5}
log() { printf '%s\t%s\n' "$(date '+%F %T')" "$*" >> "$Q/queue_log.tsv"; }
gpus_idle() {
  nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits \
    | awk -F', *' 'NF < 2 || $1 > 10 || $2 > 4096 {busy = 1} END {exit busy || NR < 2}'
}
wait_idle() {
  local n=0
  while [ $n -lt "$IDLE_CHECKS" ]; do
    [ -e "$Q/STOP" ] && return 1
    if [ ! -e "$Q/PAUSE" ] && gpus_idle; then n=$((n + 1)); else n=0; fi
    [ $n -lt "$IDLE_CHECKS" ] && sleep 60
  done
  return 0  # the loop's last test is false once n reaches IDLE_CHECKS; without this, success read as STOP (09:49)
}
touch "$Q/done.txt" "$Q/failed.txt"
log queue_start "idle_checks=$IDLE_CHECKS"
while :; do
  [ -e "$Q/STOP" ] && { log queue_exit STOP; exit 0; }
  next=$(grep -v '^#' "$Q/jobs.tsv" | cut -f1 | grep -vxF -f <(cat "$Q/done.txt" "$Q/failed.txt"; echo __none__) | head -1)
  [ -z "$next" ] && { log queue_exit "all done"; exit 0; }
  log waiting "$next"
  wait_idle || { log queue_exit STOP; exit 0; }
  cmd=$(awk -F'\t' -v n="$next" '$1 == n {print $2; exit}' "$Q/jobs.tsv")
  log start "$next" "$(nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader | tr '\n' ';')"
  bash -c "$cmd" > "$Q/logs/$next.log" 2>&1
  rc=$?
  log end "$next" "rc=$rc"
  if [ $rc -eq 0 ]; then echo "$next" >> "$Q/done.txt"; else echo "$next" >> "$Q/failed.txt"; fi
done
