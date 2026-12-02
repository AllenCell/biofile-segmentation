#!/usr/bin/env bash
# Run a route's workstation check and file its output INSIDE the route's delivered VAST run folder, as
# <run folder>\workstation_checks\<label>\ (with its own SHA256SUMS):
#
#   bash post_checks.sh <the delivered run folder, regen.py's {out}> <label> -- <command ...>
#
# <command> writes into $OUT, a new local folder $BFS_REGEN_CHECKS_ROOT/_staging/<run>/workstation_checks/<label>
# (default root $BFS_REPRO_LOCAL_ROOT/regen_checks), never inside the run's own staging copy ({local}), whose
# SHA256SUMS `repro_out.py remove-local` checks. The folder is then delivered with `repro_out.py deliver --dest vast
# --verify-hash`, which refuses a VAST folder that already holds files, copies, and re-reads every copied file's
# sha256, whatever the command's exit status (a check that finds a difference is filed too). Nothing is deleted.
# Exit status: the command's, or the delivery's when that fails.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
. "$here/../../../common/repro_settings.sh"
[ $# -ge 4 ] && [ "$3" = "--" ] || { echo "usage: $0 <run folder> <label> -- <command ...>" >&2; exit 2; }
out=$1 label=$2
shift 3
vast_root=$BFS_REPRO_VAST_ROOT
case $out in
  "$vast_root"\\*) name=${out#"$vast_root"\\} ;;
  *) echo "post_checks: $out is not a run folder under $vast_root" >&2; exit 2 ;;
esac
name="${name//\\//}/workstation_checks/$label"
[[ $label =~ ^[A-Za-z0-9][A-Za-z0-9._+-]*$ ]] || { echo "post_checks: bad label $label" >&2; exit 2; }
[ -n "${BFS_REGEN_CHECKS_ROOT:-}" ] || { repro_need BFS_REPRO_LOCAL_ROOT; BFS_REGEN_CHECKS_ROOT=$BFS_REPRO_LOCAL_ROOT/regen_checks; }
export BFS_REGEN_CHECKS_ROOT BFS_REPRO_LOCAL_ROOT=$BFS_REGEN_CHECKS_ROOT
OUT="$BFS_REPRO_LOCAL_ROOT/_staging/$name"
if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT")" ]; then
  echo "post_checks: $OUT already holds files; not run" >&2
  exit 2
fi
mkdir -p "$OUT"
export OUT
rc=0
"$@" || rc=$?
echo "post_checks: the check exited $rc; filing $OUT"
"${PYTHON:-python3}" "$here/../../../common/repro_out.py" deliver --dest vast --name "$name" --verify-hash "$OUT" || exit $?
exit "$rc"
