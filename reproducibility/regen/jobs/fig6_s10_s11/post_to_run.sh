#!/bin/bash
# A route's workstation check (a regen.py `post` command), written into the route's delivered run folder:
#   post_to_run.sh <the route's {local}> <subfolder> <command ...>
# runs <command> (every argument @OUT@ replaced by that folder) with OUT set to a new, empty folder $BFS_REPRO_LOCAL_ROOT/_posts/<run folder name>/<subfolder>
# (the run folder name is the last component of {local}, the staging copy collect delivered from), then delivers
# OUT to <run folder>/<subfolder> on VAST (POST_DEST=local: under $BFS_REPRO_LOCAL_ROOT, for a dry run) with
# repro_out.py deliver --verify-hash, which refuses a target that already holds files. The route's own delivered
# files and its staging copy are not touched (its SHA256SUMS does not list the subfolder; the subfolder has its own).
# OUT keeps the command's output (post.log) and exit code (post_exit_code.txt) even when it fails. A symlink the
# command left in OUT is listed in LINKS.tsv and removed from OUT before the delivery, which copies no links.
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../../.." && pwd)
local_copy=${1:?usage: post_to_run.sh <route local copy> <subfolder> <command ...>}
sub=${2:?subfolder}
shift 2
name="$(basename "$local_copy")/$sub"
. "$(dirname "${BASH_SOURCE[0]}")/../../../common/repro_settings.sh"
repro_need BFS_REPRO_LOCAL_ROOT
root=$BFS_REPRO_LOCAL_ROOT
OUT="$root/_posts/$name"
if [ -e "$OUT" ] && [ -n "$(ls -A "$OUT")" ]; then echo "post_to_run: $OUT already holds files; not running"; exit 3; fi
mkdir -p "$OUT"
export OUT
echo "post_to_run: OUT=$OUT -> ${POST_DEST:-vast}:$name"
cmd=()
for x in "$@"; do cmd+=("${x//@OUT@/$OUT}"); done
"${cmd[@]}" 2>&1 | tee "$OUT/post.log"
rc=${PIPESTATUS[0]}
echo "$rc" > "$OUT/post_exit_code.txt"
links=$(find "$OUT" -type l)
if [ -n "$links" ]; then
  printf 'link\ttarget\n' > "$OUT/LINKS.tsv"
  while IFS= read -r l; do printf '%s\t%s\n' "${l#"$OUT"/}" "$(readlink "$l")" >> "$OUT/LINKS.tsv"; rm "$l"; done <<< "$links"
fi
python3 -I "$repo/reproducibility/common/repro_out.py" deliver --dest "${POST_DEST:-vast}" --name "$name" --verify-hash "$OUT"
deliver_rc=$?
[ "$deliver_rc" -eq 0 ] || { echo "post_to_run: delivery of $OUT failed ($deliver_rc); the local folder is kept"; exit 4; }
exit "$rc"
