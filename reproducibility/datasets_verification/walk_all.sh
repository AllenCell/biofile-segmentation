#!/usr/bin/env bash
# List every walked root with find -printf (type, size, mtime, relative path, link target, inode, link
# count), read-only, at nice 15, 4 roots at a time.
# Writes <listing dir>/<name>.tsv and <listing dir>/index.tsv for build_datasets.py.
# Usage: bash walk_all.sh <listing dir> [roots file]   (default roots file: walk_roots.txt beside this script)
set -u
here="$(cd "$(dirname "$0")" && pwd)"
out="$1"; roots="${2:-$here/walk_roots.txt}"
mkdir -p "$out"
: > "$out/index.tsv"
while IFS= read -r r; do
  [ -z "$r" ] && continue
  n=$(printf '%s' "$r" | sed 's#^/##; s#[/ %]#_#g')
  printf '%s\t%s\n' "$r" "$out/$n.tsv" >> "$out/index.tsv"
done < "$roots"
walk_one() {
  root="${1%%	*}"; listing="${1#*	}"
  nice -n 15 find "$root" -printf '%y\t%s\t%T@\t%P\t%l\t%i\t%n\n' > "$listing.tmp" 2> "$listing.err"
  echo "rc=$?" >> "$listing.err"
  mv "$listing.tmp" "$listing"
}
export -f walk_one
xargs -d '\n' -n1 -P4 bash -c 'walk_one "$0"' < "$out/index.tsv"
