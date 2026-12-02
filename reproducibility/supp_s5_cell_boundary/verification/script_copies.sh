#!/usr/bin/env bash
# Check "sha256  copy  <-  original" manifests: the copy beside the manifest and the original it names must both
# hash to the recorded value. Read only.
# usage: bash script_copies.sh <SHA256SUMS> [<SHA256SUMS> ...]
set -u
status=0
for m in "$@"; do
  dir=$(dirname "$m"); n_ok=0; n_bad=0
  while read -r sha copy _arrow orig; do
    case "$sha" in ''|\#*) continue;; esac
    c=$(sha256sum "$dir/$copy" | cut -c1-64)
    o=$(sha256sum "$orig" 2>/dev/null | cut -c1-64)
    if [ "$c" = "$sha" ] && [ "$o" = "$sha" ]; then n_ok=$((n_ok+1))
    else n_bad=$((n_bad+1)); status=1; echo "MISMATCH $m: $copy copy=${c:0:12} original=${o:-absent}"; fi
  done < "$m"
  echo "$m: $n_ok match (copy and original), $n_bad mismatch"
done
echo "exit=$status"
exit $status
