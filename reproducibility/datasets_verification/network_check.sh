#!/usr/bin/env bash
# Stat every network (\\allen) path in network_paths.txt from Windows, probe the deepest existing folder of
# any missing one, and HEAD the Allen FMS S3 object for every proj0 path. Read-only.
# Usage: bash network_check.sh <output folder>   (or SCRATCH=<output folder> bash network_check.sh)
#   in WSL with powershell.exe on PATH. Writes <output folder>/network_stat.tsv, never beside this script: the
#   network_stat.tsv here is the recorded result. Then compares the new table with that record and exits 1 if
#   they differ (diff in <output folder>/network_stat.diff).
set -u
out=${1:-${SCRATCH:-}}
[ -n "$out" ] || { echo "usage: bash network_check.sh <output folder>  (or set SCRATCH)" >&2; exit 2; }
mkdir -p "$out" || exit 1
out=$(cd "$out" && pwd)
here="$(cd "$(dirname "$0")" && pwd)"
cd "$here"
win() { wslpath -w "$1"; }
stat_out=$(powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$(win stat_unc.ps1)" -ListFile "$(win network_paths.txt)" | tr -d '\r')
probe_out=$(powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$(win probe_unc.ps1)" -ListFile "$(win network_paths.txt)" | tr -d '\r')
{
  printf 'path\tstate\tsize_bytes\tlast_modified_utc\tmethod\tnote\n'
  while IFS=$'\t' read -r p kind size when; do
    [ -z "$p" ] && continue
    case "$kind" in
      file) printf '%s\tfile\t%s\t%s\tpowershell Get-Item (Windows account of this workstation)\t\n' "$p" "$size" "$when" ;;
      *) deep=$(printf '%s\n' "$probe_out" | P="$p" awk -F'\t' '$1==ENVIRON["P"] {sub("deepest_existing=","",$2); sub("entries=","",$3); print $2 " (lists " $3 " entries)"}')
         printf '%s\tnot found\t\t\tpowershell Get-Item\tdeepest existing folder: %s\n' "$p" "$deep" ;;
    esac
    case "$p" in
      '\\allen\programs\allencell\data\proj0\'*)
        key=${p#\\\\allen\\programs\\allencell\\data\\proj0\\}; key=${key//\\//}
        url="https://s3.us-west-2.amazonaws.com/production.files.allencell.org/$key"
        hdr=$(curl -sI --max-time 30 "$url" | tr -d '\r')
        code=$(printf '%s\n' "$hdr" | awk 'NR==1{print $2}')
        len=$(printf '%s\n' "$hdr" | awk -F': ' 'tolower($1)=="content-length"{print $2}')
        lm=$(printf '%s\n' "$hdr" | awk -F': ' 'tolower($1)=="last-modified"{print $2}')
        rep=$(printf '%s\n' "$hdr" | awk -F': ' 'tolower($1)=="x-amz-replication-status"{print $2}')
        if [ "$code" = 200 ]; then st=file; else st="not found (HTTP $code)"; fi
        printf '%s\t%s\t%s\t%s\tcurl -I (S3 HEAD)\treplication-status %s\n' "$url" "$st" "$len" "$lm" "$rep" ;;
    esac
  done <<< "$stat_out"
} > "$out/network_stat.tsv"
if diff "$here/network_stat.tsv" "$out/network_stat.tsv" > "$out/network_stat.diff"; then
  echo "network_stat.tsv equals the record ($out/network_stat.tsv)"
else
  echo "network_stat.tsv DIFFERS from the record: $(grep -c '^[<>]' "$out/network_stat.diff") lines (see $out/network_stat.diff)"
  exit 1
fi
