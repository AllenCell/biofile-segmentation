#!/usr/bin/env bash
# Compare the Beaker route fig3_rep_s5 (image v2.40.0) with the run of record (republish_v5, BFS main defadd9e6):
# byte identity of the 8 S5 stacks' 64 cell masks and 64 pre-harmonization masks and of every S5 edge-metric
# CSV, then a voxel comparison of two mask pairs (mask_voxels.py). CPU only, read only.
#   BEAKER  the delivery's republish_v5 (default: the local copy of 2026-11-08_fig3_rep_s5_v2.40.0)
#   RECORD  the run of record's republish_v5
#   PY      a Python with numpy and tifffile
# usage: PY=... bash beaker_fig3_rep_s5.sh
set -u
B=${BEAKER:-/mnt/d/BFS_repro/_staging/2026-11-08_fig3_rep_s5_v2.40.0/republish_v5}
D=${RECORD:-/mnt/d/BFS_repro_main_20261027/republish_v5}
PY=${PY:?set PY to a Python with numpy and tifffile}
HERE=$(cd "$(dirname "$0")" && pwd)
export CUDA_VISIBLE_DEVICES=""
STACKS="F3-H-S00 F3-H-S07 F3-H-S13 F3-H-S17 F3-L-S00 F3-L-S08 F3-L-S12 F3-L-S18"
MODELS="cpsam cpsam_v2 cpdino cpdino-vitb"
echo "beaker $B"; echo "record $D"
cat "$B/../beaker/FAILED_ITEMS.tsv" 2>/dev/null | sed 's/^/failed item: /'
for f in cell.tif cell_before_harmonization.tif; do
  same=0; diff=0; miss=0; list=""
  for s in $STACKS; do for m in $MODELS; do for i in raw restored; do
    a="$B/fig3/${s}__${m}__${i}/$f"; b="$D/fig3/${s}__${m}__${i}/$f"
    if [ ! -f "$a" ] || [ ! -f "$b" ]; then miss=$((miss+1)); continue; fi
    if cmp -s "$a" "$b"; then same=$((same+1)); list="$list ${s}/${m}/${i}"; else diff=$((diff+1)); fi
  done; done; done
  echo "masks $f: $same byte-identical, $diff differ, $miss missing${list:+ (identical:$list)}"
done
for sub in matched_benchmark_results matched_benchmark_results_raw_image matched_benchmark_results_preharmonization matched_benchmark_results_shifts; do
  same=0; diff=0; onlyd=0; per=""
  for s in $STACKS; do
    n=0
    while IFS= read -r rel; do
      n=$((n+1))
      if cmp -s "$B/s3s5/$sub/$s/$rel" "$D/s3s5/$sub/$s/$rel"; then same=$((same+1)); else diff=$((diff+1)); fi
    done < <(cd "$B/s3s5/$sub/$s" 2>/dev/null && find . -type f -name '*.csv' | sed 's#^\./##' | sort)
    while IFS= read -r rel; do
      [ -f "$B/s3s5/$sub/$s/$rel" ] || onlyd=$((onlyd+1))
    done < <(cd "$D/s3s5/$sub/$s" 2>/dev/null && find . -type f -name '*.csv' | sed 's#^\./##' | sort)
    per="$per $s:$n"
  done
  echo "$sub: $same byte-identical, $diff differ, $onlyd only in the record; CSVs in the delivery per stack:$per"
done
for c in F3-H-S07__cpdino__restored F3-H-S07__cpsam__raw; do
  echo "voxels $c/cell.tif (delivery vs record):"
  "$PY" -I "$HERE/mask_voxels.py" "$B/fig3/$c/cell.tif" "$D/fig3/$c/cell.tif"
done
