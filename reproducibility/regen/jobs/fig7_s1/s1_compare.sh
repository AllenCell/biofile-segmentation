#!/usr/bin/env bash
# Post step of s1_megaseg (CPU): step 5 of reproducibility/regen_main/s1/bin/run_s1.sh, compare.py against the
# published Figure S1 sources and the frozen figure assets, on the Beaker run's outputs.
#   bash s1_compare.sh <s1_segment's kept local copy> <s1_megaseg's kept local copy>
# Run it through post_checks.sh (OUT). PY: a Python with numpy, scipy, scikit-image, tifffile and imagecodecs.
# compare.py reads /mnt/f/Tom20_str (the published project) and the figures-repo and guide checkouts it names,
# read only; it writes only $OUT/compare/. Its exit status is 0 (run_s1.sh's use, without --strict): the
# differences are in compare.out / differences.tsv, as for the workstation rerun (regen_main/s1/compare/compare.out).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
: "${OUT:?run through post_checks.sh}"
[ $# -eq 2 ] || { echo "usage: $0 <s1 project> <megaseg project>"; exit 2; }
timeout 3600 "${PY:-python3}" "$here/../../../regen_main/s1/compare.py" --rerun "$1" --megaseg "$2" \
  --out "$OUT/compare" --timepoints 1-6 > "$OUT/compare_stdout.txt" 2>&1
tail -3 "$OUT/compare/compare.out"
