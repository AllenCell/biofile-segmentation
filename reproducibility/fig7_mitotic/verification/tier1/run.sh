#!/usr/bin/env bash
# Tier 1: rebuild Figure 7, every data version, from the frozen tables committed in the figures repository,
# and compare each PDF (and its .ai copy) with the sha256 recorded in expected.sha256 beside this script.
#   FIGREPO  a checkout of AllenCell/bfs2-paper-figures at FIGREPO_COMMIT (reproducibility/common/repro_settings.env);
#            builds write only to $FIGREPO/results
# expected.sha256 holds the build commit's bytes (the headline is its figures/figure_7.pdf; the 18 data versions
# were rebuilt three times from that commit on 2026-11-16 with the same result). The bytes hold with the Windows
# Arial 7.05 files the guide's README lists; another Arial or sans font gives other bytes.
# CPU only; needs WSL/Linux with uv and the Windows Arial fonts at /mnt/c/Windows/Fonts.
set -euo pipefail
: "${FIGREPO:?set FIGREPO to an AllenCell/bfs2-paper-figures checkout at FIGREPO_COMMIT}"
here=$(cd "$(dirname "$0")" && pwd)
[ -f "$here/expected.sha256" ] || { echo "expected.sha256 is not recorded yet (the guide is in progress)"; exit 2; }
cd "$FIGREPO"
echo "figure repo $(git rev-parse HEAD)  uv.lock $(sha256sum uv.lock | cut -c1-64)"
uv sync --frozen --extra images
start=$(date +%s)
marker=$(mktemp)
CUDA_VISIBLE_DEVICES="" uv run --frozen bfs-figures figure-7 > /dev/null
# the headline PDF this build wrote (never an older results/<date>/ folder)
headline=$(find results -path "*/figure_7/figure_7.pdf" -newer "$marker" | head -1)
[ -n "$headline" ] || { echo "the build wrote no figure_7.pdf"; exit 1; }
day=$(dirname "$headline")
rm -f "$marker"
echo "build seconds: $(( $(date +%s) - start ))  output: $day"
status=0
while read -r expect version; do
  pdf="$day/$version/figure_7.pdf"
  [ "$version" = headline ] && pdf="$day/figure_7.pdf"
  got=$(sha256sum "$pdf" | cut -c1-64)
  ai=$(sha256sum "${pdf%.pdf}.ai" | cut -c1-64)
  verdict=DIFFER
  [ "$got" = "$expect" ] && [ "$ai" = "$got" ] && verdict=BYTE-IDENTICAL
  [ "$verdict" = BYTE-IDENTICAL ] || status=1
  echo "$version rebuilt=$got expected=$expect ai=$ai $verdict"
done < "$here/expected.sha256"
exit $status
