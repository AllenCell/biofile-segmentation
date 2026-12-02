#!/usr/bin/env bash
# Tier 1: rebuild Figure 4, the Figure 4G/H enlarged companion and Figure S6 from the frozen
# data committed in the figures repository, and compare with the published files of that commit.
#   FIGREPO     a checkout of AllenCell/bfs2-paper-figures at FIGREPO_COMMIT (reproducibility/common/repro_settings.env);
#               builds write only to $FIGREPO/results
#   FIGREF      the commit whose figures/ are the published bytes (default HEAD of FIGREPO)
# The expected sha256 below are the build commit's published files (also in common/figrepo_published.sha256).
# They hold with the Windows Arial 7.05 files the guide's README lists: another Arial or sans font gives other bytes.
# The two expected sets this script checked before (the earlier figures repository's PR #8 head on 2026-10-27 and
# its main on 2026-11-12) are past checks, recorded in ../../README.md and ../../EVIDENCE.md.
# CPU only; needs WSL/Linux with uv and the Windows Arial fonts at /mnt/c/Windows/Fonts.
set -euo pipefail
: "${FIGREPO:?set FIGREPO to an AllenCell/bfs2-paper-figures checkout at FIGREPO_COMMIT}"
FIGREF=${FIGREF:-HEAD}
here=$(cd "$(dirname "$0")" && pwd)
cd "$FIGREPO"
echo "figure repo $(git rev-parse "$FIGREF")  uv.lock $(sha256sum uv.lock | cut -c1-64)"
uv sync --frozen --extra images            # the 'images' extra provides scikit-image, needed by all three
declare -A EXPECT=(
  [figure_4]=706be4a052313f6d8ed16e3720ab337a58640f2dccd2a3ad61f0460b9537c1f7
  [figure_4_montage]=5699871d0af9024df5c2ca30df5f5e1e25be494920fe104a626814c216e368ae
  [supp_figure_6]=b3283672531d667672a163ac7f8ed0f91e64584a9ccd4e83df07aa882a4ddfcc
)
status=0
for stem in figure_4 figure_4_montage supp_figure_6; do
  start=$(date +%s)
  CUDA_VISIBLE_DEVICES="" uv run --frozen bfs-figures "${stem//_/-}" > /dev/null
  out=$(ls -t results/*/"$stem"/"$stem".pdf | head -1)
  dir=$(dirname "$out")
  pub=$(git show "$FIGREF:figures/$stem.pdf" | sha256sum | cut -c1-64)
  got=$(sha256sum "$out" | cut -c1-64)
  ai=$(sha256sum "$dir/$stem.ai" | cut -c1-64)
  verdict=DIFFER; [ "$got" = "$pub" ] && [ "$got" = "${EXPECT[$stem]}" ] && [ "$ai" = "$got" ] && verdict=BYTE-IDENTICAL
  [ "$verdict" = BYTE-IDENTICAL ] || status=1
  echo "$stem.pdf rebuilt=$got published=$pub expected=${EXPECT[$stem]} ai=$ai $verdict ($(( $(date +%s) - start )) s)"
  git show "$FIGREF:figures/$stem.svg" > "$dir/published_$stem.svg"
  echo -n "$stem.svg raw sha256 rebuilt=$(sha256sum "$dir/$stem.svg" | cut -c1-64); after removing dc:date and random ids: "
  uv run --frozen python -I "$here/normalize_svg.py" "$dir/published_$stem.svg" "$dir/$stem.svg" || status=1
done
exit $status
