#!/usr/bin/env bash
# tier1.sh -- rebuild Figure S7 from the frozen tables in a figures-repository checkout and compare it
# with the published files.
#
#   bash tier1.sh <figrepo> <published figures/ dir>
#
# <figrepo> is a checkout of AllenCell/bfs2-paper-figures at FIGREPO_COMMIT (reproducibility/common/repro_settings.env);
# the build writes results/<today>/supp_figure_7/ inside it. CPU only; no CTC data needed.
# The environment is synced with --extra images: S7 does not need scikit-image, but a plain
# `uv sync --frozen` uninstalls it and breaks the Figure 1-4, S2-S6 and abstract builds that share
# the checkout. Local paths are printed as <figrepo>.
# Exit 1 if the PDF/AI bytes differ or the SVG differs beyond timestamp and generated ids.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SVG=$HERE/../../../fig5_lattice/verification/pr8/compare_svg.py
FIG=$(cd "$1" && pwd) PUB=$(cd "$2" && pwd)
export CUDA_VISIBLE_DEVICES=""
cd "$FIG"
echo "figrepo $(git rev-parse HEAD) dirty=$(git status --porcelain --untracked-files=no | wc -l)"
uv sync --frozen --extra images -q
uv run --frozen --extra images bfs-figures supp-figure-7 | sed "s|$FIG|<figrepo>|g"
OUT=$(ls -d results/*/supp_figure_7 | sort | tail -1)
rc=0
for f in supp_figure_7.pdf supp_figure_7.ai; do
  a=$(sha256sum < "$OUT/$f" | cut -d' ' -f1) b=$(sha256sum < "$PUB/$f" | cut -d' ' -f1)
  if [ "$a" = "$b" ]; then echo "$f BYTE-IDENTICAL $a"; else echo "$f DIFFERS rebuilt=$a published=$b"; rc=1; fi
done
"$FIG/.venv/bin/python" -I "$SVG" "$OUT/supp_figure_7.svg" "$PUB/supp_figure_7.svg" || rc=1
exit $rc
