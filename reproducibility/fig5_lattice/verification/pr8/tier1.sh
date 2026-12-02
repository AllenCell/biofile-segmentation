#!/usr/bin/env bash
# tier1.sh -- rebuild Figure 5 from the frozen data in a figures-repository checkout and compare it
# with the published files.
#
#   bash tier1.sh <figrepo> <published figures/ dir> [python with pandas]
#
# <figrepo> is a checkout of AllenCell/bfs2-paper-figures at FIGREPO_COMMIT (reproducibility/common/repro_settings.env);
# the build writes results/<today>/figure_5/ inside it. <published> holds figure_5.{pdf,ai,svg}
# from the same commit (its figures/ folder, or another copy). CPU only; no acquisition drive needed.
# The checks run with <figrepo>/.venv/bin/python (the figures repo's own environment, which has
# pandas) unless a third argument names another interpreter.
# The environment is synced with --extra images: Figure 5 does not need scikit-image, but a plain
# `uv sync --frozen` uninstalls it and breaks the Figure 1-4, S2-S6 and abstract builds that share
# the checkout. Local paths are printed as <figrepo>.
# Exit 1 if the PDF/AI bytes differ, the SVG differs beyond timestamp and generated ids, or a
# printed number differs.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
FIG=$(cd "$1" && pwd) PUB=$(cd "$2" && pwd)
PY=${3:-$FIG/.venv/bin/python}
export CUDA_VISIBLE_DEVICES=""
cd "$FIG"
echo "figrepo $(git rev-parse HEAD) dirty=$(git status --porcelain --untracked-files=no | wc -l)"
uv sync --frozen --extra images -q
uv run --frozen --extra images bfs-figures figure-5 | sed "s|$FIG|<figrepo>|g"
OUT=$(ls -d results/*/figure_5 | sort | tail -1)
rc=0
for f in figure_5.pdf figure_5.ai; do
  a=$(sha256sum < "$OUT/$f" | cut -d' ' -f1) b=$(sha256sum < "$PUB/$f" | cut -d' ' -f1)
  if [ "$a" = "$b" ]; then echo "$f BYTE-IDENTICAL $a"; else echo "$f DIFFERS rebuilt=$a published=$b"; rc=1; fi
done
"$PY" -I "$HERE/compare_svg.py" "$OUT/figure_5.svg" "$PUB/figure_5.svg" || rc=1
"$PY" -I "$HERE/check_pr8_numbers.py" "$OUT" | tail -2 || rc=1
exit $rc
