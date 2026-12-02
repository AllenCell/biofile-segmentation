#!/usr/bin/env bash
# Tier 1: rebuild Figure S5 and the membrane perimeter review from the frozen
# figures-repo data and compare every output with the published copy.
#   FIGREPO   checkout of AllenCell/bfs2-paper-figures at FIGREPO_COMMIT (written: .venv, results/)
#   PUBLISHED folder holding the published figures/ files (read only)
# usage: FIGREPO=... PUBLISHED=... bash tier1.sh
set -u
FIGREPO=${FIGREPO:?set FIGREPO to an AllenCell/bfs2-paper-figures checkout at FIGREPO_COMMIT}
PUBLISHED=${PUBLISHED:?set PUBLISHED to the published figures/ folder}
HERE=$(cd "$(dirname "$0")" && pwd)
export CUDA_VISIBLE_DEVICES=""
cd "$FIGREPO" || exit 1
echo "figrepo $(git -C "$FIGREPO" rev-parse HEAD)"
uv sync --frozen --extra images || exit 1
uv run --frozen python -c "import sys, matplotlib, numpy, pandas, skimage, pypdf; print('python', sys.version.split()[0], 'mpl', matplotlib.__version__, 'numpy', numpy.__version__, 'pandas', pandas.__version__, 'skimage', skimage.__version__, 'pypdf', pypdf.__version__)"
uv run --frozen python -c "
from bfs_figures.settings.style import use_crm_style, resolved_family
use_crm_style(strict=True)
import hashlib, matplotlib as mpl
from matplotlib.font_manager import findfont, FontProperties
path = findfont(FontProperties(family=mpl.rcParams['font.family']))
print('font', resolved_family(), path, hashlib.sha256(open(path, 'rb').read()).hexdigest())
"
status=0
for fig in supp-figure-5 membrane-perimeter-review; do
  start=$(date +%s)
  out=$(uv run --frozen bfs-figures "$fig" 2>&1) || { echo "$out"; exit 1; }
  echo "$fig built in $(( $(date +%s) - start )) s"
done
# The build folder that holds supp_figure_5, not the last name in results/ (results/supp_tables sorts after dates).
built=$(ls -d results/*/supp_figure_5 2>/dev/null | sort | tail -1)
[ -n "$built" ] || { echo "no results/*/supp_figure_5 after the build"; exit 1; }
day=$(basename "$(dirname "$built")")
for stem in supp_figure_5 membrane_perimeter_review; do
  for f in "$PUBLISHED"/"$stem".pdf "$PUBLISHED"/"$stem".ai "$PUBLISHED"/"$stem"_page*.pdf; do
    name=$(basename "$f")
    a=$(sha256sum "$f" | cut -c1-64)
    b=$(sha256sum "results/$day/$stem/$name" | cut -c1-64)
    if [ "$a" = "$b" ]; then echo "IDENTICAL $name $a"; else echo "DIFFERENT $name published=$a rebuilt=$b"; status=1; fi
  done
  pairs=()
  for f in "$PUBLISHED"/"$stem".svg "$PUBLISHED"/"$stem"_page*.svg; do
    name=$(basename "$f")
    a=$(sha256sum "$f" | cut -c1-64)
    b=$(sha256sum "results/$day/$stem/$name" | cut -c1-64)
    echo "svg-bytes $([ "$a" = "$b" ] && echo IDENTICAL || echo DIFFERENT) $name published=$a rebuilt=$b"
    pairs+=("$f" "results/$day/$stem/$name")
  done
  uv run --frozen python "$HERE/svg_equal.py" "${pairs[@]}" || status=1
done
exit $status
