#!/bin/bash
# Tier 1 for Figure 2, Figure S2 and Figure S3: rebuild from the frozen data in a
# figures-repository checkout and compare with the published files.
#
#   FIGREPO=<AllenCell/bfs2-paper-figures checkout at FIGREPO_COMMIT>   (required)
#   PUBLISHED=<folder holding the published figure files> (default: $FIGREPO/figures)
#
# Writes only $FIGREPO/.venv and $FIGREPO/results/<today>/. Needs no GPU, no
# acquisition drive and no network after `uv sync`. Exit status 1 if any PDF
# differs or any SVG differs after svg_normalize.py.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
cd "${FIGREPO:?set FIGREPO to an AllenCell/bfs2-paper-figures checkout at FIGREPO_COMMIT}" || exit 1
PUB=${PUBLISHED:-$FIGREPO/figures}
export CUDA_VISIBLE_DEVICES=""
echo "figrepo $(git rev-parse HEAD) dirty-lines $(git status --short --untracked-files=no | wc -l)"
echo "uv.lock $(sha256sum uv.lock | cut -c1-16)"
uv sync --frozen --extra images >/dev/null 2>&1 || { echo "uv sync failed"; exit 1; }
uv run --frozen --extra images python -c "
import sys, matplotlib, numpy, pandas, scipy, skimage, tifffile, pypdf
print('python', sys.version.split()[0], 'matplotlib', matplotlib.__version__, 'numpy', numpy.__version__,
      'pandas', pandas.__version__, 'scipy', scipy.__version__, 'skimage', skimage.__version__,
      'tifffile', tifffile.__version__, 'pypdf', pypdf.__version__)
from bfs_figures.settings.style import use_crm_style
import hashlib, matplotlib.font_manager as fm
print('crm font family', use_crm_style(strict=True))
for f in sorted({f.fname for f in fm.fontManager.ttflist if f.name == 'Arial'}):
    print('  font file', f, hashlib.sha256(open(f, 'rb').read()).hexdigest()[:16])
"
status=0
for w in figure-2 supp-figure-2 supp-figure-3; do
  t0=$(date +%s)
  uv run --frozen --extra images bfs-figures "$w" >/dev/null || { echo "$w FAILED"; exit 1; }
  echo "$w built in $(( $(date +%s) - t0 )) s"
done
R=results/$(date +%F)
for f in figure_2/figure_2.pdf figure_2/figure_2.ai \
         supp_figure_2/supp_figure_2.pdf supp_figure_2/supp_figure_2.ai \
         supp_figure_2/supp_figure_2_page{1,2,3,4}.pdf \
         supp_figure_3/supp_figure_3.pdf supp_figure_3/supp_figure_3.ai \
         supp_figure_3/supp_figure_3_page{1,2}.pdf; do
  n=$(basename "$f"); a=$(sha256sum "$R/$f" | cut -c1-64); b=$(sha256sum "$PUB/$n" | cut -c1-64)
  if [ "$a" = "$b" ]; then echo "$n IDENTICAL $a"; else echo "$n DIFFERENT rebuilt $a published $b"; status=1; fi
done
uv run --frozen python -I "$HERE/svg_normalize.py" \
  "$R/figure_2/figure_2.svg" "$PUB/figure_2.svg" \
  "$R/supp_figure_2/supp_figure_2.svg" "$PUB/supp_figure_2.svg" \
  "$R/supp_figure_2/supp_figure_2_page2.svg" "$PUB/supp_figure_2_page2.svg" \
  "$R/supp_figure_2/supp_figure_2_page3.svg" "$PUB/supp_figure_2_page3.svg" \
  "$R/supp_figure_2/supp_figure_2_page4.svg" "$PUB/supp_figure_2_page4.svg" \
  "$R/supp_figure_3/supp_figure_3.svg" "$PUB/supp_figure_3.svg" \
  "$R/supp_figure_3/supp_figure_3_page2.svg" "$PUB/supp_figure_3_page2.svg" || status=1
echo "tier1 status $status"
exit $status
