#!/usr/bin/env bash
# Tier-1 rebuild of Figure 3, the Figure 3E/F enlarged companion and Figure S4 from the
# frozen data in a figures-repository checkout, then a byte comparison with the published files.
#
# usage: FIGREPO=<checkout of AllenCell/bfs2-paper-figures at FIGREPO_COMMIT> PUBLISHED=<dir holding the published
#        figures/*.pdf|*.ai|*.svg> bash build.sh
# PUBLISHED defaults to "$FIGREPO/figures" (the committed artwork of the same checkout).
# The build writes only into "$FIGREPO/results/<today>/". CPU only; no acquisition drive is read.
set -u
: "${FIGREPO:?set FIGREPO to the AllenCell/bfs2-paper-figures checkout at FIGREPO_COMMIT}"
PUBLISHED=${PUBLISHED:-$FIGREPO/figures}
HERE=$(cd "$(dirname "$0")" && pwd)
export CUDA_VISIBLE_DEVICES=""
cd "$FIGREPO" || exit 1
echo "figure repo HEAD $(git rev-parse HEAD)"
# --extra images is required: the section panels import scikit-image (plain --frozen fails with
# ModuleNotFoundError: No module named 'skimage').
uv sync --frozen --extra images >/dev/null 2>&1 || { echo "uv sync failed"; exit 1; }
.venv/bin/python -c "import sys, matplotlib, numpy; print('python', sys.version.split()[0], 'matplotlib', matplotlib.__version__, 'numpy', numpy.__version__)"
for c in figure-3 figure-3-montage supp-figure-4; do
  s=$(date +%s)
  uv run --frozen bfs-figures "$c" >/dev/null 2>&1 || { echo "$c FAILED"; exit 1; }
  echo "$c built in $(( $(date +%s) - s )) s"
done
OUT=results/$(date +%F)
status=0
for f in figure_3/figure_3 figure_3_montage/figure_3_montage supp_figure_4/supp_figure_4 \
         supp_figure_4/supp_figure_4_page1 supp_figure_4/supp_figure_4_page2 \
         supp_figure_4/supp_figure_4_page3 supp_figure_4/supp_figure_4_page4; do
  for ext in pdf ai svg; do
    built=$OUT/$f.$ext; pub=$PUBLISHED/$(basename "$f").$ext
    # Per-page .ai files and page1.svg are build intermediates that are never published.
    [ -f "$built" ] && [ -f "$pub" ] || continue
    a=$(sha256sum "$built" | cut -c1-64); b=$(sha256sum "$pub" | cut -c1-64)
    if [ "$a" = "$b" ]; then echo "IDENTICAL $(basename "$f").$ext $a"
    elif [ "$ext" = svg ]; then
      echo "bytes differ $(basename "$f").svg built=$a published=$b"
      .venv/bin/python -I "$HERE/svg_canon.py" "$built" "$pub" || status=1
    else echo "DIFFER $(basename "$f").$ext built=$a published=$b"; status=1; fi
  done
done
exit $status
