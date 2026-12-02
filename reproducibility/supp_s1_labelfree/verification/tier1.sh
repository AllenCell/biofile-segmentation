#!/usr/bin/env bash
# Tier 1 for Figure S1: rebuild from the frozen figures-repo data and compare with the published files.
#   FIGREPO=<AllenCell/bfs2-paper-figures checkout at FIGREPO_COMMIT>  PUBLISHED=<a figures/ folder to compare with>
#   bash tier1.sh
# PUBLISHED defaults to $FIGREPO/figures (the committed files). Writes only $FIGREPO/results/.
set -euo pipefail
: "${FIGREPO:?set FIGREPO}"; PUBLISHED=${PUBLISHED:-$FIGREPO/figures}
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$FIGREPO"
echo "figures repo: $(git rev-parse HEAD)  dirty files: $(git status --porcelain --untracked-files=no | wc -l)"
# --extra images: this build does not need scikit-image, but a plain `uv sync --frozen` would uninstall it,
# and the Figure 1-4, S2-S6 and graphical-abstract builds in the same checkout then fail without it.
CUDA_VISIBLE_DEVICES="" uv sync --frozen --extra images >/dev/null 2>&1
CUDA_VISIBLE_DEVICES="" uv run --frozen python -c "import sys, matplotlib, numpy, PIL; print('python', sys.version.split()[0], '| matplotlib', matplotlib.__version__, '| numpy', numpy.__version__, '| pillow', PIL.__version__)"
echo "uv.lock $(sha256sum uv.lock | cut -c1-64)"
start=$(date +%s)
CUDA_VISIBLE_DEVICES="" uv run --frozen bfs-figures supp-figure-1 > /dev/null
echo "build seconds: $(( $(date +%s) - start ))"
OUT=$(ls -d results/*/supp_figure_1 | sort | tail -1)
for ext in pdf ai svg; do
  a=$(sha256sum "$OUT/supp_figure_1.$ext" | cut -c1-64); b=$(sha256sum "$PUBLISHED/supp_figure_1.$ext" | cut -c1-64)
  echo "supp_figure_1.$ext rebuilt $a published $b $([ "$a" = "$b" ] && echo BYTE-IDENTICAL || echo differ)"
done
uv run --frozen python "$HERE/svg_compare.py" "$OUT/supp_figure_1.svg" "$PUBLISHED/supp_figure_1.svg"
