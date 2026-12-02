#!/usr/bin/env bash
# Tier 1 for Tables S1-S5: rebuild from the frozen figures-repo data and compare with the published files.
#   FIGREPO=<AllenCell/bfs2-paper-figures checkout at FIGREPO_COMMIT>  PUBLISHED=<a figures/ folder>  bash tier1.sh
# PUBLISHED defaults to $FIGREPO/figures. Writes only $FIGREPO/results/supp_tables/.
set -euo pipefail
: "${FIGREPO:?set FIGREPO}"; PUBLISHED=${PUBLISHED:-$FIGREPO/figures}
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$FIGREPO"
echo "figures repo: $(git rev-parse HEAD)  dirty files: $(git status --porcelain --untracked-files=no | wc -l)"
# --extra images: this build does not need scikit-image, but a plain `uv sync --frozen` would uninstall it,
# and the Figure 1-4, S2-S6 and graphical-abstract builds in the same checkout then fail without it.
CUDA_VISIBLE_DEVICES="" uv sync --frozen --extra images >/dev/null 2>&1
CUDA_VISIBLE_DEVICES="" uv run --frozen python -c "import sys, pandas, openpyxl, tabulate; print('python', sys.version.split()[0], '| pandas', pandas.__version__, '| openpyxl', openpyxl.__version__, '| tabulate', tabulate.__version__)"
CUDA_VISIBLE_DEVICES="" uv run --frozen bfs-figures build-supp-tables
for f in table_S1.csv table_S2.csv table_S3.csv table_S4.csv table_S5.csv supplementary_tables.md supplementary_tables.xlsx; do
  a=$(sha256sum "results/supp_tables/$f" | cut -c1-64); b=$(sha256sum "$PUBLISHED/$f" | cut -c1-64)
  echo "$f rebuilt $a published $b $([ "$a" = "$b" ] && echo BYTE-IDENTICAL || echo differ)"
done
python3 -I "$HERE/xlsx_compare.py" results/supp_tables/supplementary_tables.xlsx "$PUBLISHED/supplementary_tables.xlsx"
