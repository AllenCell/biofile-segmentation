#!/usr/bin/env bash
# Tier-1 rebuild of the graphical abstract and comparison with the published files.
#   FIGREPO=<AllenCell/bfs2-paper-figures checkout at FIGREPO_COMMIT (reproducibility/common/repro_settings.env)>
#   PUBLISHED=<that commit's figures/> OUT=<new dir> \
#       bash <BFS checkout>/reproducibility/graphical_abstract/verification/run_tier1.sh
# The comparison script is shared with Figure 1 (../../fig1_platform/verification/tier1/compare_builds.py).
# Local paths in the reports are written as <FIGREPO> and <PUBLISHED>.
set -euo pipefail
: "${FIGREPO:?set FIGREPO}" "${PUBLISHED:?set PUBLISHED}" "${OUT:?set OUT}"
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export CUDA_VISIBLE_DEVICES=""
mkdir -p "$OUT"
FIGREPO=$(cd "$FIGREPO" && pwd) PUBLISHED=$(cd "$PUBLISHED" && pwd) OUT=$(cd "$OUT" && pwd)  # absolute before the cd
norm() { sed -e "s|$PUBLISHED|<PUBLISHED>|g" -e "s|$FIGREPO|<FIGREPO>|g"; }
cd "$FIGREPO"
uv sync --frozen --extra images 2>&1 | tail -1
/usr/bin/time -f "graphical-abstract elapsed=%e s maxrss=%M KB" \
  uv run --frozen --extra images bfs-figures graphical-abstract 2>&1 | norm | tee "$OUT/build.log"
uv run --frozen --extra images python "$HERE/../../fig1_platform/verification/tier1/compare_builds.py" \
  --build "results/$(date +%F)" --published "$PUBLISHED" --names graphical_abstract | norm | tee "$OUT/compare.out"
