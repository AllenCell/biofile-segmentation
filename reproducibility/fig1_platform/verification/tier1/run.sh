#!/usr/bin/env bash
# Tier-1 rebuild of Figure 1 and the graphical abstract from the frozen figures-repo data,
# then a comparison with the published files.
#
#   FIGREPO=<checkout of AllenCell/bfs2-paper-figures at FIGREPO_COMMIT (reproducibility/common/repro_settings.env)>  \
#   PUBLISHED=<a read-only copy of that commit's figures/ folder>  \
#   OUT=<a new folder for the reports>  bash <BFS checkout>/reproducibility/fig1_platform/verification/tier1/run.sh
#
# Uses no GPU and reads no acquisition drive (the isolated check blocks F:/D: opens).
# Local paths in the reports are written as <FIGREPO>, <PUBLISHED> and <isolated tmp copy>.
set -euo pipefail
: "${FIGREPO:?set FIGREPO}" "${PUBLISHED:?set PUBLISHED}" "${OUT:?set OUT}"
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export CUDA_VISIBLE_DEVICES=""
mkdir -p "$OUT"
FIGREPO=$(cd "$FIGREPO" && pwd) PUBLISHED=$(cd "$PUBLISHED" && pwd)
norm() { sed -e "s|$PUBLISHED|<PUBLISHED>|g" -e "s|$FIGREPO|<FIGREPO>|g" -e "s|[^ ]*/bfs-crm-reproduction-[A-Za-z0-9_]*|<isolated tmp copy>|g"; }
cd "$FIGREPO"
git log -1 --format='figures repo %H %cI' | tee "$OUT/env.txt"
uv --version | tee -a "$OUT/env.txt"
# --extra images is required: figure-1 and graphical-abstract import scikit-image/tifffile.
uv sync --frozen --extra images 2>&1 | tail -2
uv run --frozen --extra images python -c "import sys, importlib.metadata as m; \
print('python', sys.version.split()[0], *[f'{p} {m.version(p)}' for p in \
('matplotlib', 'numpy', 'pandas', 'scipy', 'scikit-image', 'tifffile', 'pypdf', 'pypdfium2', 'pillow')])" \
  | tee -a "$OUT/env.txt"
sha256sum uv.lock | tee -a "$OUT/env.txt"
day=$(date +%F)
for cmd in figure-1 graphical-abstract; do
  /usr/bin/time -f "$cmd elapsed=%e s maxrss=%M KB" uv run --frozen --extra images bfs-figures "$cmd" 2>&1 \
    | norm | tee -a "$OUT/build.log"
done
uv run --frozen --extra images python "$HERE/compare_builds.py" --build "results/$day" \
  --published "$PUBLISHED" --names figure_1 graphical_abstract | norm | tee "$OUT/compare.out"
# The figures repo's own isolated check: copies only src/ and the recorded data inputs into a
# temporary folder, rebuilds with F:/D: opens forbidden, and compares pixels with results/$day.
uv run --frozen --extra images python scripts/verify_crm_reproduction.py \
  --figures figure_1 graphical_abstract --report "$OUT/crm_report.json" 2>&1 | norm | tee "$OUT/crm_verify.out"
