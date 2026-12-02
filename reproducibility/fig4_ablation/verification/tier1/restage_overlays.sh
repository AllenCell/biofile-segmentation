#!/usr/bin/env bash
# Tier 2 (cheap CPU): re-extract the four overlay archives from the stage images and masks of
# F:\BFS_figure4_ablation_20260923 (its VAST copy) and compare them with the committed data/figure4_overlays.
# Reads the archive only.
#   FIGREPO  an AllenCell/bfs2-paper-figures checkout at FIGREPO_COMMIT;  OUT  a new, empty folder you own
set -euo pipefail
. "$(cd "$(dirname "$0")/../../../common" && pwd)/repro_settings.sh"
: "${FIGREPO:?set FIGREPO}" "${OUT:?set OUT to a new folder}"
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)  # absolute, so a relative OUT does not land inside the figures checkout
cd "$FIGREPO"
CUDA_VISIBLE_DEVICES="" uv run --frozen python scripts/stage_figure4_overlays.py \
  --root "$(repro_vast 'F:\BFS_figure4_ablation_20260923')" --output "$OUT"
uv run --frozen python -I "$here/compare_overlays.py" data/figure4_overlays "$OUT"
