#!/bin/bash
# build_figures.sh <staged folder> <new build folder>: draw Figure 4, the 4G/H companion and S6 from staged data.
# Builds in an isolated minimal copy of bfs-paper-figures 958e372 (git archive: src/, pyproject.toml, the two Fig 4
# data folders, the published PDFs for comparison) whose data/figure4_* are replaced by the staged ones, with the
# figures-review uv venv's interpreter (PYTHONPATH puts the copy's src/ first, so DATA_DIR is the copy's data/).
# Never writes into a figures repo. With the PUBLISHED data this copy rebuilds all three PDFs byte for byte
# (fa28318d, c13b1418, e8401df4; checked 2026-10-27, assembly/figbuild_published/).
# v5: the copy gets the diagnosed-empty-prediction registry (bin/apply_fig4_empty_registry.py, the same change that
# goes into bfs-paper-figures with the v5 data): F2-L-S01 cpsam raw is empty in PyTorch FP32 and TensorRT 11.4, and
# 958e372's check_coverage refuses any empty prediction.
set -euo pipefail
STAGE=${1:?staged folder}; OUT=${2:?new build folder}
REPO=/home/derekt/bfs_wt/figures-review; COMMIT=958e372ae927
PY=$REPO/.venv/bin/python
[ ! -e "$OUT" ] || { echo "$OUT exists"; exit 1; }
mkdir -p "$OUT"
git -C "$REPO" archive "$COMMIT" src pyproject.toml figures/figure_4.pdf figures/figure_4_montage.pdf \
  figures/supp_figure_6.pdf tests/test_figure4_ablation_scoring.py | tar -x -C "$OUT"
python3 "$(dirname "$0")/apply_fig4_empty_registry.py" "$OUT"
mkdir -p "$OUT/data"
cp -r "$STAGE/figure4_ablation_2026-09-23" "$STAGE/figure4_overlays" "$OUT/data/"
cd "$OUT"
for fig in figure-4 figure-4-montage supp-figure-6; do
  if CUDA_VISIBLE_DEVICES= PYTHONPATH="$OUT/src" "$PY" -c \
    "import sys; sys.argv=['bfs-figures','$fig']; from bfs_figures.cli import main; main()" > "build_$fig.log" 2>&1
  then echo "$fig built"; else echo "$fig FAILED (see $OUT/build_$fig.log)"; exit 1; fi
done
for stem in figure_4 figure_4_montage supp_figure_6; do
  new=$(ls -t results/*/"$stem"/"$stem".pdf | head -1)
  echo "$stem republished=$(sha256sum "$new" | cut -c1-64) published=$(sha256sum figures/$stem.pdf | cut -c1-64) $new"
done
