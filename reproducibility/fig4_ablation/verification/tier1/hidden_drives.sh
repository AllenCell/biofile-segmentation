#!/usr/bin/env bash
# Rebuild the three figures with every acquisition/data mount hidden (empty tmpfs in a private
# mount namespace; needs unprivileged user namespaces, as on WSL2). C: stays visible for the fonts.
#   FIGREPO  a bfs-paper-figures checkout at PR #8 head
set -euo pipefail
: "${FIGREPO:?set FIGREPO}"
cd "$FIGREPO"
UV=$(command -v uv)
unshare -rm sh -c '
  for m in /mnt/d /mnt/e /mnt/f /mnt/allen /mnt/vast_models; do [ -d "$m" ] && mount -t tmpfs none "$m"; done
  echo "entries visible under /mnt/f: $(ls -A /mnt/f | wc -l)"
  for c in figure-4 figure-4-montage supp-figure-6; do CUDA_VISIBLE_DEVICES= "'"$UV"'" run --frozen bfs-figures "$c" >/dev/null && echo "$c built"; done'
for stem in figure_4 figure_4_montage supp_figure_6; do
  out=$(ls -t results/*/"$stem"/"$stem".pdf | head -1)
  echo "$stem.pdf $(sha256sum "$out" | cut -c1-64) published $(git show HEAD:figures/$stem.pdf | sha256sum | cut -c1-64)"
done
