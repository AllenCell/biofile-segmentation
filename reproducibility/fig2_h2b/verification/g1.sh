cd /mnt/c/dev/BFS_cell_fragment_harmonization/BFS
git log -1 --format='%H %ci %s'
git status --short --untracked-files=no | head -5; echo "status-lines: $(git status --short --untracked-files=no | wc -l)"
git branch --show-current
for f in scripts/caax_parameter_sweep.py bfs2/segmentation/orchestrator.py bfs2/segmentation/trt_compile.py; do echo "$f HEAD:$(git show HEAD:$f | sha256sum | cut -c1-16)"; done
git describe --tags 2>/dev/null
M=/mnt/c/dev/bfs_main/BFS
git -C $M cat-file -t ef0a2c2b3 2>&1; git -C $M merge-base --is-ancestor ef0a2c2b3 d41ef7154 && echo ANCESTOR || echo "not ancestor (rc=$?)"
git -C $M merge-base --is-ancestor b223645cc d41ef7154 && echo "b223645cc ANCESTOR of d41" ; git -C $M log -1 --format='%H %ci %s' b223645cc
git -C $M rev-list --count b223645cc..d41ef7154
git -C $M diff --stat b223645cc d41ef7154 -- bfs2/segmentation/ | tail -3
