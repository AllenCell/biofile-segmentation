B=/mnt/c/dev/BFS_cell_fragment_harmonization/BFS
cat $B/.git 2>/dev/null; git -C $B log -1 --format='%H %cd %s'; git -C $B branch --show-current; git -C $B status --short | head -20; echo "status lines: $(git -C $B status --short | wc -l)"
cd $B && sha256sum scripts/caax_parameter_sweep.py bfs2/segmentation/orchestrator.py bfs2/segmentation/trt_compile.py
for f in scripts/caax_parameter_sweep.py bfs2/segmentation/orchestrator.py bfs2/segmentation/trt_compile.py; do echo "$f HEAD: $(git show HEAD:$f | sha256sum | cut -c1-16)"; done
git -C $B log --oneline -3
git -C $B describe --tags --always 2>/dev/null
cd /mnt/f/BFS_figure4_ablation_20260923 && sha256sum *.py provenance/original_workers/*.py
