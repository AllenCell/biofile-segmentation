cd /mnt/c/dev/BFS_cell_fragment_harmonization/BFS
git log -1 --format='%H %cd %s'; git branch --show-current; git status --short | head -30
echo ---hashes of current files vs archived
for f in scripts/caax_parameter_sweep.py bfs2/segmentation/orchestrator.py bfs2/segmentation/trt_compile.py; do sha256sum $f; sha256sum /mnt/f/BFS_final_figures_20260921/provenance/source/$f; done
echo --- log
git log --format='%h %ad %s' --date=iso -15
