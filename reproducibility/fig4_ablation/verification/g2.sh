B=/mnt/c/dev/BFS_cell_fragment_harmonization/BFS
git -C $B branch -r --contains ef0a2c2 | head; git -C $B remote -v | head -2
git -C $B log --oneline -1 origin/main 2>/dev/null
git -C $B merge-base --is-ancestor ef0a2c2 origin/main && echo ON_ORIGIN_MAIN || echo NOT_ON_ORIGIN_MAIN
