G=/mnt/c/dev/BFS_gui_workstation_handoff/BFS
git -C $G branch -a --contains ef0a2c2 2>&1 | head
git -C $G log -1 --format='%H %ad' ef0a2c2
echo "upstream of branch:"; git -C /mnt/c/dev/BFS_cell_fragment_harmonization/BFS rev-parse --abbrev-ref --symbolic-full-name @{u} 2>&1
git -C $G ls-remote origin 'refs/heads/feat/cell-fragment*' 2>&1 | head
echo "-- expand_cells in ef0a2c2:"; git -C $G grep -c expand_cells ef0a2c2 -- bfs2 | head
echo "-- is 740fc74c7 present / relation"; git -C $G merge-base ef0a2c2 origin/main 2>&1; git -C $G log --oneline -1 origin/main
