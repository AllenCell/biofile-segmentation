cd ${WORKSPACE:?set WORKSPACE to the check workspace, see EVIDENCE.md} || exit 1
~/miniforge3/envs/bfs2/bin/python -I "$@"
