B=/tmp/claude-1000/-mnt-c-dev-BFS-main-local-github-runners-BFS/64defd66-1c75-437b-8ba4-c01798ac8fa9/scratchpad/wt_base
cd /mnt/f/BFS_tracking_figure/dev2d
DSETS="Fluo-N2DH-SIM+ Fluo-N2DL-HeLa PhC-C2DH-U373 PhC-C2DL-PSC BF-C2DL-HSC" setsid nohup bash chain.sh hoct hoct $B >> chain_hoct.log 2>&1 < /dev/null &
