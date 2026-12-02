cd /mnt/c/dev/bfs-paper-figures
R=origin/feat/performance-scaling-supplements
git show $R:figures/provenance/figure_3.json | python3 -c "import json,sys; d=json.load(sys.stdin); print(len(d['versions'])); v=d['versions'][-1]; print(json.dumps(v,indent=1))"
ls ~/miniforge3/envs/ 2>/dev/null
