set -e
D=${WORKSPACE:?set WORKSPACE to the check workspace, see EVIDENCE.md}/rescore
PY=$HOME/miniforge3/envs/bfs2/bin/python; export PYTHONPATH=$D/src
$PY -c "import sys,numpy,pandas,scipy,tifffile,skimage; print(sys.version.split()[0], 'numpy',numpy.__version__,'pandas',pandas.__version__,'scipy',scipy.__version__,'tifffile',tifffile.__version__,'skimage',skimage.__version__)"
cd $D/scripts || exit 1
$PY - <<'PY'
import json, hashlib, sys, time
from pathlib import Path
sys.path.insert(0, '.')
import bfs_figures, tifffile; print(tifffile.__version__); print('bfs_figures from', bfs_figures.__file__)
import score_figure2_reference_options as s
root=Path('/mnt/f/BFS_final_figures_20260921'); out=Path('../out')
study=json.loads((root/'study.json').read_text())
recs={r['id']:r for r in study['figure2']['records']}
for rid in sys.argv[1:] or ['F2-L-S08','F2-H-S21']:
    t=time.time(); print(s.score_scene(root,out,recs[rid])['stack'], round(time.time()-t,1),'s')
    for f in ['stack_scores.csv','ap.csv','objects.csv.gz']:
        a=hashlib.sha256((out/'scenes'/rid/f).read_bytes()).hexdigest()
        b=hashlib.sha256((Path('/mnt/f/BFS_figure2_reference_options_20260923/scenes')/rid/f).read_bytes()).hexdigest()
        print('  ',rid,f,'rerun',a[:16],'archived',b[:16],'IDENTICAL' if a==b else 'DIFFERENT')
PY
