D=${WORKSPACE:?set WORKSPACE to the check workspace, see EVIDENCE.md}
# export() reads <destination>/scenes/<id>/; point it at the archived (read-only) scene
# folders. It writes only <destination>/tables/.
mkdir -p $D/export && ln -sfn /mnt/f/BFS_figure2_reference_options_20260923/scenes $D/export/scenes
cd $D/rescore/scripts || exit 1
PYTHONPATH=$D/rescore/src $HOME/miniforge3/envs/bfs2/bin/python - <<'PY'
import json, hashlib, gzip
from pathlib import Path
import score_figure2_reference_options as s
import os
D=Path(os.environ['WORKSPACE'])
study=json.loads(Path('/mnt/f/BFS_final_figures_20260921/study.json').read_text())
s.export(D/'export', study['figure2']['records'])
B=D/'data/data/figure2_reference_options_2026-09-23/matched_cpdino'
for p in sorted((D/'export/tables').iterdir()):
    a=p.read_bytes(); b=(B/p.name).read_bytes()
    if p.suffix=='.gz': a,b=gzip.decompress(a),gzip.decompress(b)
    print(p.name, 'IDENTICAL' if a==b else 'DIFFERENT', '(decompressed)' if p.suffix=='.gz' else '')
PY
