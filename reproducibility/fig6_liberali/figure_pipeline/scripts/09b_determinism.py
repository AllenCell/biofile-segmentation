"""Repeat numerical metrics from normalized input caches, compare exact CSV bytes."""
import sys,hashlib,subprocess
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from lib.core import *
names=['seg_per_frame.csv','seg_context_per_frame.csv','seg_summary.csv','seg_difference.csv','track_per_nucleus.csv','track_summary.csv','divisions_truth.csv','divisions_matched.csv','division_summary.csv','reach.csv','continuity.csv','trees.csv','stability.csv','stability_tracks.csv','stability_divisions.csv','stability_summary.csv']
before={n:hashlib.sha256((DATA/n).read_bytes()).hexdigest() for n in names}
for script in ['02_segmentation.py','03_tracking.py','04_stability.py']:
    with open(BASE/'logs'/('repeat_'+script+'.log'),'w') as log:subprocess.run([sys.executable,str(BASE/'scripts'/script)],stdout=log,stderr=subprocess.STDOUT,check=True)
rows=[dict(file=n,sha256_before=h,sha256_after=hashlib.sha256((DATA/n).read_bytes()).hexdigest(),identical=h==hashlib.sha256((DATA/n).read_bytes()).hexdigest()) for n,h in before.items()]
write(pd.DataFrame(rows),'determinism.csv');assert all(r['identical'] for r in rows)
print('Exact repeated metric CSVs',len(rows))
