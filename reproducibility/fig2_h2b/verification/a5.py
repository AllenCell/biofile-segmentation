import json, hashlib, glob
idx=json.load(open('/mnt/d/BFS_tracking_figure/paper_params/INDEX.json'))
F='/mnt/f/BFS_final_figures_20260921'
allcsv={}
for p in glob.glob(F+'/jobs/F2_*/runs/*/processing_parameters.csv')+glob.glob(F+'/diagnostics/*/runs/*/processing_parameters.csv'):
    b=open(p,'rb').read()
    allcsv[hashlib.sha256(b).hexdigest()]=p
    allcsv[hashlib.sha256(b.replace(b'\r\n',b'\n')).hexdigest()]=p+' (LF-normalized)'
for k,e in idx.items():
    if '/fig2/' not in k: continue
    b=open(e['source'],'rb').read()
    print(k.split('/')[-1], 'idx', e['source_sha256'][:16], 'raw', hashlib.sha256(b).hexdigest()[:16], 'LF', hashlib.sha256(b.replace(b'\r\n',b'\n')).hexdigest()[:16], 'pinned', hashlib.sha256(open(k,'rb').read()).hexdigest()[:16], '->', allcsv.get(e['source_sha256'],'NO MATCH').replace(F+'/',''))
    print('   keys:', sorted(e))
