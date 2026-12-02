import json, hashlib, tifffile, numpy as np, glob, os
F='/mnt/f/BFS_final_figures_20260921'; R='/mnt/d/BFS_tracking_figure/regen_test'
def fsha(p): return hashlib.sha256(open(p,'rb').read()).hexdigest()
def vsha(p):
    a=tifffile.imread(p); return hashlib.sha256(np.ascontiguousarray(a).data).hexdigest(), a.shape, str(a.dtype), int(len(np.unique(a))-1)
s=json.load(open(F+'/study.json'))
job={r:j['id'] for j in s['jobs'] if j['id'].startswith('F2_cpdino_restored') for r in j['records']}
for rec in ['F2-H-S22','F2-H-S23','F2-L-S08']:
    pub=f"{F}/jobs/{job[rec]}/runs/{rec}/nuclei.tif"
    pv=vsha(pub); print(rec, 'published', pub.replace(F+'/',''), 'file', fsha(pub)[:16], 'voxel', pv[0][:16], pv[1:])
    for arm in sorted(os.listdir(f'{R}/runs/fig2/{rec}')):
        p=f'{R}/runs/fig2/{rec}/{arm}/nuclei.tif'
        r=json.load(open(f'{R}/runs/fig2/{rec}/{arm}/result.json'))
        v=vsha(p)
        print('  ',arm,'file',fsha(p)[:16],'voxel',v[0][:16],'equal_voxels',v[0]==pv[0],'equal_file',fsha(p)==fsha(pub),'n',v[3],'| params',r['params_csv'].split('/')[-1],r['params_csv_sha256'][:16],'set',r['set'],'tree',r['tree'],'torch',r['torch'],r['versions'],'plan',[e['plan_sha256'][:16] for e in r['engines'].values()],'platform',r['platform'],'sec',round(r['seconds'],1))
