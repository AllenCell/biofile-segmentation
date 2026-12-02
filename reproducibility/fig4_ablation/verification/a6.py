import hashlib, json, sys, os, csv, time
import numpy as np, pandas as pd
from concurrent.futures import ThreadPoolExecutor
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda: f.read(8<<20), b''): h.update(b)
    return h.hexdigest()
F='/mnt/f/BFS_figure4_ablation_20260923/tables/'
C='src/data_figure4_ablation_2026-09-23_'
out={}
for n in ['stack_scores.csv','ap_per_stack.csv','miss_volume_by_depth.csv','model_summary.csv','coverage.csv']:
    a,b=sha(C+n),sha(F+n); out[n]=(a,b); print('TABLE',n,a,'F:',b,'EQUAL' if a==b else 'DIFF')
import subprocess
s=pd.read_csv(C+'stack_scores.csv'); ap=pd.read_csv(C+'ap_per_stack.csv'); mv=pd.read_csv(C+'miss_volume_by_depth.csv')
print('rows',len(s),len(ap),len(mv))
print('groups',s.groupby(['figure','power','model','input']).size().unique(), 'n groups', s.groupby(['figure','power','model','input']).ngroups)
print('empty',int((s.n_prediction_scored==0).sum()), 'self_ref rows', s.self_reference.sum(), s[s.self_reference].groupby(['figure','model','input']).size().to_dict())
print('selfref ap50', s[s.self_reference].ap50.unique())
print('restored cpdino non-self', s[(s.model=='cpdino')&(s.input=='restored')&(~s.self_reference)][['stack','ap50']].to_dict('records'))
# recompute model summary
g=s.groupby(['figure','power','model','input']).ap50.agg(['mean','std','count'])
ms=pd.read_csv(C+'model_summary.csv',header=[0,1],index_col=[0,1,2,3])
diff=np.abs(ms[('ap50','mean')].values-g['mean'].values).max(); print('model_summary ap50 mean max abs diff', diff)
# ap curve vs ap50
a5=ap[np.isclose(ap.iou_threshold,0.5)].merge(s,on=['figure','stack','model','input'])
print('ap@0.5 vs ap50 max diff', np.abs(a5.ap-a5.ap50).max(), len(a5))
print('thresholds', sorted(ap.iou_threshold.round(2).unique()))
curve=ap.groupby(['figure','power','model','input','iou_threshold']).ap.agg(['mean','sem','count']).reset_index()
print('curve counts', curve['count'].unique())
curve.to_csv('recomputed_ap_curves.csv',index=False)
tab=g['mean'].unstack('input')[['raw','br','br_atten','restored']]
print(tab.to_string())
tab.to_csv('recomputed_ap50_means.csv')
# depth recompute
sys.path.insert(0,'.')
import importlib.util
spec=importlib.util.spec_from_file_location('aud','src/scripts_audit_figure4_current.py')
obj=pd.read_csv('/mnt/f/BFS_figure4_ablation_20260923/tables/reference_object_scores.csv.gz')
print('objects',len(obj), sha('/mnt/f/BFS_figure4_ablation_20260923/tables/reference_object_scores.csv.gz'))
def aggregate_volume(frame):
    frame = frame.copy()
    frame["z_bin_um"] = np.floor(frame.z_um / 10) * 10 + 5
    rows = []
    for key, gg in frame.groupby(["power", "model", "input", "z_bin_um"]):
        detected = gg[gg.best_iou >= 0.5]
        rows.append(dict(zip(["power", "model", "input", "z_bin_um"], key)) | dict(n_reference=len(gg), n_detected=len(detected), reference_missed_pct=100 * float((gg.best_iou < 0.5).mean()), volume_ratio_mean_pct=float(detected.relative_volume_pct.mean()), volume_ratio_median_pct=float(detected.relative_volume_pct.median()), n_detected_above_100=int((detected.relative_volume_pct > 100).sum())))
    return pd.DataFrame(rows)
dep=[]
for fig,gg in obj.groupby('figure'):
    d=aggregate_volume(gg); d['figure']=fig; dep.append(d)
dep=pd.concat(dep)
m=dep.merge(mv,on=['figure','power','model','input','z_bin_um'],suffixes=('_r','_c'))
print('depth rows', len(dep), len(mv), len(m))
for c in ['n_reference','n_detected','reference_missed_pct','volume_ratio_mean_pct']:
    print(' ',c,'max abs diff', np.nanmax(np.abs(m[c+'_r']-m[c+'_c'])))
# references retained counts per stack consistent
print('obj per stack == n_reference', (obj.groupby(['figure','stack','model','input']).size().reindex(pd.MultiIndex.from_frame(s[['figure','stack','model','input']])).values==s.n_reference.values).all())
# hash masks
man=pd.read_csv(C+'mask_manifest.csv')
mp=s.merge(man[man.role=='prediction'],on=['stack','model','input'])
print('stack_scores pred sha == manifest', (mp.prediction_sha256==mp.sha256).all(), len(mp))
mr=s.merge(man[man.role=='reference'],on=['stack','model','input'])
print('stack_scores ref sha == manifest', (mr.reference_sha256==mr.sha256).all(), len(mr))
uniq=man.drop_duplicates('path')
print('unique files', len(uniq), 'bytes', sum(os.path.getsize(p) for p in uniq.path))
t=time.time()
with ThreadPoolExecutor(8) as ex: hs=list(ex.map(sha, uniq.path))
bad=[(p,h,e) for p,h,e in zip(uniq.path,hs,uniq.sha256) if h!=e]
print('hashed', len(hs), 'mismatch', len(bad), 'sec', round(time.time()-t))
for b in bad[:10]: print(' BAD',b)
