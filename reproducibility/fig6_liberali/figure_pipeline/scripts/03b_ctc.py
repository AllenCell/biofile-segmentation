import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from lib.ctc_metrics import *
from concurrent.futures import ThreadPoolExecutor
B7=OVERRIDE_RUN/TRK_SUFFIX
truth,tl=cached('truth');truth=truth[truth.t>=7]
gt=graph_from_table(truth,tl,'curated')
# Compare B7 masks directly to curated feature centroids; no assumed mask equivalence.
def verify_one(t):
    p=B7/f'fused.ome_S0_C0_T{t:04d}_tracked.tif';f=mask_stats(p,t);a=truth[truth.t==t]
    merged=a.merge(f,on=['t','track'],suffixes=('_truth','_mask'),how='outer',indicator=True)
    err=max((merged[c+'_truth']-merged[c+'_mask']).abs().max() for c in XYZ)
    return dict(t=t,missing_ids=int((merged['_merge']!='both').sum()),max_centroid_error_um=err)
with ThreadPoolExecutor(4) as ex: check=pd.DataFrame(ex.map(verify_one,range(7,601)))
write(check,'ctc_truth_mask_checks.csv')
assert check.missing_ids.sum()==0 and check.max_centroid_error_um.max()<1e-6,check.describe()
results=[];pairs_all=[]
for arm in ARMS:
    f,l=cached(arm);f=f[f.t>=7];mapping_ctc=None
    if arm.startswith('hoct'):_,_,mapping_ctc,_=ctc_mapping(arm_dir(arm)/'RES',arm_dir(arm)/'frame_map.txt')
    def one(t):
        a=tifffile.imread(B7/f'fused.ome_S0_C0_T{t:04d}_tracked.tif')
        path=trk_dir(arm)/f'fused.ome_S0_C0_T{t:04d}_tracked.tif' if arm.startswith('bfs') else arm_dir(arm)/'RES'/f'mask{t-1:03d}.tif'
        b=tifffile.imread(path)
        return [(t,k,mapping_ctc[v] if mapping_ctc else v,n,sz) for k,v,n,sz in overlap_pairs(a,b)]
    with ThreadPoolExecutor(4) as ex: rows=[r for group in ex.map(one,range(7,601)) for r in group]
    for t,k,v,n,sz in rows:pairs_all.append(dict(arm=arm,t=t,truth_track=k,arm_track=v,overlap_voxels=n,truth_voxels=sz))
    pred=graph_from_table(f,l,arm);mapping=[(node(t,k),node(t,v)) for t,k,v,n,sz in rows]
    assert all(a in gt and b in pred for a,b in mapping)
    for lo,hi in SCOPES:
        ga=gt.subgraph([k for k,d in gt.nodes(data=True) if lo<=d['t']<=hi]).copy();gb=pred.subgraph([k for k,d in pred.nodes(data=True) if lo<=d['t']<=hi]).copy()
        mp=[(a,b) for a,b in mapping if a in ga and b in gb]
        r=compute(ga,gb,mp,arm)
        results.append(dict(arm=arm,first=lo,last=hi,n_truth_nodes=len(ga),n_pred_nodes=len(gb),n_truth_edges=ga.number_of_edges(),**r))
    print(arm,results[-1],flush=True)
# Every official metric must return 1 on the same curated observation graph.
r=compute(gt.copy(),gt.copy(),[(k,k) for k in gt],'truth_self')
results.append(dict(arm='truth',first=7,last=600,n_truth_nodes=len(gt),n_pred_nodes=len(gt),n_truth_edges=gt.number_of_edges(),**r))
assert all(abs(r[k]-1)<1e-12 for k in ['DET','TRA','LNK'])
write(pd.DataFrame(results),'ctc_summary.csv');write(pd.DataFrame(pairs_all),'ctc_matches.csv')
