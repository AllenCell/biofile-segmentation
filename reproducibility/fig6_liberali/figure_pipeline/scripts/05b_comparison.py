"""Revision analysis from validated caches and official CTC biological routines."""
import sys,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from lib.core import *
sys.path.insert(0,str(BASE/'vendor'))
from ctc_metrics.metrics.biological.ct import ct
from ctc_metrics.metrics.biological.tf import tf
from ctc_metrics.metrics.biological.bc import raw_division_metrics,bc
from ctc_metrics.metrics.biological.cca import cca
from concurrent.futures import ThreadPoolExecutor
# Cached inputs may only be reused if every original source hash is unchanged.
for r in pd.read_csv(DATA/'source_manifest.csv').itertuples():
 assert hashlib.sha256(Path(r.path).read_bytes()).hexdigest()==r.sha256, f'Source changed: {r.path}; rerun full pipeline'
truth,tl=cached('truth');truth=truth[truth.t>=7]
mp=pd.read_csv(DATA/'ctc_matches.csv');cent=pd.read_csv(DATA/'track_per_nucleus.csv')

div=pd.read_csv(DATA/'division_summary.csv');ctcs=pd.read_csv(DATA/'ctc_summary.csv')
seg=pd.read_csv(DATA/'seg_summary.csv');frames=[];summary=[];bio=[];counts=[];sizecheck=[]
def track_array(f,l):
 ll=make_lineage(f,parent_dict(l));active=set(ll.track)
 ll.loc[~ll.parent.isin(active),'parent']=0
 return ll[['track','first','last','parent']].to_numpy(dtype=int)
ref=track_array(truth,tl)
labels=[truth.loc[truth.t==t,'track'].astype(int).tolist() for t in range(601)]
for arm in ARMS+['truth']:
 full,l=cached(arm);f=full[full.t>=7]
 q=mp[mp.arm==arm].copy() if arm!='truth' else pd.DataFrame({'t':truth.t,'truth_track':truth.track,'arm_track':truth.track})
 # All curated and predicted divisions are retained.
 pred=track_array(f,l)
 mr=[q.loc[q.t==t,'truth_track'].astype(int).tolist() for t in range(601)]
 mc=[q.loc[q.t==t,'arm_track'].astype(int).tolist() for t in range(601)]
 r={'arm':arm,'first':7,'last':600,'CT':ct(pred,ref,labels,mr,mc),'TF':tf(ref,labels,mr,mc),'CCA':cca(pred,ref)}
 for tol in [0,1,2]:
  tp,fp,fn=raw_division_metrics(pred,ref,mr,mc,tol)
  r.update({f'BC{tol}':bc(tp,fp,fn),f'BC{tol}_tp':tp,f'BC{tol}_fp':fp,f'BC{tol}_fn':fn})
 r['BIO2']=np.mean([r[k] for k in ['CT','TF','BC2','CCA']]);bio.append(r)
 if arm=='truth':continue
 for t in range(7,601):
  a=cent[(cent.arm==arm)&(cent.t==t)];nt=len(a);npred=int(((f.t==t)&(f.volume_um3>=MIN_VOL_UM3)).sum());tp=int(a.matched.sum())
  frames.append(dict(arm=arm,t=t,n_truth=nt,n_pred=npred,tp=tp,fp=npred-tp,fn=nt-tp,**prf(tp,npred-tp,nt-tp)))
 # Read label counts for exact SEG IoUs; do not infer mask volumes from tracking metadata.
 mapping=None
 if arm.startswith('hoct'):_,_,mapping,_=ctc_mapping(arm_dir(arm)/'RES',arm_dir(arm)/'frame_map.txt')
 def sizes(t):
  path=trk_dir(arm)/f'fused.ome_S0_C0_T{t:04d}_tracked.tif' if arm.startswith('bfs') else arm_dir(arm)/'RES'/f'mask{t-1:03d}.tif'
  ids,ns=np.unique(tifffile.imread(path),return_counts=True)
  return [(t,mapping[int(k)] if mapping else int(k),int(n)) for k,n in zip(ids,ns) if k]
 with ThreadPoolExecutor(4) as pool: ss=pd.DataFrame([r for x in pool.map(sizes,range(7,601)) for r in x],columns=['t','arm_track','pred_voxels'])
 assert not ss.duplicated(['t','arm_track']).any()
 j=q.merge(ss,on=['t','arm_track'],validate='many_to_one');assert len(j)==len(q)
 j['iou']=j.overlap_voxels/(j.truth_voxels+j.pred_voxels-j.overlap_voxels);assert j.iou.between(0,1).all()
 j['arm']=arm;sizecheck.append(j)
 rr=ctcs[(ctcs.arm==arm)&(ctcs['first']==7)&(ctcs['last']==600)].iloc[0].to_dict();rr.update(r);rr['SEG']=j.iou.sum()/len(truth)
 for lo,hi in SCOPES:
  pp=pd.DataFrame(frames);z=pp[(pp.arm==arm)&pp.t.between(lo,hi)]
  res=dict(arm=arm,first=lo,last=hi,tp=int(z.tp.sum()),fp=int(z.fp.sum()),fn=int(z.fn.sum()),**prf(z.tp.sum(),z.fp.sum(),z.fn.sum()))
  summary.append(res)
 rr.update({f'detection_{k}':v for k,v in summary[-1].items() if k in ['precision','recall','f1','tp','fp','fn']})
 dv=div[(div.arm==arm)&(div['first']==7)&(div['last']==600)&(div.scope=='all')].iloc[0]
 rr.update({f'division_{k}':dv[k] for k in ['precision','recall','f1','n_truth','n_pred','tp_recall']})
 ssinp=seg[(seg.input==arm.split('_')[1])&(seg.scope=='7-600')]
 # Segmentation F1 and counts taken from per-frame inputs, independent of tracker.
 sp=pd.read_csv(DATA/'seg_per_frame.csv');sp=sp[sp.input==arm.split('_')[1]]
 rr['input_segmentation_f1']=prf(sp.tp.sum(),sp.fp.sum(),sp.fn.sum())['f1']
 rr['OP_CSB']=(rr['SEG']+rr['DET'])/2;rr['OP_CTB']=(rr['SEG']+rr['TRA'])/2;rr['OP_CLB2']=(rr['LNK']+rr['BIO2'])/2
 rr['tracks_T1_600']=full.track.nunique();rr['tracks_T7_600']=f.track.nunique();rr['tracked_detections_T7_600']=len(f);rr['input_segmented_detections_T7_600']=len(pd.read_parquet(DATA/'cache'/f"seg_{arm.split('_')[1]}.parquet"));rr['input_segmented_detections_ge100']=int(sp.n_pred.sum())
 counts.append(rr);print(arm,r,flush=True)
write(pd.DataFrame(frames),'output_detection_per_frame.csv');write(pd.DataFrame(summary),'output_detection_summary.csv');write(pd.DataFrame(bio),'ctc_biological.csv');write(pd.DataFrame(counts),'comparison.csv');write(pd.concat(sizecheck),'seg_overlap_details.csv')
# Early event matrix: every eligible reference division in T7–200, never selected on outcome.
events=pd.read_csv(DATA/'divisions_matched.csv');events=events[events.arm.isin(ARMS)&events.truth_birth.between(7,200)&events.status.isin(['TP','FN'])]
write(events.sort_values(['truth_birth','truth_mother','arm']),'early_division_events.csv')
