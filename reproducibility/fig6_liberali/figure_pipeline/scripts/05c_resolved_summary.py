"""Source-derived reference facts, founder accuracy, and reference implementation parity."""
import sys,json,hashlib,subprocess
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from lib.core import *
truth,tl=cached('truth');parent=parent_dict(tl);kids=children(parent);idx=tl.set_index('track')
assert all(len(v)<=2 for v in kids.values())
assert all(idx.loc[k,'first']>idx.loc[p,'last'] for k,p in parent.items() if p)
roots=tl[(tl['first']==truth.t.min())&(tl.parent==0)].track.tolist();assert len(roots)==1
root=int(roots[0]);nuc=truth[truth.t==T_LAST];trace=sum(bool(ancestry(k,parent,{root:1})[2]) for k in nuc.track)
summary=dict(n_tracks=len(tl),n_scored_tracks=truth[truth.t.between(T_FIRST_SCORED,T_LAST)].track.nunique(),n_observations_scored=int(truth.t.between(T_FIRST_SCORED,T_LAST).sum()),n_divisions_total=sum(len(v)==2 for v in kids.values()),n_divisions_scored=len(division_events(truth,tl,True)),first_frame=int(truth.t.min()),last_frame=int(truth.t.max()),n_last=len(nuc),n_last_progenitor=trace,n_last_untraced=len(nuc)-trace,n_T7_founders=int(truth[truth.t==T_FIRST_SCORED].founder.between(1,4).sum()),n_open_mothers=sum(len(v)>2 for v in kids.values()),root=root)
write(pd.DataFrame([summary]),'truth_summary.csv');write(pd.DataFrame([dict(arm='truth',root=root)]),'progenitor_roots.csv')
anchors=[];rows=[];pn=pd.read_csv(DATA/'track_per_nucleus.csv');truth7=truth[truth.t==T_FIRST_SCORED];snapshot=[100,200,300,400,600]
for arm in ['truth']+ARMS:
 f,l=cached(arm);mp={a:b for a,b,d in match_frame(truth7,f[f.t==T_FIRST_SCORED])}
 for r in truth7.itertuples():
  if 1<=r.founder<=4:anchors.append(dict(arm=arm,truth_track=r.track,founder=r.founder,arm_track=mp.get(r.track,0),matched=r.track in mp))
 for t in snapshot:
  q=pn[(pn.arm==arm)&(pn.t==t)]
  rows.append(dict(arm=arm,t=t,n_truth=len(q),n_correct=int(q.right_founder.sum()),fraction=q.right_founder.mean()))
write(pd.DataFrame(anchors),'founder_anchors.csv');write(pd.DataFrame(rows),'founder_tree_accuracy.csv')
# Independently run the supplied reference implementation against the live truth and current arms.
# It reads tracked/FixedOffsetCorrected_Crop_3d_flows_tracked/fused.ome_S0 under each run directory it is given and
# names its rows after the directory, so each BFS arm's tracked folder is linked under that name.
runs=DATA/'cache/score_div_runs'
for arm in ['bfs_dn','bfs_raw']:
 link=runs/(arm+'_mouse')/'tracked/FixedOffsetCorrected_Crop_3d_flows_tracked/fused.ome_S0';link.parent.mkdir(parents=True,exist_ok=True)
 if link.is_symlink() or link.exists():link.unlink()
 link.symlink_to(trk_dir(arm))
ref=subprocess.run([sys.executable,str(ROOT/'sweeps/divfix/score_div.py'),str(runs/'bfs_dn_mouse'),str(runs/'bfs_raw_mouse')],capture_output=True,text=True,check=True)
(BASE/'logs/reference_score_div.log').write_text(ref.stdout+'\n'+ref.stderr)
# Parse its fixed-width display using known token-level fields; no data values are hardcoded.
reference=[]
for line in ref.stdout.splitlines():
 tokens=line.split()
 if tokens and tokens[0] in ['bfs_dn_mouse','bfs_raw_mouse']:
  arm=tokens[0].removesuffix('_mouse');vals=list(map(float,tokens[1:8]));tp,fp,fn=map(int,tokens[8:11]);trees=tokens[11:]
  for (lo,hi),f1 in zip(WINDOWS+[(7,600)],vals):reference.append(dict(arm=arm,first=lo,last=hi,f1=f1,source='live reference score_div.py'))
  actual=pd.read_csv(DATA/'division_summary.csv');a=actual[(actual.arm==arm)&(actual['first']==7)&(actual['last']==600)&(actual.scope=='all')].iloc[0]
  assert (int(a.tp_recall),int(a.n_pred-a.tp_precision),int(a.n_truth-a.tp_recall))==(tp,fp,fn)
  for t,value in zip(snapshot,trees):
   r=next(r for r in rows if r['arm']==arm and r['t']==t);assert value==f"{r['n_correct']}/{r['n_truth']}"
assert len(reference)==len(ARMS[:2])*(len(WINDOWS)+1),ref.stdout
actual=pd.read_csv(DATA/'division_summary.csv');checks=[]
for r in reference:
 a=actual[(actual.arm==r['arm'])&(actual['first']==r['first'])&(actual['last']==r['last'])&(actual.scope=='all')].iloc[0]
 assert abs(a.f1-r['f1'])<=.0005001,(r,a.f1)
 checks.append({**r,'pipeline_f1':a.f1,'matches':True})
write(pd.DataFrame(checks),'reference_parity.csv')
# Figures/captions consume these current source-derived rows, not the dated brief's counts.
print(pd.DataFrame([summary]).to_string(index=False));print(ref.stdout)
