import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from lib.core import *
tru,tl=cached('truth');te=division_events(tru,tl,True)
kids=children(parent_dict(tl));assert all(len(v)<=2 for v in kids.values()), 'Truth mother has >2 daughters'
idx=tl.set_index('track')
assert all(int(idx.loc[k,'first'])>int(idx.loc[p,'last']) for k,p in parent_dict(tl).items() if p), 'Truth daughter born on/before mother last frame'
write(pd.DataFrame([{k:v for k,v in e.items() if k not in ['points','births','children']}|{'children':';'.join(map(str,e['children']))} for e in te]),'divisions_truth.csv')
alln=[];summ=[];dm=[];ds=[];reach=[];cont=[];trees=[]
for arm in ARMS+['b4','truth']:
    f,l=cached(arm);p=parent_dict(l)
    f=f[f.t.between(7,600)]
    anchors={}
    tf=tru[tru.t==7]
    for a,b,d in match_frame(tf,f[f.t==7]):
        founder=int(tf.loc[tf.track==a,'founder'].iloc[0])
        if 1<=founder<=4:anchors[b]=founder
    anc={int(k):ancestry(k,p,anchors) for k in l.track}
    local=[];matches={};eligible=tru[tru.t.between(7,600)]
    for t in range(7,601):
        a=eligible[eligible.t==t];b=f[(f.t==t)&(f.volume_um3>=MIN_VOL_UM3)]
        pairs=match_frame(a,b);mapping={x:(y,d) for x,y,d in pairs};matches[t]=mapping
        for r in a.itertuples():
            k,dist=mapping.get(r.track,(0,np.nan));founder,g,root=anc.get(k,(0,-1,0))
            right=bool(k and founder==r.founder and 1<=r.founder<=4)
            local.append(dict(arm=arm,t=t,truth_track=r.track,arm_track=k,distance_um=dist,truth_founder=r.founder,truth_generation=r.generation,arm_founder=founder,arm_generation_from_T7=g,matched=bool(k),right_founder=right,right_founder_generation=right and g==r.generation-2,reaches_T7=bool(root)))
        if t%100==0:
            matched_ids=[y for x,y,d in pairs]
            reach.append(dict(arm=arm,t=t,n_matched=len(matched_ids),n_pred=len(b),matched_reaching=sum(bool(anc[k][2]) for k in matched_ids),all_reaching=sum(bool(anc[int(k)][2]) for k in b.track)))
    n=pd.DataFrame(local);alln.extend(local)
    for lo,hi in SCOPES:
        x=n[n.t.between(lo,hi)];core=x[x.truth_founder.between(1,4)]
        summ.append(dict(arm=arm,first=lo,last=hi,n_truth=len(x),n_founder_eligible=len(core),n_founder5=len(x)-len(core),matched=int(x.matched.sum()),right_founder_n=int(x.right_founder.sum()),right_founder_generation_n=int(x.right_founder_generation.sum()),founder_accuracy=x.right_founder.mean(),founder_generation_accuracy=x.right_founder_generation.mean(),founder_generation_eligible=core.right_founder_generation.mean()))
    for k,x in n.groupby('truth_track'):
        x=x.sort_values('t');best=run=sw=0;prev=prev_t=None
        for r in x.itertuples():
            if r.arm_track:
                consecutive=prev_t is not None and r.t==prev_t+1
                if consecutive and prev and r.arm_track!=prev:sw+=1
                run=run+1 if consecutive and r.arm_track==prev else 1
                best=max(best,run)
            else:run=0
            prev,prev_t=r.arm_track,r.t
        cont.append(dict(arm=arm,truth_track=k,length=int(x.t.max()-x.t.min()+1),observed_frames=len(x),longest_run=best,continuity=best/(x.t.max()-x.t.min()+1),id_switches=sw))
    ae=division_events(f,l,arm=='truth')
    pairs=match_divisions(te,ae);ti={i:j for i,j,c in pairs};pj={j:i for i,j,c in pairs}
    for i,e in enumerate(te):
        j=ti.get(i);b=ae[j] if j is not None else None
        dm.append(dict(arm=arm,truth_mother=e['mother'],truth_birth=e['birth'],arm_mother=b['mother'] if b else 0,arm_birth=b['birth'] if b else np.nan,matched=b is not None,timing_error=b['birth']-e['birth'] if b else np.nan,status='TP' if b else 'FN',generation=e['generation']))
    for j,e in enumerate(ae):
        if j not in pj:dm.append(dict(arm=arm,truth_mother=0,truth_birth=np.nan,arm_mother=e['mother'],arm_birth=e['birth'],matched=False,timing_error=np.nan,status='FP',generation=np.nan))
    # Window membership: truth birth for recall; prediction birth for precision.
    for lo,hi in SCOPES:
        nt=sum(lo<=e['birth']<=hi for e in te);npred=sum(lo<=e['birth']<=hi for e in ae)
        rt=sum(lo<=te[i]['birth']<=hi for i,j,c in pairs);pt=sum(lo<=ae[j]['birth']<=hi for i,j,c in pairs)
        rec=rt/nt if nt else np.nan;prec=pt/npred if npred else np.nan
        timing=[ae[j]['birth']-te[i]['birth'] for i,j,c in pairs if lo<=te[i]['birth']<=hi]
        ds.append(dict(arm=arm,first=lo,last=hi,scope='all',timing_error_median=np.median(timing) if timing else np.nan,timing_error_mean=np.mean(timing) if timing else np.nan,timing_absolute_error_median=np.median(np.abs(timing)) if timing else np.nan,n_truth=nt,n_pred=npred,tp_recall=rt,tp_precision=pt,recall=rec,precision=prec,f1=prf(rt,npred-pt,nt-rt)['f1']))
    # Early-tree precision: predicted events whose nearest truth mother at birth-1 is generation <=6.
    early_gt={i for i,e in enumerate(te) if e['generation']<=6}
    early_pred=set()
    for j,e in enumerate(ae):
        x=tru[tru.t==max(7,e['birth']-1)]
        if len(x):
            z=cdist([e['points'].mean(0)],x[XYZ])[0];near=x.iloc[z.argmin()]
            if z.min()<=DIV_MATCH_UM and near.generation<=6:early_pred.add(j)
    # Matched early divisions are necessarily assigned to early set.
    early_pred.update(j for i,j,c in pairs if i in early_gt)
    nt=len(early_gt);npred=len(early_pred);rt=sum(i in early_gt for i,j,c in pairs);pt=sum(j in early_pred and i in early_gt for i,j,c in pairs)
    ds.append(dict(arm=arm,first=7,last=600,scope='mother_generation_le6_spatial',n_truth=nt,n_pred=npred,tp_recall=rt,tp_precision=pt,recall=rt/nt if nt else np.nan,precision=pt/npred if npred else np.nan,f1=2*rt/(nt+npred) if nt+npred else np.nan))
    all_T7={int(k):int(k) for k in f.loc[f.t==7,'track']}
    for r in l.itertuples():
        founder,g,_=anc[int(r.track)]
        root=ancestry(r.track,p,all_T7)[2]
        trees.append(dict(arm=arm,track=r.track,parent=r.parent,first=r.first,last=r.last,founder=founder,root_T7=root,open_point=False))
    print(arm,summ[-1],flush=True)
write(pd.DataFrame(alln),'track_per_nucleus.csv');write(pd.DataFrame(summ),'track_summary.csv');write(pd.DataFrame(dm),'divisions_matched.csv');write(pd.DataFrame(ds),'division_summary.csv');write(pd.DataFrame(reach),'reach.csv');write(pd.DataFrame(cont),'continuity.csv');write(pd.DataFrame(trees),'trees.csv')

# Every eligible reference division is scored; no family exclusions.
