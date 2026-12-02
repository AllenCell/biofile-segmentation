import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from lib.core import *
tru,lin=cached('truth'); events=division_events(tru,lin,True)
context=set()
for e in events:
    for k in [e['mother'],*e['children']]:
        for t in range(e['birth']-3,e['birth']+4):context.add((t,k))
rows=[];details=[]
for inp in ['raw','dn']:
    pred=pd.read_parquet(DATA/f'cache/seg_{inp}.parquet');pred=pred[pred.volume_um3>=MIN_VOL_UM3]
    for t in range(7,601):
        a=tru[tru.t==t].reset_index(drop=True);b=pred[pred.t==t].reset_index(drop=True)
        pairs=assign_points(a[XYZ],b[XYZ]);mi={i for i,j,d in pairs};mj={j for i,j,d in pairs}
        d=cdist(a[XYZ],b[XYZ]);mit=np.array([(t,int(k)) in context for k in a.track])
        frag=sum(bool(mi) and min(d[list(mi),j])<=6 for j in range(len(b)) if j not in mj)
        merges=sum(len(b)>0 and d[i].min()<=6 and int(d[i].argmin()) in mj for i in range(len(a)) if i not in mi)
        tp=len(pairs);fp=len(b)-tp;fn=len(a)-tp
        rows.append(dict(input=inp,t=t,n_truth=len(a),n_pred=len(b),tp=tp,fp=fp,fn=fn,fragments=frag,merges=merges,mitotic_n=int(mit.sum()),mitotic_tp=sum(mit[i] for i in mi),**prf(tp,fp,fn)))
        # For context-specific precision, assign each unmatched prediction to nearest truth's context.
        # Matched predictions inherit their matched truth. FP partition is explicit and exhaustive.
        fpmit=sum(bool(mit[d[:,j].argmin()]) for j in range(len(b)) if j not in mj) if len(a) else 0
        mtp=sum(mit[i] for i in mi)
        for name,nt,xt,xf in [('mitotic',int(mit.sum()),mtp,fpmit),('interphase',int((~mit).sum()),tp-mtp,fp-fpmit)]:
            details.append(dict(input=inp,t=t,context=name,tp=xt,fp=xf,fn=nt-xt))
write(pd.DataFrame(rows),'seg_per_frame.csv');write(pd.DataFrame(details),'seg_context_per_frame.csv')
f=pd.DataFrame(rows);cf=pd.DataFrame(details);summary=[];diff=[]
scopes=[(f'T{lo}–{hi}',lo,hi,'all') for lo,hi in SCOPES]+[('mitotic',7,600,'mitotic'),('interphase',7,600,'interphase'),('late',401,600,'all')]
for scope,lo,hi,ctx in scopes:
    sample={}
    for inp in ['raw','dn']:
        x=(f if ctx=='all' else cf[cf.context==ctx]);x=x[(x.input==inp)&x.t.between(lo,hi)].sort_values('t')
        vals=x[['tp','fp','fn']].to_numpy(float);tot=vals.sum(0);rng=np.random.default_rng(SEED)
        ix=rng.integers(0,len(vals),(BOOTSTRAPS,len(vals)));boots=vals[ix].sum(1)
        den=2*boots[:,0]+boots[:,1]+boots[:,2];bf=np.divide(2*boots[:,0],den,out=np.full(BOOTSTRAPS,np.nan),where=den>0)
        bp=np.divide(boots[:,0],boots[:,0]+boots[:,1],out=np.full(BOOTSTRAPS,np.nan),where=(boots[:,0]+boots[:,1])>0)
        br=np.divide(boots[:,0],boots[:,0]+boots[:,2],out=np.full(BOOTSTRAPS,np.nan),where=(boots[:,0]+boots[:,2])>0)
        summary.append(dict(input=inp,scope=scope,first=lo,last=hi,context=ctx,frames=len(x),tp=tot[0],fp=tot[1],fn=tot[2],**prf(*tot),**{f'{metric}_{bound}':np.nanpercentile(z,q) for metric,z in [('f1',bf),('precision',bp),('recall',br)] for bound,q in [('lo',2.5),('hi',97.5)]}))
        sample[inp]=(prf(*tot)['f1'],bf)
    delta=sample['raw'][1]-sample['dn'][1]
    diff.append(dict(scope=scope,raw_minus_dn=sample['raw'][0]-sample['dn'][0],lo=np.nanpercentile(delta,2.5),hi=np.nanpercentile(delta,97.5)))
write(pd.DataFrame(summary),'seg_summary.csv');write(pd.DataFrame(diff),'seg_difference.csv')
print(pd.DataFrame(summary).query("scope in ['T7–600','mitotic','late']").to_string(index=False))
