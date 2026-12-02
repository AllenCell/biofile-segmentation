"""Physical-coordinate loaders and metrics. No BFS import; inputs are read-only."""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
import tifffile
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from config import *
XYZ = ['z_um','y_um','x_um']
COLS = ['t','track',*XYZ,'volume_um3']
def write(df,name):
    df.to_csv(DATA/name,index=False,float_format='%.10g')
def mask_stats(path,t):
    m=path if isinstance(path,np.ndarray) else tifffile.imread(path)
    ids=np.unique(m); ids=ids[ids>0]
    # Sparse foreground avoids allocating three full-volume coordinate arrays.
    zz,yy,xx=np.nonzero(m); labels=m[zz,yy,xx]
    if not len(ids): return pd.DataFrame(columns=COLS)
    n=int(ids.max())+1
    count=np.bincount(labels,minlength=n)
    coords=[np.bincount(labels,weights=x,minlength=n)[ids]/count[ids]*s for x,s in zip((zz,yy,xx),SCALE_UM)]
    return pd.DataFrame(dict(t=t,track=ids,z_um=coords[0],y_um=coords[1],x_um=coords[2],volume_um3=count[ids]*SCALE_UM.prod()))
def load_truth():
    f=pd.read_parquet(TRUTH/'viewer_project/features/features.parquet').rename(columns={'timepoint':'t','track_id':'track',**{f'centroid_{x}_um':f'{x}_um' for x in 'zyx'}})
    l=pd.read_csv(TRUTH/'lineage.csv').rename(columns={'track_id':'track','parent_id':'parent'})
    l['parent']=l.parent.fillna(0).astype(int)
    return f[COLS+['founder','generation']],l

def make_lineage(f,parent):
    l=f.groupby('track').t.agg(first='min',last='max').reset_index()
    l['parent']=[int(parent.get(k) or 0) for k in l.track]
    return l

def load_bfs(path):
    path=Path(path)
    if path.is_dir(): path=path/'tracking_data.json'
    j=json.loads(path.read_text()); rows=[]; parent={}
    for k,ds in j['tracks'].items():
        k=int(k); ds=sorted(ds,key=lambda x:x['timepoint'])
        parent[k]=int(ds[0].get('parent_id') or 0)
        for d in ds:
            rows.append([int(d['timepoint']),k,* (np.array(d['centroid'])*SCALE_UM),float(d.get('volume_um3',d['area']*SCALE_UM.prod()))])
    f=pd.DataFrame(rows,columns=COLS)
    # One nucleus per track/frame, including multi-piece detections.
    for col in XYZ: f[col]*=f.volume_um3
    f=f.groupby(['t','track'],as_index=False)[XYZ+['volume_um3']].sum()
    for col in XYZ: f[col]/=f.volume_um3
    return f,make_lineage(f,parent)

def ctc_mapping(res,frame_map):
    rows=np.loadtxt(Path(res)/'res_track.txt',dtype=int,ndmin=2)
    fmap={int(a[1:]):int(b[1:]) for a,b in (line.split() for line in Path(frame_map).read_text().splitlines() if line.strip())}
    p={int(k):int(pa) for k,b,e,pa in rows}; kids=children(p); memo={}
    def canonical(k,seen=None):
        if k in memo:return memo[k]
        seen=set() if seen is None else seen
        if k in seen:raise ValueError('cycle in CTC lineage')
        seen.add(k); pa=p[k]
        memo[k]=canonical(pa,seen) if pa and len(kids[pa])==1 else k
        return memo[k]
    for k in p:canonical(k)
    merged={memo[k]:(memo[pa] if pa else 0) for k,pa in p.items() if not pa or memo[k]!=memo[pa]}
    return rows,fmap,memo,merged

def load_ctc(res,frame_map):
    from concurrent.futures import ThreadPoolExecutor
    rows,fmap,mapping,parent=ctc_mapping(res,frame_map)
    paths=sorted(Path(res).glob('mask*.tif'))
    def one(path):return mask_stats(path,fmap[int(path.stem[4:])])
    with ThreadPoolExecutor(4) as ex: f=pd.concat(ex.map(one,paths),ignore_index=True)
    f['track']=f.track.map(mapping)
    assert not f.duplicated(['t','track']).any(),'overlapping CTC gap segments'
    return f,make_lineage(f,parent)

def children(parent):
    d=defaultdict(list)
    for k,p in parent.items():
        if p:d[int(p)].append(int(k))
    return {k:sorted(v) for k,v in d.items()}

def parent_dict(l):return dict(zip(l.track.astype(int),l.parent.astype(int)))

def assign_points(a,b,gate=MATCH_UM):
    if len(a)==0 or len(b)==0:return []
    d=cdist(np.asarray(a),np.asarray(b))
    r,c=linear_sum_assignment(np.where(d<=gate,d,1e9))
    return [(int(i),int(j),float(d[i,j])) for i,j in zip(r,c) if d[i,j]<=gate]

def match_frame(tru,pred):
    pred=pred[pred.volume_um3>=MIN_VOL_UM3]
    return [(int(tru.iloc[i].track),int(pred.iloc[j].track),d) for i,j,d in assign_points(tru[XYZ],pred[XYZ])]

def ancestry(track,parent,anchors):
    """Anchor at T7, not the common T1 progenitor; count multi-child branches."""
    kids=children(parent);seen=set();k=int(track);g=0
    while k and k not in seen:
        if k in anchors:return anchors[k],g,k
        seen.add(k);p=parent.get(k,0)
        if p:g+=1
        k=p
    return 0,-1,0

def prf(tp,fp,fn):
    return {'precision':tp/(tp+fp) if tp+fp else np.nan,'recall':tp/(tp+fn) if tp+fn else np.nan,'f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else np.nan}

def division_events(f,l,truth=False):
    p=parent_dict(l);kids=children(p);first=f.sort_values('t').groupby('track').first();idx=l.set_index('track');events=[]
    for mother,ks in sorted(kids.items()):
        if len(ks)<2 or (truth and len(ks)!=2):continue
        if min(int(idx.loc[k,'first']) for k in ks if k in idx.index)<7:continue
        ks=[k for k in ks if k in first.index]
        if len(ks)<2:continue
        ds=first.loc[ks];birth=int(ds.t.min())
        if birth<7 or birth>600:continue
        events.append(dict(mother=mother,birth=birth,children=ks,points=ds[XYZ].to_numpy(),births=ds.t.to_numpy(int),generation=int(idx.loc[mother,'generation']) if truth else -1))
    return events

def match_divisions(tru,pred):
    if not tru or not pred:return []
    cost=np.full((len(tru),len(pred)),1e9)
    for i,a in enumerate(tru):
        for j,b in enumerate(pred):
            if abs(a['birth']-b['birth'])>DIV_FRAME_TOL:continue
            d=cdist(a['points'],b['points'])
            valid=(d<=DIV_MATCH_UM)&(np.abs(a['births'][:,None]-b['births'][None,:])<=DIV_FRAME_TOL)
            r,c=linear_sum_assignment(np.where(valid,d,1e9))
            if len(r)==2 and valid[r,c].all():cost[i,j]=abs(a['birth']-b['birth'])+d[r,c].mean()
    r,c=linear_sum_assignment(cost)
    return [(int(i),int(j),float(cost[i,j])) for i,j in zip(r,c) if cost[i,j]<1e8]

def cached(name):return pd.read_parquet(DATA/f'cache/{name}.parquet'),pd.read_csv(DATA/f'cache/{name}_lineage.csv')
