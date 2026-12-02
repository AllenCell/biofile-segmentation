import json, csv, hashlib, glob, os, collections, io
F='/mnt/f/BFS_final_figures_20260921'
def sha(p): return hashlib.sha256(open(p,'rb').read()).hexdigest()
def load(p):
    t=open(p,newline='').read()
    rows=list(csv.reader(io.StringIO(t)))
    assert rows[0]==['Parameter','Value'], rows[0]
    d={}
    for r in rows[1:]:
        assert len(r)==2, r
        assert r[0] not in d
        d[r[0]]=r[1]
    return d
def diff(a,b):
    ks=sorted(set(a)|set(b)); return {k:(a.get(k,'<missing>'),b.get(k,'<missing>')) for k in ks if a.get(k)!=b.get(k)}
idx=json.load(open('/mnt/d/BFS_tracking_figure/paper_params/INDEX.json'))
groups=[(m,i) for m in ['cpsam','cpsam_v2','cpdino','cpdino-vitb'] for i in ['raw','restored']]
out={}
for m,i in groups:
    g=f'F2_{m}_{i}'
    pin=f'/mnt/d/BFS_tracking_figure/paper_params/fig2/{g}_cellpose.csv'
    anc=f'/mnt/d/BFS_tracking_figure/paper_params/fig2/{g}_anchored.csv'
    e=idx[pin]; src=e['source']
    print('==',g,'pinned sha',sha(pin)[:16],'anchored sha',sha(anc)[:16])
    print('  index src sha match:', sha(src)==e['source_sha256'], 'anchored src same:', idx[anc]['source']==src)
    S0=load(src); P=load(pin); A=load(anc)
    print('  pinned vs source:', diff(S0,P))
    print('  anchored vs pinned:', diff(P,A))
    # all runs in group
    keyc=collections.Counter(); vals=collections.defaultdict(set); n=0
    for p in sorted(glob.glob(f'{F}/jobs/{g}_*/runs/*/processing_parameters.csv')):
        d=diff(S0,load(p)); n+=1
        for k,(a,b) in d.items(): keyc[k]+=1; vals[k].add(b)
    print('  job runs:',n,'differing keys vs source:',{k:(c,sorted(vals[k])[:4]) for k,c in keyc.items()})
    # diagnostic replacement runs
    for p in sorted(glob.glob(f'{F}/diagnostics/D_F2*_{m}_{i}_*/runs/*/processing_parameters.csv')):
        rel=p.replace(F+'/','')
        print('  DIAG',rel, diff(S0,load(p)))
