import pickle, collections
data=pickle.load(open('csvs.pkl','rb'))
EXC={'project_root','seg_gpu_device','seg_gpu_devices'}
combo=collections.defaultdict(lambda: collections.defaultdict(list))
for (st,m,i),(c,p) in sorted(data.items()):
    key=(p['seg_roi_enable'].lower(), p.get('seg_flow_enable_percentile_stretch','').lower())
    combo[(st[:2],m,i)][key].append(st)
for g,d in sorted(combo.items()):
    print(g, {k:(len(v) if len(v)>10 else v) for k,v in d.items()})
# compare across stages and models, excluding EXC + roi/stretch
def core(p): return {k:v for k,v in p.items() if k not in EXC|{'seg_roi_enable','seg_flow_enable_percentile_stretch'}}
for fig in ['F2','F3']:
    base=None
    for m in ['cpsam','cpdino']:
        for i in ['raw','br','br_atten','restored']:
            mem=[core(p) for (st,mm,ii),(c,p) in data.items() if st[:2]==fig and mm==m and ii==i]
            assert all(x==mem[0] for x in mem)
            if base is None: base=(m,i,mem[0]); print(fig,'base',m,i); continue
            diff={k:(base[2].get(k),mem[0].get(k)) for k in set(base[2])|set(mem[0]) if base[2].get(k)!=mem[0].get(k)}
            print(fig,m,i,'vs',base[0],base[1],':',diff)
