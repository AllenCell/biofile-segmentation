import json,csv,glob,collections,os
def rd(p):
    with open(p,encoding='utf-8-sig',newline='') as f:
        return {r['Parameter']:r['Value'] for r in csv.DictReader(f)}
pin='/mnt/d/BFS_tracking_figure/paper_params/fig3/F3_{m}_{i}_cellpose.csv'
sm=json.load(open('src/data_figure3_reference_options_2026-09-23_matched_cpdino_source_masks.json'))
agg=collections.defaultdict(collections.Counter); n=collections.Counter(); vals=collections.defaultdict(set)
for st,v in sm.items():
    for cs in v['cases']:
        p=cs['prediction_path']
        if '/jobs/F3_' in p: continue
        kind='zsmooth' if 'z_smoothing' in p else 'noroi'
        c=os.path.join(os.path.dirname(p),'processing_parameters.csv')
        P=rd(pin.format(m=cs['model'],i=cs['input'])); Q=rd(c)
        n[kind]+=1
        for k in set(P)|set(Q):
            if P.get(k)!=Q.get(k):
                agg[kind][k]+=1; vals[(kind,k)].add((P.get(k,'<absent>'),Q.get(k,'<absent>')) if k not in ('project_root',) else ('..','..'))
for kind in n:
    print(kind,n[kind])
    for k,c in sorted(agg[kind].items()): print('  ',k,c,sorted(vals[(kind,k)])[:4])
P=rd(pin.format(m='cpdino',i='restored'))
keys=[k for k in P if k.startswith(('seg_','anisotropy','voxel','cp3','denoise'))]
for k in sorted(keys): print(k,'=',P[k])
