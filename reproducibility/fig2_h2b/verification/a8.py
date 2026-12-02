import json, collections, os
s=json.load(open('/mnt/f/BFS_final_figures_20260921/study.json'))
recs=s['figure2']['records']
print(len(recs), collections.Counter(r['power'] for r in recs), collections.Counter(r['irradiance_mW_cm2'] for r in recs))
print(sorted(recs[0]))
lay=collections.defaultdict(collections.Counter)
for r in recs:
    for k,v in r['layers'].items():
        lay[k][(r['power'],os.path.dirname(v['path']))]+=1
for k,c in lay.items():
    print('LAYER',k)
    for (p,d),n in c.items(): print('   ',p,n,d)
print(collections.Counter((r['power'],tuple(r['spacing_zyx_um'])) for r in recs))
for r in recs:
    if r['id'] in ('F2-H-S00','F2-L-S00','F2-L-S21','F2-H-S21'): print(r['id'], r['scene'], r['shape_zyx'], {k:v['name'] for k,v in r['layers'].items()}, {k:v for k,v in r.items() if k not in ('layers',)})
