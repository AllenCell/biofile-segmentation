import json, collections, re
s=json.load(open('/mnt/f/BFS_figure4_ablation_20260923/study.json'))
for fk in ['figure2','figure3']:
    recs=s[fk]['records']
    groups=collections.defaultdict(list)
    for r in recs:
        groups[r['power']].append(r)
    for p,rs in groups.items():
        print('==',fk,p,len(rs), 'irr', set(r['irradiance_mW_cm2'] for r in rs), 'spacing', set(tuple(r['spacing_zyx_um']) for r in rs))
        print(' scenes', [r['scene'] for r in rs][:3], '...')
        r=rs[0]
        for k,v in r['layers'].items():
            print('  ',k, {kk:vv for kk,vv in v.items() if kk!='shape_zyx'} if isinstance(v,dict) else v)
        print('  other keys', {k:v for k,v in r.items() if k not in('layers',)})
print(json.dumps(s['jobs'][40:],indent=0)[:3000])
