import json
s=json.load(open('/mnt/f/BFS_figure4_ablation_20260923/study.json'))
print(list(s.keys()))
print(len(s['jobs']), s['jobs'][0])
for k in ['figure2','figure3']:
    f=s[k]; print(k, list(f.keys()))
    r=f['records'][0]; print(json.dumps({kk:(vv if not isinstance(vv,dict) else list(vv.keys())) for kk,vv in r.items()},indent=0)[:2500])
    print('n records', len(f['records']))
    for kk in f:
        if kk!='records': print(kk, json.dumps(f[kk])[:1500])
for k in s:
    if k not in ('jobs','figure2','figure3'): print(k, json.dumps(s[k])[:800])
