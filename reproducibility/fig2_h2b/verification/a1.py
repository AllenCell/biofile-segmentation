import json, collections
s=json.load(open('/mnt/f/BFS_final_figures_20260921/study.json'))
print(type(s), list(s.keys()) if isinstance(s,dict) else len(s))
for k,v in s.items():
    if isinstance(v,(list,dict)): print(k, type(v).__name__, len(v))
    else: print(k, repr(v)[:200])
jobs=s['jobs']
print(json.dumps({k:(v if not isinstance(v,(list,dict)) else type(v).__name__+str(len(v))) for k,v in jobs[0].items()},indent=1))
f2=[j for j in jobs if j['id'].startswith('F2_')]
print(len(f2))
for j in f2[:3]: print(j['id'], j.get('records'), j.get('project'), j.get('priority'))
recs=collections.Counter(r for j in f2 for r in j['records'])
print(len(recs), set(recs.values()))
print(sorted(recs)[:60])
