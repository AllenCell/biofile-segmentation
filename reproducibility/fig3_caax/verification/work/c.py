import json
r='/mnt/f/BFS_final_figures_20260921/'
s=json.load(open(r+'study.json'))
print(list(s.keys()))
for k,v in s.items():
    if isinstance(v,(dict,list)): print(k,type(v).__name__,len(v))
    else: print(k,repr(v)[:200])
f3=s['figure3']; print('figure3 keys',list(f3.keys()))
for k,v in f3.items():
    if k!='records': print(' ',k,json.dumps(v)[:1500])
rec=f3['records']; print(len(rec)); print(json.dumps(rec[0],indent=1)[:4000])
jobs=[j for j in s['jobs'] if j['id'].startswith('F3_')]; print(len(jobs)); print(json.dumps(jobs[0])[:800])
print([ (j['id'],j['records']) for j in jobs if 'cpdino_restored' in j['id']])
