import csv,itertools,json
def rd(p):
    with open(p,encoding='utf-8-sig',newline='') as f:
        return {r['Parameter']:r['Value'] for r in csv.DictReader(f)}
pin='/mnt/d/BFS_tracking_figure/paper_params/fig3/F3_{m}_{i}_cellpose.csv'
M=['cpsam','cpsam_v2','cpdino','cpdino-vitb']
base=rd(pin.format(m='cpdino',i='restored'))
for m in M:
  for i in ['raw','restored']:
    Q=rd(pin.format(m=m,i=i))
    print(m,i,{k:Q.get(k) for k in set(base)|set(Q) if base.get(k)!=Q.get(k)})
# project.json of a raw job
pj=json.load(open('/mnt/f/BFS_final_figures_20260921/jobs/F3_cpsam_raw_00/project.json'))
print(pj.keys()); print(pj.get('input_condition'), pj.get('matched_restored_project')); print(json.dumps(pj['experiment']))
print(json.dumps(pj['models'])); print(pj.get('engine_cache_root'))
r=[x for x in pj['records'] if x['id']=='F3-H-S00'][0]
for k,v in r['layers'].items(): print(k, v.get('path'), v.get('sha256','')[:16])
