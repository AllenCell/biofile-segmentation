import csv, json, collections, os, hashlib, pickle
from concurrent.futures import ThreadPoolExecutor
M='src/data_figure4_ablation_2026-09-23_mask_manifest.csv'
rows=list(csv.DictReader(open(M)))
preds=[r for r in rows if r['role']=='prediction']
def readcsv(p):
    with open(p,encoding='utf-8-sig',newline='') as f:
        return {r['Parameter']:r['Value'] for r in csv.DictReader(f)}
data={}
for r in preds:
    d=os.path.dirname(r['path']); c=os.path.join(d,'processing_parameters.csv')
    data[(r['stack'],r['model'],r['input'])]=(c,readcsv(c))
pickle.dump(data,open('csvs.pkl','wb'))
groups=collections.defaultdict(list)
for (st,m,i),(c,p) in data.items():
    groups[(st[:2],m,i)].append((st,c,p))
allvary=collections.Counter()
for g,mem in sorted(groups.items()):
    keys=set().union(*[set(p) for _,_,p in mem])
    vary={}
    for k in sorted(keys):
        vals=collections.Counter(p.get(k,'<MISSING>') for _,_,p in mem)
        if len(vals)>1: vary[k]=vals
    print('==',g,len(mem),'nkeys',len(keys),'varying',len(vary))
    for k,v in vary.items():
        allvary[k]+=1
        if len(v)<=4: print('   ',k,dict(v))
        else: print('   ',k,len(v),'distinct; e.g.',list(v)[:2])
print(allvary)
