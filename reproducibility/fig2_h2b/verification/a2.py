import json
s=json.load(open('/mnt/f/BFS_final_figures_20260921/study.json'))
def short(v,n=600):
    t=json.dumps(v,indent=1); return t if len(t)<n else t[:n]+'...'
for k,v in s['figure2'].items(): print('FIG2',k, short(v,1500))
print('DIAG', short(s['diagnostic_scope'],1500))
vr=s['validated_replacements']
ks=list(vr)
print(ks)
print(short(vr[ks[0]],3000))
f2=[k for k in ks if 'F2' in k]
print(len(f2), f2)
