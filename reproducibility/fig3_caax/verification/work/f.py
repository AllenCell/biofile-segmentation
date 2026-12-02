import json,csv,glob,collections
def rd(p):
    with open(p,encoding='utf-8-sig',newline='') as f:
        return {r['Parameter']:r['Value'] for r in csv.DictReader(f)}
pin='/mnt/d/BFS_tracking_figure/paper_params/fig3/F3_{m}_{i}_cellpose.csv'
s=json.load(open('/mnt/f/BFS_final_figures_20260921/study.json'))
recs={r['id']:r for r in s['figure3']['records']}
vr=s['validated_replacements']
print('validated_replacements keys sample', list(vr)[:60])
summary=collections.Counter()
for m in ['cpsam','cpsam_v2','cpdino','cpdino-vitb']:
    for i in ['raw','restored']:
        P=rd(pin.format(m=m,i=i))
        files=sorted(glob.glob(f'/mnt/f/BFS_final_figures_20260921/jobs/F3_{m}_{i}_*/runs/{m}/*/a3.09_p-6_normal/processing_parameters.csv'))
        dk=collections.Counter()
        for p in files:
            Q=rd(p)
            for k in set(P)|set(Q):
                if P.get(k)!=Q.get(k): dk[k]+=1
        print(m,i,'n case csv',len(files),'keys differing from pinned (count of cases):',dict(dk))
