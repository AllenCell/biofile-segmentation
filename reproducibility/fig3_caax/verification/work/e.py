import json,hashlib,os,glob
def h(b): return hashlib.sha256(b).hexdigest()
I=json.load(open('/mnt/d/BFS_tracking_figure/paper_params/INDEX.json'))
for fig in ['fig2','fig3','fig5','training']:
    ok=bad=0
    for k,v in I.items():
        if v['figure']!=fig: continue
        b=open(v['source'],'rb').read()
        if h(b)==v['source_sha256']: ok+=1
        else: bad+=1
    print(fig,'match',ok,'mismatch',bad)
k='/mnt/d/BFS_tracking_figure/paper_params/fig3/F3_cpdino_restored_cellpose.csv'
v=I[k]; b=open(v['source'],'rb').read()
print('crlf' , b.count(b'\r\n'), 'lf', b.count(b'\n'), 'bom', b[:3])
cands={'raw':b,'lf':b.replace(b'\r\n',b'\n'),'crlf':b.replace(b'\r\n',b'\n').replace(b'\n',b'\r\n')}
for n,c in cands.items(): print(n,h(c)==v['source_sha256'])
print(os.stat(v['source']))
# search all F3 a3.09_p-6_normal csv for the index sha
target=v['source_sha256']
for p in glob.glob('/mnt/f/BFS_final_figures_20260921/jobs/F3_cpdino_restored_*/runs/cpdino/*/*/processing_parameters.csv'):
    if h(open(p,'rb').read())==target: print('FOUND',p)
# pinned file vs source with crlf
pb=open(k,'rb').read(); print('pinned crlf',pb.count(b'\r\n'))
