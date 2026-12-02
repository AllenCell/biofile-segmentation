import json,hashlib,time,glob,csv,collections,os
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''): h.update(b)
    return h.hexdigest()
t=time.time()
sm=json.load(open('src/data_figure3_reference_options_2026-09-23_matched_cpdino_source_masks.json'))
ok=bad=0; badl=[]
for st,v in sm.items():
    if sha(v['reference_path'])==v['reference_sha256']: ok+=1
    else: bad+=1; badl.append(st)
    for c in v['cases']:
        if c['model']=='cpdino' and c['input']=='restored': 
            assert c['prediction_sha256']==v['reference_sha256'] and c['prediction_path']==v['reference_path']
            continue
        if sha(c['prediction_path'])==c['prediction_sha256']: ok+=1
        else: bad+=1; badl.append((st,c['model'],c['input']))
print('matched ref+pred sha ok',ok,'bad',bad,badl[:5], round(time.time()-t))
# historical refs
s=json.load(open('/mnt/f/BFS_final_figures_20260921/study.json'))
n=same=0
for r in s['figure3']['records']:
    ref=r['layers']['reference']['path'].replace('F:/','/mnt/f/')
    pw='high' if r['power']=='high' else 'low'
    src=ref.replace(f'CAAX_gt_cpdino_{pw}/','CAAX_eval_25stacks_%s/preprocessed/model_cpdino/eval_masks/'%pw)
    src=os.path.join(os.path.dirname(os.path.dirname(src)), os.path.basename(src))
    a,b=sha(ref),sha(src); n+=1; same+= a==b
print('historical ref identical to CAAX_eval_25stacks_*/preprocessed/model_cpdino/eval_masks:',same,'/',n, round(time.time()-t))
