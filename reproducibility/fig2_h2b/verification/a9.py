import json, csv, hashlib, collections, os, statistics
F='/mnt/f/BFS_final_figures_20260921'
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<22),b''): h.update(b)
    return h.hexdigest()
def loc(p):
    p=p.replace(chr(92),'/'); return '/mnt/f/'+p[3:] if p[:3] in ('F:/','f:/') else p
s=json.load(open(F+'/study.json'))
rows=list(csv.DictReader(open('data/data/figure2_reference_options_2026-09-23/matched_cpdino/stack_scores.csv')))
bad=0; refs={}
for r in rows:
    if sha(r['prediction_path'])!=r['prediction_sha256']: bad+=1; print('PRED MISMATCH',r['prediction_path'])
    refs[r['reference_path']]=r['reference_sha256']
rbad=sum(sha(p)!=h for p,h in refs.items())
print('predictions checked',len(rows),'mismatch',bad,'| references',len(refs),'mismatch',rbad)
# receipts
kw=collections.Counter(); secs=collections.defaultdict(list); ck=collections.Counter(); eng=collections.Counter(); inp=collections.Counter(); proto=collections.Counter()
for r in rows:
    res=json.load(open(os.path.dirname(r['prediction_path'])+'/result.json'))
    assert res['state']=='complete'
    c=res['eval_calls']; assert len(c)==1
    k=c[0]['kwargs']; kw[json.dumps({x:k[x] for x in sorted(k)},sort_keys=True)]+=1
    eng[c[0].get('engine')]+=1
    ck[(res['model'],res['checkpoint_sha256']==s['figure2']['model_sha256'][res['model']])]+=1
    secs[(r['power'],res['model'],res['input_condition'])].append(res['seconds'])
    want='h2b_denoised' if r['input']=='restored' else 'raw_image'
    rec=next(x for x in s['figure2']['records'] if x['id']==r['stack'])
    inp[(r['input'], loc(res['input_path'])==loc(rec['layers'][want]['path']))]+=1
    proto[json.dumps(res.get('protocol'),sort_keys=True)[:400]]+=1
print('engines',eng); print('checkpoint sha match',ck); print('input path matches record layer',inp)
print('distinct eval kwargs sets',len(kw))
for k,n in kw.most_common(): print(n,k[:700])
print('protocols',len(proto)); [print(n,p) for p,n in proto.items()]
tot=sum(sum(v) for v in secs.values()); print('total inference seconds',round(tot),'h',round(tot/3600,2))
for k in sorted(secs): print(k, 'n',len(secs[k]),'median s',round(statistics.median(secs[k]),1),'sum',round(sum(secs[k])))
# model checkpoint actual files
for m,p in s['figure2']['models'].items(): print('ckpt',m, sha(loc(p))==s['figure2']['model_sha256'][m], os.path.getsize(loc(p)))
