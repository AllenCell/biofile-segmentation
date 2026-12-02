import json, os, hashlib, csv, time
F='/mnt/f/BFS_final_figures_20260921'
def loc(p):
    p=p.replace(chr(92),'/'); return '/mnt/f/'+p[3:] if p[:3] in ('F:/','f:/') else p
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<24),b''): h.update(b)
    return h.hexdigest()
s=json.load(open(F+'/study.json'))
recs={r['id']:r for r in s['figure2']['records']}
ok=0; bad=[]
for r in recs.values():
    for k in ('raw_image','h2b_denoised'):
        L=r['layers'][k]; st=os.stat(loc(L['path']))
        if st.st_size==L['bytes'] and st.st_mtime_ns==L['mtime_ns']: ok+=1
        else: bad.append((r['id'],k,st.st_size,L['bytes'],st.st_mtime_ns,L['mtime_ns']))
print('inputs size+mtime unchanged',ok,'of',2*len(recs),'bad',bad[:5])
rows=list(csv.DictReader(open('data/data/figure2_reference_options_2026-09-23/matched_cpdino/stack_scores.csv')))
recsha={}
for row in rows:
    res=json.load(open(os.path.dirname(row['prediction_path'])+'/result.json'))
    recsha.setdefault((row['stack'],row['input']),set()).add(res['input_sha256'])
print('distinct input sha per (stack,input) across 4 models: max', max(len(v) for v in recsha.values()))
t=time.time()
for rid in ('F2-H-S24','F2-L-S21'):
    for k,inp in (('raw_image','raw'),('h2b_denoised','restored')):
        p=loc(recs[rid]['layers'][k]['path']); h=sha(p)
        print(rid,inp,p.split('/')[-1],h[:16],'== receipt',h in recsha[(rid,inp)])
    # raw sha used for CNR in stack_scores
    print(rid,'stack_scores raw_sha256 matches raw file', next(r['raw_sha256'] for r in rows if r['stack']==rid)==sha(loc(recs[rid]['layers']['raw_image']['path'])))
P='/mnt/f/Project_3.13_single tp_25%_488_40.6%_640'
a=sha(P+'/Training/BROffsetCorrected_AttenuationCorrected_Denoised_Crop_nuclei_train/3500008161_20251118_Nikon1_25.23_40.6_S24_C1_T0001.tif')
b=sha(P+'/preprocessed/BROffsetCorrected_AttenuationCorrected_Denoised_Crop/3500008161_20251118_Nikon1_25.23_40.6_S24/3500008161_20251118_Nikon1_25.23_40.6_S24_C1_T0001.tif')
c=sha(P+'/Training/Raw_Crop_nuclei_train/3500008161_20251118_Nikon1_25.23_40.6_S24_C1_T0001.tif')
d=sha(P+'/preprocessed/Raw_Crop/3500008161_20251118_Nikon1_25.23_40.6_S24/3500008161_20251118_Nikon1_25.23_40.6_S24_C1_T0001.tif')
print('S24 restored training copy == preprocessed',a==b,a[:16]); print('S24 raw training copy == preprocessed Raw_Crop',c==d,c[:16])
print('secs',round(time.time()-t))
