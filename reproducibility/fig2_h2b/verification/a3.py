import json, collections, csv, os
s=json.load(open('/mnt/f/BFS_final_figures_20260921/study.json'))
vr=s['validated_replacements']
reasons=collections.defaultdict(list)
for k,v in vr.items():
    if not k.startswith('F2'): continue
    reasons[v['reason']].append(k)
    print(k, v['corrected_receipt'].replace('/mnt/f/BFS_final_figures_20260921/',''), v.get('original_scored_predictions'), sorted(set(v)-{'corrected_receipt','original_receipt','original_receipt_sha256','reason','failed_score','original_scored_predictions'}))
for r,ks in reasons.items(): print('\nREASON:',r,'\n  ',sorted(set(k.split('/')[0] for k in ks)), len(ks))
rows=list(csv.DictReader(open('data/data/figure2_reference_options_2026-09-23/matched_cpdino/stack_scores.csv')))
print(len(rows))
pp=collections.Counter()
for r in rows:
    p=r['prediction_path'].replace('/mnt/f/BFS_final_figures_20260921/','')
    pp[p.split('/')[0]]+=1
    if r['stack'] in ('F2-H-S21','F2-H-S11','F2-L-S23') : print(r['stack'],r['model'],r['input'],p, r['reference_path'].replace('/mnt/f/BFS_final_figures_20260921/',''))
print(pp)
