import json,collections,re
sm=json.load(open('src/data_figure3_reference_options_2026-09-23_matched_cpdino_source_masks.json'))
print(len(sm))
c=collections.Counter(); prot=collections.Counter(); ex=collections.defaultdict(list)
for st,v in sm.items():
    for cs in v['cases']:
        p=cs['prediction_path']
        key=re.sub(r'F3_[^/]+_\d\d','F3_<job>',p)
        key=re.sub(r'F3-[HL]-S\d\d','<rec>',key)
        key=re.sub(r'/(cpsam_v2|cpsam|cpdino-vitb|cpdino)/','/<m>/',key)
        c[key]+=1; ex[key].append((st,cs['model'],cs['input']))
        prot[json.dumps(cs['protocol'],sort_keys=True)]+=1
for k,n in c.items(): print(n,k, ex[k][:6] if n<60 else '')
for k,n in prot.items(): print(n,k)
refs=collections.Counter(re.sub(r'F3-[HL]-S\d\d','<rec>',re.sub(r'_\d\d/','_<n>/',v['reference_path'])) for v in sm.values())
print(refs)
