import json,csv,glob,collections
s=json.load(open('/mnt/f/BFS_final_figures_20260921/study.json'))
vr=s['validated_replacements']
print(json.dumps(vr['F3-L-S14/cpsam/raw'],indent=1)[:5000])
print(json.dumps(vr['F3-L-S24/cpdino/restored'],indent=1)[:3000])
