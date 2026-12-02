import pandas as pd, json
a=pd.read_csv('src/data_figure4_ablation_2026-09-23_stack_scores.csv'); b=pd.read_csv('src/data_figure4_ablation_2026-09-23_superseded_stack_scores.csv')
k=['figure','stack','model','input']
m=a.merge(b,on=k,suffixes=('','_old'))
d=m[(m.prediction_sha256!=m.prediction_sha256_old)|(m.ap50!=m.ap50_old)]
print(len(a),len(b),len(m)); print(d[k+['ap50_old','ap50','n_prediction_scored_old','n_prediction_scored']].to_string())
print('ref sha changed rows', int((m.reference_sha256!=m.reference_sha256_old).sum()))
old=b.groupby(['figure','power','model','input']).ap50.mean(); new=a.groupby(['figure','power','model','input']).ap50.mean()
print((new-old)[(new-old).abs()>0])
c=json.load(open('src/data_figure4_ablation_2026-09-23_crop_corrections.json')); print(list(c.keys())); print(json.dumps({x:c[x] for x in c if x!='cases'})[:1200])
