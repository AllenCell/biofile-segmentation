import pandas as pd
s=pd.read_csv('src/data_figure4_ablation_2026-09-23_stack_scores.csv')
x=s[(s.model=='cpsam')&(s.input=='raw')].groupby(['figure','power']).n_reference.agg(['sum','min','max','count']); print(x)
print('total n_reference over 800 cases', s.n_reference.sum())
mv=pd.read_csv('src/data_figure4_ablation_2026-09-23_miss_volume_by_depth.csv')
e=mv[mv.n_reference>=30]; f=mv[mv.n_detected>=30]
print('E bins plotted', len(e), 'F bins plotted', len(f), 'F max', f.volume_ratio_mean_pct.max().round(4), f.loc[f.volume_ratio_mean_pct.idxmax(),['figure','power','model','input','z_bin_um','n_detected']].to_dict())
print(f[(f.model=='cpsam')&(f.input=='restored')].groupby(['figure','power']).volume_ratio_mean_pct.agg(['min','max']).round(2))
