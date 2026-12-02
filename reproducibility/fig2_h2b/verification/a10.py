import pandas as pd, numpy as np, hashlib, os, glob
B='data/data/figure2_reference_options_2026-09-23/matched_cpdino/'
ss=pd.read_csv(B+'stack_scores.csv'); ms=pd.read_csv(B+'model_summary.csv'); ap=pd.read_csv(B+'figure_2_nuclei_ap.csv'); aps=pd.read_csv(B+'ap_per_stack.csv'); cur=pd.read_csv(B+'figure_2_nuclei_depth_and_cnr.csv')
g=ss.groupby(['power','model','input'])[['ap50','mean_best_iou','recall05','n_reference','n_prediction_scored']].mean().reset_index()
m=ms.merge(g,on=['power','model','input'],suffixes=('','_re'))
for c in ['ap50','mean_best_iou','recall05','n_reference','n_prediction_scored']: print(c,'max abs diff', float((m[c]-m[c+'_re']).abs().max()))
print('ref totals', ss[(ss.model=='cpdino')&(ss.input=='restored')].groupby('power').n_reference.sum().to_dict())
print(aps.columns.tolist(), len(aps))
a=aps.groupby(['power','model','input','iou_threshold']).ap.mean().reset_index()
a['condition']=a.input.replace({'restored':'preprocessed'})
x=ap.merge(a,on=['power','model','condition','iou_threshold'],suffixes=('','_re'))
print('figure AP rows',len(ap),'merged',len(x),'max diff',float((x.ap-x.ap_re).abs().max()))
a50=aps[aps.iou_threshold==0.5].merge(ss,on=['stack','model','input'])
print('ap_per_stack@0.5 vs stack_scores ap50 max diff', float((a50.ap-a50.ap50).abs().max()))
print(ap[ap.iou_threshold.isin([0.5,0.75,0.9])].pivot_table(index=['power','model','condition'],columns='iou_threshold',values='ap').round(4).to_string())
print(cur.groupby(['power','row']).x.agg(['min','max','count']).to_string())
print('n>=30 all', (cur.n>=30).all())
T='/mnt/f/BFS_figure2_reference_options_20260923/tables'
for f in sorted(os.listdir(T)):
    p=os.path.join(T,f)
    if os.path.isfile(p):
        h=hashlib.sha256(open(p,'rb').read()).hexdigest(); q=B+f
        print('F: table',f,h[:16],'branch',hashlib.sha256(open(q,'rb').read()).hexdigest()[:16] if os.path.exists(q) else '-')
