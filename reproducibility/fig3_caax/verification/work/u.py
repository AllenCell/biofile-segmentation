import tifffile,numpy as np
J='/mnt/f/BFS_final_figures_20260921/jobs/'
for rec,n in [('F3-H-S00','00'),('F3-H-S03','05')]:
    a={m:tifffile.imread(f'{J}F3_{m}_restored_{n}/runs/{m}/{rec}/a3.09_p-6_normal/nuclei.tif') for m in ['cpdino','cpsam_v2','cpdino-vitb']}
    ref=a['cpdino']
    for m,v in a.items():
        print(rec,m,'labels',len(np.unique(v))-1,'fg voxels',int((v>0).sum()),'fg disagreement vs cpdino-job',int(((v>0)!=(ref>0)).sum()), 'label-identical voxels frac', round(float((v==ref).mean()),6))
