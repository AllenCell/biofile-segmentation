import csv, io
def load(p):
    with open(p, encoding='utf-8-sig', newline='') as f: return {r['Parameter']:r['Value'] for r in csv.DictReader(f)}
R='/mnt/d/BFS_tracking_figure/regen_test/runs/fig2'
pin=load('/mnt/d/BFS_tracking_figure/paper_params/fig2/F2_cpdino_restored_cellpose.csv')
for rec,job in [('F2-H-S22','45'),('F2-L-S08','20')]:
    used=load(f'{R}/{rec}/main_b223645cc/processing_parameters_used.csv')
    src=load(f'/mnt/f/BFS_final_figures_20260921/jobs/F2_cpdino_restored_{job}/runs/{rec}/processing_parameters.csv')
    d=lambda a,b:{k:(a.get(k),b.get(k)) for k in sorted(set(a)|set(b)) if a.get(k)!=b.get(k)}
    print(rec,'used vs current pinned:',d(used,pin))
    print(rec,'used vs published run csv:',d(src,used))
