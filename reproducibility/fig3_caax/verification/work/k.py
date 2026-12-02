import csv,hashlib,json,datetime
def sha(p): return hashlib.sha256(open(p,'rb').read()).hexdigest()
def rd(p):
    with open(p,encoding='utf-8-sig',newline='') as f:
        return {r['Parameter']:r['Value'] for r in csv.DictReader(f)}
R='/mnt/d/BFS_tracking_figure/regen_test/runs/fig3/'
for rec,job in [('F3-H-S14','F3_cpdino_restored_15'),('F3-L-S03','F3_cpdino_restored_25')]:
    for arm in ['main_b223645cc','main_b223645cc_r2','pubcode_ef0a2c2b3']:
        r=json.load(open(R+f'{rec}/{arm}/result.json'))
        print(rec,arm,datetime.datetime.fromtimestamp(r['started']).isoformat(),r['params_csv_sha256'][:16],r['wrapper'],r['tree'],r['versions'], {k:v['sha256'][:16] for k,v in r['files'].items()})
    for f in ['cell','cell_before_harmonization','nuclei','nuclei_before_harmonization']:
        p=f'/mnt/f/BFS_final_figures_20260921/jobs/{job}/runs/cpdino/{rec}/a3.09_p-6_normal/{f}.tif'
        print('   published',f,sha(p)[:16])
    used=rd(R+f'{rec}/main_b223645cc/processing_parameters_used.csv')
    pin=rd('/mnt/d/BFS_tracking_figure/paper_params/fig3/F3_cpdino_restored_cellpose.csv')
    print('   used vs current pinned diffs',{k:(used.get(k),pin.get(k)) for k in set(used)|set(pin) if used.get(k)!=pin.get(k)})
print('current pinned sha',sha('/mnt/d/BFS_tracking_figure/paper_params/fig3/F3_cpdino_restored_cellpose.csv'))
