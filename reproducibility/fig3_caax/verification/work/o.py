import glob,os,datetime,csv,json
def rd(p):
    with open(p,encoding='utf-8-sig',newline='') as f: return {r['Parameter']:r['Value'] for r in csv.DictReader(f)}
pre=('denoise_','blackref_','crop_','atten','za_','zatt','z_att','voxel','preproc')
def d(a,b):
    A,B=rd(a),rd(b); return {k:(A.get(k,'<absent>'),B.get(k,'<absent>')) for k in sorted(set(A)|set(B)) if k.startswith(pre) and A.get(k)!=B.get(k)}
H='/mnt/f/CAAX_FineTuning/'
print('high pre_models_163710 vs current:',d(H+'processing_parameters_backup_pre_models_163710.csv',H+'processing_parameters.csv'))
print('high pre_run_150845 vs pre_models_163710:',d(H+'processing_parameters_backup_pre_run_20260809_150845.csv',H+'processing_parameters_backup_pre_models_163710.csv'))
L='/mnt/f/Project_3.13_single tp_3.15%_488_40.7%_640/configs/'
fs=sorted(glob.glob(L+'*.csv'))
for f in fs: print(os.path.basename(f), datetime.datetime.fromtimestamp(os.stat(f).st_mtime).isoformat()[:16])
print('low 071207 vs current', d(L+'processing_parameters_20260419_071207.csv',L+'processing_parameters.csv'))
P=rd(L+'processing_parameters.csv'); print({k:P.get(k) for k in ['za_enabled','zatt_enabled','attenuation_enabled','file_list_csv','raw','csv_filepath','project_root']})
P=rd(H+'processing_parameters.csv'); print({k:P.get(k) for k in ['file_list_csv','raw','csv_filepath','project_root']})
print([k for k in P if 'atten' in k][:30])
s=json.load(open('/mnt/f/BFS_final_figures_20260921/study.json'))
import collections
print(collections.Counter((r['power'],tuple(r['spacing_zyx_um']),r.get('irradiance_mW_cm2')) for r in s['figure3']['records']))
print(sorted(r['scene'] for r in s['figure3']['records'] if r['power']=='low')[:3])
