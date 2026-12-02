import glob,os,datetime,csv
for root in ['/mnt/f/CAAX_FineTuning','/mnt/f/Project_3.13_single tp_3.15%_488_40.7%_640']:
    for st in ['Raw_Crop','BROffsetCorrected_Crop','BROffsetCorrected_AttenuationCorrected_Crop','BROffsetCorrected_AttenuationCorrected_Denoised_Crop']:
        fs=glob.glob(f'{root}/preprocessed/{st}/*/*_T0001.tif')
        if not fs: print(root,st,'none'); continue
        m=[os.stat(f).st_mtime for f in fs]
        print(root.split('/')[-1],st,len(fs),datetime.datetime.fromtimestamp(min(m)).isoformat()[:16],datetime.datetime.fromtimestamp(max(m)).isoformat()[:16])
    for f in sorted(glob.glob(root+'/preprocessed/*/*.json'))[:5]+sorted(glob.glob(root+'/preprocessed/*.json'))[:5]: print('  json',f)
def rd(p):
    with open(p,encoding='utf-8-sig',newline='') as f: return {r['Parameter']:r['Value'] for r in csv.DictReader(f)}
H=rd('/mnt/f/CAAX_FineTuning/processing_parameters.csv'); L=rd('/mnt/f/Project_3.13_single tp_3.15%_488_40.7%_640/configs/processing_parameters.csv')
keys=[k for k in sorted(set(H)|set(L)) if k.startswith(('denoise_','br_','black','atten','za_','z_att','crop','prep','voxel','cp3','bfs_version','app_version')) ]
for k in keys: print(k,'|',H.get(k,'<absent>'),'|',L.get(k,'<absent>'))
