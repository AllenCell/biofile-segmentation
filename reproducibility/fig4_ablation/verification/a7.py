import json, hashlib, time
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda: f.read(16<<20), b''): h.update(b)
    return h.hexdigest()
def L(v):
    v=v.replace(chr(92),'/'); return '/mnt/'+v[0].lower()+v[2:] if v[1]==':' else v
t=time.time()
P='/mnt/f/Project_3.13_single tp_25%_488_40.6%_640/preprocessed/'
sc='3500008161_20251118_Nikon1_25.23_40.6_S24'
for st,exp in [('Raw_Crop','7c8632a5d55baaade938e3a3d6151fb0e4da509c707df7b8bffb81ab96df2287'),('BROffsetCorrected_AttenuationCorrected_Denoised_Crop','50d71c3883965e2ad6572871ec16b67db429b1def74ab82f244308567f6229a8')]:
    h=sha(f'{P}{st}/{sc}/{sc}_C1_T0001.tif'); print('F2-H-S24',st,'preprocessed C1 sha',h[:16],'== Training copy used by endpoint' if h==exp else '!= Training copy '+exp[:16])
inp=json.load(open('/mnt/f/BFS_figure4_ablation_20260923/provenance/stage_inputs.json'))
print('stage_inputs', len(inp), 'total bytes', sum(r['bytes'] for r in inp))
sample=[r for r in inp if r['stack'] in ('F2-L-S21','F3-L-S00','F2-H-S24')]
for r in sample:
    h=sha(L(r['path'])); print('STAGE', r['stack'], r['stage'], 'C%d'%r['channel'], h==r['sha256'], h[:16], r['bytes'])
al=json.load(open('/mnt/f/BFS_figure4_ablation_20260923/provenance/stage_alignment.json'))
print('alignment rows', len(al), 'min br_atten corr', min(a['br_atten_correlation'] for a in al), 'max offset spread', max(a['camera_offset_z_spread_max_adu'] for a in al), 'min raw_br corr', min(a['raw_br_correlation'] for a in al))
print('sec', round(time.time()-t))
