import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from lib.core import *
from concurrent.futures import ThreadPoolExecutor
for name in ['truth']+ARMS+['b4']:
    print('Loading',name,flush=True)
    if name=='truth':f,l=load_truth()
    elif name=='b4':f,l=load_bfs(B4/TRK_SUFFIX)
    elif name.startswith('bfs'):f,l=load_bfs(trk_dir(name))
    else:f,l=load_ctc(arm_dir(name)/'RES',arm_dir(name)/'frame_map.txt')
    assert not f.duplicated(['t','track']).any()
    assert np.isfinite(f[XYZ+['volume_um3']]).all().all()
    f.sort_values(['t','track']).to_parquet(DATA/f'cache/{name}.parquet',index=False)
    l.sort_values('track').to_csv(DATA/f'cache/{name}_lineage.csv',index=False)
    print(name,len(f),len(l),flush=True)
for inp in ['raw','dn']:
    print('Segmentation centroids',inp,flush=True)
    def one(t):return mask_stats(seg_path(inp,t),t)
    with ThreadPoolExecutor(4) as ex: f=pd.concat(ex.map(one,range(7,601)),ignore_index=True)
    f.sort_values(['t','track']).to_parquet(DATA/f'cache/seg_{inp}.parquet',index=False)
    print(inp,len(f),flush=True)
