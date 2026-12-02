"""Real B4 TIFF -> valid contiguous CTC segments -> merged tracks -> geometry check."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from lib.core import *
from concurrent.futures import ThreadPoolExecutor
f,l=cached('b4');p=parent_dict(l);out=BASE/'data/roundtrip_ctc';out.mkdir(exist_ok=True)
segments={};mapping={};rows=[];next_id=1
for k,x in f.groupby('track',sort=True):
    times=sorted(x.t.unique());runs=[]
    for t in times:
        if not runs or t!=runs[-1][-1]+1:runs.append([])
        runs[-1].append(t)
    segments[int(k)]=[]
    for ts in runs:
        label=next_id;next_id+=1;segments[int(k)].append((label,min(ts),max(ts)))
        for t in ts:mapping[(int(t),int(k))]=label
for k,segs in segments.items():
    for i,(label,b,e) in enumerate(segs):
        parent=segs[i-1][0] if i else (segments[p[k]][-1][0] if p[k] in segments else 0)
        rows.append((label,b-1,e-1,parent))
(out/'res_track.txt').write_text(''.join(' '.join(map(str,r))+'\n' for r in rows))
(out/'frame_map.txt').write_text(''.join(f't{t-1:03d} T{t:04d}\n' for t in range(1,601)))
def convert(t):
    m=tifffile.imread(B4/TRK_SUFFIX/f'fused.ome_S0_C0_T{t:04d}_tracked.tif');lut=np.zeros(int(m.max())+1,np.uint16)
    for k in np.unique(m):
        if k:lut[k]=mapping[(t,int(k))]
    dest=out/f'mask{t-1:03d}.tif'
    if not dest.exists():tifffile.imwrite(dest,lut[m],compression='zstd',photometric='minisblack')
with ThreadPoolExecutor(4) as ex:list(ex.map(convert,range(1,601)))
r,rl=load_ctc(out,out/'frame_map.txt');checks=[]
for t in range(1,601):
    a=f[f.t==t];b=r[r.t==t];pairs=assign_points(a[XYZ],b[XYZ],gate=1e6)
    checks.append(dict(t=t,n_bfs=len(a),n_roundtrip=len(b),max_error_um=max(d for i,j,d in pairs)))
a=division_events(f,l);b=division_events(r,rl);pairs=match_divisions(a,b)
write(pd.DataFrame(checks),'ctc_roundtrip.csv')
write(pd.DataFrame([dict(original_divisions=len(a),roundtrip_divisions=len(b),matched_divisions=len(pairs),n_segments=len(rows),n_tracks_after_gap_merge=len(rl))]),'ctc_roundtrip_divisions.csv')
print(pd.DataFrame(checks).describe().to_string());print('division counts',len(a),len(b),len(pairs))
