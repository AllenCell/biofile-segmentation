import json,hashlib,csv,collections
def sha(p): return hashlib.sha256(open(p,'rb').read()).hexdigest()
def rd(p):
    with open(p,encoding='utf-8-sig',newline='') as f:
        rows=list(csv.reader(f))
    hdr=rows[0]; d={}
    for r in rows[1:]:
        if r: d[r[0]]=r[1] if len(r)>1 else ''
    return hdr,d
I=json.load(open('/mnt/d/BFS_tracking_figure/paper_params/INDEX.json'))
for k,v in I.items():
    if v['figure']!='fig3': continue
    print('==',k.split('/')[-1]); 
    print('  source',v['source']); print('  idx_src_sha',v['source_sha256'],'actual',sha(v['source']), 'MATCH' if sha(v['source'])==v['source_sha256'] else 'MISMATCH')
    print('  pinned sha', sha(k)); print('  tile_grid',v.get('seg_tile_grid'),'halo',v.get('seg_tile_grid_halo'))
    print('  use',v['use']); print('  note',v['note'])
    h1,a=rd(v['source']); h2,b=rd(k)
    print('  hdr',h1,h2, 'nrows',len(a),len(b))
    diff=[(x,a.get(x,'<absent>'),b.get(x,'<absent>')) for x in sorted(set(a)|set(b)) if a.get(x)!=b.get(x)]
    print('  diffs',diff)
