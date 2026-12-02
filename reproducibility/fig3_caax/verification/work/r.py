import json
m=json.load(open('src/f3mr_metadata.json'))
for p,v in m['powers'].items():
    md=v['metadata']; print(p,v['asset'],v['asset_sha256'][:16], list(md.keys())[:40])
    print(' scene',md.get('scene'),'depths',md.get('depths_um'),md.get('z_um'))
    for k,s in md.get('sources',{}).items(): print('  ',k,str(s.get('path',''))[-95:],str(s.get('sha256',''))[:16])
