import json,hashlib,collections
I=json.load(open('/mnt/d/BFS_tracking_figure/paper_params/INDEX.json'))
c=collections.Counter()
for k,v in I.items():
    b=open(v['source'],'rb').read()
    c[(v['figure'], hashlib.sha256(b).hexdigest()==v['source_sha256'], hashlib.sha256(b.replace(b'\r\n',b'\n')).hexdigest()==v['source_sha256'])]+=1
print(c)
