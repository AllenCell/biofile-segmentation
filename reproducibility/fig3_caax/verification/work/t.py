import csv,collections
p='/mnt/c/dev/BFS_cell_fragment_harmonization/BFS/review/segmentation/ANNOTATE_FIGURE3.csv'
rows=list(csv.DictReader(open(p,encoding='utf-8-sig')))
cols=['verdict','issue_type','membrane_boundary','nucleus_association']
hdr=list(rows[0].keys()); i=hdr.index('verdict'); print('user cols',hdr[i:])
filled=collections.Counter()
for r in rows:
    for c in hdr[i:]:
        if (r.get(c) or '').strip(): filled[c]+=1
print(len(rows),'rows; non-empty user columns:',dict(filled))
