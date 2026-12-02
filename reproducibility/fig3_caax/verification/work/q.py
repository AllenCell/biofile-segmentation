import csv,collections,statistics as st
rows=list(csv.DictReader(open('src/mc_stack_scores.csv')))
print('rows',len(rows))
g=collections.defaultdict(list)
for r in rows: g[(r['power'],r['model'],r['input'])].append(r)
refs={}
for p in ['high','low']:
    stacks={r['stack']:int(r['n_reference']) for r in rows if r['power']==p}
    print(p,'scenes',len(stacks),'total refs',sum(stacks.values()))
print('power model input  n  meanAP50  meanRecall  meanIoU  minAP50 maxAP50')
for k in sorted(g):
    v=g[k]; a=[float(x['ap50']) for x in v]
    print(k,len(v),round(st.mean(a),6),round(st.mean(float(x['recall05']) for x in v),6),round(st.mean(float(x['mean_best_iou']) for x in v),6),round(min(a),4),round(max(a),4))
# AP curve file at 0.5 vs mean
ap=list(csv.DictReader(open('src/mc_figure_3_cell_by_nuclei_expand_ap.csv')))
print('ap rows',len(ap), collections.Counter(r['condition'] for r in ap))
cmap={'preprocessed':'restored','raw':'raw'}
mx=0
for r in ap:
    if abs(float(r['iou_threshold'])-0.5)<1e-9:
        k=(r['power'],r['model'],cmap[r['condition']]); m=st.mean(float(x['ap50']) for x in g[k]); mx=max(mx,abs(m-float(r['ap'])))
print('max |curve AP@0.5 - mean stack ap50|',mx)
for r in ap:
    if r['model']=='cpsam' and r['iou_threshold'] in ('0.5','0.75','0.9'): print(r['power'],r['condition'],r['iou_threshold'],r['ap'])
# replacements
for r in rows:
    if r['stack'] in ('F3-L-S14','F3-L-S24') and r['model']=='cpsam': print(r['stack'],r['input'],r['ap50'],r['prediction_path'][:90])
dc=list(csv.DictReader(open('src/mc_figure_3_cell_by_nuclei_expand_depth_and_cnr.csv')))
print('depth/cnr rows',len(dc),collections.Counter(r['row'] for r in dc))
print('min n',min(int(r['n']) for r in dc))
