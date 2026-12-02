import json,os,statistics as st,collections
sm=json.load(open('src/data_figure3_reference_options_2026-09-23_matched_cpdino_source_masks.json'))
secs=collections.defaultdict(list); tot=[]
for stck,v in sm.items():
    for c in v['cases']:
        r=json.load(open(os.path.join(os.path.dirname(c['prediction_path']),'result.json')))
        secs[(stck[3],c['model'])].append(r['seconds']); tot.append(r['seconds'])
        cl=[x for x in r['eval_calls'] if x['role']=='cell']
        assert all(x['kwargs']['cellprob_threshold']==-6 for x in cl), stck
        assert r['anisotropy']==3.09 and r['threshold']==-6
print('cases',len(tot),'total GPU-worker hours',round(sum(tot)/3600,2),'median s',round(st.median(tot),1),'max',round(max(tot)))
for k in sorted(secs): print(k, 'median s', round(st.median(secs[k]),1))
r=json.load(open('/mnt/f/BFS_final_figures_20260921/jobs/F3_cpdino_restored_15/runs/cpdino/F3-H-S14/a3.09_p-6_normal/result.json'))
for c in r['eval_calls']: print(c['role'],{k:c['kwargs'].get(k) for k in ['cellprob_threshold','anisotropy','min_size','niter','flow_threshold','do_3D','batch_size','flow3D_smooth','normalize','diameter','augment','tile_overlap','bsize']}, c['input_shape'], c['engine'])
print('boundary_expansion keys', list((r.get('boundary_expansion') or {}).keys())[:10])
