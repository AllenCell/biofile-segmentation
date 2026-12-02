import json,os,csv
sm=json.load(open('src/data_figure3_reference_options_2026-09-23_matched_cpdino_source_masks.json'))
n=nn=0; vals=set(); roi=set()
for stck,v in sm.items():
    for c in v['cases']:
        d=os.path.dirname(c['prediction_path'])
        r=json.load(open(d+'/result.json')); n+=1
        be=r.get('boundary_expansion'); nn+= be is not None
        with open(d+'/processing_parameters.csv',encoding='utf-8-sig') as f: P={x['Parameter']:x['Value'] for x in csv.DictReader(f)}
        vals.add((P['seg_boundary_mode'],P['seg_relabel_mode'],P['seg_keep_unmatched'],P['seg_merge_cell_fragments'],P['seg_cell_cellprob_threshold'],P['seg_anisotropy_override_value'],P['seg_downsample'],P['seg_cell_flow3d_smooth_z'],P['seg_cell_flow3d_smooth_xy'],P['seg_nuclei_cellprob_threshold'],P['seg_use_tensorrt'],P['seg_use_bfloat16']))
        roi.add(P['seg_roi_enable'])
print(n,'receipts; boundary_expansion audit present',nn); print(vals); print('roi values',roi)
