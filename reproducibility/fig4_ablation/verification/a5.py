import json
p=json.load(open('src/figures_provenance_figure_4.json'))
for v in p['versions'][-4:]:
    print(json.dumps({k:v[k] for k in v if k not in('primary_data',)},indent=1)[:2500])
    print('primary', [x['manifest'] for x in v.get('primary_data',[])])
print(len(p['versions']))
