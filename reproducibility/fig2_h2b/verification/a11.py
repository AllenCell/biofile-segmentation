import json, csv, collections
p=json.load(open('src/prov_figure_2.json'))
print(len(p['versions']))
for v in p['versions'][-3:]:
    print(json.dumps({k:v[k] for k in v if k not in ('inputs','primary_data')},indent=0)[:1500])
    print([i['path'] for i in v['inputs']])
rows=list(csv.DictReader(open('src/release_figure_2.csv')))
print(len(rows), collections.Counter(r['roles'] for r in rows).most_common(20))
print(collections.Counter(r['checksum_status'] for r in rows))
for r in rows:
    if r['roles'] in ('original_acquisition','black_reference'): print(r['roles'], r['source_uri'], r['scope'][:150])
