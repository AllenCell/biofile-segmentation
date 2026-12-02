import sys,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from lib.ctc_metrics import *
truth,tl=cached('truth');truth=truth[truth.t>=7]
gt=graph_from_table(truth,tl,'curated')
mp=pd.read_csv(DATA/'ctc_matches.csv');results=[]
for arm in ARMS:
    f,l=cached(arm);f=f[f.t>=7];pred=graph_from_table(f,l,arm)
    mapping=[(node(r.t,r.truth_track),node(r.t,r.arm_track)) for r in mp[mp.arm==arm].itertuples()];reverse=defaultdict(list)
    for a,b in mapping:reverse[b].append(a)
    for lo,hi in SCOPES:
        ga=gt.subgraph([k for k,d in gt.nodes(data=True) if lo<=d['t']<=hi]).copy();gb=pred.subgraph([k for k,d in pred.nodes(data=True) if lo<=d['t']<=hi]).copy();mapping_subset=[(a,b) for a,b in mapping if a in ga and b in gb]
        r=compute(ga,gb,mapping_subset,arm);results.append(dict(arm=arm,first=lo,last=hi,n_truth_nodes=len(ga),n_pred_nodes=len(gb),n_truth_edges=ga.number_of_edges(),**r))
r=compute(gt.copy(),gt.copy(),[(k,k) for k in gt],'truth_self');results.append(dict(arm='truth',first=7,last=600,n_truth_nodes=len(gt),n_pred_nodes=len(gt),n_truth_edges=gt.number_of_edges(),**r))
path=BASE/'logs/repeated_ctc_summary.csv';pd.DataFrame(results).to_csv(path,index=False,float_format='%.10g')
a=hashlib.sha256((DATA/'ctc_summary.csv').read_bytes()).hexdigest();b=hashlib.sha256(path.read_bytes()).hexdigest()
write(pd.DataFrame([dict(file='ctc_summary.csv',sha256_before=a,sha256_after=b,identical=a==b)]),'ctc_determinism.csv');assert a==b
print('CTC replay byte-identical')
