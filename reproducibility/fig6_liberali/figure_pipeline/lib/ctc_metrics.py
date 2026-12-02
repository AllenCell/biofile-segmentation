"""CTC majority-overlap mapping and traccuracy AOGM on observation graphs."""
import sys
from config import BASE
sys.path.insert(0,str(BASE/'vendor'))
import networkx as nx
from traccuracy import TrackingGraph
from traccuracy.matchers import Matched
from traccuracy.metrics import CTCMetrics
from lib.core import *

def node(t,k):return int(t)*10000000+int(k)
def graph_from_table(f,l,name):
    g=nx.DiGraph();groups={int(k):x.sort_values('t') for k,x in f.groupby('track')}
    for r in f.itertuples():g.add_node(node(r.t,r.track),t=int(r.t),segmentation_id=int(r.track),z=r.z_um,y=r.y_um,x=r.x_um)
    for k,x in groups.items():
        ts=x.t.tolist()
        for a,b in zip(ts,ts[1:]):g.add_edge(node(a,k),node(b,k))
    for k,p in parent_dict(l).items():
        if not p or k not in groups or p not in groups:continue
        b=int(groups[k].t.min());earlier=groups[p].loc[groups[p].t<b,'t']
        if len(earlier):g.add_edge(node(int(earlier.max()),p),node(b,k))
    return g

def overlap_pairs(gt,pred):
    # >50% of GT voxels; one GT may map once, multiple GT may map to one prediction.
    a=gt.ravel();b=pred.ravel();fg=a>0;a=a[fg].astype(np.int64);b=b[fg].astype(np.int64)
    ids,counts=np.unique(a,return_counts=True);sizes=dict(zip(ids,counts))
    code=a*(int(pred.max())+1)+b;codes,n=np.unique(code,return_counts=True);base=int(pred.max())+1
    return [(int(v//base),int(v%base),int(c),int(sizes[v//base])) for v,c in zip(codes,n) if v%base and c>sizes[v//base]*.5]

def compute(gt,pred,mapping,name):
    a=TrackingGraph(gt,frame_key='t',label_key='segmentation_id',name='curated_gold',location_keys=('z','y','x'))
    b=TrackingGraph(pred,frame_key='t',label_key='segmentation_id',name=name,location_keys=('z','y','x'))
    matched=Matched(a,b,mapping,{'name':'CTC majority-overlap >0.5 (streamed)','implementation':'lib.ctc_metrics.overlap_pairs'})
    return CTCMetrics().compute(matched).results
