"""Founder accuracy conditional on known reference ancestry; retain all-nucleus coverage."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from lib.core import *
pn=pd.read_csv(DATA/'track_per_nucleus.csv');old=pd.read_csv(DATA/'founder_tree_accuracy.csv');anchors=pd.read_csv(DATA/'founder_anchors.csv');known=set(anchors.loc[anchors.arm=='truth','founder'])
rows=[]
for r in old.itertuples():
 q=pn[(pn.arm==r.arm)&(pn.t==r.t)];eligible=q[q.truth_founder.isin(known)];correct=int(eligible.right_founder.sum())
 assert correct==r.n_correct
 rows.append(dict(arm=r.arm,t=r.t,n_truth=len(eligible),n_total=len(q),n_unknown=len(q)-len(eligible),n_correct=correct,fraction=correct/len(eligible),reference_coverage=len(eligible)/len(q)))
d=pd.DataFrame(rows);assert (d[d.arm=='truth'].fraction==1).all()
assert d.groupby('t').n_truth.nunique().eq(1).all()
write(d,'founder_accuracy_evaluable.csv')
write(d[d.arm=='truth'][['t','n_truth','n_total','n_unknown','reference_coverage']],'founder_reference_coverage.csv')
print(d[d.t==T_LAST].to_string(index=False))
