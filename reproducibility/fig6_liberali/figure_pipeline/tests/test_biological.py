import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from config import BASE
sys.path.insert(0,str(BASE/'vendor'))
import numpy as np
from ctc_metrics.metrics.biological.ct import ct
from ctc_metrics.metrics.biological.tf import tf
from ctc_metrics.metrics.biological.bc import raw_division_metrics,bc
from ctc_metrics.metrics.biological.cca import cca

def test_complete_track_penalizes_fragmentation():
 ref=np.array([[1,0,3,0]]);pred=np.array([[2,0,1,0],[3,2,3,0]])
 labels=[[1]]*4;mr=[[1]]*4;mc=[[2],[2],[3],[3]]
 assert ct(pred,ref,labels,mr,mc)==0
 assert tf(ref,labels,mr,mc)==.5
 assert ct(ref,ref,labels,mr,mr)==1

def test_branching_requires_mother_and_daughters():
 ref=np.array([[1,0,1,0],[2,2,3,1],[3,2,3,1]])
 labels=[[1],[1],[2,3],[2,3]]
 assert raw_division_metrics(ref,ref,labels,labels,2)==(1,0,0)
 # Mother identity mismatch must fail even with correct daughters.
 wrong=[[4],[4],[2,3],[2,3]]
 assert raw_division_metrics(ref,ref,labels,wrong,2)==(0,1,1)
 assert bc(1,0,0)==1 and bc(0,1,1)==0

def test_cell_cycles_compare_distributions():
 ref=np.array([[1,0,1,0],[2,2,5,1],[3,2,8,1],[4,6,8,2],[5,6,8,2]])
 assert cca(ref,ref)==1
 pred=ref.copy();pred[1,2]=3;pred[3:,1]=4
 assert cca(pred,ref)==0
