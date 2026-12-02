import sys,json,subprocess
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from lib.core import *

def test_matching():
    a=np.array([[0,0,0],[20,0,0]])
    assert len(assign_points(a,a))==2
    assert not assign_points(a,a+[0,5,0])
    assert len(assign_points(a,np.vstack([a,[50,50,50]])))==2

def test_gated_assignment():
    # Distant edges must not steal a valid match in the Hungarian assignment.
    a=np.array([[0,0,0],[0,4,0]]);b=np.array([[0,1,0],[0,-4,0]])
    assert len(assign_points(a,b))==2

def test_anisotropic_conversion(tmp_path):
    res=tmp_path/'RES';res.mkdir();m=np.zeros((4,8,8),np.uint16);m[1:3,2:6,3:7]=9
    tifffile.imwrite(res/'mask000.tif',m);(res/'res_track.txt').write_text('9 0 0 0\n')
    subprocess.run([sys.executable,str(ABL/'ctc_to_json.py'),str(res),str(tmp_path/'out'),'--t0','1','--scale-um','2','.26','.26'],check=True)
    d=json.loads((tmp_path/'out/stitched_with_metadata_S0/tracking_data.json').read_text())['tracks']['9'][0]
    np.testing.assert_allclose(d['centroid'],[1.5,3.5,4.5]);np.testing.assert_allclose(d['centroid_um'],[3,.91,1.17]);assert np.isclose(d['volume_um3'],32*.1352)

def test_bfs_duplicate_centroid(tmp_path):
    ds=[dict(timepoint=7,centroid=[0,0,0],area=10,volume_um3=1,parent_id=None),dict(timepoint=7,centroid=[4,4,4],area=30,volume_um3=3,parent_id=None)]
    (tmp_path/'tracking_data.json').write_text(json.dumps({'tracks':{'2':ds}}));f,l=load_bfs(tmp_path)
    assert len(f)==1;np.testing.assert_allclose(f[XYZ].iloc[0],[6,.78,.78]);assert f.volume_um3.iloc[0]==4

def test_ancestry_T7():
    p={1:0,2:1,3:1,4:2,5:2,6:4}
    assert ancestry(6,p,{2:1,3:2})==(1,2,2)
    assert ancestry(3,p,{2:1,3:2})==(2,0,3)

def test_ctc_gap_and_division(tmp_path):
    (tmp_path/'res_track.txt').write_text('1 0 0 0\n2 2 2 1\n3 3 3 2\n4 3 3 2\n')
    (tmp_path/'frame_map.txt').write_text('t000 T0007\nt001 T0008\nt002 T0009\nt003 T0010\n')
    for t,ids in [(0,[1]),(2,[2]),(3,[3,4])]:
        m=np.zeros((2,4,8),np.uint16)
        for j,k in enumerate(ids):m[:,1:3,j*4:j*4+3]=k
        tifffile.imwrite(tmp_path/f'mask{t:03d}.tif',m)
    f,l=load_ctc(tmp_path,tmp_path/'frame_map.txt');p=parent_dict(l)
    assert set(f.track)=={1,3,4};assert p[3]==p[4]==1

def test_division_assignment():
    a=dict(birth=10,points=np.array([[0,0,0],[10,0,0]]),births=np.array([10,10]))
    b=dict(birth=11,points=np.array([[10,0,0],[0,0,0]]),births=np.array([11,11]))
    assert len(match_divisions([a],[b]))==1
    b['birth']=13;assert not match_divisions([a],[b])

def test_ctc_overlap_and_score():
    from lib.ctc_metrics import overlap_pairs,compute
    import networkx as nx
    gt=np.array([1,1,1,2,2,2]);pred=np.array([3,3,3,3,3,3])
    assert len(overlap_pairs(gt,pred))==2
    assert not overlap_pairs(np.array([1,1]),np.array([2,0])) # exactly half is not a match
    a=nx.DiGraph();a.add_node(1,t=7,segmentation_id=1,z=0,y=0,x=0);a.add_node(2,t=8,segmentation_id=1,z=0,y=0,x=0);a.add_edge(1,2)
    r=compute(a.copy(),a.copy(),[(1,1),(2,2)],'self')
    assert r['TRA']==r['DET']==r['LNK']==1
    b=a.copy();b.remove_edge(1,2);r=compute(a.copy(),b,[(1,1),(2,2)],'broken')
    assert r['fn_edges']==1 and r['DET']==1 and r['TRA']<1

def test_pre_T7_division_not_shifted_into_scored_window():
    f=pd.DataFrame([[7,2,0,0,0,200],[7,3,2,0,0,200]],columns=COLS)
    l=pd.DataFrame({'track':[1,2,3],'first':[1,3,3],'last':[2,8,8],'parent':[0,1,1]})
    assert division_events(f,l)==[]

def test_ctc_csv_matches_original_weights():
    path=DATA/'ctc_summary.csv'
    if not path.exists():return
    d=pd.read_csv(path)
    node_error=5*d.ns_nodes+d.fp_nodes+10*d.fn_nodes
    total=node_error+d.fp_edges+1.5*d.fn_edges+d.ws_edges
    np.testing.assert_allclose(d.AOGM,total,atol=1e-8)
    np.testing.assert_allclose(d.DET,1-np.minimum(node_error,10*d.n_truth_nodes)/(10*d.n_truth_nodes),atol=1e-9)
    zero=10*d.n_truth_nodes+1.5*d.n_truth_edges
    np.testing.assert_allclose(d.TRA,1-np.minimum(total,zero)/zero,atol=1e-9)
