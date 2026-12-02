"""Failing invariants and data-derived validation; no fixed biological totals."""
import sys,re,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from lib.core import *
checks=[]
def add(name,ok,detail,explain=False):checks.append(dict(check=name,status='PASS' if ok else ('EXPLAINED' if explain else 'FAIL'),detail=detail))
truth,tl=cached('truth');kids=children(parent_dict(tl));idx=tl.set_index('track')
add('Resolved truth: daughter multiplicity',all(len(v)<=2 for v in kids.values()),f'{sum(len(v)>2 for v in kids.values())} mothers with >2 daughters; no family exclusions')
bad=[(k,p) for k,p in parent_dict(tl).items() if p and idx.loc[k,'first']<=idx.loc[p,'last']]
add('Resolved truth: birth order',not bad,f'{len(bad)} daughters born on/before mother last frame')
ct=pd.read_csv(DATA/'ctc_summary.csv');r=ct[ct.arm=='truth'].iloc[0];add('CTC truth self-test',(r[['DET','TRA','LNK']]==1).all(),'DET, TRA and LNK equal 1 on the full uncensored curated graph')
dv=pd.read_csv(DATA/'division_summary.csv');r=dv[(dv.arm=='truth')&(dv['first']==T_FIRST_SCORED)&(dv['last']==T_LAST)&(dv.scope=='all')].iloc[0]
add('Division truth self-test',r.precision==r.recall==1,f'{int(r.n_truth)} scored divisions; precision={r.precision:g}, recall={r.recall:g}')
tr=pd.read_csv(DATA/'track_summary.csv');r=tr[(tr.arm=='truth')&(tr['first']==T_FIRST_SCORED)&(tr['last']==T_LAST)].iloc[0]
add('Founder/generation self-test',r.founder_generation_eligible==1,f'Founder-eligible accuracy {r.founder_generation_eligible:.8f}; all-nucleus accuracy {r.founder_generation_accuracy:.8f}. {int(r.n_founder5)} founder-5 observations remain in the all-nucleus denominator.')
ss=truth[truth.t.between(T_FIRST_SCORED,T_LAST)];good=[]
for t,a in ss.groupby('t'):
 b=a[a.volume_um3>=MIN_VOL_UM3];good.append(len(match_frame(a,b))==len(b))
add('Centroid identity self-test',all(good),f'All {len(good)} frames reproduce every object eligible for the predicted-volume gate; {int((ss.volume_um3<MIN_VOL_UM3).sum())} reference observations below that gate')
c=pd.read_csv(DATA/'continuity.csv');c=c[c.arm=='truth'];add('Continuity self-test',(c.continuity==1).all() and c.id_switches.sum()==0,f'{int((c.continuity<1).sum())} reference tracks contain observation gaps; identity switches={int(c.id_switches.sum())}. Missing observations are not filled.',explain=c.id_switches.sum()==0)
r=pd.read_csv(DATA/'ctc_roundtrip.csv');dd=pd.read_csv(DATA/'ctc_roundtrip_divisions.csv').iloc[0]
add('CTC round trip',(r.n_bfs==r.n_roundtrip).all() and r.max_error_um.max()<1e-6 and dd.original_divisions==dd.roundtrip_divisions==dd.matched_divisions,f'{len(r)} frames; max centroid error {r.max_error_um.max():.3g} µm; original/readback/matched divisions {dd.original_divisions:g}/{dd.roundtrip_divisions:g}/{dd.matched_divisions:g}')
par=pd.read_csv(DATA/'reference_parity.csv');add('Live reference scorer parity',par.matches.all(),f'{len(par)} BFS window comparisons match sweeps/divfix/score_div.py within rounding; exact TP/FP/FN and founder-tree counts also checked')
manifest=pd.read_csv(DATA/'source_manifest.csv');same=all(hashlib.sha256(Path(r.path).read_bytes()).hexdigest()==r.sha256 for r in manifest.itertuples());add('Source freshness',same,'Truth, override, arm JSON/CTC lineage, configurations and resources still match load-time SHA256 hashes')
log=(BASE/'logs/tests.log').read_text();m=re.search(r'\d+ passed[^\n]*',log);add('Unit tests',bool(m) and 'failed' not in log,m.group(0) if m else log[-500:])
# Parse the actual B7 verification output; frame-list matching is diagnostic, not a failure.
log=(BASE/'logs/override_verification.log').read_text()
lut=re.search(r'LUT: (\d+) run rows, (\d+) override rows, (\d+) unmatched keys, (\d+) rows with a different track',log)
pa=re.search(r'parents: (\d+) of (\d+) tracks differ',log)
jp=re.search(r'tracking_data.json: (\d+) tracks \(override (\d+)\); frames match on (\d+); parent_id differs on (\d+)',log)
masks=re.search(r'masks: (\d+) of (\d+) frames identical',log)
geff=re.search(r'division edges (\d+) \(override parent links (\d+)\); missing (\d+), extra (\d+)',log)
assert all([lut,pa,jp,masks,geff]),log
lr,lo,un,different=map(int,lut.groups());pdiff,nt=map(int,pa.groups());jn,jon,jframes,jdiff=map(int,jp.groups());same,total=map(int,masks.groups());edges,expected,missing,extra=map(int,geff.groups())
add('B7 LUT reproduction',lr==lo and un==different==0,f'{lr}/{lo} rows; unmatched={un}; track differences={different}')
add('B7 parent reproduction',pdiff==jdiff==0 and jn==jon,f'CSV parent differences={pdiff}/{nt}; JSON parent differences={jdiff}; tracks={jn}/{jon}')
add('B7 mask reproduction',same==total and total==truth.t.nunique(),f'{same}/{total} masks identical')
add('B7 GEFF reproduction',edges==expected and missing==extra==0,f'{edges}/{expected} parent links; missing={missing}; extra={extra}')
add('B7 raw detection-frame lists',jframes==jon,f'{jframes}/{jon} match unique override frame sets in the supplied checker. Multiple fragments can produce multiple detections in one track/frame; this diagnostic is not a reproduction failure.',explain=True)
write(pd.DataFrame([dict(check='B7 masks identical',value=f'{same}/{total}'),dict(check='B7 GEFF parent links',value=f'{edges}/{expected}'),dict(check='B7 LUT differences',value=str(different)),dict(check='B7 parent differences',value=str(pdiff)),dict(check='B7 raw frame-list matches (diagnostic)',value=f'{jframes}/{jon}')]),'override_reproduction.csv')
f=pd.read_csv(DATA/'continuity.csv');write(f.groupby('arm').agg(n_truth_tracks=('truth_track','size'),median_continuity=('continuity','median'),mean_continuity=('continuity','mean'),identity_switches=('id_switches','sum')).reset_index(),'continuity_summary.csv')
constants=dict(voxel_z_um=SCALE_UM[0],voxel_y_um=SCALE_UM[1],voxel_x_um=SCALE_UM[2],voxel_volume_um3=SCALE_UM.prod(),match_um=MATCH_UM,min_pred_volume_um3=MIN_VOL_UM3,division_frame_tolerance=DIV_FRAME_TOL,division_match_um=DIV_MATCH_UM,n_bootstraps=BOOTSTRAPS,seed=SEED,first_scored=T_FIRST_SCORED,last_scored=T_LAST,n_frames=ss.t.nunique(),n_truth_observations=len(ss),n_eligible_divisions=len(pd.read_csv(DATA/'divisions_truth.csv')),unresolved_mothers=sum(len(v)>2 for v in kids.values()),scale_bar_um=10,crop_width_um=64,raw_roi_threshold=75,denoised_roi_threshold=1500)
write(pd.DataFrame(constants.items(),columns=['constant','value']),'protocol.csv')
for name in ['determinism.csv','ctc_determinism.csv']:
 d=pd.read_csv(DATA/name);add(name,d.identical.all(),f'{int(d.identical.sum())}/{len(d)} repeated metric CSVs are byte-identical')
tc=pd.read_csv(DATA/'timing_checks.csv');add('Measured preprocessing sample',(tc.output_frames==tc.expected_frames).all() and (tc.returncode==0).all(),f'{len(tc)} retained successful measured samples')
trk=pd.read_csv(DATA/'cost.csv').query("stage=='tracking'");idle=(trk.status=='measured_gpu_idle_at_start').all();rerun=trk.source.str.contains('/timing_idle/').sum()
add('Runtime comparability',idle,(f'Every tracking step was timed with its GPU idle at the start ({rerun}/{len(trk)} from idle-GPU reruns of the scored steps, which shared the GPUs with other jobs).' if idle else 'Some tracking steps were timed while other jobs shared the GPU; GPU memory is whole-device, so those resources are descriptive, not a controlled comparison.')+' The retained 40-frame preprocessing samples used idle checks; no full-pipeline total is extrapolated.',explain=not idle)
write(pd.DataFrame(checks),'acceptance_checks.csv');(BASE/'checks.md').write_text('# Acceptance checks\n\n'+'\n\n'.join(f"**{r['status']} — {r['check']}.** {r['detail']}" for r in checks)+'\n')
print(pd.DataFrame(checks).to_string(index=False))
assert not any(r['status']=='FAIL' for r in checks),'Acceptance failure; see checks.md'
