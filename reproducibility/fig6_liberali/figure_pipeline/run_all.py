"""One-command versioned rebuild. By default creates the next unused vN folder."""
import argparse,subprocess,sys,shutil,os,re
from pathlib import Path
base=Path(__file__).resolve().parent
ap=argparse.ArgumentParser();ap.add_argument('--in-place',action='store_true',help='Internal rebuild of this development version');ap.add_argument('--remeasure',action='store_true',help='Rerun the 40-frame timing sample (requires idle GPUs)');args=ap.parse_args()
if not args.in_place:
    number=max([int(p.name[1:]) for p in base.parent.glob('v*') if re.fullmatch(r'v\d+',p.name)]+[0])+1
    dest=base.parent/f'v{number}';dest.mkdir()
    for name in ['config.py','draft_status.json','run_all.py','lib','scripts','tests','vendor','ctc_to_json.original.py']:
        p=base/name
        if p.is_dir():shutil.copytree(p,dest/name,ignore=shutil.ignore_patterns('__pycache__'))
        elif p.exists():shutil.copy2(p,dest/name)
    (dest/'panels').mkdir()
    for p in (base/'panels').glob('*.py'):shutil.copy2(p,dest/'panels'/p.name)
    for name in ['data/cache','figure','logs','timing']:(dest/name).mkdir(parents=True,exist_ok=True)
    if not args.remeasure:
        for p in (base/'timing').glob('*/resources.json'):
            target=dest/'timing'/p.parent.name;target.mkdir(exist_ok=True)
            shutil.copy2(p,target/p.name)
            for name in ['idle_before.txt','run.log']:
                if (p.parent/name).exists():shutil.copy2(p.parent/name,target/name)
    command=[sys.executable,str(dest/'run_all.py'),'--in-place']+(['--remeasure'] if args.remeasure else [])
    subprocess.run(command,check=True);print('Built',dest);raise SystemExit
sys.path.insert(0,str(base));from config import ROOT,TRUTH
for name in ['data/cache','figure','logs','timing']:(base/name).mkdir(parents=True,exist_ok=True)
stages=['00_check_inputs.py','01_load_and_cache.py','02_segmentation.py','01b_examples.py','03_tracking.py','03b_ctc.py','04_stability.py','09a_roundtrip.py']
if args.remeasure:stages+=['time_sample.py']
stages+=['05_cost.py','05b_comparison.py','05c_resolved_summary.py','05d_founder_evaluable.py','03d_gold.py','03e_goldmask.py','03f_gold_lineage.py','03g_gold_scores.py']
def run(cmd,name):
    print(name,flush=True)
    with open(base/'logs'/name,'w') as log:subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
for s in stages:run([sys.executable,str(base/'scripts'/s)],s.replace('.py','.log'))
env=dict(os.environ,PYTHONPATH=str(base/'vendor'))
with open(base/'logs/tests.log','w') as log:subprocess.run([sys.executable,'-m','pytest',str(base/'tests'),'-q'],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
run([sys.executable,str(ROOT/'analysis/verify_override_run.py'),'sweeps/seg/B7_bfs_T1_600_override_resolved','sweeps/seg/B4_bfs_T1_600','sweeps/seg/B4_op/lineage_edits/final/lineage_override.csv'],'override_verification.log')
for s in ['09b_determinism.py','09c_ctc_determinism.py','09_checks.py','06_panels.py','07_assemble.py','11_revision_deliverables.py','12_layout_checks.py','13_draft_package.py']:
    run([sys.executable,str(base/'scripts'/s)],s.replace('.py','.log'))
print('Complete:',base/'figure/fig.pdf')
