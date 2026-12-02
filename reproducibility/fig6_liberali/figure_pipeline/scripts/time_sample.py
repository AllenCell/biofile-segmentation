"""Serial, same-GPU timing; never changes any existing sweep or model cache."""
import sys,os,json,csv,subprocess,shutil,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from config import *
repo=Path('/mnt/c/dev/BFS_main_local_github_runners/BFS')
env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',PYTHONDONTWRITEBYTECODE='1',BFS2_TRT_CACHE_DIR=str(BASE/'timing/trt_cache'))
subprocess.run([PYTHON,'-c',f"import bfs2; assert bfs2.__file__.startswith({str(repo)!r})"],cwd=repo,env=env,check=True)
for stage in ['seg_raw','seg_dn','denoise']:
 for lo,hi in [(1,20),(581,600)]:
    name=f'{stage}_{lo}_{hi}';out=BASE/'timing'/name
    if (out/'resources.json').exists():continue
    out.mkdir(exist_ok=True);(out/'configs').mkdir(exist_ok=True);(out/'paths_csv').mkdir(exist_ok=True)
    src=ROOT/'sweeps/dncyto4_b1' if stage=='denoise' else ABL/'seg_raw_a'
    rows=list(csv.DictReader(open(src/'configs/processing_parameters.csv')))
    edits={'channels_to_process':'0','gpu_device':'0','denoise_cuda_visible_devices':'0'}
    if stage=='seg_dn':edits['seg_roi_manual_threshold']='1500'
    for r in rows:
        if r['Parameter'] in edits:r['Value']=edits[r['Parameter']]
    with open(out/'configs/processing_parameters.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    fl=list(csv.DictReader(open(src/'paths_csv/file_list.csv')))
    for r in fl:r.update(tp_start=str(lo),tp_end=str(hi),channels='0')
    with open(out/'paths_csv/file_list.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(fl[0]));w.writeheader();w.writerows(fl)
    if stage.startswith('seg'):
        d=out/'preprocessed/FixedOffsetCorrected_Crop/fused.ome_S0';d.mkdir(parents=True,exist_ok=True)
        for t in range(lo,hi+1):
            p=image_path('raw' if stage=='seg_raw' else 'dn',t);link=d/p.name
            if link.is_symlink() or link.exists():link.unlink()
            link.symlink_to(p.resolve())
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,utilization.gpu,memory.used','--format=csv,noheader,nounits'],text=True)
    procs=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
    if procs or any(float(l.split(',')[1])>=10 for l in gpu.strip().splitlines()):
        raise RuntimeError('GPUs not idle: no timing started')
    (out/'idle_before.txt').write_text(gpu+'\ncompute processes: '+procs)
    cmd=[PYTHON,str(ABL/'monrun.py'),str(out/'resources.json'),'0','--',PYTHON,'-m','bfs2.cli','batch',str(out/'configs/processing_parameters.csv'),str(out/'paths_csv/file_list.csv'),'--stages','preprocess' if stage=='denoise' else 'segment','--output-dir',str(out),'--gpu']
    print('START',name,flush=True)
    with open(out/'run.log','w') as log:r=subprocess.run(cmd,cwd=repo,env=env,stdout=log,stderr=subprocess.STDOUT)
    print('FINISH',name,r.returncode,flush=True)
    if r.returncode:raise RuntimeError(f'Timing {name} failed; see run.log')
