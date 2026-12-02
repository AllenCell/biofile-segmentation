import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from lib.core import *
rows=[]
# Tracking of every arm under monrun.py. Panel g reads the idle-GPU rerun of the same step (TIMING_RUN) when there is
# one, else the scored run's own measurement. BFS builds large frames' overlap costs on the GPU (the matcher ignores
# track_use_gpu=False) and solves the assignment on the CPU; HOCT runs on the GPU.
for arm in ARMS:
    d=TIMING_RUN[arm] if (TIMING_RUN[arm]/'resources.json').exists() else arm_dir(arm)
    r=json.loads((d/'resources.json').read_text())
    # run_arm.sh (IDLE_WAIT=1) writes idle_before_<step>.txt only once the GPU has stayed below 10% use for 30 s.
    # GPU memory is whole-device (WSL reports no per-process use), so any other job on the GPU distorts it.
    status='measured_gpu_idle_at_start' if (d/('idle_before_track.txt' if arm.startswith('bfs') else 'idle_before_hoct.txt')).exists() else 'measured_gpu_shared'
    rows.append(dict(arm=arm,stage='tracking',frames=600,wall_s=r['seconds'],gpu_s=r['seconds'],peak_ram_gb=r['peak_ram_gb'],gpu_gb=r['peak_gpu_gb']-r['gpu_idle_gb'],status=status,source=str(d/'resources.json')))
# The 40-frame CP3 denoise sample (T1-20 + T581-600, idle GPUs): denoising does not depend on the segmentation model.
paths=[BASE/f'timing/denoise_{lo}_{hi}/resources.json' for lo,hi in [(1,20),(581,600)]]
rs=[json.loads(p.read_text()) for p in paths if p.exists()]
valid=len(rs)==2 and all(r['returncode']==0 and not r.get('killed') for r in rs)
for arm in [a for a in ARMS if a.endswith('dn')]:
    rows.append(dict(arm=arm,stage='denoise_sample',frames=40,wall_s=sum(r['seconds'] for r in rs) if valid else np.nan,gpu_s=sum(r['seconds'] for r in rs) if valid else np.nan,peak_ram_gb=max(r['peak_ram_gb'] for r in rs) if valid else np.nan,gpu_gb=max(r['peak_gpu_gb']-r['gpu_idle_gb'] for r in rs) if valid else np.nan,status='measured_idle_both_gpus' if valid else 'not_measured_complete_sample',source=';'.join(map(str,paths))))
write(pd.DataFrame(rows),'cost.csv')
print(pd.DataFrame(rows).drop(columns='source').to_string(index=False))

checks=[]
for resource in sorted((BASE/'timing').glob('*/resources.json')):
    r=json.loads(resource.read_text());cmd=r['cmd'];original=Path(cmd[cmd.index('--output-dir')+1])
    stage=resource.parent.name
    outputs=list(original.glob('preprocessed/*Denoised*/fused.ome_S0/*_C0_T*.tif')) if stage.startswith('denoise') else list(original.glob('segmented/*/fused.ome_S0/*_cp_masks.tif'))
    checks.append(dict(sample=stage,expected_frames=20,output_frames=len(outputs),returncode=r['returncode'],source_output_dir=str(original)))
write(pd.DataFrame(checks),'timing_checks.csv')
assert all(x['output_frames']==20 and x['returncode']==0 for x in checks)
