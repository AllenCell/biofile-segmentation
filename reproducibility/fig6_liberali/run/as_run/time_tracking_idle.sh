#!/bin/bash
# time_tracking_idle.sh: Figure 6 panel g. Reruns the four tracking steps (BFS dn, BFS raw, HOCT dn, HOCT raw) under
# monrun.py on idle GPUs with the guide's own run_arm.sh (IDLE_WAIT=1), into regen/timing_idle/. The scored runs
# shared the GPUs with the Figs 2-4 republish, so their whole-device GPU memory and wall times are not per-run figures.
# Each timing project holds a byte-identical copy of its arm's masks and a link to its preprocessed images, so the
# scored outputs are never rewritten; the tracked outputs are compared with the scored ones afterwards.
set -u
R=/mnt/d/BFS2_Projects/Project_Liberali_Organoid/sweeps/finetune/regen
T=$R/timing_idle
SCHED=/mnt/d/BFS_repro_main_20261027/republish
RUN=/home/derekt/bfs_wt/reprodoc/reproducibility/fig6_liberali/run/run_arm.sh
WT=/home/derekt/bfs_wt/mitotic-fix
export BFS_PY=/home/derekt/miniforge3/envs/bfs2-trt11/bin/python
export HOCT_PY=/home/derekt/miniforge3/envs/hoct/bin/python
export HOCT_WRAPPER=/mnt/f/BFS_tracking_figure/tools/hoct_cuda_first.py  # the scored runs' copy (same bytes as reproducibility/common)
say() { echo "$(date '+%F %T') $*" | tee -a $T/timing.log; }
sp=$(pgrep -f 'bin/python sched\.py$')
[ $(echo "$sp" | wc -w) -eq 1 ] || { say "expected one republish scheduler, found: $sp"; exit 1; }
touch $SCHED/PAUSE
trap 'rm -f $SCHED/PAUSE; say "republish resumed"' EXIT
say "republish paused (scheduler $sp)"
while [ $(ps --ppid $sp -o stat= | awk '$1 !~ /^Z/' | wc -l) -gt 0 ]; do sleep 30; done
say "republish drained"
cd $WT
GPU=0 IDLE_WAIT=1 bash $RUN $T/fig6_ft_dn $T/hoct_ft_dn 2>&1 | tee -a $T/timing.log
[ -f $T/hoct_ft_dn/DONE_hoct ] || { say "dn timing failed"; exit 1; }
GPU=1 IDLE_WAIT=1 bash $RUN $T/fig6_ft_raw $T/hoct_ft_raw 2>&1 | tee -a $T/timing.log
[ -f $T/hoct_ft_raw/DONE_hoct ] || { say "raw timing failed"; exit 1; }
say "timing done"
