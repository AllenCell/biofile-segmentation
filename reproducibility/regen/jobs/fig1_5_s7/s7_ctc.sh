# Supplementary Figure S7 inside the Beaker job (beaker_run.py plan --script; route s7_ctc in
# ../../routes/fig1_5_s7.yaml): the reproduction package's own driver, reproducibility/ctc/run_bfs.sh ctc, on the
# image's bfs2, CPU only (CUDA_VISIBLE_DEVICES='', 4 sequences at a time, 6 h timeout each: the settings of the
# workstation rerun, regen_main/s7/run_s7.py). Env from the job: DATA JOB PROJ OUT (CSV/FILELIST/STAGES unused).
# Inputs (all under $DATA/inputs/): the 19 CTC dataset folders, run_bfs.sh, datasets.csv, data_manifest.sha256,
# lodo/ (the leave-one-dataset-out link models), benchmark_ctc_tracking.py (scripts/ of the release, byte-identical
# to the one S7 ran, e8d1c047), s7_ctc.py. Scoring needs py-ctcmetrics, which the image does not hold: it is the
# route's post step on the workstation, as on the workstation rerun (regen_main/s7/compare.py score, report).
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=
I="$DATA/inputs"
# BFS_TREE for run_bfs.sh: the harness beside the image's bfs2 (a symlink; /app itself is left as it is)
mkdir -p "$JOB/tree/scripts" "$PROJ/s7/commands"
ln -sfn "${BFS_JOB_APP:-/app}/bfs2" "$JOB/tree/bfs2"
cp "$I/benchmark_ctc_tracking.py" "$JOB/tree/scripts/benchmark_ctc_tracking.py"
python "$I/s7_ctc.py" check
export DATA_ROOT="$JOB/ctc" TRIC_ROOT="$JOB/ctc/tric" OUT="$JOB/s7work" BFS_TREE="$JOB/tree" PY=python \
       MODEL_DIR="$I/lodo" PAR=4 TIMEOUT=21600
bash "$I/run_bfs.sh" --dry-run ctc > "$PROJ/s7/commands/run_bfs_dryrun.txt"
rc=0
bash "$I/run_bfs.sh" ctc 2>&1 | tee "$PROJ/s7/run_bfs.log" || rc=$?
python "$I/s7_ctc.py" collect || rc=1
grep -h "^FAIL " "$PROJ/s7/run_bfs.log" && rc=1
exit "$rc"
