#!/bin/bash
# run_arm.sh: one Figure 6 arm pair from a project made by prepare_project.py.
#   BFS_PY=<bfs2-trt11 python> HOCT_PY=<hoct python> GPU=0 bash run_arm.sh <project> <hoct dir>
# 1. bfs batch --stages preprocess,segment  (raw OME-Zarr -> preprocessed images -> fine-tuned masks + mitotic correction)
# 2. bfs batch --stages track               (under monrun.py: wall time, peak RAM, GPU memory -> resources.json)
# 3. HOCT on the same images and masks      (t000.. links to the file list's tp_start..tp_end, also under monrun.py)
# Run it from the BFS checkout (cwd decides which bfs2 is imported). A step that wrote its DONE marker is skipped.
# Timing (panel g) was taken with the GPU idle before each tracking step: set IDLE_WAIT=1 to wait for that.
set -u
P=$(realpath "$1"); H=$(realpath -m "$2")
HERE=$(dirname "$(realpath "$0")")
GPU=${GPU:-0}
: "${BFS_PY:?set BFS_PY to the bfs2-trt11 python}" "${HOCT_PY:?set HOCT_PY to the hoct python}"
HOCT_WRAPPER=${HOCT_WRAPPER:-$HERE/../../common/hoct_cuda_first.py}
"$BFS_PY" -c "import bfs2, os; assert bfs2.__file__.startswith(os.getcwd() + '/'), bfs2.__file__" \
  || { echo "run from the BFS checkout root: bfs2 resolves elsewhere"; exit 1; }
git rev-parse HEAD > "$P/code_commit.txt"; git status --short -- bfs2 >> "$P/code_commit.txt"
wait_idle() { local n=0 u; while [ $n -lt 6 ]; do
  u=$(nvidia-smi -i $GPU --query-gpu=utilization.gpu --format=csv,noheader,nounits | tr -d ' ')
  if [ "${u:-100}" -lt 10 ]; then n=$((n+1)); else n=0; fi; sleep 5; done; }
step() {  # step <out dir> <name> <workdir> -- cmd...
  local d=$1 name=$2 wd=$3; shift 4
  [ -f "$d/DONE_$name" ] && { echo "skip $name (DONE)"; return 0; }
  # idle_before_<name>.txt marks a panel g measurement as taken on an idle GPU (v8 scripts/05_cost.py)
  rm -f "$d/idle_before_$name.txt"
  [ "${IDLE_WAIT:-0}" = 1 ] && { wait_idle; nvidia-smi --query-gpu=index,utilization.gpu,memory.used \
    --format=csv > "$d/idle_before_$name.txt"; }
  echo "$(date '+%F %T') start $name"
  ( cd "$wd" && CUDA_VISIBLE_DEVICES=$GPU "$BFS_PY" "$HERE/monrun.py" "$d/resources.json" $GPU -- "$@" > "$d/run_$name.log" 2>&1 ) \
    || { echo "$name failed: $d/run_$name.log"; exit 1; }
  date > "$d/DONE_$name"
}
CSV=$P/configs/processing_parameters.csv; FL=$P/paths_csv/file_list.csv
# Run records the figure pipeline (00_check_inputs.py, 11_revision_deliverables.py) and bfs-paper-figures'
# stage_fig6_from_run.py read, as the published arms carry them: started_preprocess_segment.txt (exit=0),
# code_base_preprocess_segment.txt and code_base_tracking.txt (first word: the commit), the last one also in the
# arms' parent folder, where config.py's REGEN reads it.
if [ ! -f "$P/DONE_preprocess_segment" ]; then
  date > "$P/started_preprocess_segment.txt"
  CUDA_VISIBLE_DEVICES=$GPU "$BFS_PY" -m bfs2.cli batch "$CSV" "$FL" --stages preprocess,segment --output-dir "$P" \
    > "$P/run_preprocess_segment.log" 2>&1
  rc=$?
  { echo "exit=$rc"; date; } >> "$P/started_preprocess_segment.txt"
  [ $rc -eq 0 ] || { echo "preprocess/segment failed: $P/run_preprocess_segment.log"; exit 1; }
  cp "$P/code_commit.txt" "$P/code_base_preprocess_segment.txt"
  date > "$P/DONE_preprocess_segment"
fi
if [ ! -f "$P/DONE_track" ]; then
  cp "$P/code_commit.txt" "$P/code_base_tracking.txt"
  cp "$P/code_commit.txt" "$(dirname "$P")/code_base_tracking.txt"
fi
step "$P" track "$PWD" -- "$BFS_PY" -m bfs2.cli batch "$CSV" "$FL" --stages track --output-dir "$P"
grep -aq "Batch Complete" "$P/run_track.log" || { echo "tracking incomplete"; exit 1; }
seg=$(cd "$P/segmented" && ls -d *_3d_flows)   # the one segmentation folder names the images it segmented
pre=${seg%_3d_flows}                            # FixedOffsetCorrected_Denoised_Crop or FixedOffsetCorrected_Crop
# Stage the project's own frame range (file_list.csv tp_start..tp_end, one row): t000 is its first frame.
read -r T0 T1 < <("$BFS_PY" - "$FL" <<'PYEOF'
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1], encoding="utf-8")))
assert len(rows) == 1, f"expected one file_list.csv row, found {len(rows)}"
print(int(rows[0]["tp_start"]), int(rows[0]["tp_end"]))
PYEOF
) || { echo "cannot read tp_start/tp_end from $FL"; exit 1; }
[ -n "${T1:-}" ] || { echo "cannot read tp_start/tp_end from $FL"; exit 1; }
mkdir -p "$H/stage/images" "$H/stage/masks" "$H/RES"
find "$H/stage/images" "$H/stage/masks" -maxdepth 1 -type l -delete   # links left by an earlier, longer range
: > "$H/frame_map.txt"   # "t000 T0095" per line, read by the figure pipeline (as finish_arms.sh writes it)
for t in $(seq "$T0" "$T1"); do
  i=$(printf %03d $((t-T0))); T=$(printf %04d $t)
  ln -sfn "$P/preprocessed/$pre/fused.ome_S0/fused.ome_S0_C0_T$T.tif" "$H/stage/images/t$i.tif"
  ln -sfn "$P/segmented/${pre}_3d_flows/fused.ome_S0/fused.ome_S0_C0_T${T}_cp_masks.tif" "$H/stage/masks/t$i.tif"
  echo "t$i T$T" >> "$H/frame_map.txt"
done
n=$((T1-T0+1))
[ "$(ls "$H/stage/images" | wc -l)" -eq $n ] && [ "$(ls "$H/stage/masks" | wc -l)" -eq $n ] \
  || { echo "HOCT staging incomplete: expected $n frames"; exit 1; }
step "$H" hoct "$H" -- "$HOCT_PY" "$HOCT_WRAPPER" track "$H/stage/images" "$H/stage/masks" -o "$H/RES" -f ctc \
  --overwrite -d cuda --scale 1 --scale 2.0 --scale 0.26 --scale 0.26
grep -c "Solver failed with Gurobi" "$H/run_hoct.log" | xargs echo "SCIP fallback lines (must be >= 1):"
echo "done: $P and $H"
