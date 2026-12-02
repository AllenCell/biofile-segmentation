# Figure 6 / S11, HOCT on both regenerated BFS arms, inside the Beaker job (beaker_run.py plan --script).
# The guide's Step 3 (fig6_liberali/run/run_arm.sh step 3; republish_v5/s11/bin/s11_job.py cmd_hoct): t000..t599
# point at the arm's own C0 images and segmentation masks (T1-T600; frame_map.txt records the pairing), and the
# unmodified HOCT CLI runs through ../../../common/hoct_cuda_first.py:
#   hoct track <stage>/images <stage>/masks -o <hoct dir>/RES -f ctc --overwrite -d cuda --scale 1 --scale 2.0
#        --scale 0.26 --scale 0.26
# The image has no HOCT: the workstation's hoct env is uploaded as one tar (make_hoct_env_tar.sh) and linked at its
# own prefix, /home/derekt/miniforge3/envs/hoct. HOCT runs without the image's PYTHONPATH (/app) and CUDA 13 library
# path, as run_arm.sh ran it outside BFS's environment. No bfs batch call: STAGES is ignored.
# HOCT's default model (general_v1) is fetched by pooch from GitHub on first use; the workstation's cached copy is
# uploaded (general_v1.pt, the registry's sha256 5bd836df..., which pooch checks) and HOCT_CACHE_DIR points at it, so
# the job needs no download.
# Inputs (plan --upload, all under $DATA/inputs): hoct_env.tar, hoct_cuda_first.py, general_v1.pt, per arm the preprocessed
# folder and the segmented <input>_3d_flows folder of the delivered BFS arm. Outputs: $PROJ/hoct_ft_{raw,dn}/
# {RES/, frame_map.txt, run_hoct.log, receipt.json}. The stage/ links stay on the node (a delivery holds no links).
set -euo pipefail
IN="$DATA/inputs"
SCENE=fused.ome_S0
PREFIX=/home/derekt/miniforge3/envs/hoct   # the prefix the archived hoct_env.tar was made at (make_hoct_env_tar.sh)
echo "hoct_arms: unpacking $IN/hoct_env.tar on the node"
mkdir -p "$JOB/hoct_env"
tar -C "$JOB/hoct_env" -xf "$IN/hoct_env.tar"
if [ ! -e "$PREFIX" ]; then
  mkdir -p "$(dirname "$PREFIX")"
  ln -s "$JOB/hoct_env/hoct" "$PREFIX"
fi
[ "$(readlink -f "$PREFIX")" = "$(readlink -f "$JOB/hoct_env/hoct")" ] || { echo "$PREFIX is not the unpacked env"; exit 4; }
HPY=$PREFIX/bin/python
WRAP="$IN/hoct_cuda_first.py"
echo "hoct_cuda_first.py sha256 $(sha256sum "$WRAP" | cut -d' ' -f1) (expected 6460357629ee454f3beb1be44e67c5c8ff6142fa2936485a84e879184706d0de)"
mkdir -p "$JOB/hoct_cache" && cp "$IN/general_v1.pt" "$JOB/hoct_cache/general_v1.pt"
echo "general_v1.pt sha256 $(sha256sum "$JOB/hoct_cache/general_v1.pt" | cut -d' ' -f1) (registry 5bd836dfcb15ad796ea79a9595841a3e73b650a71c4acba3fc66aac65d745b33)"
hoct_env() { env -u PYTHONPATH LD_LIBRARY_PATH=/usr/local/nvidia/lib:/usr/local/nvidia/lib64 HOCT_CACHE_DIR="$JOB/hoct_cache" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 "$@"; }
hoct_env "$HPY" -c "import sys, torch, hoct, pyscipopt; print('hoct env', sys.version.split()[0], 'torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || true

for arm in raw dn; do
  if [ "$arm" = raw ]; then pre=FixedOffsetCorrected_Crop; else pre=FixedOffsetCorrected_Denoised_Crop; fi
  H="$PROJ/hoct_ft_$arm"
  S="$JOB/hoct_stage/$arm"
  mkdir -p "$H/RES" "$S/images" "$S/masks"
  : > "$H/frame_map.txt"
  for t in $(seq 1 600); do
    i=$(printf '%03d' $((t - 1))); T=$(printf '%04d' "$t")
    img="$IN/$pre/$SCENE/${SCENE}_C0_T$T.tif"
    msk="$IN/${pre}_3d_flows/$SCENE/${SCENE}_C0_T${T}_cp_masks.tif"
    [ -f "$img" ] && [ -f "$msk" ] || { echo "missing input for T$T: $img / $msk"; exit 5; }
    cp "$img" "$S/images/t$i.tif"   # node-local copies, as run_arm.sh read local files
    cp "$msk" "$S/masks/t$i.tif"
    echo "t$i T$T" >> "$H/frame_map.txt"
  done
  (cd "$S/images" && sha256sum t*.tif) > "$H/inputs_images.sha256"
  (cd "$S/masks" && sha256sum t*.tif) > "$H/inputs_masks.sha256"
  echo "hoct $arm: $(ls "$S/images" | wc -l) images, $(ls "$S/masks" | wc -l) masks"
  t0=$(date +%s)
  set +e
  (cd "$H" && hoct_env "$HPY" "$WRAP" track "$S/images" "$S/masks" -o "$H/RES" -f ctc --overwrite -d cuda \
     --scale 1 --scale 2.0 --scale 0.26 --scale 0.26) > "$H/run_hoct.log" 2>&1
  rc=$?
  set -e
  secs=$(( $(date +%s) - t0 ))
  scip=$(grep -c "Solver failed with Gurobi" "$H/run_hoct.log" || true)
  nres=$(find "$H/RES" -maxdepth 1 -name 'mask*.tif' | wc -l)
  printf '{"arm": "%s", "returncode": %s, "seconds": %s, "scip_fallback_lines": %s, "res_masks": %s, "res_track": %s, "command": "hoct_cuda_first.py track <stage>/images <stage>/masks -o RES -f ctc --overwrite -d cuda --scale 1 --scale 2.0 --scale 0.26 --scale 0.26"}\n' \
    "$arm" "$rc" "$secs" "$scip" "$nres" "$([ -f "$H/RES/res_track.txt" ] && echo true || echo false)" > "$H/receipt.json"
  cat "$H/receipt.json"
  tail -n 3 "$H/run_hoct.log"
  # the published runs fell back from Gurobi to SCIP: refuse a run that solved with anything else
  [ "$rc" -eq 0 ] && [ "$scip" -ge 1 ] && [ "$nres" -eq 600 ] && [ -f "$H/RES/res_track.txt" ] || { echo "hoct $arm FAILED"; exit 6; }
done
