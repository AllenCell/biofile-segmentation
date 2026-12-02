# Figures S10 A/B (and Table S4's single-stack throughput rows, Figure 1D's speedups) inside the Beaker job
# (beaker_run.py plan --script). The October 22 sequence that the published table comes from
# (F:\BFS2_perf_benchmark_20261022\driver.sh), as ../../../regen_main/s10/run_s10.sh replayed it on the workstation:
#   warmup F,G (TensorRT engine builds, not timed rows) -> run1 A-G -> run2 A,E,F,G -> denoise P cold, P warm, Q,
#   R build (not a timed row), R, R2
# each step one scripts/benchmark_performance.py call (byte-identical to the October run's 2f8bea617 copy; uploaded,
# the image has no scripts/), one variant at a time on the job's one GPU, the variants' CSVs written by the script
# from the plan's rewritten October base.csv. Not replayed: run_s10.sh's 120 s idle gate (the job owns its GPU) and
# its Windows/WSL receipts. Timings from a cluster GPU are not comparable with the published workstation numbers;
# the route reproduces the table's structure, the backends engaged, the object counts and the exact checks.
# Outputs: $PROJ/results/<step>/ (results.csv, RESULTS.md, configs/, logs/, outputs/<variant>/ masks) and
# $PROJ/results/den_outputs/<name>/ (the denoised stack each denoise step left), $PROJ/receipt/env.txt.
set -euo pipefail
IN="$DATA/inputs"
R="$PROJ/results"
mkdir -p "$R" "$PROJ/receipt"
{
  echo "started $(date -u +%FT%TZ) on $(hostname) (Beaker job)"
  python -c "import bfs2, sys; print('bfs2', bfs2.__version__, bfs2.__file__, sys.version.split()[0])"
  echo "benchmark_performance.py sha256 $(sha256sum "$IN/benchmark_performance.py" | cut -d' ' -f1)"
  echo "bench_cli.py sha256 $(sha256sum "$IN/bench_cli.py" | cut -d' ' -f1)"
  python -c "import torch, tensorrt, cellpose; from importlib.metadata import version; print('torch', torch.__version__, 'cuda', torch.version.cuda, '| tensorrt', tensorrt.__version__, '| cellpose', version('cellpose'))" 2>&1 | grep -v CuPy || true
  nvidia-smi --query-gpu=index,name,uuid,driver_version,memory.total,power.limit,clocks.max.sm --format=csv || true
} > "$PROJ/receipt/env.txt" 2>&1
cat "$PROJ/receipt/env.txt"
FAILED=""
bench() {  # bench <step> <variants...>, as run_s10.sh's bench() without the idle gate
  local sub=$1 rc
  shift
  echo "$(date -u +%T) START $sub: $*"
  nvidia-smi > "$PROJ/receipt/${sub}_pre.txt" 2>&1 || true
  set +e
  python "$IN/benchmark_performance.py" --bfs-python "$(command -v python)" --cli "$IN/bench_cli.py" \
    --base-config "$CSV" --project-root "$PROJ" --out "$R/$sub" --gpu 0 --keep-outputs \
    --allow-destructive-cleanup --timeout 10800 --variants "$@" > "$R/results_$sub.out" 2>&1
  rc=$?
  set -e
  echo "$(date -u +%T) END $sub rc=$rc"
  tail -n 3 "$R/results_$sub.out"
  [ $rc -eq 0 ] || FAILED="$FAILED $sub(rc=$rc)"
}
keep_denoised() {  # the denoised output the last denoise variant wrote (October's keep_denoised)
  local d
  d=$(ls -d "$PROJ"/preprocessed/*Denoised* 2>/dev/null | grep -v bench-bak | head -1 || true)
  if [ -n "$d" ]; then mkdir -p "$R/den_outputs"; cp -r "$d" "$R/den_outputs/$1"; echo "kept $d -> den_outputs/$1"
  else echo "WARNING: no denoised output after $1"; FAILED="$FAILED keep_$1"; fi
}
bench warmup F_trt_roi_ds2 G_trt_only
bench run1 A_cp_default B_bf16 C_roi D_ds2 E_roi_ds2 F_trt_roi_ds2 G_trt_only
bench run2 A_cp_default E_roi_ds2 F_trt_roi_ds2 G_trt_only
bench den_P_cold P_pytorch; keep_denoised P_cold
grep -q "Resolved cp3_python: /app/.venv-cp3/bin/python" "$R/den_P_cold/logs/P_pytorch.log" ||
  { echo "WARNING: P_cold did not resolve cp3_python to the image's Cellpose 3 env"; FAILED="$FAILED cp3_python"; }
bench den_P_warm P_pytorch; keep_denoised P_warm
bench den_Q Q_bf16; keep_denoised Q
bench den_R_build R_trt; keep_denoised R_build
bench den_R R_trt; keep_denoised R
bench den_R2 R_trt; keep_denoised R2
grep -h "^bench_cli: bfs2" "$R"/*/logs/*.log | sort | uniq -c > "$PROJ/receipt/bench_cli_bfs2_lines.txt" || true
find "$BFS2_TRT_CACHE_DIR" -type f -printf '%s %P\n' 2>/dev/null | sort -k2 > "$PROJ/receipt/trt_cache_built.txt" || true
echo "finished $(date -u +%FT%TZ)${FAILED:+ failed:$FAILED}" | tee -a "$PROJ/receipt/env.txt"
[ -z "$FAILED" ]
