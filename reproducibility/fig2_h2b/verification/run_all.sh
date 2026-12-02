#!/bin/bash
# Every Figure 2 / S2 / S3 check in this folder, in one go, CPU only.
#   FIGREPO=<bfs-paper-figures checkout at 958e372ae9> WORKSPACE=<new empty folder> bash run_all.sh
# Reads F: and D: read-only. Writes only $WORKSPACE, $FIGREPO/.venv and $FIGREPO/results/<today>/.
# Prints, for each check with a recorded output, whether the new output equals it.
set -u
V=$(cd "$(dirname "$0")" && pwd)
: "${FIGREPO:?set FIGREPO}" "${WORKSPACE:?set WORKSPACE}"
export FIGREPO WORKSPACE CUDA_VISIBLE_DEVICES=""
O=$WORKSPACE/out; mkdir -p "$O"
bash "$V/make_workspace.sh" || exit 1
norm() {  # drop what changes on every run: wall times, scratch paths, gzip-header hashes
  sed -E -e '/^secs|bfs_figures from|objects\.csv\.gz rerun/d' -e 's/[0-9.]+ s$//' "$1"
}
same() {  # same <new> <recorded>
  if diff -q <(norm "$1") <(norm "$2") >/dev/null; then
    echo "   equals recorded $(basename "$(dirname "$2")")/$(basename "$2")"
  else echo "   DIFFERS from recorded $2"; fi
}
for s in a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12; do
  t=$(date +%s); bash "$V/run.sh" "$V/$s.py" > "$O/$s.out" 2>&1; echo "$s rc=$? $(( $(date +%s) - t )) s"
  [ -f "$V/rerun_2026-10-27/$s.out" ] && same "$O/$s.out" "$V/rerun_2026-10-27/$s.out"
done
bash "$V/g1.sh" > "$O/g1.out" 2>&1; echo "g1 rc=$?"; same "$O/g1.out" "$V/rerun_2026-10-27/g1.out"
bash "$V/rescore/run.sh" > "$O/rescore.out" 2>&1; echo "rescore rc=$?"
for s in F2-L-S08 F2-H-S21; do
  a=$(gzip -dc "$WORKSPACE/rescore/out/scenes/$s/objects.csv.gz" | sha256sum | cut -c1-16)
  b=$(gzip -dc "/mnt/f/BFS_figure2_reference_options_20260923/scenes/$s/objects.csv.gz" | sha256sum | cut -c1-16)
  echo "$s objects.csv decompressed rerun=$a archived=$b $([ "$a" = "$b" ] && echo IDENTICAL || echo DIFFERENT)"
done >> "$O/rescore.out"
same "$O/rescore.out" "$V/rerun_2026-10-27/rescore.out"
bash "$V/export/run.sh" > "$O/export.out" 2>&1; echo "export rc=$?"; same "$O/export.out" "$V/rerun_2026-10-27/export.out"
cd "$FIGREPO" || exit 1
uv sync --frozen --extra images >/dev/null 2>&1
uv run --frozen --extra images python -I "$V/s2/sections.py" "$FIGREPO" > "$O/s2_sections.out" 2>&1; echo "s2/sections rc=$?"
same "$O/s2_sections.out" "$V/s2/sections.out"
uv run --frozen --extra images python -I "$V/s2/restage.py" "$FIGREPO" "$WORKSPACE/s2_restage" > "$O/s2_restage.out" 2>&1; echo "s2/restage rc=$?"
same "$O/s2_restage.out" "$V/s2/restage.out"
uv run --frozen python -I "$V/s3/inputs.py" "$FIGREPO" > "$O/s3_inputs.out" 2>&1; echo "s3/inputs rc=$?"; same "$O/s3_inputs.out" "$V/s3/inputs.out"
uv run --frozen python -I "$V/s3/rereduce.py" "$FIGREPO" "$WORKSPACE/s3_tables" 2>/dev/null > "$O/s3_rereduce.out"; echo "s3/rereduce rc=$?"
same "$O/s3_rereduce.out" "$V/s3/rereduce.out"
uv run --frozen python -I "$V/s3/legend_numbers.py" "$FIGREPO" > "$O/s3_legend.out" 2>&1; echo "s3/legend_numbers rc=$?"; same "$O/s3_legend.out" "$V/s3/legend_numbers.out"
bash "$V/tier1/run.sh" > "$O/tier1.out" 2>&1; echo "tier1 rc=$?"; grep -E 'DIFFERENT|tier1 status' "$O/tier1.out" | grep -v 'raw DIFFERENT, normalized IDENTICAL'
