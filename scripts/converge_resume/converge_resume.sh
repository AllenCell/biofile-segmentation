#!/usr/bin/env bash
# ============================================================================
# RESUME the label-free denoise batch-norm convergence after the 2026-07-12
# GPU-TDR crash (bugcheck 0x7F) that died mid-pass-A on barcode 3500008817.
#
# On-disk state this resumes from (verified against the actual project layout):
#   pass A COMPLETE (float_stats, converged raw_max in run-dir CSV):
#     3500008771, 3500008806, 3500008807, 3500008811, 3500008816
#   pass A PARTIAL (3/5 scenes; run-dir CSV keeps raw_max 1159/289):
#     3500008817
#   NO DATA (bootstrap needed):        3500008847
#   non-processable (excluded):        3500008808
#   auto-skipped (no params/filelist): 3500008848
#
# Two corrections vs the naive resume, both required by verification:
#  * TEMPLATE RESET: the project/<bc>/<bc>.processing_parameters.csv templates
#    were overwritten with DEFAULT raw_max (1000/80/2000/2000) on 07-13 ~10:02.
#    The converged histogram raw_max survives only in the RUN-DIR CSVs, so
#    Phase R restores template raw_max from them before anything re-denoises.
#  * 847 BOOTSTRAP: 847 has no attenuation crops, so its histogram raw_max
#    can't be derived yet. Phase A0 preprocesses 847 once (to make the crops),
#    derives raw_max p99.9 on its active channels, then pass A re-denoises it.
#
# Flow: R (restore) -> A0 (bootstrap 847) -> 1b (pass A: 817+847) ->
#       2 (batch_norm) -> 3 (fresh pass B) -> contrast table.
# ============================================================================
set -uo pipefail

WINPY='/mnt/c/dev/BFS2_2.26.1_3.14/BFS/.venv/Scripts/python.exe'
ROOTW='C:\dev\BFS2_2.26.1_3.14\BFS\project'
NBNW='C:\dev\BFS2_2.26.1_3.14\BFS\project\no_batch_norm'
NBNL=/mnt/c/dev/BFS2_2.26.1_3.14/BFS/project/no_batch_norm
TPL=/mnt/c/dev/BFS2_2.26.1_3.14/BFS/project
CP3='C:\dev\BFS2_2.26.1_3.14\BFS\.venv-cp3\Scripts\python.exe'
SRC=/mnt/c/dev/BFS2_main_source_aicsfiles/BFS
SP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # dir holding this script + patch_rundir_from_report.py
PROC="$(wslpath -w "$SRC/scripts/process_and_train.py")"
BN="$(wslpath -w "$SRC/scripts/batch_norm.py")"

# 7 processable barcodes (808 non-processable, 847 included per user). Order = numeric.
BCS="3500008771,3500008806,3500008807,3500008811,3500008816,3500008817,3500008847"
BOOT=3500008847          # no data -> bootstrap for histogram raw_max
REDO="3500008817,3500008847"   # (re)run pass A for these with correct raw_max

# preprocess a barcode set (default all)
run_pp(){ local bcs="${1:-all}"; "$WINPY" "$PROC" --project-root "$ROOTW" --barcodes "$bcs" \
    --variant windows --params-variant default --run-type no_batch_norm --stages preprocess \
    --gpu --limit-stacks 5 --cp3-python "$CP3" 2>&1 \
    | grep -Ei "Batch Complete|Preprocessing failed:|Ch[0-9]: raw_max=" | tail -25; }

# assert a barcode's denoise finished: #scenes with float_stats == #raw scenes (both >0)
assert_complete(){
  local bc="$1"
  local base="$NBNL/$bc/preprocessed/BROffsetCorrected_AttenuationCorrected_Denoised_Crop"
  local raw="$NBNL/$bc/preprocessed/Raw_Crop"
  local nr nf
  nr=$(find "$raw" -maxdepth 1 -type d -name '*_S0' 2>/dev/null | wc -l)
  nf=$(find "$base" -name 'float_stats_ch*.json' 2>/dev/null | xargs -r -n1 dirname | sort -u | wc -l)
  if [ "$nr" -gt 0 ] && [ "$nf" -eq "$nr" ]; then
    echo "  $bc complete ($nf/$nr scenes)"
  else
    echo "!! $bc INCOMPLETE ($nf/$nr scenes have float_stats) — stopping before batch_norm."; exit 1
  fi
}

# ---- SAFETY GATE: the last run hard-hung the box via a GPU TDR -> bugcheck 0x7F. ----
# TdrDelay was ALREADY 10s and STILL crashed, so the timeout raise is only headroom; the real
# fixes are a CLEAN NVIDIA DRIVER REINSTALL + lower GPU concurrency. Gate requires TdrDelay>=60
# as proof set_tdr_delay.bat was applied AND the box rebooted. reg.exe -> "0x3c" => 60.
TDRHEX=$(reg.exe query 'HKLM\SYSTEM\CurrentControlSet\Control\GraphicsDrivers' /v TdrDelay 2>/dev/null | grep -oiE '0x[0-9a-f]+' | head -1)
TDR=$(( ${TDRHEX:-0} ))
if [ "$TDR" -lt 60 ]; then
  echo "!! WDDM TdrDelay = ${TDR}s (need >=60; it was already 10s and STILL bugchecked last night)."
  echo "!! Before resuming you MUST: (1) clean-reinstall the NVIDIA driver (DDU + latest),"
  echo "!!   (2) run (elevated) $SP/set_tdr_delay.bat, (3) REBOOT, (4) bash $SP/gpu_healthcheck.sh."
  exit 1
fi
echo "WDDM TdrDelay OK (${TDR}s)."

# ---- GATE: bfs2 must be the editable SOURCE install, not a stale pinned site-packages copy. ----
# (A pinned copy silently ran the pre-fix preprocessing code — no float-stats sidecar / BR-crop fix.)
# Check from a neutral cwd (C:\) so cwd-shadowing can't produce a false pass.
BFS2_FILE=$(cd /mnt/c && "$WINPY" -c "import bfs2,sys; sys.stdout.write(bfs2.__file__)" 2>/dev/null)
case "$BFS2_FILE" in
  *BFS2_main_source_aicsfiles*bfs2*__init__.py) echo "bfs2 = editable source ($BFS2_FILE)";;
  *) echo "!! bfs2 resolves to '$BFS2_FILE' — NOT the source repo (stale pinned copy)."
     echo "!! Reinstall editable, then re-run:"
     echo "!!   $WINPY -m pip install -e $(wslpath -w "$SRC") --no-deps"
     exit 1;;
esac

echo "########## PHASE R: restore converged raw_max from run-dir CSVs into templates ##########"
# (templates were reset to defaults 07-13 ~10:02; run-dir CSVs hold the histogram raw_max)
python3 - <<'PYEOF'
import csv, glob, os
nbn = "/mnt/c/dev/BFS2_2.26.1_3.14/BFS/project/no_batch_norm"
tpl = "/mnt/c/dev/BFS2_2.26.1_3.14/BFS/project"
for d in sorted(glob.glob(f"{nbn}/35*")):
    bc = os.path.basename(d)
    rp = f"{d}/configs/processing_parameters.csv"
    tp = f"{tpl}/{bc}/configs/processing_parameters.csv"
    if not (os.path.exists(rp) and os.path.exists(tp)):
        continue
    vals = {r[0]: r[1] for r in csv.reader(open(rp, newline="")) if len(r) >= 2 and r[0].endswith("_raw_max")}
    rows = list(csv.reader(open(tp, newline=""))); n = 0
    for row in rows:
        if row and row[0] in vals and row[1] != vals[row[0]]:
            row[1] = vals[row[0]]; n += 1
    csv.writer(open(tp, "w", newline="")).writerows(rows)
    print(f"  {bc}: restored {n} raw_max value(s) to template")
PYEOF

echo "########## PHASE A0: bootstrap ${BOOT} -> attenuation crops -> histogram raw_max ##########"
rm -rf "$NBNL/$BOOT"
run_pp "$BOOT"    # default raw_max; we only need the attenuation crops it produces
"$WINPY" - <<PYEOF
import glob, os, csv, numpy as np, tifffile
nbn = r"C:\dev\BFS2_2.26.1_3.14\BFS\project\no_batch_norm"
tpl = r"C:\dev\BFS2_2.26.1_3.14\BFS\project"
bc = "$BOOT"
att = os.path.join(nbn, bc, "preprocessed", "BROffsetCorrected_AttenuationCorrected_Crop")
if not os.path.isdir(att):
    raise SystemExit(f"!! {bc}: bootstrap produced no attenuation crops at {att}")
pf = os.path.join(nbn, bc, "configs", "processing_parameters.csv"); idx = {}
for r in csv.reader(open(pf)):
    if len(r) >= 2 and r[0] in ("nuclei_channel_index", "cyto_channel_index"):
        idx[r[0]] = int(r[1])
edits = {}
for c in sorted(set(idx.values())):
    fs = sorted(glob.glob(os.path.join(att, "*_S0", f"*_C{c}_*.tif")))[:3]
    if fs:
        edits[f"const_ch{c}_raw_max"] = str(int(np.median([np.percentile(tifffile.imread(f), 99.9) for f in fs])))
tp = os.path.join(tpl, bc, "configs", "processing_parameters.csv"); rows = list(csv.reader(open(tp, newline="")))
applied = {}
for row in rows:
    if row and row[0] in edits:
        row[1] = edits[row[0]]; applied[row[0]] = edits.pop(row[0])
csv.writer(open(tp, "w", newline="")).writerows(rows)
print(f"  {bc}: histogram raw_max -> {applied}")
PYEOF

echo "########## PHASE 1b: (re)run pass A for ${REDO} with correct raw_max ##########"
if ! grep -qE 'const_ch[0-9]+_raw_max' "$TPL/3500008817/3500008817.processing_parameters.csv"; then
  echo "!! raw_max missing from 817 template after restore — aborting."; exit 1
fi
IFS=',' read -ra REDO_ARR <<< "$REDO"
for bc in "${REDO_ARR[@]}"; do rm -rf "$NBNL/$bc"; done
run_pp "$REDO"
for bc in "${REDO_ARR[@]}"; do assert_complete "$bc"; done

echo "########## PHASE 2: batch_norm (out_min/out_max from float_stats) -> run-dir + templates ##########"
"$WINPY" "$BN" --project-root "$NBNW" --barcodes "$BCS" --headroom 0.20 2>&1 | tail -3
python3 "$SP/patch_rundir_from_report.py" "$NBNL/batch_norm_report.csv" "$NBNL"
# copy converged const_ch from run-dir CSVs into templates for the fresh pass B (scoped to BCS)
BCS="$BCS" python3 - <<'PYEOF'
import csv, os
nbn = "/mnt/c/dev/BFS2_2.26.1_3.14/BFS/project/no_batch_norm"
tpl = "/mnt/c/dev/BFS2_2.26.1_3.14/BFS/project"
for bc in os.environ["BCS"].split(","):
    # const_ch lives in configs/ (batch_norm writes it there; the denoise reads it there) -- NOT root.
    rp = f"{nbn}/{bc}/configs/processing_parameters.csv"
    tp = f"{tpl}/{bc}/configs/processing_parameters.csv"
    if not (os.path.exists(rp) and os.path.exists(tp)):
        continue
    vals = {r[0]: r[1] for r in csv.reader(open(rp, newline="")) if len(r) >= 2 and r[0].startswith("const_ch")}
    rows = list(csv.reader(open(tp, newline=""))); n = 0
    for row in rows:
        if row and row[0] in vals and row[0].startswith("const_ch") and row[1] != vals[row[0]]:
            row[1] = vals[row[0]]; n += 1
    csv.writer(open(tp, "w", newline="")).writerows(rows)
    print(f"  {bc}: {n} const_ch -> template")
PYEOF

echo "########## PHASE 3: fresh preprocess pass B (converged const_ch, 7 barcodes) ##########"
rm -rf "$NBNL"; run_pp "$BCS"

echo "########## converged contrast table ##########"
"$WINPY" - <<'PYEOF'
import glob, os, csv, numpy as np, tifffile
root = r"C:\dev\BFS2_2.26.1_3.14\BFS\project\no_batch_norm"
print(f"{'barcode':<12}{'scope':<9}{'cyto p99%':>10}{'nuclei p99%':>13}")
for bc in sorted(os.listdir(root)):
    base = os.path.join(root, bc, "preprocessed", "BROffsetCorrected_AttenuationCorrected_Denoised_Crop")
    if not os.path.isdir(base):
        continue
    pf = os.path.join(root, bc, f"{bc}.processing_parameters.csv"); idx = {}; nm = ""
    for r in csv.reader(open(pf)):
        if len(r) >= 2 and r[0] in ("nuclei_channel_index", "cyto_channel_index"): idx[r[0]] = r[1]
        if len(r) >= 2 and r[0] == "ch2_name": nm = r[1]
    nuc, cyt = idx.get("nuclei_channel_index"), idx.get("cyto_channel_index"); pct = {}
    for c in set(x for x in (nuc, cyt) if x):
        fs = sorted(glob.glob(os.path.join(base, "*_S0", f"*_C{c}_*.tif")))
        if fs: pct[c] = float(np.percentile(tifffile.imread(fs[0]), 99)) / 65535
    scope = "Nikon0" if nm == "EM B525/50" else ("Nikon2" if nm == "Cam1 left" else "Nikon1")
    print(f"{bc:<12}{scope:<9}{(f'{pct[cyt]:.0%}' if cyt in pct else '-'):>10}{(f'{pct[nuc]:.0%}' if nuc in pct else '-'):>13}")
PYEOF
echo "CONVERGENCE_DONE"
