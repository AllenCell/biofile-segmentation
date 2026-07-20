#!/usr/bin/env bash
# ============================================================================
# Re-denoise with the role-specific out_min policy:
#   * cyto / other FL channels -> out_min = MODE  (batch_norm default)
#   * nuclei (640) channel      -> out_min = percentile_above(mode, NUCLEI_LOW_PCT)
#     to clip biliverdin autofluorescence (which black-ref can't remove — it
#     partitions into membrane and carries FL signal there).
#
# raw_max is UNCHANGED (input clamp already correct), so this only re-derives
# out_min/out_max and re-applies the recast. Uses the pre-clamp float_stats
# sidecars, so it is correct even where the current uint16 is over-clipped.
#
# Flow: batch_norm --nuclei-low-pct -> patch run-dir + templates -> re-denoise
#       (fresh preprocess) -> contrast table.
# ============================================================================
set -uo pipefail

WINPY='/mnt/c/dev/BFS2_2.26.1_3.14/BFS/.venv/Scripts/python.exe'
ROOTW='C:\dev\BFS2_2.26.1_3.14\BFS\project'
NBNW='C:\dev\BFS2_2.26.1_3.14\BFS\project\no_batch_norm'
NBNL=/mnt/c/dev/BFS2_2.26.1_3.14/BFS/project/no_batch_norm
TPL=/mnt/c/dev/BFS2_2.26.1_3.14/BFS/project
CP3='C:\dev\BFS2_2.26.1_3.14\BFS\.venv-cp3\Scripts\python.exe'
SRC=/mnt/c/dev/BFS2_main_source_aicsfiles/BFS
SP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROC="$(wslpath -w "$SRC/scripts/process_and_train.py")"
BN="$(wslpath -w "$SRC/scripts/batch_norm.py")"

NUCLEI_LOW_PCT=20        # percentile above mode for the 640/nuclei out_min (biliverdin clip). 0 = mode.
RAW_MAX_PCT=99.999       # input clamp percentile (full-Z). 99.999 keeps mitotic/CAAX below input 1.0
                         # (real bright signal spans p99.99->p99.999); hot pixels (>p99.999) still excluded.
OUT_MAX_PCT=99.99        # OUTPUT percentile for out_max (before headroom). >99 so the mitotic/CAAX that
                         # raw_max preserved at the input aren't re-clipped to 65535 at the output recast.
BCS="3500008771,3500008806,3500008807,3500008811,3500008816,3500008817"

LIMIT_STACKS="${LIMIT_STACKS:-2}"   # stacks/barcode for the re-denoise passes (2 = fast; raise for full-res)

# batch_norm over the plate set: raw_max from the attenuation input at RAW_MAX_PCT (full-Z), nuclei
# out_min at P<NUCLEI_LOW_PCT> above mode (biliverdin clip), out_max at P<OUT_MAX_PCT> (bulk contrast).
run_bn(){ "$WINPY" "$BN" --project-root "$NBNW" --barcodes "$BCS" --headroom 0.20 \
    --nuclei-low-pct "$NUCLEI_LOW_PCT" --raw-max-percentile "$RAW_MAX_PCT" --raw-max-stride 1 \
    --out-max-percentile "$OUT_MAX_PCT" 2>&1 | tail -4; }

# Propagate const_ch + denoise_method from each run-dir configs (where batch_norm writes) to the
# template configs the denoise reads (_plate_ref prefers configs/). configs -> configs, NOT root.
copy_cfg(){ BCS="$BCS" NBNL="$NBNL" TPL="$TPL" python3 - <<'PYEOF'
import csv, os
nbn = os.environ["NBNL"]; tpl = os.environ["TPL"]
for bc in os.environ["BCS"].split(","):
    rp = f"{nbn}/{bc}/configs/processing_parameters.csv"; tp = f"{tpl}/{bc}/configs/processing_parameters.csv"
    if not (os.path.exists(rp) and os.path.exists(tp)):
        continue
    vals = {r[0]: r[1] for r in csv.reader(open(rp, newline=""))
            if len(r) >= 2 and (r[0].startswith("const_ch") or r[0] == "denoise_method")}
    rows = list(csv.reader(open(tp, newline=""))); seen = set()
    for row in rows:
        if row and row[0] in vals:
            row[1] = vals[row[0]]; seen.add(row[0])
    for k, v in vals.items():
        if k not in seen:
            rows.append([k, v, "denoise", "batch-norm (auto)"])
    csv.writer(open(tp, "w", newline="")).writerows(rows)
print("  const_ch + denoise_method -> template configs")
PYEOF
}

run_pp(){ "$WINPY" "$PROC" --project-root "$ROOTW" --barcodes "$BCS" \
    --variant windows --params-variant default --run-type no_batch_norm --stages preprocess \
    --gpu --limit-stacks "$LIMIT_STACKS" --cp3-python "$CP3" 2>&1 \
    | grep -Ei "Batch Complete|Preprocessing failed:|Denoise\] Ch[0-9]: raw_max=" | tail -25; }

# ---- GATES (same as converge_resume): editable-source bfs2 + raised WDDM TdrDelay ----
BFS2_FILE=$(cd /mnt/c && "$WINPY" -c "import bfs2,sys; sys.stdout.write(bfs2.__file__)" 2>/dev/null)
case "$BFS2_FILE" in
  *BFS2_main_source_aicsfiles*bfs2*__init__.py) echo "bfs2 = editable source" ;;
  *) echo "!! bfs2 not editable-source ('$BFS2_FILE'). Reinstall: $WINPY -m pip install -e $(wslpath -w "$SRC") --no-deps"; exit 1;;
esac
TDRHEX=$(reg.exe query 'HKLM\SYSTEM\CurrentControlSet\Control\GraphicsDrivers' /v TdrDelay 2>/dev/null | grep -oiE '0x[0-9a-f]+' | head -1)
if [ "$(( ${TDRHEX:-0} ))" -lt 60 ]; then
  echo "!! WDDM TdrDelay < 60s. Driver reinstall + $SP/set_tdr_delay.bat + reboot before re-denoising (GPU load)."; exit 1
fi

# TWO passes: changing raw_max changes the denoise output, so out_min/out_max must be measured AFTER
# the target raw_max is applied. Pass A sets raw_max and denoises (correct float_stats); batch_norm
# then derives out_min/out_max from THAT; Pass B applies the converged recast.
echo "########## PASS A: set target raw_max, denoise (float_stats at the final raw_max) ##########"
run_bn; copy_cfg; run_pp

echo "########## batch_norm on pass-A output (correct out_min/out_max at the final raw_max) ##########"
run_bn; copy_cfg

echo "########## PASS B: final re-denoise (converged recast) ##########"
run_pp

echo "########## contrast table ##########"
"$WINPY" - <<'PYEOF'
import glob, os, csv, numpy as np, tifffile
root=r"C:\dev\BFS2_2.26.1_3.14\BFS\project\no_batch_norm"
print(f"{'barcode':<12}{'cyto p99%':>10}{'nuclei p99%':>13}{'nuc %black':>12}")
for bc in sorted(os.listdir(root)):
    base=os.path.join(root,bc,"preprocessed","BROffsetCorrected_AttenuationCorrected_Denoised_Crop")
    if not os.path.isdir(base): continue
    pf=os.path.join(root,bc,f"{bc}.processing_parameters.csv"); idx={}
    for r in csv.reader(open(pf)):
        if len(r)>=2 and r[0] in ("nuclei_channel_index","cyto_channel_index"): idx[r[0]]=r[1]
    nuc,cyt=idx.get("nuclei_channel_index"),idx.get("cyto_channel_index"); pct={}; blk="-"
    for c in set(x for x in (nuc,cyt) if x):
        fs=sorted(glob.glob(os.path.join(base,"*_S0",f"*_C{c}_*.tif")))
        if fs:
            v=tifffile.imread(fs[0]).astype("float64")
            pct[c]=float(np.percentile(v,99))/65535
            if c==nuc: blk=f"{100*np.mean(v<=0):.0f}%"
    print(f"{bc:<12}{(f'{pct[cyt]:.0%}' if cyt in pct else '-'):>10}{(f'{pct[nuc]:.0%}' if nuc in pct else '-'):>13}{blk:>12}")
PYEOF
echo "REDENOISE_DONE"
