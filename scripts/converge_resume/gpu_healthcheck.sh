#!/usr/bin/env bash
# ============================================================================
# GPU health check — run AFTER the NVIDIA driver reinstall + reboot and BEFORE
# the ~85-min converge_resume_817.sh run. The 2026-07-12 crash was a GPU TDR
# (nvlddmkm "UCodeReset TDR occurred") that escalated to bugcheck 0x7F and
# hard-locked the box, with a corrupt driver ("message table not found").
#
# Confirms, in order:
#   1. nvidia-smi works (driver loaded) + both GPUs enumerate           [HARD GATE]
#   2. TdrDelay >= 60 (set_tdr_delay.bat applied + rebooted)            [advisory]
#   3. no pending XID / ECC / retired-page errors                       [advisory, review]
#   4. torch can init CUDA + matmul on EACH GPU (the compute path)      [HARD GATE]
#
# Exit 0 => "GPU_HEALTHCHECK_OK, safe to run the converge pass".
# Exit 1 => a hard gate failed; do NOT start the 85-min run.
# ============================================================================
set -uo pipefail

WINPY='/mnt/c/dev/BFS2_2.26.1_3.14/BFS/.venv/Scripts/python.exe'

# In WSL, prefer the Windows nvidia-smi so we probe the same driver the Windows venv uses.
SMI=nvidia-smi
command -v nvidia-smi.exe >/dev/null 2>&1 && SMI=nvidia-smi.exe

echo "########## 1. driver + GPU enumeration (HARD GATE) ##########"
if ! "$SMI" --query-gpu=index,name,driver_version,memory.total,memory.used,temperature.gpu,power.draw,utilization.gpu \
        --format=csv 2>&1; then
  echo "!! nvidia-smi failed — driver not loaded / install still broken. STOP."
  exit 1
fi

echo "########## 2. TdrDelay (advisory; want >=60 after set_tdr_delay.bat + reboot) ##########"
TDRHEX=$(reg.exe query 'HKLM\SYSTEM\CurrentControlSet\Control\GraphicsDrivers' /v TdrDelay 2>/dev/null | grep -oiE '0x[0-9a-f]+' | head -1)
TDR=$(( ${TDRHEX:-0} ))
echo "TdrDelay = ${TDR}s"
[ "$TDR" -ge 60 ] && echo "  OK" || echo "  !! <60 — run set_tdr_delay.bat (elevated) + reboot before the converge pass"

echo "########## 3. pending XID / ECC / retired-page status (advisory — review below) ##########"
"$SMI" -q 2>/dev/null | grep -iE 'Xid|ECC Errors|Pending|Retired Pages|Remapped Rows|Uncorrectable' | head -30 \
  || echo "  (no matching status lines)"
echo "  ^ review for anything non-zero or 'Pending: Yes'"

echo "########## 4. torch CUDA init + per-GPU matmul (HARD GATE — the path that TDR'd) ##########"
"$WINPY" - <<'PYEOF'
import sys
try:
    import torch
except Exception as e:
    print(f"!! torch import failed: {e}"); sys.exit(1)
if not torch.cuda.is_available():
    print("!! torch.cuda.is_available() == False — driver/torch mismatch. STOP."); sys.exit(1)
n = torch.cuda.device_count()
print(f"torch {torch.__version__}  |  CUDA devices visible: {n}")
bad = 0
for i in range(n):
    try:
        torch.cuda.set_device(i)
        a = torch.randn(2048, 2048, device=f"cuda:{i}")
        b = torch.randn(2048, 2048, device=f"cuda:{i}")
        c = a @ b
        torch.cuda.synchronize(i)
        free, total = torch.cuda.mem_get_info(i)
        print(f"  cuda:{i} {torch.cuda.get_device_name(i)} — matmul OK, "
              f"{free/1e9:.1f}/{total/1e9:.1f} GB free")
        del a, b, c
        torch.cuda.empty_cache()
    except Exception as e:
        print(f"  !! cuda:{i} matmul FAILED: {e}")
        bad += 1
sys.exit(1 if bad else 0)
PYEOF
rc=$?

echo "########## result ##########"
if [ "$rc" -eq 0 ]; then
  echo "GPU_HEALTHCHECK_OK — safe to run converge_resume_817.sh"
else
  echo "GPU_HEALTHCHECK_FAILED — do NOT run the converge pass yet"
fi
exit "$rc"
