"""Run a command under a resource monitor with a RAM safety watchdog.

Usage: python monrun.py <out_json> <gpu_index> -- cmd ...
Peak RSS = this process's children tree (sampled 0.2 s, like the harness ResourceMonitor).
GPU = whole-device memory.used on <gpu_index> (nvidia-smi -lms 200).
Watchdog: kill the child (by PID) if tree RSS > 120 GB or system available RAM < 30 GB.
"""

import json
import os
import signal
import subprocess
import sys
import threading
import time

import psutil

out_json, gpu = sys.argv[1], sys.argv[2]
cmd = sys.argv[sys.argv.index("--") + 1 :]
RSS_LIMIT, AVAIL_FLOOR = 120 * 2**30, 30 * 2**30

gpu_samples = []
smi = subprocess.Popen(
    ["nvidia-smi", "-i", gpu, "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-lms", "200"],
    stdout=subprocess.PIPE,
    text=True,
)


def read_gpu():
    for line in smi.stdout:
        try:
            gpu_samples.append(float(line.strip()))
        except ValueError:
            pass


threading.Thread(target=read_gpu, daemon=True).start()
time.sleep(1.0)
gpu_idle = min(gpu_samples) if gpu_samples else float("nan")

t0 = time.perf_counter()
child = subprocess.Popen(cmd)
proc = psutil.Process(child.pid)
peak, killed, min_avail = 0, None, psutil.virtual_memory().available
last_log = 0.0
while child.poll() is None:
    rss = 0
    try:
        for p in [proc, *proc.children(recursive=True)]:
            try:
                rss += p.memory_info().rss
            except psutil.Error:
                pass
    except psutil.Error:
        pass
    peak = max(peak, rss)
    avail = psutil.virtual_memory().available
    min_avail = min(min_avail, avail)
    now = time.perf_counter() - t0
    if now - last_log > 60:
        print(
            f"[monrun] t={now / 60:.1f} min rss={rss / 2**30:.1f} GB peak={peak / 2**30:.1f} GB "
            f"avail={avail / 2**30:.1f} GB gpu={gpu_samples[-1] if gpu_samples else 'na'} MiB",
            flush=True,
        )
        last_log = now
    if rss > RSS_LIMIT or avail < AVAIL_FLOOR:
        killed = f"rss={rss / 2**30:.1f}GB avail={avail / 2**30:.1f}GB at {now / 60:.1f} min"
        print(f"[monrun] WATCHDOG KILL pid {child.pid}: {killed}", flush=True)
        for p in [*proc.children(recursive=True), proc]:
            try:
                p.send_signal(signal.SIGKILL)
            except psutil.Error:
                pass
        break
    time.sleep(0.2)
rc = child.wait()
wall = time.perf_counter() - t0
time.sleep(0.5)
smi.terminate()
smi.wait(timeout=10)
res = dict(
    cmd=cmd,
    returncode=rc,
    seconds=round(wall, 1),
    peak_ram_gb=round(peak / 2**30, 2),
    min_avail_gb=round(min_avail / 2**30, 1),
    peak_gpu_gb=round(max(gpu_samples) / 1024, 2) if gpu_samples else None,
    gpu_idle_gb=round(gpu_idle / 1024, 2),
    killed=killed,
    cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
)
open(out_json, "w").write(json.dumps(res, indent=1))
print("[monrun] DONE", json.dumps(res), flush=True)
