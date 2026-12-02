"""Shared GPU scheduler for the Figure 2-4 republish job lists.

    python sched.py            # runs until every job in jobs/*.jobs is done or failed

Every loop it re-reads jobs/*.jobs (TSV: priority, case_id, model, input, est_minutes, est_gpu_gb, done_file,
command) and slots.json ({"<gpu>": <concurrent jobs>}, e.g. {"0": 1, "1": 0}), so job lists and GPU shares can be
changed while it runs. Job lists named in jobs/hold.txt are not started. A job starts on a GPU with a free slot and at least est_gpu_gb + MARGIN_GB free memory, in
priority order (lowest first), with CUDA_VISIBLE_DEVICES set. A job whose done_file exists is skipped; a job that
exits non-zero is recorded in failed.tsv and not retried. PAUSE stops new starts; STOP also exits once running
jobs finish. Every start/end goes to sched_log.tsv.
"""

import csv
import json
import os
import subprocess
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
MARGIN_GB = 4


def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(*fields):
    with open(HERE / "sched_log.tsv", "a") as f:
        f.write("\t".join([now(), *map(str, fields)]) + "\n")


def free_gb(gpu):
    out = subprocess.run(
        ["nvidia-smi", "-i", gpu, "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
    ).stdout
    return int(out.strip()) / 1024


def load_jobs():
    jobs = []
    hold = HERE / "jobs" / "hold.txt"
    held = set(hold.read_text().split()) if hold.exists() else set()
    for p in sorted((HERE / "jobs").glob("*.jobs")):
        if p.stem in held:
            continue
        for r in csv.DictReader(open(p, newline="", encoding="utf-8"), delimiter="\t"):
            r["list"] = p.stem
            jobs.append(r)
    return sorted(jobs, key=lambda r: (int(r["priority"]), r["list"], r["case_id"]))


failed = (
    {r[1] for r in csv.reader(open(HERE / "failed.tsv"), delimiter="\t")} if (HERE / "failed.tsv").exists() else set()
)
running = {}  # case_id -> (Popen, gpu, job)
log("sched_start")
while True:
    for case, (proc, gpu, job) in list(running.items()):
        rc = proc.poll()
        if rc is None:
            continue
        del running[case]
        ok = rc == 0 and Path(job["done_file"]).exists()
        log("end", job["list"], case, f"gpu{gpu}", f"rc={rc}", "ok" if ok else "FAILED")
        if not ok:
            failed.add(case)
            with open(HERE / "failed.tsv", "a") as f:
                f.write(f"{job['list']}\t{case}\t{rc}\t{now()}\n")
    jobs = load_jobs()
    pending = [
        j
        for j in jobs
        if j["case_id"] not in running and j["case_id"] not in failed and not Path(j["done_file"]).exists()
    ]
    stop = (HERE / "STOP").exists()
    if stop or not pending:
        if not running:
            log("sched_exit", "STOP" if stop else "all done", f"failed={len(failed)}")
            break
    elif not (HERE / "PAUSE").exists():
        slots = json.loads((HERE / "slots.json").read_text())
        for gpu, n in slots.items():
            busy = sum(1 for _, g, _ in running.values() if g == gpu)
            if busy >= n or not pending:
                continue
            job = pending[0]
            if free_gb(gpu) < float(job["est_gpu_gb"]) + MARGIN_GB:
                continue
            pending.pop(0)
            out = open(HERE / "logs" / f"{job['case_id']}.sched.log", "a")
            proc = subprocess.Popen(
                ["bash", "-c", job["command"]],
                stdout=out,
                stderr=subprocess.STDOUT,
                env={**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": gpu},
            )
            running[job["case_id"]] = (proc, gpu, job)
            log("start", job["list"], job["case_id"], f"gpu{gpu}", f"pid={proc.pid}", f"prio={job['priority']}")
            time.sleep(20)  # let the job allocate before the next memory check
    time.sleep(15)
