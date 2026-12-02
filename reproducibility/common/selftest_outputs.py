"""Self-test of the output options in beaker_run.py and repro_out.py, without a cluster or the shared storage.

    python reproducibility/common/selftest_outputs.py <scratch dir> [--image <beaker image>] [--vast]

Run from the root of a BFS checkout with a Python that has beaker-py. It
1. plans a two-stage job with the real `plan` (beaker-py parses the spec; nothing is uploaded or submitted);
2. runs the generated job.sh with stand-in `bfs` and `python` commands, a fake /data and a fake node scratch,
   once succeeding and once failing in the second stage, and checks the markers, SHA256SUMS, what reaches
   out/project and that the node scratch is deleted;
3. runs `collect` with a stand-in `aws` that maps the workspace bucket onto the fake /data, delivering to a local
   root, and checks RUN_INFO.json, SHA256SUMS and that the run's storage is deleted;
4. with --vast, delivers a small folder to \\\\allen\\aics\\bfs\\_repro_out_selftest\\<stamp> with robocopy, checks
   it file by file and by sha256, and deletes it again.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable
S3 = "s3://octo.hub.workspaces/workspaces/aihub-cell-bioimage-suite2"

STUB_BFS = r"""#!/bin/bash
# stand-in for `bfs batch <csv> <file list> --stages <s> --output-dir <dir>`: writes a few outputs per stage
out=""; stage=""
while [ $# -gt 0 ]; do
  case "$1" in --output-dir) out=$2; shift;; --stages) stage=$2; shift;; esac; shift
done
mkdir -p "$out/$stage" "$out/logs"
head -c 200000 /dev/urandom > "$out/$stage/image_S0_C0_T0001.tif"
echo "stage $stage ran" > "$out/logs/$stage.log"
[ "$stage" = "${FAIL_STAGE:-none}" ] && { echo "failing on purpose" >> "$out/logs/$stage.log"; exit 3; }
# a cancel or a node preemption: SIGTERM to the job script while this step runs, and the step exits 0
[ -n "${FAKE_SIGTERM_JOB:-}" ] && { kill -TERM "$PPID"; exit 0; }
exit 0
"""
STUB_PY = '#!/bin/bash\necho stand-in python "$@"\n'
STUB_AWS = r"""#!/usr/bin/env python3
# stand-in for `aws --profile p s3 {sync,cp,ls,rm}` on the workspace bucket, mapped onto a local folder
import os, shutil, sys
from pathlib import Path
root, bucket = Path(os.environ["FAKE_S3_ROOT"]), os.environ["FAKE_S3_BUCKET"]
args = [a for a in sys.argv[1:] if a not in ("--only-show-errors", "--recursive")]
if args[:2] == ["--profile", args[1] if len(args) > 1 else ""]:
    args = args[2:]
def local(p):
    return root / p[len(bucket):].lstrip("/") if p.startswith(bucket) else Path(p)
op = args[1]
if op == "ls":  # prints what `aws s3 ls` prints: "date time size name" per object, "PRE name/" per folder
    import time
    p = local(args[2])
    if not p.exists():
        sys.exit(1)
    for c in sorted(p.iterdir()) if p.is_dir() else [p]:
        if c.is_dir():
            print(f"{'PRE':>30} {c.name}/")
        else:
            t = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(c.stat().st_mtime))
            print(f"{t} {c.stat().st_size:>10} {c.name}")
    sys.exit(0)
if op == "rm":
    shutil.rmtree(local(args[2]), ignore_errors=True); sys.exit(0)
src, dst = local(args[2]), local(args[3])
if src.is_dir():
    shutil.copytree(src, dst, dirs_exist_ok=True)
else:
    dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(src, dst)
"""


def write_exec(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")
    path.chmod(0o755)


def check(cond: bool, what: str) -> None:
    print(("PASS " if cond else "FAIL ") + what, flush=True)
    if not cond:
        raise SystemExit(1)


def run_job(t: Path, stage: Path, run: str, fail: str = "") -> int:
    data = t / "data"
    seed = data / run / "project"
    shutil.rmtree(data / run, ignore_errors=True)
    shutil.copytree(stage / "project", seed)  # what `run` uploads to <run>/project
    (data / run / "BFS_RUN_OWNER.json").write_text('{"by": "selftest"}\n')  # what `run` writes first
    env = dict(os.environ, BFS_JOB_DATA=str(data), BFS_JOB_APP=str(t / "app"), FAIL_STAGE=fail or "none")
    env["PATH"] = f"{t / 'bin'}:{env['PATH']}"
    return subprocess.run(["bash", str(stage / "job.sh")], env=env, capture_output=True, text=True).returncode


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("scratch")
    ap.add_argument("--image", default="latest")
    ap.add_argument("--vast", action="store_true")
    a = ap.parse_args()
    t = Path(a.scratch).resolve()
    shutil.rmtree(t, ignore_errors=True)
    for d in ("bin", "app", "inputs", "local_root"):
        (t / d).mkdir(parents=True)
    write_exec(t / "bin/bfs", STUB_BFS)
    write_exec(t / "bin/python", STUB_PY)
    write_exec(t / "bin/aws", STUB_AWS)
    (t / "inputs/scene.ome.tif").write_bytes(os.urandom(1000))
    params, flist = t / "params.csv", t / "file_list.csv"
    params.write_text(
        "parameter,value,type,description\n"
        f"project_root,{t}/my_project,str,\nraw,{t}/my_project/paths_csv/file_list.csv,str,\n"
        "seg_gpu_device,1,int,\nseg_trt_cache_dir,/somewhere/trt,str,\n",
        encoding="utf-8",
    )
    flist.write_text(f"path,selected\n{t}/inputs/scene.ome.tif,True\n", encoding="utf-8")
    run, scratch = "selftest_outputs", f"{t}/node/bfs_job"

    # 1. plan
    stage = t / "stage" / "selftest"
    plan = [PY, str(HERE / "beaker_run.py"), "plan", str(stage), "--run", run, "--params", str(params)]
    plan += ["--filelist", str(flist), "--stages", "preprocess", "--stages", "segment", "--upload", f"{t}/inputs"]
    plan += ["--job-scratch", scratch, "--image", a.image, "--dest", "local", "--dest-name", "selftest/run1"]
    p = subprocess.run(plan, capture_output=True, text=True)
    print(p.stdout + p.stderr)
    check(p.returncode == 0, "plan succeeds; beaker-py parses the spec")
    rows = dict(
        r.split(",")[:2] for r in (stage / "project/configs/processing_parameters.csv").read_text().splitlines()
    )
    check(rows["project_root"] == f"{scratch}/project", "project_root points at the node scratch")
    check(rows["seg_trt_cache_dir"] == f"{scratch}/trt_cache/seg_trt_cache_dir", "TensorRT cache on the node scratch")
    check(rows["seg_gpu_device"] == "0", "gpu device pinned to 0")
    fl = (stage / "project/paths_csv/file_list.csv").read_text()
    check(f"/data/{run}/inputs/inputs/scene.ome.tif" in fl, "input read from /data/<run>/inputs")
    st = json.loads((stage / "beaker_run.json").read_text())
    check(st["dest"] == "local" and st["dest_name"] == "selftest/run1" and st["image_id"], "state records dest, image")

    # 2. the job, succeeding
    rc = run_job(t, stage, run)
    out = t / "data" / run / "out"
    check(rc == 0, "job succeeds")
    check((out / "DONE_beaker_selftest").exists() and not (out / "FAILED_beaker_selftest").exists(), "DONE marker")
    sums = (out / "project/SHA256SUMS").read_text().splitlines()
    check(any("preprocess/image_S0_C0_T0001.tif" in s for s in sums), "SHA256SUMS lists the outputs")
    v = subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=out / "project")
    check(v.returncode == 0, "SHA256SUMS matches out/project")
    check(not Path(scratch).exists(), "node scratch deleted")

    # 2b. the job, failing in its second stage
    rc = run_job(t, stage, run, fail="segment")
    check(rc == 3, "failed job keeps bfs's exit code")
    check((out / "FAILED_beaker_selftest").exists() and not (out / "DONE_beaker_selftest").exists(), "FAILED marker")
    check((out / "project/logs/segment.log").exists(), "failed job keeps its logs")
    check(not list((out / "project").rglob("*.tif")), "failed job copies no images")
    check(not Path(scratch).exists(), "node scratch deleted after a failure")

    # 3. collect, against the fake bucket
    run_job(t, stage, run)
    env = dict(os.environ, FAKE_S3_ROOT=str(t / "data"), FAKE_S3_BUCKET=S3, BFS_REPRO_LOCAL_ROOT=str(t / "local_root"))
    env["PATH"] = f"{t / 'bin'}:{env['PATH']}"
    c = subprocess.run(
        [PY, str(HERE / "beaker_run.py"), "collect", str(stage)], env=env, capture_output=True, text=True
    )
    print(c.stdout + c.stderr)
    dest = t / "local_root/selftest/run1"
    check(c.returncode == 0, "collect succeeds")
    check((dest / "RUN_INFO.json").exists(), "RUN_INFO.json delivered")
    report = (dest / "REGEN_REPORT.md").read_text() if (dest / "REGEN_REPORT.md").exists() else ""
    check(
        "# Regen report: selftest_outputs (succeeded)" in report and "Beaker workload" in report,
        "REGEN_REPORT.md delivered",
    )
    check((stage / "REGEN_REPORT.md").exists(), "REGEN_REPORT.md also kept beside the plan")
    v = subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=dest)
    check(v.returncode == 0, "delivered folder matches its SHA256SUMS (RUN_INFO.json included)")
    check(not (t / "data" / run).exists(), "the run is deleted from the (fake) workspace storage")
    again = subprocess.run(
        [PY, str(HERE / "beaker_run.py"), "collect", str(stage)], env=env, capture_output=True, text=True
    )
    check(
        again.returncode == 0 and "already delivered and verified" in again.stdout and "s3 rm" not in again.stdout,
        "a second collect is a no-op once the delivery is verified and the run deleted",
    )

    # 4. VAST, through robocopy
    if a.vast:
        sys.path.insert(0, str(HERE))
        import repro_out

        stamp = time.strftime("%Y%m%d-%H%M%S")
        repro_out.VAST_ROOT = r"\\allen\aics\bfs\_repro_out_selftest"
        repro_out.LOCAL_ROOT = t / "local_root"
        src = repro_out.staging("vast", stamp)
        shutil.copytree(dest, src)
        target = repro_out.deliver(src, "vast", stamp, verify_hash=True)
        # rsync to the mount when BFS_REPRO_VAST_MOUNT is set, robocopy to the UNC path otherwise
        unc = rf"\\allen\aics\bfs\_repro_out_selftest\{stamp}"
        mounted = repro_out.vast_mounted(stamp)
        want = str(mounted) if mounted else unc
        check(target == want, f"delivered to {target} ({'rsync to the mount' if mounted else 'robocopy'})")
        check(src.exists(), "local copy kept after delivery")
        got = repro_out.unc_files(unc)
        check(set(got) == set(repro_out.files(dest)), "VAST copy lists the same files")
        try:
            repro_out.deliver(dest, "vast", stamp)
            check(False, "a second delivery to the same name is refused")
        except SystemExit:
            check(True, "a second delivery to the same name is refused")
        repro_out.remove_local("vast", stamp, verify_hash=True)
        check(not src.exists(), "remove-local deletes the local copy after re-checking the VAST copy")
        try:
            repro_out.remove_local("vast", stamp)
            check(False, "remove-local refuses when there is no local copy")
        except SystemExit:
            check(True, "remove-local refuses when there is no local copy")
        repro_out.ps(r"Remove-Item -LiteralPath '\\allen\aics\bfs\_repro_out_selftest' -Recurse -Force")
        check(not repro_out.unc_files(r"\\allen\aics\bfs\_repro_out_selftest"), "VAST test folder removed")
    print("ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
