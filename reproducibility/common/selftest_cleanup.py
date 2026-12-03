"""Self-test of when beaker_run.py deletes a run from the workspace storage, without a cluster or the shared storage.

    python reproducibility/common/selftest_cleanup.py <scratch dir> [--image <beaker image>]

Run from the root of a BFS checkout with a Python that has beaker-py (plan validates its spec with it). Like
selftest_outputs.py, it runs the generated job.sh with stand-in `bfs` and `python` commands against a fake /data, and
runs collect/clean against a stand-in `aws` that maps the workspace bucket onto that fake /data. It checks that the
run folder is deleted only after a delivery whose every file matched the job's SHA256SUMS, and never otherwise:
  1. run names and prefixes: the five protected folders, empty, '..', 'a/b', a hand-edited s3 field;
  2. clean before any delivery is refused;
  3. a download that does not match SHA256SUMS fails collect and keeps the storage;
  4. a failed job delivers its logs and keeps the storage; --abandon must repeat the run name;
  5. collect resumes an interrupted download into its own staging folder, verifies, then cleans;
  6. two plans of one run: the first keeps the storage, its clean is refused once the second has run, the second
     delivers both and cleans; a sibling folder with the same leading letters and the protected folders survive;
  7. the job's free-space guard and --script;
  8. the 2026-11-08 audit: a job scratch that is or holds /data; a run folder `run` did not create (another user's
     folder under the same name) is never written into or cleaned; an `aws s3 ls` error is not an empty folder; a
     SHA256SUMS or a listed file that FSx has not exported yet fails collect instead of being written from the
     partial download; a staging SHA256SUMS that no longer starts with the job's list is refused; a delivery to a
     VAST folder that already holds files is refused before "delivering" is recorded (so a resume cannot write into
     it); a crash between the copy and its check resumes, and a corrupted copy is caught; an interrupted `aws s3
     rm` is finished by the next clean. The VAST share is a local folder here (a stand-in mount point).
Nothing here touches the real workspace storage, VAST or Beaker jobs.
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
sys.path.insert(0, str(HERE))
import beaker_run  # noqa: E402
from selftest_outputs import STUB_AWS, STUB_BFS, STUB_PY, check, write_exec  # noqa: E402

PY = sys.executable
S3 = beaker_run.S3_ROOT
STUB_AWS_FLAKY = STUB_AWS.replace(
    "src, dst = local(args[2]), local(args[3])",
    "src, dst = local(args[2]), local(args[3])\n"
    "if os.environ.get('FAKE_SYNC_FAIL') and op == 'sync' and src.is_dir():\n"
    "    first = sorted(p for p in src.rglob('*') if p.is_file())[0]\n"
    "    (dst / first.relative_to(src)).parent.mkdir(parents=True, exist_ok=True)\n"
    "    shutil.copy2(first, dst / first.relative_to(src)); sys.exit(1)",
).replace(
    "op = args[1]\n",
    "op = args[1]\n"
    "if os.environ.get('FAKE_LS_ERROR') and op == 'ls':\n"
    "    print('Could not connect to the endpoint URL', file=sys.stderr); sys.exit(255)\n"
    "if os.environ.get('FAKE_RM_PARTIAL') and op == 'rm':\n"
    "    shutil.rmtree(local(args[2]) / 'out', ignore_errors=True); sys.exit(1)\n",
)


def raises(fn, *args) -> bool:
    try:
        fn(*args)
    except SystemExit:
        return True
    return False


class Env:
    def __init__(self, t: Path, image: str):
        self.t, self.image = t, image
        self.data = t / "data"
        self.env = dict(
            os.environ,
            FAKE_S3_ROOT=str(self.data),
            FAKE_S3_BUCKET=S3,
            BFS_REPRO_LOCAL_ROOT=str(t / "local_root"),
            BFS_JOB_DATA=str(self.data),
            BFS_JOB_APP=str(t / "app"),
        )
        self.env["PATH"] = f"{t / 'bin'}:{self.env['PATH']}"

    def br(self, *args, extra_env=None) -> subprocess.CompletedProcess:
        env = dict(self.env, **(extra_env or {}))
        p = subprocess.run([PY, str(HERE / "beaker_run.py"), *args], env=env, capture_output=True, text=True)
        print(p.stdout + p.stderr, end="")
        return p

    def plan(self, stage: Path, run: str, *extra: str) -> subprocess.CompletedProcess:
        t = self.t
        return self.br(
            "plan",
            str(stage),
            "--run",
            run,
            "--params",
            str(t / "params.csv"),
            "--filelist",
            str(t / "file_list.csv"),
            "--stages",
            "preprocess",
            "--upload",
            f"{t}/inputs",
            "--job-scratch",
            f"{t}/node/bfs_job",
            "--image",
            self.image,
            "--dest",
            "local",
            "--dest-name",
            f"selftest_cleanup/{stage.name}",
            *extra,
        )

    def upload(self, stage: Path, run: str) -> None:
        """What `run` puts on the storage: the inputs and the project (a later plan of a run adds its project)."""
        shutil.copytree(stage / "project", self.data / run / "project", dirs_exist_ok=True)
        shutil.copytree(self.t / "inputs", self.data / run / "inputs" / "inputs", dirs_exist_ok=True)
        (self.data / run / beaker_run.OWNER_FILE).write_text('{"by": "selftest"}\n')  # as claim_run_folder does

    def job(self, stage: Path, fail: str = "") -> subprocess.CompletedProcess:
        env = dict(self.env, FAIL_STAGE=fail or "none")
        return subprocess.run(["bash", str(stage / "job.sh")], env=env, capture_output=True, text=True)

    def state(self, stage: Path) -> dict:
        return json.loads((stage / "beaker_run.json").read_text())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("scratch")
    ap.add_argument("--image", default="latest")
    a = ap.parse_args()
    t = Path(a.scratch).resolve()
    shutil.rmtree(t, ignore_errors=True)
    for d in ("bin", "app", "inputs", "local_root", "data"):
        (t / d).mkdir(parents=True)
    write_exec(t / "bin/bfs", STUB_BFS)
    write_exec(t / "bin/python", STUB_PY)
    write_exec(t / "bin/aws", STUB_AWS_FLAKY)
    (t / "inputs/scene.ome.tif").write_bytes(os.urandom(1000))
    (t / "params.csv").write_text(
        "parameter,value,type,description\n"
        f"project_root,{t}/my_project,str,\nraw,{t}/my_project/paths_csv/file_list.csv,str,\n",
        encoding="utf-8",
    )
    (t / "file_list.csv").write_text(f"path,selected\n{t}/inputs/scene.ome.tif,True\n", encoding="utf-8")
    e = Env(t, a.image)
    for p in beaker_run.PROTECTED_RUNS:  # stand-ins for the pre-existing folders: they must survive every step
        (e.data / p).mkdir()
        (e.data / p / "keep.bin").write_bytes(b"other work")

    # 1. names and prefixes
    for bad in [*sorted(beaker_run.PROTECTED_RUNS), "TRT_CACHE", "", ".", "..", "a/b", "/abs", "x y"]:
        check(raises(beaker_run.checked_run, bad), f"run name {bad!r} refused")
    ok = {"run": "fine_run", "s3": f"{S3}/fine_run"}
    check(beaker_run.run_prefix(ok) == f"{S3}/fine_run/", "prefix is the run folder with a trailing slash")
    check(raises(beaker_run.run_prefix, {"run": "fine_run", "s3": f"{S3}/other"}), "a hand-edited s3 field refused")
    check(raises(beaker_run.run_prefix, {"run": "trt_cache", "s3": f"{S3}/trt_cache"}), "protected prefix refused")
    check(raises(beaker_run.run_prefix, {"run": "", "s3": S3}), "empty run refused")
    p = e.plan(t / "stage/protected", "tvox_pipeline")
    check(p.returncode != 0, "plan refuses a protected folder as --run")

    # 2. clean before a delivery
    run = "selftest_gate"
    s1 = t / "stage/gate_a"
    check(e.plan(s1, run).returncode == 0, "plan succeeds")
    e.upload(s1, run)
    check(e.job(s1).returncode == 0, "job succeeds")
    c = e.br("clean", str(s1))
    check(c.returncode != 0 and "no verified delivery" in c.stdout + c.stderr, "clean refused before a delivery")
    check((e.data / run / "out/DONE_beaker_gate_a").exists(), "storage kept")

    # 3. a corrupted download
    victim = next((e.data / run / "out/project/preprocess").glob("*.tif"))
    good = victim.read_bytes()
    victim.write_bytes(b"x" + good[1:])
    c = e.br("collect", str(s1))
    check(c.returncode != 0 and "do not match" in c.stdout + c.stderr, "collect fails on a SHA256SUMS mismatch")
    check((e.data / run / "inputs").exists() and (e.data / run / "out").exists(), "storage kept after the mismatch")
    check("delivery" not in e.state(s1), "no delivery recorded")
    check(e.br("clean", str(s1)).returncode != 0, "clean still refused")
    victim.write_bytes(good)

    # 4. a failed job
    run_f, sf = "selftest_failed", t / "stage/failed"
    check(e.plan(sf, run_f).returncode == 0, "plan (failing job)")
    e.upload(sf, run_f)
    check(e.job(sf, fail="preprocess").returncode == 3, "job fails")
    c = e.br("collect", str(sf))
    check(c.returncode == 1 and "is kept" in c.stdout, "collect reports the failure and keeps the storage")
    check((t / "local_root/selftest_cleanup/failed__FAILED/REGEN_REPORT.md").exists(), "failed logs delivered")
    check((e.data / run_f / "inputs").exists(), "failed run's storage kept")
    check(e.br("clean", str(sf)).returncode != 0, "clean of a failed run refused")
    check(e.br("clean", str(sf), "--abandon", "wrong_name").returncode != 0, "--abandon with another name refused")
    check(e.br("clean", str(sf), "--abandon", run_f).returncode == 0, "--abandon <run> deletes it, as asked")
    check(not (e.data / run_f).exists(), "abandoned run deleted")

    # 5. an interrupted download, resumed (s1's job output is intact again)
    c = e.br("collect", str(s1), extra_env={"FAKE_SYNC_FAIL": "1"})
    check(c.returncode != 0, "collect stops when the download breaks")
    st = e.state(s1)
    check(st["collect"]["phase"] == "download" and "delivery" not in st, "phase 'download' recorded, no delivery")
    check((e.data / run / "inputs").exists(), "storage kept after the broken download")
    c = e.br("collect", str(s1))
    st = e.state(s1)
    check(c.returncode == 0 and st["delivery"]["verified"] is True, "collect resumes into its staging and verifies")
    check(st["delivery"]["files"] == st["delivery"]["job_files"] + 2, "delivery = the job's files + 2 reports")
    check(not (e.data / run).exists() and st.get("cleaned_utc"), "run folder deleted after the verified delivery")
    v = subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=st["delivered_to"])
    check(v.returncode == 0, "delivered folder matches its SHA256SUMS")

    # 6. two plans of one run
    run_c = "selftest_chain"
    sib = e.data / (run_c + "_sibling")
    sib.mkdir()
    (sib / "keep.bin").write_bytes(b"sibling")
    sa, sb = t / "stage/chain_a", t / "stage/chain_b"
    check(e.plan(sa, run_c).returncode == 0, "plan A")
    e.upload(sa, run_c)
    check(e.job(sa).returncode == 0, "job A")
    c = e.br("collect", str(sa), "--keep-storage")
    check(c.returncode == 0 and e.state(sa)["delivery"]["verified"], "A delivered and verified")
    check((e.data / run_c / "inputs").exists(), "--keep-storage keeps the run folder for B")
    time.sleep(1.2)  # marker times have one-second resolution
    check(e.plan(sb, run_c).returncode == 0, "plan B (same run)")
    e.upload(sb, run_c)
    check(e.job(sb).returncode == 0, "job B starts from A's outputs")
    c = e.br("clean", str(sa))
    check(c.returncode != 0 and "ran after this stage" in c.stdout + c.stderr, "clean of A refused once B has run")
    c = e.br("collect", str(sb))
    st = e.state(sb)
    check(c.returncode == 0 and st["delivery"]["verified"] and st.get("cleaned_utc"), "B delivered, verified, cleaned")
    check(f"s3 rm {S3}/{run_c}/ --recursive" in c.stdout, "the rm names the run folder with a trailing slash")
    check(not (e.data / run_c).exists(), "the run folder is gone")
    check((sib / "keep.bin").exists(), "a sibling folder with the same leading letters survives")
    check(all((e.data / p / "keep.bin").exists() for p in beaker_run.PROTECTED_RUNS), "protected folders untouched")
    again = e.br("collect", str(sb))
    check(again.returncode != 0 or "already delivered" in again.stdout, "collect after the clean deletes nothing more")

    # 7. the free-space guard and --script
    run_g, sg = "selftest_guard", t / "stage/guard"
    check(e.plan(sg, run_g, "--min-data-free-gb", "1000000000").returncode == 0, "plan with an impossible guard")
    e.upload(sg, run_g)
    j = e.job(sg)
    check(j.returncode == 3 and "guard: the shared storage has" in j.stdout, "the guard stops the job (exit 3)")
    check((e.data / run_g / "out/FAILED_beaker_guard").exists(), "FAILED marker after the guard")

    # 7b. a cancelled or preempted job (2026-11-10: a cancelled job wrote DONE and was delivered as a success)
    run_k, sk = "selftest_sigterm", t / "stage/sigterm"
    check(e.plan(sk, run_k).returncode == 0, "plan of the job that gets a SIGTERM")
    e.upload(sk, run_k)
    j = subprocess.run(["bash", str(sk / "job.sh")], env=dict(e.env, FAIL_STAGE="none", FAKE_SIGTERM_JOB="1"),
                       capture_output=True, text=True)
    check(j.returncode != 0, f"a SIGTERM fails the job (exit {j.returncode})")
    check((e.data / run_k / "out/FAILED_beaker_sigterm").exists(), "a SIGTERM writes the FAILED marker")
    check(not (e.data / run_k / "out/DONE_beaker_sigterm").exists(), "a SIGTERM writes no DONE marker")
    check("_JOB_REACHED_END=1" in (sk / "job.sh").read_text().splitlines()[-1], "job.sh ends with the end flag")
    jo = beaker_run.job_outcome
    check(jo("done", {}) == "done" and jo("done", {"status": "STATUS_SUCCEEDED", "exit_code": 0}) == "done",
          "a DONE marker of a succeeded job is done")
    check(jo("done", {"status": "STATUS_CANCELED", "exit_code": 143}) == "failed",
          "a DONE marker of a cancelled job is a failure")
    check(jo("done", {"status": "STATUS_FAILED"}) == "failed" and jo("done", {"exit_code": 1}) == "failed",
          "a DONE marker of a failed job, or one with a non-zero exit code, is a failure")
    check(jo("failed", {"status": "STATUS_SUCCEEDED", "exit_code": 0}) == "failed", "a FAILED marker stays failed")
    check(not list((e.data / run_g / "out/project").rglob("*.tif")), "nothing ran")
    script = Path("reproducibility/common/_selftest_script.sh")
    script.write_text(
        'echo "$STAGES|$BATCH_ARGS|$CSV" > "$PROJ/script_ran.txt"\nbfs batch "$CSV" "$FILELIST" '
        '--stages "$STAGES" --output-dir "$PROJ"\n',
        encoding="utf-8",
    )
    try:
        ss = t / "stage/script"
        check(
            e.plan(
                ss, "selftest_script", "--script", str(script), "--batch-arg=--force", "--min-data-free-gb", "0.000001"
            ).returncode
            == 0,
            "plan with --script",
        )
    finally:
        script.unlink()
    e.upload(ss, "selftest_script")
    j = e.job(ss)
    ran = e.data / "selftest_script/out/project/script_ran.txt"
    check(j.returncode == 0 and "data free:" in j.stdout, "guard passes and logs the free space")
    check(ran.exists() and ran.read_text().startswith("preprocess|--force|"), "--script ran with STAGES and BATCH_ARGS")
    check((e.data / "selftest_script/out/project/preprocess/image_S0_C0_T0001.tif").exists(), "the script's bfs ran")
    audit(e)
    print("ALL PASS")
    return 0


def audit(e: Env) -> None:
    import argparse as _ap

    import repro_out

    t = e.t
    # 8a. the job scratch job.sh ends with `rm -rf`
    for bad in [
        "//data",
        "//data/x",
        "/data",
        "/data/x",
        "/",
        "//",
        "/tmp",
        "/./data",
        "/tmp/../data",
        "tmp/x",
        "/tmp//x",
        "/tmp/x/..",
        "",
        "/tmp/$HOME",
    ]:
        check(raises(beaker_run.checked_scratch, bad), f"job scratch {bad!r} refused")
    check(beaker_run.checked_scratch("/tmp/bfs_job/") == "/tmp/bfs_job", "the default job scratch is accepted")
    p = e.plan(t / "stage/scratch_bad", "selftest_scratch", "--job-scratch", "//data/x")
    check(p.returncode != 0 and "--job-scratch" in p.stdout + p.stderr, "plan refuses --job-scratch //data/x")

    # in-process from here, against the stand-in aws, a local staging root and a stand-in VAST mount point
    os.environ.update(e.env)
    repro_out.LOCAL_ROOT = t / "local_root"
    vm = t / "vast_mount"
    vm.mkdir()
    (vm / "BFS_paper_2026").mkdir()  # repro_out takes the share as mounted when it holds BFS_paper_2026
    repro_out.VAST_MOUNT = str(vm)
    real_ismount = os.path.ismount
    os.path.ismount = lambda x: str(x) == str(vm) or real_ismount(x)
    vast = vm / "BFS_paper_2026_not_released/reproduction_runs"

    def ns(stage: Path) -> _ap.Namespace:
        return _ap.Namespace(stage=str(stage), keep_storage=False, wait=0, abandon="")

    # 8b. a folder of the same name that this tooling did not create
    run_x, sx = "selftest_foreign", t / "stage/foreign"
    theirs = e.data / run_x / "theirs.bin"
    theirs.parent.mkdir(parents=True)
    theirs.write_bytes(b"another user's data")
    check(e.plan(sx, run_x).returncode == 0, "plan into a name that exists on the storage (plan writes nothing)")
    check(raises(beaker_run.claim_run_folder, e.state(sx), sx), "run refuses a folder it did not create")
    (e.data / run_x / "out").mkdir()
    (e.data / run_x / f"out/DONE_beaker_{sx.name}").write_text("x")
    st = e.state(sx)
    st.update(delivered_to="/x", delivery={"target": "/x", "verified": True})
    beaker_run.save(sx, st)
    c = e.br("clean", str(sx))
    check(
        c.returncode != 0 and beaker_run.OWNER_FILE in c.stdout + c.stderr,
        "clean refuses a folder without the owner file",
    )
    check(theirs.read_bytes() == b"another user's data", "the other folder is untouched")

    # 8c. run claims a new folder, and a later plan or a resumed upload joins it
    sc = t / "stage/claim"
    check(e.plan(sc, "selftest_claim").returncode == 0, "plan selftest_claim")
    beaker_run.claim_run_folder(e.state(sc), sc)
    check((e.data / "selftest_claim" / beaker_run.OWNER_FILE).exists(), "run writes the owner file into a new folder")
    beaker_run.claim_run_folder(e.state(sc), sc)  # does not raise
    check(True, "run joins a folder that holds its owner file")

    # 8d. an `aws s3 ls` error is not an empty folder
    os.environ["FAKE_LS_ERROR"] = "1"
    check(raises(beaker_run.s3_listing, f"{S3}/selftest_claim/"), "s3_listing stops on a CLI error")
    os.environ.pop("FAKE_LS_ERROR")
    st = e.state(sc)
    st.update(delivered_to="/x", delivery={"target": "/x", "verified": True})
    beaker_run.save(sc, st)
    c = e.br("clean", str(sc), extra_env={"FAKE_LS_ERROR": "1"})
    check(c.returncode != 0 and not e.state(sc).get("cleaned_utc"), "clean stops on a listing error, records nothing")
    check((e.data / "selftest_claim").exists(), "and deletes nothing")

    # 8e. FSx has not exported SHA256SUMS (or one listed file) yet
    run_l, sl = "selftest_lag", t / "stage/lag"
    check(e.plan(sl, run_l).returncode == 0, "plan selftest_lag")
    e.upload(sl, run_l)
    check(e.job(sl).returncode == 0, "job selftest_lag")
    out = e.data / run_l / "out/project"
    held = t / "held_back"
    held.mkdir()
    shutil.move(str(out / "SHA256SUMS"), held / "SHA256SUMS")
    c = e.br("collect", str(sl), extra_env={"BFS_EXPORT_WAIT_S": "2"})
    staging = t / "local_root/selftest_cleanup/lag"
    check(c.returncode != 0 and "SHA256SUMS" in c.stdout + c.stderr, "collect fails while SHA256SUMS is not on S3")
    check(not (staging / "SHA256SUMS").exists(), "no SHA256SUMS is written from the partial download")
    check("delivery" not in e.state(sl) and (e.data / run_l / "inputs").exists(), "no delivery, storage kept")
    shutil.move(str(held / "SHA256SUMS"), out / "SHA256SUMS")
    victim = next((out / "preprocess").glob("*.tif"))
    shutil.move(str(victim), held / victim.name)
    (staging / "preprocess" / victim.name).unlink()  # the earlier sync fetched it
    c = e.br("collect", str(sl), extra_env={"BFS_EXPORT_WAIT_S": "2"})
    check(
        c.returncode != 0 and "lacks 1 files" in c.stdout + c.stderr, "collect fails while a listed file is not on S3"
    )
    check("delivery" not in e.state(sl) and (e.data / run_l / "inputs").exists(), "no delivery, storage kept")
    shutil.move(str(held / victim.name), out / "preprocess" / victim.name)
    c = e.br("collect", str(sl), extra_env={"BFS_EXPORT_WAIT_S": "2"})
    check(c.returncode == 0 and e.state(sl)["delivery"]["verified"], "once exported, collect delivers and verifies")
    check(not (e.data / run_l).exists(), "and cleans")

    # 8f. a VAST folder that already holds files; a staging SHA256SUMS that was changed
    run_v, sv = "selftest_vast", t / "stage/vast"
    check(e.plan(sv, run_v, "--dest", "vast").returncode == 0, "plan selftest_vast (--dest vast)")
    e.upload(sv, run_v)
    check(e.job(sv).returncode == 0, "job selftest_vast")
    foreign = vast / "selftest_cleanup/vast/foreign.txt"
    foreign.parent.mkdir(parents=True)
    foreign.write_text("already here")
    check(raises(beaker_run.collect, ns(sv)), "collect refuses a VAST folder that already holds files")
    st = e.state(sv)
    check(st["collect"]["phase"] == "prepared" and "delivery" not in st, "'delivering' is not recorded")
    check(raises(beaker_run.collect, ns(sv)), "and refuses again on the next try (no resume into it)")
    check(foreign.read_text() == "already here" and len(list(foreign.parent.iterdir())) == 1, "VAST folder untouched")
    check((e.data / run_v / "inputs").exists(), "storage kept")
    sums = Path(st["collect"]["staging"]) / "SHA256SUMS"
    text = sums.read_text()
    sums.write_text(("0" * 64) + text[64:])
    c = None
    try:
        beaker_run.collect(ns(sv))
    except SystemExit as x:
        c = str(x)
    check(c is not None and "no longer starts with the job's own list" in c, "a changed staging SHA256SUMS is refused")
    sums.write_text(text)

    # 8g. a crash between the copy and its check, a corrupted copy, an interrupted rm
    run_w, sw = "selftest_vast2", t / "stage/vast2"
    check(e.plan(sw, run_w, "--dest", "vast").returncode == 0, "plan selftest_vast2 (--dest vast)")
    e.upload(sw, run_w)
    check(e.job(sw).returncode == 0, "job selftest_vast2")
    real_check = repro_out.check_sums

    def crash(*_a):
        raise SystemExit("simulated crash after the copy, before its check")

    repro_out.check_sums = crash
    check(raises(beaker_run.collect, ns(sw)), "collect stops between the copy and its check")
    repro_out.check_sums = real_check
    st = e.state(sw)
    check(st["collect"]["phase"] == "delivering" and "delivery" not in st, "phase 'delivering', no delivery")
    check((e.data / run_w / "inputs").exists(), "storage kept")
    tgt = vast / "selftest_cleanup/vast2"
    copied = next((tgt / "preprocess").glob("*.tif"))
    good, mtime = copied.read_bytes(), copied.stat().st_mtime
    copied.write_bytes(b"y" + good[1:])
    os.utime(copied, (mtime, mtime))  # same size and time: rsync's quick check skips it on the resume
    check(raises(beaker_run.collect, ns(sw)), "the resumed delivery's sha256 check catches a corrupted copy")
    check("delivery" not in e.state(sw) and (e.data / run_w / "inputs").exists(), "no delivery, storage kept")
    copied.write_bytes(good)
    os.environ["FAKE_RM_PARTIAL"] = "1"
    try:
        beaker_run.collect(ns(sw))
        broke = False
    except (SystemExit, subprocess.CalledProcessError):
        broke = True
    os.environ.pop("FAKE_RM_PARTIAL")
    st = e.state(sw)
    check(
        broke and st["delivery"]["verified"] and st.get("clean_started_utc") and not st.get("cleaned_utc"),
        "verified delivery recorded, then the rm broke half way",
    )
    check(not (e.data / run_w / "out").exists() and (e.data / run_w / "inputs").exists(), "half of the folder is gone")
    check(beaker_run.collect(ns(sw)) == 0 and e.state(sw).get("cleaned_utc"), "the next collect finishes the delete")
    check(not (e.data / run_w).exists(), "the run folder is gone")
    v = subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=tgt)
    check(v.returncode == 0 and e.state(sw)["delivered_to"] == str(tgt), "the VAST copy matches its SHA256SUMS")
    check(
        theirs.exists() and all((e.data / x / "keep.bin").exists() for x in beaker_run.PROTECTED_RUNS),
        "the other user's folder and the protected folders survive every step",
    )
    os.path.ismount = real_ismount


if __name__ == "__main__":
    sys.exit(main())
