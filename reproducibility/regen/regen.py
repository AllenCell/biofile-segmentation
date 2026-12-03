"""Serial queue driver for the Beaker regeneration routes in routes/*.yaml (one GPU slot: one job at a time).

    python reproducibility/regen/regen.py [--state-dir D] list
    python reproducibility/regen/regen.py [--state-dir D] plan-all [--only a,b]   # dry run; nothing remote
    python reproducibility/regen/regen.py [--state-dir D] run [--only a,b] [--max-routes N] [--retry a,b]
    python reproducibility/regen/regen.py [--state-dir D] status

Run from anywhere with a Python that has beaker-py ($BFS_REPRO_ENV_BASE/bin/python); every beaker_run.py call
runs from the root of the BFS checkout this file is in. README.md (next to this file) is the user guide.
Route files read their inputs from the VAST archive: every setting of ../common/repro_settings.env (environment,
$BFS_REPRO_SETTINGS file, default) and VAST_ARCHIVE ($BFS_REPRO_VAST_MOUNT/BFS_paper_2026) are ${NAME} variables of
every route file, and a variable that names an empty setting is an error of the route that uses it.

For each route that is ready (its `after` routes collected), `run`:
  1. plans it: `beaker_run.py plan <stage> <route's plan args> --dest vast --dest-name <date>_<route>_<release>
     --image latest` (or the route's pinned `image:`, named `image_label` in the folder name), twice: the first plan measures the uploads, the second adds the job's free-space guard
     (`--min-data-free-gb` = uploads + out_gb_est + --reserve-gb);
  2. checks the workspace storage (`aws s3 ls --recursive --summarize`): the run folders this workspace holds outside
     the five protected folders, plus the route's need and --reserve-gb, must fit in --budget-gb; a route that does
     not fit is deferred, and the queue stops when nothing fits rather than overfill the shared storage; so is a
     route whose staging copy would leave less than --local-min-free-gb on the local disk (the copies are kept);
     the first route of a run folder fails if the workspace already holds a folder of that name;
  3. waits until no workload of the workspace is active (one GPU slot), then `beaker_run.py go` (upload, submit,
     poll, collect). collect delivers to VAST, re-reads every delivered file's sha256 against the job's SHA256SUMS,
     and only then deletes the route's own run folder; a route whose run folder a later `same_run_as` route still
     needs gets --keep-storage. If delivery or verification fails, the storage is kept and the route is failed;
     routes that do not depend on it go on. A collected route's local copy is deleted (`repro_out.py remove-local
     --verify-hash`, after re-hashing the VAST copy) once its posts have run and every route reading it with
     {local:<route>} is collected; --keep-local keeps them all (approved by the author on 2026-11-09);
  4. runs the route's `post` commands (CPU only, CUDA_VISIBLE_DEVICES empty) and rewrites REGEN_QUEUE.md, locally
     and on VAST at reproduction_runs\\<queue date>_regen_queue\\.
State is in <state dir>/regen_state.json, written atomically after every step; `run` resumes from it after a crash
(a route that was in flight is resumed with `go`, which polls its recorded workload or re-runs its upload).
The routes folder is re-read on every loop, so routes can be added while the queue runs.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import fcntl
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
COMMON = REPO / "reproducibility" / "common"
sys.path.insert(0, str(COMMON))
import beaker_run  # noqa: E402
import raw_urls  # noqa: E402
import repro_out  # noqa: E402
import repro_settings  # noqa: E402

BEAKER_RUN = COMMON / "beaker_run.py"
STATE_FOLDER = "regen_state"  # the default state dir is $BFS_REPRO_LOCAL_ROOT/regen_state
NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
DRIVER_FLAGS = ("--dest", "--dest-name", "--image", "--min-data-free-gb")  # set by the driver, never by a route
DONE = "collected"
# One slot of ai1/octo-hub-aws-l40s is 1 GPU + 12 CPUs + 93.2 GiB (node slot_details: 48 CPUs, 400 GB, 4 GPUs). A
# route with `slots: 1` plans at --cpus 12 --memory 90GiB and fits one slot; any other route keeps beaker_run.py's
# 16 CPUs / 128 GiB, which takes two. The workspace's unallocated slot limit is 2 (run --slots).
SLOT_CPUS, SLOT_MEMORY = "12", "90GiB"


def utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def say(*parts) -> None:
    print(f"[{time.strftime('%H:%M:%S')}]", *parts, flush=True)


# ---------------------------------------------------------------------------------------------------- routes


def builtin_vars() -> dict[str, str]:
    """The variables every route file has: each setting of repro_settings.env, VAST_ARCHIVE and VAST_NOT_RELEASED."""
    out = {k: v for k, (v, _src) in repro_settings.settings().items()}
    mount = out["BFS_REPRO_VAST_MOUNT"].rstrip("/")
    out["VAST_ARCHIVE"] = f"{mount}/{repro_settings.ARCHIVE_NAME}" if mount else ""
    out["VAST_NOT_RELEASED"] = f"{mount}/{repro_settings.NOT_RELEASED_NAME}" if mount else ""
    return out


def expand(text: str, variables: dict[str, str], where: str, strict: bool = True) -> str:
    """${NAME} from the route file's vars (or --var), else a setting (or VAST_ARCHIVE), else the environment; an
    unknown name, or a setting with no value (or still a placeholder), is an error. A var's value may name other
    vars and settings; strict=False (for the vars themselves) leaves a name it cannot fill yet, so only a route that
    uses it fails. ${RAW:<source_id>} is that raw source's current public URL (public_data_manifest.csv)."""
    builtin = builtin_vars()

    def raw(m: re.Match) -> str:
        try:
            return raw_urls.url_for(m.group(1))
        except KeyError as e:
            if strict:
                raise ValueError(f"{where}: {e.args[0]}") from None
            return m.group(0)

    text = re.sub(r"\$\{RAW:([^}]+)\}", raw, text)

    def one(m: re.Match) -> str:
        key = m.group(1)
        if key in variables:
            return variables[key]
        if key in builtin:
            if builtin[key] and not repro_settings.PLACEHOLDER.match(builtin[key]):
                return builtin[key]
            if strict:
                raise ValueError(f"{where}: ${{{key}}} is not set (see reproducibility/common/repro_settings.env)")
            return m.group(0)
        if key in os.environ:
            return os.environ[key]
        if strict:
            raise ValueError(f"{where}: unknown variable ${{{key}}}")
        return m.group(0)

    for _ in range(10):  # vars that name vars
        new = re.sub(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}", one, text)
        if new == text:
            return new
        text = new
    raise ValueError(f"{where}: variables name each other in a cycle")


def arg_value(plan: list[str], flag: str) -> str | None:
    for i, x in enumerate(plan):
        if x == flag and i + 1 < len(plan):
            return plan[i + 1]
        if x.startswith(flag + "="):
            return x.split("=", 1)[1]
    return None


def load_routes(routes_dir: Path, cli_vars: dict[str, str]) -> tuple[list[dict], list[str]]:
    """Every route of every routes/*.yaml (validation.yaml first, then the others by file name; file order inside a
    file), checked. Returns (routes, errors); a route with an error is left out, so one bad file does not stop the
    others. validation.yaml leads so that a group file added later never moves the validation routes, or the routes
    its `after` lists pull forward, ahead of them."""
    routes, errors, seen = [], [], {}
    for f in sorted(routes_dir.glob("*.yaml"), key=lambda f: (f.name != "validation.yaml", f.name)):
        try:
            doc = yaml.safe_load(f.read_text(encoding="utf-8")) or {}
        except (OSError, yaml.YAMLError) as e:
            errors.append(f"{f.name}: not YAML ({e})")
            continue
        variables: dict[str, str] = {}
        try:  # a var may name an earlier var or a setting (${VAST_ARCHIVE}/...); --var values are taken as given
            for k, v in (doc.get("vars") or {}).items():
                variables[k] = cli_vars[k] if k in cli_vars else expand(str(v), variables, f.name, strict=False)
        except ValueError as e:
            errors.append(str(e))
            continue
        variables.update(cli_vars)
        for i, r in enumerate(doc.get("routes") or []):
            where = f"{f.name} route {i + 1}"
            try:
                name = str(r["name"])
                if not NAME.match(name):
                    raise ValueError(f"name {name!r} must be letters, digits, . _ - (it names folders)")
                if name in seen:
                    raise ValueError(f"name {name!r} also in {seen[name]}")
                plan = [expand(str(x), variables, where) for x in r["plan"]]
                bad = [x for x in plan if x.split("=", 1)[0] in DRIVER_FLAGS]
                if bad:
                    raise ValueError(f"plan must not set {bad}: the driver sets {DRIVER_FLAGS}")
                run = arg_value(plan, "--run")
                if not run:
                    raise ValueError("plan has no --run")
                slots = int(r.get("slots") or 2)
                if slots not in (1, 2):
                    raise ValueError(f"slots {slots}: 1 (12 CPUs / 90 GiB) or 2 (beaker_run.py's 16 CPUs / 128 GiB)")
                if slots == 1 and not {"--cpus", "--memory"} & set(plan):
                    plan += ["--cpus", SLOT_CPUS, "--memory", SLOT_MEMORY]
                # `image:` pins a Beaker image instead of the latest release's (the queue's default), with
                # `image_label` naming it in the VAST folder where the release tag would be
                image = str(r.get("image") or "")
                image_label = str(r.get("image_label") or "")
                if bool(image) != bool(image_label):
                    raise ValueError("image and image_label go together (a Beaker image name, and a label for it)")
                if image_label and not NAME.match(image_label):
                    raise ValueError(f"image_label {image_label!r} must be letters, digits, . _ - (it names folders)")
                seen[name] = f.name
                routes.append(
                    {
                        "name": name,
                        "group": str(doc.get("group", f.stem)),
                        "file": f.name,
                        "figures": [str(x) for x in r.get("figures") or []],
                        "after": [str(x) for x in r.get("after") or []],
                        "same_run_as": str(r["same_run_as"]) if r.get("same_run_as") else "",
                        "plan": plan,
                        "run": run,
                        "upload": str(r.get("upload", "")),
                        "gpu_hours_est": float(r.get("gpu_hours_est") or 0),
                        "out_gb_est": float(r.get("out_gb_est") or 0),
                        # a post may name a setting this machine has not set yet: checked when the post runs
                        "post": [expand(str(x), variables, where, strict=False) for x in r.get("post") or []],
                        # routes whose kept local copy this route's posts read some other way than {local:<route>}
                        # (fig2_4's post.py finds them in regen_state.json); they are kept until this route is done
                        "reads_local": [str(x) for x in r.get("reads_local") or []],
                        "slots": slots,
                        "image": image,
                        "image_label": image_label,
                    }
                )
            except (KeyError, TypeError, ValueError) as e:
                errors.append(f"{where}: {e}")
    names = {r["name"]: r for r in routes}
    good = []
    for r in routes:
        problems = [f"after {d!r}: no such route" for d in r["after"] if d not in names]
        problems += [f"reads_local {d!r}: no such route" for d in r["reads_local"] if d not in names]
        if r["same_run_as"]:
            first = names.get(r["same_run_as"])
            if first is None:
                problems.append(f"same_run_as {r['same_run_as']!r}: no such route")
            elif first["run"] != r["run"]:
                problems.append(f"same_run_as {first['name']} plans --run {first['run']}, this route {r['run']}")
        group = [o["name"] for o in routes if o["run"] == r["run"]]
        if r["name"] != group[0] and r["same_run_as"] not in group:
            problems.append(f"--run {r['run']} is also planned by {group[0]}: give this route same_run_as")
        if r["name"] == group[0] and r["same_run_as"]:
            problems.append("the first route of a run folder cannot have same_run_as")
        if problems:
            errors.append(f"{r['file']} {r['name']}: " + "; ".join(problems))
        else:
            good.append(r)
    return good, errors


def chain_of(route: dict, routes: list[dict]) -> list[dict]:
    """The routes that share this route's run folder (same --run), in queue order."""
    return [o for o in routes if o["run"] == route["run"]]


def keeps_storage(route: dict, routes: list[dict]) -> bool:
    """Whether collect must keep the run folder: a later route of the same run starts from its outputs."""
    return route["name"] != chain_of(route, routes)[-1]["name"]


def topo(routes: list[dict]) -> list[dict]:
    """Queue order with every route after its `after` routes (file order otherwise)."""
    names = {r["name"]: r for r in routes}
    out, done = [], set()

    def visit(r: dict, path: tuple) -> None:
        if r["name"] in done:
            return
        if r["name"] in path:
            raise SystemExit(f"dependency cycle: {' -> '.join(path + (r['name'],))}")
        for d in r["after"] + ([r["same_run_as"]] if r["same_run_as"] else []):
            visit(names[d], path + (r["name"],))
        done.add(r["name"])
        out.append(r)

    for r in routes:
        visit(r, ())
    return out


# ---------------------------------------------------------------------------------------------------- state


class State:
    def __init__(self, state_dir: Path):
        self.dir = state_dir
        self.path = state_dir / "regen_state.json"
        if self.path.exists():
            self.data = json.loads(self.path.read_text(encoding="utf-8"))
        else:
            self.data = {"created_utc": utc(), "queue_date": time.strftime("%Y-%m-%d"), "routes": {}, "events": []}

    def route(self, name: str) -> dict:
        return self.data["routes"].setdefault(name, {"status": "pending", "attempt": 1})

    lock = threading.RLock()  # with --slots > 1, routes run in worker threads that share this state

    def event(self, name: str, text: str) -> None:
        with self.lock:
            self.data["events"].append(f"{utc()} {name}: {text}")
        say(f"{name}: {text}")

    def save(self) -> None:
        with self.lock:
            self.dir.mkdir(parents=True, exist_ok=True)
            for i in range(20):  # another thread may add a key to a route's dict while it is serialised
                try:
                    text = json.dumps(self.data, indent=1) + "\n"
                    break
                except RuntimeError:
                    if i == 19:
                        raise
                    time.sleep(0.05)
            tmp = self.path.with_suffix(".json.tmp")
            tmp.write_text(text, encoding="utf-8")
            os.replace(tmp, self.path)


# ---------------------------------------------------------------------------------------------------- planning


def stage_dir(root: Path, name: str, attempt: int) -> Path:
    """One stage folder per route and attempt; the job's DONE/FAILED marker is named after its last component."""
    return root / (name if attempt == 1 else f"{name}__a{attempt}")


def resolve_stage_refs(plan: list[str], stages: dict[str, Path]) -> list[str]:
    """{stage:<route>} is that route's stage folder ({local:<route>} is resolve_local_refs')."""

    def one(m: re.Match) -> str:
        if m.group(1) not in stages:
            raise SystemExit(f"{{stage:{m.group(1)}}}: that route has no stage folder yet")
        return str(stages[m.group(1)])

    return [re.sub(r"\{stage:([A-Za-z0-9._-]+)\}", one, x) for x in plan]


def resolve_local_refs(items: list[str], local_copies: dict[str, str]) -> list[str]:
    """{local:<route>}: that route's kept local copy of its delivered outputs (its outputs as inputs of a later route,
    or a post command that compares several routes). Refuses a route that has none yet."""

    def one(m: re.Match) -> str:
        if not local_copies.get(m.group(1)):
            raise SystemExit(f"{{local:{m.group(1)}}}: that route has no delivered local copy yet")
        return local_copies[m.group(1)]

    return [re.sub(r"\{local:([A-Za-z0-9._-]+)\}", one, x) for x in items]


def local_copies(state: State) -> dict[str, str]:
    return {
        n: s["local_copy"]
        for n, s in state.data["routes"].items()
        if s.get("local_copy") and not s.get("local_removed_utc")
    }


def readers_of(name: str, routes: list[dict]) -> list[str]:
    """The routes that read <name>'s local copy: with {local:<name>} in a plan or post command, or by `reads_local`."""
    ref = "{local:" + name + "}"
    return [
        r["name"] for r in routes if name in r.get("reads_local", []) or any(ref in x for x in [*r["plan"], *r["post"]])
    ]


def remove_local_copy(dest_name: str, log) -> int:
    """repro_out.py remove-local --verify-hash: re-reads every VAST file's sha256 against the local copy's SHA256SUMS
    and deletes the local copy only if all match."""
    if not (repro_out.local_root() / "_staging" / dest_name).is_dir():
        log.write(f"no local copy of {dest_name} (already removed)\n")
        return 0
    cmd = [sys.executable, str(COMMON / "repro_out.py"), "remove-local", "--dest", "vast", "--name", dest_name]
    return tee(cmd + ["--verify-hash"], log)


def release_local_copies(a, routes: list[dict], state: State, exclude: set | None = None) -> None:
    """Delete each collected route's local copy (approved by the author on 2026-11-09) once its own post commands
    have run and every route that reads it with {local:<route>} is collected too. The VAST copy is re-hashed against
    it first (remove_local_copy); on any mismatch or error the copy is kept and never retried. --keep-local turns
    this off."""
    if getattr(a, "keep_local", False):
        return
    log_path = a.state_dir / "logs" / "remove_local.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    for name, rs in list(state.data["routes"].items()):
        if name in (exclude or ()):  # in flight: its posts may still be reading its copy
            continue
        if rs.get("status") != DONE or not rs.get("local_copy") or "post" not in rs:
            continue  # not delivered, nothing kept, or its posts have not run yet
        if rs.get("local_removed_utc") or rs.get("local_remove_error"):
            continue
        # a reader in flight is still waiting even once collected: its posts (which may read this copy) run after
        # its status turns DONE, in its worker thread (with --slots 2 this removed a copy under a running post)
        waiting = [r for r in readers_of(name, routes) if r in (exclude or ()) or state.route(r)["status"] != DONE]
        if waiting:
            continue
        dest_name = Path(rs["local_copy"]).name  # the staging folder is named after the VAST run folder
        if rs.get("dest_name", dest_name) != dest_name:
            rs["local_remove_error"] = f"local copy {rs['local_copy']} is not named {rs['dest_name']}; kept"
            state.event(name, rs["local_remove_error"])
            continue
        with open(log_path, "a", encoding="utf-8") as log:
            rc = remove_local_copy(dest_name, log)
        if rc == 0:
            rs["local_removed_utc"] = utc()
            state.event(name, f"local copy {rs['local_copy']} removed after the VAST copy re-checked by sha256")
        else:
            rs["local_remove_error"] = f"remove-local exited {rc}; local copy kept"
            state.event(name, rs["local_remove_error"])
        state.save()


def latest_release() -> str:
    return beaker_run.release()["tag"]


def route_release(route: dict) -> tuple[str, str]:
    """(the name for the route's VAST folder, the release beaker_run.json must record): the latest release for both,
    or the route's image_label and beaker_run.py's "pinned" for a route with `image:`."""
    if route.get("image"):
        return route["image_label"], "pinned"
    rel = latest_release()
    return rel, rel


def beaker_plan(stage: Path, args: list[str], dest_name: str, guard_gb: float, log, image: str = "latest") -> int:
    cmd = [sys.executable, str(BEAKER_RUN), "plan", str(stage), *args]
    cmd += ["--dest", "vast", "--dest-name", dest_name, "--image", image or "latest"]
    if guard_gb:
        cmd += ["--min-data-free-gb", f"{guard_gb:.0f}"]
    return tee(cmd, log)


def tee(cmd: list[str], log, env: dict | None = None, shell: bool = False) -> int:
    """Run a command from the checkout root, copying its output to the console and to the open log file."""
    shown = cmd if shell else shlex.join(cmd)
    print("+", shown, flush=True)
    log.write(f"+ {shown}\n")
    p = subprocess.Popen(
        cmd,
        cwd=REPO,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
        shell=shell,
        executable="/bin/bash" if shell else None,
    )
    for line in p.stdout:
        sys.stdout.write(line)
        log.write(line)
        log.flush()
    return p.wait()


def check_plan(stage: Path, allow_local: bool) -> list[str]:
    """What the guide's dry run checked, plus missing inputs: no rewritten CSV value may name a workstation path
    (the file list may, for --allow-local runs), and every upload must exist here."""
    job = beaker_run.JOB_SCRATCH + "/"
    bad = []
    with open(stage / "project/configs/processing_parameters.csv", newline="", encoding="utf-8") as f:
        for r in csv.reader(f):
            if len(r) > 1 and repro_settings.names_unreachable_path(r[1]) and not r[1].startswith(job):
                bad.append(f"params {r[0]}={r[1]}")
    with open(stage / "project/paths_csv/file_list.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))[1:]
    if not allow_local:
        bad += [
            f"file list {c}"
            for row in rows
            for c in row
            if repro_settings.names_unreachable_path(c) and not c.startswith(job)
        ]
    st = beaker_run.load(stage)
    bad += [f"upload not found here: {u['local']}" for u in st["uploads"] if not u.get("exists")]
    return bad


def plan_route(
    route: dict, stage: Path, stages: dict[str, Path], dest_name: str, reserve_gb: float, log, copies=None
) -> dict:
    """Plan twice (the second plan carries the job's free-space guard) and return the need in bytes."""
    args = resolve_local_refs(resolve_stage_refs(route["plan"], stages), copies or {})
    image = route.get("image") or "latest"
    if beaker_plan(stage, args, dest_name, 0, log, image):
        raise SystemExit(f"{route['name']}: plan failed")
    st = beaker_run.load(stage)
    up = int(st.get("upload_bytes", 0))
    out = int(route["out_gb_est"] * 1e9) if route["out_gb_est"] else up  # unknown: as much as the inputs
    # The job's guard must cover the uploads as well as the outputs. /data is FSx for Lustre over S3: an uploaded
    # file is only a stub on FSx (it takes no FSx space, so `df /data` at the job's start does not count it) until
    # the job first reads it, when FSx restores the whole file. A guard of outputs + reserve only let fig3_F3L_pre
    # (261 GB in, 125 GB out) start with 274 GB free on 2026-11-10; every restore of its 256 GB ND2 then failed
    # after about 15 min ([Errno 61] No data available) and no scene was preprocessed.
    guard_gb = (up + out) / 1e9 + reserve_gb
    if beaker_plan(stage, args, dest_name, guard_gb, log, image):
        raise SystemExit(f"{route['name']}: plan with the free-space guard failed")
    bad = check_plan(stage, "--allow-local" in args)
    st = beaker_run.load(stage)
    if st.get("dest_name") != dest_name or st.get("dest") != "vast":
        bad.append(f"beaker_run.json delivers to {st.get('dest')}:{st.get('dest_name')}, not vast:{dest_name}")
    return {"upload_bytes": up, "out_bytes": out, "guard_gb": round(guard_gb), "check": bad, "release": st["release"]}


# ---------------------------------------------------------------------------------------------------- storage


def workspace_usage() -> dict:
    """Bytes on the workspace storage by top-level folder (`aws s3 ls --recursive --summarize`)."""
    r = subprocess.run(
        beaker_run.AWS + ["s3", "ls", "--recursive", "--summarize", beaker_run.S3_ROOT + "/"],
        capture_output=True,
        text=True,
    )
    if r.returncode:
        raise SystemExit(f"aws s3 ls --summarize failed: {r.stderr.strip()[:300]}")
    root = beaker_run.S3_ROOT.split("/", 3)[3] + "/"  # the key prefix: workspaces/<workspace>/
    by_top: dict[str, int] = {}
    total = 0
    for line in r.stdout.splitlines():
        parts = line.split(None, 3)
        if len(parts) == 4 and parts[2].isdigit() and parts[3].startswith(root):
            top = parts[3][len(root) :].split("/", 1)[0]
            by_top[top] = by_top.get(top, 0) + int(parts[2])
        m = re.match(r"\s*Total Size:\s*(\d+)", line)
        if m:
            total = int(m.group(1))
    held = {k: v for k, v in by_top.items() if k not in beaker_run.PROTECTED_RUNS and k}
    return {"total": total, "held": held, "held_bytes": sum(held.values()), "utc": utc()}


def local_free_bytes() -> int:
    """Free bytes on the disk that holds the staging copies collect downloads through (repro_out.local_root()); the
    copies are kept until the author runs repro_out.py remove-local, so they add up over the queue."""
    p = repro_out.local_root()
    while not p.exists():
        p = p.parent
    return shutil.disk_usage(p).free


def last_data_free(stage: Path) -> int | None:
    """The `data free:` reading the job's guard logged at its start, from <stage>/beaker.log."""
    log = stage / "beaker.log"
    if not log.exists():
        return None
    m = re.findall(r"data free: (\d+) bytes", log.read_text(encoding="utf-8", errors="replace"))
    return int(m[-1]) if m else None


# ---------------------------------------------------------------------------------------------------- Beaker


@contextlib.contextmanager
def beaker():
    from beaker import Beaker

    with Beaker.from_env(default_workspace=beaker_run.WORKSPACE, default_org="ai1") as b:
        yield b


def active_workloads() -> list[str]:
    """The workspace's workloads that are not finalized (anyone's): the one GPU slot is busy while any exists."""
    with beaker() as b:
        ws = b.workspace.get(beaker_run.WORKSPACE)
        org = b.organization.get("ai1")
        return [
            f"{w.experiment.id} {getattr(w.experiment, 'description', '')}"
            for w in b.workload.list(workspace=ws, org=org, finalized=False)
        ]


def wait_for_slot(poll: int, slots: int = 2, used=None, need: int = 2) -> None:
    """Return once `used(active workloads)` + `need` slots fit in `slots`. `used` counts the slots the workspace's
    active workloads hold plus those of this driver's routes that are uploading and will submit; by default every
    active workload counts as two (beaker_run.py's default job size)."""
    used = used or (lambda active: 2 * len(active))
    need = min(need, slots)
    errors = 0
    while True:
        try:
            busy = active_workloads()
            errors = 0
        except Exception as e:  # noqa: BLE001  a Beaker API hiccup: the slot is not known to be free; ask again
            errors += 1
            if errors > 20:
                raise SystemExit(f"cannot list the workspace's workloads ({e}); stopping before any submission") from e
            say(f"could not list workloads ({errors}/20): {e}; waiting {poll} s")
            time.sleep(poll)
            continue
        held = used(busy)
        if held + need <= slots:
            return
        say(
            f"GPU slots busy: {held} of {slots} held ({len(busy)} active workload(s)"
            f"{f', e.g. {busy[0]}' if busy else ''}), this route needs {need}; waiting {poll} s"
        )
        time.sleep(poll)


# ---------------------------------------------------------------------------------------------------- the report


def queue_md(state: State, routes: list[dict]) -> str:
    q = state.data
    lines = [
        f"# Regen queue {q['queue_date']}",
        "",
        f"- **State:** `{state.path}` (updated {utc()})",
        f"- **Driver:** `reproducibility/regen/regen.py` at `{git_head()}`; routes from "
        f"`reproducibility/regen/routes/*.yaml`",
        f"- **Beaker workspace:** {beaker_run.WORKSPACE_URL}",
        "- **Storage rule:** a route's own workspace run folder is deleted only after its outputs are delivered to "
        "VAST and every file's sha256 matches the job's SHA256SUMS; the local copies are kept",
    ]
    usage = q.get("storage")
    if usage:
        lines.append(
            f"- **Workspace storage at {usage['utc']}:** {usage['total'] / 1e9:.1f} GB in all, "
            f"{usage['held_bytes'] / 1e9:.1f} GB in run folders outside the protected ones"
        )
    lines += [
        "",
        "| Route | Figures | Status | Beaker workload | Run folder (VAST) | Report | GPU h (est) | /data free at job start "
        "| Updated |",
        "|---|---|---|---|---|---|---:|---:|---|",
    ]
    by = {r["name"]: r for r in routes}
    for name in [r["name"] for r in routes] + sorted(set(q["routes"]) - set(by)):
        s = q["routes"].get(name, {"status": "pending"})
        r = by.get(name, {"figures": [], "gpu_hours_est": 0})
        wl = f"[{s['workload']}]({s['workload_url']})" if s.get("workload_url") else s.get("workload", "")
        folder = s.get("delivered_to") or s.get("failed_report") or ""
        report = f"`{folder}\\REGEN_REPORT.md`" if folder else ""
        status = s["status"] + (f" ({s['note']})" if s.get("note") else "")
        free = f"{s['data_free_at_start'] / 1e9:.0f} GB" if s.get("data_free_at_start") else ""
        if s.get("error"):
            status += f": {s['error']}"
        lines.append(
            f"| {name} | {', '.join(r['figures'])} | {status} | {wl} | {f'`{folder}`' if folder else ''} | {report} | "
            f"{r['gpu_hours_est']:g} | {free} | {s.get('updated_utc', '')} |"
        )
    lines += ["", "## Events", "", *[f"- {e}" for e in q["events"][-200:]], ""]
    return "\n".join(lines)


def git_head() -> str:
    r = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short=9", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip() or "unknown"


def publish_queue(state: State, routes: list[dict]) -> None:
    """REGEN_QUEUE.md and a copy of the state, beside the state and on VAST (copied over the previous version; only
    these two files are ever written there)."""
    folder = state.dir / "queue_md"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "REGEN_QUEUE.md").write_text(queue_md(state, routes), encoding="utf-8")
    shutil.copy2(state.path, folder / "regen_state.json")
    name = f"{state.data['queue_date']}_regen_queue"
    try:
        mounted = repro_out.vast_mounted(name)
        if mounted:
            mounted.mkdir(parents=True, exist_ok=True)
            for f in ("REGEN_QUEUE.md", "regen_state.json"):
                shutil.copy2(folder / f, mounted / f)
            return
        rc = subprocess.run(
            ["robocopy.exe", repro_out.winpath(folder), repro_out.vast_unc(name), "REGEN_QUEUE.md", "regen_state.json"]
            + ["/R:2", "/W:5", "/IS", "/IT", "/NP", "/NFL", "/NDL", "/NJH", "/NJS"],
            capture_output=True,
            text=True,
        ).returncode
        if rc >= 8:
            say(f"warning: robocopy of REGEN_QUEUE.md to VAST exited {rc}; the local copy is {folder}")
    except (OSError, subprocess.SubprocessError, SystemExit) as e:  # the report must never stop the queue
        say(f"warning: could not publish REGEN_QUEUE.md to VAST ({e}); the local copy is {folder}")


# ---------------------------------------------------------------------------------------------------- commands


def cmd_list(a, routes: list[dict], errors: list[str]) -> int:
    state = State(a.state_dir)
    for r in topo(routes):
        s = state.data["routes"].get(r["name"], {"status": "pending"})
        dep = ", ".join(r["after"]) or "-"
        same = f" same run as {r['same_run_as']}" if r["same_run_as"] else ""
        print(f"{r['name']:28} {s['status']:10} {r['gpu_hours_est']:5.1f} GPU h  after: {dep}{same}")
        print(f"{'':28} run {r['run']}; {', '.join(r['figures'])}; upload: {r['upload'][:110]}")
    print(f"{len(routes)} routes, {sum(r['gpu_hours_est'] for r in routes):.1f} GPU hours estimated")
    for e in errors:
        print("ERROR", e)
    return 1 if errors else 0


def cmd_plan_all(a, routes: list[dict], errors: list[str]) -> int:
    """Dry run: plan every route (nothing is uploaded or submitted) into a new folder under <state>/plan_all/."""
    only = set(filter(None, a.only.split(",")))
    unknown = sorted(only - {r["name"] for r in routes})
    if unknown:
        raise SystemExit(f"plan-all --only: no such route {unknown}")
    copies = local_copies(State(a.state_dir))  # read only: {local:<route>} of routes the queue delivered
    root = a.state_dir / "plan_all" / time.strftime("%Y%m%d-%H%M%S")
    root.mkdir(parents=True)
    release = latest_release()
    date = time.strftime("%Y-%m-%d")
    print(f"plan-all: {len(routes)} routes, release {release}, stages in {root}")
    stages, results = {}, []
    with open(root / "plan_all.log", "w", encoding="utf-8") as log:
        for r in topo(routes):
            if only and r["name"] not in only:
                continue
            print(f"=== {r['name']}", flush=True)
            stage = stage_dir(root, r["name"], 1)
            stages[r["name"]] = stage
            try:
                label, want = (r["image_label"], "pinned") if r["image"] else (release, release)
                p = plan_route(r, stage, stages, f"{date}_{r['name']}_{label}", a.reserve_gb, log, copies)
                bad = p["check"] + ([] if p["release"] == want else [f"planned on {p['release']}, not {want}"])
                keep = keeps_storage(r, topo(routes))
                line = (
                    f"CHECK {r['name']}: "
                    + ("OK" if not bad else f"{len(bad)} problems: {bad[:3]}")
                    + f"; uploads {p['upload_bytes'] / 1e9:.2f} GB, out est {p['out_bytes'] / 1e9:.0f} GB, "
                    f"job guard {p['guard_gb']} GB free; collect {'--keep-storage (same run continues)' if keep else 'cleans the run folder'}"
                )
            except SystemExit as e:
                bad, line = [str(e)], f"CHECK {r['name']}: FAILED: {e}"
            print(line, flush=True)
            results.append((r["name"], not bad))
    ok = sum(1 for _, good in results if good)
    print(f"plan-all: {ok}/{len(results)} routes pass" + (f"; route file errors: {errors}" if errors else ""))
    return 0 if ok == len(results) and not errors else 1


def cmd_status(a, routes: list[dict], errors: list[str]) -> int:
    state = State(a.state_dir)
    print(queue_md(state, routes))
    for e in errors:
        print("ERROR", e)
    return 0


def ready(route: dict, state: State) -> tuple[bool, str]:
    for d in route["after"] + ([route["same_run_as"]] if route["same_run_as"] else []):
        s = state.data["routes"].get(d, {}).get("status")
        if s != DONE:
            return False, f"waits for {d} ({s or 'pending'})"
    return True, ""


def possible_unrecorded(run: str) -> list[str]:
    """Active workloads of this run's name: a submission whose id beaker_run.py did not get to save."""
    marker = f"BFS reproducibility: {run} on "
    return [w for w in active_workloads() if marker in w]


def submitted(stage: Path) -> bool:
    return (stage / "beaker_run.json").exists() and bool(beaker_run.load(stage).get("workload"))


def run_route(a, route: dict, routes: list[dict], state: State, busy: dict | None = None, launch=None) -> bool:
    """Take one route as far as it goes now. Returns whether it started a new job (a resumed one does not count
    towards --max-routes).

    `busy` holds the other routes in flight (name -> route): their storage need and staging copies are reserved in
    the checks below, and the slot check counts those that have not submitted yet. With `launch`, the part from
    `go` on (upload, submit, poll, collect, posts) is handed to it (a worker thread) and run_route returns at once."""
    busy = busy or {}
    rs = state.route(route["name"])
    fresh = rs["status"] != "running"
    root = a.state_dir / "stages"
    root.mkdir(parents=True, exist_ok=True)
    stages = {n: Path(s["stage"]) for n, s in state.data["routes"].items() if s.get("stage")}
    stage = stage_dir(root, route["name"], rs["attempt"])
    log_path = a.state_dir / "logs" / f"{stage.name}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    keep = keeps_storage(route, routes)
    with open(log_path, "a", encoding="utf-8") as log:
        submitted = (stage / "beaker_run.json").exists() and beaker_run.load(stage).get("workload")
        if rs["status"] == "running" and not submitted:
            # in flight when the driver stopped, with no workload recorded: refuse if one may have been submitted
            dup = possible_unrecorded(route["run"])
            if dup:
                rs.update(status="failed", error=f"possible unrecorded submission {dup}; check it by hand")
                state.event(route["name"], rs["error"])
                return False
            wait_for_slot(a.slot_poll, *slot_args(a, busy, state, route))  # go will submit, as for a fresh route
        if rs["status"] == "pending":
            rs["release"], want = route_release(route)
            dest_name = f"{state.data['queue_date']}_{route['name']}_{rs['release']}"
            if rs["attempt"] > 1:
                dest_name += f"_a{rs['attempt']}"
            rs.update(stage=str(stage), dest_name=dest_name, status="planning", updated_utc=utc())
            state.save()
            stages[route["name"]] = stage
            p = plan_route(route, stage, stages, dest_name, a.reserve_gb, log, local_copies(state))
            if p["check"]:
                rs.update(status="failed", error=f"plan check: {p['check'][:3]}")
                state.event(route["name"], rs["error"])
                return False
            if p["release"] != want:
                rs.update(status="pending", note=f"release moved to {p['release']} while planning; re-planning")
                return False
            # what this route adds to the storage: its uploads (none for a later plan of the same run) + outputs
            rs.update(
                need_bytes=p["upload_bytes"] + p["out_bytes"],
                out_bytes=p["out_bytes"],
                guard_gb=p["guard_gb"],
                status="planned",
            )
            state.event(route["name"], f"planned: need {rs['need_bytes'] / 1e9:.0f} GB, job guard {p['guard_gb']} GB")
        if rs["status"] in ("planned", "deferred"):  # a deferred route keeps its plan; only the storage is re-checked
            usage = workspace_usage()
            state.data["storage"] = usage
            # a route in flight holds at least its whole need (uploads + outputs) until it is collected
            flying = {}
            for o in busy.values():
                flying[o["run"]] = max(flying.get(o["run"], 0), state.route(o["name"]).get("need_bytes", 0))
            held_other = sum(v for k, v in usage["held"].items() if k != route["run"] and k not in flying)
            held_other += sum(max(usage["held"].get(k, 0), v) for k, v in flying.items() if k != route["run"])
            held_own = usage["held"].get(route["run"], 0)
            need = rs["need_bytes"] + a.reserve_gb * 1e9
            first = chain_of(route, routes)[0]["name"] == route["name"]
            if first and rs["attempt"] == 1 and route["run"] in usage["held"]:
                rs.update(
                    status="failed",
                    error=f"the workspace storage already holds {route['run']}/ before this route's first upload; "
                    "it is not this route's (check it by hand, or rename the route's --run)",
                    updated_utc=utc(),
                )
                state.event(route["name"], rs["error"])
                return False
            local_need = rs.get("out_bytes", rs["need_bytes"]) + a.local_min_free_gb * 1e9
            # the staging copies of the routes in flight are not downloaded yet
            local_need += sum(state.route(n).get("out_bytes", 0) for n in busy)
            if local_free_bytes() < local_need:
                rs.update(
                    status="deferred",
                    note=f"local disk: {local_free_bytes() / 1e9:.0f} GB free at {repro_out.local_root()}, the staging "
                    f"copy needs {rs.get('out_bytes', rs['need_bytes']) / 1e9:.0f} GB + {a.local_min_free_gb:g} GB "
                    "kept free (free space with repro_out.py remove-local once the author agrees)",
                    updated_utc=utc(),
                )
                state.event(route["name"], rs["note"])
                return False
            if held_other + held_own + need > a.budget_gb * 1e9:
                rs.update(
                    status="deferred",
                    note=f"storage: held {(held_other + held_own) / 1e9:.0f} GB + need {need / 1e9:.0f} GB "
                    f"> budget {a.budget_gb:g} GB",
                    updated_utc=utc(),
                )
                state.event(route["name"], rs["note"])
                return False
            wait_for_slot(a.slot_poll, *slot_args(a, busy, state, route))
            rs.update(status="running", started_utc=utc(), note="", updated_utc=utc())
            state.event(route["name"], f"go ({'--keep-storage' if keep else 'clean after verified delivery'})")
            state.save()
    if launch is None:
        go_route(a, route, rs, state, stage, keep, log_path)
    else:
        launch(lambda: go_route(a, route, rs, state, stage, keep, log_path))
    return fresh


def slot_args(a, busy: dict, state: State, route: dict) -> tuple:
    """(capacity, used, need) for wait_for_slot: an active workload of a route in flight holds that route's slots,
    any other active workload two; a route in flight that has not submitted yet (uploading) holds its slots too."""

    def used(active: list[str]) -> int:
        n, seen = 0, set()
        for w in active:
            o = next((o for o in busy.values() if f"BFS reproducibility: {o['run']} on " in w), None)
            n += o["slots"] if o else 2
            if o:
                seen.add(o["name"])
        for o in busy.values():
            stage = state.route(o["name"]).get("stage")
            if o["name"] not in seen and stage and not submitted(Path(stage)):
                n += o["slots"]
        return n

    return getattr(a, "slots", 2), used, route.get("slots", 2)


def go_route(a, route: dict, rs: dict, state: State, stage: Path, keep: bool, log_path: Path) -> None:
    """Status running: go submits (if not yet) or resumes the recorded workload, then collects; then the posts."""
    with open(log_path, "a", encoding="utf-8") as log:
        cmd = [sys.executable, str(BEAKER_RUN), "go", str(stage), "--poll", str(a.poll)]
        rc = tee(cmd + (["--keep-storage"] if keep else []), log)
        st = beaker_run.load(stage)
        rec = st.get("job") or {}
        rs.update(
            workload=st.get("workload"),
            workload_url=rec.get("workload_url", ""),
            job_url=rec.get("job_url", ""),
            run_minutes=rec.get("run_minutes"),
            data_free_at_start=last_data_free(stage),
            updated_utc=utc(),
            finished_utc=utc(),
        )
        if beaker_run.verified_delivery(st):
            rs.update(status=DONE, delivered_to=st["delivered_to"], local_copy=st.get("local_copy", ""))
            cleaned = bool(st.get("cleaned_utc"))
            rs["note"] = (
                "run folder kept for the next plan of the same run"
                if keep
                else (
                    "run folder deleted after the verified delivery"
                    if cleaned
                    else f"clean failed (exit {rc}); storage kept"
                )
            )
            state.event(route["name"], f"delivered and verified: {st['delivered_to']}; {rs['note']}")
            state.save()
            run_posts(route, rs, st, a.state_dir, log, local_copies(state))
        else:
            rs.update(status="failed", failed_report=st.get("failed_report", ""), error=f"go exited {rc}; storage kept")
            state.event(
                route["name"], rs["error"] + (f"; logs in {rs['failed_report']}" if rs["failed_report"] else "")
            )
        state.save()


def run_posts(route: dict, rs: dict, st: dict, state_dir: Path, log, copies=None) -> None:
    """The route's workstation checks, on the CPU, after the delivery. A failing check does not undo the delivery."""
    rs["post"] = []
    for i, cmd in enumerate(route["post"]):
        cmd = cmd.replace("{out}", shlex.quote(st["delivered_to"])).replace("{local}", shlex.quote(st["local_copy"]))
        try:
            cmd = expand(cmd, {}, f"{route['name']} post {i + 1}")  # a setting left unset when the route loaded
            cmd = resolve_local_refs([cmd], {k: shlex.quote(v) for k, v in (copies or {}).items()})[0]
        except (SystemExit, ValueError) as e:  # a route it reads is not delivered, or a setting is not set: noted
            rs["post"].append({"cmd": cmd, "rc": "not run", "error": str(e)})
            rs["note"] += f"; post {i + 1} not run ({e})"
            continue
        out = state_dir / "posts" / f"{route['name']}_{i + 1}.out"
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            rc = tee(cmd, f, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), shell=True)
        log.write(f"post {i + 1} exit {rc}: {out}\n")
        rs["post"].append({"cmd": cmd, "rc": rc, "out": str(out)})
        if rc:
            rs["note"] += f"; post {i + 1} exited {rc}"


def cmd_run(a, routes_dir: Path, cli_vars: dict[str, str]) -> int:
    a.state_dir.mkdir(parents=True, exist_ok=True)
    lock = open(a.state_dir / "regen.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"another regen.py run holds {a.state_dir}/regen.lock") from None
    state = State(a.state_dir)
    only = set(filter(None, a.only.split(","))) if a.only else None
    for name in filter(None, a.retry.split(",")):
        rs = state.route(name)
        if rs["status"] != "failed":
            raise SystemExit(f"--retry {name}: it is {rs['status']}, not failed")
        st = (
            beaker_run.load(Path(rs["stage"]))
            if rs.get("stage") and Path(rs["stage"], "beaker_run.json").exists()
            else {}
        )
        if st.get("workload") and not st.get("failed_report"):
            # submitted, and the job did not fail: go stopped while polling, or collect failed. Resume that same
            # stage (go polls the recorded workload, collect resumes) rather than run the job again.
            rs.update(status="running", error="", note="retry: resuming the submitted job's collect")
            state.event(name, f"resuming {rs['stage']} (workload {st['workload']})")
            continue
        rs.update(status="pending", attempt=rs["attempt"] + 1, error="", note=f"retry {rs['attempt'] + 1}")
        state.event(name, f"reset for attempt {rs['attempt']}")
    started = 0
    slots = max(1, getattr(a, "slots", 2))
    workers: dict[str, tuple[threading.Thread, dict]] = {}  # route name -> (thread, route) for routes in flight
    finished = threading.Event()

    def launch_for(r: dict):
        def launch(body) -> None:
            def work() -> None:
                rs = state.route(r["name"])
                try:
                    body()
                except (SystemExit, Exception) as e:  # noqa: BLE001  one route's error must not stop the queue
                    with state.lock:
                        rs.update(status="failed", error=f"{type(e).__name__}: {e}"[:500], updated_utc=utc())
                    state.event(r["name"], f"failed: {rs['error']}")
                finally:
                    state.save()
                    finished.set()

            th = threading.Thread(target=work, name=f"route-{r['name']}", daemon=True)
            workers[r["name"]] = (th, r)
            th.start()

        return launch

    while True:
        for n in [n for n, (th, _) in workers.items() if not th.is_alive()]:
            workers.pop(n)[0].join()
        finished.clear()
        routes, errors = load_routes(routes_dir, cli_vars)  # re-read: routes may be added while the queue runs
        for e in errors:
            say("route file error:", e)
        order = topo(routes)
        with state.lock:
            for r in order:
                state.route(r["name"])
        state.save()
        release_local_copies(a, routes, state, exclude=set(workers))
        with state.lock:
            publish_queue(state, order)
        busy = {n: r for n, (_, r) in workers.items()}
        # routes that were in flight when the driver stopped come first
        inflight = [
            r
            for r in order
            if r["name"] not in workers and state.route(r["name"])["status"] in ("running", "planning", "planned")
        ]
        for r in inflight:
            if state.route(r["name"])["status"] == "planning":  # stopped mid-plan: plan again
                state.route(r["name"])["status"] = "pending"
        if inflight:
            candidates = inflight
        elif a.max_routes and started >= a.max_routes:
            candidates = []
        else:
            candidates = [
                r
                for r in order
                if r["name"] not in workers
                and state.route(r["name"])["status"] in ("pending", "deferred")
                and (only is None or r["name"] in only)
                and ready(r, state)[0]
                # one route at a time per run folder: routes of one run share out/project and its SHA256SUMS (two
                # 1-slot routes of fig3_rep ran at once on 2026-11-11; the last job's list replaces the other's)
                and r["run"] not in {o["run"] for _, o in workers.values()}
            ]
        if not candidates and not workers:
            break
        progressed = False
        held = sum(o["slots"] for _, o in workers.values())
        for r in candidates:  # the first that fits the free slots and is not deferred for storage
            if held + min(r["slots"], slots) > slots:
                # a two-slot route waits for both slots; a later one-slot route takes the free one meanwhile (on
                # 2026-11-11 a free slot sat idle 37 min behind fig2_rep_dino). wait_for_slot also checks Beaker.
                continue
            rs = state.route(r["name"])
            try:
                started += run_route(a, r, routes, state, busy=busy, launch=launch_for(r))
            except (SystemExit, Exception) as e:  # noqa: BLE001  one route's error must not stop the queue
                with state.lock:
                    rs.update(status="failed", error=f"{type(e).__name__}: {e}"[:500], updated_utc=utc())
                state.event(r["name"], f"failed: {rs['error']}")
            state.save()
            with state.lock:
                publish_queue(state, order)
            if rs["status"] != "deferred":
                progressed = True
                break  # re-read everything before the next start
        if progressed:
            continue
        if not workers:
            if candidates:
                say("nothing fits the storage budget now; stopping (deferred routes keep their plans; run again later)")
            break
        finished.wait(a.slot_poll)  # a route in flight finishes, or look again for a slot and for storage
    routes, _ = load_routes(routes_dir, cli_vars)
    publish_queue(state, topo(routes))
    counts: dict[str, int] = {}
    for s in state.data["routes"].values():
        counts[s["status"]] = counts.get(s["status"], 0) + 1
    say("queue stopped:", ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    for r in topo(routes):
        ok, why = ready(r, state)
        if state.route(r["name"])["status"] == "pending" and not ok:
            say(f"{r['name']}: {why}")
    return 0 if not any(s["status"] == "failed" for s in state.data["routes"].values()) else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument(
        "--state-dir",
        type=Path,
        default=None,
        help=f"the queue's state (default $BFS_REPRO_LOCAL_ROOT/{STATE_FOLDER}; a new folder starts a new queue)",
    )
    ap.add_argument("--routes", type=Path, default=HERE / "routes", help="the folder of route files")
    ap.add_argument("--var", action="append", default=[], help="NAME=VALUE, overrides a route file's vars")
    ap.add_argument("--reserve-gb", type=float, default=50, help="free storage kept beyond a route's need")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    sub.add_parser("plan-all").add_argument(
        "--only", default="", help="comma-separated route names to plan (a {stage:<route>} must be among them)"
    )
    sub.add_parser("status")
    r = sub.add_parser("run")
    r.add_argument("--only", default="", help="comma-separated route names (their `after` routes must be collected)")
    r.add_argument("--max-routes", type=int, default=0, help="start at most N routes in this invocation")
    r.add_argument("--retry", default="", help="comma-separated failed routes to try again (a new stage folder)")
    r.add_argument(
        "--budget-gb",
        type=float,
        default=380,
        help="the most the queue's run folders may hold on the workspace storage at once (default 380: the jobs' "
        "`data free:` readings put /data at about 400 GB free with none of the queue's folders on it on 2026-11-09)",
    )
    r.add_argument(
        "--slots",
        type=int,
        default=2,
        help="GPU slots the queue may fill (default 2, the workspace's unallocated slot limit); a `slots: 1` route "
        "(12 CPUs / 90 GiB) holds one, any other two, so two small routes run at once and a large one runs alone",
    )
    r.add_argument(
        "--keep-local",
        action="store_true",
        help="keep every route's local copy (default: delete it, after re-hashing the VAST copy, once its posts and "
        "every route reading it with {local:<route>} are done)",
    )
    r.add_argument(
        "--local-min-free-gb",
        type=float,
        default=150,
        help="free space kept on the staging disk ($BFS_REPRO_LOCAL_ROOT) after a route's outputs are downloaded",
    )
    r.add_argument("--poll", type=int, default=300, help="seconds between workload status checks")
    r.add_argument("--slot-poll", type=int, default=300, help="seconds between checks for a free GPU slot")
    a = ap.parse_args()
    a.state_dir = (a.state_dir or repro_out.local_root() / STATE_FOLDER).resolve()
    # REGEN_STATE_DIR names this queue's state folder to route files (fig2_4.yaml's post steps read the state)
    cli_vars = {"REGEN_STATE_DIR": str(a.state_dir), **dict(v.split("=", 1) for v in a.var)}
    if a.cmd == "run":
        return cmd_run(a, a.routes, cli_vars)
    routes, errors = load_routes(a.routes, cli_vars)
    return {"list": cmd_list, "plan-all": cmd_plan_all, "status": cmd_status}[a.cmd](a, routes, errors)


if __name__ == "__main__":
    sys.exit(main())
