"""Self-test of regen.py's queue logic, with every Beaker, storage and VAST call replaced by a stand-in.

    python reproducibility/regen/selftest_regen.py <scratch dir>

Nothing is planned, uploaded, submitted or delivered: plan_route, `beaker_run.py go`, the storage listing, the GPU
slot check and the VAST copy of REGEN_QUEUE.md are replaced in-process. It checks route-file validation, queue
order, that a failed route stops only the routes that depend on it, that every plan of a shared run folder but the
last gets --keep-storage, that a route which does not fit the storage budget is deferred (and runs once it fits),
that a route in flight when the driver stopped is resumed first, and that post commands get {local}. Since the
2026-11-08 audit also: every new submission waits for the GPU slot first (resumed ones too), a route whose run folder
already exists before its first upload fails, a route whose staging copy would leave less than --local-min-free-gb on
the local disk is deferred, --retry of a route whose job was submitted and did not fail resumes that same stage, and
an unexpected error in one route does not stop the queue.
"""

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import regen  # noqa: E402

ORIG_PLAN_ROUTE = regen.plan_route  # kept before the fakes replace it

ROUTES = """
group: t
vars: {X: hello}
routes:
  - {name: a, plan: [--run, ra, --params, '${X}.csv'], gpu_hours_est: 1, out_gb_est: 10,
     post: ['echo post-of-a {local} > /dev/null']}
  - {name: bad, plan: [--run, rbad], out_gb_est: 1}
  - {name: needs_bad, after: [bad], plan: [--run, rnb], out_gb_est: 1}
  - {name: c1, plan: [--run, rc], out_gb_est: 1}
  - {name: c2, after: [c1], same_run_as: c1, plan: [--run, rc, --filelist, '{stage:c1}/x.csv'], out_gb_est: 1}
  - {name: big, plan: [--run, rbig], out_gb_est: 500}
"""
BROKEN = """
routes:
  - {name: dup, plan: [--run, r1]}
  - {name: dup, plan: [--run, r2]}
  - {name: sets_dest, plan: [--run, r3, --dest, local]}
  - {name: unknown_dep, after: [nope], plan: [--run, r4]}
  - {name: unknown_var, plan: [--run, '${NOPE_NOT_SET}']}
  - {name: shares, plan: [--run, r1]}
  - {name: image_no_label, plan: [--run, r5], image: me/img}
  - {name: sets_image, plan: [--run, r6, --image, me/img]}
"""


def check(cond: bool, what: str) -> None:
    print(("PASS " if cond else "FAIL ") + what, flush=True)
    if not cond:
        raise SystemExit(1)


class Fakes:
    def __init__(self):
        self.go_calls, self.plans, self.held = [], [], {}
        self.fail = {"bad"}
        self.collect_fail, self.crash = set(), set()
        self.local_free = 10e12
        self.events = []

    def plan_route(self, route, stage, stages, dest_name, reserve_gb, log, copies=None):
        if route["name"] in self.crash:
            raise RuntimeError("unexpected")
        args = regen.resolve_local_refs(regen.resolve_stage_refs(route["plan"], stages), copies or {})
        self.plans.append((route["name"], args))
        stage.mkdir(parents=True, exist_ok=True)
        st = {"run": route["run"], "s3": f"{regen.beaker_run.S3_ROOT}/{route['run']}", "workload": None}
        st["dest_name"] = dest_name
        (stage / "beaker_run.json").write_text(json.dumps(st))
        out = int(route["out_gb_est"] * 1e9)
        return {"upload_bytes": 0, "out_bytes": out, "guard_gb": 1, "check": [], "release": "v0.0.0"}

    def tee(self, cmd, log, env=None, shell=False):
        if shell:  # a post command
            return 0
        stage = Path(cmd[cmd.index("go") + 1])
        name = stage.name.split("__a")[0]
        keep = "--keep-storage" in cmd
        self.go_calls.append((name, keep))
        self.events.append(("go", name, stage.name))
        st = json.loads((stage / "beaker_run.json").read_text())
        st["workload"] = f"wl_{name}"
        if name in self.collect_fail:  # the job ran; collect stopped (no failed_report: the job did not fail)
            rc = 1
        elif name in self.fail:
            st["failed_report"] = f"/vast/{name}__FAILED"
            rc = 1
        else:
            st.update(delivered_to=f"/vast/{name}", local_copy=f"/local/{st['dest_name']}")
            st["delivery"] = {"target": st["delivered_to"], "verified": True}
            if not keep:
                st["cleaned_utc"] = "now"
            rc = 0
        (stage / "beaker_run.json").write_text(json.dumps(st))
        return rc

    def usage(self):
        return {"total": 0, "held": dict(self.held), "held_bytes": sum(self.held.values()), "utc": "now"}


def args_for(state_dir: Path, **kw) -> argparse.Namespace:
    base = {
        "state_dir": state_dir,
        "only": "",
        "max_routes": 0,
        "retry": "",
        "budget_gb": 450,
        "poll": 1,
        "slot_poll": 1,
        "reserve_gb": 50,
        "local_min_free_gb": 150,
        "keep_local": False,
    }
    base.update(kw)
    return argparse.Namespace(**base)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("scratch")
    t = Path(ap.parse_args().scratch).resolve()
    shutil.rmtree(t, ignore_errors=True)
    (t / "routes").mkdir(parents=True)
    (t / "broken").mkdir()
    (t / "routes/t.yaml").write_text(ROUTES)
    (t / "broken/b.yaml").write_text(BROKEN)
    f = Fakes()
    regen.plan_route = f.plan_route
    regen.tee = f.tee
    removed = []
    regen.remove_local_copy = lambda dest_name, log: removed.append(dest_name) or (1 if "fails_rm" in dest_name else 0)
    regen.workspace_usage = f.usage
    regen.active_workloads = lambda: []
    real_wait = regen.wait_for_slot

    def wait(poll, *args, **kw):
        f.events.append(("slot",))
        real_wait(poll, *args, **kw)

    regen.wait_for_slot = wait
    regen.local_free_bytes = lambda: f.local_free
    regen.latest_release = lambda: "v0.0.0"
    regen.publish_queue = lambda state, routes: (state.dir / "REGEN_QUEUE.md").write_text(regen.queue_md(state, routes))
    regen.git_head = lambda: "test"

    # validation
    routes, errors = regen.load_routes(t / "broken", {})
    text = "\n".join(errors)
    check("also in" in text, "a duplicate route name is an error")
    check("must not set" in text, "a route that sets --dest is an error")
    check("no such route" in text, "an unknown `after` is an error")
    check("unknown variable" in text, "an unknown ${VAR} is an error")
    check("give this route same_run_as" in text, "two routes on one --run without same_run_as is an error")
    check("image and image_label go together" in text, "image: without image_label is an error")
    check("must not set ['--image']" in text, "a plan that sets --image itself is an error")
    routes, errors = regen.load_routes(t / "routes", {})
    check(not errors and [r["name"] for r in routes] == ["a", "bad", "needs_bad", "c1", "c2", "big"], "routes load")
    check(routes[0]["plan"][-1] == "hello.csv", "${VAR} expands from the file's vars")
    check(regen.load_routes(t / "routes", {"X": "cli"})[0][0]["plan"][-1] == "cli.csv", "--var overrides vars")
    order = regen.topo(routes)
    check(regen.keeps_storage(order[3], order) and not regen.keeps_storage(order[4], order), "chain keeps storage")

    # a whole queue: budget 450 GB, 'big' needs 500 + 50 GB, so it is deferred
    sd = t / "state"
    rc = regen.cmd_run(args_for(sd), t / "routes", {})
    state = json.loads((sd / "regen_state.json").read_text())
    s = {k: v["status"] for k, v in state["routes"].items()}
    check(rc == 1, "run returns 1 when a route failed")
    check(s["a"] == "collected" and s["c1"] == "collected" and s["c2"] == "collected", "independent routes collected")
    check(s["bad"] == "failed" and s["needs_bad"] == "pending", "a failed route stops only its dependents")
    check(s["big"] == "deferred" and "budget" in state["routes"]["big"]["note"], "over-budget route deferred")
    check(("c1", True) in f.go_calls and ("c2", False) in f.go_calls, "--keep-storage for c1, not for c2")
    check([n for n, _ in f.go_calls] == ["a", "bad", "c1", "c2"], "queue order, one job at a time")
    c2_args = dict(f.plans)["c2"]
    check(c2_args[-1] == f"{state['routes']['c1']['stage']}/x.csv", "{stage:c1} resolves to c1's stage folder")
    check(
        state["routes"]["a"].get("post") and state["routes"]["a"]["post"][0]["cmd"].endswith("_a_v0.0.0 > /dev/null"),
        "post command ran with {local}",
    )
    check("| a |" in (sd / "REGEN_QUEUE.md").read_text(), "REGEN_QUEUE.md written")

    # the budget grows: the deferred route runs, from its kept plan
    f.go_calls.clear()
    n_plans = len(f.plans)
    regen.cmd_run(args_for(sd, budget_gb=1000), t / "routes", {})
    state = json.loads((sd / "regen_state.json").read_text())
    check(state["routes"]["big"]["status"] == "collected" and f.go_calls == [("big", False)], "deferred route runs")
    check(len(f.plans) == n_plans, "a deferred route is not planned again")

    # retry of a failed route: a new attempt, a new stage folder; then its dependent runs
    f.fail.clear()
    f.go_calls.clear()
    regen.cmd_run(args_for(sd, retry="bad"), t / "routes", {})
    state = json.loads((sd / "regen_state.json").read_text())
    check(
        state["routes"]["bad"]["status"] == "collected" and state["routes"]["bad"]["stage"].endswith("bad__a2"),
        "retry plans attempt 2 in its own stage folder",
    )
    check(state["routes"]["needs_bad"]["status"] == "collected", "its dependent runs after the retry succeeds")

    # a crash while a route was in flight: resumed first, with go on the recorded stage (no new plan)
    (t / "routes/t.yaml").write_text(
        ROUTES + "  - {name: late, plan: [--run, rlate], out_gb_est: 1}\n"
        "  - {name: later, plan: [--run, rlater], out_gb_est: 1}\n"
    )
    sd2 = t / "state2"
    regen.cmd_run(args_for(sd2, only="late"), t / "routes", {})
    st2 = json.loads((sd2 / "regen_state.json").read_text())
    st2["routes"]["later"] = {"status": "running", "attempt": 1, "stage": str(sd2 / "stages/later")}
    (sd2 / "stages/later").mkdir(parents=True)
    (sd2 / "stages/later/beaker_run.json").write_text(json.dumps({"run": "rlater", "s3": "x", "workload": "wl_old"}))
    (sd2 / "regen_state.json").write_text(json.dumps(st2))
    f.go_calls.clear()
    n_plans = len(f.plans)
    regen.cmd_run(args_for(sd2, max_routes=1), t / "routes", {})
    check(f.go_calls[0] == ("later", False) and len(f.plans) == n_plans + 1, "in-flight route resumed first, unplanned")
    check(len(f.go_calls) == 2, "--max-routes 1 starts one more route after the resumed one")

    # 2026-11-08 audit
    check(
        all(f.events[i - 1] == ("slot",) for i, ev in enumerate(f.events) if ev[0] == "go" and ev[1] != "later"),
        "every fresh go waits for the GPU slot first",
    )
    (t / "routes/t.yaml").write_text(
        ROUTES + "  - {name: pre, plan: [--run, rpre], out_gb_est: 1}\n"
        "  - {name: local, plan: [--run, rlocal], out_gb_est: 10}\n"
        "  - {name: cf, plan: [--run, rcf], out_gb_est: 1}\n"
        "  - {name: boom, plan: [--run, rboom], out_gb_est: 1}\n"
        "  - {name: unrec, plan: [--run, runrec], out_gb_est: 1}\n"
    )
    sd3 = t / "state3"
    f.held = {"rpre": 5}
    regen.cmd_run(args_for(sd3, only="pre"), t / "routes", {})
    s3 = json.loads((sd3 / "regen_state.json").read_text())["routes"]["pre"]
    check(s3["status"] == "failed" and "already holds rpre/" in s3["error"], "an existing run folder fails the route")
    check(all(n != "pre" for n, _ in f.go_calls), "and nothing is submitted for it")
    f.held = {}
    f.local_free = 100e9
    regen.cmd_run(args_for(sd3, only="local"), t / "routes", {})
    s3 = json.loads((sd3 / "regen_state.json").read_text())["routes"]["local"]
    check(s3["status"] == "deferred" and "local disk" in s3["note"], "a route that would fill the local disk waits")
    f.local_free = 10e12
    f.collect_fail = {"cf"}
    f.crash = {"boom"}
    f.go_calls.clear()
    regen.cmd_run(args_for(sd3, only="cf,boom,local"), t / "routes", {})
    rs = json.loads((sd3 / "regen_state.json").read_text())["routes"]
    check(
        rs["boom"]["status"] == "failed" and "RuntimeError" in rs["boom"]["error"],
        "an unexpected error fails one route",
    )
    check(rs["local"]["status"] == "collected", "and the queue goes on")
    check(rs["cf"]["status"] == "failed", "a collect failure fails the route")
    f.collect_fail = set()
    f.go_calls.clear()
    n_plans = len(f.plans)
    regen.cmd_run(args_for(sd3, only="cf", retry="cf"), t / "routes", {})
    rs = json.loads((sd3 / "regen_state.json").read_text())["routes"]["cf"]
    check(
        rs["status"] == "collected"
        and rs["attempt"] == 1
        and len(f.plans) == n_plans
        and f.go_calls == [("cf", False)],
        "--retry of a submitted job that did not fail resumes its own stage (no new plan, no new job)",
    )
    # a route in flight with no recorded workload: go would submit, so it waits for the slot first
    st3 = json.loads((sd3 / "regen_state.json").read_text())
    (sd3 / "stages/unrec").mkdir(parents=True)
    (sd3 / "stages/unrec/beaker_run.json").write_text(json.dumps({"run": "runrec", "s3": "x", "workload": None}))
    st3["routes"]["unrec"] = {"status": "running", "attempt": 1, "stage": str(sd3 / "stages/unrec")}
    (sd3 / "regen_state.json").write_text(json.dumps(st3))
    f.events.clear()
    regen.cmd_run(args_for(sd3, only="unrec"), t / "routes", {})
    check(f.events[:2] == [("slot",), ("go", "unrec", "unrec")], "a resumed, unsubmitted route waits for the slot")

    # {local:<route>}: a later route's upload and a post command read an earlier route's kept local copy
    (t / "routes/t.yaml").write_text(
        ROUTES + "  - {name: uses_a, after: [a], plan: [--run, rua, --upload, '{local:a}/x'], out_gb_est: 1,\n"
        "     post: ['echo {local:a} {local:nope} > /dev/null', 'echo {local:a} > /dev/null']}\n"
        "  - {name: early, plan: [--run, rearly, --upload, '{local:needs_bad}/x'], out_gb_est: 1}\n"
    )
    sd4 = t / "state4"
    f.fail = {"bad"}
    regen.cmd_run(args_for(sd4, only="a,uses_a,early"), t / "routes", {})
    rs = json.loads((sd4 / "regen_state.json").read_text())["routes"]
    check(
        re.fullmatch(r"/local/\d{4}-\d\d-\d\d_a_v0\.0\.0/x", dict(f.plans)["uses_a"][-1]),
        "{local:a} in a plan resolves to a's kept local copy",
    )
    posts = rs["uses_a"].get("post") or [{}, {}]
    check(
        posts[0].get("rc") == "not run" and "nope" in rs["uses_a"]["note"],
        "a post naming an undelivered route is noted",
    )
    check(
        re.fullmatch(r"echo /local/\S+_a_v0\.0\.0 > /dev/null", posts[1].get("cmd", "")), "{local:a} in a post resolves"
    )
    check(
        rs["early"]["status"] == "failed" and "no delivered local copy" in rs["early"]["error"],
        "{local:<route>} of an undelivered route fails the plan",
    )
    # local copies: removed once collected, posts run, and every {local:<route>} reader collected; never otherwise
    (t / "routes/t.yaml").write_text(
        "routes:\n"
        "  - {name: src, plan: [--run, rsrc], out_gb_est: 1, post: ['echo {local} > /dev/null']}\n"
        "  - {name: rd, after: [src], plan: [--run, rrd, --upload, '{local:src}/x'], out_gb_est: 1}\n"
        "  - {name: src2, plan: [--run, rsrc2], out_gb_est: 1}\n"
        "  - {name: rd_bad, after: [src2], plan: [--run, rrdb, --upload, '{local:src2}/x'], out_gb_est: 1}\n"
        "  - {name: fails_rm, plan: [--run, rfr], out_gb_est: 1}\n"
        "  - {name: hid, plan: [--run, rhid], out_gb_est: 1}\n"
        "  - {name: hid_rd, after: [rd], reads_local: [hid], plan: [--run, rhr], out_gb_est: 1}\n"
    )
    sd6 = t / "state6"
    f.fail = {"rd_bad"}
    removed.clear()
    order = []
    real_rm = regen.remove_local_copy
    regen.remove_local_copy = lambda d, log: order.append((d, list(f.go_calls))) or real_rm(d, log)
    regen.cmd_run(args_for(sd6), t / "routes", {})
    regen.remove_local_copy = real_rm
    rs = json.loads((sd6 / "regen_state.json").read_text())["routes"]
    rm = [d.split("_", 1)[1].rsplit("_", 1)[0] for d in removed]
    check("src" in rm and "rd" in rm, "collected routes' local copies are removed")
    src_at = next(calls for d, calls in order if d.split("_", 1)[1] == "src_v0.0.0")
    check(any(n == "rd" for n, _ in src_at), "a copy read with {local:<route>} is removed only after its reader ran")
    hid_at = next(calls for d, calls in order if d.split("_", 1)[1] == "hid_v0.0.0")
    check(any(n == "hid_rd" for n, _ in hid_at), "a copy named in another route's reads_local waits for that route")
    check("src2" not in rm and not rs["src2"].get("local_removed_utc"), "a copy whose reader failed is kept")
    check(
        rs["fails_rm"].get("local_remove_error") and not rs["fails_rm"].get("local_removed_utc"),
        "a failed remove-local keeps the copy and is recorded",
    )
    n_before = len(removed)
    regen.cmd_run(args_for(sd6), t / "routes", {})
    check(len(removed) == n_before, "a removed or failed copy is not tried again")
    check("src" not in regen.local_copies(regen.State(sd6)), "a removed copy is no longer offered to {local:}")
    removed.clear()
    regen.cmd_run(args_for(t / "state7", keep_local=True), t / "routes", {})
    check(removed == [], "--keep-local removes nothing")
    f.fail = {"bad"}

    # --slots 2: two `slots: 1` routes run at once (12 CPUs / 90 GiB each); a two-slot route runs alone
    (t / "routes/t.yaml").write_text(
        "routes:\n"
        "  - {name: par_a, slots: 1, plan: [--run, rpa], out_gb_est: 1}\n"
        "  - {name: par_b, slots: 1, plan: [--run, rpb], out_gb_est: 1}\n"
        "  - {name: par_big, plan: [--run, rpbig], out_gb_est: 1}\n"
        "  - {name: par_c, slots: 1, plan: [--run, rpc], out_gb_est: 1}\n"
    )
    spans, real_tee = {}, f.tee

    def slow_tee(cmd, log, env=None, shell=False):
        if shell:
            return real_tee(cmd, log, env, shell)
        name = Path(cmd[cmd.index("go") + 1]).name
        t0 = time.monotonic()
        time.sleep(0.4)
        rc = real_tee(cmd, log, env, shell)
        spans[name] = (t0, time.monotonic())
        return rc

    regen.tee = slow_tee
    f.plans.clear()
    regen.cmd_run(args_for(t / "state8", slots=2), t / "routes", {})
    regen.tee = real_tee
    rs = json.loads((t / "state8/regen_state.json").read_text())["routes"]

    def overlap(x, y):
        return spans[x][0] < spans[y][1] and spans[y][0] < spans[x][1]

    check(all(rs[n]["status"] == "collected" for n in ("par_a", "par_b", "par_big", "par_c")), "all four collected")
    check(overlap("par_a", "par_b"), "two one-slot routes run at the same time")
    check(not any(overlap("par_big", n) for n in ("par_a", "par_b", "par_c")), "a two-slot route runs alone")
    plans = dict(f.plans)
    check(plans["par_a"][-4:] == ["--cpus", "12", "--memory", "90GiB"], "a one-slot route plans 12 CPUs / 90 GiB")
    check("--cpus" not in plans["par_big"], "a two-slot route keeps beaker_run.py's 16 CPUs / 128 GiB")
    regen.cmd_run(args_for(t / "state9", slots=2, only="par_a,par_b"), t / "routes", {})
    check(True, "a second run on finished state stops")

    # a two-slot route next in line does not keep a free slot idle: a later one-slot route takes it
    (t / "routes/t.yaml").write_text(
        "routes:\n"
        "  - {name: bf_long, slots: 1, plan: [--run, rbl], out_gb_est: 1}\n"
        "  - {name: bf_big, plan: [--run, rbb], out_gb_est: 1}\n"
        "  - {name: bf_small, slots: 1, plan: [--run, rbs], out_gb_est: 1}\n"
    )
    spans.clear()

    def slow_tee2(cmd, log, env=None, shell=False):
        if shell:
            return real_tee(cmd, log, env, shell)
        name = Path(cmd[cmd.index("go") + 1]).name
        t0 = time.monotonic()
        time.sleep(1.2 if name.startswith("bf_long") else 0.3)
        rc = real_tee(cmd, log, env, shell)
        spans[name] = (t0, time.monotonic())
        return rc

    regen.tee = slow_tee2
    regen.cmd_run(args_for(t / "state8b", slots=2), t / "routes", {})
    regen.tee = real_tee
    rs = json.loads((t / "state8b/regen_state.json").read_text())["routes"]
    check(all(rs[n]["status"] == "collected" for n in ("bf_long", "bf_big", "bf_small")), "backfill: all collected")
    check(overlap("bf_long", "bf_small"), "a one-slot route behind a two-slot one takes the free slot")
    check(not any(overlap("bf_big", n) for n in ("bf_long", "bf_small")), "the two-slot route still runs alone")

    # two one-slot routes of the same run folder never run at once (they share out/project and its SHA256SUMS)
    (t / "routes/t.yaml").write_text(
        "routes:\n"
        "  - {name: sr_first, slots: 1, plan: [--run, rsr], out_gb_est: 1}\n"
        "  - {name: sr_a, slots: 1, same_run_as: sr_first, plan: [--run, rsr], out_gb_est: 1}\n"
        "  - {name: sr_b, slots: 1, same_run_as: sr_first, plan: [--run, rsr], out_gb_est: 1}\n"
        "  - {name: sr_other, slots: 1, plan: [--run, rso], out_gb_est: 1}\n"
    )
    spans.clear()
    regen.tee = slow_tee
    regen.cmd_run(args_for(t / "state8c", slots=2), t / "routes", {})
    regen.tee = real_tee
    rs = json.loads((t / "state8c/regen_state.json").read_text())["routes"]
    check(all(rs[n]["status"] == "collected" for n in ("sr_first", "sr_a", "sr_b", "sr_other")), "same run: all collected")
    check(not overlap("sr_a", "sr_b"), "two routes of one run folder do not run at once")
    check(any(overlap("sr_other", n) for n in ("sr_first", "sr_a", "sr_b")), "a route of another run fills the free slot")

    # slot accounting: an active workload of a one-slot route holds 1, anything else 2, an uploading route its slots
    st10 = regen.State(t / "state10")
    up = t / "state10/stages/up"
    up.mkdir(parents=True)
    (up / "beaker_run.json").write_text(json.dumps({"workload": None}))
    st10.route("up")["stage"] = str(up)
    st10.route("small")["stage"] = str(up.parent / "small")
    busy = {"small": {"name": "small", "run": "rs", "slots": 1}, "up": {"name": "up", "run": "ru", "slots": 1}}
    cap, used, need = regen.slot_args(args_for(t / "state10", slots=2), busy, st10, {"slots": 2})
    check(
        (cap, need, used(["wl BFS reproducibility: rs on v0"])) == (2, 2, 2),
        "a one-slot workload holds 1 and an uploading one-slot route 1",
    )
    check(used(["wl other job"]) == 4, "a workload the queue does not know holds 2 (plus the two uploading routes)")

    # the job's guard: uploads + outputs + reserve, since FSx restores the uploads only when the job reads them
    real = ORIG_PLAN_ROUTE
    guards = []
    saved = regen.beaker_plan, regen.check_plan, regen.beaker_run.load
    try:
        regen.beaker_plan = lambda stage, args, dest_name, guard_gb, log, image="latest": guards.append(guard_gb) or 0
        regen.check_plan = lambda stage, allow_local: []
        regen.beaker_run.load = lambda stage: {
            "upload_bytes": 261e9,
            "dest": "vast",
            "dest_name": "d",
            "release": "v0.0.0",
        }
        p = real({"name": "g", "plan": ["--run", "rg"], "out_gb_est": 125}, t, {}, "d", 50, None)
    finally:
        regen.beaker_plan, regen.check_plan, regen.beaker_run.load = saved
    check(guards == [0, 436] and p["guard_gb"] == 436, "the job guard counts the uploads (FSx restores them lazily), the outputs and the reserve")
    check(p["upload_bytes"] + p["out_bytes"] == 386e9, "the route's storage need still counts its uploads")

    # a route with `image:` plans on that Beaker image (both plans), not --image latest, and its VAST folder is named
    # by image_label; beaker_run.json records release "pinned" for it
    (t / "img").mkdir()
    (t / "img/i.yaml").write_text(
        "routes:\n  - {name: pin, plan: [--run, rp], out_gb_est: 1, image: me/bfs2-fix, image_label: v1.0.0-fix}\n"
    )
    (pin,), errs = regen.load_routes(t / "img", {})
    check(not errs and pin["image"] == "me/bfs2-fix" and pin["image_label"] == "v1.0.0-fix", "image: loads")
    check(regen.route_release(pin) == ("v1.0.0-fix", "pinned"), "a pinned route is named by its label, records 'pinned'")
    check(regen.route_release(routes[0]) == ("v0.0.0", "v0.0.0"), "other routes keep the latest release")
    cmds = []
    saved = regen.tee, regen.check_plan, regen.beaker_run.load
    try:
        regen.tee = lambda cmd, log, env=None, shell=False: cmds.append(cmd) or 0
        regen.check_plan = lambda stage, allow_local: []
        regen.beaker_run.load = lambda stage: {"upload_bytes": 0, "dest": "vast", "dest_name": "d", "release": "pinned"}
        real(pin, t, {}, "d", 50, None)
        real(routes[0], t, {}, "d", 50, None)
    finally:
        regen.tee, regen.check_plan, regen.beaker_run.load = saved
    images = [c[c.index("--image") + 1] for c in cmds]
    check(images == ["me/bfs2-fix", "me/bfs2-fix", "latest", "latest"], "plan passes the pinned image, else latest")
    s7 = subprocess.run(
        [sys.executable, "-I", str(HERE / "jobs/fig1_5_s7/s7_local_models.py"), "selftest"], capture_output=True, text=True
    )
    check(s7.returncode == 0, "s7_score maps a Beaker run's /data/<run>/inputs/lodo link-model paths to the repo's LODO models")
    print("ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
