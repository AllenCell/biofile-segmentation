"""Check regen.py's {local:<route>} references and `plan-all --only`, with nothing planned or run remotely.

$BFS_REPRO_ENV_BASE/bin/python reproducibility/regen/jobs/fig7_s1/selftest_regen_refs.py <new scratch dir>
"""

import io
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "reproducibility" / "regen"))
import regen  # noqa: E402


def check(cond: bool, what: str) -> None:
    print(("PASS " if cond else "FAIL ") + what, flush=True)
    if not cond:
        raise SystemExit(1)


def raises(fn, *args) -> str:
    try:
        fn(*args)
    except SystemExit as e:
        return str(e)
    return ""


def main() -> int:
    t = Path(sys.argv[1])
    t.mkdir(parents=True)
    done = t / "stages" / "a"
    copy = t / "staging" / "2026-11-09_a_v2.40.0"
    for d in (done, copy):
        d.mkdir(parents=True)
    stages = {"a": done}
    copies = {"a": str(copy)}  # regen_state.json's local_copy of each collected route (regen.local_copies)
    got = regen.resolve_local_refs(
        regen.resolve_stage_refs(["--upload", "{local:a}/x.tif", "{stage:a}/p.csv", "plain"], stages), copies
    )
    check(got == ["--upload", f"{copy}/x.tif", f"{done}/p.csv", "plain"], "{local:a} and {stage:a} resolve")
    check("no delivered local copy" in raises(regen.resolve_local_refs, ["{local:b}"], copies), "{local:b}: not delivered")
    check("no stage folder" in raises(regen.resolve_stage_refs, ["{stage:c}"], stages), "{stage:c}: unknown route")
    state = regen.State(t / "state0")
    state.data["routes"] = {"a": {"local_copy": str(copy)}, "b": {"local_copy": ""}}
    check(regen.local_copies(state) == copies, "local_copies reads only collected routes' local copies")

    out = t / "post_out.txt"
    route = {"name": "r", "post": [f"echo {{local:a}} {{out}} > {out}", "echo {local:b}"]}
    rs, st, log = {"note": ""}, {"delivered_to": r"\\vast\x", "local_copy": "/l"}, io.StringIO()
    regen.run_posts(route, rs, st, t, log, copies)
    check(out.read_text().split() == [str(copy), r"\\vast\x"], "a post command gets {local:a} and {out}")
    check(rs["post"][1]["rc"] == "not run" and "not run" in rs["note"], "a post whose {local:b} is unresolved is not run")
    regen.run_posts({"name": "r2", "post": ["true"]}, rs, st, t, log)  # the old call, without copies
    check(rs["post"][0]["rc"] == 0, "run_posts without copies (the old call) still runs plain posts")

    r = subprocess.run(
        [
            sys.executable,
            str(ROOT / "reproducibility/regen/regen.py"),
            "--state-dir",
            str(t / "state"),
            "plan-all",
            "--only",
            "no_such_route",
        ],
        capture_output=True,
        text=True,
    )
    check(r.returncode != 0 and "no such route" in r.stderr, "plan-all --only refuses an unknown route")
    print("ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
