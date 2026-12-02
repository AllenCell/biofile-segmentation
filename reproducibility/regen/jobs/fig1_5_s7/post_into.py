"""Run a workstation post step of a regen route and deliver what it writes INTO the route's delivered run folder.

    python post_into.py --run-dir <{out} of the route> --sub <subfolder> [--local <{local} of the route>] \\
        -- <command ...>            # {post_out}, {post_scratch}, {local} in the command are replaced

The command writes its results to {post_out} (env POST_OUT) and may use {post_scratch} (env POST_SCRATCH) for
anything that must not be delivered (copies of the run's files, rebuilt ground truth). Both are new, empty folders
under $BFS_REPRO_LOCAL_ROOT/_posts/<run folder name>/<sub>/ on the workstation; nothing of the route's own local
copy ({local}) is ever written to, so `repro_out.py remove-local` of the route still checks out against the job's
SHA256SUMS. When the command ends, whatever is in {post_out} (plus POST_RECEIPT.json: the command, its exit code,
times, the host) gets its own SHA256SUMS and is delivered with `repro_out.deliver(verify_hash=True)` to
<run folder>/<sub>/: on VAST that is robocopy (or rsync) into a new, empty subfolder of the delivered run folder,
then every file's sha256 re-read there. A destination that already holds files is refused (choose another --sub).
The run folder's own SHA256SUMS does not list <sub>/; <sub>/SHA256SUMS does.

The exit code is the command's (a comparison that finds differences exits 1 and is still delivered), or 2 when the
delivery failed. Nothing is deleted: the _posts/ folders stay until the author removes them.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shlex
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "common"))
import repro_out  # noqa: E402


def run_name(run_dir: str) -> tuple[str, str]:
    """(dest, name) of a delivered run folder: a VAST UNC path under VAST_ROOT, or a folder under LOCAL_ROOT."""
    root = repro_out.VAST_ROOT.rstrip("\\") + "\\"
    if run_dir.lower().startswith(root.lower()):
        return "vast", repro_out.checked_name(run_dir[len(root) :].replace("\\", "/"))
    p = Path(run_dir).resolve()
    if p.is_relative_to(repro_out.LOCAL_ROOT.resolve()):
        return "local", repro_out.checked_name(p.relative_to(repro_out.LOCAL_ROOT.resolve()).as_posix())
    raise SystemExit(f"{run_dir} is neither under {repro_out.VAST_ROOT} nor under {repro_out.LOCAL_ROOT}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True, help="the route's delivered folder ({out} in a route's post)")
    ap.add_argument("--sub", required=True, help="subfolder of the run folder to deliver into, e.g. post_compare")
    ap.add_argument("--local", default="", help="the route's kept local copy ({local}), read only")
    ap.add_argument("--no-deliver", action="store_true", help="run and keep the result in _posts/ only (dry runs)")
    ap.add_argument("command", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.command[1:] if a.command[:1] == ["--"] else a.command
    if not cmd:
        raise SystemExit("no command after --")
    dest, name = run_name(a.run_dir)
    sub = repro_out.checked_name(a.sub)
    base = repro_out.LOCAL_ROOT / "_posts" / name / sub
    out, scratch = base / "out", base / "scratch"
    for d in (out, scratch):
        if d.exists() and any(d.iterdir()):
            raise SystemExit(f"{d} already holds files; choose another --sub (nothing is overwritten)")
        d.mkdir(parents=True, exist_ok=True)
    repl = {"{post_out}": str(out), "{post_scratch}": str(scratch), "{local}": a.local}
    cmd = [_sub(c, repl) for c in cmd]
    env = {**os.environ, "POST_OUT": str(out), "POST_SCRATCH": str(scratch), "RUN_LOCAL": a.local,
           "RUN_DIR": a.run_dir, "CUDA_VISIBLE_DEVICES": ""}  # fmt: skip
    t0 = time.time()
    print("+", shlex.join(cmd), flush=True)
    rc = subprocess.run(cmd, env=env).returncode
    receipt = {
        "command": cmd,
        "exit_code": rc,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0)),
        "seconds": round(time.time() - t0, 1),
        "host": platform.node(),
        "run_dir": a.run_dir,
        "run_local_copy": a.local,
        "scratch_kept_at": str(scratch),
        "note": "exit 1 from a comparison means it found differences; they are listed in its own outputs",
    }
    (out / "POST_RECEIPT.json").write_text(json.dumps(receipt, indent=1) + "\n", encoding="utf-8")
    if a.no_deliver:
        print(f"post {sub}: exit {rc}; kept in {out} (--no-deliver)")
        return rc
    try:
        target = repro_out.deliver(out, dest, f"{name}/{sub}", verify_hash=True)
    except SystemExit as e:
        print(f"post {sub}: delivery failed ({e}); the result is kept in {out}", file=sys.stderr)
        return 2
    print(f"post {sub}: exit {rc}; delivered to {target}")
    return rc


def _sub(text: str, repl: dict[str, str]) -> str:
    for k, v in repl.items():
        text = text.replace(k, v)
    return text


if __name__ == "__main__":
    sys.exit(main())
