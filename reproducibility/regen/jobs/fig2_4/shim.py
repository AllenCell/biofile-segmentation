"""What the Figure 2-4 republish harnesses need on Beaker that the workstation gave them, and nothing else.

Run by job.sh inside the BFS image (cwd /app). Each subcommand runs the vendored harness file unchanged
(v5/<fig>/...) after the smallest change to its environment, all listed here:

  link-inputs <h> <vast> <stage values...>
                                link every file the lists of these routes and of their chain's earlier routes
                                name (archive paths, uploaded to <vast>/<path> by --upload-tree) at the path the
                                harnesses read it from (lists/harness_paths.tsv); a file that is not there is an
                                error (exit 2), never skipped; a later route's list is not read
  image-info                    print the image's BFS identity (no git checkout in the image): the sha256 of the
                                sorted "<path> <sha256>" lines of /app/bfs2/**/*.py, versions, GPU
  fig2-prep <cases> <tsv>       regen_case.py asserts each input's and checkpoint's (size, mtime_ns) against
                                cases.csv, which make_jobs.py recorded after hashing them on the workstation. An
                                upload has a new mtime, so this hashes every input and checkpoint of the listed
                                cases, refuses any whose sha256 is not the one cases.csv records, and writes
                                cases_beaker.csv = cases.csv with only those two (size, mtime_ns) columns replaced
  fig3-build <role>             tools/build_engine_v5.py --role <role> (unchanged)
  fig3-pin <log>                tools/pin_engines_v5.py with GPU_SUB set to this GPU's engine folder (the file names
                                the workstation's RTX PRO 5000); notes a plan that differs from the chain's last pin
  fig3-case <case>              tools/republish_case.py --case <case> with TREE=/app and tree_state() replaced by
                                image-info (the image has no git checkout; the run of record asserted main defadd9e6)
  fig4-line <worker args>       bin/republish_worker.py with GPU_SUB set as above and its `git rev-parse` answered
                                with image-info's identity
  strip-links <folder>          replace every symlink under <folder> by a record of its target (engine_root_links.json
                                beside it): the worker links engine_root/<sub> to the shared engines, and a delivered
                                folder holds no links
  engines-record <src> <dst>    copy each engine folder's weights.sha256 and .timing files to <dst> and write
                                <dst>/plans.tsv (plan, bytes, sha256); the plans themselves are not delivered
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

R5 = Path("/mnt/d/BFS_repro_main_20261027/republish_v5")
APP = Path(os.environ.get("BFS_JOB_APP", "/app"))


def digest(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def image_info() -> dict:
    import importlib.metadata as md

    lines = sorted(f"{p.relative_to(APP)} {digest(p)}" for p in (APP / "bfs2").rglob("*.py"))
    info = {
        "bfs2_sources_sha256": hashlib.sha256("\n".join(lines).encode()).hexdigest(),
        "bfs2_py_files": len(lines),
        "app": str(APP),
        "python": sys.version,
        "versions": {},
        "hostname": os.uname().nodename,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    for p in (
        "bfs2",
        "torch",
        "tensorrt",
        "tensorrt-cu13",
        "cellpose",
        "numpy",
        "scipy",
        "scikit-image",
        "tifffile",
        "pandas",
        "cupy-cuda13x",
        "fastremap",
    ):
        try:
            info["versions"][p] = md.version(p)
        except md.PackageNotFoundError:
            info["versions"][p] = None
    try:
        info["gpu"] = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,uuid,driver_version,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
    except OSError:
        info["gpu"] = None
    return info


def image_tag() -> str:
    i = image_info()
    return f"image-bfs2-{i['bfs2_sources_sha256'][:16]}"


def gpu_sub() -> str:
    from bfs2.segmentation import trt_compile

    sub = trt_compile._gpu_cache_subdir(0)
    assert sub != "trt_engines_unknown", "no CUDA device"
    return sub


def fig2_prep(cases_txt: str, out_tsv: str) -> int:
    want = {x.strip() for x in Path(cases_txt).read_text().splitlines() if x.strip()}
    src, dst = R5 / "fig2/cases.csv", R5 / "fig2/cases_beaker.csv"
    rows = list(csv.DictReader(open(dst if dst.exists() else src, newline="")))
    fields = list(csv.DictReader(open(src, newline="")).fieldnames)
    seen, report, bad = {}, [], []
    for r in rows:
        if r["case_id"] not in want:
            continue
        for kind in ("input", "checkpoint"):
            path = r["input_path"] if kind == "input" else r["checkpoint"]
            sha = r["input_sha256"] if kind == "input" else r["checkpoint_sha256"]
            if path not in seen:
                seen[path] = digest(path)
            st = Path(path).stat()
            ok = seen[path] == sha
            report.append((r["case_id"], kind, path, sha, seen[path], ok))
            if not ok:
                bad.append(path)
            r[f"{kind}_size"], r[f"{kind}_mtime_ns"] = str(st.st_size), str(st.st_mtime_ns)
    missing = want - {r["case_id"] for r in rows}
    with open(out_tsv, "w") as f:
        f.write("case_id\tkind\tpath\tsha256_recorded\tsha256_here\tok\n")
        f.writelines("\t".join(map(str, x)) + "\n" for x in report)
    if bad or missing:
        print(f"refused: {len(set(bad))} files differ from cases.csv, {len(missing)} cases unknown", file=sys.stderr)
        return 3
    tmp = dst.with_suffix(".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(dst)
    print(f"fig2-prep: {len(want)} cases, {len(seen)} files hashed and equal to cases.csv")
    return 0


def fig3_build(role: str) -> int:
    sys.path.insert(0, str(R5 / "fig3/tools"))
    import build_engine_v5

    sys.argv = ["build_engine_v5.py", "--role", role]
    build_engine_v5.main()
    return 0


def fig3_pin(log: str) -> int:
    sys.path.insert(0, str(R5 / "fig3/tools"))
    import pin_engines_v5 as pin

    before = json.loads(pin.OUT.read_text()) if pin.OUT.exists() else None
    pin.GPU_SUB = gpu_sub()
    pin.main()
    record = json.loads(pin.OUT.read_text())
    record["beaker"] = {"gpu_sub": pin.GPU_SUB, **image_info()}
    pin.OUT.write_text(json.dumps(record, indent=1))
    with open(log, "a") as f:
        for role, e in record["engines"].items():
            prev = (before or {}).get("engines", {}).get(role, {}).get("plan_sha256")
            note = (
                "first pin"
                if prev is None
                else ("same plan as the last pin" if prev == e["plan_sha256"] else f"PLAN CHANGED from {prev}")
            )
            f.write(f"{role}\t{e['plan_sha256']}\t{note}\n")
    return 0


def fig3_case(case: str) -> int:
    sys.path.insert(0, str(R5 / "fig3/tools"))
    import republish_case as rc

    tag = image_tag()
    rc.TREE = APP
    rc.TREE_HEAD = tag

    def tree_state(log):
        log.info("tree %s: the image's BFS (%s); no git checkout to check", APP, tag)
        return tag

    rc.tree_state = tree_state
    sys.argv = ["republish_case.py", "--case", case]
    return rc.main()


def fig4_line(args: list[str]) -> int:
    import republish_worker as rw

    tag = image_tag()
    rw.GPU_SUB = gpu_sub()
    real = subprocess.run

    def run(cmd, *a, **k):
        if isinstance(cmd, (list, tuple)) and cmd and cmd[0] == "git":  # the worker records `git rev-parse HEAD`
            return subprocess.CompletedProcess(cmd, 0, stdout=tag + "\n", stderr="")
        return real(cmd, *a, **k)

    subprocess.run = run
    sys.argv = ["republish_worker.py", *args]
    rw.main()
    return 0


def link_inputs(h: str, vast: str, *tokens: str) -> int:
    lists, root = Path(h) / "lists", Path(vast)
    chains = [x.split("\t") for x in (lists / "CHAINS.tsv").read_text().splitlines()[1:] if x]
    harness = [x.split("\t") for x in (lists / "harness_paths.tsv").read_text().splitlines() if x and x[0] != "#"]
    harness = harness[1:]
    wanted = {t.split(":", 1)[1] for t in tokens}
    upto: dict[str, int] = {}  # chain -> the position of its last route this plan runs
    for i, (chain, _route, names) in enumerate(chains):
        if wanted & set(names.split(",")):
            upto[chain] = i
    if not upto or len(upto) > 1:
        raise SystemExit(f"link-inputs: {sorted(wanted)} must name routes of one chain in lists/CHAINS.tsv")
    chain, last = next(iter(upto.items()))
    routes = [r for i, (c, r, _n) in enumerate(chains) if c == chain and i <= last]
    linked = missing = 0
    for route in routes:
        for rel in (lists / f"{route}.txt").read_text().splitlines():
            if not rel or rel.startswith("#"):
                continue
            src = root / rel
            if not src.exists():
                print(f"missing input: {rel} (route {route}), not uploaded to {root}")
                missing += 1
                continue
            targets = [Path(hf + rel[len(a) :]) for a, hf in harness if rel == a or rel.startswith(a + "/")]
            if not targets:
                raise SystemExit(f"link-inputs: no row of harness_paths.tsv holds {rel}")
            for t in targets:
                if str(t) == str(R5.parent) or str(t).startswith(str(R5.parent) + "/"):
                    raise SystemExit(f"refused: {t} is inside the run of record's output folder")
                if t.exists() or t.is_symlink():
                    continue
                t.parent.mkdir(parents=True, exist_ok=True)
                t.symlink_to(src)
                linked += 1
    print(f"link-inputs: chain {chain}, routes {', '.join(routes)}: {linked} links, {missing} inputs missing")
    return 2 if missing else 0


def strip_links(folder: str) -> int:
    root = Path(folder)
    found = [p for p in root.rglob("*") if p.is_symlink()]
    by_dir: dict[Path, dict] = {}
    for p in found:
        by_dir.setdefault(p.parent, {})[p.name] = os.readlink(p)
    for d, links in by_dir.items():
        rec = d / "engine_root_links.json" if d.name == "engine_root" else d / "symlinks_removed.json"
        old = json.loads(rec.read_text()) if rec.exists() else {}
        rec.write_text(json.dumps({**old, **links}, indent=1) + "\n")
        for name in links:
            (d / name).unlink()  # the link only; its target is untouched
    print(f"strip-links {folder}: {len(found)} links recorded and removed")
    return 0


def engines_record(src: str, dst: str) -> int:
    s, d = Path(src), Path(dst)
    d.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in sorted(s.rglob("*")):
        if p.is_file() and (p.name == "weights.sha256" or p.suffix == ".timing"):
            t = d / p.relative_to(s)
            t.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, t)
        if p.is_file() and p.suffix == ".plan":
            rows.append(f"{p.relative_to(s)}\t{p.stat().st_size}\t{digest(p)}\n")
    (d / "plans.tsv").write_text("plan\tbytes\tsha256\n" + "".join(rows))
    print(f"engines-record: {len(rows)} plans")
    return 0


def main() -> int:
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "link-inputs":
        return link_inputs(*args)
    if cmd == "image-info":
        print(json.dumps(image_info(), indent=1))
        return 0
    if cmd == "fig2-prep":
        return fig2_prep(*args)
    if cmd == "fig3-build":
        return fig3_build(*args)
    if cmd == "fig3-pin":
        return fig3_pin(*args)
    if cmd == "fig3-case":
        return fig3_case(*args)
    if cmd == "fig4-line":
        return fig4_line(args)
    if cmd == "strip-links":
        return strip_links(*args)
    if cmd == "engines-record":
        return engines_record(*args)
    raise SystemExit(f"unknown subcommand {cmd}")


if __name__ == "__main__":
    sys.exit(main())
