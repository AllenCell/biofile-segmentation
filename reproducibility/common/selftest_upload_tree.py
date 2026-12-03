"""Self-test of `beaker_run.py plan --upload-tree`, without a cluster or the shared storage.

    python reproducibility/common/selftest_upload_tree.py <scratch dir> [--image <beaker image>]

Run from the root of a BFS checkout with a Python that has beaker-py. It checks that
1. plan records one upload per list (every listed path, the summed size, found or not), rewrites a CSV cell that
   names a listed file to its /data/<run>/inputs/tree<path> form, and leaves job.sh byte-identical to the same plan
   without the option;
2. plan refuses a list that mixes archive-relative and absolute paths (a list of relative paths alone names files of
   the VAST archive), an unnormalized path, a path inside another listed path, and an --upload named `tree`;
3. `run` (against the stand-in `aws` of selftest_outputs.py, mapping the bucket onto a fake /data) uploads every
   listed file, including names with spaces and `%`, to inputs/tree<its path>, and only those;
4. `run` refuses a list whose path has disappeared, before it writes anything remote;
5. on a fake split VAST mount, a list of archive-relative paths resolves each file to the root that holds it, resolves
   a folder of repro_settings.COMPLETE_IN_NOT_RELEASED to BFS_paper_2026_not_released, and is refused when it names a
   folder that holds files in both roots.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import beaker_run  # noqa: E402
from selftest_outputs import S3, STUB_AWS, write_exec  # noqa: E402

PY = sys.executable
RESULTS: list[tuple[bool, str]] = []


def check(cond: bool, what: str) -> None:
    RESULTS.append((bool(cond), what))
    print(("PASS " if cond else "FAIL ") + what, flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("scratch")
    ap.add_argument("--image", default="latest")
    a = ap.parse_args()
    t = Path(a.scratch).resolve()
    shutil.rmtree(t, ignore_errors=True)
    for d in ("bin", "src/a b%", "src/dir/sub", "data"):
        (t / d).mkdir(parents=True)
    write_exec(t / "bin/aws", STUB_AWS)
    f1, f2, f3 = t / "src/a b%/x 1.tif", t / "src/dir/y.bin", t / "src/dir/sub/z.txt"
    f1.write_bytes(b"x" * 1000)
    f2.write_bytes(b"y" * 2000)
    f3.write_bytes(b"z" * 30)
    (t / "src/other.txt").write_text("not listed\n")
    lst = t / "tree.txt"
    lst.write_text(f"# a comment\n{f1}\n\n{t / 'src/dir'}\n")
    (t / "params.csv").write_text(f"Parameter,Value\nproject_root,/x\nsome_input,{f2}\nother,{t / 'src/other.txt'}\n")
    (t / "file_list.csv").write_text("path,selected\n")
    env = dict(os.environ, FAKE_S3_ROOT=str(t / "data"), FAKE_S3_BUCKET=S3)
    env["PATH"] = f"{t / 'bin'}:{env['PATH']}"

    def plan(stage: Path, *extra: str) -> subprocess.CompletedProcess:
        args = ["plan", str(stage), "--run", "selftest_tree", "--params", str(t / "params.csv")]
        args += ["--filelist", str(t / "file_list.csv"), "--stages", "x", "--image", a.image, "--allow-local"]
        p = subprocess.run([PY, str(HERE / "beaker_run.py"), *args, *extra], env=env, capture_output=True, text=True)
        print(p.stdout + p.stderr, end="")
        return p

    # 1. plan
    p = plan(t / "stage_tree", "--upload-tree", str(lst))
    check(p.returncode == 0, "plan with --upload-tree passes")
    st = json.loads((t / "stage_tree/beaker_run.json").read_text())
    tree = [u for u in st["uploads"] if "tree" in u]
    check(len(tree) == 1 and tree[0]["tree"] == sorted([str(f1), str(t / "src/dir")]), "one upload lists both paths")
    check(tree[0]["remote"] == "/data/selftest_tree/inputs/tree" and tree[0]["exists"], "remote is inputs/tree")
    check(tree[0]["bytes"] == 3030 and st["upload_bytes"] == 3030, "size: the listed file + the listed folder")
    rows = (t / "stage_tree/project/configs/processing_parameters.csv").read_text()
    check(f"some_input,/data/selftest_tree/inputs/tree{f2}" in rows, "a CSV cell naming a listed file is rewritten")
    check(f"other,{t / 'src/other.txt'}" in rows, "an unlisted path is left as it was")
    plan(t / "plain/stage_tree")  # the same stage name: job.sh names its markers after it
    same = (t / "stage_tree/job.sh").read_bytes() == (t / "plain/stage_tree/job.sh").read_bytes()
    check(same, "job.sh is byte-identical to the same plan without --upload-tree")

    # 2. refusals
    for name, text in [
        ("mixed relative and absolute", f"src/x\n{t / 'src/dir'}\n"),
        ("unnormalized", f"{t}/src/../src/dir\n"),
        ("nested", f"{t / 'src/dir'}\n{f3}\n"),
    ]:
        bad = t / f"bad_{name}.txt"
        bad.write_text(text)
        check(plan(t / f"stage_bad_{name}", "--upload-tree", str(bad)).returncode != 0, f"plan refuses a {name} path")
    (t / "tree").mkdir()
    p = plan(t / "stage_bad_name", "--upload-tree", str(lst), "--upload", str(t / "tree"))
    check(p.returncode != 0, "plan refuses an --upload named tree")

    # 3. run (in process: no FSx wait, a stand-in submit, the stand-in aws on PATH)
    os.environ.update(env)
    beaker_run.FSX_WAIT_S = 0
    beaker_run.checkout_bfs2 = lambda: None
    fake = types.ModuleType("bfs2.beaker.submit")
    fake.submit_spec = lambda *_a, **_k: "fake-workload"
    sys.modules["bfs2.beaker.submit"] = fake
    beaker_run.run(types.SimpleNamespace(stage=str(t / "stage_tree")))
    base = t / "data/selftest_tree/inputs/tree"
    got = sorted(str(p.relative_to(base)) for p in base.rglob("*") if p.is_file())
    want = sorted(str(Path(str(p).lstrip("/"))) for p in (f1, f2, f3))
    check(got == want, f"run uploads exactly the listed files to inputs/tree<path> ({len(got)} files)")
    check((base / str(f1).lstrip("/")).read_bytes() == f1.read_bytes(), "a name with a space and % arrives intact")
    check(not (base / str(t / "src/other.txt").lstrip("/")).exists(), "an unlisted file is not uploaded")
    farm = t / "stage_tree/upload_tree_0"
    check(all(p.is_symlink() for p in farm.rglob("*") if not p.is_dir()), "the local farm holds only symlinks")

    # 4. a listed path that disappeared
    p = plan(t / "stage_gone", "--upload-tree", str(lst))
    f1.rename(t / "moved.tif")
    try:
        beaker_run.run(types.SimpleNamespace(stage=str(t / "stage_gone")))
        refused = False
    except SystemExit as e:
        refused = "not found here" in str(e)
    check(refused, "run refuses a list whose path is gone, before any upload")
    (t / "moved.tif").rename(f1)

    # 5. archive-relative lists on a split mount (BFS_paper_2026 = released files, the rest in _not_released)
    mount = t / "vast"
    rs = beaker_run.repro_settings
    rel_root, nr_root = mount / rs.ARCHIVE_NAME, mount / rs.NOT_RELEASED_NAME
    complete = rs.COMPLETE_IN_NOT_RELEASED[0]
    for root, path in [
        (rel_root, "FigX/split/released.txt"),
        (nr_root, "FigX/split/kept.txt"),
        (rel_root, "FigX/only_released/a.txt"),
        (nr_root, "FigX/only_kept/b.txt"),
        (rel_root, f"{complete}/c.txt"),
        (nr_root, f"{complete}/c.txt"),
        (nr_root, f"{complete}/d.txt"),
    ]:
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(path + "\n")
    os.environ["BFS_REPRO_VAST_MOUNT"] = str(mount)

    def tree(name: str, text: str):
        f = t / f"rel_{name}.txt"
        f.write_text(text)
        try:
            return beaker_run.tree_paths(f, [])
        except SystemExit as e:
            return str(e)

    got = tree("files", "FigX/split/released.txt\nFigX/split/kept.txt\n")
    want = [str(nr_root / "FigX/split/kept.txt"), str(rel_root / "FigX/split/released.txt")]
    check(not isinstance(got, str) and got[1] == want, "files of a split folder resolve to the root that holds each")
    got = tree("whole", "FigX/only_released\nFigX/only_kept\n")
    check(
        not isinstance(got, str) and got[1] == [str(nr_root / "FigX/only_kept"), str(rel_root / "FigX/only_released")],
        "a folder in one root only resolves to that root",
    )
    got = tree("complete", f"{complete}\n")
    check(
        not isinstance(got, str) and got[0] == "vast" and got[1] == [str(nr_root / complete)],
        "a folder complete in BFS_paper_2026_not_released resolves there, though both roots hold it",
    )
    got = tree("split", "FigX/split\n")
    check(
        isinstance(got, str) and "holds files in both" in got and "FigX/split" in got,
        "plan refuses a folder split between the two roots",
    )
    check(isinstance(tree("split_parent", "FigX\n"), str), "plan refuses a parent of a split folder")

    ok = sum(1 for good, _ in RESULTS if good)
    print(f"{ok}/{len(RESULTS)} checks pass")
    return 0 if ok == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
