"""Post step of route tableS3_cases: regen_main/tables3/compare.py on the Beaker cases, unmodified, beside the published
Table S3 and the Figure 5 legend numbers.

    <figures-repo venv python> -B tables3_compare.py <run folder> <out folder>
    <figures-repo venv python> -B tables3_compare.py --local-baseline <out folder>   # republish_v5/tables3 (dry run)

<run folder> is the route's delivered local copy ({local}: tables3/<case>/, tables3/<case>.run.log, RUN_INFO.json).
compare.py is imported, not copied, and only its location constants are pointed at the Beaker run:

  * T (where it finds <case>/ and <case>.run.log) = <run folder>/tables3;
  * the code identity of the main cases: the job recorded `code_sha = image-py:<digest>`, the sha256 of the sorted
    per-file sha256 list of the image's bfs2/*.py. This script recomputes that digest from
    `git archive <release commit> bfs2` (RUN_INFO.json's release_commit, in the BFS checkout this file is in) and
    refuses to go on unless they are equal; compare.py then checks every receipt against that value, and that bfs2 was
    imported from /app/bfs2 (the image) or, for T3_5, from the uploaded 8ec5ffe75 tree under /data/<run>/inputs/.

Everything else (the self-test against the archived runs, the Table S3 rows, the 44 Figure 5 numbers, the object
diffs, determinism, the control, the review queue) is compare.py's own code. Its exit code is passed on: 0 every
compared quantity equal, 1 differences or review items (listed in <out>/compare/summary.md, differences.csv), 2 its
self-test failed. CPU only, reads the figures repo ($FIGREPO, through compare.py) and never writes outside
<out>.
"""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import subprocess
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
COMPARE = REPO / "reproducibility/regen_main/tables3/compare.py"


def git_py_digest(commit: str) -> str:
    arc = subprocess.run(["git", "-C", str(REPO), "archive", commit, "bfs2"], capture_output=True, check=True).stdout
    with tarfile.open(fileobj=io.BytesIO(arc)) as t:
        pairs = [(m.name, hashlib.sha256(t.extractfile(m).read()).hexdigest())
                 for m in t.getmembers() if m.isfile() and m.name.endswith(".py")]  # fmt: skip
    return hashlib.sha256("".join(f"{h}  {n}\n" for n, h in sorted(pairs)).encode()).hexdigest()


def load_compare():
    spec = importlib.util.spec_from_file_location("tables3_compare_impl", COMPARE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    args = sys.argv[1:]
    if len(args) == 2 and args[0] == "--local-baseline":
        out = Path(args[1])
        c = load_compare()
        sys.argv = [str(COMPARE), "--out", str(out / "compare")]
        try:
            c.main()
        except SystemExit as e:
            return int(e.code or 0)
        return 0
    if len(args) != 2:
        raise SystemExit(__doc__)
    run, out = Path(args[0]), Path(args[1])
    info = json.loads((run / "RUN_INFO.json").read_text())
    commit, run_name = info["release_commit"], info["run"]
    receipts = {p.parent.name: json.loads(p.read_text()) for p in (run / "tables3").glob("T3_*/run_receipt.json")}
    image_codes = {r["code_sha"] for r in receipts.values() if str(r.get("code_sha", "")).startswith("image-py:")}
    if len(image_codes) != 1:
        raise SystemExit(f"expected one image code identity in the receipts, found {image_codes}")
    image_code = image_codes.pop()
    want = git_py_digest(commit)
    identity = {"release": info.get("release"), "release_commit": commit, "image": info.get("image"),
                "git_archive_py_digest": want, "receipts_py_digest": image_code.split(":", 1)[1]}  # fmt: skip
    identity["equal"] = identity["git_archive_py_digest"] == identity["receipts_py_digest"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "code_identity.json").write_text(json.dumps(identity, indent=1) + "\n")
    print(json.dumps(identity, indent=1))
    if not identity["equal"]:
        raise SystemExit(f"the image's bfs2 is not git archive {commit} bfs2; not comparing")

    c = load_compare()
    c.T = run / "tables3"
    old_main = c.MAIN_SHA
    for spec in c.CASES.values():
        if spec["code"] == old_main:
            spec["code"] = image_code
    c.MAIN_SHA = image_code
    c.TREES = {image_code: "/app/bfs2/", c.FIG5_SHA: f"/data/{run_name}/inputs/tree_8ec5ffe75/bfs2/"}
    sys.argv = [str(COMPARE), "--out", str(out / "compare")]
    try:
        c.main()
        rc = 0
    except SystemExit as e:
        rc = int(e.code or 0)
    table = out / "compare/table_S3_main.csv"
    if table.exists():  # compare.py labels rerun rows with the commit it was written for
        label = f"BFS {info.get('release')} Beaker rerun ({commit[:9]})"
        table.write_text(table.read_text().replace("BFS main df2b8ce56 rerun", label))
    return rc


if __name__ == "__main__":
    sys.exit(main())
