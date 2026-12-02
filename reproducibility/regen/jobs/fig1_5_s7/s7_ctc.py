"""Supplementary Figure S7 (BFS tracking of the 38 CTC sequences) inside a Beaker job: the input check before, the
hand-off of the results after `run_bfs.sh ctc` (route s7_ctc in ../../routes/fig1_5_s7.yaml, script s7_ctc.sh).

    python s7_ctc.py check     # every input file of the 38 sequences against data_manifest.sha256; link models
    python s7_ctc.py collect   # copy the tracking results (not the staged inputs) into $PROJ/s7/

`check` is regen_main/s7/run_s7.py's preflight input check with the job's paths: the uploaded dataset folders
($DATA/inputs/<dataset>/) are put under $JOB/ctc/{training,dev,heldout,tric}/ (symlinks; nothing is copied), and
every file of <seq>/, <seq>_GT/ and <seq>_ST/ of each of the 38 sequences must equal the package's manifest
(reproducibility/ctc/data_manifest.sha256, uploaded), with no file missing or extra. The link models are checked
by run_bfs.sh itself (datasets.csv sha256 column).

`collect` copies, for each sequence, <seq>_RES/ (the CTC result the scorer reads: mask*.tif, res_track.txt,
run_config.json, bfs_params.json) and <seq>_RES_bfs_app/ without its images/ and masks/ (the staged copies of the
public inputs; tracked/ and the BFS reports stay), plus timings.csv and the per-sequence logs, into
$PROJ/s7/bfs_ctc/ with the local rerun's layout (republish_v5/s7/bfs_ctc), and writes $PROJ/s7/receipts/.
The staged inputs ($JOB/s7work/bfs_ctc/{images,detections}) stay on the node's disk, which the job deletes.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DATA = Path(os.environ.get("DATA", "/data/s7_ctc"))
JOB = Path(os.environ.get("JOB", "/tmp/bfs_job"))
PROJ = Path(os.environ.get("PROJ", "/tmp/bfs_job/project"))
INPUTS = DATA / "inputs"
ROOTS = JOB / "ctc"  # DATA_ROOT for run_bfs.sh: training/ dev/ heldout/ (+ tric/ = TRIC_ROOT)
WORK = JOB / "s7work"  # OUT for run_bfs.sh: OUT_CTC = WORK/bfs_ctc
S7 = PROJ / "s7"


def sha256(p: Path) -> str:
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sequences() -> list[dict]:
    with open(INPUTS / "datasets.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    rows = [r for r in rows if r["in_38_table"] == "true"]
    assert len(rows) == 38, f"datasets.csv lists {len(rows)} sequences in the 38-row table"
    return rows


def root_of(r: dict) -> Path:
    return ROOTS / ("tric" if r["dataset"] == "Fluo-N3DL-TRIC" else r["split_folder"])


def check() -> int:
    rows = sequences()
    for r in rows:  # the CTC roots run_bfs.sh expects, over the uploaded dataset folders
        link = root_of(r) / r["dataset"]
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.exists():
            link.symlink_to(INPUTS / r["dataset"], target_is_directory=True)
    manifest = {}
    for line in (INPUTS / "data_manifest.sha256").read_text().splitlines():
        digest, key = line.split(maxsplit=1)
        manifest[key.strip()] = digest
    per_seq, todo = [], []
    for r in rows:
        ds, seq, split = r["dataset"], r["seq"], r["split_folder"]
        base = INPUTS / ds
        prefixes = [f"{split}/{ds}/{seq}{s}/" for s in ("", "_GT", "_ST")]
        expected = {k: v for k, v in manifest.items() if k.startswith(tuple(prefixes))}
        on_disk = {f"{split}/{ds}/{p.relative_to(base).as_posix()}": p for s in ("", "_GT", "_ST")
                   if (base / f"{seq}{s}").is_dir() for p in (base / f"{seq}{s}").rglob("*") if p.is_file()}  # fmt: skip
        per_seq.append(dict(dataset=ds, seq=seq, manifest_files=len(expected), disk_files=len(on_disk),
                            missing=sorted(set(expected) - set(on_disk))[:20],
                            extra=sorted(set(on_disk) - set(expected))[:20]))  # fmt: skip
        todo += [(len(per_seq) - 1, k, on_disk[k], expected[k]) for k in sorted(expected) if k in on_disk]
    t0 = time.time()
    with ThreadPoolExecutor(16) as pool:
        digests = list(pool.map(lambda t: sha256(t[2]), todo))
    for (i, key, _, want), got in zip(todo, digests, strict=True):
        if got != want:
            per_seq[i].setdefault("mismatches", []).append(key)
    ok = all(not s["missing"] and not s["extra"] and not s.get("mismatches") for s in per_seq)
    report = dict(time=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), ok=ok, files_hashed=len(todo),
                  bytes_hashed=sum(t[2].stat().st_size for t in todo), seconds=round(time.time() - t0, 1),
                  manifest_sha256=sha256(INPUTS / "data_manifest.sha256"),
                  datasets_csv_sha256=sha256(INPUTS / "datasets.csv"), sequences=per_seq)  # fmt: skip
    (S7 / "receipts").mkdir(parents=True, exist_ok=True)
    (S7 / "receipts/input_check.json").write_text(json.dumps(report, indent=1) + "\n")
    print(f"input check: {len(todo)} files of 38 sequences, ok={ok} ({report['seconds']} s)", flush=True)
    for s in per_seq:
        if s["missing"] or s["extra"] or s.get("mismatches"):
            print("  BAD", s, flush=True)
    return 0 if ok else 1


def env_probe() -> dict:
    code = ("import sys, json, importlib.metadata as m; import bfs2\n"
            "def v(p):\n    try: return m.version(p)\n    except Exception: return None\n"
            "print(json.dumps({'bfs2_file': bfs2.__file__, 'bfs2_version': getattr(bfs2, '__version__', None), "
            "'python': sys.version.split()[0], 'executable': sys.executable, 'packages': {p: v(p) for p in "
            "('numpy','pandas','scipy','tifffile','scikit-image','networkx','numba','torch')}}))")  # fmt: skip
    out = subprocess.run([sys.executable, "-c", code], cwd=JOB / "tree", capture_output=True, text=True,
                         env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})  # fmt: skip
    return json.loads(out.stdout.strip().splitlines()[-1]) if out.returncode == 0 else {"error": out.stderr[-2000:]}


def collect() -> int:
    src, dst = WORK / "bfs_ctc", S7 / "bfs_ctc"
    dst.mkdir(parents=True, exist_ok=True)
    summary, problems = [], []
    for r in sequences():
        ds, seq = r["dataset"], r["seq"]
        res, app = src / "bfs" / ds / f"{seq}_RES", src / "bfs" / ds / f"{seq}_RES_bfs_app"
        n_in = len(list((src / "detections" / ds / seq).glob("*.tif")))
        n_masks = len(list(res.glob("mask*.tif")))
        if res.is_dir():
            shutil.copytree(res, dst / "bfs" / ds / f"{seq}_RES")
        if app.is_dir():
            shutil.copytree(app, dst / "bfs" / ds / f"{seq}_RES_bfs_app", ignore=_staged_inputs(app))
        row = dict(dataset=ds, seq=seq, frames=n_in, masks=n_masks, res_track=(res / "res_track.txt").exists(),
                   run_config=(res / "run_config.json").exists(), bfs_params=(res / "bfs_params.json").exists())  # fmt: skip
        row["ok"] = bool(n_in and n_masks == n_in and row["res_track"] and row["run_config"] and row["bfs_params"])
        summary.append(row)
        if not row["ok"]:
            problems.append(f"{ds} {seq}")
    for name in ("timings.csv",):
        if (src / name).exists():
            shutil.copy2(src / name, dst / name)
    for log in sorted(WORK.glob("bfs_ctc.*.log")):
        shutil.copy2(log, S7 / log.name)
    (S7 / "receipts").mkdir(parents=True, exist_ok=True)
    (S7 / "receipts/track_summary.json").write_text(json.dumps(dict(
        time=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), problems=problems, sequences=summary,
        environment=env_probe(), host=platform.node(), cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        harness_sha256=sha256(JOB / "tree/scripts/benchmark_ctc_tracking.py"),
        run_bfs_sh_sha256=sha256(INPUTS / "run_bfs.sh")), indent=1) + "\n")  # fmt: skip
    print(f"collected {len(summary) - len(problems)}/38 complete sequences; problems: {problems}", flush=True)
    return 0 if not problems else 1


def _staged_inputs(app: Path):
    def ignore(folder, names):
        return [n for n in names if Path(folder) == app and n in ("images", "masks")]

    return ignore


if __name__ == "__main__":
    if sys.argv[1:] == ["check"]:
        sys.exit(check())
    if sys.argv[1:] == ["collect"]:
        sys.exit(collect())
    raise SystemExit(__doc__)
