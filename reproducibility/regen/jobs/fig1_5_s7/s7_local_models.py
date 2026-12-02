"""Point the scratch copy of a Beaker S7 run's link-model paths at the workstation's LODO models.

    python s7_local_models.py rewrite <bfs_ctc> <lodo dir> <tsv out>
    python s7_local_models.py selftest

The Beaker job of route s7_ctc runs the tracker with MODEL_DIR=/data/<run>/inputs/lodo, so every LODO sequence's
<seq>_RES/bfs_params.json records `track_link_model: /data/<run>/inputs/lodo/lodo_<dataset>.json`. That path exists
only on the job's node. compare.py report (section 3) hashes the model each rerun sequence used, so on the
workstation it stopped with FileNotFoundError on 2026-11-10 after scoring all 38 sequences. The uploaded folder is
reproducibility/ctc/models/lodo of the same commit, so `rewrite` maps each such path to <lodo dir>/<file name> in the
scratch copy that s7_score.sh made (never in the run's own copy) and lists every change in <tsv out>.

A value that is "default", or a path that exists here, is left alone. A missing path that is not under an `inputs/lodo`
folder, or whose file is not in <lodo dir>, is an error (exit 2): the report would hash the wrong model otherwise.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path


def rewrite(bfs_ctc: Path, lodo: Path, tsv: Path) -> int:
    rows, bad = [], []
    for p in sorted(bfs_ctc.glob("bfs/*/*_RES/bfs_params.json")):
        params = json.loads(p.read_text())
        m = params.get("track_link_model")
        if m in (None, "default") or Path(m).exists():
            continue
        mp = Path(m)
        local = lodo / mp.name
        if mp.parent.name != "lodo" or mp.parent.parent.name != "inputs" or not local.is_file():
            bad.append(f"{p.relative_to(bfs_ctc)}: {m}")
            continue
        params["track_link_model"] = str(local)
        p.write_text(json.dumps(params, indent=2) + "\n")
        rows.append(f"{p.relative_to(bfs_ctc)}\t{m}\t{local}")
    tsv.parent.mkdir(parents=True, exist_ok=True)
    tsv.write_text("params_file\tjob_path\tworkstation_path\n" + "".join(r + "\n" for r in rows))
    print(f"link-model paths pointed at {lodo}: {len(rows)} sequences ({tsv})")
    for b in bad:
        print(f"ERROR no workstation copy of the link model: {b}")
    return 2 if bad else 0


def selftest() -> int:
    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        lodo = t / "lodo"
        lodo.mkdir()
        (lodo / "lodo_A.json").write_text("{}")
        here = t / "here.json"
        here.write_text("{}")
        cases = {
            "A/01": "/data/s7_ctc/inputs/lodo/lodo_A.json",
            "B/01": "default",
            "C/01": str(here),
        }
        for k, v in cases.items():
            d = t / "run" / "bfs" / f"{k}_RES"
            d.mkdir(parents=True)
            (d / "bfs_params.json").write_text(json.dumps({"track_link_model": v, "x": 1}))
        rc = rewrite(t / "run", lodo, t / "out.tsv")
        got = {
            k: json.loads((t / "run" / "bfs" / f"{k}_RES" / "bfs_params.json").read_text())
            for k in cases
        }
        ok = (
            rc == 0
            and got["A/01"] == {"track_link_model": str(lodo / "lodo_A.json"), "x": 1}
            and got["B/01"]["track_link_model"] == "default"
            and got["C/01"]["track_link_model"] == str(here)
            and len((t / "out.tsv").read_text().splitlines()) == 2
        )
        d = t / "run" / "bfs" / "D/01_RES"
        d.mkdir(parents=True)
        (d / "bfs_params.json").write_text(json.dumps({"track_link_model": "/data/s7_ctc/inputs/lodo/lodo_Z.json"}))
        e = t / "run" / "bfs" / "E/01_RES"
        e.mkdir(parents=True)
        (e / "bfs_params.json").write_text(json.dumps({"track_link_model": "/data/elsewhere/lodo_A.json"}))
        ok = ok and rewrite(t / "run", lodo, t / "out2.tsv") == 2
    print("s7_local_models selftest:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    if sys.argv[1:2] == ["selftest"]:
        sys.exit(selftest())
    if len(sys.argv) == 5 and sys.argv[1] == "rewrite":
        sys.exit(rewrite(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])))
    sys.exit(__doc__)
