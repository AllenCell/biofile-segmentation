"""Score the S7 rerun the way S7 was scored, and put every number beside the published S7 value.

Run with the S7 scorer env (py-ctcmetrics 1.3.3, pandas 2.3.3), from this folder:

    PY=$BFS_REPRO_ENV_BFS2/bin/python DATA_ROOT=<the public CTC training data, ctc/run_bfs.sh's layout>
    $PY -I compare.py score     # the 4 commands of `score.sh --dry-run bfs ctc`, through guard.py   (~48 min, CPU)
    $PY -I compare.py report    # rerun vs published S7, written to compare/                       (a few min, CPU)
    $PY -I compare.py dryrun    # print the score commands

Scoring: py-ctcmetrics 1.3.3 through the harness's `score` (one call per CTC root, --threads 3), exactly the
commands the reproduction package's score.sh issues. All 38 sequences are scored fresh. S7 itself scored PSC 01
fresh and reused the previous run's scores for the 37 sequences whose outputs were byte-identical; those 37 rows
went through one pandas CSV round trip, which moves some floats by 1 ulp. The report therefore tests every row
both as written and after that same round trip, and classifies each cell:

  EXACT  same value (as text, or as the same double)
  ULP    within 4 ulp: CSV float formatting only, not a tracking difference (listed, never hidden)
  DIFF   anything else; every one is listed in report.txt and compare/score_cells.csv

report also checks, per sequence: the result masks and res_track.txt byte for byte against the original S7 run
(and the original run against S7's hash_receipts.json.gz); bfs_params.json and run_config.json against the S7 run
(settings hash computed as the figures repo's audit does); every input file the tracker read (prepared detections
and images) against the package's data_manifest.sha256, for the rerun and for the original run. It rebuilds the
S7 tables with the package's build_tables.py from the rerun scores plus the published HOCT/TRIF scores, and as a
control from the original S7 scores, which must reproduce the figures repo's tables exactly.

Options for checking compare.py itself without a rerun: --rerun <dir> compares another run folder (the original
S7 run gives IDENTICAL; /mnt/d/BFS_tracking_figure/repro_main_d41/ctc_lodo_cpu must flag PSC 01 only),
--out <dir> picks the output folder, --inputs none|DATASET:SEQ... limits the input-file hashing (default all).
"""

import argparse
import csv
import gzip
import hashlib
import importlib.metadata as md
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import pandas as pd

S7 = Path(__file__).resolve().parent
# the BFS checkout whose harness scores (BFS_TREE, ctc/run_bfs.sh's name: s7_score.sh runs a copy of this file
# elsewhere and sets it; else the checkout this file is in), and the guide's CTC package in it
TREE = Path(os.environ.get("BFS_TREE") or Path(__file__).resolve().parents[3])
PACK = TREE / "reproducibility/ctc"
sys.path.insert(0, str(TREE / "reproducibility/common"))
import repro_settings  # noqa: E402  (the guide's settings; repro_settings.resolve: a recorded path's archive copy)

# the published S7 run and the archived HOCT and TRIF runs (D:\\ and F:\\BFS_tracking_figure), in the VAST archive
ORIG = repro_settings.resolve("/mnt/d/BFS_tracking_figure/supp7_validation_20261022/bfs_ctc")
FIG = repro_settings.figrepo() / "data/ctc_review_2026-10-22_current"
DATA_ROOT = os.environ.get("DATA_ROOT", "")  # the public CTC training data (score needs it)
TRIC_ROOT = str(repro_settings.vast("CTC_Tracking_Data/BFS_tracking_figure/CTC/heldout"))
F, D = "/mnt/f/BFS_tracking_figure", "/mnt/d/BFS_tracking_figure"
HOCT_DIRS = [str(repro_settings.resolve(f"{F}/{x}")) for x in ("final/hoct", "dev2d/hoct", "final_heldout/hoct_clean")]
TRIF = [
    "--trif-bfs",
    str(repro_settings.resolve(f"{D}/trif_compact/out/bfs/scores.csv")),
    "--trif-hoct",
    str(repro_settings.resolve(f"{D}/trif_compact/out/hoct/scores.csv")),
]
RECEIPTS = S7 / "receipts"
HASH_CACHE = RECEIPTS / "hash_cache.json.gz"
PARTS = ("training", "dev", "heldout", "tric")
FIG_PINS = {
    "paired_scores.csv": "2ddaa6b1cf96dc7ff002d55766d1dd355125f83b52250295dad7139beed71118",
    "metric_summary.csv": "b8fe27d0414de0dc704a67e36e66c07394c364c1daf2df2dbbc199c9884aef97",
    "sequence_validation.csv": "cc2bedf996ca10a71c1895221bbda608a08b27fc833bdf433b7ddcb6bb61dcc7",
    "hash_receipts.json.gz": "e232c2687c4a7540c097e2564c9acbe8bdb3115590fd0c19610173ab55c683fe",
}
METRICS9 = ["OP_CLB(0)", "LNK", "BIO(0)", "CT", "TF", "BC(0)", "CCA", "TRA", "DET"]
ULP_TOL = 4


def say(*parts) -> None:
    print(datetime.now().strftime("%H:%M:%S"), *parts, flush=True)


def require_scorer_env() -> None:
    have = {p: md.version(p) for p in ("py-ctcmetrics", "pandas")}
    if have != {"py-ctcmetrics": "1.3.3", "pandas": "2.3.3"}:
        sys.exit(
            f"compare.py needs the S7 scorer env (py-ctcmetrics 1.3.3, pandas 2.3.3); this python has {have}"
        )


# ---------------------------------------------------------------- hashing (cache shared with run_s7.py)
_lock = threading.Lock()
_cache: dict[str, str] | None = None


def _cache_get() -> dict[str, str]:
    global _cache
    if _cache is None:
        _cache = (
            json.loads(gzip.decompress(HASH_CACHE.read_bytes()))
            if HASH_CACHE.exists()
            else {}
        )
    return _cache


def _cache_save() -> None:
    RECEIPTS.mkdir(parents=True, exist_ok=True)
    tmp = HASH_CACHE.with_suffix(f".{os.getpid()}.tmp")
    with _lock:
        tmp.write_bytes(gzip.compress(json.dumps(_cache_get()).encode()))
    os.replace(tmp, HASH_CACHE)


def sha256(path: Path) -> str:
    st = path.stat()
    key = f"{st.st_dev}:{st.st_ino}:{st.st_size}:{st.st_mtime_ns}"
    with _lock:
        hit = _cache_get().get(key)
    if hit:
        return hit
    with open(path, "rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    with _lock:
        _cache_get()[key] = digest
    return digest


def hash_many(paths: list[Path]) -> list[str]:
    with ThreadPoolExecutor(8) as pool:
        out = list(pool.map(sha256, paths))
    _cache_save()
    return out


# ---------------------------------------------------------------- score
def score_commands(py: str) -> list[tuple[str, str]]:
    env = {
        **os.environ,
        "DATA_ROOT": DATA_ROOT or sys.exit("set DATA_ROOT to the public CTC training data (ctc/run_bfs.sh)"),
        "TRIC_ROOT": TRIC_ROOT,
        "OUT": str(S7),
        "BFS_TREE": str(TREE),
        "PY": py,
        "THREADS": "3",
    }
    raw = subprocess.run(
        ["bash", str(PACK / "score.sh"), "--dry-run", "bfs", "ctc"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    assert raw[0] == f"# cd {TREE}" and len(raw) == 5, raw
    needle = f"{py} scripts/benchmark_ctc_tracking.py score "
    jobs = []
    for line in raw[1:]:
        name = re.search(r"/scores_(\w+)\.csv$", line).group(1)
        assert (
            line.startswith(needle)
            and line.count(needle) == 1
            and f"--out {S7}/bfs_ctc " in line
        ), line
        receipt = RECEIPTS / f"score.{name}.jsonl"
        jobs.append(
            (
                name,
                line.replace(
                    needle,
                    f"{py} {S7 / 'guard.py'} {TREE} {receipt} scripts/benchmark_ctc_tracking.py score ",
                    1,
                ),
            )
        )
    assert [j[0] for j in jobs] == list(PARTS), jobs
    return jobs


def expected_sequences() -> set[tuple[str, str]]:
    rows = csv.DictReader(open(PACK / "datasets.csv", encoding="utf-8"))
    return {(r["dataset"], r["seq"]) for r in rows if r["in_38_table"] == "true"}


def read_scores(folder: Path, dtype=None) -> pd.DataFrame:
    frames = [
        pd.read_csv(
            folder / f"scores_{p}.csv",
            dtype=dtype or {"sequence": str},
            keep_default_na=dtype is None,
            float_precision="round_trip" if dtype is None else None,
        )
        for p in PARTS
    ]
    return pd.concat(frames, ignore_index=True)


def cmd_score(rescore: bool) -> int:
    require_scorer_env()
    out = S7 / "bfs_ctc"
    if (S7 / "score.done").exists() and not rescore:
        say("score.done exists; nothing to do (--rescore to score again)")
        return 0
    (out / "scores.csv").unlink(
        missing_ok=True
    )  # a partial file from an interrupted call
    jobs = score_commands(sys.executable)
    (S7 / "commands").mkdir(exist_ok=True)
    (S7 / "commands/score_commands.txt").write_text(
        "\n".join(j[1] for j in jobs) + "\n"
    )
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    for name, cmd in jobs:
        say(f"scoring {name}: {cmd}")
        with open(S7 / f"score_{name}.log", "w") as log:
            rc = subprocess.run(
                ["bash", "-c", cmd],
                cwd=TREE,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
            ).returncode
        if rc:
            say(f"score {name} FAILED rc={rc}; see {S7 / f'score_{name}.log'}")
            return 1
    scores = read_scores(out)
    keys = set(zip(scores.dataset, scores.sequence, strict=True))
    problems = []
    if len(scores) != 38 or keys != expected_sequences():
        problems.append(
            f"{len(scores)} rows; missing {sorted(expected_sequences() - keys)}"
        )
    if not scores.Valid.eq(1).all():
        problems.append(
            f"Valid != 1: {scores.loc[~scores.Valid.eq(1), ['dataset', 'sequence']].values.tolist()}"
        )
    (RECEIPTS / "score_summary.json").write_text(
        json.dumps(
            {
                "time": datetime.now().isoformat(timespec="seconds"),
                "python": sys.executable,
                "py_ctcmetrics": md.version("py-ctcmetrics"),
                "pandas": md.version("pandas"),
                "problems": problems,
                "files": {
                    f"scores_{p}.csv": sha256(out / f"scores_{p}.csv") for p in PARTS
                },
            },
            indent=1,
        )
    )
    if problems:
        say("SCORING INCOMPLETE:", problems)
        return 1
    (S7 / "score.done").write_text(datetime.now().isoformat(timespec="seconds") + "\n")
    say("scored 38/38 sequences, all Valid")
    return 0


# ---------------------------------------------------------------- report helpers
def ulps(a: float, b: float) -> float:
    return 0.0 if a == b else abs(a - b) / math.ulp(max(abs(a), abs(b)))


def classify(a: str, b: str) -> tuple[str, float]:
    """Status of one score cell given its two CSV texts (published, rerun)."""
    if a == b:
        return "EXACT", 0.0
    try:
        x, y = float(a) if a else math.nan, float(b) if b else math.nan
    except ValueError:
        return "DIFF", math.nan
    if math.isnan(x) and math.isnan(y):
        return "EXACT", 0.0
    if math.isnan(x) or math.isnan(y):
        return "DIFF", math.nan
    u = ulps(x, y)
    return ("EXACT" if u == 0 else "ULP" if u <= ULP_TOL else "DIFF"), u


def roundtrip_text(folder: Path) -> pd.DataFrame:
    """The rerun's score rows after the S7 scorer's own pandas round trip (read_csv -> to_csv), as text."""
    frames = []
    for p in PARTS:
        buf = io.StringIO()
        pd.read_csv(folder / f"scores_{p}.csv", dtype={"sequence": str}).to_csv(
            buf, index=False
        )
        frames.append(
            pd.read_csv(io.StringIO(buf.getvalue()), dtype=str, keep_default_na=False)
        )
    return pd.concat(frames, ignore_index=True)


def lineage_summary(path: Path) -> dict:
    rows = (
        [line.split() for line in path.read_text().splitlines() if line.strip()]
        if path.exists()
        else []
    )
    parents = [r[3] for r in rows if r[3] != "0"]
    return {
        "tracks": len(rows),
        "daughters": len(parents),
        "dividing_parents": len(set(parents)),
    }


def settings_view(params: dict, model_sha: str) -> dict:
    p = dict(params)
    p.pop("track_intensity_image_folder", None)
    p["track_link_model"] = model_sha
    return p


def frame_index(name: str) -> int:
    return int(re.findall(r"\d+", Path(name).stem)[-1])


def run_build_tables(bfs_dir: Path, out: Path) -> str:
    cmd = [
        sys.executable,
        "-I",
        "build_tables.py",
        "--bfs-dir",
        str(bfs_dir),
        "--hoct-dir",
        *HOCT_DIRS,
        *TRIF,
        "--out",
        str(out),
    ]
    res = subprocess.run(cmd, cwd=PACK, capture_output=True, text=True)
    if res.returncode:
        raise RuntimeError(
            f"build_tables.py failed on {bfs_dir}:\n{res.stdout}\n{res.stderr}"
        )
    return res.stdout


def table_cells(built: Path, tag: str) -> list[dict]:
    """Every cell of build_tables output that differs from the figures repo's S7 table (compare_s7_tables.py rules)."""
    diffs = []
    pairs = (
        ("ctc_paired_scores.csv", "paired_scores.csv", ["dataset", "sequence"]),
        ("ctc_metric_summary.csv", "metric_summary.csv", ["group", "metric"]),
    )
    for mine, theirs, keys in pairs:
        a = pd.read_csv(built / mine, dtype={"sequence": str})
        b = pd.read_csv(FIG / theirs, dtype={"sequence": str})
        if "sequence" in keys:
            for t in (a, b):
                t["sequence"] = t.sequence.astype(int)
        a, b = a.set_index(keys), b.set_index(keys)
        for key in sorted(set(a.index) ^ set(b.index)):
            diffs.append(
                {
                    "run": tag,
                    "table": theirs,
                    "key": str(key),
                    "column": "<row>",
                    "S7": key in b.index,
                    "rerun": key in a.index,
                    "abs_diff": math.nan,
                }
            )
        for key in sorted(set(a.index) & set(b.index)):
            for col in [c for c in b.columns if c in a.columns]:
                x, y = b.at[key, col], a.at[key, col]
                if isinstance(x, float) or isinstance(y, float):
                    if pd.isna(x) and pd.isna(y):
                        continue
                    d = abs(float(x) - float(y))
                    if not (d <= 1e-12):
                        diffs.append(
                            {
                                "run": tag,
                                "table": theirs,
                                "key": str(key),
                                "column": col,
                                "S7": x,
                                "rerun": y,
                                "abs_diff": d,
                            }
                        )
                elif str(x) != str(y):
                    diffs.append(
                        {
                            "run": tag,
                            "table": theirs,
                            "key": str(key),
                            "column": col,
                            "S7": x,
                            "rerun": y,
                            "abs_diff": math.nan,
                        }
                    )
    return diffs


# ---------------------------------------------------------------- report
def cmd_report(rerun: Path, out: Path, input_seqs: list[str]) -> int:
    skip_inputs = input_seqs == ["none"]
    input_subset = (
        None
        if input_seqs == ["all"] or skip_inputs
        else {tuple(x.split(":")) for x in input_seqs}
    )
    require_scorer_env()
    lines: list[str] = []

    def w(text=""):
        lines.append(text)
        print(text, flush=True)

    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    w(f"S7 rerun comparison  {datetime.now().isoformat(timespec='seconds')}")
    w(f"rerun:     {rerun}")
    w(f"published: {ORIG} (S7 run, BFS 2f8bea617) and {FIG}")

    # -- 1. the published references are the published ones
    w("\n== 1. published S7 references")
    ref_bad = []
    for name, want in FIG_PINS.items():
        got = sha256(FIG / name)
        if got != want:
            ref_bad.append(f"{FIG / name}: {got} != pinned {want}")
    audit = json.loads((FIG / "source_audit.json").read_text())["validation"][
        "source_scores"
    ]
    for name, want in audit.items():
        a, b = sha256(ORIG / name), sha256(FIG / "source_scores" / name)
        if not a == b == want:
            ref_bad.append(f"{name}: D: run {a}, figures repo {b}, source_audit {want}")
    w(
        "\n".join(ref_bad)
        if ref_bad
        else "OK: figures-repo tables pinned; S7 score files on D: == figures repo == source_audit.json"
    )
    missing = [
        f"scores_{p}.csv" for p in PARTS if not (rerun / f"scores_{p}.csv").exists()
    ]
    if ref_bad or missing:
        w(
            f"ABORT: {'reference files changed' if ref_bad else ''} {'rerun scores missing: ' + str(missing) if missing else ''}"
        )
        (out / "report.txt").write_text("\n".join(lines) + "\n")
        return 2

    seqs = sorted(expected_sequences())
    receipts = {
        (r["dataset"], r["sequence"]): r
        for r in json.loads(
            gzip.decompress((FIG / "hash_receipts.json.gz").read_bytes())
        )
    }
    validation = {
        (r["dataset"], r["sequence"].zfill(2)): r
        for r in csv.DictReader(open(FIG / "sequence_validation.csv", encoding="utf-8"))
    }

    # -- 2. result files byte for byte
    w("\n== 2. tracking outputs (mask*.tif + res_track.txt) vs the S7 run")
    out_rows = []
    for ds, seq in seqs:
        new, old = rerun / "bfs" / ds / f"{seq}_RES", ORIG / "bfs" / ds / f"{seq}_RES"
        names_new = sorted(p.name for p in new.glob("mask*.tif")) + (
            ["res_track.txt"] if (new / "res_track.txt").exists() else []
        )
        names_old = sorted(p.name for p in old.glob("mask*.tif")) + ["res_track.txt"]
        hn = dict(zip(names_new, hash_many([new / n for n in names_new]), strict=True))
        ho = dict(zip(names_old, hash_many([old / n for n in names_old]), strict=True))
        differ = sorted(
            n for n in set(names_new) | set(names_old) if hn.get(n) != ho.get(n)
        )
        rec = receipts[(ds, seq)]["output_hashes"]
        ln, lo = (
            lineage_summary(new / "res_track.txt"),
            lineage_summary(old / "res_track.txt"),
        )
        out_rows.append(
            {
                "dataset": ds,
                "sequence": seq,
                "files_rerun": len(names_new),
                "files_S7": len(names_old),
                "files_differ": len(differ),
                "outputs_identical": not differ,
                "lineage_identical": hn.get("res_track.txt") == ho.get("res_track.txt"),
                "S7_run_matches_its_receipt": ho == rec,
                "tracks_S7": lo["tracks"],
                "tracks_rerun": ln["tracks"],
                "daughters_S7": lo["daughters"],
                "daughters_rerun": ln["daughters"],
                "first_differing": ";".join(differ[:5]),
            }
        )
    outputs = pd.DataFrame(out_rows)
    outputs.to_csv(out / "outputs_identity.csv", index=False)
    n_same = int(outputs.outputs_identical.sum())
    w(
        f"{n_same}/38 sequences byte-identical to the S7 run; S7 run unchanged since its receipt: "
        f"{int(outputs.S7_run_matches_its_receipt.sum())}/38"
    )
    for r in outputs[~outputs.outputs_identical].itertuples():
        w(
            f"  DIFFERS {r.dataset} {r.sequence}: {r.files_differ} of {r.files_S7} files, lineage "
            f"{'same' if r.lineage_identical else 'CHANGED'}, tracks {r.tracks_S7}->{r.tracks_rerun}, "
            f"daughters {r.daughters_S7}->{r.daughters_rerun}"
        )
    for r in outputs[~outputs.S7_run_matches_its_receipt].itertuples():
        w(
            f"  WARNING S7 run folder no longer matches hash_receipts.json.gz: {r.dataset} {r.sequence}"
        )

    # -- 3. settings
    w("\n== 3. settings (bfs_params.json, run_config.json) vs the S7 run")
    set_rows, key_diffs = [], {}
    for ds, seq in seqs:
        new, old = rerun / "bfs" / ds / f"{seq}_RES", ORIG / "bfs" / ds / f"{seq}_RES"
        pn, po = (json.loads((p / "bfs_params.json").read_text()) for p in (new, old))
        mn = pn.get("track_link_model")
        model_new = (
            sha256(TREE / "bfs2/tracking/models/tracking_scorer.json")
            if mn == "default"
            else sha256(Path(mn))
        )
        vn, vo = (
            settings_view(pn, model_new),
            settings_view(po, validation[(ds, seq)]["model_sha256"]),
        )
        settings_sha = hashlib.sha256(
            json.dumps(
                {k: v for k, v in vn.items() if k != "track_link_model"}, sort_keys=True
            ).encode()
        ).hexdigest()
        for k in sorted(set(vn) | set(vo)):
            if vn.get(k, "<absent>") != vo.get(k, "<absent>"):
                d = key_diffs.setdefault(
                    k,
                    {
                        "S7": vo.get(k, "<absent>"),
                        "rerun": vn.get(k, "<absent>"),
                        "sequences": [],
                    },
                )
                d["sequences"].append(f"{ds}/{seq}")
        cn, co = (json.loads((p / "run_config.json").read_text()) for p in (new, old))
        set_rows.append(
            {
                "dataset": ds,
                "sequence": seq,
                "settings_sha256_rerun": settings_sha,
                "settings_sha256_S7": validation[(ds, seq)]["settings_sha256"],
                "settings_match_S7": settings_sha
                == validation[(ds, seq)]["settings_sha256"],
                "model_match_S7": model_new == validation[(ds, seq)]["model_sha256"],
                "run_config_identical": cn == co,
                "run_config_sha256_match_S7": sha256(new / "run_config.json")
                == validation[(ds, seq)]["config_sha256"],
            }
        )
    settings = pd.DataFrame(set_rows)
    settings.to_csv(out / "settings_per_sequence.csv", index=False)
    pd.DataFrame(
        [
            {
                "key": k,
                "S7": v["S7"],
                "rerun": v["rerun"],
                "n_sequences": len(v["sequences"]),
                "tracking_key": k.startswith(("track_", "voxel_")),
                "sequences": " ".join(v["sequences"]),
            }
            for k, v in sorted(key_diffs.items())
        ]
    ).to_csv(out / "settings_key_diffs.csv", index=False)
    w(
        f"settings hash == S7 (figures-repo audit rule): {int(settings.settings_match_S7.sum())}/38; "
        f"link model hash == S7: {int(settings.model_match_S7.sum())}/38; run_config.json identical: "
        f"{int(settings.run_config_identical.sum())}/38"
    )
    for k, v in sorted(
        key_diffs.items(),
        key=lambda kv: (not kv[0].startswith(("track_", "voxel_")), kv[0]),
    ):
        tag = "TRACKING " if k.startswith(("track_", "voxel_")) else ""
        w(
            f"  {tag}{k}: S7 {v['S7']!r} -> rerun {v['rerun']!r} ({len(v['sequences'])} sequences)"
        )

    # -- 4. inputs the tracker actually read
    w(
        "\n== 4. inputs as fed to the tracker (prepared detections + images) vs data_manifest.sha256"
    )
    if skip_inputs:
        w("skipped (--inputs none)")
    else:
        manifest = dict(
            (ln.split(maxsplit=1)[1].strip(), ln.split(maxsplit=1)[0])
            for ln in (PACK / "data_manifest.sha256").read_text().splitlines()
        )
        rows = {
            (r["dataset"], r["seq"]): r
            for r in csv.DictReader(open(PACK / "datasets.csv", encoding="utf-8"))
        }
        in_rows = []
        for ds, seq in [k for k in seqs if input_subset is None or k in input_subset]:
            split = rows[(ds, seq)]["split_folder"]
            cfg = json.loads(
                (ORIG / "bfs" / ds / f"{seq}_RES" / "run_config.json").read_text()
            )
            det_sub = {"st": f"{seq}_ST/SEG", "tra": f"{seq}_GT/TRA"}[cfg["detections"]]
            for kind, sub in (("detections", det_sub), ("images", seq)):
                src = {}
                for key in manifest:
                    if (
                        key.startswith(f"{split}/{ds}/{sub}/")
                        and key.endswith(".tif")
                        and key.count("/") == 3 + sub.count("/")
                    ):
                        src[frame_index(key)] = manifest[key]
                for tag, run in (("rerun", rerun), ("S7", ORIG)):
                    files = sorted((run / kind / ds / seq).glob("*.tif"))
                    got = hash_many(files)
                    bad = [
                        f.name
                        for f, h in zip(files, got, strict=True)
                        if src.get(frame_index(f.name)) != h
                    ]
                    in_rows.append(
                        {
                            "dataset": ds,
                            "sequence": seq,
                            "kind": kind,
                            "run": tag,
                            "files": len(files),
                            "mismatches": len(bad),
                            "first_mismatch": ";".join(bad[:3]),
                        }
                    )
        inputs = pd.DataFrame(in_rows)
        inputs.to_csv(out / "inputs_as_fed.csv", index=False)
        piv = inputs.pivot_table(
            index=["dataset", "sequence", "kind"], columns="run", values="files"
        )
        same_counts = bool((piv["rerun"] == piv["S7"]).all())
        w(
            f"files checked: rerun {int(inputs[inputs.run == 'rerun'].files.sum())}, S7 run "
            f"{int(inputs[inputs.run == 'S7'].files.sum())}; mismatches: rerun {int(inputs[inputs.run == 'rerun'].mismatches.sum())}, "
            f"S7 run {int(inputs[inputs.run == 'S7'].mismatches.sum())}; same frame counts: {same_counts}"
        )
        for r in inputs[inputs.mismatches > 0].itertuples():
            w(
                f"  INPUT MISMATCH {r.run} {r.dataset} {r.sequence} {r.kind}: {r.mismatches} files ({r.first_mismatch})"
            )

    # -- 5. score cells
    w("\n== 5. py-ctcmetrics scores, every column, rerun vs S7 (scores_*.csv)")
    pub = read_scores(ORIG, dtype=str).set_index(["dataset", "sequence"])
    new_raw = read_scores(rerun, dtype=str).set_index(["dataset", "sequence"])
    new_rt = roundtrip_text(rerun).set_index(["dataset", "sequence"])
    cols = [c for c in pub.columns if c != "method"]
    if set(cols) - set(new_raw.columns):
        w(f"  rerun lacks columns {sorted(set(cols) - set(new_raw.columns))}")
    cells, row_rows = [], []
    for key in seqs:
        if key not in new_raw.index:
            w(f"  MISSING score row {key}")
            continue
        raw_eq = all(
            pub.at[key, c] == new_raw.at[key, c] for c in cols if c in new_raw.columns
        )
        rt_eq = all(
            pub.at[key, c] == new_rt.at[key, c] for c in cols if c in new_rt.columns
        )
        worst = "EXACT"
        for c in cols:
            a = pub.at[key, c]
            b = new_raw.at[key, c] if c in new_raw.columns else ""
            b_rt = new_rt.at[key, c] if c in new_rt.columns else ""
            status, u = classify(a, b)
            if status == "DIFF" and b_rt == a:
                status = "ULP"  # equal after S7's own pandas round trip: float formatting only
            worst = max(worst, status, key=["EXACT", "ULP", "DIFF"].index)
            if status != "EXACT":
                cells.append(
                    {
                        "dataset": key[0],
                        "sequence": key[1],
                        "metric": c,
                        "S7": a,
                        "rerun": b,
                        "rerun_after_S7_roundtrip": b_rt,
                        "ulps": u,
                        "status": status,
                    }
                )
        row_rows.append(
            {
                "dataset": key[0],
                "sequence": key[1],
                "text_equal": raw_eq,
                "text_equal_after_S7_roundtrip": rt_eq,
                "worst_cell": worst,
            }
        )
    pd.DataFrame(
        cells,
        columns=[
            "dataset",
            "sequence",
            "metric",
            "S7",
            "rerun",
            "rerun_after_S7_roundtrip",
            "ulps",
            "status",
        ],
    ).to_csv(out / "score_cells.csv", index=False)
    score_rows = pd.DataFrame(row_rows)
    score_rows.to_csv(out / "score_rows.csv", index=False)
    n_diff_seq = int((score_rows.worst_cell == "DIFF").sum())
    w(
        f"rows equal as text: {int(score_rows.text_equal.sum())}/38; equal after S7's pandas round trip: "
        f"{int(score_rows.text_equal_after_S7_roundtrip.sum())}/38; sequences with a DIFF cell: {n_diff_seq}; "
        f"ULP-only cells: {sum(c['status'] == 'ULP' for c in cells)}"
    )
    for c in cells:
        if c["status"] == "DIFF":
            w(
                f"  DIFF {c['dataset']} {c['sequence']} {c['metric']}: S7 {c['S7']} -> rerun {c['rerun']}"
            )

    # -- 6. S7 tables rebuilt by the package's build_tables.py
    w(
        "\n== 6. S7 tables (build_tables.py; HOCT and TRIF columns are the published runs)"
    )
    ctl = table_cells(Path(_built(out / "tables_S7_control", ORIG)), "S7 control")
    w(
        f"control, S7 scores -> figures-repo tables: {len(ctl)} differing cells "
        f"({'reproduces the published tables' if not ctl else 'CONTROL FAILED: the table path does not reproduce S7'})"
    )
    built = Path(_built(out / "tables_rerun", rerun))
    tdiff = table_cells(built, "rerun")
    pd.DataFrame(
        ctl + tdiff,
        columns=["run", "table", "key", "column", "S7", "rerun", "abs_diff"],
    ).to_csv(out / "table_cell_diffs.csv", index=False)
    w(
        f"rerun tables vs figures-repo S7 tables: {len(tdiff)} differing cells (|d| > 1e-12 or text)"
    )

    # per sequence, the 9 S7 metrics side by side
    a = pd.read_csv(FIG / "paired_scores.csv", dtype={"sequence": str})
    b = pd.read_csv(built / "ctc_paired_scores.csv", dtype={"sequence": str})
    for t in (a, b):
        t["sequence"] = t.sequence.astype(int)
    m = a.merge(b, on=["dataset", "sequence"], suffixes=("_S7", "_rerun"), how="outer")
    side = m[["dataset", "sequence", "dim_S7"]].rename(columns={"dim_S7": "dim"}).copy()
    ident = outputs.assign(sequence=outputs.sequence.astype(int)).set_index(
        ["dataset", "sequence"]
    )
    side["outputs_identical"] = [
        bool(ident.at[(r.dataset, r.sequence), "outputs_identical"])
        for r in side.itertuples()
    ]
    for metric in METRICS9:
        x, y = m[f"{metric}_BFS_S7"], m[f"{metric}_BFS_rerun"]
        side[f"{metric}_S7"], side[f"{metric}_rerun"], side[f"{metric}_delta"] = (
            x,
            y,
            y - x,
        )
        side[f"{metric}_flag"] = [
            ""
            if (pd.isna(p) and pd.isna(q))
            or (not pd.isna(p) and not pd.isna(q) and abs(p - q) <= 1e-12)
            else "DIFF"
            for p, q in zip(x, y, strict=True)
        ]
    side["CLB_HOCT"] = m["OP_CLB(0)_HOCT_S7"]
    for col in ("CLB_winner", "CLB_winner_full_precision"):
        side[f"{col}_S7"], side[f"{col}_rerun"] = m[f"{col}_S7"], m[f"{col}_rerun"]
    side["winner_changed"] = (side.CLB_winner_S7 != side.CLB_winner_rerun) | (
        side.CLB_winner_full_precision_S7 != side.CLB_winner_full_precision_rerun
    )
    side.to_csv(out / "per_sequence_side_by_side.csv", index=False)
    flagged = side[
        side[[f"{x}_flag" for x in METRICS9]].eq("DIFF").any(axis=1)
        | side.winner_changed
    ]
    w(
        f"per sequence: {len(flagged)} of 38 sequences differ in a table metric or CLB winner"
    )
    for r in flagged.to_dict(
        "records"
    ):  # column names like OP_CLB(0)_S7 are not namedtuple fields
        parts = [
            f"{x}: {r[f'{x}_S7']:.6f}->{r[f'{x}_rerun']:.6f}"
            for x in METRICS9
            if r[f"{x}_flag"] == "DIFF"
        ]
        win = (
            f"; CLB winner {r['CLB_winner_S7']}->{r['CLB_winner_rerun']}"
            if r["winner_changed"]
            else ""
        )
        w(f"  {r['dataset']} {r['sequence']}: {', '.join(parts)}{win}")

    # aggregates
    sa = pd.read_csv(FIG / "metric_summary.csv")
    sb = pd.read_csv(built / "ctc_metric_summary.csv")
    agg = sa.merge(sb, on=["group", "metric"], suffixes=("_S7", "_rerun"))
    agg["BFS_mean_delta"] = agg.BFS_mean_rerun - agg.BFS_mean_S7
    agg["WTL_S7"] = (
        agg.BFS_wins_S7.astype(str)
        + "/"
        + agg.ties_S7.astype(str)
        + "/"
        + agg.HOCT_wins_S7.astype(str)
    )
    agg["WTL_rerun"] = (
        agg.BFS_wins_rerun.astype(str)
        + "/"
        + agg.ties_rerun.astype(str)
        + "/"
        + agg.HOCT_wins_rerun.astype(str)
    )
    agg["flag"] = [
        "" if abs(d) <= 1e-12 and s == t and n1 == n2 else "DIFF"
        for d, s, t, n1, n2 in zip(
            agg.BFS_mean_delta,
            agg.WTL_S7,
            agg.WTL_rerun,
            agg.n_S7,
            agg.n_rerun,
            strict=True,
        )
    ]
    agg = agg[
        [
            "group",
            "metric",
            "n_S7",
            "n_rerun",
            "BFS_mean_S7",
            "BFS_mean_rerun",
            "BFS_mean_delta",
            "HOCT_mean_S7",
            "WTL_S7",
            "WTL_rerun",
            "flag",
        ]
    ].rename(columns={"HOCT_mean_S7": "HOCT_mean"})
    agg.to_csv(out / "aggregate_side_by_side.csv", index=False)
    w("\naggregate (BFS mean S7 -> rerun, HOCT mean, W/T/L at 4 decimals S7 -> rerun):")
    w(
        f"  {'group':5} {'metric':6} {'n':>3}  {'BFS S7':>12} {'BFS rerun':>12} {'delta':>10}  {'HOCT':>12}  {'W/T/L S7':>9} {'rerun':>9}"
    )
    for r in agg.itertuples(index=False):
        w(
            f"  {r.group:5} {r.metric:6} {r.n_S7:>3}  {r.BFS_mean_S7:12.10f} {r.BFS_mean_rerun:12.10f} "
            f"{r.BFS_mean_delta:+10.2e}  {r.HOCT_mean:12.10f}  {r.WTL_S7:>9} {r.WTL_rerun:>9}  {r.flag}"
        )

    # -- 7. timing (information only; S7 reports no timing)
    tn, to = (
        pd.read_csv(p / "timings.csv", dtype={"sequence": str}) for p in (rerun, ORIG)
    )
    t = to.merge(
        tn,
        on=["method", "dataset", "sequence"],
        suffixes=("_S7", "_rerun"),
        how="outer",
    )
    t[
        [
            "dataset",
            "sequence",
            "seconds_S7",
            "seconds_rerun",
            "peak_ram_gb_S7",
            "peak_ram_gb_rerun",
        ]
    ].to_csv(out / "timings_side_by_side.csv", index=False)
    w(
        f"\n== 7. tracking time, summed over sequences: S7 {to.seconds.sum():.0f} s, rerun {tn.seconds.sum():.0f} s; "
        f"peak RAM max S7 {to.peak_ram_gb.max():.2f} GB, rerun {tn.peak_ram_gb.max():.2f} GB (information only)"
    )

    # -- verdict
    n_diff_cells = sum(c["status"] == "DIFF" for c in cells)
    inputs_ok = skip_inputs or int(inputs.mismatches.sum()) == 0
    if not inputs_ok:
        verdict = "INVALID: the tracker read inputs that differ from the published data"
    elif n_same == 38 and n_diff_cells == 0 and not tdiff and not ctl:
        verdict = "IDENTICAL: all 38 outputs byte-identical to S7; every score equal (ULP cells are CSV formatting only); S7 tables reproduce"
    elif n_diff_cells == 0 and not tdiff and not ctl:
        verdict = f"SCORES IDENTICAL, {38 - n_same} output sets differ in bytes but not in any score"
    else:
        verdict = (
            f"DIFFERS: {38 - n_same} sequences changed output, {n_diff_seq} changed score, {n_diff_cells} score "
            f"cells and {len(tdiff)} S7 table cells differ (control {'OK' if not ctl else 'FAILED'})"
        )
    summary = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "rerun": str(rerun),
        "verdict": verdict,
        "outputs_identical": n_same,
        "settings_match_S7": int(settings.settings_match_S7.sum()),
        "settings_keys_differing": sorted(key_diffs),
        "score_rows_with_DIFF": n_diff_seq,
        "score_cells_DIFF": n_diff_cells,
        "score_cells_ULP": sum(c["status"] == "ULP" for c in cells),
        "table_cells_differing": len(tdiff),
        "control_table_cells_differing": len(ctl),
        "inputs_checked": "none"
        if skip_inputs
        else "all"
        if input_subset is None
        else sorted(map(":".join, input_subset)),
        "inputs_ok": inputs_ok,
        "clb_all": agg[(agg.group == "All") & (agg.metric == "CLB")].to_dict("records"),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    w(f"\nVERDICT: {verdict}")
    (out / "report.txt").write_text("\n".join(lines) + "\n")
    if out == S7 / "compare":
        (S7 / "compare.done").write_text(
            datetime.now().isoformat(timespec="seconds") + "\n"
        )
    return 0


def _built(folder: Path, bfs_dir: Path) -> Path:
    say(run_build_tables(bfs_dir, folder).strip().splitlines()[0])
    return folder


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("stage", choices=["score", "report", "dryrun"])
    ap.add_argument(
        "--rescore", action="store_true", help="score again even if score.done exists"
    )
    ap.add_argument(
        "--rerun",
        type=Path,
        default=S7 / "bfs_ctc",
        help="run folder to compare (default: the rerun)",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=S7 / "compare",
        help="report folder (default: s7/compare)",
    )
    ap.add_argument(
        "--inputs",
        nargs="+",
        default=["all"],
        metavar="all|none|DATASET:SEQ",
        help="which sequences' prepared detections and images to hash (default all)",
    )
    a = ap.parse_args()
    if a.stage == "dryrun":
        print(f"# scoring (cwd {TREE}, CUDA_VISIBLE_DEVICES='', one after another)")
        print("\n".join(cmd for _, cmd in score_commands(sys.executable)))
        return 0
    if a.stage == "score":
        return cmd_score(a.rescore)
    if not str(a.out.resolve()).startswith(str(S7) + os.sep):
        sys.exit(f"--out must be inside {S7}")
    return cmd_report(a.rerun.resolve(), a.out.resolve(), a.inputs)


if __name__ == "__main__":
    sys.exit(main())
