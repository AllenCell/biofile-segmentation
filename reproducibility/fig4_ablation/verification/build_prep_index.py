"""Copy the preprocessing parameter snapshots behind the Figure 4 stage images and index them.

Reads only F: (project configs, ProcessingLogs, provenance_run). Writes byte copies of the CSVs and
INDEX_preprocessing.json into <out dir> (paper_params/preprocessing/ in this guide). Each entry names
the run (run id, start, end, stages, BFS version/commit where recorded), the stage folders and scenes
it wrote (from prep_runs.py / f2h_prep_windows.py), the run log and its sha256, and the run's
request parameters (the values passed outside the CSV, e.g. the black-reference ND2 and the input).

usage: python -I build_prep_index.py <out dir>
"""

import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
F = Path("/mnt/f")
G = F / "Project_3.13_WinInstaller_allscenes_gui"
L2 = F / "single_tp_3500008568_20260501_25_5"
H3 = F / "CAAX_FineTuning"
L3 = F / "Project_3.13_single tp_3.15%_488_40.7%_640"
ENTRIES = [
    # cohort, stages written, pin name, snapshot, run log, provenance json (or None), relation
    (
        "F2-H",
        ["raw"],
        "F2-H_raw_run_20260328_232002.csv",
        G / "configs/processing_parameters_20260328_232002.csv",
        G / "performance_reports/ProcessingLogs/preprocessing_20260328T232002440620_d7b877.log",
        None,
        "all 25 Raw_Crop C1 mtimes inside the run window (start + logged duration)",
    ),
    (
        "F2-H",
        ["br", "br_atten"],
        "F2-H_br_br_atten_run_20260329_094350.csv",
        G / "configs/processing_parameters_20260329_094350.csv",
        G / "performance_reports/ProcessingLogs/preprocessing_20260329T094350735300_0fcbe3.log",
        None,
        "PROBABLE, not proven: images written 09:43:55-09:46:25, after this run started (09:43:50) and before the "
        "next run (09:59:09); the log records no end time or status",
    ),
    (
        "F2-H",
        ["restored"],
        "F2-H_restored_run_20260329_114406.csv",
        G / "configs/processing_parameters_20260329_114406.csv",
        G / "performance_reports/ProcessingLogs/preprocessing_20260329T114406934806_612cba.log",
        None,
        "all 25 restored C1 mtimes inside the run window (start + logged duration)",
    ),
    (
        "F2-L",
        ["raw", "br", "br_atten", "restored"],
        "F2-L_all_stages_run_20260624_163345.csv",
        L2 / "configs/processing_parameters_20260624_163345.csv",
        L2
        / "performance_reports/ProcessingLogs/file_list_20260624_163324/preprocessing_20260624T163345294527_2a8131.log",
        L2
        / "performance_reports/provenance_run/file_list_20260624_163324/provenance_run_20260624_163345_98844736.json",
        "100/100 stage images inside the run window",
    ),
    (
        "F3-H",
        ["raw", "br", "br_atten", "restored"],
        "F3-H_nearest_snapshot_20260809_150911.csv",
        H3 / "processing_parameters_20260809_150911.csv",
        None,
        None,
        "NEAREST snapshot, not exact: 25 per-scene CLI runs (run_20260809_*), 100/100 stage images inside their "
        "run windows; their logged CSV block differs from this file in 4 I/O keys (br_path, file_list_csv, raw, "
        "scene) and adds channels/tp_start/tp_end; the request's black_reference_path overrides br_path",
    ),
    (
        "F3-L",
        ["raw", "br", "br_atten"],
        "F3-L_raw_br_br_atten_run_20260419_063814.csv",
        L3 / "configs/processing_parameters_20260419_063814.csv",
        L3
        / "performance_reports/ProcessingLogs/3500008161_20251118_Nikon1_3.15_40.6/preprocessing_20260419T063814418153_8ccf04.log",
        L3
        / "performance_reports/provenance_run/3500008161_20251118_Nikon1_3.15_40.6/provenance_run_20260419_063814_559053f6.json",
        "75/75 raw/br/br_atten images inside the run window",
    ),
    (
        "F3-L",
        ["restored"],
        "F3-L_restored_run_20260419_071411.csv",
        L3 / "configs/processing_parameters_20260419_071411.csv",
        L3
        / "performance_reports/ProcessingLogs/3500008161_20251118_Nikon1_3.15_40.6/preprocessing_20260419T071411272406_b66dab.log",
        L3
        / "performance_reports/provenance_run/3500008161_20251118_Nikon1_3.15_40.6/provenance_run_20260419_071411_20b75427.json",
        "25/25 restored images inside the run window",
    ),
]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def log_fields(log):
    text = log.read_text(encoding="utf-8", errors="replace")
    head = {k: (re.search(rf"^{k}:\s+(.*)$", text, re.M) or [None, None])[1] for k in ("Timestamp", "Run ID", "Mode")}
    req = re.search(r"--- Request Parameters.*?---\n(.*?)\n\n", text, re.S)
    params = dict(line.split(" = ", 1) for line in req.group(1).splitlines() if " = " in line) if req else {}
    dur = (re.search(r"^Duration:\s+(.*)$", text, re.M) or [None, None])[1]
    status = (re.search(r"^Status:\s+(.*)$", text, re.M) or [None, None])[1]
    return dict(head, duration=dur, status=status, request_parameters=params)


index = []
for cohort, stages, pin, snapshot, log, prov, relation in ENTRIES:
    shutil.copyfile(snapshot, OUT / pin)
    assert sha(OUT / pin) == sha(snapshot)
    entry = dict(
        cohort=cohort, stages=stages, pin=pin, pin_sha256=sha(OUT / pin), source=str(snapshot), relation=relation
    )
    if log is not None:
        entry.update(run_log=str(log), run_log_sha256=sha(log), run=log_fields(log))
    if prov is not None:
        p = json.loads(prov.read_text())
        entry.update(
            provenance=str(prov),
            provenance_sha256=sha(prov),
            bfs2_version=p["bfs2_version"],
            git_commit=p["git_commit"],
            started_at=p["started_at"],
            completed_at=p["completed_at"],
            stages_run=p["summary_metrics"].get("stages_run"),
            python=p["python_version"].split()[0],
            platform=p["platform"],
            hostname=p["hostname"],
            gpu=p["gpu_name"],
        )
    else:
        entry.update(
            bfs2_version=None,
            git_commit=None,
            note="no provenance_run record for this run; BFS version and commit not recorded",
        )
    index.append(entry)
    print(cohort, stages, pin, entry["pin_sha256"][:16], entry.get("bfs2_version"), entry.get("git_commit"))
# F3-H: 25 per-scene runs; record all of them, not one
runs = []
for p in sorted(
    (H3 / "performance_reports/provenance_run/3500008161_20251118_Nikon1_25.23_40.6").glob("provenance_run_*.json")
):
    r = json.loads(p.read_text())
    runs.append(
        dict(
            run_id=r["run_id"],
            scenes=r["request_params"]["scenes"],
            started_at=r["started_at"],
            completed_at=r["completed_at"],
            provenance=str(p),
            provenance_sha256=sha(p),
        )
    )
logs = sorted(
    (H3 / "performance_reports/ProcessingLogs/3500008161_20251118_Nikon1_25.23_40.6").glob("preprocessing_*.log")
)
f3h = next(e for e in index if e["cohort"] == "F3-H")
first = json.loads(Path(runs[0]["provenance"]).read_text())
f3h.update(
    bfs2_version=first["bfs2_version"],
    git_commit=first["git_commit"],
    python=first["python_version"].split()[0],
    platform=first["platform"],
    hostname=first["hostname"],
    gpu=first["gpu_name"],
    stages_run=first["summary_metrics"].get("stages_run"),
    runs=runs,
    run_logs=[dict(path=str(x), sha256=sha(x)) for x in logs],
    run=log_fields(logs[0]),
)
f3h.pop("note", None)
(OUT / "INDEX_preprocessing.json").write_text(json.dumps(index, indent=1, ensure_ascii=False) + "\n")
print("wrote", len(index), "pins and INDEX_preprocessing.json to", OUT)
