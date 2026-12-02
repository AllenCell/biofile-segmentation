"""How well the pinned Figure 1 parameter CSVs (../../paper_params/) describe the runs that made the data.

    python3 -I t2_params.py        (standard library only; reads the VAST archive read-only)

1. Panel B. The pinned preprocessing CSV is the GUI snapshot written at 16:33:45 on 2026-06-24, the second
   run_20260624_163345_98844736 started. Every setting that the run's log prints is compared with the CSV.
2. Panel C. No CSV was written at either 2026-08-09 segmentation run. Every field of the S0 and S8 receipts'
   SegmentationRequest that has a same-named CSV row (``k`` or ``seg_<k>``) is compared with the pinned
   17:53:54 backup, and with the 16:37:10 backup taken before the model paths were changed.
3. Panel C. The features CSV snapshot carries the feature run's timestamp; its mask sets and channels are
   compared with the FeatureRequest receipt.
"""

import csv
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PINS = HERE.parent.parent / "paper_params"
sys.path.insert(0, str(HERE.parents[2] / "common"))
import repro_settings  # noqa: E402

# The two project folders as the runs recorded them; every file is read from its VAST copy
# (each folder is split across the archive's inputs/ and published_run_records/).
F2L = "F:\\single_tp_3500008568_20260501_25_5"
CAAX = "F:\\CAAX_FineTuning"


def at(root: str, rel: str) -> Path:
    return repro_settings.to_vast(f"{root}/{rel}")

bad = 0


def load(p: Path) -> dict:
    with open(p, newline="", encoding="utf-8-sig") as fh:
        return {r[0]: (r[1] if len(r) > 1 else "") for r in csv.reader(fh) if r}


def check(label: str, ok: bool, detail: str) -> None:
    global bad
    bad += not ok
    print(f"{'OK  ' if ok else 'FAIL'} {label}: {detail}")


# 1. Panel B -----------------------------------------------------------------------------------------
p = load(PINS / "panel_b" / "processing_parameters_20260624_163345.csv")
events = [
    json.loads(line).get("event", "") for line in at(F2L, "logs/bfs2_20260624_163344.jsonl").open(encoding="utf-8")
]
runs = {
    json.loads(line).get("run_id") for line in at(F2L, "logs/bfs2_20260624_163344.jsonl").open(encoding="utf-8")
} - {None}
log = "\n".join(events)
print(f"Panel B: log bfs2_20260624_163344.jsonl, run ids {sorted(runs)}, {len(events)} lines")
check(
    "file list",
    p["file_list_csv"].endswith("file_list_20260624_163324.csv") and "file_list_20260624_163324.csv" in log,
    f"CSV file_list_csv={p['file_list_csv']!r}; log 'Reading file paths from CSV: ...file_list_20260624_163324.csv'",
)
m = re.search(r"devices=\[([0-9, ]+)\], slots_per_device=(\d+), auto_tune=(\w+)", log)
check(
    "GPU devices and slots",
    m is not None
    and m.group(1).replace(" ", "") == p["gpu_devices"].replace("\n", ",").replace(" ", "")
    and m.group(2) == p["gpu_slots_per_device"],
    f"log {m.group(0) if m else None}; CSV gpu_devices={p['gpu_devices']!r}, gpu_slots_per_device={p['gpu_slots_per_device']}",
)
m = re.search(r"Using (\d+) parallel workers per stage", log)
check(
    "parallel scenes",
    m is not None and m.group(1) == p["parallel_scenes"],
    f"log {m.group(0) if m else None}; CSV parallel_scenes={p['parallel_scenes']}",
)
m = re.search(r"Stages to run: \[([^\]]*)\]", log)
want = {
    "save_raw": p["save_raw"],
    "black_reference": p["blackref_enabled"],
    "z_attenuation": p["zatt_enabled"],
    "denoise": p["denoise_enabled"],
}
check(
    "stages",
    m is not None and all(v.lower() == "true" for v in want.values()) and all(s in m.group(1) for s in want),
    f"log [{m.group(1) if m else ''}]; CSV {want}",
)
m = re.search(r"Z-model: (\w+), Time-model: (\w+)", log)
check(
    "z-attenuation models",
    m is not None and (m.group(1), m.group(2)) == (p["zatt_z_model"], p["zatt_time_model"]),
    f"log {m.group(0) if m else None}; CSV zatt_z_model={p['zatt_z_model']}, zatt_time_model={p['zatt_time_model']}",
)
br = p["br_path"].replace("\\", "/").split("/")[-1]
check(
    "black reference",
    p["blackref_mode"] == "image" and f"{br}')" in log.replace("\\\\", "/").replace("\\", "/"),
    f"CSV blackref_mode={p['blackref_mode']}, br_path ...{br}; log 'Using manual BR paths ... {br}'",
)
check(
    "denoise input",
    f"Input source override: {p['denoise_input_source']} ->" in log,
    f"CSV denoise_input_source={p['denoise_input_source']}; log 'Input source override: br_attenuationcorrected -> ...'",
)
print(
    f"  not printed by the log, so not checked: denoise_model={p['denoise_model']}, denoise_use_tensorrt={p['denoise_use_tensorrt']}, "
    f"denoise_use_bfloat16={p['denoise_use_bfloat16']}, denoise_p_low/high={p['denoise_p_low']}/{p['denoise_p_high']}, crop_percentage={p['crop_percentage']}"
)


# 2. Panel C segmentation ----------------------------------------------------------------------------
def norm(v) -> str:
    s = "" if v is None else str(v).strip()
    if s.lower() in ("true", "false"):
        return s.lower()
    try:
        return repr(float(s))
    except ValueError:
        return s.replace("/", "\\")


receipts = {
    "S0": at(
        CAAX,
        "performance_reports/provenance_run/3500008161_20251118_Nikon1_25.23_40.6_S0/provenance_run_20260809_184915_ed95be99.json",
    ),
    "S8": at(
        CAAX,
        "performance_reports/provenance_run/3500008161_20251118_Nikon1_25.23_40.6_S8/provenance_run_20260809_164000_ae134cf7.json",
    ),
}
req = {k: json.loads(v.read_text())["request_params"] for k, v in receipts.items()}
same_but_input = sorted(k for k in req["S0"] if req["S0"][k] != req["S8"].get(k))
print(f"\nPanel C: S0 and S8 SegmentationRequest differ only in {same_but_input}")
for name in (
    "processing_parameters_backup_pre_segmeasure_175354.csv",
    "processing_parameters_backup_pre_models_163710.csv",
):
    try:
        path = PINS / "panel_c" / name if (PINS / "panel_c" / name).exists() else at(CAAX, name)
    except SystemExit as e:  # the 16:37:10 backup was neither pinned nor archived
        print(f"  {name}: not checked: {e}")
        continue
    c = load(path)
    agree, differ = 0, []
    for k, v in req["S0"].items():
        for ck in (k, "seg_" + k):
            if ck in c:
                if norm(v) == norm(c[ck]) or (v is None and c[ck] == ""):
                    agree += 1
                else:
                    differ.append(f"{ck}: request {str(v)[:60]!r} vs CSV {c[ck][:60]!r}")
                break
    print(f"  {name}: {agree} of {agree + len(differ)} same-named fields agree")
    for d in differ:
        print(f"    differs  {d}")

# 3. Panel C features ---------------------------------------------------------------------------------
c = load(PINS / "panel_c" / "processing_parameters_20260825_073725.csv")
rec = json.loads(at(CAAX, "performance_reports/provenance_run/provenance_run_20260825_073725_bee206bd.json").read_text())
rp = rec["request_params"]
print(f"\nPanel C features: receipt {rec['run_id']} started {rec['started_at']}, BFS {rec['bfs2_version']}")
check(
    "selected channels",
    rp["selected_channels"] == c["feat_selected_channels"],
    f"request {rp['selected_channels']!r}, CSV {c['feat_selected_channels']!r}",
)
check(
    "input source",
    rp["input_source"] == c["feat_input_source"],
    f"request {rp['input_source']!r}, CSV {c['feat_input_source']!r}",
)
check(
    "CSV snapshot time = run start",
    "20260825_073725" in rec["run_id"],
    "snapshot processing_parameters_20260825_073725.csv",
)
print(f"\n{bad} failure(s)")
sys.exit(1 if bad else 0)
