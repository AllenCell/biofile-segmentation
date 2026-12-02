"""Figure 5 / Table S3 tracking reruns inside a Beaker job: one case per call, the five cases of the local rerun.

    python tables3_cases.py check            # inputs only: every file hash-checked, nothing tracked (also the dry run)
    python tables3_cases.py run <case>       # track one case into $PROJ/tables3/<case>/

This is ../../../regen_main/tables3/bin/track_worker.py (the workstation rerun, republish_v5/tables3) with every
path an input of the job: the job sets DATA (/data/<run>), PROJ (the node-local project) and JOB, and the route's
plan uploads (reproducibility/regen/routes/fig1_5_s7.yaml, route tableS3_cases)

  inputs/stitched_with_metadata_S0/                 the 200 denoised C1 images T0100-T0299 (bead + intensity images)
  inputs/<VARIANT>/stitched_with_metadata_S0/       the 2.37.2 rerun masks (T3_1, T3_2, T3_3, T3_5)
  inputs/segmented/<VARIANT>/stitched_with_metadata_S0/   the published rule E masks (T3_4, the Fig 5 published-masks
                                                    arm; the archive's copy is the workstation T3_4 case's masks)
  inputs/rejoin_fix_full_2026-10-22/, inputs/merge_fix_full_2026-10-21/   the archived runs' receipts (figures repo)
  inputs/tree_8ec5ffe75/bfs2/                       `git archive 8ec5ffe75 bfs2`, the Figure 5 commit (T3_5 control)
  inputs/*.csv                                      the source CSVs and file lists, found by their sha256

Each case is tracked exactly as on the workstation (same source CSV, same overrides, same masks, same images, same
call), and writes the same receipt fields, so regen_main/tables3/compare.py reads a Beaker case folder like a local
one. What differs, all recorded in run_receipt.json:

  * the code under test is the image's bfs2 (/app/bfs2, the release) for T3_1-T3_4, and the uploaded 8ec5ffe75 tree
    for T3_5; there is no git checkout, so the tree is identified by the sha256 of its sorted per-file sha256 list
    (`tree_identity.py_digest`; T3_5 also by every file against the pinned `git archive` digest);
  * the image and mask folders are /data paths, so the script route's written CSV differs from the original run's in
    those rows only (`parameters.deviations_from_original`); project_root/raw/file_list_csv/csv_filepath name the case
    folder (the source CSV names /data/lattice_aics61_full, another project's folder on this workspace's storage,
    which nothing here may write to: every /data value outside this run is refused before tracking starts);
  * mask and image hashes are checked against digests pinned from the workstation run (S3 does not keep mtimes).

T3_5 is the control (the Figure 5 commit in this image's environment). Its failure is recorded, not fatal: the
script exits 0 for it so the four main cases are still delivered; `compare.py` then reports it as not complete.
"""

from __future__ import annotations

import csv
import dataclasses
import hashlib
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DATA = Path(os.environ.get("DATA", "/data/tableS3_cases"))
PROJ = Path(os.environ.get("PROJ", "/tmp/bfs_job/project"))
INPUTS = DATA / "inputs"
OUT = PROJ / "tables3"
VARIANT = "FixedOffsetCorrected_AttenuationCorrected_Denoised_Crop_3d_flows"
POSITION = "stitched_with_metadata_S0"
IMAGES = INPUTS / POSITION
RERUN_MASKS = INPUTS / VARIANT / POSITION
PUB_MASKS = INPUTS / "segmented" / VARIANT / POSITION
REJOIN_RECEIPT = INPUTS / "rejoin_fix_full_2026-10-22" / "run_receipt.json"
MERGE_RECEIPT = INPUTS / "merge_fix_full_2026-10-21" / "run_receipt.json"
TREE_8EC = INPUTS / "tree_8ec5ffe75"
APP = Path(os.environ.get("BFS_JOB_APP", "/app"))

# sha256 of the input files (the local rerun checked the same files against these)
RERUN_CSV_SHA = "d37e9915be0537ebdf97042c41aa2f5c50c0881455805f90e46f60495d5f10dc"  # rerun_2.37.2_dualgpu CSV
TRAINING_CSV_SHA = "afbb9a6f484e9ad1b816fd6c5da6e8166df8761c38b6c65dcd63ed83609be13d"  # lattice_training_cellpose
RERUN_LIST_SHA = "8b59ac2e98a16fbc17cea5364f6a66a078d6053082a7ea6e0e73ce3a854611e3"
TRAINING_LIST_SHA = "c8b86e7462c0d04c942a7c329ab84b087f560256220efe54c32273cca28dcce6"
STEP3_CSV_SHA = "a82b024f0a5342ba9bbd80545cafc3740d3a9ce2a888c21dde8740547cd3960f"  # the rejoin-fix run's own CSV
# sha256 of the sorted "<sha256>  <name>" lines of a folder's files, pinned from republish_v5/tables3 (2026-10-30/31):
# the 200 images (inputs/preprocessed_images_sha256.json there), the 2.37.2 masks (= the archived receipts'
# input_masks) and the rule E masks (T3_4's receipt).
IMAGES_DIGEST = "72ffbc9f464f18d6ddbd0749dadf0113ffb0b27c060919344dcb274ae35672a5"
RERUN_MASKS_DIGEST = "605454cb0884aaa2d356a7d5240f3f8497c97a9762a57a83ced1abd328759a51"
PUB_MASKS_DIGEST = "6a270dd22009a9c1cd6684e2064c1ecb3705b6b9426431f0715c8d091cf726d7"
TREE_8EC_DIGEST = "278d381bc0b010ba8e7300e16603502e6ebbcc46b4c8cef98dd8b0392791c4d9"  # every file of git archive bfs2
FIG5_SHA = "8ec5ffe7531d538c0e854ba8fa830ca4bab93acb"

SCRIPT_ON_RERUN_MASKS = dict(route="script", masks="rerun", source_csv=RERUN_CSV_SHA, voxel_audit=True)
CASES = {
    "T3_1_rejoin_fix_main": dict(
        SCRIPT_ON_RERUN_MASKS, s3_row="BFS rejoin fix", receipt=REJOIN_RECEIPT, tree="image",
        original_json_sha="f662bd0db6e0baab75b9433b6e13e7217c8febf038fb35a886e7aed69ade5a0a",
    ),
    "T3_2_merge_fix_main": dict(
        SCRIPT_ON_RERUN_MASKS, s3_row="BFS merge fix", receipt=MERGE_RECEIPT, tree="image",
        original_json_sha="ff9eb361e3f4187b36036f552e0a3b784b0f06474ec81904bfa20bc7cbe59726",
    ),
    "T3_3_rerun_track_main": dict(
        route="batch", s3_row="BFS rerun", masks="rerun", source_csv=RERUN_CSV_SHA, file_list=RERUN_LIST_SHA,
        tree="image", voxel_audit=True,
        original_json_sha="1f05b908f7432c59fa6ef5ba82cc48046b03d20763c87c7be1047efa1f21ddab",
    ),
    "T3_4_original_pubmasks_main": dict(
        route="batch", s3_row="BFS original", masks="published", source_csv=TRAINING_CSV_SHA,
        file_list=TRAINING_LIST_SHA, tree="image", voxel_audit=False,
        original_json_sha="e89811f92742d5f8d7756526a423181e4a064eec8d6e645ac59dd804abe0aa67",
    ),
    "T3_5_ctl_rejoin_fix_8ec5ffe75": dict(
        SCRIPT_ON_RERUN_MASKS, s3_row="BFS rejoin fix", receipt=REJOIN_RECEIPT, tree="8ec5ffe75",
        original_json_sha="f662bd0db6e0baab75b9433b6e13e7217c8febf038fb35a886e7aed69ade5a0a",
    ),
}  # fmt: skip
CONTROL = "T3_5_ctl_rejoin_fix_8ec5ffe75"
BATCH_PATH_ROWS = ("project_root", "file_list_csv", "raw", "csv_filepath")


def sha256(path, chunk=8 << 20) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for part in iter(lambda: f.read(chunk), b""):
            h.update(part)
    return h.hexdigest()


def list_digest(pairs) -> str:
    return hashlib.sha256("".join(f"{h}  {n}\n" for n, h in sorted(pairs)).encode()).hexdigest()


def folder_hashes(folder: Path, pattern: str) -> list[dict]:
    files = sorted(folder.glob(pattern))
    with ThreadPoolExecutor(max_workers=8) as pool:
        digests = list(pool.map(sha256, files))
    return [dict(name=p.name, sha256=d, bytes=p.stat().st_size) for p, d in zip(files, digests, strict=True)]


def tree_digest(root: Path, pattern: str) -> tuple[str, int]:
    """sha256 of the sorted '<sha256>  bfs2/<rel>' lines of root/bfs2 (pattern '*' or '*.py'), __pycache__ left out."""
    files = [p for p in (root / "bfs2").rglob(pattern) if p.is_file() and "__pycache__" not in p.parts]
    return list_digest((p.relative_to(root).as_posix(), sha256(p)) for p in files), len(files)


def write_json(path, value) -> None:
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)


def by_sha(want: str) -> Path:
    """The uploaded CSV with this sha256 (inputs that share a file name are numbered by the plan)."""
    hits = [p for p in sorted(INPUTS.glob("*.csv")) if sha256(p) == want]
    if not hits:
        raise SystemExit(f"no uploaded CSV in {INPUTS} has sha256 {want}")
    return hits[0]


def check_inputs() -> dict:
    """Every input against its pin, once per job (`check`, before the first case; each case re-checks its masks)."""
    report = {}
    imgs = folder_hashes(IMAGES, "*.tif")
    report["images"] = dict(folder=str(IMAGES), files=len(imgs), bytes=sum(i["bytes"] for i in imgs),
                            digest=list_digest((i["name"], i["sha256"]) for i in imgs), list=imgs)  # fmt: skip
    assert len(imgs) == 200 and report["images"]["digest"] == IMAGES_DIGEST, f"images differ: {report['images']}"
    for key, folder, digest in (
        ("rerun_masks", RERUN_MASKS, RERUN_MASKS_DIGEST),
        ("pub_masks", PUB_MASKS, PUB_MASKS_DIGEST),
    ):
        m = folder_hashes(folder, "*_cp_masks.tif")
        report[key] = dict(folder=str(folder), files=len(m), digest=list_digest((x["name"], x["sha256"]) for x in m))
        assert len(m) == 200 and report[key]["digest"] == digest, f"{key} differ: {report[key]}"
    for rec in (REJOIN_RECEIPT, MERGE_RECEIPT):
        theirs = json.loads(rec.read_text())["input_masks"]
        assert list_digest((m["name"], m["sha256"]) for m in theirs) == RERUN_MASKS_DIGEST, f"{rec}: other masks"
    report["csvs"] = {s: str(by_sha(s)) for s in (RERUN_CSV_SHA, TRAINING_CSV_SHA, RERUN_LIST_SHA, TRAINING_LIST_SHA)}
    d, n = tree_digest(TREE_8EC, "*")
    report["tree_8ec5ffe75"] = dict(digest=d, files=n, equals_git_archive=d == TREE_8EC_DIGEST)
    assert d == TREE_8EC_DIGEST, f"{TREE_8EC} is not git archive {FIG5_SHA} bfs2"
    return report


def read_rows(path):
    with Path(path).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_rows(path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def copy_masks(case: dict, dest: Path) -> tuple[list[dict], dict]:
    src = RERUN_MASKS if case["masks"] == "rerun" else PUB_MASKS
    dest.mkdir(parents=True)
    for p in sorted(src.glob("*_cp_masks.tif")):
        shutil.copyfile(p, dest / p.name)
    manifest = folder_hashes(dest, "*_cp_masks.tif")
    digest = list_digest((m["name"], m["sha256"]) for m in manifest)
    want = RERUN_MASKS_DIGEST if case["masks"] == "rerun" else PUB_MASKS_DIGEST
    assert len(manifest) == 200 and digest == want, f"copied masks differ from the pinned list ({digest})"
    check = dict(compared_with=f"pinned digest {want} ({'archived receipts input_masks' if case['masks'] == 'rerun'
                 else 'republish_v5 T3_4 receipt; no hash list was recorded for the rule E masks'})",
                 equal=200, digest=digest, source=str(src))  # fmt: skip
    return manifest, check


def build_params(case: dict, d: Path) -> tuple[dict, dict]:
    source = by_sha(case["source_csv"])
    rows = read_rows(source)
    deviations = {}
    if case["route"] == "script":
        # the archived run's six overrides (images + GPU scheduling), as track_worker.py applies them
        overrides = dict(json.loads(case["receipt"].read_text())["path_and_scheduler_overrides"])
        for key in ("track_bead_image_folder", "track_intensity_image_folder"):
            deviations[key] = dict(original=overrides[key], now=str(IMAGES), reason="the images are a job input")
            overrides[key] = str(IMAGES)
        for key in BATCH_PATH_ROWS:  # the source names /data/lattice_aics61_full: never let anything write there
            now = str(d) if key == "project_root" else str(d / "paths_csv/file_list.csv")
            deviations[key] = dict(original="(source CSV value)", now=now, reason="not another project's folder")
            overrides[key] = now
    else:
        overrides = {k: str(d / "paths_csv/file_list.csv") for k in BATCH_PATH_ROWS[1:]}
        overrides.update(project_root=str(d), track_bead_image_folder=str(IMAGES),
                         track_intensity_image_folder=str(IMAGES), track_masks_folder=f"segmented/{VARIANT}")  # fmt: skip
    params = {r["Parameter"]: r["Value"] for r in rows}
    missing = sorted(set(overrides) - set(params))
    assert not missing, f"override rows absent from {source}: {missing}"
    before = dict(params)
    for k in BATCH_PATH_ROWS:
        if case["route"] == "script":
            deviations[k]["original"] = before[k]
    params.update(overrides)
    foreign = {k: v for k, v in params.items() if "/data/" in v and not v.startswith(f"{DATA}/")}
    assert not foreign, f"rows that would name another /data folder: {foreign}"
    for r in rows:
        r["Value"] = params[r["Parameter"]]
    out = d / "configs/processing_parameters.csv"
    write_rows(out, rows)
    shutil.copy2(out, d / "configs/processing_parameters.as_written.csv")  # bfs batch migrates its CSV in place
    info = dict(
        source_csv=str(source),
        source_parameter_sha256=case["source_csv"],
        written_csv=str(out),
        written_csv_sha256=sha256(out),
        written_csv_equals=None,  # the path rows differ from the original run's CSV by construction
        original_run_csv_sha256=STEP3_CSV_SHA if case["route"] == "script" else None,
        overrides={k: dict(source=before[k], run=v) for k, v in overrides.items()},
        deviations_from_original=deviations,
    )
    if case["route"] == "batch":
        flist = by_sha(case["file_list"])
        lines = flist.read_text(encoding="utf-8").replace("\r\n", "\n").splitlines()
        header, body = lines[0], lines[1:]
        # as track_worker.py: the F:\ folder in /mnt/f/ form; bfs batch only takes the position name from it
        fixed = [re.sub(r"^F:\\", "/mnt/f/", x).replace("\\", "/") if x.startswith("F:\\") else x for x in body]
        (d / "paths_csv").mkdir(parents=True, exist_ok=True)
        (d / "paths_csv/file_list.csv").write_text("\n".join([header, *fixed]) + "\n", encoding="utf-8")
        info["file_list"] = dict(source=str(flist), source_sha256=case["file_list"],
                                 run=str(d / "paths_csv/file_list.csv"),
                                 rewritten="F:\\ folder written as /mnt/f/, as the workstation rerun did (never opened)")  # fmt: skip
    return params, info


def package_versions() -> dict:
    import importlib

    versions = {}
    for name in ("numpy", "scipy", "pandas", "cupy", "tifffile", "skimage", "numba", "torch", "zarr", "imagecodecs"):
        try:
            versions[name] = getattr(importlib.import_module(name), "__version__", "?")
        except Exception as exc:  # noqa: BLE001 -- recorded
            versions[name] = f"unavailable: {type(exc).__name__}"
    return versions


def environment() -> dict:
    import bfs2

    try:
        smi = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,name,driver_version,memory.used,memory.free",
                              "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()  # fmt: skip
    except OSError as exc:  # no driver tools (the CPU dry run); recorded, not fatal
        smi = f"unavailable: {exc}"
    return dict(python=sys.version, executable=sys.executable, bfs2_file=bfs2.__file__,
                bfs2_version=getattr(bfs2, "__version__", None), packages="recorded after tracking",
                platform=platform.platform(), hostname=socket.gethostname(), cwd=os.getcwd(),
                env={k: os.environ.get(k) for k in ("CUDA_VISIBLE_DEVICES", "PYTHONPATH", "BEAKER_JOB_ID",
                                                     "BEAKER_WORKLOAD_ID", "BFS2_TRT_CACHE_DIR")},
                nvidia_smi=smi)  # fmt: skip


def consistency(json_path: Path, timepoints, out: Path) -> dict:
    import numpy as np

    from bfs2.tracking.file_utils import read_tiff_volume, strip_stack
    from bfs2.tracking.orchestrator import _tracked_labels

    raw = json.loads(json_path.read_text())
    expected = {t: set() for t in timepoints}
    for tid, rows in raw["tracks"].items():
        times = [int(r["timepoint"]) for r in rows]
        assert len(times) == len(set(times)), f"track {tid} has two records in one frame"
        for t in times:
            expected.setdefault(t, set()).add(int(tid))
    files = sorted(json_path.parent.glob("*_tracked.tif"))

    def check(path):
        tp = int(re.search(r"_T(\d+)", path.name).group(1))
        stack = strip_stack(path)
        actual = (set(map(int, _tracked_labels(stack))) if stack is not None
                  else set(map(int, np.unique(read_tiff_volume(path)))) - {0})  # fmt: skip
        return dict(timepoint=tp, mask_ids=len(actual), json_ids=len(expected.get(tp, ())),
                    missing=" ".join(map(str, sorted(expected.get(tp, set()) - actual))),
                    extra=" ".join(map(str, sorted(actual - expected.get(tp, set())))))  # fmt: skip

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(check, files))
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    bad = [r["timepoint"] for r in results if r["missing"] or r["extra"]]
    return dict(tracked_tifs=len(files), frames_consistent=len(results) - len(bad), inconsistent_timepoints=bad)


def voxel_audit(json_path: Path, source_dir: Path, out: Path) -> list:
    """The reviewed T210 division in voxels (track_worker.py, from the archived verify_exports.py)."""
    import numpy as np

    from bfs2.tracking.terminal_merge import _paired_blocks

    raw = json.loads(json_path.read_text())
    seeds = {"parent_at_T209": (209, 193), "daughter349_at_T210": (210, 208), "daughter350_at_T210": (210, 205),
             "merged_object_at_T211": (211, 181)}  # fmt: skip
    tracked = {int(re.search(r"_T(\d+)", p.name).group(1)): p for p in json_path.parent.glob("*_tracked.tif")}
    source = {int(re.search(r"_T(\d+)", p.name).group(1)): p for p in source_dir.glob("*.tif")}
    index = {(int(r["timepoint"]), int(r.get("object_id", r["label_id"]))): int(tid)
             for tid, rows in raw["tracks"].items() for r in rows}  # fmt: skip
    case = []
    for tp in sorted({x[0] for x in seeds.values()}):
        counts = {role: dict(role=role, timepoint=tp, source_object_id=obj, candidate_track_id=index.get((tp, obj)),
                             source_voxels=0, correct_track_voxels_within_source=0, total_candidate_track_voxels=0,
                             overlapping_track_ids={})
                  for role, (t, obj) in seeds.items() if t == tp}  # fmt: skip
        for source_block, tracked_block in _paired_blocks(source[tp], tracked[tp]):
            for item in counts.values():
                region = source_block == item["source_object_id"]
                item["source_voxels"] += int(region.sum())
                ids, n = np.unique(tracked_block[region], return_counts=True)
                for label, count in zip(ids, n, strict=True):
                    key = str(int(label))
                    item["overlapping_track_ids"][key] = item["overlapping_track_ids"].get(key, 0) + int(count)
                tid = item["candidate_track_id"]
                if tid is not None:
                    item["correct_track_voxels_within_source"] += int(((tracked_block == tid) & region).sum())
                    item["total_candidate_track_voxels"] += int((tracked_block == tid).sum())
        for item in counts.values():
            item["source_coverage"] = (item["correct_track_voxels_within_source"] / item["source_voxels"]
                                       if item["source_voxels"] else None)  # fmt: skip
            case.append(item)
    write_json(out, case)
    return case


def run_case(name: str) -> int:
    case, d = CASES[name], OUT / name
    assert not d.exists() or not any(d.iterdir()), f"{d} is not empty"
    d.mkdir(parents=True, exist_ok=True)
    os.chdir(d)  # nothing a run writes relative to cwd lands elsewhere
    import bfs2

    tree = TREE_8EC if case["tree"] == "8ec5ffe75" else APP
    assert Path(bfs2.__file__).resolve().is_relative_to(tree.resolve()), f"bfs2 is {bfs2.__file__}, not in {tree}"
    py_digest, py_files = tree_digest(Path(bfs2.__file__).resolve().parents[1], "*.py")
    identity = dict(kind="image install" if case["tree"] == "image" else "git archive export (uploaded)",
                    root=str(Path(bfs2.__file__).resolve().parents[1]), py_digest=py_digest, py_files=py_files,
                    note="py_digest = sha256 of the sorted '<sha256>  bfs2/<rel>' lines of every bfs2 *.py; the "
                         "post step checks it against `git archive <commit> bfs2` of the release commit")  # fmt: skip
    if case["tree"] == "8ec5ffe75":
        all_digest, n = tree_digest(TREE_8EC, "*")
        identity.update(commit=FIG5_SHA, all_files_digest=all_digest, files=n, bytes_equal_to_git_archive=all_digest == TREE_8EC_DIGEST)  # fmt: skip
    receipt = dict(case=name, s3_row=case["s3_row"], route=case["route"],
                   code_sha=FIG5_SHA if case["tree"] == "8ec5ffe75" else f"image-py:{py_digest}",
                   bfs_import=bfs2.__file__, tree=str(tree), tree_identity=identity, status="preparing",
                   started_unix=time.time(), environment=environment(), runner="beaker job (tables3_cases.py)")  # fmt: skip
    write_json(d / "run_receipt.json", receipt)
    print("bfs2", bfs2.__file__, "py digest", py_digest, flush=True)
    try:
        masks = d / "segmented" / VARIANT / POSITION
        receipt["input_masks"], receipt["input_mask_check"] = copy_masks(case, masks)
        receipt["source_project"] = "job inputs (see input_mask_check.source)"
        # hashed once per job by `check` (48 GB; the local rerun cached them the same way)
        checked = json.loads((OUT / "input_check.json").read_text())["images"]
        assert checked["digest"] == IMAGES_DIGEST and checked["folder"] == str(IMAGES), "run `check` first"
        receipt["intensity_and_bead_images"] = dict(folder=str(IMAGES), files=checked["files"],
                                                    bytes=checked["bytes"], sha256_of_list=checked["digest"],
                                                    sha256_list=str(OUT / "input_check.json"),
                                                    pinned=IMAGES_DIGEST)  # fmt: skip
        params, receipt["parameters"] = build_params(case, d)
        receipt["source_parameter_sha256"] = case["source_csv"]
        receipt["path_and_scheduler_overrides"] = {k: v["run"] for k, v in receipt["parameters"]["overrides"].items()}
        if os.environ.get("TABLES3_DRY") == "1":  # the workstation dry run: everything up to the tracking call
            if case["route"] == "script":
                from bfs2.adapters.params_adapter import params_to_tracking_request

                request = params_to_tracking_request(params, masks_dir=masks, output_dir=d / "tracked", channel="C1")
                (d / "resolved_request.json").write_text(json.dumps(dataclasses.asdict(request), default=str, indent=2))
            receipt["status"] = "dry run: not tracked"
            write_json(d / "run_receipt.json", receipt)
            print("DRY", name, "prepared; not tracked", flush=True)
            return 0
        receipt["status"] = "running"
        write_json(d / "run_receipt.json", receipt)
        print("START", name, case["route"], flush=True)
        t0 = time.time()
        if case["route"] == "script":
            from bfs2.adapters.params_adapter import params_to_tracking_request
            from bfs2.api import run_tracking

            request = params_to_tracking_request(params, masks_dir=masks, output_dir=d / "tracked", channel="C1")
            (d / "resolved_request.json").write_text(json.dumps(dataclasses.asdict(request), default=str, indent=2))
            result = run_tracking(request)
            receipt["result"] = dataclasses.asdict(result) if dataclasses.is_dataclass(result) else str(result)
            if not result.success:
                raise RuntimeError(result.error_message)
        else:
            cmd = [sys.executable, "-m", "bfs2.cli", "batch", str(d / "configs/processing_parameters.csv"),
                   str(d / "paths_csv/file_list.csv"), "--stages", "track", "--output-dir", str(d)]  # fmt: skip
            receipt["command"] = cmd
            rc = subprocess.run(cmd, cwd=d).returncode
            receipt["result"] = dict(returncode=rc)
            if rc != 0:
                raise RuntimeError(f"bfs batch exited {rc}")
            provenance = sorted(d.rglob("provenance_tracking_*.json"))
            assert len(provenance) == 1, f"expected one tracking provenance record, found {provenance}"
            record = json.loads(provenance[0].read_text())
            assert record.get("success") is True, f"provenance says success={record.get('success')}"
            (d / "resolved_request.json").write_text(json.dumps(record.get("request_params"), indent=2))
            receipt["parameters"]["csv_after_bfs_batch_sha256"] = sha256(d / "configs/processing_parameters.csv")
        receipt["elapsed_seconds"] = time.time() - t0
        receipt["environment"]["packages"] = package_versions()
        found = sorted((d / "tracked").rglob("tracking_data.json"))
        assert len(found) == 1, f"expected one tracking_data.json, found {found}"
        jp = found[0]
        raw = json.loads(jp.read_text())
        digest = sha256(jp)
        receipt["output"] = dict(tracking_json=str(jp), sha256=digest, raw_track_ids=len(raw["tracks"]),
                                 observations=sum(map(len, raw["tracks"].values())),
                                 original_sha256=case["original_json_sha"],
                                 byte_identical_to_original=digest == case["original_json_sha"])  # fmt: skip
        print("TRACKED", digest, "identical to original:", digest == case["original_json_sha"], flush=True)
        timepoints = sorted(int(re.search(r"_T(\d+)", m["name"]).group(1)) for m in receipt["input_masks"])
        receipt["mask_json_consistency"] = consistency(jp, timepoints, d / "mask_json_consistency.csv")
        if case["voxel_audit"]:
            voxel_audit(jp, masks, d / "case_voxel_audit.json")
            receipt["case_voxel_audit"] = str(d / "case_voxel_audit.json")
        receipt["tree_unchanged"] = tree_digest(Path(bfs2.__file__).resolve().parents[1], "*.py")[0] == py_digest
        receipt["status"] = "complete"
        receipt["finished_unix"] = time.time()
        write_json(d / "run_receipt.json", receipt)
        write_json(d / "DONE", dict(case=name, sha256=digest,
                                    byte_identical_to_original=receipt["output"]["byte_identical_to_original"],
                                    consistent=not receipt["mask_json_consistency"]["inconsistent_timepoints"],
                                    seconds=round(receipt["elapsed_seconds"], 1)))  # fmt: skip
        print("COMPLETE", name, round(receipt["elapsed_seconds"], 1), flush=True)
        return 0
    except BaseException as exc:  # noqa: BLE001 -- recorded in the receipt; the case exits 1
        receipt.update(status="failed", error=repr(exc), finished_unix=time.time())
        receipt["environment"]["packages"] = package_versions()
        write_json(d / "run_receipt.json", receipt)
        traceback.print_exc()
        return 1


def main() -> int:
    if len(sys.argv) == 2 and sys.argv[1] == "check":
        report = check_inputs()
        OUT.mkdir(parents=True, exist_ok=True)
        write_json(OUT / "input_check.json", report)
        print(
            json.dumps(
                {
                    k: {kk: vv for kk, vv in v.items() if kk != "list"} if isinstance(v, dict) else v
                    for k, v in report.items()
                },
                indent=1,
                default=str,
            )
        )
        return 0
    if len(sys.argv) == 3 and sys.argv[1] == "run" and sys.argv[2] in CASES:
        return run_case(sys.argv[2])
    raise SystemExit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
