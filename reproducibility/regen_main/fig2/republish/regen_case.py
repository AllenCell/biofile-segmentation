"""Republish run, Figure 2 (and S2/S3): regenerate ONE published nuclear mask on BFS main + #857.

Mirrors the runner the published masks came from, F:/BFS_final_figures_20260921/run_nuclear_benchmark.run
(not `bfs batch`), exactly as the earlier comparison harness regen_main/fig2/scripts/regen_fig2.py did:
  * params = the published run's own processing_parameters.csv (the dict that runner passed; for the 40
    validated replacements it is the diagnostics/ run's CSV, which carries the replacement settings), plus the
    two rows the pinned paper_params CSVs add (seg_tile_grid=cellpose, seg_tile_grid_halo=False), plus every
    --set (the job list passes --set seg_roi_extend_dim_edges=False); project_root and the GPU index rewritten;
  * the checkpoint is loaded through CellposeModel(pretrained_model=...) and asserted (path and sha256);
  * the engine is compile_model_trt(..., batch_size=32, in_channels=1) with cache_dir
    <engines>/<checkpoint name>/ (the shared republish engine folder). A plan already there is loaded; when none
    is there the first case builds it (with the timing cache replayed if one is present, #834) under an flock,
    and later cases load it. A PyTorch fallback is refused;
  * orchestrator.run_segmentation(nuclei_input_override=<TIFF>, nuclei_cp_model=<wrapper>) is called exactly as
    the runner did; one eval() call is asserted and recorded (input sha256, shape, kwargs);
  * detect_roi_smart is wrapped (pass-through) to record the extend_dim_edges value it received and the box it
    returned, so the receipt proves seg_roi_extend_dim_edges=False reached the ROI detector;
  * masks are written with the publication's writer (zstd 3 + predictor, ZYX spacing), so file sha256 is
    comparable with the published file.
Writes <out>/{nuclei.tif, processing_parameters.csv, result.json} and, last, <out>/DONE.
Run from the tree root with PYTHONPATH=<tree>; asserts bfs2.__file__ is inside --tree.
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import logging
import os
import sys
import threading
import time
from pathlib import Path

PINNED_EXTRA = {"seg_tile_grid": "cellpose", "seg_tile_grid_halo": "False"}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for part in iter(lambda: f.read(8 << 20), b""):
            h.update(part)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=1, default=str), encoding="utf-8")
    tmp.replace(path)


def compressed_mask(path, mask, spacing):
    """The publication's writer (scripts/caax_parameter_sweep.compressed_mask at ef0a2c2b)."""
    import numpy as np
    import tifffile

    assert mask.ndim == 3 and mask.dtype.kind in "ui" and mask.min() >= 0
    arr = mask.astype(np.uint16 if int(mask.max()) <= 65535 else np.uint32, copy=False)
    path = Path(path)
    temp = path.with_name(path.stem + ".partial.tif")
    tifffile.imwrite(
        temp,
        arr,
        compression="zstd",
        compressionargs={"level": 3},
        predictor=True,
        photometric="minisblack",
        metadata={"axes": "ZYX", "spacing": spacing[0], "unit": "um"},
        resolution=(1 / spacing[2], 1 / spacing[1]),
        maxworkers=2,
    )
    restored = tifffile.imread(temp, maxworkers=2)
    assert restored.dtype == arr.dtype and np.array_equal(arr, restored), "Lossless round trip failed"
    del restored
    temp.replace(path)
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": digest(path),
        "voxel_sha256": hashlib.sha256(np.ascontiguousarray(arr).data).hexdigest(),
        "shape_zyx": list(arr.shape),
        "dtype": str(arr.dtype),
        "n_objects": int(len(np.unique(arr)) - 1),
    }


def csv_params(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return {r["Parameter"]: r["Value"] for r in csv.DictReader(f)}


class FreeMemorySampler(threading.Thread):
    """Lowest free device memory seen while the case runs (estimate of this process's peak use)."""

    def __init__(self, torch, device):
        super().__init__(daemon=True)
        self.torch, self.device, self.stop, self.min_free = torch, device, threading.Event(), None

    def run(self):
        while not self.stop.is_set():
            try:
                free = self.torch.cuda.mem_get_info(self.device)[0]
                self.min_free = free if self.min_free is None else min(self.min_free, free)
            except Exception:
                pass
            self.stop.wait(0.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", required=True)
    ap.add_argument("--cases", required=True, help="republish cases.csv (has case_id)")
    ap.add_argument("--case-id", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--engines", required=True, help="shared engine root; cache_dir = <engines>/<checkpoint name>")
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--done-file", default="DONE")
    a = ap.parse_args()
    t_start = time.time()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    done = out / a.done_file
    if done.exists():
        print(f"already done: {done}")
        return
    rows = [r for r in csv.DictReader(open(a.cases, newline="")) if r["case_id"] == a.case_id]
    assert len(rows) == 1, f"case {a.case_id}: {len(rows)} rows in {a.cases}"
    case = rows[0]
    extra = dict(kv.split("=", 1) for kv in a.set)
    gpu = 0

    import torch

    assert torch.cuda.device_count() >= 1, "no visible CUDA device"
    torch.set_num_threads(4)
    torch.cuda.set_device(gpu)
    # cuBLAS handles before the first CuPy import (CLAUDE.md: Windows + Blackwell); harmless on Linux.
    x = torch.ones((16, 16), device=f"cuda:{gpu}")
    torch.matmul(x, x)
    torch.bmm(x[None], x[None])
    torch.cuda.synchronize(gpu)
    free_before_model = torch.cuda.mem_get_info(gpu)[0]

    import bfs2

    tree = Path(a.tree).resolve()
    assert Path(bfs2.__file__).resolve().is_relative_to(tree), (bfs2.__file__, tree)
    import numpy as np

    from bfs2.config.params_io import get_param
    from bfs2.segmentation import orchestrator as orch
    from bfs2.segmentation import roi_detection
    from bfs2.segmentation import trt_compile as tc
    from cellpose import models

    logging.basicConfig(
        level=logging.INFO,
        force=True,
        handlers=[logging.StreamHandler(sys.stdout)],
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    log = logging.getLogger("regen_case")
    log.info(
        "CASE %s tree=%s bfs2=%s CUDA_VISIBLE_DEVICES=%s",
        a.case_id,
        tree,
        bfs2.__file__,
        os.environ.get("CUDA_VISIBLE_DEVICES"),
    )

    ckpt = Path(case["checkpoint"])
    # make_jobs.py hashed each checkpoint once (= the published receipts' sha256) and recorded size + mtime;
    # re-hashing ~1 GB over /mnt/f in every case would hold the GPU slot ~20 s per case.
    st = ckpt.stat()
    assert (st.st_size, st.st_mtime_ns) == (int(case["checkpoint_size"]), int(case["checkpoint_mtime_ns"])), (
        "checkpoint changed since make_jobs.py hashed it"
    )
    weights_sha = case["checkpoint_sha256"]
    src_stat = Path(case["input_path"]).stat()
    assert (src_stat.st_size, src_stat.st_mtime_ns) == (int(case["input_size"]), int(case["input_mtime_ns"])), (
        "input changed since make_jobs.py recorded it"
    )

    params = csv_params(case["published_params_csv"])
    params.update(PINNED_EXTRA)
    params.update(extra)
    bf16 = params["seg_use_bfloat16"].lower() == "true"
    params.update(seg_gpu_devices=str(gpu), seg_gpu_device=str(gpu), project_root=str(out / "_project"))
    (out / "_project").mkdir(exist_ok=True)
    extend_param = get_param(params, "seg_roi_extend_dim_edges", True)
    log.info("seg_roi_extend_dim_edges as the orchestrator reads it: %r", extend_param)
    with (out / "processing_parameters.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["Parameter", "Value"])
        w.writeheader()
        w.writerows({"Parameter": k, "Value": v} for k, v in sorted(params.items()))

    model = models.CellposeModel(
        gpu=True, pretrained_model=str(ckpt), device=torch.device(f"cuda:{gpu}"), use_bfloat16=bf16
    )
    assert Path(model.pretrained_model).resolve() == ckpt.resolve(), model.pretrained_model
    tile = 256 if model.backbone == "sam_vitl" else 384
    batch = int(params["seg_batch_size"])
    cache = Path(a.engines) / ckpt.name
    cache.mkdir(parents=True, exist_ok=True)
    plan_name = tc._plan_filename(batch, tile, False, ckpt.name, 1)
    plan_path = cache / tc._gpu_cache_subdir(gpu) / plan_name
    t0 = time.time()
    with open(cache / ".build.lock", "w") as lockf:
        fcntl.flock(lockf, fcntl.LOCK_EX)  # one builder per model across concurrent cases; loads are short
        lock_wait = time.time() - t0
        before = digest(plan_path) if plan_path.exists() else None
        timing = plan_path.with_suffix(".timing")
        timing_before = digest(timing) if timing.exists() else None
        tc.compile_model_trt(
            model,
            cache_dir=cache,
            device_id=gpu,
            use_bfloat16=bf16,
            batch_size=batch,
            model_name=ckpt.name,
            in_channels=1,
        )
        after = digest(plan_path) if plan_path.exists() else None
    assert type(model.net).__name__ == "TRTEngineModule", "Refusing silent TensorRT fallback"
    assert after is not None and (before is None or before == after), (before, after)
    engine = {
        "backbone": model.backbone,
        "bf16_flag": bf16,
        "tile": tile,
        "batch": batch,
        "mode": "compile_model_trt",
        "cache_dir": str(cache),
        "plan": str(plan_path),
        "plan_sha256": after,
        "built": before is None,
        "timing_cache": str(timing),
        "timing_cache_sha256_before": timing_before,
        "timing_cache_sha256_after": digest(timing) if timing.exists() else None,
        "lock_wait_seconds": lock_wait,
        "compile_or_load_seconds": time.time() - t0 - lock_wait,
    }
    probe = torch.zeros((1, 1, tile, tile), device=f"cuda:{gpu}", dtype=model.net.dtype)
    with torch.no_grad():
        pout = model.net(probe)[0]
    assert tuple(pout.shape) == (1, 3, tile, tile) and torch.isfinite(pout).all()
    del probe, pout
    engine["io_dtype"] = str(model.net.dtype)
    log.info("ENGINE %s plan=%s sha256=%s", "BUILT" if engine["built"] else "LOADED", plan_path, after)

    calls, roi_calls = [], []

    class Capture:
        def __getattr__(self, key):
            return getattr(model, key)

        def eval(self, volume, **kwargs):
            rec = {
                "input_shape": list(volume.shape),
                "input_dtype": str(volume.dtype),
                "input_sha256": hashlib.sha256(np.ascontiguousarray(volume).tobytes()).hexdigest(),
                "kwargs": kwargs,
                "engine": type(model.net).__name__,
            }
            t = time.time()
            output = model.eval(volume, **kwargs)
            rec["eval_seconds"] = time.time() - t
            calls.append(rec)
            return output

    real_detect = orch.detect_roi_smart

    def recording_detect(volume, *args, **kwargs):
        result = real_detect(volume, *args, **kwargs)
        box = result[0] if kwargs.get("return_mask") else result
        rec = {
            "extend_dim_edges": kwargs.get("extend_dim_edges", "<not passed>"),
            "br_subtracted": kwargs.get("br_subtracted", False),
            "volume_shape": list(getattr(volume, "shape", [])),
            "box": None if box is None else [int(v) for v in box],
        }
        if box is not None and isinstance(volume, np.ndarray):
            try:  # diagnostic only: the box #825's growth would have given (the default True)
                rec["box_if_extended"] = [int(v) for v in roi_detection._extend_bounds_for_dim_edges(volume, *box)]
            except Exception as exc:  # pragma: no cover - never changes the run
                rec["box_if_extended"] = f"error: {exc}"
        roi_calls.append(rec)
        log.info("ROI detector called with extend_dim_edges=%r -> %s", rec["extend_dim_edges"], rec["box"])
        return result

    orch.detect_roi_smart = recording_detect
    import importlib.metadata as md

    versions = {}
    for p in ("torch", "tensorrt", "cellpose", "numpy", "scipy", "tifffile", "fastremap", "cupy-cuda13x", "pandas"):
        try:
            versions[p] = md.version(p)
        except md.PackageNotFoundError:
            versions[p] = None
    source = Path(case["input_path"])
    spacing = [float(v) for v in case["spacing_zyx_um"].split(",")]
    shape = [int(v) for v in case["shape_zyx"].split("x")]
    sampler = FreeMemorySampler(torch, gpu)
    sampler.start()
    start = time.time()
    masks, cell, _, _ = orch.run_segmentation(
        raw_path=str(source.parent),
        project_root=out / "_project",
        params=params,
        nuclei_channel=1,
        cyto_channel=0,
        nuclei_input_override=source,
        gpu_device=gpu,
        nuclei_cp_model=Capture(),
        output_dir_override=str(out),
    )
    orch.wait_for_pending_postprocess()
    seg_seconds = time.time() - start
    sampler.stop.set()
    sampler.join(2)
    assert cell is None and masks is not None and list(masks.shape) == shape, (getattr(masks, "shape", None), shape)
    assert len(calls) == 1, f"{len(calls)} eval calls"
    roi_enabled = str(params.get("seg_roi_enable", "")).lower() == "true"
    if roi_enabled:
        assert roi_calls, "ROI enabled but the detector was not called"
        assert all(r["extend_dim_edges"] is (extend_param is True) for r in roi_calls), roi_calls
    saved = compressed_mask(out / "nuclei.tif", masks, spacing)
    pub = json.loads((Path(case["published_mask"]).parent / "result.json").read_text())
    pub_call = pub["eval_calls"][0]
    kw = {k: v for k, v in calls[0]["kwargs"].items() if k != "compute_masks"}
    result = {
        "state": "complete",
        "case_id": a.case_id,
        "figure": "fig2",
        "record": case["record"],
        "power": case["power"],
        "model": case["model"],
        "input_condition": case["input"],
        "replacement": case["replacement"] == "True",
        "priority": case.get("priority"),
        "checkpoint": str(ckpt),
        "checkpoint_sha256": weights_sha,
        "checkpoint_check": "sha256 verified once by make_jobs.py; size and mtime_ns asserted here",
        "input_path": str(source),
        "input_size_mtime_ns": [src_stat.st_size, src_stat.st_mtime_ns],
        "input_check": "size and mtime_ns asserted against make_jobs.py; assemble verifies sha256",
        "published_input_sha256": case["input_sha256"],
        "params_source": case["published_params_csv"],
        "params_extra": {**PINNED_EXTRA, **extra},
        "params_csv_sha256": digest(out / "processing_parameters.csv"),
        "seg_roi_enable": roi_enabled,
        "seg_roi_extend_dim_edges_read": extend_param,
        "roi_calls": roi_calls,
        "tree": str(tree),
        "bfs2_file": bfs2.__file__,
        "python": sys.executable,
        "versions": versions,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu_name": torch.cuda.get_device_name(gpu),
        "gpu_free_bytes_before_model": free_before_model,
        "gpu_min_free_bytes_during_case": sampler.min_free,
        "torch_max_memory_reserved_bytes": torch.cuda.max_memory_reserved(gpu),
        "engine": engine,
        "eval_calls": calls,
        "eval_input_identical_to_published": calls[0]["input_sha256"] == pub_call["input_sha256"],
        "eval_shape_published": pub_call["input_shape"],
        "eval_kwargs_identical_to_published": kw == pub_call["kwargs"],
        "segmentation_seconds": seg_seconds,
        "process_seconds": time.time() - t_start,
        "files": {"nuclei": saved},
        "published": {"path": case["published_mask"], "sha256": case["published_sha256"]},
        "file_identical_to_published": saved["sha256"] == case["published_sha256"],
    }
    write_json(out / "result.json", result)
    log.info(
        "RESULT %s objects=%d eval_input_identical_to_published=%s file_identical_to_published=%s engine=%s seconds=%.1f",
        a.case_id,
        saved["n_objects"],
        result["eval_input_identical_to_published"],
        result["file_identical_to_published"],
        "built" if engine["built"] else "loaded",
        time.time() - t_start,
    )
    write_json(done, {"case_id": a.case_id, "nuclei_sha256": saved["sha256"], "finished": time.time()})


if __name__ == "__main__":
    main()
