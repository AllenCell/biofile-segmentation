"""Regenerate ONE published Figure 3 mask set with BFS main + PR #857 (seg_roi_extend_dim_edges=False).

Derived from reproducibility/regen_main/fig3/regen_main_fig3.py (the previous agents' harness), which mirrors the
publication worker F:/BFS_final_figures_20260921/publication_caax_worker.py and the guide's regen harness
D:/BFS_tracking_figure/regen_test/tools/regen.py:

* inputs: restored = study.json h2b_denoised/caax_denoised; raw = raw_image (C0) and its C1 sibling, passed as
  nuclei_input_override/cyto_input_override to bfs2.segmentation.orchestrator.run_segmentation;
* parameters: the pinned D:/BFS_tracking_figure/paper_params/fig3/F3_<model>_<input>_cellpose.csv, with the GPU index
  and project_root replaced, plus the case's `set` (cases.jsonl): ALWAYS seg_roi_extend_dim_edges=False (#857; the
  pre-#825 ROI box), and seg_roi_enable=false for F3-L-S14/F3-L-S24 (study.json validated_replacements);
* CellposeModel(pretrained_model=...) + bfs2 compile_model_trt (TensorRT 11 plans from the shared engine folders),
  refusing a non-TensorRT fallback; the publication's CachedModel network/dynamics split; the publication's zstd
  writer; the harmonisation capture (cell/nuclei before harmonisation) and the expand_cells audit.

Different from the previous harness: one case per process (the scheduler runs one command per case), device 0 of
whatever CUDA_VISIBLE_DEVICES the scheduler sets, engines must be the ones pinned in ../engines.json (loaded, never
rebuilt or replaced), and the case FAILS (no DONE file) unless:
  - bfs2 is imported from the BFS main tree (defadd9e6) at the expected commit with no edits under bfs2/;
  - detect_roi_smart was called once with extend_dim_edges=False and returned the box the published run logged
    (or never called, for the two no-ROI scenes);
  - the nuclei and cell Cellpose eval inputs (sha256, shape) and kwargs equal the published receipt's.
So a finished case differs from the published one only by the TensorRT engine (TensorRT 11 vs 10).

usage (from the tree root): PYTHONPATH=<tree> python republish_case.py --case <case_id> [--out <dir>]
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import gc
import hashlib
import json
import logging
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

TREE = Path("/home/derekt/bfs_wt/main_v5")
TREE_HEAD = "defadd9e6"  # BFS main at the #864 merge (TensorRT 11.4, TRT_ENGINE_VERSION 5)
TOOLS = Path(__file__).resolve().parent
FIG = TOOLS.parent  # /mnt/d/BFS_repro_main_20261027/republish_v5/fig3
FIG_ROOT = Path("/mnt/f/BFS_final_figures_20260921")


def local(value):
    value = str(value).replace("\\", "/")
    if len(value) > 2 and value[1] == ":":
        return Path("/mnt") / value[0].lower() / value[3:]
    return Path(value)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for part in iter(lambda: f.read(8 << 20), b""):
            h.update(part)
    return h.hexdigest()


def digest_cached(path):
    """sha256 of a large immutable input (checkpoint, plan), cached by (path, size, mtime_ns, inode).

    Hashing two 1.2 GB checkpoints and two 0.6 GB plans over the 9p mounts cost ~40 s per case; a replaced or
    rewritten file changes size/mtime/inode and is hashed again.
    """
    st = Path(path).stat()
    key = f"{Path(path).resolve()}|{st.st_size}|{st.st_mtime_ns}|{st.st_ino}"
    cache = TOOLS / "hash_cache.jsonl"
    try:
        for line in cache.read_text().splitlines():
            entry = json.loads(line)
            if entry["key"] == key:
                return entry["sha256"]
    except (OSError, ValueError):
        pass
    sha = digest(path)
    with cache.open("a") as f:  # one short line per append: safe enough for two concurrent writers
        f.write(json.dumps({"key": key, "sha256": sha}) + "\n")
    return sha


def csv_params(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return {r["Parameter"]: r["Value"] for r in csv.DictReader(f)}


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=1, default=str), encoding="utf-8")
    tmp.replace(path)


def compressed_mask(path, mask, spacing):
    """Byte-for-byte the publication's writer (zstd 3 + predictor, ZYX spacing metadata)."""
    import numpy as np
    import tifffile

    arr = mask.astype(np.uint16 if int(mask.max()) <= 65535 else np.uint32, copy=False)
    path = Path(path)
    tifffile.imwrite(
        path,
        arr,
        compression="zstd",
        compressionargs={"level": 3},
        predictor=True,
        photometric="minisblack",
        metadata={"axes": "ZYX", "spacing": spacing[0], "unit": "um"},
        resolution=(1 / spacing[2], 1 / spacing[1]),
        maxworkers=2,
    )
    return {
        "path": str(path),
        "sha256": digest(path),
        "voxel_sha256": hashlib.sha256(np.ascontiguousarray(arr).data).hexdigest(),
        "shape": list(arr.shape),
        "dtype": str(arr.dtype),
        "n_objects": int(len(np.unique(arr)) - 1),
    }


class MemSampler(threading.Thread):
    """Lowest free memory on device 0 while the case runs (TensorRT allocates outside torch's allocator)."""

    def __init__(self):
        super().__init__(daemon=True)
        import torch

        self.torch, self.stop, self.min_free, self.total = torch, False, None, None

    def run(self):
        while not self.stop:
            try:
                free, total = self.torch.cuda.mem_get_info(0)
                self.total = total
                self.min_free = free if self.min_free is None else min(self.min_free, free)
            except Exception:
                pass
            time.sleep(0.5)


def wait_for_gpu(need_gb, max_wait_s, log):
    import torch

    t0 = time.time()
    while True:
        free = torch.cuda.mem_get_info(0)[0] / 2**30
        if free >= need_gb or time.time() - t0 > max_wait_s:
            if free < need_gb:
                log.warning("GPU free %.1f GB < %.1f GB after %.0f s; running anyway", free, need_gb, time.time() - t0)
            return free
        log.info("GPU free %.1f GB < %.1f GB; waiting 30 s", free, need_gb)
        time.sleep(30)


class Cached:
    """The Fig 3 publication's CachedModel network/dynamics split (eval without masks, then _compute_masks)."""

    def __init__(self, model, role):
        self.model, self.role, self.calls = model, role, []

    def __getattr__(self, key):
        return getattr(self.model, key)

    def eval(self, volume, **kwargs):
        import numpy as np

        rec = {
            "role": self.role,
            "input_shape": list(volume.shape),
            "input_sha256": hashlib.sha256(np.ascontiguousarray(volume).data).hexdigest(),
            "kwargs": dict(kwargs),
        }
        # main's eval_3d_flows passes compute_masks=not use_blockwise (seg_memfix "block" off -> True); the
        # publication passed nothing. The split below is the same either way.
        assert kwargs.pop("compute_masks", True), "seg_memfix block path: not the publication's split"
        _, flows, styles = self.model.eval(volume, **kwargs, compute_masks=False)
        assert kwargs["do_3D"] and kwargs.get("z_axis") == 0
        masks = self.model._compute_masks(
            tuple(flows[2].shape) + (2,),
            flows[1],
            flows[2],
            flow_threshold=kwargs.get("flow_threshold", 0.4),
            cellprob_threshold=kwargs["cellprob_threshold"],
            min_size=kwargs["min_size"],
            niter=kwargs.get("niter") or 200,
            do_3D=True,
        )
        self.calls.append(rec)
        return masks, flows, styles


def load_model(role, weights, pinned, params, channels, log):
    """CellposeModel + compile_model_trt from the shared engine folder; the plan must be the pinned one, loaded."""
    import torch
    from cellpose import models

    from bfs2.segmentation import trt_compile
    from bfs2.segmentation.trt_compile import TRTEngineModule, compile_model_trt

    assert digest_cached(weights) == pinned["weights_sha256"], (
        f"{weights} is not the checkpoint the {role} engine was built for"
    )
    bf16 = params["seg_use_bfloat16"].lower() == "true"
    assert not bf16, "the Figure 3 runs are FP16 (seg_use_bfloat16=False)"
    model = models.CellposeModel(
        gpu=True, pretrained_model=str(weights), device=torch.device("cuda:0"), use_bfloat16=bf16
    )
    assert Path(model.pretrained_model).resolve() == Path(weights).resolve(), model.pretrained_model
    bsize = 256 if model.backbone == "sam_vitl" else 384
    batch = int(params["seg_batch_size"])
    engine_dir = Path(pinned["engine_dir"])
    expected = (
        engine_dir
        / trt_compile._gpu_cache_subdir(0)
        / trt_compile._plan_filename(
            batch_size=batch, bsize=bsize, use_bfloat16=bf16, model_name=Path(weights).name, in_channels=channels
        )
    )
    assert str(expected) == pinned["plan"], f"tree expects {expected}, engines.json pins {pinned['plan']}"
    lock = os.open(engine_dir / ".compile.lock", os.O_CREAT | os.O_RDWR)
    t0 = time.time()
    fcntl.flock(lock, fcntl.LOCK_EX)  # never two processes building/replacing the same plan
    try:
        assert expected.exists(), f"pinned plan {expected} is missing: re-run seed_engines.py, do not rebuild here"
        before_sha = digest_cached(expected)
        assert before_sha == pinned["plan_sha256"], f"{expected} is not the pinned plan ({before_sha})"
        before = (expected.stat().st_size, expected.stat().st_mtime_ns)
        compile_model_trt(
            model,
            cache_dir=engine_dir,
            device_id=0,
            use_bfloat16=bf16,
            batch_size=batch,
            model_name=Path(weights).name,
            in_channels=channels,
        )
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        os.close(lock)
    assert isinstance(model.net, TRTEngineModule), "Refusing silent TensorRT fallback"
    after = (expected.stat().st_size, expected.stat().st_mtime_ns)
    assert after == before, "engine was rebuilt or replaced"
    probe = torch.zeros((1, channels, bsize, bsize), device="cuda:0", dtype=model.net.dtype)
    with torch.no_grad():
        out = model.net(probe)[0]
    assert tuple(out.shape) == (1, 3, bsize, bsize) and torch.isfinite(out).all()
    info = {
        "role": role,
        "engine": "loaded",
        "plan": str(expected),
        "plan_sha256": before_sha,
        "timing_cache": pinned.get("timing"),
        "timing_cache_sha256": pinned.get("timing_sha256"),
        "load_seconds": time.time() - t0,
        "weights": str(weights),
        "weights_sha256": pinned["weights_sha256"],
        "backbone": model.backbone,
        "engine_dtype": str(model.net.dtype),
    }
    log.info("ENGINE %s", json.dumps(info))
    return model, info


def tree_state(log):
    head = subprocess.run(["git", "-C", str(TREE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(
        ["git", "-C", str(TREE), "status", "--porcelain", "--", "bfs2"], capture_output=True, text=True
    ).stdout.strip()
    assert head.startswith(TREE_HEAD), f"{TREE} is at {head}, expected {TREE_HEAD}"
    assert not dirty, f"{TREE}/bfs2 has local changes:\n{dirty}"
    log.info("tree %s at %s, bfs2/ clean", TREE, head)
    return head


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True)
    ap.add_argument("--cases", default=str(TOOLS / "cases.jsonl"))
    ap.add_argument("--out", help="write here instead of the case's folder (determinism repeat); no DONE file")
    ap.add_argument("--max-gpu-wait", type=float, default=600)
    a = ap.parse_args()
    logging.basicConfig(
        level=logging.INFO,
        force=True,
        stream=sys.stdout,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    log = logging.getLogger("republish_fig3")
    c = next(
        json.loads(x) for x in Path(a.cases).read_text().splitlines() if x.strip() and json.loads(x)["case"] == a.case
    )
    out = Path(a.out) if a.out else Path(c["out"])
    done = out / "DONE"
    if done.exists() and not a.out:
        log.info("%s already done", a.case)
        return 0
    out.mkdir(parents=True, exist_ok=True)
    import torch  # cuBLAS handles before any CuPy import (CLAUDE.md: warm before bfs2)

    torch.set_num_threads(4)
    assert torch.cuda.device_count() >= 1, "no CUDA device visible"
    torch.cuda.set_device(0)
    x = torch.ones((16, 16), device="cuda:0")
    torch.matmul(x, x)
    torch.bmm(x[None], x[None])
    torch.cuda.synchronize(0)
    import bfs2

    assert Path(bfs2.__file__).resolve().is_relative_to(TREE), (bfs2.__file__, TREE)
    head = tree_state(log)
    from bfs2.segmentation import orchestrator as orch

    pins = json.loads((FIG / "engines.json").read_text())["engines"]
    rec = next(
        r for r in json.loads((FIG_ROOT / "study.json").read_text())["figure3"]["records"] if r["id"] == c["record"]
    )
    spacing = rec["spacing_zyx_um"]
    params = csv_params(local(c["params"]))
    assert local(params["seg_model_cyto"]) == local(pins[f"cell:{c['model']}"]["weights"]), (
        "pinned CSV names another model"
    )
    params.update(seg_gpu_devices="0", seg_gpu_device="0", project_root=str(out))
    params.update(c["set"])
    assert params["seg_roi_extend_dim_edges"] == "False", "every Figure 3 republish case runs with the pre-#825 ROI"
    from bfs2.config.params_io import get_param

    assert get_param(params, "seg_roi_extend_dim_edges", True) is False
    free = wait_for_gpu(c["est_gpu_gb"], a.max_gpu_wait, log)
    sampler = MemSampler()
    sampler.start()
    nuc_raw, nuc_info = load_model("nuclei", local(params["seg_model_nuc"]), pins["nuclei"], params, 1, log)
    cell_raw, cell_info = load_model(
        f"cell:{c['model']}", local(params["seg_model_cyto"]), pins[f"cell:{c['model']}"], params, 2, log
    )
    nuc_model, cell_model = Cached(nuc_raw, "nuclei"), Cached(cell_raw, "cell")

    captured = {"roi_calls": []}
    original = {
        k: getattr(orch, k) for k in ("harmonize_nuclei_cell_masks_fast", "expand_cells_to_nuclei", "detect_roi_smart")
    }

    def capture_harmonize(**kw):
        captured["cell"] = kw["cyto_masks"].copy()
        captured["nuclei"] = kw["nuclei_masks"].copy()
        return original["harmonize_nuclei_cell_masks_fast"](**kw)

    def capture_expansion(nuclei_masks, cyto_masks):
        result, audit = original["expand_cells_to_nuclei"](nuclei_masks, cyto_masks)
        captured["boundary_expansion"] = audit
        return result, audit

    def capture_roi(volume, *args, **kwargs):  # what run_segmentation actually hands the ROI detector
        result = original["detect_roi_smart"](volume, *args, **kwargs)
        roi = result[0] if kwargs.get("return_mask") else result
        captured["roi_calls"].append(
            {
                "extend_dim_edges": kwargs.get("extend_dim_edges", "<not passed: default True>"),
                "volume_shape": list(volume.shape),
                "roi": None if roi is None else [int(v) for v in roi],
            }
        )
        log.info("ROI DETECTOR CALL extend_dim_edges=%s -> %s", kwargs.get("extend_dim_edges"), roi)
        return result

    orch.harmonize_nuclei_cell_masks_fast = capture_harmonize
    orch.expand_cells_to_nuclei = capture_expansion
    orch.detect_roi_smart = capture_roi
    if c["input"] == "restored":
        h2b = local(rec["layers"]["h2b_denoised"]["path"])
        caax = local(rec["layers"]["caax_denoised"]["path"])
    else:  # publication_caax_worker.prepare_raw: raw_image is raw CAAX (C0); raw H2B is its C1 sibling
        caax = local(rec["layers"]["raw_image"]["path"])
        h2b = Path(str(caax).removesuffix("_C0_T0001.tif") + "_C1_T0001.tif")
    import importlib.metadata as md

    receipt = {
        "case": c,
        "params_csv": str(local(c["params"])),
        "params_csv_sha256": digest(local(c["params"])),
        "set": c["set"],
        "engines": {"nuclei": nuc_info, "cell": cell_info},
        "bfs2_file": bfs2.__file__,
        "tree": str(TREE),
        "tree_head": head,
        "python": sys.executable,
        "versions": {p: md.version(p) for p in ("cellpose", "torch", "tensorrt", "numpy", "tifffile", "scipy")},
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu_name": torch.cuda.get_device_name(0),
        "gpu_uuid": str(getattr(torch.cuda.get_device_properties(0), "uuid", "")),
        "gpu_free_gb_at_start": free,
        "started": time.time(),
        "inputs": {"h2b": str(h2b), "h2b_sha256": digest(h2b), "caax": str(caax), "caax_sha256": digest(caax)},
    }
    (out / "processing_parameters_used.csv").write_text(
        "Parameter,Value\n" + "".join(f'"{k}","{v}"\n' for k, v in sorted(params.items())), encoding="utf-8"
    )
    log.info("RUN START %s -> %s", a.case, out)
    t0 = time.time()
    nm, cm, _, _ = orch.run_segmentation(
        raw_path=str(h2b.parent),
        project_root=out,
        params=params,
        nuclei_channel=1,
        cyto_channel=0,
        nuclei_input_override=h2b,
        cyto_input_override=caax,
        gpu_device=0,
        nuclei_cp_model=nuc_model,
        cyto_cp_model=cell_model,
        output_dir_override=str(out),
    )
    orch.wait_for_pending_postprocess()
    for k, v in original.items():
        setattr(orch, k, v)
    receipt["seconds"] = time.time() - t0
    sampler.stop = True
    sampler.join(2)
    if sampler.min_free is not None:
        receipt["gpu_min_free_gb"] = sampler.min_free / 2**30
        receipt["gpu_used_by_case_gb_approx"] = free - sampler.min_free / 2**30  # other jobs on the card add noise
    assert nm is not None and list(nm.shape) == rec["shape_zyx"], (None if nm is None else nm.shape, rec["shape_zyx"])
    assert cm is not None and "cell" in captured, "no cell masks / harmonisation not reached"
    receipt["files"] = {
        "cell": compressed_mask(out / "cell.tif", cm, spacing),
        "cell_before_harmonization": compressed_mask(out / "cell_before_harmonization.tif", captured["cell"], spacing),
        "nuclei": compressed_mask(out / "nuclei.tif", nm, spacing),
        "nuclei_before_harmonization": compressed_mask(
            out / "nuclei_before_harmonization.tif", captured["nuclei"], spacing
        ),
    }
    receipt["boundary_expansion"] = captured.get("boundary_expansion")
    receipt["roi_calls"] = captured["roi_calls"]
    receipt["eval_calls"] = [
        {**cl, "kwargs": {k: v for k, v in cl["kwargs"].items()}} for cl in nuc_model.calls + cell_model.calls
    ]

    # ---- checks: everything but the engine must equal the published run ----
    checks = {}
    if c["set"].get("seg_roi_enable", "").lower() == "false":
        checks["roi"] = {"expected": "no ROI detection (seg_roi_enable=false)", "ok": receipt["roi_calls"] == []}
    else:
        calls = receipt["roi_calls"]
        checks["roi"] = {
            "published_box": c["published_roi"],
            "main_825_box": c["main_roi"],
            "regenerated_box": calls[0]["roi"] if len(calls) == 1 else calls,
            "extend_dim_edges_passed": calls[0]["extend_dim_edges"] if len(calls) == 1 else None,
            "ok": len(calls) == 1 and calls[0]["extend_dim_edges"] is False and calls[0]["roi"] == c["published_roi"],
        }
    pub_calls = json.loads((Path(c["published_dir"]) / "result.json").read_text())["eval_calls"]
    for role in ("nuclei", "cell"):
        pub = [x for x in pub_calls if x["role"] == role]
        new = [x for x in receipt["eval_calls"] if x["role"] == role]
        ok = len(pub) == 1 and len(new) == 1
        if ok:
            p, n = pub[0], new[0]
            pk = {k: v for k, v in p["kwargs"].items() if k != "compute_masks"}
            nk = json.loads(json.dumps({k: v for k, v in n["kwargs"].items() if k != "compute_masks"}, default=str))
            checks[f"{role}_eval"] = {
                "input_sha256_equal": n["input_sha256"] == p.get("unmodified_input_sha256", p["input_sha256"]),
                "input_shape_equal": n["input_shape"] == p["input_shape"],
                "kwargs_equal": nk == pk,
                "kwargs_diff": {k: (pk.get(k), nk.get(k)) for k in set(pk) | set(nk) if pk.get(k) != nk.get(k)},
            }
            ok = all(checks[f"{role}_eval"][k] for k in ("input_sha256_equal", "input_shape_equal", "kwargs_equal"))
        checks[f"{role}_eval"] = {**checks.get(f"{role}_eval", {}), "ok": ok, "n_calls": [len(pub), len(new)]}
    receipt["checks"] = checks
    receipt["ok"] = all(v["ok"] for v in checks.values())
    receipt["finished"] = time.time()
    write_json(out / "result.json", receipt)
    log.info("CHECKS %s", json.dumps(checks, default=str))
    log.info(
        "RUN DONE %s %.1fs %s",
        a.case,
        receipt["seconds"],
        json.dumps({k: (v["n_objects"], v["voxel_sha256"][:12]) for k, v in receipt["files"].items()}),
    )
    if not receipt["ok"]:
        log.error("CASE FAILED ITS CHECKS: no DONE file written (see result.json 'checks')")
        return 3
    if not a.out:
        write_json(
            done, {"case": a.case, "finished": receipt["finished"], "cell_sha256": receipt["files"]["cell"]["sha256"]}
        )
    del nm, cm
    gc.collect()
    return 0


if __name__ == "__main__":
    sys.exit(main())
