"""Run one Figure 4 republish line (one published job, or one registered F3-H-S10 correction) on BFS main + #857.

Adapted from regen_main/fig4/scripts/f4worker.py (the previous agent's harness). The published workers
(run_nuclear_benchmark.py / publication_caax_worker.py, copied unchanged into bin/workers/ apart from REPO, which
comes from F4_TREE, and the compute_masks pop in CachedModel.eval) do the work. This file only:
  1. builds the project root (= the case folder) from the published project.json(s) named in case.json: records
     filtered to the case, engine_cache_root -> <case>/engine_root, and three base_params rows:
       seg_tile_grid=cellpose, seg_tile_grid_halo=False  (the rows every Fig 2-4 pin appends), and
       seg_roi_extend_dim_edges=False                    (PR #857: the ROI box detection gave before #825);
  2. points <case>/engine_root/<sub> (the folder name the published worker composes: H2B_<m>, <m>_cell,
     <m>_nuclei) at the shared engine folder /mnt/d/BFS_repro_main_20261027/republish_v5/engines/<weights basename>/,
     checking weights.sha256 there against the checkpoint's sha256;
  3. builds a missing plan ONCE, under an exclusive flock on <shared>/<model>/.build.lock (the first case per
     model builds, every later case loads), with exactly the compile_model_trt call the worker makes;
  4. asserts bfs2.__file__ lies inside --tree, calls the published run()/worker(), then refuses to finish if any
     plan changed during the run (a case after the first must LOAD), and writes <case>/DONE only when every record
     has a complete result.json and its mask files.

Run from the tree root (cwd wins on sys.path):
  cd <tree> && PYTHONPATH=<tree>:<bin/workers> python republish_worker.py --case <case>/case.json --root <case> \
      --tree <tree> --engines /mnt/d/BFS_repro_main_20261027/republish_v5/engines --gpu 0
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

PIN_ADDITIONS = {"seg_tile_grid": "cellpose", "seg_tile_grid_halo": "False", "seg_roi_extend_dim_edges": "False"}
GPU_SUB = "trt_engines_NVIDIA_RTX_PRO_5000_Blackwell_sm120"
PER_RECORD = {"seg_roi_enable", "seg_flow_enable_percentile_stretch"}


def local(value):
    value = str(value).replace("\\", "/")
    if os.name != "nt" and len(value) > 2 and value[1] == ":":
        return Path("/mnt") / value[0].lower() / value[3:]
    return Path(value)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for part in iter(lambda: f.read(8 << 20), b""):
            h.update(part)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    tmp.replace(path)


def build_project(case):
    """The published project.json(s) -> one project holding exactly the case's records (f4worker's group logic)."""
    projects = [json.loads((local(s) / "project.json").read_text()) for s in case["sources"]]
    project = json.loads(json.dumps(projects[0]))
    for p in projects[1:]:
        for key in ["models", "model_sha256", "input_condition", "experiment", "publication_protocol"]:
            assert p.get(key) == project.get(key), (key, p.get(key), project.get(key))
        keys = set(p["base_params"]) | set(project["base_params"])
        bad = [k for k in keys if k not in PER_RECORD and p["base_params"].get(k) != project["base_params"].get(k)]
        assert not bad, bad
    project["records"] = []
    for i, rid in case["records"]:
        rec = next(r for r in projects[i]["records"] if r["id"] == rid)
        assert set(rec["inference_parameter_overrides"]) >= PER_RECORD, (rid, rec["inference_parameter_overrides"])
        project["records"].append(dict(rec, republish_source_project=str(case["sources"][i])))
    ids = [r["id"] for r in project["records"]]
    assert len(ids) == len(set(ids)) and ids, ids
    return project


def engine_specs(project, kind):
    """[(sub folder the worker composes, checkpoint path, sha256, input channels, role)]."""
    name = next(iter(project["models"]))
    model_path = local(project["models"][name])
    if kind == "nuclei":
        return [(f"H2B_{name}", model_path, project["model_sha256"][name], 1, "nuclei")]
    nuc = local(project["base_params"]["seg_model_nuc"])
    return [
        (f"{name}_nuclei", nuc, None, 1, "nuclei"),
        (f"{name}_cell", model_path, project["model_sha256"][name], 2, "cell"),
    ]


def plan_name(path, params, channels):
    bsize = 256 if "cpsam" in path.name else 384
    return f"{path.name}_c{channels}_b{int(params['seg_batch_size'])}_{bsize}x{bsize}_fp16_v5.plan"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--tree", required=True)
    ap.add_argument("--engines", required=True, help="shared engine folder (subfolder per weights basename)")
    ap.add_argument("--gpu", type=int, default=0)
    a = ap.parse_args()
    case_file, root, tree, shared = Path(a.case), Path(a.root), Path(a.tree), Path(a.engines)
    case = json.loads(case_file.read_text())
    os.environ["F4_TREE"] = str(tree)

    project = build_project(case)
    kind = case["kind"]
    changes = {"engine_cache_root": [project.get("engine_cache_root"), str(root / "engine_root")]}
    project["engine_cache_root"] = str(root / "engine_root")
    for k, v in PIN_ADDITIONS.items():
        changes[f"base_params.{k}"] = [project["base_params"].get(k, "<absent>"), v]
        project["base_params"][k] = v
    for d in ("logs", "provenance", "engine_root"):
        (root / d).mkdir(parents=True, exist_ok=True)
    pj = root / "project.json"
    if pj.exists():
        assert json.loads(pj.read_text()) == project, f"{pj} holds a different project; refusing to mix runs"
    else:
        write_json(pj, project)

    import bfs2

    assert Path(bfs2.__file__).resolve().is_relative_to(tree.resolve()), (bfs2.__file__, tree)

    # Engines: link, check weights, build a missing plan once under a lock.
    params = dict(project["base_params"])
    engines = []
    for sub, path, sha, channels, role in engine_specs(project, kind):
        assert path.is_file(), path
        wsha = sha or digest(path)
        mdir = shared / path.name
        mdir.mkdir(parents=True, exist_ok=True)
        link = root / "engine_root" / sub
        if not link.is_symlink():
            link.symlink_to(mdir, target_is_directory=True)
        assert link.resolve() == mdir.resolve(), (link, mdir)
        wfile = mdir / "weights.sha256"
        if wfile.exists():
            recorded = wfile.read_text().split()[0]
            assert recorded == wsha, f"{mdir} holds plans for weights {recorded}, this case needs {wsha} ({path})"
        plan = mdir / GPU_SUB / plan_name(path, params, channels)
        engines.append(
            {
                "sub": sub,
                "role": role,
                "weights": str(path),
                "weights_sha256": wsha,
                "dir": str(mdir),
                "plan": str(plan),
                "channels": channels,
            }
        )
    built = []
    for e in engines:
        plan = Path(e["plan"])
        if plan.exists():
            continue
        with (Path(e["dir"]) / ".build.lock").open("a") as lockf:
            print(f"ENGINE {plan.name}: missing, waiting for the build lock", flush=True)
            fcntl.flock(lockf, fcntl.LOCK_EX)
            if not plan.exists():  # another case may have built it while we waited
                prebuild(e, params, a.gpu)
                built.append(plan.name)
                wfile = Path(e["dir"]) / "weights.sha256"
                if not wfile.exists():
                    wfile.write_text(f"{e['weights_sha256']}  {e['weights']}\n")
            fcntl.flock(lockf, fcntl.LOCK_UN)
        assert plan.exists(), f"engine build produced no {plan}"
    for e in engines:
        p = Path(e["plan"])
        e["plan_sha256"] = digest(p)
        e["plan_bytes"], e["plan_mtime_ns"] = p.stat().st_size, p.stat().st_mtime_ns
        timing = p.with_suffix(".timing")
        e["timing_sha256"] = digest(timing) if timing.exists() else None

    import importlib.metadata as md
    import subprocess

    versions = {}
    for dist in ["torch", "tensorrt", "cellpose", "numpy", "scipy", "tifffile", "cupy-cuda13x", "scikit-image"]:
        try:
            versions[dist] = md.version(dist)
        except Exception:
            versions[dist] = None
    head = subprocess.run(["git", "-C", str(tree), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    name = next(iter(project["models"]))
    receipt = {
        "case_id": case["case_id"],
        "case_sha256": digest(case_file),
        "sources": case["sources"],
        "root": str(root),
        "tree": str(tree),
        "tree_head": head,
        "bfs2_file": bfs2.__file__,
        "python": sys.version,
        "versions": versions,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "threads": {k: os.environ.get(k) for k in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]},
        "records": [r["id"] for r in project["records"]],
        "model": name,
        "kind": kind,
        "project_changes": changes,
        "engines": engines,
        "engines_built_by_this_case": built,
        "started": time.time(),
    }
    write_json(root / "republish_receipt.json", receipt)

    memory = MemoryProbe(a.gpu, sum(e["plan_bytes"] for e in engines))
    memory.start()
    if kind == "caax":
        from publication_caax_worker import worker as run

        run(root, name, a.gpu, "sweep")
    else:
        from run_nuclear_benchmark import run

        run(root, name, a.gpu)
    memory.stop()
    receipt["gpu_memory_gb"] = memory.summary()

    # A case must LOAD the shared plans: any plan that changed during the run means the worker rebuilt it.
    for e in engines:
        p = Path(e["plan"])
        assert (p.stat().st_size, p.stat().st_mtime_ns) == (e["plan_bytes"], e["plan_mtime_ns"]), f"{p} changed"
    logs = sorted((root / "logs").glob("*.log"))
    text = "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in logs)
    rebuilt = [m for m in re.findall(r".*No cached engine found.*", text)]
    assert not rebuilt or built, f"the worker built an engine although a plan existed: {rebuilt[:2]}"
    assert "falling back to standard PyTorch" not in text, "TensorRT fell back to eager PyTorch"
    roi = re.findall(r"ROI detected: \(([^)]*)\)", text)

    outputs = {}
    for r in project["records"]:
        rid = r["id"]
        if kind == "caax":
            d = root / "runs" / name / rid / "a3.09_p-6_normal"
            masks = ["cell.tif", "nuclei.tif", "cell_before_harmonization.tif", "nuclei_before_harmonization.tif"]
        else:
            d = root / "runs" / rid
            masks = ["nuclei.tif"]
        res = json.loads((d / "result.json").read_text())
        assert res["state"] == "complete", (rid, res["state"])
        files = {}
        for m in masks:
            f = res["files"][m[:-4]]
            assert Path(f["path"]).is_file() and Path(f["path"]).stat().st_size == f["bytes"], f
            files[m[:-4]] = {k: f[k] for k in ("path", "sha256", "shape_zyx", "dtype")}
        outputs[rid] = {
            "dir": str(d),
            "seconds": res["seconds"],
            "files": files,
            "eval_calls": [
                {k: c.get(k) for k in ("role", "input_shape", "input_sha256", "unmodified_input_sha256", "engine")}
                for c in res["eval_calls"]
            ],
        }
    receipt.update(finished=time.time(), roi_logged=roi, outputs=outputs)
    write_json(root / "republish_receipt.json", receipt)
    write_json(
        root / "DONE",
        {
            "case_id": case["case_id"],
            "records": list(outputs),
            "finished": receipt["finished"],
            "engines": {e["sub"]: e["plan_sha256"] for e in engines},
        },
    )
    print("REPUBLISH_DONE", json.dumps({"case": case["case_id"], "records": list(outputs), "built": built}), flush=True)


class MemoryProbe:
    """Peak GPU memory of THIS process (WDDM hides per-process use from nvidia-smi): torch's reserved pool,
    CuPy's pool, and the TensorRT engines (weights + execution-context memory, which live outside both pools).
    Polled once a second on a daemon thread; the device-level minimum free is recorded too (shared GPU: noisy)."""

    def __init__(self, gpu, plan_bytes):
        import threading

        self.gpu, self.plan_bytes = gpu, plan_bytes
        self.peak, self.trt = {"torch_reserved": 0, "cupy_pool": 0, "device_used": 0}, {}
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=5)

    def _loop(self):
        import gc

        import torch

        n = 0
        while not self._stop.is_set():
            try:
                self.peak["torch_reserved"] = max(self.peak["torch_reserved"], torch.cuda.memory_reserved(self.gpu))
                free, total = torch.cuda.mem_get_info(self.gpu)
                self.peak["device_used"] = max(self.peak["device_used"], total - free)
                cp = sys.modules.get("cupy")
                if cp is not None:
                    self.peak["cupy_pool"] = max(self.peak["cupy_pool"], cp.get_default_memory_pool().total_bytes())
                if n % 20 == 0:
                    for o in gc.get_objects():
                        if type(o).__name__ == "TRTEngineModule" and id(o) not in self.trt:
                            eng = o._engine
                            act = getattr(eng, "device_memory_size_v2", None) or getattr(eng, "device_memory_size", 0)
                            self.trt[id(o)] = int(act)
            except Exception as exc:  # the probe must never fail a case
                self.peak["error"] = repr(exc)
            n += 1
            self._stop.wait(1.0)

    def summary(self):
        gb = {k: round(v / 2**30, 2) for k, v in self.peak.items() if isinstance(v, int)}
        gb["trt_activation"] = round(sum(self.trt.values()) / 2**30, 2)
        gb["trt_weights"] = round(self.plan_bytes / 2**30, 2)
        gb["trt_engines"] = round(gb["trt_activation"] + gb["trt_weights"], 2)
        gb["process_estimate"] = round(0.8 + gb["torch_reserved"] + gb["cupy_pool"] + gb["trt_engines"], 2)
        return gb


def prebuild(e, params, gpu):
    """Build one plan with exactly the worker's compile_model_trt call (the first case per model builds)."""
    import torch

    torch.cuda.set_device(gpu)
    x = torch.ones((16, 16), device=f"cuda:{gpu}")
    torch.matmul(x, x)
    torch.bmm(x[None], x[None])
    torch.cuda.synchronize(gpu)
    from cellpose import models

    from bfs2.segmentation.trt_compile import TRTEngineModule, compile_model_trt

    path = Path(e["weights"])
    bf16 = params["seg_use_bfloat16"].lower() == "true"
    model = models.CellposeModel(
        gpu=True, pretrained_model=str(path), device=torch.device(f"cuda:{gpu}"), use_bfloat16=bf16
    )
    assert Path(model.pretrained_model).resolve() == path.resolve()
    print(f"ENGINE {Path(e['plan']).name}: building into {e['dir']}", flush=True)
    compile_model_trt(
        model,
        cache_dir=Path(e["dir"]),
        device_id=gpu,
        use_bfloat16=bf16,
        batch_size=int(params["seg_batch_size"]),
        model_name=path.name,
        in_channels=e["channels"],
    )
    assert isinstance(model.net, TRTEngineModule), "TensorRT build failed; refusing silent fallback"
    del model
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
