"""Matched H2B inference using the BFS nucleus-only path and explicit fine-tuned checkpoints."""

from __future__ import annotations

import gc
import hashlib
import json
import logging
import time
from pathlib import Path

from caax_parameter_sweep import REPO, compressed_mask, digest, local, write_csv, write_json


def run(root, name, gpu):
    import torch

    torch.set_num_threads(4)
    torch.cuda.set_device(gpu)
    a = torch.ones((16, 16), device=f"cuda:{gpu}")
    torch.matmul(a, a)
    torch.bmm(a[None], a[None])
    torch.cuda.synchronize(gpu)
    import bfs2
    import numpy as np

    assert Path(bfs2.__file__).resolve().is_relative_to(REPO)
    from bfs2.segmentation import orchestrator as orch
    from bfs2.segmentation.trt_compile import TRTEngineModule, compile_model_trt
    from cellpose import models

    project = json.loads((root / "project.json").read_text())
    params = dict(project["base_params"])
    path = local(project["models"][name])
    assert digest(path) == project["model_sha256"][name]
    params.update(
        seg_model_nuc=str(path),
        seg_use_tensorrt="true",
        seg_downsample="2",
        seg_gpu_devices=str(gpu),
        seg_gpu_device=str(gpu),
        seg_gpu_slots_per_device="1",
        seg_gpu_auto_tune="false",
        seg_batch_workers="1",
        _seg_allow_compartment_split="false",
        seg_anisotropy_override="true",
        seg_anisotropy_override_value="3.09",
        seg_method="3d_flows",
        seg_nuclei_method="3d_flows",
        seg_run_nuclei="true",
        seg_run_cyto="false",
        seg_roi_source_channel_index="1",
        seg_save_preprocess_crops="false",
        seg_save_preprocess_seg_crops="false",
        project_root=str(root),
    )
    logging.basicConfig(
        level=logging.INFO,
        handlers=[
            logging.FileHandler(root / "logs/inference.log", encoding="utf-8"),
            logging.StreamHandler(),
        ],
        force=True,
    )
    model = models.CellposeModel(
        gpu=True,
        pretrained_model=str(path),
        device=torch.device(f"cuda:{gpu}"),
        use_bfloat16=params["seg_use_bfloat16"].lower() == "true",
    )
    assert Path(model.pretrained_model).resolve() == path.resolve()
    compile_model_trt(
        model,
        cache_dir=local(project["engine_cache_root"]) / f"H2B_{name}",
        device_id=gpu,
        use_bfloat16=params["seg_use_bfloat16"].lower() == "true",
        batch_size=int(params["seg_batch_size"]),
        model_name=path.name,
        in_channels=1,
    )
    assert isinstance(model.net, TRTEngineModule), "Refusing silent TensorRT fallback"
    tile = 256 if model.backbone == "sam_vitl" else 384
    probe = torch.zeros((1, 1, tile, tile), device=f"cuda:{gpu}", dtype=model.net.dtype)
    with torch.no_grad():
        out = model.net(probe)[0]
    assert tuple(out.shape) == (1, 3, tile, tile) and torch.isfinite(out).all()
    del probe, out
    calls = []

    class Capture:
        def __getattr__(self, key):
            return getattr(model, key)

        def eval(self, volume, **kwargs):
            receipt = {
                "input_shape": list(volume.shape),
                "input_sha256": hashlib.sha256(np.ascontiguousarray(volume).tobytes()).hexdigest(),
                "kwargs": kwargs,
                "engine": type(model.net).__name__,
            }
            output = model.eval(volume, **kwargs)
            calls.append(receipt)
            return output

    wrapped = Capture()
    write_json(
        root / "provenance/engine.json",
        {
            "checkpoint": str(path),
            "sha256": digest(path),
            "backbone": model.backbone,
            "gpu": gpu,
            "channels": 1,
            "engine": type(model.net).__name__,
        },
    )
    for record in project["records"]:
        params.update(record["inference_parameter_overrides"])
        dest = root / "runs" / record["id"]
        resultfile = dest / "result.json"
        if resultfile.exists() and json.loads(resultfile.read_text()).get("state") == "complete":
            continue
        dest.mkdir(parents=True, exist_ok=True)
        key = "ablation_h2b"
        source = local(record["layers"][key]["path"])
        assert digest(source) == record["layers"][key]["sha256"]
        start = time.time()
        calls.clear()
        write_json(
            root / "status.json",
            {"state": "running", "stack": record["id"], "model": name, "started": start},
        )
        write_csv(
            dest / "processing_parameters.csv",
            [{"Parameter": k, "Value": v} for k, v in sorted(params.items())],
        )
        masks, cell, _, _ = orch.run_segmentation(
            raw_path=str(source.parent),
            project_root=root,
            params=params,
            nuclei_channel=1,
            cyto_channel=0,
            nuclei_input_override=source,
            gpu_device=gpu,
            nuclei_cp_model=wrapped,
            output_dir_override=str(dest),
        )
        orch.wait_for_pending_postprocess()
        assert cell is None and masks is not None and list(masks.shape) == record["shape_zyx"]
        assert len(calls) == 1 and calls[0]["kwargs"]["anisotropy"] == 3.09
        assert calls[0]["kwargs"]["cellprob_threshold"] == 0.0
        saved = compressed_mask(dest / "nuclei.tif", masks, record["spacing_zyx_um"])
        write_json(
            resultfile,
            {
                "state": "complete",
                "figure": 2,
                "stack": record["id"],
                "model": name,
                "input_condition": project["input_condition"],
                "checkpoint": str(path),
                "checkpoint_sha256": project["model_sha256"][name],
                "input_path": str(source),
                "input_sha256": digest(source),
                "started": start,
                "seconds": time.time() - start,
                "eval_calls": calls,
                "files": {"nuclei": saved},
                "protocol": project["publication_protocol"],
            },
        )
        del masks
        gc.collect()
        torch.cuda.empty_cache()
    write_json(root / "complete.json", {"state": "complete", "time": time.time()})
