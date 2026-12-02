"""Controlled Figure 3 cell-model evaluation through the BFS headless pipeline."""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import logging
import os
import sys
import time
from pathlib import Path

REPO = Path(os.environ["F4_TREE"])  # regen_main: tree under test, set by f4worker.py
sys.path.insert(0, str(REPO))
IDS = ["F3-H-S07", "F3-H-S22", "F3-L-S00", "F3-L-S01"]


def local(value):
    value = str(value).replace("\\", "/")
    if os.name == "nt" and value.startswith("/mnt/") and len(value) > 6 and value[6] == "/":
        return Path(value[5].upper() + ":/" + value[7:])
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
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def csv_params(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return {r["Parameter"]: r["Value"] for r in csv.DictReader(f)}


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def prepare(root):
    import shutil

    root.mkdir(parents=True, exist_ok=False)
    (root / "provenance").mkdir()
    (root / "logs").mkdir()
    sources = {
        "high": local("F:/CAAX_FineTuning/processing_parameters.csv"),
        "low": local("F:/Project_3.13_single tp_3.15%_488_40.7%_640/configs/processing_parameters.csv"),
    }
    params = {k: csv_params(v) for k, v in sources.items()}
    for k, p in sources.items():
        shutil.copy2(p, root / "provenance" / f"{k}_source_processing_parameters.csv")
    differences = [
        {"parameter": k, "high": params["high"].get(k, "<absent>"), "low": params["low"].get(k, "<absent>")}
        for k in sorted(params["high"].keys() | params["low"].keys())
        if params["high"].get(k) != params["low"].get(k)
    ]
    write_csv(root / "source_parameter_differences.csv", differences)
    manifest = json.loads((REPO / "review/segmentation/figure3_manifest.json").read_text())
    records = [r for r in manifest["records"] if r["id"] in IDS]
    assert len(records) == 4
    checkpoints = {
        k: f"F:/CAAX_FineTuning/training/training/CAAX_cell_3D_compare_{k}/models/models/CAAX_cell_3D_compare_{k}"
        for k in ["cpsam", "cpdino"]
    }
    for r in records:
        for k in ["h2b_denoised", "caax_denoised", "nuclei", "reference", "preprocessed_prediction"]:
            p = local(r["layers"][k]["path"])
            assert p.is_file(), p
    model_hashes = {k: digest(local(p)) for k, p in checkpoints.items()}
    baseline = params["high"]
    prior = {}
    for power in ["high", "low"]:
        folder = local(f"F:/CAAX_FineTuning/training/training/CAAX_eval_cpdinoGT_{power}")
        prior[power] = {
            "command": (folder / "eval_command.txt").read_text(),
            "restored_receipt": json.loads((folder / "preprocessed/model_cpsam/eval_inputs.json").read_text()),
        }
        shutil.copy2(folder / "eval_command.txt", root / "provenance" / f"{power}_original_eval_command.txt")
    project = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "records": records,
        "base_params": baseline,
        "models": checkpoints,
        "model_sha256": model_hashes,
        "source_csvs": {k: {"path": str(v), "sha256": digest(v)} for k, v in sources.items()},
        "previous_evaluations": prior,
        "experiment": {
            "inputs": "restored only",
            "anisotropy": 3.09,
            "control_anisotropy": 1.0,
            "thresholds": [0, -1, -2, -3, -4, -5, -6],
            "downsample_zyx": 2,
            "gpu_workers": {"0": "cpsam", "1": "cpdino"},
            "slots_per_gpu": 1,
            "baseline_csv": "high source for all four stacks",
            "inversion": "CAAX only after source normalization; H2B unchanged; same checkpoints",
            "ranking": "(all zero-nuclear-overlap labels + nuclei without >=50% containment + 2*extra nuclei sharing a cell) / all fixed nuclei; mean over four stacks",
            "ranking_mask": "before harmonization, preserving independent fixed original nuclear anchors",
            "small_fragment": "<25% of fixed reference median singly nucleated cell volume",
            "limitations": "nuclear masks and cpdino reference are model-assisted; merge/fragment flags are proxies, not verified errors; these four stacks are tuning data",
        },
    }
    write_json(root / "project.json", project)
    lines = [
        "# CAAX source settings audit",
        "",
        "The original high- and low-power evaluation commands use the same model paths, anisotropy=1, batch size=64, and scoring minimum prediction size=2000. Their input, reference and output paths differ. The commands do not reference either project processing CSV.",
        "",
        "Source-project CSV differences below therefore do not establish differences in the original figure evaluation settings. This experiment uses the high-power CAAX_FineTuning CSV for all four stacks, with explicit controlled overrides.",
        "",
        "| Setting | High source CSV | Low source CSV |",
        "|---|---|---|",
    ]
    for r in differences:
        if r["parameter"].startswith(("seg_", "voxel_", "anisotropy")):
            lines.append("| " + " | ".join(str(r[k]).replace("|", "/") for k in ["parameter", "high", "low"]) + " |")
    lines += [
        "",
        "All differences, including non-segmentation stages, are in source_parameter_differences.csv.",
        "",
        "The prior evaluation command applies min-pred-size=2000 when scoring. The source segmentation CSV sets Cellpose min_size=2000 during 2x-downsampled inference; these are different operations. Therefore this sweep tests the requested source-CSV pipeline, not an exact reproduction of the earlier evaluation. Matched anisotropy=1 controls use this same pipeline.",
    ]
    (root / "SETTINGS_COMPARISON.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"project": str(root), "stacks": IDS, "source_differences": len(differences)}, indent=2))


def input_paths(project, record):
    condition = project.get("input_condition", "restored")
    if condition not in {"raw", "restored"}:
        raise ValueError(f"Unknown input condition: {condition}")
    suffix = "raw" if condition == "raw" else "denoised"
    return tuple(local(record["layers"][f"{channel}_{suffix}"]["path"]) for channel in ["h2b", "caax"])


def prepare_raw(root, source):
    import copy
    import shutil

    import tifffile

    source_file = source / "project.json"
    project = copy.deepcopy(json.loads(source_file.read_text()))
    assert project.get("input_condition", "restored") == "restored"
    for model in ["cpsam", "cpdino"]:
        assert (source / f"{model}_sweep_complete.json").is_file()
        assert digest(local(project["models"][model])) == project["model_sha256"][model]
        for role in ["nuclei", "cell"]:
            receipt = json.loads((source / "provenance" / f"{model}_{role}_engine.json").read_text())
            assert digest(local(receipt["weights"])) == receipt["weights_sha256"]
    input_receipts = []
    for record in project["records"]:
        caax = record["layers"]["raw_image"]["path"]
        assert caax.endswith("_C0_T0001.tif")
        h2b = caax.removesuffix("_C0_T0001.tif") + "_C1_T0001.tif"
        for channel, value in [("caax", caax), ("h2b", h2b)]:
            path = local(value)
            with tifffile.TiffFile(path) as f:
                shape = list(f.series[0].shape)
                dtype = str(f.series[0].dtype)
            assert shape == record["shape_zyx"], (record["id"], channel, shape)
            layer = {
                "path": value,
                "name": f"{channel.upper()} raw",
                "kind": "image",
                "shape_zyx": shape,
                "dtype": dtype,
                "sha256": digest(path),
            }
            record["layers"][f"{channel}_raw"] = layer
            input_receipts.append({"stack": record["id"], "channel": channel, **layer})
    root.mkdir(parents=True, exist_ok=False)
    (root / "provenance").mkdir()
    (root / "logs").mkdir()
    shutil.copytree(source / "engines", root / "engines")
    for filename in ["high_source_processing_parameters.csv", "low_source_processing_parameters.csv"]:
        shutil.copy2(source / "provenance" / filename, root / "provenance" / filename)
    shutil.copy2(source_file, root / "provenance" / "restored_project.json")
    project.update(
        created=time.strftime("%Y-%m-%dT%H:%M:%S"),
        input_condition="raw",
        matched_restored_project=str(source).replace("\\", "/"),
    )
    project["experiment"].update(
        inputs="raw H2B + raw CAAX",
        control_anisotropy=None,
        inversion="not run; matched normal-CAAX threshold comparisons",
    )
    write_json(root / "project.json", project)
    write_json(root / "provenance" / "raw_inputs.json", input_receipts)
    write_json(
        root / "provenance" / "matched_settings.json",
        {
            "restored_project": str(source),
            "restored_project_sha256": digest(source_file),
            "base_params_identical": project["base_params"] == json.loads(source_file.read_text())["base_params"],
            "model_sha256": project["model_sha256"],
            "native_shapes_match": True,
            "changes": ["raw channel files replace restored channel files", "output project path"],
            "scope": "56 cases: four stacks, both fine-tuned cell models, anisotropy 3.09, thresholds 0 through -6",
            "engine_cache": "Exact copies of restored-run GPU-specific TensorRT engines",
            "scoring_anchors": "Same original nuclear labels and reference masks as restored sweep",
        },
    )
    print(json.dumps({"project": str(root), "input_condition": "raw", "cases": 56}, indent=2))


def overlap(a, b):
    import numpy as np

    na, nb = int(a.max()) + 1, int(b.max()) + 1
    out = np.zeros((na, nb), dtype=np.int64)
    for z in range(0, len(a), 4):
        keys = a[z : z + 4].astype(np.int64).ravel() * nb + b[z : z + 4].ravel()
        out += np.bincount(keys, minlength=na * nb).reshape(na, nb)
    return out


def measurements(pred, nuclei, reference, small_limit):
    import numpy as np
    from scipy import ndimage
    from scipy.optimize import linear_sum_assignment

    table = overlap(nuclei, pred)
    nv, pv = table.sum(1), table.sum(0)
    ni, pi = np.flatnonzero(nv[1:]) + 1, np.flatnonzero(pv[1:]) + 1
    frac = table[ni, 1:] / nv[ni, None]
    best = frac.max(1) if frac.shape[1] else np.zeros(len(ni))
    owners = frac.argmax(1) + 1 if frac.shape[1] else np.zeros(len(ni), dtype=int)
    assigned = np.bincount(owners[best >= 0.5], minlength=len(pv))
    orphan = table[1:].sum(0) == 0
    small = orphan & (pv > 0) & (pv < small_limit)
    small[0] = False
    missed = int((best < 0.5).sum())
    excess = int(np.maximum(assigned[pi] - 1, 0).sum())
    g = overlap(reference, pred)
    gv = g.sum(1)
    gi = np.flatnonzero(gv[1:]) + 1
    inter = g[np.ix_(gi, pi)]
    iou = inter / np.maximum(gv[gi, None] + pv[pi][None, :] - inter, 1)
    if iou.size:
        rr, cc = linear_sum_assignment(-(iou >= 0.5).astype(float) - iou / (2 * max(len(gi), len(pi))))
        tp = int((iou[rr, cc] >= 0.5).sum())
        mean_best = float(iou.max(1).mean())
    else:
        tp, mean_best = 0, 0.0
    boxes = ndimage.find_objects(pred)
    rows, disconnected, extra_voxels = [], 0, 0
    for label in pi:
        roi = pred[boxes[label - 1]] == label
        cc, ncc = ndimage.label(roi, structure=np.ones((3, 3, 3), dtype=bool))
        counts = np.bincount(cc.ravel())[1:]
        extra = int(counts.sum() - counts.max()) if len(counts) else 0
        disconnected += int(ncc > 1)
        extra_voxels += extra
        rows.append(
            {
                "label": int(label),
                "voxels": int(pv[label]),
                "assigned_nuclei": int(assigned[label]),
                "zero_nuclear_overlap": bool(orphan[label]),
                "small_orphan": bool(small[label]),
                "connected_components_26": int(ncc),
                "voxels_outside_largest_component": extra,
            }
        )
    result = {
        "cells": len(pi),
        "fixed_nuclei": len(ni),
        "small_orphans": int(small.sum()),
        "all_zero_overlap_cells": int(orphan[pi].sum()),
        "nuclei_missing_50pct": missed,
        "cells_with_multiple_nuclei": int((assigned[pi] > 1).sum()),
        "extra_nuclei_in_merged_cells": excess,
        "disconnected_labels": disconnected,
        "disconnected_extra_voxels": extra_voxels,
        "foreground_voxels": int(pv[pi].sum()),
        "reference_cells": len(gi),
        "reference_ap50": tp / max(len(gi) + len(pi) - tp, 1),
        "reference_mean_best_iou": mean_best,
        "reference_tp50": tp,
        "reference_fn50": len(gi) - tp,
        "reference_fp50": len(pi) - tp,
        "proxy_loss": (int(orphan[pi].sum()) + missed + 2 * excess) / max(len(ni), 1),
    }
    return result, rows


def compressed_mask(path, mask, spacing):
    import numpy as np
    import tifffile

    assert mask.ndim == 3 and mask.dtype.kind in "ui" and mask.min() >= 0
    arr = mask.astype(np.uint16 if int(mask.max()) <= 65535 else np.uint32, copy=False)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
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
        "compression": "zstd level 3 + horizontal predictor",
        "roundtrip_exact": True,
        "shape_zyx": list(arr.shape),
        "dtype": str(arr.dtype),
    }


class CachedModel:
    """Reuse unchanged Cellpose network outputs; recompute dynamics at each threshold."""

    def __init__(self, model, name, invert=False):
        self.model, self.name, self.invert = model, name, invert
        self.cache = {}
        self.calls = []

    def __getattr__(self, name):
        return getattr(self.model, name)

    def eval(self, volume, **kwargs):
        import numpy as np

        # regen_main: main's eval_3d_flows passes compute_masks itself (True unless block-wise dynamics); this
        # wrapper always runs the network with compute_masks=False and builds the masks below, as published.
        assert kwargs.pop("compute_masks", True) is True, "block-wise dynamics is not the published path"
        unmodified_input_sha256 = hashlib.sha256(np.ascontiguousarray(volume).data).hexdigest()
        x = volume
        if self.invert and self.name == "cell":
            assert x.ndim == 4 and x.shape[1] == 2
            x = x.copy()
            x[:, 0] = 1.0 - x[:, 0]
            assert np.array_equal(x[:, 1], volume[:, 1]), "H2B changed during inversion"
        signature = {
            k: v for k, v in kwargs.items() if k not in ("cellprob_threshold", "min_size", "niter", "flow_threshold")
        }
        key = hashlib.sha256(np.ascontiguousarray(x).data).hexdigest() + json.dumps(signature, sort_keys=True)
        if key not in self.cache:
            self.cache.clear()
            logging.info("%s NETWORK START %s", self.name, signature)
            _, flows, styles = self.model.eval(x, **kwargs, compute_masks=False)
            # Cellpose normalizes float inputs in place. BFS later reuses the nuclear
            # image in its composite, so a cache hit must reproduce that side effect.
            assert np.isfinite(flows[1]).all() and np.isfinite(flows[2]).all()
            self.cache[key] = (flows, styles, x.copy())
        else:
            x[...] = self.cache[key][2]
            logging.info("%s NETWORK REUSED; threshold=%s", self.name, kwargs["cellprob_threshold"])
        flows, styles, _ = self.cache[key]
        # BFS passes do_3D=True and no diameter/rescale override: Cellpose chooses 200 at niter=0.
        assert kwargs["do_3D"] and kwargs.get("z_axis") == 0
        shape = tuple(flows[2].shape) + (2,)
        masks = self.model._compute_masks(
            shape,
            flows[1],
            flows[2],
            flow_threshold=kwargs.get("flow_threshold", 0.4),
            cellprob_threshold=kwargs["cellprob_threshold"],
            min_size=kwargs["min_size"],
            niter=kwargs.get("niter") or 200,
            do_3D=True,
        )
        self.calls.append(
            {
                "role": self.name,
                "input_shape": list(x.shape),
                "input_sha256": key[:64],
                "unmodified_input_sha256": unmodified_input_sha256,
                "kwargs": kwargs,
                "caax_inverted": bool(self.invert and self.name == "cell"),
                "engine": type(self.model.net).__name__,
            }
        )
        return masks, flows, styles


def sweep_conditions(project, phase, selection=None):
    if phase == "invert":
        return [(3.09, selection, True, None)]
    smoothing = project["experiment"].get("cell_flow3d_smooth_z", [None])
    result = [
        (project["experiment"]["anisotropy"], p, False, z)
        for z in smoothing
        for p in project["experiment"]["thresholds"]
    ]
    control = project["experiment"].get("control_anisotropy", 1.0)
    if control is not None:
        result.append((control, 0, False, None))
    return result


def condition_tag(anisotropy, threshold, invert, smooth_z=None):
    tag = f"a{anisotropy:g}_p{threshold:+d}_" + ("invert" if invert else "normal")
    return tag if smooth_z is None else tag + f"_z{smooth_z:g}_xy0"


def worker(root, name, gpu, phase):
    import torch

    torch.set_num_threads(4)
    torch.cuda.set_device(gpu)
    # Establish torch cuBLAS before any BFS import that might import CuPy.
    a = torch.ones((16, 16), device=f"cuda:{gpu}")
    torch.matmul(a, a)
    torch.bmm(a[None], a[None])
    torch.cuda.synchronize(gpu)
    import bfs2

    assert Path(bfs2.__file__).resolve().is_relative_to(REPO), bfs2.__file__
    import numpy as np
    import tifffile
    from cellpose import models

    from bfs2.segmentation import orchestrator as orch
    from bfs2.segmentation.trt_compile import TRTEngineModule, compile_model_trt

    log = root / "logs" / f"{name}_{phase}.log"
    logging.basicConfig(
        level=logging.INFO,
        handlers=[logging.FileHandler(log, encoding="utf-8"), logging.StreamHandler()],
        format="%(asctime)s %(levelname)s %(message)s",
        force=True,
    )
    project = json.loads((root / "project.json").read_text())
    params = dict(project["base_params"])
    adjustments = {
        "seg_model_cyto": project["models"][name],
        "seg_use_tensorrt": "true",
        "seg_downsample": "2",
        "seg_gpu_devices": str(gpu),
        "seg_gpu_device": str(gpu),
        "seg_gpu_slots_per_device": "1",
        "seg_gpu_auto_tune": "false",
        "seg_batch_workers": "1",
        "_seg_allow_compartment_split": "false",
        "seg_anisotropy_override": "true",
        "seg_method": params["seg_nuclei_method"],
        "seg_save_preprocess_crops": "false",
        "seg_save_preprocess_seg_crops": "false",
        "project_root": str(root),
    }
    params.update(adjustments)
    write_json(
        root / "provenance" / f"{name}_operational_overrides.json",
        {k: {"source": project["base_params"].get(k), "run": v} for k, v in adjustments.items()},
    )
    assert digest(local(project["models"][name])) == project["model_sha256"][name]
    loaded = {}
    for role, path in [("nuclei", params["seg_model_nuc"]), ("cell", params["seg_model_cyto"])]:
        path = local(path)
        assert path.is_file(), path
        model = models.CellposeModel(
            gpu=True,
            pretrained_model=str(path),
            device=torch.device(f"cuda:{gpu}"),
            use_bfloat16=params["seg_use_bfloat16"].lower() == "true",
        )
        assert Path(model.pretrained_model).resolve() == path.resolve()
        # Cellpose 4.2 slices patch-embedding weights to the actual input channel count.
        channels = 2 if role == "cell" else 1
        compile_model_trt(
            model,
            cache_dir=local(project.get("engine_cache_root", str(root / "engines"))) / f"{name}_{role}",
            device_id=gpu,
            use_bfloat16=params["seg_use_bfloat16"].lower() == "true",
            batch_size=int(params["seg_batch_size"]),
            model_name=path.name,
            in_channels=channels,
        )
        assert isinstance(model.net, TRTEngineModule), "TensorRT did not activate; refusing silent fallback"
        # Validate the actual channel profile and a partial batch before full-volume inference.
        tile = 256 if model.backbone == "sam_vitl" else 384
        probe = torch.zeros((1, channels, tile, tile), device=f"cuda:{gpu}", dtype=model.net.dtype)
        with torch.no_grad():
            probe_output = model.net(probe)[0]
        assert tuple(probe_output.shape) == (1, 3, tile, tile)
        assert torch.isfinite(probe_output).all()
        del probe, probe_output
        loaded[role] = CachedModel(model, role)
        write_json(
            root / "provenance" / f"{name}_{role}_engine.json",
            {
                "weights": str(path),
                "weights_sha256": digest(path),
                "backbone": model.backbone,
                "input_channels": channels,
                "gpu": gpu,
                "engine": type(model.net).__name__,
            },
        )
    original_harmonize = orch.harmonize_nuclei_cell_masks_fast
    original_expand = orch.expand_cells_to_nuclei
    captured = {}

    def capture(**kwargs):
        captured["cell"] = kwargs["cyto_masks"].copy()
        captured["nuclei"] = kwargs["nuclei_masks"].copy()
        return original_harmonize(**kwargs)

    def capture_expansion(nuclei_masks, cyto_masks):
        result, audit = original_expand(nuclei_masks, cyto_masks)
        captured["boundary_expansion"] = audit
        return result, audit

    orch.harmonize_nuclei_cell_masks_fast = capture
    orch.expand_cells_to_nuclei = capture_expansion
    for record in project["records"]:
        for model in loaded.values():
            model.cache.clear()
        rid = record["id"]
        params.update(record["inference_parameter_overrides"])
        h2b, caax = (local(record["layers"][key]["path"]) for key in ["ablation_h2b", "ablation_caax"])
        for key, path in [("ablation_h2b", h2b), ("ablation_caax", caax)]:
            assert digest(path) == record["layers"][key]["sha256"]
        if project.get("input_condition") == "raw":
            for channel, path in [("h2b", h2b), ("caax", caax)]:
                assert digest(path) == record["layers"][f"{channel}_raw"]["sha256"]
        selection = json.loads((root / "selection.json").read_text())[name]["threshold"] if phase == "invert" else None
        conditions = sweep_conditions(project, phase, selection)
        nuclei = tifffile.imread(local(record["layers"]["nuclei"]["path"]), maxworkers=2)
        reference = tifffile.imread(local(record["layers"]["reference"]["path"]), maxworkers=2)
        nt = overlap(nuclei, reference)
        nv, rv = nt.sum(1), nt.sum(0)
        ni = np.flatnonzero(nv[1:]) + 1
        ratios = nt[ni, 1:] / nv[ni, None]
        nc = np.bincount(ratios.argmax(1)[ratios.max(1) >= 0.5] + 1, minlength=len(rv))
        parent_volumes = rv[(nc == 1) & (np.arange(len(rv)) != 0)]
        assert len(parent_volumes)
        small_limit = float(np.median(parent_volumes) * 0.25)
        for anisotropy, threshold, invert, smooth_z in conditions:
            tag = condition_tag(anisotropy, threshold, invert, smooth_z)
            dest = root / "runs" / name / rid / tag
            if (dest / "result.json").exists():
                logging.info("Completed, skip %s", dest)
                continue
            dest.mkdir(parents=True, exist_ok=True)
            params.update(seg_anisotropy_override_value=str(anisotropy), seg_cell_cellprob_threshold=str(threshold))
            if smooth_z is not None:
                params.update(seg_cell_flow3d_smooth_z=str(smooth_z), seg_cell_flow3d_smooth_xy="0")
            loaded["cell"].invert = invert
            write_csv(
                dest / "processing_parameters.csv", [{"Parameter": k, "Value": v} for k, v in sorted(params.items())]
            )
            for model in loaded.values():
                model.calls.clear()
            captured.clear()
            start = time.time()
            status = {
                "model": name,
                "stack": rid,
                "condition": tag,
                "phase": phase,
                "input_condition": project.get("input_condition", "restored"),
                "input_paths": {"h2b": str(h2b), "caax": str(caax)},
                "state": "running",
                "started": start,
            }
            write_json(root / f"status_{name}.json", status)
            logging.info("RUN START %s %s", rid, tag)
            nm, cm, _, _ = orch.run_segmentation(
                raw_path=str(h2b.parent),
                project_root=root,
                params=params,
                nuclei_channel=1,
                cyto_channel=0,
                nuclei_input_override=h2b,
                cyto_input_override=caax,
                gpu_device=gpu,
                nuclei_cp_model=loaded["nuclei"],
                cyto_cp_model=loaded["cell"],
                output_dir_override=str(dest),
            )
            orch.wait_for_pending_postprocess()
            assert cm is not None and cm.shape == nuclei.shape == tuple(record["shape_zyx"])
            reference_tag = condition_tag(3.09, 0, False, conditions[0][3])
            reference_case = root / "runs" / name / rid / reference_tag / "result.json"
            if reference_case.exists():
                expected_calls = json.loads(reference_case.read_text())["eval_calls"]
                expected = {c["role"]: c["input_sha256"] for c in expected_calls}
                for call in loaded["nuclei"].calls + loaded["cell"].calls:
                    assert call["unmodified_input_sha256"] == expected[call["role"]], (
                        f"Preprocessed input changed across conditions: {rid} {call['role']}"
                    )
            before = captured["cell"]
            files = {
                "cell_before_harmonization": compressed_mask(
                    dest / "cell_before_harmonization.tif", before, record["spacing_zyx_um"]
                ),
                "cell": compressed_mask(dest / "cell.tif", cm, record["spacing_zyx_um"]),
                "nuclei": compressed_mask(dest / "nuclei.tif", nm, record["spacing_zyx_um"]),
            }
            files["nuclei_before_harmonization"] = compressed_mask(
                dest / "nuclei_before_harmonization.tif", captured["nuclei"], record["spacing_zyx_um"]
            )
            assert np.array_equal(nm > 0, captured["nuclei"] > 0), "Nuclear foreground changed"
            metric, objects = measurements(before, nuclei, reference, small_limit)
            write_csv(dest / "cell_objects.csv", objects)
            after, after_objects = (
                measurements(cm, nuclei, reference, small_limit)
                if not np.array_equal(before, cm)
                else (metric.copy(), objects)
            )
            write_csv(dest / "cell_objects_after_harmonization.csv", after_objects)
            if smooth_z is not None:
                files["nuclei_before_harmonization"] = compressed_mask(
                    dest / "nuclei_before_harmonization.tif", captured["nuclei"], record["spacing_zyx_um"]
                )
                assert np.array_equal(nm > 0, captured["nuclei"] > 0), "Harmonization modified nuclear geometry"
                assert "boundary_expansion" in captured
                assert not np.any((before > 0) & (cm == 0)), "Harmonization deleted cell foreground"
                from caax_smoothing_sweep import record_metrics

                smoothing_metrics = record_metrics(
                    before,
                    cm,
                    nuclei,
                    reference,
                    small_limit * 4,
                    objects,
                    after_objects,
                    record,
                    captured["boundary_expansion"],
                    dest,
                    project,
                )
            else:
                smoothing_metrics = None
            result = {
                **status,
                "state": "complete",
                "anisotropy": anisotropy,
                "threshold": threshold,
                "inverted": invert,
                "cell_flow3d_smooth_z": float(params["seg_cell_flow3d_smooth_z"]),
                "cell_flow3d_smooth_xy": float(params["seg_cell_flow3d_smooth_xy"]),
                "boundary_expansion": captured.get("boundary_expansion"),
                "smoothing_metrics": smoothing_metrics,
                "seconds": time.time() - start,
                "small_fragment_limit_voxels": small_limit,
                "metrics": metric,
                "post_harmonization_metrics": after,
                "files": files,
                "eval_calls": loaded["nuclei"].calls + loaded["cell"].calls,
            }
            write_json(dest / "result.json", result)
            write_json(
                root / f"status_{name}.json",
                {**status, "state": "complete", "seconds": result["seconds"], "metrics": metric},
            )
            logging.info("RUN DONE %s %s %s", rid, tag, metric)
            captured.clear()
            del nm, cm, before
            gc.collect()
            torch.cuda.empty_cache()
        del nuclei, reference
    orch.harmonize_nuclei_cell_masks_fast = original_harmonize
    orch.expand_cells_to_nuclei = original_expand
    write_json(root / f"{name}_{phase}_complete.json", {"complete": True, "time": time.time()})


def summarize(root):
    rows = []
    for p in sorted((root / "runs").glob("*/*/*/result.json")):
        r = json.loads(p.read_text())
        rows.append(
            {
                "model": r["model"],
                "stack": r["stack"],
                "anisotropy": r["anisotropy"],
                "threshold": r["threshold"],
                "inverted": r["inverted"],
                **r["metrics"],
                "seconds": r["seconds"],
            }
        )
    write_csv(root / "metrics.csv", rows)
    selection, ranks = {}, []
    for name in ["cpsam", "cpdino"]:
        candidates = []
        for t in range(-6, 1):
            sub = [
                r
                for r in rows
                if r["model"] == name and r["anisotropy"] == 3.09 and r["threshold"] == t and not r["inverted"]
            ]
            if len(sub) != 4:
                continue
            avg = {
                k: sum(r[k] for r in sub) / 4
                for k in [
                    "proxy_loss",
                    "small_orphans",
                    "nuclei_missing_50pct",
                    "extra_nuclei_in_merged_cells",
                    "reference_ap50",
                ]
            }
            candidates.append({"model": name, "threshold": t, **avg})
        if len(candidates) == 7:
            candidates.sort(key=lambda r: (r["proxy_loss"], r["extra_nuclei_in_merged_cells"], -r["threshold"]))
            selection[name] = candidates[0]
            ranks.extend(candidates)
    write_csv(root / "threshold_ranking.csv", ranks)
    if selection:
        write_json(root / "selection.json", selection)
    print(json.dumps({"completed": len(rows), "selected": selection}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "prepare-raw", "worker", "summarize"])
    parser.add_argument("--project", required=True)
    parser.add_argument("--source-project", type=local)
    parser.add_argument("--model", choices=["cpsam", "cpdino"])
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--phase", choices=["sweep", "invert"], default="sweep")
    args = parser.parse_args()
    root = local(args.project)
    if args.action == "prepare":
        prepare(root)
    elif args.action == "prepare-raw":
        if args.source_project is None:
            parser.error("prepare-raw requires --source-project")
        prepare_raw(root, args.source_project)
    elif args.action == "worker":
        worker(root, args.model, args.gpu, args.phase)
    else:
        summarize(root)


if __name__ == "__main__":
    main()
