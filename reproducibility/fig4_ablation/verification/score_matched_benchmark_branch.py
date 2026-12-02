"""Incrementally score saved predictions; never runs network inference or changes masks."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import shutil
import time
import traceback
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

VERSION = "matched-scoring-v1"
THRESHOLDS = np.arange(0.5, 1, 0.05)


def local(p):
    p = str(p).replace("\\", "/")
    if len(p) > 2 and p[1] == ":":
        p = "/mnt/" + p[0].lower() + p[2:]
    return Path(p)


def digest(p):
    h = hashlib.sha256()
    with local(p).open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_json(p, x):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(x, indent=2, allow_nan=False))
    tmp.replace(p)


def read(p):
    import tifffile

    a = tifffile.imread(local(p), maxworkers=2)
    if a.ndim == 4 and a.shape[1] == 1:
        a = a[:, 0]
    assert a.ndim == 3 and np.issubdtype(a.dtype, np.integer), (p, a.shape, a.dtype)
    return a


def keep_ids(a, minimum=2000, border=8):
    counts = np.bincount(a.ravel())
    keep = counts >= minimum
    keep[0] = False
    for i, sl in enumerate(ndimage.find_objects(a), 1):
        if sl is None:
            continue
        _, y, x = sl
        keep[i] &= (
            y.start >= border
            and x.start >= border
            and y.stop <= a.shape[1] - border
            and x.stop <= a.shape[2] - border
        )
    return np.flatnonzero(keep)


def intersection(a, b):
    na = int(a.max()) + 1
    nb = int(b.max()) + 1
    matrix = np.zeros((na, nb), dtype=np.int64)
    for ap, bp in zip(a, b, strict=True):
        enc = ap.astype(np.int64).ravel() * nb + bp.ravel()
        matrix += np.bincount(enc, minlength=na * nb).reshape(na, nb)
    return matrix


def iou_matrix(ref, pred, rids, pids):
    table = intersection(ref, pred)
    rv = table.sum(1)
    pv = table.sum(0)
    inter = table[np.ix_(rids, pids)]
    union = rv[rids, None] + pv[None, pids] - inter
    return inter / np.maximum(union, 1), rv, pv


def ap_scores(iou):
    n, m = iou.shape
    rows = []
    for t in THRESHOLDS:
        if n and m:
            ii, jj = linear_sum_assignment(-(iou >= t).astype(float) - iou / (2 * min(n, m)))
            tp = int((iou[ii, jj] >= t).sum())
        else:
            tp = 0
        fp = m - tp
        fn = n - tp
        rows.append(
            {
                "iou_threshold": round(float(t), 2),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "ap": tp / (tp + fp + fn) if tp + fp + fn else 1.0,
            }
        )
    return rows


def reference_info(root, record, ref):
    out = root / "analysis/reference" / record["id"]
    meta = out / "metadata.json"
    source = local(record["layers"]["reference"]["path"])
    raw = local(record["layers"]["raw_image"]["path"])
    if meta.exists():
        m = json.loads(meta.read_text())
        assert m["version"] == VERSION and m["reference_sha256"] == digest(source)
        return pd.read_csv(out / "objects.csv"), m
    out.mkdir(parents=True, exist_ok=True)
    img = read(raw)
    assert img.shape == ref.shape
    nl = int(ref.max()) + 1
    counts = np.bincount(ref.ravel(), minlength=nl)
    sums = np.zeros(nl)
    zs = np.zeros(nl)
    bg_n = []
    bg_sum = []
    bg_sq = []
    for z, (plane, labels) in enumerate(zip(img, ref, strict=True)):
        v = plane.astype(np.float64)
        sums += np.bincount(labels.ravel(), weights=v.ravel(), minlength=nl)
        zs += np.bincount(labels.ravel(), minlength=nl) * z
        b = v[labels == 0]
        bg_n.append(len(b))
        bg_sum.append(b.sum())
        bg_sq.append(np.square(b).sum())
    prefix = [np.r_[0, np.cumsum(x)] for x in [bg_n, bg_sum, bg_sq]]
    rids = keep_ids(ref)
    good = set(rids.tolist())
    rows = []
    voxel = float(np.prod(record["spacing_zyx_um"]))
    for i, sl in enumerate(ndimage.find_objects(ref), 1):
        if sl is None:
            continue
        lo, hi = sl[0].start, sl[0].stop
        while prefix[0][hi] - prefix[0][lo] < 20000 and (lo > 0 or hi < len(ref)):
            lo = max(lo - 1, 0)
            hi = min(hi + 1, len(ref))
        bn, bs, bq = [x[hi] - x[lo] for x in prefix]
        mean = bs / bn if bn else np.nan
        sd = np.sqrt(max(0, bq / bn - mean**2)) if bn else np.nan
        cnr = (sums[i] / counts[i] - mean) / sd if sd > 0 else np.nan
        rows.append(
            {
                "gt_label": i,
                "volume_um3": counts[i] * voxel,
                "z_um": zs[i] / counts[i] * record["spacing_zyx_um"][0],
                "local_cnr": cnr,
                "background_voxels": int(bn),
                "background_mean": mean,
                "background_sd": sd,
                "retained": i in good,
            }
        )
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "objects.csv", index=False)
    depths = [15.0, 25.0, 45.0, 75.0, 85.0, 95.0]
    iz = [min(round(z / record["spacing_zyx_um"][0]), len(ref) - 1) for z in depths]
    rlut = np.zeros(nl, bool)
    rlut[rids] = True
    views = ref[iz].copy()
    views[~rlut[views]] = 0
    occupied = np.any(ref > 0, axis=0)
    ys, xs = np.where(occupied)
    if len(ys):
        pad = round(0.05 * max(ys.max() - ys.min() + 1, xs.max() - xs.min() + 1))
        crop = [
            max(int(ys.min()) - pad, 0),
            min(int(ys.max()) + pad + 1, ref.shape[1]),
            max(int(xs.min()) - pad, 0),
            min(int(xs.max()) + pad + 1, ref.shape[2]),
        ]
    else:
        crop = [0, ref.shape[1], 0, ref.shape[2]]
    restored = read(
        record["layers"]["h2b_denoised" if record["figure"] == 2 else "caax_denoised"]["path"]
    )
    assert restored.shape == ref.shape
    np.savez_compressed(out / "planes.npz", reference=views, raw=img[iz], restored=restored[iz])
    m = {
        "version": VERSION,
        "id": record["id"],
        "reference_path": str(source),
        "reference_sha256": digest(source),
        "raw_path": str(raw),
        "raw_sha256": digest(raw),
        "shape": list(ref.shape),
        "spacing": record["spacing_zyx_um"],
        "z_indices": iz,
        "z_um": [z * record["spacing_zyx_um"][0] for z in iz],
        "crop": crop,
        "minimum_native_voxels": 2000,
        "xy_border_pixels": 8,
        "reference_is_model_assisted": True,
        "all_reference_objects_included_in_curves": True,
    }
    write_json(meta, m)
    del img, restored
    gc.collect()
    return frame, m


def score_one(root, record, model, condition, variant, path, receipt=None, protocol=None):
    out = root / "analysis/cases" / record["id"] / model / condition / variant
    done = out / "complete.json"
    if done.exists():
        d = json.loads(done.read_text())
        assert d["version"] == VERSION
        if d["prediction_path"] == str(local(path)):
            return False
        # Corrections use a new immutable mask path. Preserve the earlier score
        # and its object tables instead of silently reusing a stale cached zero.
        archive = (
            root
            / "analysis/superseded"
            / str(time.time_ns())
            / out.relative_to(root / "analysis/cases")
        )
        archive.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(out), str(archive))
    out.mkdir(parents=True, exist_ok=True)
    ref = read(record["layers"]["reference"]["path"])
    pred = read(path)
    assert ref.shape == pred.shape == tuple(record["shape_zyx"])
    refinfo, meta = reference_info(root, record, ref)
    rids = refinfo.loc[refinfo.retained, "gt_label"].to_numpy(dtype=int)
    pids = keep_ids(pred)
    iou, rv, pv = iou_matrix(ref, pred, rids, pids)
    best = iou.max(1) if len(pids) else np.zeros(len(rids))
    bestid = pids[iou.argmax(1)] if len(pids) else np.zeros(len(rids), int)
    frame = refinfo[refinfo.retained].copy()
    frame["best_iou"] = best
    frame["best_prediction_id"] = bestid
    frame["detected_at_05"] = best >= 0.5
    identity = {
        "figure": record["figure"],
        "stack": record["id"],
        "power": record["power"],
        "model": model,
        "input": condition,
        "variant": variant,
    }
    for k, v in identity.items():
        frame[k] = v
    frame.to_csv(out / "objects.csv", index=False)
    aps = ap_scores(iou)
    pd.DataFrame([{**identity, **x} for x in aps]).to_csv(out / "ap.csv", index=False)
    voxel = float(np.prod(record["spacing_zyx_um"]))
    median = float(np.median(rv[rids])) if len(rids) else 0
    allids = np.flatnonzero(pv[1:]) + 1
    small = allids[pv[allids] < median]
    orphan_count = None
    orphan_volume = None
    if record["figure"] == 3:
        nuclei = read(record["layers"]["nuclei"]["path"])
        assert nuclei.shape == pred.shape
        touch = np.zeros(len(pv), dtype=np.int64)
        for pp, nn in zip(pred, nuclei, strict=True):
            touch += np.bincount(pp[nn > 0], minlength=len(pv))
        orphans = small[touch[small] == 0]
        orphan_count = len(orphans)
        orphan_volume = float(pv[orphans].sum() * voxel)
        del nuclei
    pl = np.zeros(len(pv), bool)
    pl[pids] = True
    planes = pred[meta["z_indices"]].copy()
    planes[~pl[planes]] = 0
    np.savez_compressed(out / "planes.npz", prediction=planes)
    summary = {
        **identity,
        "version": VERSION,
        "prediction_path": str(local(path)),
        "prediction_sha256": digest(path),
        "reference_sha256": meta["reference_sha256"],
        "n_reference": len(rids),
        "n_prediction_scored": len(pids),
        "n_prediction_all": len(allids),
        "ap50": aps[0]["ap"],
        "mean_best_iou": float(best.mean()) if len(best) else None,
        "recall05": float((best >= 0.5).mean()) if len(best) else None,
        "total_cell_volume_um3": float(pv[allids].sum() * voxel),
        "reference_median_volume_um3": median * voxel,
        "below_reference_median_labels": len(small),
        "below_reference_median_um3": float(pv[small].sum() * voxel),
        "below_median_nucleus_free_labels": orphan_count,
        "below_median_nucleus_free_um3": orphan_volume,
        "source_receipt": str(receipt) if receipt else None,
        "protocol": protocol,
        "completed": time.time(),
    }
    write_json(done, summary)
    del ref, pred, iou
    gc.collect()
    print("SCORED", record["id"], model, condition, variant, flush=True)
    return True


def original_path(record, model, condition):
    layer = "raw_prediction" if condition == "raw" else "preprocessed_prediction"
    p = local(record["layers"][layer]["path"])
    s = str(p)
    # The original H2B higher-power raw condition used separately trained checkpoints.
    s = s.replace("model_cpsam/", f"model_{model}/")
    if record["figure"] == 3 and model == "cpdino":
        return None  # Do not score exact reference predictions against themselves.
    return Path(s) if Path(s).is_file() else None


def validate_repair_scope(repair, stack, figure=2):
    """Permit paired nonempty inputs only for a documented scene-wide failure."""
    if repair.get("repair_scope") != "all_models_both_inputs_for_scene":
        assert repair["original_scored_predictions"] == 0
        return
    path = local(repair["failure_evidence"])
    assert digest(path) == repair["failure_evidence_sha256"]
    evidence = json.loads(path.read_text())
    assert evidence["stack"] == stack and evidence["figure"] == figure
    assert evidence["scope"] == repair["repair_scope"]
    assert set(evidence["models"]) == {"cpsam", "cpsam_v2", "cpdino", "cpdino-vitb"}
    assert set(evidence["inputs"]) == {"raw", "restored"}
    assert evidence["n_reference"] > 0
    trigger = local(evidence["trigger_score"])
    assert digest(trigger) == evidence["trigger_score_sha256"]
    score = json.loads(trigger.read_text())
    assert score["stack"] == stack
    expected_changes = {"seg_roi_enable", "seg_flow_enable_percentile_stretch"}
    if evidence.get("failure_kind") == "normalization_suppression_v1":
        assert score["n_prediction_scored"] == 0
        assert evidence["centroids_inside"] == evidence["n_reference"]
        assert evidence["retained_reference_voxels_outside_roi"] == 0
        assert set(evidence["controls"]) == {"raw", "restored"}
        for control in evidence["controls"].values():
            for item in control["sources"].values():
                assert digest(item["path"]) == item["sha256"]
            probe = json.loads(local(control["sources"]["score"]["path"]).read_text())
            assert probe["stack"] == stack and probe["n_prediction_scored"] > 0
            assert probe["reference_sha256"] == evidence["reference_sha256"]
            old, new = [
                json.loads(local(control["sources"][k]["path"]).read_text())
                for k in ["original_project", "corrected_project"]
            ]
            assert {
                k
                for k in old["base_params"].keys() | new["base_params"].keys()
                if old["base_params"].get(k) != new["base_params"].get(k)
            } == {"seg_flow_enable_percentile_stretch"}
            assert str(new["base_params"]["seg_flow_enable_percentile_stretch"]).lower() == "false"
            before, after = [
                json.loads(local(control["sources"][k]["path"]).read_text())
                for k in ["original_roi", "corrected_roi"]
            ]
            assert before == after
        expected_changes = {"seg_flow_enable_percentile_stretch"}
    elif evidence.get("failure_kind") == "severe_roi_truncation_v1":
        assert evidence["centroids_inside"] / evidence["n_reference"] <= 0.10
        assert score["n_prediction_scored"] == evidence["n_prediction_scored"]
        assert score["n_prediction_scored"] / evidence["n_reference"] <= 0.10
    else:
        assert evidence["centroids_inside"] / evidence["n_reference"] <= 0.05
        assert score["n_prediction_scored"] == 0
    assert score["n_reference"] == evidence["n_reference"]
    assert score["reference_sha256"] == evidence["reference_sha256"]
    return expected_changes


def pending_input_repairs(root, study):
    """800 initial predictions cannot finish a benchmark with unapplied repairs."""
    replacements = study.get("validated_replacements", {})
    expected = set(replacements)
    for job in study.get("jobs", []):
        if job.get("input_repair") or job.get("caax_input_repair"):
            expected.update(f"{rid}/{job['model']}/{job['condition']}" for rid in job["records"])
    pending = []
    for key in sorted(expected):
        repair = replacements.get(key)
        if not repair or not local(repair["corrected_receipt"]).exists():
            pending.append(key)
            continue
        corrected = json.loads(local(repair["corrected_receipt"]).read_text())
        if corrected.get("state") != "complete":
            pending.append(key)
            continue
        for variant, file_key in repair.get("variants", {"nuclei": "nuclei"}).items():
            score_path = root / "analysis/cases" / key / variant / "complete.json"
            if not score_path.exists():
                pending.append(key)
                break
            scored = json.loads(score_path.read_text())
            mask = corrected["files"][file_key]
            if scored["prediction_path"] != str(local(mask["path"])) or (
                "sha256" in mask and scored.get("prediction_sha256") != mask["sha256"]
            ):
                pending.append(key)
                break
    return pending


def inputs(root, study):
    for job in sorted(study["jobs"], key=lambda j: (j["priority"], j["id"])):
        if job.get("diagnostic"):
            continue  # Controlled repair probes are separate from the 800-case benchmark.
        records = {r["id"]: r for r in study[f"figure{job['figure']}"]["records"]}
        p = local(job["project"])
        project = json.loads((p / "project.json").read_text())
        for rid in job["records"]:
            result = (
                p / "runs" / job["model"] / rid / "a3.09_p-6_normal/result.json"
                if job["figure"] == 3
                else p / "runs" / rid / "result.json"
            )
            if not result.exists():
                continue
            try:
                x = json.loads(result.read_text())
            except json.JSONDecodeError:
                continue
            if x.get("state") != "complete":
                continue
            protocol = project["publication_protocol"]
            repair_key = f"{rid}/{job['model']}/{job['condition']}"
            repair = study.get("validated_replacements", {}).get(repair_key)
            if repair and job["figure"] == 3:
                from manage_caax_input_repairs import select_correction

                x, result, protocol = select_correction(repair, result, x, project)
            elif repair:
                corrected_path = local(repair["corrected_receipt"])
                if corrected_path.exists():
                    corrected = json.loads(corrected_path.read_text())
                    if corrected.get("state") == "complete":
                        assert job["figure"] == 2
                        expected_changes = validate_repair_scope(repair, rid)
                        assert digest(result) == repair["original_receipt_sha256"]
                        for field in [
                            "checkpoint_sha256",
                            "input_sha256",
                            "stack",
                            "model",
                            "input_condition",
                        ]:
                            assert corrected[field] == x[field], field
                        changes = corrected["protocol"]["controlled_changes"]
                        assert set(changes) == (
                            expected_changes
                            or {"seg_roi_enable", "seg_flow_enable_percentile_stretch"}
                        )
                        assert all(
                            str(v["diagnostic"]).lower() == "false" for v in changes.values()
                        )
                        protocol = {
                            **corrected["protocol"],
                            "diagnostic_only": False,
                            "benchmark_correction": repair,
                        }
                        x, result = corrected, corrected_path
            if job["figure"] == 3:
                assert x["threshold"] == -6 and x["anisotropy"] == 3.09
                assert all(
                    float(c["kwargs"]["cellprob_threshold"]) == -6
                    for c in x["eval_calls"]
                    if c["role"] == "cell"
                )
                variants = [
                    ("before", "cell_before_harmonization"),
                    ("cell_by_nuclei_expand", "cell"),
                ]
            else:
                assert all(
                    c["kwargs"]["cellprob_threshold"] == 0 and c["kwargs"]["anisotropy"] == 3.09
                    for c in x["eval_calls"]
                )
                variants = [("nuclei", "nuclei")]
            for variant, key in variants:
                yield (
                    records[rid],
                    job["model"],
                    job["condition"],
                    variant,
                    local(x["files"][key]["path"]),
                    result,
                    protocol,
                )


def aggregate(root):
    cases = list((root / "analysis/cases").glob("*/*/*/*/complete.json"))
    rows = [json.loads(p.read_text()) for p in cases]
    if not rows:
        return 0
    frame = pd.DataFrame(rows)
    frame.drop(columns=["protocol"]).to_csv(root / "analysis/stack_scores.csv", index=False)
    frames = [pd.read_csv(p.parent / "ap.csv") for p in cases]
    pd.concat(frames, ignore_index=True).to_csv(root / "analysis/ap_per_stack.csv", index=False)
    numeric = [
        "ap50",
        "mean_best_iou",
        "recall05",
        "total_cell_volume_um3",
        "below_reference_median_labels",
        "below_reference_median_um3",
        "below_median_nucleus_free_labels",
        "below_median_nucleus_free_um3",
    ]
    groups = frame.groupby(["figure", "power", "model", "input", "variant"], dropna=False)
    summary = (
        groups[numeric].mean().rename(columns=lambda c: c if c.startswith("mean_") else "mean_" + c)
    )
    summary["scenes"] = groups.size()
    summary.reset_index().to_csv(root / "analysis/model_summary.csv", index=False)
    new = frame[frame.variant.isin(["nuclei", "cell_by_nuclei_expand"])]
    n = len(new)
    pending = pending_input_repairs(root, json.loads((root / "study.json").read_text()))
    write_json(
        root / "analysis/status.json",
        {
            "state": "complete" if n == 800 and not pending else "partial",
            "pending_input_corrections": pending,
            "completed_prediction_cases": n,
            "total_prediction_cases": 800,
            "scored_mask_variants": len(rows),
            "updated": time.time(),
            "figures": {str(f): len(new[new.figure == f]) for f in [2, 3]},
        },
    )
    return n


def try_render(root):
    """An export failure must not stop scoring finished GPU results."""
    try:
        from render_matched_benchmark import render

        render(root)
        (root / "analysis/render_failure.json").unlink(missing_ok=True)
        return True
    except Exception:
        write_json(
            root / "analysis/render_failure.json",
            {"time": time.time(), "traceback": traceback.format_exc()},
        )
        traceback.print_exc()
        return False


def run(root, watch):
    (root / "analysis").mkdir(exist_ok=True)
    processed = 0
    while True:
        study = json.loads((root / "study.json").read_text())
        if any(job.get("input_repair") for job in study.get("jobs", [])):
            from manage_nuclear_input_repairs import register

            register(root, quiet=True)
            study = json.loads((root / "study.json").read_text())
        if any(job.get("caax_input_repair") for job in study.get("jobs", [])):
            from manage_caax_input_repairs import register as register_caax

            register_caax(root, quiet=True)
            study = json.loads((root / "study.json").read_text())
        changed = False
        for args in inputs(root, study):
            case_changed = score_one(root, *args)
            record, model, condition = args[:3]
            old = original_path(record, model, condition)
            if old is not None:
                case_changed = (
                    score_one(
                        root,
                        record,
                        model,
                        condition,
                        "original",
                        old,
                        protocol={"anisotropy": 1, "historical_model_and_pipeline_settings": True},
                    )
                    or case_changed
                )
            changed = case_changed or changed
            if case_changed:
                processed += 1
            # Cached cases are cheap to revisit; rebuilding all CSVs is not.
            if case_changed and processed % 8 == 0:
                aggregate(root)
                # Finish this scoring pass before the expensive full export, so
                # completed corrections never wait behind intermediate renders.
        n = aggregate(root)
        rendered = (
            try_render(root)
            if changed or n == 800 or (root / "analysis/render_failure.json").exists()
            else True
        )
        if (n == 800 and rendered and not pending_input_repairs(root, study)) or not watch:
            break
        time.sleep(30)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--watch", action="store_true")
    a = p.parse_args()
    try:
        run(a.root, a.watch)
    except Exception:
        write_json(
            a.root / "analysis/failure.json",
            {"time": time.time(), "traceback": traceback.format_exc()},
        )
        raise
