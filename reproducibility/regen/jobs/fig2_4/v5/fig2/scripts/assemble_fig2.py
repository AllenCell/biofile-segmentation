"""Assemble the republished Figure 2 (+ S2) data after the 400 mask jobs of republish/jobs/fig2.jobs are done.

Run by ../assemble.sh with the figures repo's own environment (bfs-paper-figures 958e372ae9, read-only), e.g.
  FIGREPO=/home/derekt/bfs_wt/figrep_fig2 $FIGREPO/.venv/bin/python -I assemble_fig2.py <step> [--partial]

Steps (each writes only under republish/fig2/assembly/ or republish/fig2/stage/):
  prepare   check every case (DONE, result.json, mask sha256, engine plan per model, ROI = published box with
            seg_roi_extend_dim_edges=False, eval kwargs), hash the 100 inputs once, and write a shadow study root
            assembly/study_root/ (study.json copy + analysis/cases/<id>/<model>/<input>/nuclei/complete.json
            receipts pointing at the republished masks), the layout score_figure2_reference_options.py reads.
            --partial: a case that is not done yet uses its PUBLISHED mask and receipt (marked in collected.csv);
            only for testing the plumbing.
  stage     stage/figure2_reference_options_2026-09-23/matched_cpdino/ (the scorer's tables + source_masks.json +
            validation.json + README.md) and stage/figure2_matched/ (Figure 2 E/F sections, metadata.json, the six
            S2 section files, alternative_models.json), mirroring scripts/stage_figure2_reference_options.py,
            stage_figure2_matched.py and stage_alternative_model_sections.py (Figure 2 half) of the figures repo.
            Section coordinates are re-selected by the published rule (select_sections) on the regenerated
            reference; the renderers' own checks (load_scores, verify_image_identity, asset sha256) are re-run.
  report    change_report.csv: every number Figure 2 and S2 draw or print, published vs republished.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

FIG = Path(__file__).resolve().parents[1]  # republish/fig2
ASM = FIG / "assembly"
STAGE = FIG / "stage"
SUFFIX = ""  # "_partial_test" with --partial: assembly/, stage/ and the report get that suffix
FIGREPO = Path(os.environ.get("FIGREPO", "/home/derekt/bfs_wt/figrep_fig2"))
STUDY = Path("/mnt/f/BFS_final_figures_20260921")
PUBDATA = FIGREPO / "data"
T2 = "figure2_reference_options_2026-09-23/matched_cpdino"
M2 = "figure2_matched"
EF = {"high": "F2-H-S24", "low": "F2-L-S21"}
S2_MODELS = ("cpsam_v2", "cpdino", "cpdino-vitb")
S3_ROOT = Path("/mnt/f/seg_boundary_alignment_score")
S3_STACKS = ("F2-H-S00", "F2-H-S05", "F2-H-S17", "F2-H-S24", "F2-L-S05", "F2-L-S11", "F2-L-S14", "F2-L-S21")
sys.path.insert(0, str(FIGREPO / "scripts"))
sys.path.insert(0, str(FIGREPO / "src"))


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for part in iter(lambda: f.read(8 << 20), b""):
            h.update(part)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, default=str) + "\n")
    tmp.replace(path)


# ---------------------------------------------------------------------------------------------------- prepare
def kept_count(path):
    from score_matched_benchmark import keep_ids, read

    return len(keep_ids(read(path)))


def check_case(c, census):
    """Return a collected row for one case; raise on anything that would make the mask unusable."""
    d = FIG / c["case_id"]
    row = dict(case_id=c["case_id"], record=c["record"], power=c["power"], model=c["model"], input=c["input"])
    if not (d / "DONE").exists():
        return dict(row, source="missing")
    r = json.loads((d / "result.json").read_text())
    nuc = r["files"]["nuclei"]
    problems = []
    if r["state"] != "complete":
        problems.append("state")
    if digest(d / "nuclei.tif") != nuc["sha256"]:
        problems.append("mask sha256 differs from result.json")
    if nuc["shape_zyx"] != [int(v) for v in c["shape_zyx"].split("x")]:
        problems.append("shape")
    if not r["eval_kwargs_identical_to_published"]:
        problems.append("eval kwargs")
    if r["engine"]["mode"] != "compile_model_trt" or r["eval_calls"][0]["engine"] != "TRTEngineModule":
        problems.append("engine")
    if r["seg_roi_extend_dim_edges_read"] is not False:
        problems.append("seg_roi_extend_dim_edges not False")
    box = None
    if r["seg_roi_enable"]:
        calls = r["roi_calls"]
        if len(calls) != 1 or calls[0]["extend_dim_edges"] is not False:
            problems.append(f"roi calls {calls}")
        box = calls[0]["box"] if calls else None
        pub = census.get((c["record"], c["input"]))
        if pub is None or box != pub["published_roi"]:
            problems.append(f"ROI {box} != published {pub and pub['published_roi']}")
    elif r["roi_calls"]:
        problems.append("ROI detector ran on a no-ROI replacement")
    assert not problems, (c["case_id"], problems)
    return dict(
        row,
        source="republished",
        mask=str(d / "nuclei.tif"),
        sha256=nuc["sha256"],
        n_objects=nuc["n_objects"],
        n_prediction_scored=kept_count(d / "nuclei.tif"),
        plan_sha256=r["engine"]["plan_sha256"],
        engine_built=r["engine"]["built"],
        roi_box=box,
        eval_input_identical_to_published=r["eval_input_identical_to_published"],
        file_identical_to_published=r["file_identical_to_published"],
        segmentation_seconds=round(r["segmentation_seconds"], 1),
        tree=r["tree"],
    )


def prepare(a):
    cases = list(csv.DictReader(open(FIG / "cases.csv", newline="")))
    assert len(cases) == 400
    census = {}
    for x in csv.DictReader(open(FIG / "roi_census.csv", newline="")):
        census[(x["record"], x["input"])] = dict(published_roi=json.loads(x["published_roi"]))
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(check_case, cases, [census] * len(cases)))
    missing = [r for r in rows if r["source"] == "missing"]
    if missing and not a.partial:
        raise SystemExit(
            f"{len(missing)} of 400 cases are not done (first: {missing[0]['case_id']}); "
            "run the jobs first, or pass --partial to test with published masks in their place"
        )
    done = [r for r in rows if r["source"] == "republished"]
    for model in {r["model"] for r in done}:
        plans = {r["plan_sha256"] for r in done if r["model"] == model}
        assert len(plans) == 1, f"{model}: cases ran on {len(plans)} different engine plans: {plans}"
    trees = {r["tree"] for r in done}
    assert len(trees) <= 1, trees
    # inputs: hash the 100 input files once (the runner checked size + mtime only)
    inputs = sorted({(c["input_path"], c["input_sha256"]) for c in cases})
    if not a.skip_input_hash:
        with ProcessPoolExecutor(a.workers) as ex:
            got = list(ex.map(digest, [p for p, _ in inputs]))
        bad = [p for (p, s), g in zip(inputs, got) if g != s]
        assert not bad, f"inputs changed since publication: {bad}"
    # shadow study root
    root = ASM / "study_root"
    if root.exists():
        shutil.rmtree(root)
    (root / "analysis/cases").mkdir(parents=True)
    shutil.copy2(STUDY / "study.json", root / "study.json")
    by = {(c["record"], c["model"], c["input"]): c for c in cases}
    for r in rows:
        c = by[(r["record"], r["model"], r["input"])]
        src = STUDY / "analysis/cases" / r["record"] / r["model"] / r["input"] / "nuclei"
        receipt = json.loads((src / "complete.json").read_text())
        if r["source"] == "republished":
            assert receipt["prediction_sha256"] == c["published_sha256"]
            receipt = {k: receipt[k] for k in ("figure", "stack", "power", "model", "input", "variant", "protocol")}
            receipt.update(
                version="republish-main-defadd9e6",
                prediction_path=r["mask"],
                prediction_sha256=r["sha256"],
                n_prediction_scored=r["n_prediction_scored"],
                n_prediction_all=r["n_objects"],
                source_receipt=str(FIG / r["case_id"] / "result.json"),
                published_prediction_path=c["published_mask"],
                published_prediction_sha256=c["published_sha256"],
            )
        else:  # --partial only: the published mask stands in
            r.update(mask=c["published_mask"], sha256=c["published_sha256"], source="published (partial test)")
        write_json(root / "analysis/cases" / r["record"] / r["model"] / r["input"] / "nuclei/complete.json", receipt)
    ASM.mkdir(exist_ok=True)
    # Figure S3 input manifest for optimized/run_matched_benchmark.py (S3 itself is not assembled here; README.md)
    s3 = []
    for e in json.loads((S3_ROOT / "optimized/manifest.json").read_text()):
        if e["stack"] not in S3_STACKS:
            continue
        mine = {(r["model"], r["input"]): r["mask"] for r in rows if r["record"] == e["stack"]}
        e = dict(e, reference=mine[("cpdino", "restored")])
        e["predictions"] = {k: mine[tuple(k.rsplit("_", 1))] for k in e["predictions"]}
        s3.append(e)
    assert len(s3) == len(S3_STACKS), [e["stack"] for e in s3]
    write_json(ASM / "s3_manifest.json", s3)
    pd.DataFrame(rows).to_csv(ASM / "collected.csv", index=False)
    print(
        f"prepare: {len(done)} republished, {len(rows) - len(done)} published stand-ins (partial={a.partial}); "
        f"engine plans: { {r['model']: r['plan_sha256'][:12] for r in done} }"
    )


# ------------------------------------------------------------------------------------------------------ stage
def stage_tables(a):
    src = ASM / "scoring"
    prov = json.loads((src / "tables/provenance.json").read_text())
    assert prov["predictions"] == 400 and prov["self_comparisons"] == 50
    for name, checksum in prov["outputs"].items():
        assert digest(src / "tables" / name) == checksum, name
    out = STAGE / T2
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    summary = pd.read_csv(src / "tables/stack_scores.csv")
    collected = pd.read_csv(ASM / "collected.csv")
    keys = summary.set_index(["stack", "model", "input"])
    for r in collected.itertuples():
        row = keys.loc[(r.record, r.model, r.input)]
        assert row.prediction_sha256 == r.sha256, (r.case_id, "scored mask is not the collected one")
        if r.source == "republished":
            assert row.n_prediction_scored == r.n_prediction_scored or row.self_reference, r.case_id
    plans = {}
    for rid, group in summary.groupby("stack"):
        plan = json.loads((src / "scenes" / rid / "sources.json").read_text())
        plans[rid] = plan
        assert len(plan["cases"]) == 8 and group.reference_sha256.nunique() == 1
        ref = group[(group.model == "cpdino") & (group.input == "restored")].iloc[0]
        assert group.n_reference.eq(ref.n_prediction_scored).all()
        assert ref.prediction_sha256 == ref.reference_sha256
    controls = summary[summary.self_reference]
    assert len(controls) == 50 and controls[["ap50", "recall05", "mean_best_iou"]].eq(1).all().all()
    for f in (src / "tables").iterdir():
        if f.is_file():
            shutil.copy2(f, out / f.name)
    write_json(out / "source_masks.json", plans)
    n_rep = int((collected.source == "republished").sum())
    write_json(
        out / "validation.json",
        dict(
            comparisons=400,
            scenes=50,
            self_comparisons=50,
            republished_predictions=n_rep,
            published_stand_ins=400 - n_rep,
            partial_test=bool(400 - n_rep),
            same_restored_cpdino_reference_for_every_model_and_input_within_scene=True,
            all_self_comparisons_exact=True,
            inference_run=True,
            inference=(
                "BFS main defadd9e6 (#857 + #864), seg_roi_extend_dim_edges=False, every other "
                "setting from the published run's own processing_parameters.csv plus seg_tile_grid=cellpose and "
                "seg_tile_grid_halo=False; TensorRT 11.4 FP16 engines (TRT_ENGINE_VERSION 5, torch 2.15.0); runner "
                "republish_v5/fig2/scripts/regen_case.py, which mirrors run_nuclear_benchmark.run"
            ),
            engine_plans=collected[collected.source == "republished"].groupby("model").plan_sha256.first().to_dict(),
            study_provenance=json.loads((src / "study_provenance.json").read_text()),
            outputs={p.name: digest(p) for p in sorted(out.glob("*.csv*"))},
        ),
    )
    (out / "README.md").write_text(
        "# Figure 2 matched reference, republished\n\n"
        "Republished on BFS main defadd9e6 (#857 + #864) with seg_roi_extend_dim_edges=False and TensorRT 11.4 "
        "FP16 engines that match PyTorch fp32 (#864). Same scoring code and protocol as the published tables "
        "(scripts/score_figure2_reference_options.py at 958e372ae9); the 400 masks and the 50 restored-cpdino "
        "references were regenerated. The published raw-input cpsam, cpsam_v2 and cpdino-vitb masks came from an "
        "fp16 overflow in the published TensorRT 10 engines; the restored-input masks barely change. Receipts: "
        "validation.json and D:/BFS_repro_main_20261027/republish_v5/fig2/assembly/collected.csv; every changed "
        "number: republish_v5/fig2/change_report.csv.\n"
    )
    return summary


def select_sections_from_mask(ref_path, rid, shape, spacing):
    """scripts/render_figure2_orthogonal_preview.select_sections, reading planes 50/170 of the reference itself.

    The published code reads them from analysis/cases/<id>/cpdino/restored/nuclei/planes.npz (prediction planes
    1 and 4 = z 50 and 170 of the same mask); the republished reference has no such cache.
    """
    import tifffile
    from render_figure2_orthogonal_preview import window
    from scipy import ndimage

    with tifffile.TiffFile(ref_path) as tif:
        masks = [tif.pages[50].asarray(), tif.pages[170].asarray()]
    specs = []
    for plane, z in zip(masks, [50, 170], strict=True):
        if rid == "F2-L-S21" and z == 50:
            y, x = 180, 430
            reason = "User-circled junction, identical to the preceding 3D diagnostic"
        else:
            ids, areas = np.unique(plane, return_counts=True)
            ids = ids[(ids > 0) & (areas >= 80)]
            centers = np.asarray(ndimage.center_of_mass(plane > 0, labels=plane, index=ids))
            target = np.array([shape[1] * 0.25, shape[2] * 0.47])
            y, x = np.rint(centers[np.argmin(((centers - target) ** 2).sum(axis=1))]).astype(int)
            reason = (
                "Centroid of the restored cpdino XY label nearest the fixed upper-central "
                "field location (25% height, 47% width), among labels with >=80 plane pixels; "
                "chosen by position without using CPSAM agreement"
            )
        z0, z1 = window(z, round(25 / spacing[0]), shape[0])
        y0, y1 = window(int(y), round(25 / spacing[1]), shape[1])
        x0, x1 = window(int(x), round(25 / spacing[2]), shape[2])
        specs.append(dict(z=z, y=int(y), x=int(x), crop_zyx=[z0, z1, y0, y1, x0, x1], selection=reason))
    return specs


def stage_sections(summary):
    from render_figure2_orthogonal_preview import local, read_sections

    study = json.loads((STUDY / "study.json").read_text())
    out = STAGE / M2
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    table = STAGE / T2 / "stack_scores.csv"
    metadata = {
        "schema_version": 1,
        "kind": "lossless native sections, not raw-volume replacement",
        "study_sha256": digest(STUDY / "study.json"),
        "powers": {},
    }
    for power, rid in EF.items():
        record = next(r for r in study["figure2"]["records"] if r["id"] == rid)
        shape, spacing = record["shape_zyx"], record["spacing_zyx_um"]
        rows = summary[summary["stack"] == rid]
        pick = {(r.model, r.input): r for r in rows.itertuples()}
        ref = pick[("cpdino", "restored")]
        specs = select_sections_from_mask(ref.prediction_path, rid, shape, spacing)
        sources, views = {}, {}
        for condition, layer in [("raw", "raw_image"), ("restored", "h2b_denoised")]:
            path = local(record["layers"][layer]["path"])
            sources[condition] = dict(path=str(path), sha256=digest(path))
            views[condition] = read_sections(path, specs, shape)
        for name, model, condition in [
            ("comparison", "cpdino", "restored"),
            ("raw_pred", "cpsam", "raw"),
            ("restored_pred", "cpsam", "restored"),
        ]:
            r = pick[(model, condition)]
            assert digest(r.prediction_path) == r.prediction_sha256
            views[name] = read_sections(Path(r.prediction_path), specs, shape)
            sources[name] = dict(
                path=r.prediction_path,
                sha256=r.prediction_sha256,
                scoring_receipt=str(
                    ASM / "study_root/analysis/cases" / rid / model / condition / "nuclei/complete.json"
                ),
                model=model,
                input=condition,
                nuclear_cellprob=0,
            )
        limits = {c: np.percentile(np.stack([s["xy"] for s in views[c]]), [1, 99.5]) for c in ["raw", "restored"]}
        info = dict(
            scene=rid,
            irradiance_mW_cm2=record["irradiance_mW_cm2"],
            panel="E" if power == "high" else "F",
            spacing_zyx_um=spacing,
            shape_zyx=shape,
            sections=specs,
            sources=sources,
            image_limits={c: v.tolist() for c, v in limits.items()},
            xy_matches_existing_main_panels=True,
            contours="2D boundaries of native mask sections; no projection",
            all_inputs_share_section_coordinates=True,
        )
        arrays = {
            f"{source}_{i}_{view}": value
            for source, sections in views.items()
            for i, section in enumerate(sections)
            for view, value in section.items()
        }
        target = out / f"{power}_sections.npz"
        np.savez_compressed(target, **arrays)
        with np.load(target, allow_pickle=False) as check:
            assert all(np.array_equal(value, check[key]) for key, value in arrays.items())
        metadata["powers"][power] = {
            "asset": target.name,
            "asset_sha256": digest(target),
            "bytes": target.stat().st_size,
            "metadata": info,
        }
        # the renderer's own binding check (nuclear_orthogonal.verify_image_identity)
        assert rows.reference_sha256.eq(info["sources"]["comparison"]["sha256"]).all()
        for condition in ("raw", "restored"):
            assert pick[("cpsam", condition)].prediction_sha256 == info["sources"][condition + "_pred"]["sha256"]
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    # S2: the other three models at the same coordinates (stage_alternative_model_sections, Figure 2 half)
    manifest = dict(
        figure=2,
        score_table=f"data/{T2}/stack_scores.csv",
        score_table_sha256=digest(table),
        models={},
    )
    for model in S2_MODELS:
        manifest["models"][model] = {}
        for power, saved in metadata["powers"].items():
            info = saved["metadata"]
            data, sources = {}, {}
            for condition in ("raw", "restored"):
                row = summary[
                    (summary["stack"] == info["scene"]) & (summary.model == model) & (summary.input == condition)
                ].iloc[0]
                path = Path(row.prediction_path)
                if digest(path) != row.prediction_sha256:
                    raise ValueError(f"Prediction changed since scoring: {path}")
                for index, section in enumerate(read_sections(path, info["sections"], info["shape_zyx"])):
                    for plane, array in section.items():
                        data[f"{condition}_pred_{index}_{plane}"] = array
                sources[condition + "_pred"] = dict(
                    path=str(path), sha256=row.prediction_sha256, model=model, input=condition, cellprob=0
                )
            target = out / f"{model}_{power}_sections.npz"
            np.savez_compressed(target, **data)
            manifest["models"][model][power] = dict(
                asset=target.name, asset_sha256=digest(target), scene=info["scene"], sources=sources
            )
    (out / "alternative_models.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return metadata


def renderer_checks():
    """matched_reference.load_scores on the staged table (the figure refuses to render otherwise)."""
    scores = pd.read_csv(STAGE / T2 / "stack_scores.csv")
    assert len(scores) == 400 and scores.figure.eq(2).all()
    assert scores.reference_option.eq("matched_cpdino").all()
    assert not scores.duplicated(["stack", "model", "input"]).any()
    assert set(scores.model) == {"cpsam", "cpsam_v2", "cpdino", "cpdino-vitb"}
    assert scores.groupby(["power", "model", "input"]).size().eq(25).all()
    assert scores.groupby("stack").reference_sha256.nunique().eq(1).all()
    controls = scores[(scores.model == "cpdino") & (scores.input == "restored")]
    assert len(controls) == 50 and controls.self_reference.all()
    assert controls.reference_sha256.eq(controls.prediction_sha256).all()
    assert controls[["ap50", "recall05", "mean_best_iou"]].eq(1).all().all()
    meta = json.loads((STAGE / M2 / "metadata.json").read_text())
    for power, saved in meta["powers"].items():
        assert digest(STAGE / M2 / saved["asset"]) == saved["asset_sha256"]
    alt = json.loads((STAGE / M2 / "alternative_models.json").read_text())
    assert alt["score_table_sha256"] == digest(STAGE / T2 / "stack_scores.csv")
    for model, powers in alt["models"].items():
        for power, saved in powers.items():
            assert digest(STAGE / M2 / saved["asset"]) == saved["asset_sha256"]
            for cond in ("raw", "restored"):
                row = scores[(scores["stack"] == saved["scene"]) & (scores.model == model) & (scores.input == cond)]
                assert row.prediction_sha256.iloc[0] == saved["sources"][cond + "_pred"]["sha256"]


def stage(a):
    summary = stage_tables(a)
    stage_sections(summary)
    renderer_checks()
    files = sorted(p for p in STAGE.rglob("*") if p.is_file())
    with open(STAGE / "SHA256SUMS", "w") as f:
        for p in files:
            if p.name != "SHA256SUMS":
                f.write(f"{digest(p)}  {p.relative_to(STAGE)}\n")
    print(f"stage: {len(files)} files under {STAGE}")


# ----------------------------------------------------------------------------------------------------- report
def _gz_equal(a, b):
    return gzip.decompress(Path(a).read_bytes()) == gzip.decompress(Path(b).read_bytes())


def compare_table(rows, name, keys, values, panel, pub_dir, new_dir, displayed=None):
    p = pd.read_csv(pub_dir / name)
    n = pd.read_csv(new_dir / name)
    j = p.merge(n, on=keys, how="outer", suffixes=("_published", "_republished"), indicator=True)
    for r in j.itertuples(index=False):
        d = r._asdict()
        key = ";".join(f"{k}={d[k]}" for k in keys)
        for v in values:
            a, b = d.get(f"{v}_published"), d.get(f"{v}_republished")
            num = all(isinstance(x, (int, float, np.integer, np.floating)) for x in (a, b))
            delta = (b - a) if num else ""
            same = (a == b) or (num and pd.isna(a) and pd.isna(b))
            shown = ""
            if displayed:
                shown = f"{displayed(d, '_published')}/{displayed(d, '_republished')}"
            rows.append(
                dict(
                    figure="2",
                    panel=panel,
                    table=name,
                    key=key,
                    quantity=v,
                    published=a,
                    republished=b,
                    delta=delta,
                    changed=not same,
                    displayed_published_republished=shown,
                )
            )


def report(a):
    pub = PUBDATA / T2
    new = STAGE / T2
    rows = []
    compare_table(
        rows,
        "figure_2_nuclei_ap.csv",
        ["power", "model", "condition", "iou_threshold"],
        ["ap"],
        "A (high) / B (low)",
        pub,
        new,
    )

    def shown(d, s):
        n = d.get("n" + s)
        return "" if n is None or pd.isna(n) else bool(n >= 30)

    compare_table(
        rows,
        "figure_2_nuclei_depth_and_cnr.csv",
        ["power", "model", "condition", "row", "x"],
        ["y", "n"],
        "C (depth) / D (CNR); bins drawn when n >= 30",
        pub,
        new,
        displayed=shown,
    )
    compare_table(
        rows,
        "figure_2_nuclei_cnr_depth_facets.csv",
        ["power", "model", "condition", "depth_band_um", "bin_center"],
        ["accuracy", "n"],
        "companion (four depth bands)",
        pub,
        new,
        displayed=shown,
    )
    compare_table(
        rows,
        "model_summary.csv",
        ["power", "model", "input", "self_reference"],
        ["ap50", "mean_best_iou", "recall05", "n_reference", "n_prediction_scored"],
        "summary (guide table; A/B at IoU 0.5)",
        pub,
        new,
    )
    # retained reference nuclei (scoring denominators) per irradiance
    for label, d in (("published", pub), ("republished", new)):
        s = pd.read_csv(d / "stack_scores.csv")
        ctl = s[s.self_reference]
        for power, g in ctl.groupby("power"):
            rows.append(
                dict(
                    figure="2",
                    panel="denominator",
                    table="stack_scores.csv",
                    key=f"power={power}",
                    quantity=f"retained_reference_nuclei_total[{label}]",
                    published=None,
                    republished=None,
                    delta="",
                    changed="",
                    displayed_published_republished=int(g.n_reference.sum()),
                )
            )
    # Figure 2 E/F and S2: section coordinates and the masks drawn
    pm = json.loads((PUBDATA / M2 / "metadata.json").read_text())
    nm = json.loads((STAGE / M2 / "metadata.json").read_text())
    for power in ("high", "low"):
        a_info, b_info = pm["powers"][power]["metadata"], nm["powers"][power]["metadata"]
        for i, (sa, sb) in enumerate(zip(a_info["sections"], b_info["sections"], strict=True)):
            for k in ("z", "y", "x"):
                rows.append(
                    dict(
                        figure="2",
                        panel=f"{'E' if power == 'high' else 'F'} / S2 {power}",
                        table="figure2_matched/metadata.json",
                        key=f"{a_info['scene']};section={i}",
                        quantity=k,
                        published=sa[k],
                        republished=sb[k],
                        delta=sb[k] - sa[k],
                        changed=sa[k] != sb[k],
                        displayed_published_republished="",
                    )
                )
        for src in ("comparison", "raw_pred", "restored_pred"):
            x, y = a_info["sources"][src], b_info["sources"][src]
            rows.append(
                dict(
                    figure="2",
                    panel=f"{'E' if power == 'high' else 'F'}",
                    table="figure2_matched/metadata.json",
                    key=f"{a_info['scene']};{src};{x['model']};{x['input']}",
                    quantity="mask_sha256",
                    published=x["sha256"],
                    republished=y["sha256"],
                    delta="",
                    changed=x["sha256"] != y["sha256"],
                    displayed_published_republished="",
                )
            )
        for c in ("raw", "restored"):
            for q, (u, v) in zip(("limit_lo", "limit_hi"), zip(a_info["image_limits"][c], b_info["image_limits"][c])):
                rows.append(
                    dict(
                        figure="2",
                        panel=f"{'E' if power == 'high' else 'F'}",
                        table="figure2_matched/metadata.json",
                        key=f"{a_info['scene']};{c} image",
                        quantity=q,
                        published=u,
                        republished=v,
                        delta=v - u,
                        changed=u != v,
                        displayed_published_republished="",
                    )
                )
    pa = json.loads((PUBDATA / M2 / "alternative_models.json").read_text())
    na = json.loads((STAGE / M2 / "alternative_models.json").read_text())
    for model in S2_MODELS:
        for power in ("high", "low"):
            for src in ("raw_pred", "restored_pred"):
                x, y = pa["models"][model][power]["sources"][src], na["models"][model][power]["sources"][src]
                rows.append(
                    dict(
                        figure="S2",
                        panel=f"page {model}, {power}",
                        table="figure2_matched/alternative_models.json",
                        key=f"{pa['models'][model][power]['scene']};{src}",
                        quantity="mask_sha256",
                        published=x["sha256"],
                        republished=y["sha256"],
                        delta="",
                        changed=x["sha256"] != y["sha256"],
                        displayed_published_republished="",
                    )
                )
    # legend numbers that do not depend on the masks (listed so the report covers every printed number)
    for q, v in [
        ("scenes per irradiance", 25),
        ("wavelength nm", 640),
        ("irradiance high mW/cm2", 1820),
        ("irradiance low mW/cm2", 224),
        ("high-irradiance volumes that supplied training slices", 23),
        ("inter-annotator AP@0.5 line", 0.743),
        ("recall IoU threshold", 0.5),
        ("min references per bin", 30),
        ("section depths um", "25, 85"),
        ("cell-probability threshold", 0),
        ("scale bar XY um", 20),
        ("scale bar XZ/YZ um", 10),
        ("panel D CNR axis high", "0-13"),
        ("panel D CNR axis low", "0-5"),
    ]:
        rows.append(
            dict(
                figure="2",
                panel="legend/axes (not mask-derived)",
                table="figure_2.py / matched_reference.py",
                key=q,
                quantity="constant",
                published=v,
                republished=v,
                delta="",
                changed=False,
                displayed_published_republished="",
            )
        )
    out = FIG / f"change_report{SUFFIX}.csv"
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    changed = df[df.changed.astype(str) == "True"]
    print(f"report: {len(df)} numbers, {len(changed)} changed -> {out}")
    print(changed.groupby(["figure", "table", "quantity"]).size().to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["prepare", "stage", "report"])
    ap.add_argument("--partial", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--skip-input-hash", action="store_true")
    a = ap.parse_args()
    global ASM, STAGE, SUFFIX
    if a.partial:
        SUFFIX = "_partial_test"
        ASM, STAGE = FIG / f"assembly{SUFFIX}", FIG / f"stage{SUFFIX}"
    {"prepare": prepare, "stage": stage, "report": report}[a.step](a)


if __name__ == "__main__":
    main()
