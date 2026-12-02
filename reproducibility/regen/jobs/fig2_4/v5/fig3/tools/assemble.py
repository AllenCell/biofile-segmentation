"""Assemble the Figure 3 republish: gather masks, re-score, stage the frozen figure data, write the change report.

Run through ../assemble.sh with the bfs-paper-figures uv environment (PR #8 head 958e372ae), CPU only. Steps:

1. gather   every case's regenerated cell.tif (DONE + result.json ok + sha256 re-checked). With --partial, a case
            without DONE falls back to its PUBLISHED mask and is marked so (testing only).
2. root     a stand-in study root shaped like F:/BFS_final_figures_20260921 for the scorer: a byte copy of study.json
            and one receipt analysis/cases/<scene>/<model>/<input>/cell_by_nuclei_expand/complete.json per case, the
            published receipt with prediction_path/prediction_sha256/n_prediction_scored replaced (published values
            kept as published_*). This is the layout score_figure3_reference_options.py and
            stage_figure3_orthogonal.py read.
3. score    the repository's own score_figure3_reference_options.score_scene for every scene, then its export()
            (the same calls its main() makes). --partial reuses the archived scene folder
            F:/BFS_figure3_reference_options_20260923/scenes/<scene> for scenes with no regenerated mask.
4. stage    <stage>/figure3_reference_options_2026-09-23/matched_cpdino/ (the 7 tables + source_masks.json +
            validation.json, as stage_figure3_reference_options.py writes them; its checks against the historical
            masks are replaced by the same checks against the republish receipts) and
            <stage>/figure3_matched_review/ (the repository's stage_figure3_orthogonal.main unchanged, then the
            Figure 3 half of stage_alternative_model_sections.py with its output folder and score table redirected).
5. check    the renderers' own loaders/asserts (matched_reference.load_scores, verify_image_identity,
            cell_orthogonal.load_views, alternative_model_montages.load_model_views) against the staged folder,
            read-only (nothing is rendered or written into a figures repository).
6. report   change_report.csv: every number in every staged table and section metadata, published (the committed
            data at 958e372ae) vs republished; change_summary.md with the legend-level numbers; and
            republish_vs_main_trt11.csv (cases also run by the previous agents on main f30b1d277 with the same
            engines: identical where #825 left the ROI alone, which is a determinism check across processes).

usage: assemble.py --figrepo <checkout> [--partial] [--workers N]
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import gzip
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

FIG = Path("/mnt/d/BFS_repro_main_20261027/republish_v5/fig3")
FIGREPO = Path(os.environ.get("FIGREPO", "/home/derekt/bfs_wt/figrep_fig3"))
sys.path.insert(0, str(FIGREPO / "scripts"))  # module level, so pool workers can import the repo scripts too
CASES = FIG / "tools/cases.jsonl"
PUB_ROOT = Path("/mnt/f/BFS_final_figures_20260921")
PUB_SCENES = Path("/mnt/f/BFS_figure3_reference_options_20260923/scenes")
MAIN_TRT11 = Path("/mnt/d/BFS_repro_main_20261027/fig3/main_trt11")
FIGREPO_HEAD = "958e372ae"
VARIANT = "cell_by_nuclei_expand"
TABLES = "figure3_reference_options_2026-09-23/matched_cpdino"
REVIEW = "figure3_matched_review"
MODELS = ("cpsam", "cpsam_v2", "cpdino", "cpdino-vitb")


def digest(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- 1. gather
def gather(partial):
    cases = [json.loads(x) for x in CASES.read_text().splitlines() if x.strip()]
    assert len(cases) == 400
    rows, missing = [], []
    for c in cases:
        out = Path(c["out"])
        if (out / "DONE").exists():
            r = json.loads((out / "result.json").read_text())
            assert r["ok"] and r["case"]["case"] == c["case"], c["case"]
            mask, sha = out / "cell.tif", r["files"]["cell"]["sha256"]
            assert digest(mask) == sha, f"{mask} changed since its run"
            rows.append(dict(c, source="regenerated", mask=str(mask), sha256=sha, result=r))
        elif partial:
            mask = Path(c["published_dir"]) / "cell.tif"
            rows.append(dict(c, source="published", mask=str(mask), sha256=c["published_cell_sha256"], result=None))
        else:
            missing.append(c["case"])
    if missing:
        raise SystemExit(
            f"{len(missing)} of 400 cases have no DONE file, e.g. {missing[:5]}; run them first (or --partial to test)"
        )
    n = sum(r["source"] == "regenerated" for r in rows)
    log(f"gathered 400 masks: {n} regenerated, {400 - n} published (partial fallback)")
    return rows


# ---------------------------------------------------------------- 2. stand-in root
def eligible_count(path):
    from score_matched_benchmark import keep_ids, read

    return int(len(keep_ids(read(str(path)))))


def build_root(rows, root, workers):
    root.mkdir(parents=True)
    shutil.copy2(PUB_ROOT / "study.json", root / "study.json")
    todo = [r for r in rows if r["source"] == "regenerated"]
    with ProcessPoolExecutor(workers) as ex:
        counts = dict(zip([r["case"] for r in todo], ex.map(eligible_count, [r["mask"] for r in todo]), strict=True))
    for r in rows:
        rel = Path("analysis/cases") / r["record"] / r["model"] / r["input"] / VARIANT / "complete.json"
        receipt = json.loads((PUB_ROOT / rel).read_text())
        assert receipt["prediction_sha256"] == r["published_cell_sha256"], r["case"]
        if r["source"] == "regenerated":
            receipt.update(
                published_prediction_path=receipt["prediction_path"],
                published_prediction_sha256=receipt["prediction_sha256"],
                published_n_prediction_scored=receipt["n_prediction_scored"],
                prediction_path=r["mask"],
                prediction_sha256=r["sha256"],
                n_prediction_scored=counts[r["case"]],
                republish_case=r["case"],
                source_receipt=str(Path(r["mask"]).with_name("result.json")),
                published_source_receipt=receipt.get("source_receipt"),
                republish_note="Only prediction_path, prediction_sha256 and n_prediction_scored describe the regenerated "
                "mask; the historical-reference scores in this receipt (ap50, mean_best_iou, ...) are the published mask's "
                "and are not read by the matched-reference scorer.",
            )
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(json.dumps(receipt, indent=1))
    log(f"stand-in root {root}: study.json + 400 receipts")


# ---------------------------------------------------------------- 3. score
def score_one(root, scored, record):
    from score_figure3_reference_options import score_scene

    return score_scene(root, scored, record)


def score(rows, root, scored, workers, partial, figrepo):
    from score_figure3_reference_options import export

    records = json.loads((root / "study.json").read_text())["figure3"]["records"]
    assert len(records) == 50
    scored.mkdir(parents=True)
    script = figrepo / "scripts/score_figure3_reference_options.py"
    (scored / "study_provenance.json").write_text(
        json.dumps(
            dict(
                source_study=str(root / "study.json"),
                source_sha256=digest(root / "study.json"),
                script_sha256=digest(script),
                workers=workers,
            ),
            indent=2,
        )
        + "\n"
    )
    touched = {r["record"] for r in rows if r["source"] == "regenerated"}
    todo = [rec for rec in records if rec["id"] in touched or not partial]
    for rec in records:
        if rec not in todo:  # --partial only: nothing regenerated in this scene; reuse the archived scores
            (scored / "scenes").mkdir(exist_ok=True)
            shutil.copytree(PUB_SCENES / rec["id"], scored / "scenes" / rec["id"])
    log(f"scoring {len(todo)} scenes ({50 - len(todo)} reused from the archive) on {workers} workers")
    with ProcessPoolExecutor(workers) as ex:
        futs = [ex.submit(score_one, root, scored, rec) for rec in todo]
        for i, f in enumerate(as_completed(futs), 1):
            log(f"scored {i}/{len(todo)}", json.dumps(f.result()))
    export(scored, records)
    log("exported tables to", scored / "tables")


# ---------------------------------------------------------------- 4. stage
def stage_tables(root, scored, stage):
    import numpy as np
    import pandas as pd

    out = stage / TABLES
    provenance = json.loads((scored / "tables/provenance.json").read_text())
    assert provenance["predictions"] == 400 and provenance["self_comparisons"] == 50
    for name, checksum in provenance["outputs"].items():
        assert digest(scored / "tables" / name) == checksum
    summary = pd.read_csv(scored / "tables/stack_scores.csv")
    receipts = []
    for _, r in summary.iterrows():
        p = root / "analysis/cases" / r["stack"] / r["model"] / r["input"] / VARIANT / "complete.json"
        x = json.loads(p.read_text())
        receipts.append(
            dict(
                stack=r["stack"],
                model=r["model"],
                input=r["input"],
                prediction_sha256=x["prediction_sha256"],
                n_prediction_scored=x["n_prediction_scored"],
            )
        )
    joined = summary.merge(
        pd.DataFrame(receipts), on=["stack", "model", "input"], suffixes=("_new", "_receipt"), validate="one_to_one"
    )
    assert len(joined) == 400
    assert joined.prediction_sha256_new.eq(joined.prediction_sha256_receipt).all()
    assert joined.n_prediction_scored_new.eq(joined.n_prediction_scored_receipt).all()
    plans = {}
    for rid, group in summary.groupby("stack"):
        plan = json.loads((scored / "scenes" / rid / "sources.json").read_text())
        plans[rid] = plan
        assert len(plan["cases"]) == 8
        assert group.reference_sha256.nunique() == 1 and group.reference_sha256.eq(plan["reference_sha256"]).all()
        ref = group[(group.model == "cpdino") & (group.input == "restored")].iloc[0]
        assert group.n_reference.eq(ref.n_prediction_scored).all()
        assert ref.prediction_sha256 == ref.reference_sha256
        prior_raw = json.loads((PUB_ROOT / "analysis/reference" / rid / "metadata.json").read_text())
        assert group.raw_sha256.eq(prior_raw["raw_sha256"]).all()
    prior = pd.read_csv(PUB_ROOT / "diagnostics/cross_model_agreement/scores.csv")
    controls = []
    for row in prior[prior.variant.eq(VARIANT)].to_dict("records"):  # informational now: the masks are new
        cur = summary[
            (summary["stack"] == row["stack"]) & (summary.model == "cpsam") & summary.input.eq("restored")
        ].iloc[0]
        controls.append(
            dict(
                stack=row["stack"],
                published_ap50=float(row["agreement_at_iou_05"]),
                republished_ap50=float(cur.ap50),
                same_masks_as_published=bool(
                    cur.prediction_sha256 == row["cpsam_sha256"] and cur.reference_sha256 == row["cpdino_sha256"]
                ),
            )
        )
        if controls[-1]["same_masks_as_published"]:
            np.testing.assert_allclose(cur.ap50, row["agreement_at_iou_05"], rtol=0, atol=1e-15)
    out.mkdir(parents=True)
    for source in (scored / "tables").iterdir():
        if source.is_file():
            shutil.copy2(source, out / source.name)
    (out / "source_masks.json").write_text(json.dumps(plans, indent=2, default=str) + "\n")
    regenerated = int(summary.prediction_path.str.startswith(str(FIG)).sum())
    (out / "validation.json").write_text(
        json.dumps(
            dict(
                comparisons=400,
                scenes=50,
                self_comparisons=50,
                all_prediction_hashes_match_republish_receipts=True,
                all_prediction_eligibility_counts_match_republish_receipts=True,
                same_restored_cpdino_reference_for_every_model_and_input_within_scene=True,
                raw_image_hashes_match_historical_option=True,
                preexisting_reverse_direction_checks=controls,
                original_benchmark_preserved=True,
                inference_run=True,
                republish=dict(
                    masks_regenerated=regenerated,
                    masks_published_fallback=400 - regenerated,
                    bfs_tree="/home/derekt/bfs_wt/main_v5 (BFS main defadd9e6, #864)",
                    setting="seg_roi_extend_dim_edges=False",
                    engines=json.loads((FIG / "engines.json").read_text())["engines"],
                ),
                study_provenance=json.loads((scored / "study_provenance.json").read_text()),
                outputs={p.name: digest(p) for p in out.glob("*.csv*")},
            ),
            indent=2,
            default=str,
        )
        + "\n"
    )
    log(f"staged tables in {out} ({regenerated} regenerated masks)")


def stage_sections(root, stage, figrepo):
    import numpy as np
    import pandas as pd
    import stage_figure3_orthogonal
    from render_figure2_orthogonal_preview import read_sections
    from score_matched_benchmark import keep_ids, read

    directory = stage / REVIEW
    argv = sys.argv
    sys.argv = ["stage_figure3_orthogonal.py", "--root", str(root), "--output", str(directory)]
    try:
        stage_figure3_orthogonal.main()  # unchanged: writes {high,low}_sections.npz + metadata.json
    finally:
        sys.argv = argv
    # stage_alternative_model_sections.py, Figure 3 half, writing into the stage folder instead of the repository
    meta = json.loads((directory / "metadata.json").read_text())
    table = stage / TABLES / "stack_scores.csv"
    scores = pd.read_csv(table)
    manifest = dict(
        figure=3, score_table=f"data/{TABLES}/stack_scores.csv", score_table_sha256=digest(table), models={}
    )
    for model in ("cpsam_v2", "cpdino", "cpdino-vitb"):
        manifest["models"][model] = {}
        for power, saved in meta["powers"].items():
            info = saved["metadata"]
            data, sources = {}, {}
            for condition in ("raw", "restored"):
                row = scores[
                    (scores["stack"] == info["scene"]) & (scores.model == model) & (scores.input == condition)
                ].iloc[0]
                path = Path(row.prediction_path)
                if digest(path) != row.prediction_sha256:
                    raise ValueError(f"Prediction changed since scoring: {path}")
                views = read_sections(path, info["sections"], info["shape_zyx"])
                labels = read(path)
                eligible = keep_ids(labels)
                for section in views:
                    for plane in section:
                        section[plane] = np.where(np.isin(section[plane], eligible), section[plane], 0)
                del labels
                for index, section in enumerate(views):
                    for plane, array in section.items():
                        data[f"{condition}_pred_{index}_{plane}"] = array
                sources[condition + "_pred"] = dict(
                    path=str(path), sha256=row.prediction_sha256, model=model, input=condition, cellprob=-6
                )
            target = directory / f"{model}_{power}_sections.npz"
            np.savez_compressed(target, **data)
            manifest["models"][model][power] = dict(
                asset=target.name, asset_sha256=digest(target), scene=info["scene"], sources=sources
            )
            log("staged", model, power)
    (directory / "alternative_models.json").write_text(json.dumps(manifest, indent=2) + "\n")
    shutil.copy2(figrepo / "data" / REVIEW / "README.md", directory / "README.md")
    log(f"staged sections in {directory}")


# ---------------------------------------------------------------- 5. renderer checks (read-only)
def renderer_checks(stage, work):
    import bfs_figures.library.data as data
    from bfs_figures.library.visualize import alternative_model_montages as alt
    from bfs_figures.library.visualize import cell_orthogonal as cell
    from bfs_figures.library.visualize import matched_reference as mr

    fake = work / "render_check"
    fake.mkdir()
    (fake / "data").symlink_to(stage)
    for module in (data, cell, alt):
        module.DATA_DIR = fake / "data"
    results = {}
    scores = mr.load_scores(3)
    results["load_scores"] = f"ok ({len(scores)} rows)"
    for power in ("high", "low"):
        views, info = cell.load_views(power)
        mr.verify_image_identity(scores, info, "new_cpdino")
        results[f"cell_orthogonal.load_views+verify_image_identity:{power}"] = "ok"
        for model in MODELS:
            alt.load_model_views(3, model, power)
            results[f"alternative_model_montages.load_model_views:{model}:{power}"] = "ok"
    log("renderer checks passed:", len(results))
    return results


# ---------------------------------------------------------------- 6. reports
def num(v):
    try:
        f = float(v)
        return None if math.isnan(f) else f
    except (TypeError, ValueError):
        return None


def numeric_status(a, b):
    """equal, float_rounding (|delta| <= 1e-12: a mean summed in another order), or changed."""
    if a == b:
        return "equal"
    return "float_rounding" if abs(b - a) <= 1e-12 else "changed"


def table_rows(name, pub_rows, new_rows, keys, values):
    out = []
    pub = {tuple(r[k] for k in keys): r for r in pub_rows}
    new = {tuple(r[k] for k in keys): r for r in new_rows}
    for key in sorted(set(pub) | set(new), key=lambda k: tuple(str(x) for x in k)):
        a, b = pub.get(key), new.get(key)
        for col in values:
            va, vb = (a or {}).get(col), (b or {}).get(col)
            fa, fb = num(va), num(vb)
            if a is None or b is None:
                status = "only_republished" if a is None else "only_published"
            elif fa is not None and fb is not None:
                status = numeric_status(fa, fb)
            else:
                status = "equal" if va == vb else "changed"
            out.append(
                dict(
                    table=name,
                    key="|".join(f"{k}={v}" for k, v in zip(keys, key, strict=True)),
                    column=col,
                    published=va,
                    republished=vb,
                    delta=(fb - fa) if fa is not None and fb is not None else "",
                    status=status,
                )
            )
    return out


def read_rows(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", newline="") as f:
        return list(csv.DictReader(f))


SPECS = {  # table -> (keys, values) for every table the figure pages read (and the two the release ships)
    "stack_scores.csv": (
        ["stack", "model", "input"],
        [
            "n_reference",
            "n_prediction_scored",
            "ap50",
            "mean_best_iou",
            "recall05",
            "prediction_sha256",
            "reference_sha256",
            "raw_sha256",
        ],
    ),
    "figure_3_cell_by_nuclei_expand_ap.csv": (
        ["power", "model", "condition", "iou_threshold"],
        ["ap", "average_precision", "x", "y"],
    ),
    "figure_3_cell_by_nuclei_expand_depth_and_cnr.csv": (["power", "model", "condition", "row", "x"], ["y", "n"]),
    "figure_3_cell_by_nuclei_expand_cnr_depth_facets.csv": (
        ["power", "model", "condition", "depth_band_um", "bin_center"],
        ["accuracy", "n"],
    ),
    "model_summary.csv": (
        ["power", "model", "input", "self_reference"],
        ["ap50", "mean_best_iou", "recall05", "n_reference", "n_prediction_scored"],
    ),
    "ap_per_stack.csv": (["stack", "model", "input", "iou_threshold"], ["tp", "fp", "fn", "ap"]),
}


def section_numbers(meta):
    rows = []
    for power, saved in meta["powers"].items():
        info = saved["metadata"]
        rows.append(dict(key=f"{power}|xy_crop", value=json.dumps(info["xy_crop_y0_y1_x0_x1"])))
        for k, lim in info["image_limits"].items():
            rows.append(dict(key=f"{power}|image_limits|{k}", value=json.dumps(lim)))
        for i, s in enumerate(info["sections"]):
            for f in ("z", "y", "x", "selected_reference_label", "crop_zyx", "centered_labels"):
                rows.append(dict(key=f"{power}|section{i}|{f}", value=json.dumps(s[f], sort_keys=True)))
        for k, src in info["sources"].items():
            if "eligible_labels" in src:
                rows.append(dict(key=f"{power}|eligible_labels_count|{k}", value=str(len(src["eligible_labels"]))))
            rows.append(dict(key=f"{power}|sha256|{k}", value=src["sha256"]))
    return {r["key"]: r["value"] for r in rows}


def legend_numbers(tables_dir):
    """The numbers the legend, the guide's expected outputs and docs/current-manuscript-evidence.json quote."""
    import pandas as pd

    s = pd.read_csv(tables_dir / "stack_scores.csv")
    ap = pd.read_csv(tables_dir / "figure_3_cell_by_nuclei_expand_ap.csv")
    dc = pd.read_csv(tables_dir / "figure_3_cell_by_nuclei_expand_depth_and_cnr.csv")
    out = {}
    for (power, model, inp), g in s.groupby(["power", "model", "input"]):
        for col in ("ap50", "recall05", "mean_best_iou", "n_prediction_scored"):
            out[f"mean_{col}|{power}|{model}|{inp}"] = float(g[col].mean())
    for power, g in s[(s.model == "cpdino") & (s.input == "restored")].groupby("power"):
        out[f"reference_count|{power}"] = int(g.n_reference.sum())
    cond = {"raw": "raw", "restored": "preprocessed"}
    for power in ("high", "low"):
        for inp in ("raw", "restored"):
            for t in (0.75, 0.9):
                row = ap[
                    (ap.power == power)
                    & (ap.model == "cpsam")
                    & (ap.condition == cond[inp])
                    & ap.iou_threshold.round(2).eq(t)
                ]
                out[f"cpsam_ap_at_iou_{t}|{power}|{inp}"] = float(row.ap.iloc[0]) if len(row) else None
    out["smallest_plotted_bin_n"] = int(dc.n.min())
    out["plotted_bins"] = int(len(dc))
    return out


def reports(stage, figrepo, rows, report_csv, summary_md, cross_csv):
    pub_dir = figrepo / "data"
    out = []
    for name, (keys, values) in SPECS.items():
        out += table_rows(name, read_rows(pub_dir / TABLES / name), read_rows(stage / TABLES / name), keys, values)
    pm = section_numbers(json.loads((pub_dir / REVIEW / "metadata.json").read_text()))
    nm = section_numbers(json.loads((stage / REVIEW / "metadata.json").read_text()))
    for k in sorted(set(pm) | set(nm)):
        a, b = pm.get(k), nm.get(k)
        fa, fb = num(a), num(b)
        out.append(
            dict(
                table=f"{REVIEW}/metadata.json",
                key=k,
                column="value",
                published=a,
                republished=b,
                delta=(fb - fa) if fa is not None and fb is not None else "",
                status="equal" if a == b else "changed",
            )
        )
    pa, na = (
        json.loads((pub_dir / REVIEW / "alternative_models.json").read_text()),
        json.loads((stage / REVIEW / "alternative_models.json").read_text()),
    )
    for model in pa["models"]:
        for power in pa["models"][model]:
            for cond, src in pa["models"][model][power]["sources"].items():
                b = na["models"][model][power]["sources"][cond]["sha256"]
                out.append(
                    dict(
                        table=f"{REVIEW}/alternative_models.json",
                        key=f"{model}|{power}|{cond}",
                        column="sha256",
                        published=src["sha256"],
                        republished=b,
                        delta="",
                        status="equal" if b == src["sha256"] else "changed",
                    )
                )
    lp, ln = legend_numbers(pub_dir / TABLES), legend_numbers(stage / TABLES)
    for k in lp:
        fa, fb = num(lp[k]), num(ln[k])
        out.append(
            dict(
                table="legend_and_text_numbers",
                key=k,
                column="value",
                published=lp[k],
                republished=ln[k],
                delta=(fb - fa) if fa is not None and fb is not None else "",
                status=numeric_status(num(lp[k]), num(ln[k])) if num(lp[k]) is not None and num(ln[k]) is not None else ("equal" if lp[k] == ln[k] else "changed"),
            )
        )
    ev = json.loads((figrepo / "docs/current-manuscript-evidence.json").read_text())
    for e in ev["ap50"]["3"]:
        k = f"mean_ap50|{e['power']}|{e['model']}|{e['input']}"
        out.append(
            dict(
                table="docs/current-manuscript-evidence.json",
                key=k,
                column="ap50",
                published=e["ap50"],
                republished=ln[k],
                delta=ln[k] - e["ap50"],
                status=numeric_status(e["ap50"], ln[k]),
            )
        )
    for power, n in ev["reference_counts"]["3"].items():
        k = f"reference_count|{power}"
        out.append(
            dict(
                table="docs/current-manuscript-evidence.json",
                key=k,
                column="reference_counts",
                published=n,
                republished=ln[k],
                delta=ln[k] - n,
                status="equal" if ln[k] == n else "changed",
            )
        )
    with open(report_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["table", "key", "column", "published", "republished", "delta", "status"])
        w.writeheader()
        w.writerows(out)
    from collections import Counter

    counts = Counter((r["table"], r["status"]) for r in out)
    regen = sum(r["source"] == "regenerated" for r in rows)
    lines = [
        "# Figure 3 republish: change summary",
        "",
        f"Masks: {regen} of 400 regenerated (BFS main defadd9e6 / #864, seg_roi_extend_dim_edges=False, TensorRT 11.4 v5 engines in "
        f"{FIG / 'engines.json'}); {400 - regen} published masks used as stand-ins{' (PARTIAL TEST, NOT FOR PUBLICATION)' if regen < 400 else ''}.",
        f"Full row-level comparison: `{report_csv}` ({len(out)} rows).",
        "",
        "| table | equal | float rounding (<=1e-12) | changed | only published | only republished |",
        "|---|---|---|---|---|---|",
    ]
    for t in sorted({r["table"] for r in out}):
        lines.append(
            f"| {t} | {counts[(t, 'equal')]} | {counts[(t, 'float_rounding')]} | {counts[(t, 'changed')]} | {counts[(t, 'only_published')]} | {counts[(t, 'only_republished')]} |"
        )
    lines += [
        "",
        "## Legend-level numbers (means over 25 scenes)",
        "",
        "| number | published | republished | delta |",
        "|---|---|---|---|",
    ]
    for k in lp:
        d = "" if num(lp[k]) is None or num(ln[k]) is None else f"{num(ln[k]) - num(lp[k]):+.6f}"
        lines.append(f"| {k} | {lp[k]} | {ln[k]} | {d} |")
    Path(summary_md).write_text("\n".join(lines) + "\n")
    # provenance cross-check against the previous agents' main run (#857's parent, TensorRT 11.1 v4 engines)
    cross = []
    for r in rows:
        if r["source"] != "regenerated":
            continue
        prev = MAIN_TRT11 / f"{r['model']}_{r['input']}" / r["record"] / "result.json"
        if not prev.exists():
            continue
        p, n = json.loads(prev.read_text()), r["result"]
        same_engines = all(p["engines"][k]["plan_sha256"] == n["engines"][k]["plan_sha256"] for k in ("nuclei", "cell"))
        row = dict(case=r["case"], roi_changed_by_825=r["roi_changed_by_825"], same_engines=same_engines)
        for f in ("cell", "cell_before_harmonization", "nuclei", "nuclei_before_harmonization"):
            row[f"{f}_identical"] = p["files"][f]["voxel_sha256"] == n["files"][f]["voxel_sha256"]
        should_differ = bool(r["roi_changed_by_825"]) or not same_engines
        row["expected"] = (
            "different (ROI grown on main)" if r["roi_changed_by_825"]
            else "different (other engines)" if not same_engines else "identical"
        )
        row["as_expected"] = all(row[f"{f}_identical"] for f in ("cell", "nuclei")) != should_differ
        cross.append(row)
    if cross:
        with open(cross_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(cross[0]))
            w.writeheader()
            w.writerows(cross)
    log(
        f"change report {report_csv}: {len(out)} rows; cross-check vs main_trt11: {len(cross)} cases, "
        f"{sum(c['as_expected'] for c in cross)} as expected"
    )
    return counts, cross


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--figrepo", type=Path, required=True)
    p.add_argument("--partial", action="store_true", help="TEST: use published masks for cases not yet done")
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    head = subprocess.run(
        ["git", "-C", str(a.figrepo), "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    assert head.startswith(FIGREPO_HEAD), f"{a.figrepo} is at {head}, expected PR #8 head {FIGREPO_HEAD}"
    dirty = subprocess.run(
        ["git", "-C", str(a.figrepo), "status", "--porcelain", "--", "scripts", "src", "data"],
        capture_output=True,
        text=True,
    ).stdout
    assert not dirty.strip(), f"{a.figrepo} has local changes:\n{dirty}"
    assert a.figrepo.resolve() == FIGREPO.resolve(), "set FIGREPO to the same checkout as --figrepo"
    suffix = "_partial_test" if a.partial else ""
    work, stage = FIG / f"assembly{suffix}", FIG / f"stage{suffix}"
    for d in (work, stage):  # our own outputs only: the scorer refuses a reused folder with changed sources
        assert d.parent == FIG and d.name.startswith(("assembly", "stage"))
        if d.exists():
            shutil.rmtree(d)
    work.mkdir()
    t0 = time.time()
    rows = gather(a.partial)
    with open(work / "gathered.csv", "w", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=["case", "record", "model", "input", "source", "mask", "sha256", "published_cell_sha256"]
        )
        w.writeheader()
        w.writerows({k: r[k] for k in w.fieldnames} for r in rows)
    build_root(rows, work / "root", a.workers)
    score(rows, work / "root", work / "scored", a.workers, a.partial, a.figrepo)
    stage_tables(work / "root", work / "scored", stage)
    stage_sections(work / "root", stage, a.figrepo)
    checks = renderer_checks(stage, work)
    counts, cross = reports(
        stage,
        a.figrepo,
        rows,
        FIG / f"change_report{suffix}.csv",
        FIG / f"change_summary{suffix}.md",
        FIG / f"republish_vs_main_trt11{suffix}.csv",
    )
    regen = sum(r["source"] == "regenerated" for r in rows)
    (stage / "REPUBLISH.json").write_text(
        json.dumps(
            dict(
                status="COMPLETE" if regen == 400 else f"PARTIAL TEST ({regen}/400 regenerated) - NOT FOR PUBLICATION",
                created=time.strftime("%Y-%m-%d %H:%M:%S %Z"),
                figures_repo=str(a.figrepo),
                figures_repo_head=head,
                copy_into="bfs-paper-figures data/: figure3_reference_options_2026-09-23/matched_cpdino/ and figure3_matched_review/",
                masks_regenerated=regen,
                renderer_checks=checks,
                cross_check_vs_main_trt11=dict(cases=len(cross), as_expected=sum(c["as_expected"] for c in cross)),
                change_report=str(FIG / f"change_report{suffix}.csv"),
                seconds=round(time.time() - t0),
            ),
            indent=2,
        )
        + "\n"
    )
    log(f"done in {time.time() - t0:.0f} s: stage {stage}")


if __name__ == "__main__":
    main()
