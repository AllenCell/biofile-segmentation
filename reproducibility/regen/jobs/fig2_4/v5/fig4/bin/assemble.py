"""Figure 4 republish: gather the regenerated masks, re-score all 800 cases, stage the frozen data, report changes.

Inputs (all read only):
  * the published Figure 4 tables at bfs-paper-figures 958e372 (bin/figrepo_958e372/data/, extracted with git archive);
  * F:/BFS_figure4_ablation_20260923/study.json (scene records) and provenance/stage_inputs.json (stage images);
  * F:/BFS_figure{2,3}_reference_options_20260923/analysis/reference/<rid>/metadata.json (raw image of each scene);
  * the regenerated masks:
      - the 404 Fig 4-only predictions: republish/fig4/fig4_<published job>/runs/...  (this figure's job list);
      - the 396 raw/restored predictions and the 100 restored-cpdino references are Figure 2/3 masks: found by the
        published mask's sha256 in republish/fig2/cases.csv (published_sha256 -> fig2/<case_id>/nuclei.tif) and
        republish/fig3/tools/cases.jsonl (published_cell_sha256 -> <out>/cell.tif). A case counts only with its DONE.

Scoring is the published code, imported from bfs-paper-figures 958e372 (score_matched_benchmark: read, keep_ids,
iou_matrix, ap_scores, reference_info; score_figure2_reference_options.compare; audit_figure4_current.aggregate_volume)
and applied exactly as score_figure4_ablation.score_case / export and the Fig 2/3 reference-option scorers did:
one restored-cpdino reference per scene, >= 2,000 native voxels and >= 8 px from the XY edge, one-to-one AP at
IoU 0.50..0.95, per-reference best overlap. Rows keep the published row order, columns and blank-cell pattern, so a
run on the PUBLISHED masks (--masks published) must reproduce the published tables byte for byte.

Modes:
  --masks republish (default)  every prediction and reference must resolve to a finished republished mask
  --masks published            score the published masks (self-test of this script)
  --partial                    score only the cases whose mask resolves; every other row keeps its published values;
                               a scene whose reference is not republished yet is scored against the PUBLISHED one
                               (column reference_source in cases_compare.csv says which); never staged as final
  --stacks F3-H-S00,...        restrict to these scenes (with --partial or --masks published)

Writes (under --out): work/ (reference caches, per-case scores; resumable), tables/ (the six published tables),
cases_compare.csv (per case: published vs republished), change_report.csv (every plotted number and every number in
the legend/guide: published vs republished), resolution.csv (which file each case used).
usage: python assemble.py --out <dir> [--masks republish|published] [--partial] [--stacks ...] [--workers 6]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIGREPO = HERE / "figrepo_958e372"
sys.path[:0] = [str(FIGREPO / "scripts"), str(FIGREPO / "src")]

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from audit_figure4_current import aggregate_volume  # noqa: E402
from score_figure2_reference_options import compare  # noqa: E402
from score_matched_benchmark import digest, keep_ids, local, read, reference_info, write_json  # noqa: E402

F4 = Path("/mnt/f/BFS_figure4_ablation_20260923")
R = Path("/mnt/d/BFS_repro_main_20261027/republish_v5")
PUB = FIGREPO / "data/figure4_ablation_2026-09-23"
KEY = ["figure", "stack", "model", "input"]
THRESHOLDS = [round(0.5 + 0.05 * i, 2) for i in range(10)]


def ref_root(figure):
    return Path(f"/mnt/f/BFS_figure{figure}_reference_options_20260923")


# ---------------------------------------------------------------- resolution of every mask the figure scores
def fig4_case_mask(published_path):
    """A Fig 4-only prediction -> its file in this figure's case folder (same relative layout as published)."""
    p = Path(published_path)
    parts = p.parts
    i = parts.index("runs")
    job = parts[i - 1]
    case = R / "fig4" / f"fig4_{job}"
    return case / Path(*parts[i:]), case


def shared_index():
    """published mask sha256 -> (republished mask, case folder) from the Figure 2 and Figure 3 job lists."""
    index = {}
    f2 = R / "fig2/cases.csv"
    if f2.exists():
        for _, row in pd.read_csv(f2).iterrows():
            case = R / "fig2" / row.case_id
            index.setdefault(row.published_sha256, (case / "nuclei.tif", case, f"fig2:{row.case_id}"))
    f3 = R / "fig3/tools/cases.jsonl"
    if f3.exists():
        for line in f3.read_text().splitlines():
            if line.strip():
                c = json.loads(line)
                case = Path(c["out"])
                index.setdefault(c["published_cell_sha256"], (case / "cell.tif", case, f"fig3:{c['case']}"))
    return index


def resolve(path, sha, index, mode):
    """-> (mask path or None, source label). A republished mask counts only when its case wrote DONE (Fig 4 lines:
    or, for a partial run, when the record's own result.json is complete)."""
    if mode == "published":
        return str(path), "published"
    if str(path).startswith(str(F4)):
        mask, case = fig4_case_mask(path)
        if (case / "DONE").exists() and mask.exists():
            return str(mask), f"fig4:{case.name}"
        result = mask.parent / "result.json"
        if mask.exists() and result.exists() and json.loads(result.read_text()).get("state") == "complete":
            return str(mask), f"fig4:{case.name}(record complete, line not DONE)"
        return None, f"fig4:{case.name}"
    if sha in index:
        mask, case, label = index[sha]
        if (case / "DONE").exists() and mask.exists():
            return str(mask), label
        return None, label
    return None, "not in any republish job list"


# ---------------------------------------------------------------- scoring (score_case of score_figure4_ablation)
def reference_cache(work, record, ref_path, figure):
    meta = json.loads((ref_root(figure) / "analysis/reference" / record["id"] / "metadata.json").read_text())
    rec = json.loads(json.dumps(record))
    rec["layers"]["reference"] = dict(path=str(ref_path))
    rec["layers"]["raw_image"] = dict(path=meta["raw_path"])
    ref = read(ref_path)
    assert list(ref.shape) == record["shape_zyx"], (record["id"], ref.shape)
    _, m = reference_info(work, rec, ref)
    assert m["raw_sha256"] == meta["raw_sha256"], (record["id"], "raw image changed")
    # score_case reads the cached objects.csv back; on a first call reference_info returns the in-memory frame,
    # whose floats differ from the CSV's by an ulp (relative_volume_pct then differs by up to 3 ulp)
    frame = pd.read_csv(work / "analysis/reference" / record["id"] / "objects.csv")
    return ref, frame, m


def score_scene(work, record, cases, ref_path, compare_published):
    """All cases of one scene against one reference. cases: [dict(model,input,pred_path,self,pub_path)]."""
    out = []
    ref, info, meta = reference_cache(work, record, ref_path, record["figure"])
    reference = info[info.retained].copy()
    rids = reference.gt_label.to_numpy(dtype=int)
    np.testing.assert_array_equal(rids, keep_ids(ref))
    voxel = float(np.prod(record["spacing_zyx_um"]))
    for c in cases:
        target = work / "cases" / record["id"] / c["model"] / c["input"]
        done = target / "complete.json"
        st = Path(c["pred_path"]).stat()
        signature = dict(prediction=c["pred_path"], prediction_size_mtime=[st.st_size, st.st_mtime_ns],
                         reference=str(ref_path), reference_sha256=meta["reference_sha256"], self=c["self"])
        if done.exists():
            saved = json.loads(done.read_text())
            if saved["signature"] == signature:
                out.append(dict(saved["summary"], case_dir=str(target)))
                continue
        if c["self"]:
            assert Path(c["pred_path"]).resolve() == Path(ref_path).resolve()
            pred, pids = ref, rids
        else:
            pred = read(c["pred_path"])
            assert pred.shape == ref.shape, (record["id"], c, pred.shape, ref.shape)
            pids = keep_ids(pred)
        aps, best, bestid = compare(ref, pred, rids, pids, self_reference=c["self"])
        frame = reference.copy()
        frame["best_iou"], frame["best_prediction_id"] = best, bestid
        frame["detected_at_05"] = best >= 0.5
        volume = np.bincount(pred.ravel()) * voxel
        frame["best_prediction_volume_um3"] = volume[bestid]
        frame.loc[best == 0, "best_prediction_volume_um3"] = np.nan
        frame["relative_volume_pct"] = 100 * frame.best_prediction_volume_um3 / frame.volume_um3
        if c.get("exact_reference_volume"):
            # self-test only: the published Fig 2 endpoint rows divided by the in-memory (exactly parsed) volumes
            exact = pd.read_csv(work / "analysis/reference" / record["id"] / "objects.csv",
                                float_precision="round_trip").set_index("gt_label").volume_um3
            frame["relative_volume_pct"] = 100 * frame.best_prediction_volume_um3 / exact.loc[frame.gt_label].values
        same = None
        if compare_published and c["pub_path"] and not c["self"]:
            pub = read(c["pub_path"])
            same = bool(pub.shape == pred.shape and np.array_equal(pub, pred))
            del pub
        summary = dict(
            figure=record["figure"],
            stack=record["id"],
            power=record["power"],
            model=c["model"],
            input=c["input"],
            self_reference=bool(c["self"]),
            n_reference=len(rids),
            n_prediction_scored=len(pids),
            ap50=aps[0]["ap"],
            mean_best_iou=float(best.mean()),
            recall05=float((best >= 0.5).mean()),
            reference_path=str(ref_path),
            reference_sha256=meta["reference_sha256"],
            prediction_path=str(c["pred_path"]),
            prediction_sha256=meta["reference_sha256"] if c["self"] else digest(c["pred_path"]),
            raw_sha256=meta["raw_sha256"],
            empty_prediction=not bool(len(pids)),
            n_labels_total=int(np.count_nonzero(volume[1:])),
            voxel_identical_to_published=same,
            case_dir=str(target),
        )
        target.mkdir(parents=True, exist_ok=True)
        frame.to_csv(target / "objects.csv.gz", index=False, compression="gzip")
        pd.DataFrame(aps).to_csv(target / "ap.csv", index=False)
        write_json(done, dict(signature=signature, summary=summary, finished=time.time()))
        out.append(summary)
        del pred
    return out


# ---------------------------------------------------------------- tables in the published row order and shape
def round_trip(frame, times):
    import io

    for _ in range(times):
        frame = pd.read_csv(io.StringIO(frame.to_csv(index=False)), low_memory=False)
    return frame


def endpoint(row):
    """Raw/restored rows copied from the Fig 2/3 reference-option tables (not the 8 registered S10 rows)."""
    return row["input"] in ("raw", "restored") and row["stack"] != "F3-H-S10"


def build_tables(pub_scores, pub_ap, pub_obj, results, work, rt_scores=0, rt_objects=0):
    """Published rows with every scored case replaced; same columns, order and blank-cell pattern.
    rt_*: CSV round trips applied to the endpoint rows (self-test only: the published endpoint rows passed through
    pandas' CSV parser before staging, which is not round-trip exact)"""
    scores = pub_scores.copy()
    ap_parts, obj_parts = [], []
    idx = {tuple(r[k] for k in KEY): r for r in results}
    obj_cols, ap_cols = list(pub_obj.columns), list(pub_ap.columns)
    pub_ap_groups = {k: g for k, g in pub_ap.groupby(KEY, sort=False)}
    pub_obj_groups = {k: g for k, g in pub_obj.groupby(KEY, sort=False)}
    for i, row in pub_scores.iterrows():
        k = tuple(row[c] for c in KEY)
        r = idx.get(k)
        if r is None:
            ap_parts.append(pub_ap_groups[k])
            obj_parts.append(pub_obj_groups[k])
            continue
        if rt_scores and endpoint(row):
            r = dict(r, **round_trip(pd.DataFrame([r])[["ap50", "mean_best_iou", "recall05"]], rt_scores).iloc[0])
        for col in [
            "self_reference",
            "n_reference",
            "n_prediction_scored",
            "ap50",
            "mean_best_iou",
            "recall05",
            "reference_path",
            "reference_sha256",
            "prediction_path",
            "prediction_sha256",
        ]:
            scores.at[i, col] = r[col]
        if pd.notna(row.raw_sha256):
            scores.at[i, "raw_sha256"] = r["raw_sha256"]
        if pd.notna(row.empty_prediction):
            scores.at[i, "empty_prediction"] = r["empty_prediction"]
        identity = {c: row[c] for c in ["figure", "stack", "power", "model", "input", "variant", "reference_option"]}
        identity["self_reference"] = r["self_reference"]
        target = Path(r["case_dir"])
        ap = pd.read_csv(target / "ap.csv")
        for c, v in identity.items():
            ap[c] = v
        ap_parts.append(ap[ap_cols])
        obj = pd.read_csv(target / "objects.csv.gz")
        for c, v in identity.items():
            obj[c] = v
        if rt_objects and endpoint(row):
            obj = round_trip(obj[obj_cols], rt_objects)
        obj_parts.append(obj[obj_cols])
    ap = pd.concat(ap_parts, ignore_index=True)
    # the published object table is NOT in stack_scores order (Fig 3 endpoint objects came from the audit table):
    # emit cases in the order they first appear in it
    keys = [tuple(r) for r in pub_scores[KEY].itertuples(index=False)]
    order = {k: i for i, k in enumerate(pub_obj[KEY].drop_duplicates().itertuples(index=False, name=None))}
    obj = pd.concat([obj_parts[i] for i in sorted(range(len(keys)), key=lambda i: order[keys[i]])],
                    ignore_index=True)
    return scores, ap, obj


def write_tables(out, scores, ap, obj):
    out.mkdir(parents=True, exist_ok=True)
    scores.to_csv(out / "stack_scores.csv", index=False)
    ap.to_csv(out / "ap_per_stack.csv", index=False)
    obj.to_csv(out / "reference_object_scores.csv.gz", index=False, compression="gzip")
    coverage = scores.groupby(["figure", "power", "model", "input"]).size().rename("scenes").reset_index()
    coverage.to_csv(out / "coverage.csv", index=False)
    scores.groupby(["figure", "power", "model", "input"])[["ap50", "mean_best_iou", "recall05"]].agg(
        ["mean", "std", "count"]
    ).to_csv(out / "model_summary.csv")
    depth = []
    for figure, group in obj.groupby("figure"):
        d = aggregate_volume(group)
        d["figure"] = figure
        depth.append(d)
    pd.concat(depth).to_csv(out / "miss_volume_by_depth.csv", index=False)


# ---------------------------------------------------------------- change report
def curve(ap):
    g = ap.groupby(["figure", "power", "model", "input", "iou_threshold"]).ap
    return pd.DataFrame({"mean": g.mean(), "sem": g.sem()}).reset_index()


def change_report(pub_dir, new_dir, pub_scores, new_scores):
    rows = []

    def add(quantity, panel, keys, pub, new, plotted_pub=None, plotted_new=None, note=""):
        rows.append(
            dict(
                quantity=quantity,
                panel=panel,
                **keys,
                published=pub,
                republished=new,
                delta=(new - pub)
                if isinstance(pub, (int, float, np.number)) and isinstance(new, (int, float, np.number))
                else None,
                plotted_published=plotted_pub,
                plotted_republished=plotted_new,
                note=note,
            )
        )

    pa, na = curve(pd.read_csv(pub_dir / "ap_per_stack.csv")), curve(pd.read_csv(new_dir / "ap_per_stack.csv"))
    m = pa.merge(na, on=["figure", "power", "model", "input", "iou_threshold"], suffixes=("_p", "_n"))
    panel = {(2, "high"): "4A", (2, "low"): "4B", (3, "high"): "4C", (3, "low"): "4D"}
    for _, r in m.iterrows():
        keys = dict(figure=r.figure, power=r.power, model=r.model, input=r.input, x=r.iou_threshold)
        add("AP scene mean", panel[(r.figure, r.power)], keys, r.mean_p, r.mean_n, True, True)
        add("AP SEM (shading)", panel[(r.figure, r.power)], keys, r.sem_p, r.sem_n, True, True)
    pd_, nd = pd.read_csv(pub_dir / "miss_volume_by_depth.csv"), pd.read_csv(new_dir / "miss_volume_by_depth.csv")
    k = ["figure", "power", "model", "input", "z_bin_um"]
    d = pd_.merge(nd, on=k, how="outer", suffixes=("_p", "_n"))
    for _, r in d.iterrows():
        keys = dict(figure=r.figure, power=r.power, model=r.model, input=r.input, x=r.z_bin_um)
        add(
            "E: reference missed %",
            "4E",
            keys,
            r.reference_missed_pct_p,
            r.reference_missed_pct_n,
            bool(r.n_reference_p >= 30) if pd.notna(r.n_reference_p) else False,
            bool(r.n_reference_n >= 30) if pd.notna(r.n_reference_n) else False,
            "plotted when n_reference >= 30",
        )
        add("E: n_reference in bin", "4E", keys, r.n_reference_p, r.n_reference_n)
        add(
            "F: mean predicted/reference volume %",
            "4F",
            keys,
            r.volume_ratio_mean_pct_p,
            r.volume_ratio_mean_pct_n,
            bool(r.n_detected_p >= 30) if pd.notna(r.n_detected_p) else False,
            bool(r.n_detected_n >= 30) if pd.notna(r.n_detected_n) else False,
            "plotted when n_detected >= 30",
        )
        add("F: n_detected in bin", "4F", keys, r.n_detected_p, r.n_detected_n)
    g = ["figure", "power", "model", "input"]
    ms = pub_scores.groupby(g).ap50.mean().rename("p").to_frame().join(new_scores.groupby(g).ap50.mean().rename("n"))
    for key, r in ms.iterrows():
        add("AP@0.5 mean over 25 scenes (guide table)", "guide", dict(zip(g, key)) | dict(x=None), r.p, r.n)
    for power_fig, cohort in pub_scores.groupby(["figure", "power"]):
        first_p = cohort.drop_duplicates("stack").n_reference.sum()
        cn = new_scores[(new_scores.figure == power_fig[0]) & (new_scores.power == power_fig[1])]
        first_n = cn.drop_duplicates("stack").n_reference.sum()
        add("retained references (guide)", "guide", dict(figure=power_fig[0], power=power_fig[1]), first_p, first_n)
    fp = pd_[(pd_.n_detected >= 30)].volume_ratio_mean_pct.max()
    fn = nd[(nd.n_detected >= 30)].volume_ratio_mean_pct.max()
    add("Panel F maximum plotted value (guide)", "4F", {}, fp, fn)
    s10 = lambda s: s[(s["stack"] == "F3-H-S10")].set_index(["model", "input"]).ap50  # noqa: E731
    for (model, inp), v in s10(pub_scores).items():
        add(
            "F3-H-S10 full-field AP50 (guide)",
            "guide",
            dict(figure=3, stack="F3-H-S10", model=model, input=inp),
            v,
            s10(new_scores).get((model, inp)),
        )
    drawn = {"F2-H-S24": "4G/H companion A, S6 A", "F2-L-S21": "4G, companion B, S6 B",
             "F3-H-S00": "4G/H companion C, S6 C", "F3-L-S00": "4H, companion D, S6 D"}
    for rid, where in drawn.items():
        for stage in ("raw", "br", "br_atten", "restored"):
            sel = lambda t: t[(t["stack"] == rid) & (t.model == "cpsam") & (t.input == stage)].iloc[0]  # noqa: E731
            p_, n_ = sel(pub_scores), sel(new_scores)
            keys = dict(stack=rid, model="cpsam", input=stage)
            for col, label in (("ap50", "AP50"), ("n_prediction_scored", "eligible CPSAM labels drawn"),
                               ("n_reference", "eligible reference labels drawn")):
                add(f"drawn example {label} (overlay metadata / guide example table)", where, keys, p_[col], n_[col])
            add("drawn example CPSAM mask changed", where, keys, 0, int(p_.prediction_sha256 != n_.prediction_sha256),
                note="1 = a different (republished) mask file is drawn")
    add("2D inter-annotator AP@0.5 reference line", "4A-D", {}, 0.743, 0.743, True, True, "constant, not a BFS result")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--masks", choices=["republish", "published"], default="republish")
    ap.add_argument("--partial", action="store_true")
    ap.add_argument("--stacks", default="")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--no-voxel-compare", action="store_true")
    ap.add_argument("--rt-scores", type=int, default=0, help="self-test only (see build_tables)")
    ap.add_argument("--rt-objects", type=int, default=0, help="self-test only (see build_tables)")
    a = ap.parse_args()
    out = a.out
    work = out / "work"
    work.mkdir(parents=True, exist_ok=True)
    study = json.loads((F4 / "study.json").read_text())
    records = {r["id"]: dict(r, figure=f) for f in (2, 3) for r in study[f"figure{f}"]["records"]}
    pub_scores = pd.read_csv(PUB / "stack_scores.csv", low_memory=False, float_precision="round_trip")
    pub_ap = pd.read_csv(PUB / "ap_per_stack.csv", float_precision="round_trip")
    pub_obj = pd.read_csv(PUB / "reference_object_scores.csv.gz", low_memory=False, float_precision="round_trip")
    assert len(pub_scores) == 800
    stacks = set(filter(None, a.stacks.split(","))) or set(pub_scores["stack"])
    if stacks != set(pub_scores["stack"]):
        assert a.partial or a.masks == "published", "--stacks needs --partial (or --masks published)"
    index = shared_index() if a.masks == "republish" else {}

    # Resolve every scored mask; group cases by scene (one reference per scene).
    resolution = []
    for _, row in pub_scores.iterrows():
        if row["stack"] not in stacks:
            continue
        ref, ref_src = resolve(row.reference_path, row.reference_sha256, index, a.masks)
        is_self = bool(row.self_reference)
        pred, pred_src = (ref, ref_src) if is_self else resolve(row.prediction_path, row.prediction_sha256, index,
                                                                a.masks)
        resolution.append(dict(**{k: row[k] for k in KEY}, prediction=pred, prediction_source=pred_src,
                               reference=ref, reference_source=ref_src, self_reference=is_self,
                               published_prediction=row.prediction_path, published_reference=row.reference_path,
                               _row=row))
    missing = [r for r in resolution if r["prediction"] is None or r["reference"] is None]
    if a.partial:
        # A scene keeps ONE reference: the republished one only when every case of the scene is republished;
        # otherwise its finished predictions are scored against the PUBLISHED reference and the rest keep their
        # published rows.
        complete = {}
        for r in resolution:
            complete[r["stack"]] = complete.get(r["stack"], True) and r["prediction"] is not None and r[
                "reference"] is not None
        for r in resolution:
            if not complete[r["stack"]]:
                r.update(reference=str(r["_row"].reference_path),
                         reference_source="published (scene not fully republished)")
                if r["self_reference"]:
                    r.update(prediction=None)  # unchanged published self-comparison
    plan = {}
    for r in resolution:
        row = r["_row"]
        if r["prediction"] is None or r["reference"] is None:
            continue
        plan.setdefault((row["stack"], r["reference"]), []).append(
            dict(model=row.model, input=row.input, pred_path=r["prediction"], self=r["self_reference"],
                 exact_reference_volume=bool(a.rt_objects and row.figure == 2 and endpoint(row)),
                 pub_path=None if a.no_voxel_compare or a.masks == "published" else row.prediction_path))
    for r in resolution:
        r.pop("_row")
    for r in missing:
        r.pop("_row", None)
    pd.DataFrame(resolution).to_csv(out / "resolution.csv", index=False)
    if missing and not a.partial:
        pd.DataFrame(missing).to_csv(out / "missing.csv", index=False)
        sys.exit(
            f"{len(missing)} of {len(resolution)} cases have no finished republished mask "
            f"(see {out / 'missing.csv'}); rerun when the scheduler is done, or use --partial"
        )
    print(f"scoring {sum(len(v) for v in plan.values())} cases in {len(plan)} scene/reference groups", flush=True)

    results = []
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futures = {}
        for (rid, ref), cases in sorted(plan.items(), key=lambda kv: -np.prod(records[kv[0][0]]["shape_zyx"])):
            # one reference cache per (scene, reference file): a published-reference fallback gets its own folder
            scene_work = work if ref.startswith(str(R)) or a.masks == "published" else work / "published_reference"
            futures[pool.submit(score_scene, scene_work, records[rid], cases, ref, not a.no_voxel_compare)] = rid
        for f in as_completed(futures):
            res = f.result()
            results.extend(res)
            print(json.dumps({"stack": futures[f], "cases": len(res)}), flush=True)

    tables = out / "tables"
    scores, ap_t, obj = build_tables(pub_scores, pub_ap, pub_obj, results, work, a.rt_scores, a.rt_objects)
    if a.masks == "republish" and not a.partial:
        assert len(results) == 800, len(results)
    write_tables(tables, scores, ap_t, obj)

    res = pd.DataFrame(results)
    cmp = pub_scores[
        KEY
        + [
            "n_reference",
            "n_prediction_scored",
            "ap50",
            "mean_best_iou",
            "recall05",
            "prediction_sha256",
            "reference_sha256",
        ]
    ].merge(
        res[
            KEY
            + [
                "n_reference",
                "n_prediction_scored",
                "ap50",
                "mean_best_iou",
                "recall05",
                "prediction_sha256",
                "reference_sha256",
                "n_labels_total",
                "voxel_identical_to_published",
            ]
        ],
        on=KEY,
        how="inner",
        suffixes=("_published", "_republished"),
    )
    cmp = cmp.merge(pd.DataFrame(resolution)[KEY + ["prediction_source", "reference_source"]], on=KEY, how="left")
    cmp.to_csv(out / "cases_compare.csv", index=False)
    report = change_report(PUB, tables, pub_scores, scores)
    report.to_csv(out / "change_report.csv", index=False)
    status = dict(
        mode=a.masks,
        partial=a.partial,
        cases_scored=len(results),
        cases_missing=len(missing),
        stacks=len({r["stack"] for r in results}),
        finished=time.time(),
        tables={p.name: digest(p) for p in sorted(tables.iterdir())},
    )
    write_json(out / "assembly_status.json", status)
    print(json.dumps(status, indent=1), flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    main()
