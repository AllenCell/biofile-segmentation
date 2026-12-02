import collections
import csv
import hashlib
import json
import os
import pickle

data = pickle.load(open("csvs.pkl", "rb"))
EXC = {"project_root", "seg_gpu_device", "seg_gpu_devices"}


def shab(b):
    return hashlib.sha256(b).hexdigest()


def norm(p):
    return {k: v for k, v in p.items() if k not in EXC}


def lower(p):
    return {k: (v.lower() if k == "seg_roi_enable" else v) for k, v in p.items()}


OUT = "../paper_params"
os.makedirs(OUT, exist_ok=True)
F4 = "/mnt/f/BFS_figure4_ablation_20260923/"
WORKER = {"H2B": F4 + "run_nuclear_benchmark.py", "CAAX": F4 + "publication_caax_worker.py"}


def variant(p):
    roi = p["seg_roi_enable"].lower() == "true"
    st = p.get("seg_flow_enable_percentile_stretch", "true").lower() == "true"
    return {(True, True): "", (False, False): "_noROI_noStretch", (True, False): "_noStretch", (False, True): "_noROI"}[(roi, st)]


groups = collections.defaultdict(list)
for (stk, m, inp), (c, p) in data.items():
    comp = "H2B" if stk.startswith("F2") else "CAAX"
    groups[(comp, m, variant(p))].append((stk, inp, c, p))

KEYS = [
    "seg_model_nuc", "seg_model_cyto", "seg_run_nuclei", "seg_run_cyto", "seg_nuclei_method", "seg_downsample",
    "seg_anisotropy_override", "seg_anisotropy_override_value", "seg_nuclei_cellprob_threshold",
    "seg_nuclei_flow3d_smooth_z", "seg_nuclei_flow3d_smooth_xy", "seg_nuclei_min_size",
    "seg_cell_cellprob_threshold", "seg_cell_flow3d_smooth_z", "seg_cell_flow3d_smooth_xy", "seg_cell_min_size",
    "seg_boundary_mode", "seg_harmonize", "seg_use_tensorrt", "seg_use_bfloat16", "seg_batch_size",
    "seg_roi_enable", "seg_flow_enable_percentile_stretch", "seg_flow_percentile_low", "seg_flow_percentile_high",
    "seg_nuclei_input_source", "seg_cyto_input_source", "seg_tile_grid",
]
index = {}
summary = []
for (comp, m, var), mem in sorted(groups.items()):
    base = lower(norm(mem[0][3]))
    for stk, inp, c, p in mem:
        assert lower(norm(p)) == base, (comp, m, var, stk, inp)
    casing = sorted(set(p["seg_roi_enable"] for _, _, _, p in mem))
    casing_by_rec = sorted(set((x[0], x[3]["seg_roi_enable"]) for x in mem)) if len(casing) > 1 else []
    # Prefer a primary-sweep job (jobs/) over a correction job (repairs/, diagnostics/).
    cand = sorted([x for x in mem if x[1] == "br"], key=lambda x: ("/jobs/" not in x[2], x[0]))
    stk, inp, src, p = cand[0]
    raw = open(src, "rb").read()
    lf = raw.replace(b"\r\n", b"\n")
    recs = sorted(set(x[0] for x in mem))
    stages = sorted(set(x[1] for x in mem))
    name = f"F4_{comp}_{m}{var}"
    fig = "2" if comp == "H2B" else "3"
    mask = (
        "runs/<record>/nuclei.tif"
        if comp == "H2B"
        else "runs/<model>/<record>/a3.09_p-6_normal/cell.tif (the scored mask; nuclei.tif and *_before_harmonization.tif alongside)"
    )
    ws = WORKER[comp]
    casing_note = " and the casing of seg_roi_enable (False/false)" if len(casing) > 1 else ""
    s10_note = (
        " F3-H-S10: all four stages come from the full-field (seg_roi_enable=false) correction jobs"
        " (repairs/F3-H-S10_full_field/R_* and diagnostics/roi_control_F3-H-S10/D_*), scored against the unchanged"
        " original reference."
        if comp == "CAAX" and var == "_noROI"
        else ""
    )
    engines = f"H2B_{m}" if comp == "H2B" else f"{m}_nuclei and {m}_cell"
    run_overrides = {
        "nuclei_input_override": (
            "the stage image <root>/preprocessed/<Raw_Crop|BROffsetCorrected_Crop|BROffsetCorrected_AttenuationCorrected_Crop|"
            "BROffsetCorrected_AttenuationCorrected_Denoised_Crop>/<scene>/<scene>_C1_T0001.tif (F2-H raw/restored read the "
            "byte-identical copies in Training/Raw_Crop_nuclei_train and Training/BROffsetCorrected_AttenuationCorrected_Denoised_Crop_nuclei_train). "
            "Path + sha256 per record: provenance/stage_inputs.json (br, br_atten); each reused result.json input_path/input_sha256 (raw, restored)"
        ),
    }
    if comp == "CAAX":
        run_overrides["cyto_input_override"] = "the same-stage CAAX image <scene>_C0_T0001.tif (same sources)"
    run_overrides["nuclei_cp_model" + ("/cyto_cp_model" if comp == "CAAX" else "")] = (
        "CellposeModel pre-loaded from the CSV weights path and compiled by bfs2.segmentation.trt_compile.compile_model_trt"
        f"(cache_dir=/mnt/f/BFS_final_figures_20260921/engines/{engines}, batch_size=seg_batch_size, use_bfloat16=seg_use_bfloat16): "
        "the FP16 .plan engines built 2026-09-21 and reused unchanged; the worker refused any non-TRT fallback"
    )
    if comp == "CAAX":
        run_overrides["mask_dynamics"] = (
            "publication CachedModel wrapper on both nets: model.eval(compute_masks=False), then model._compute_masks with the "
            "flow_threshold / cellprob_threshold / min_size BFS passed (cell 0.0 / -6 / 2000; guiding nuclei 0.0 / -3 / 200) and "
            "niter = the BFS niter, or 200 when BFS passed 0 (cell 200, nuclei 1000), do_3D=True; recorded per case in result.json "
            "eval_calls. regen_test/tools/regen.py --wrapper cached re-applies it"
        )
    run_overrides["output"] = (
        "output_dir_override=<job>/runs/...; masks re-saved losslessly by caax_parameter_sweep.compressed_mask with the record voxel spacing"
    )
    run_overrides["bfs2_source"] = (
        "/mnt/c/dev/BFS_cell_fragment_harmonization/BFS @ ef0a2c2b37f9 (branch feat/cell-fragment-harmonization, v2.33.0-40-gef0a2c2; "
        "not contained in origin/main or any remote-tracking ref of that clone); interpreter C:/dev/BFS2_2.34.0_3.13/BFS/.venv, native Windows"
    )
    for grid in ["cellpose", "anchored"]:
        body = lf + f"seg_tile_grid,{grid}\nseg_tile_grid_halo,False\n".encode()
        fn = f"{name}_{grid}.csv"
        open(os.path.join(OUT, fn), "wb").write(body)
        key = f"/mnt/d/BFS_tracking_figure/paper_params/fig4/{fn}"
        index[key] = dict(
            figure="fig4",
            source=src,
            source_sha256=shab(lf),
            seg_tile_grid=grid,
            note=(
                f"Figure 4 matched ablation, {'H2B nuclei' if comp == 'H2B' else 'CAAX cells'}, fine-tuned {m}. Used unchanged for all four stages "
                f"(raw, br, br_atten, restored): the {len(mem)} published job CSVs of this configuration ({len(recs)} records x {len(stages)} stages) "
                f"are identical except project_root / seg_gpu_device(s){casing_note}. The stage is NOT selected by this CSV "
                "(seg_nuclei_input_source names the denoised chain in every arm): the worker passes the stage image explicitly (run_overrides). "
                f"raw/restored masks are the reused Fig {fig} matched-benchmark masks under /mnt/f/BFS_final_figures_20260921/jobs/F{fig}_{m}_<raw|restored>_*/; "
                f"br/br_atten masks are under /mnt/f/BFS_figure4_ablation_20260923/jobs/F{fig}_{m}_<br|br_atten>_*/{mask}. "
                "source_sha256 is of the CRLF->LF text, as for the Fig 2/3 entries." + s10_note
            ),
            seg_tile_grid_halo=False,
            run_overrides=run_overrides,
            run_overrides_source=ws,
            run_overrides_source_sha256=shab(open(ws, "rb").read()),
            note_run_overrides=(
                "Every parameter override the worker applied (seg_use_tensorrt, seg_downsample=2, anisotropy 3.09, thresholds, GPU placement, and the "
                "per-record seg_roi_enable / seg_flow_enable_percentile_stretch) is already in the job CSV, which the worker writes after applying them. "
                "run_overrides lists call arguments outside the CSV. Scheduler: run_final_benchmark.py supervise. sha256 of the three workers: "
                "/mnt/f/BFS_figure4_ablation_20260923/provenance/runtime_hashes.json. raw/restored masks were made by the Fig 2/3 benchmark workers "
                "in /mnt/f/BFS_final_figures_20260921 (same BFS source hashes: provenance/source_hashes.json)."
            ),
            applies_to=dict(records=recs, stages=stages, n_job_csvs=len(mem)),
            use=(
                "REPRODUCTION of the published masks' configuration (cellpose grid, as the published run). Figure 4 masks were never regenerated "
                "to check bit-exactness; regen_test covered only Fig 2/3 cpdino restored on 5 stacks."
                if grid == "cellpose"
                else "FOR NEW WORK only (anchored, the new default): not for regenerating the paper figures, whose masks are kept as published."
            ),
        )
    summary.append(
        dict(name=name, n=len(mem), records=recs if len(recs) < 10 else f"{len(recs)} records", source=src,
             sha_lf=shab(lf), sha_bytes=shab(raw), casing=casing, casing_by_rec=casing_by_rec,
             **{k: p.get(k, "<absent>") for k in KEYS})
    )
with open(os.path.join(OUT, "INDEX_fig4.json"), "w", newline="\n") as f:
    json.dump(index, f, indent=1)
    f.write("\n")
json.dump(summary, open("pin_summary.json", "w"), indent=1)
for s in summary:
    print(json.dumps(s))
P = "/mnt/d/BFS_tracking_figure/paper_params/"


def rd(fn):
    with open(fn, encoding="utf-8-sig", newline="") as f:
        return {r["Parameter"]: r["Value"] for r in csv.DictReader(f)}


for comp, fig, m in [("H2B", "2", "cpsam"), ("H2B", "2", "cpdino"), ("CAAX", "3", "cpsam"), ("CAAX", "3", "cpdino")]:
    a = rd(os.path.join(OUT, f"F4_{comp}_{m}_cellpose.csv"))
    for inp in ["raw", "restored"]:
        b = rd(P + f"fig{fig}/F{fig}_{m}_{inp}_cellpose.csv")
        d = {k: (a.get(k), b.get(k)) for k in set(a) | set(b) if a.get(k) != b.get(k)}
        print("vs pinned", f"F{fig}_{m}_{inp}_cellpose.csv", d)
