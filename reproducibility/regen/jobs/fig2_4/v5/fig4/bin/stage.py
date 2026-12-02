"""Stage the republished Figure 4 data shaped like bfs-paper-figures data/<dataset>/ (never into a figures repo).

  <stage>/figure4_ablation_2026-09-23/  the six tables from assemble.py + mask_manifest.csv, inference_receipts.json,
                                        crop_corrections.json, completion.json, validation.json, provenance/
                                        (published provenance unchanged + republish.json), README.md,
                                        superseded_stack_scores.csv (the PUBLISHED file: its masks were superseded
                                        before publication and are not regenerated)
  <stage>/figure4_overlays/             the four .npz + metadata.json, built by the published
                                        scripts/stage_figure4_overlays.py (958e372) against the staged stack_scores.csv

Then runs the figure code's own input checks on the staged folder: matched_ablation.check_coverage and, for all four
overlay scenes, ablation_overlays.load_example (score-table hash, reference/prediction hashes, label counts, asset
hashes), with DATA_DIR pointed at <stage>.
usage: python stage.py --assembly <assemble.py --out dir> --stage <new folder> [--allow-partial]
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIGREPO = HERE / "figrepo_958e372"
sys.path[:0] = [str(FIGREPO / "scripts"), str(FIGREPO / "src")]

import pandas as pd  # noqa: E402
from score_matched_benchmark import digest, local, write_json  # noqa: E402

F4 = Path("/mnt/f/BFS_figure4_ablation_20260923")
R = Path("/mnt/d/BFS_repro_main_20261027/republish_v5")
PUB = FIGREPO / "data/figure4_ablation_2026-09-23"
DATASET = "figure4_ablation_2026-09-23"
# Empty predictions that were diagnosed and are scored as AP 0. Filled in only after PyTorch FP32 confirms the
# empty result (see republish_v5/fig2_pytorch/<case>/result.json).
DIAGNOSED_EMPTY = {
    (2, "F2-L-S01", "cpsam", "raw"): (
        "Fine-tuned CPSAM finds no nuclei in this low-irradiance raw stack: PyTorch FP32 "
        "(republish_v5/fig2_pytorch/F2-L-S01_cpsam_raw, 2026-10-29) and the BFS #864 TensorRT engine both return 0 "
        "objects from the published network input. The published mask's 24 objects came from the TensorRT 10 FP16 "
        "overflow. Scored as AP 0."
    ),
}


def stage_tables(assembly, out, allow_partial):
    status = json.loads((assembly / "assembly_status.json").read_text())
    assert status["mode"] == "republish", status
    assert allow_partial or (not status["partial"] and status["cases_scored"] == 800), status
    out.mkdir(parents=True, exist_ok=False)
    for p in sorted((assembly / "tables").iterdir()):
        shutil.copy2(p, out / p.name)
    scores = pd.read_csv(out / "stack_scores.csv", low_memory=False)
    from bfs_figures.library.visualize.matched_ablation import check_coverage

    # The pinned 958e372 check refuses every empty prediction. An empty mask is allowed only when it is listed
    # in DIAGNOSED_EMPTY (the same registry the figures repo's check_coverage reads from #8 on): every empty row
    # must be listed and every listed row must be empty.
    assert check_coverage(scores, allow_incomplete=True), "Figure 4 requires all 800 cases and 25 scenes per comparison"
    empty = {(int(r.figure), r.stack, r.model, r.input) for r in scores[scores.n_prediction_scored.eq(0)].itertuples()}
    assert empty == set(DIAGNOSED_EMPTY), f"Empty masks require diagnosis: empty {sorted(empty)}, diagnosed {sorted(DIAGNOSED_EMPTY)}"
    assert scores[scores.n_prediction_scored.eq(0)].ap50.eq(0).all()
    assert scores.groupby("stack").reference_sha256.nunique().eq(1).all()
    assert scores.groupby("stack").n_reference.nunique().eq(1).all()
    assert scores.ap50.between(0, 1).all()
    # mask_manifest.csv exactly as stage_figure4_ablation.py writes it
    inventory = [
        dict(
            role=role,
            stack=row["stack"],
            model=row.model,
            input=row.input,
            path=row[role + "_path"],
            sha256=row[role + "_sha256"],
        )
        for role in ("prediction", "reference")
        for _, row in scores.iterrows()
    ]
    pd.DataFrame(inventory).to_csv(out / "mask_manifest.csv", index=False)
    # inference receipts of the 400 primary (non-diagnostic) Fig 4 cases, now the republish runs
    receipts = []
    study = json.loads((F4 / "study.json").read_text())
    for job in study["jobs"]:
        if job.get("diagnostic"):
            continue
        case = R / "fig4" / f"fig4_{job['id']}"
        for rid in job["records"]:
            if job["id"].startswith("F3_") and rid == "F3-H-S10":
                continue  # superseded before publication; replaced by the registered full-field correction
            p = case / "runs" / (rid if job["kind"] == "nuclei" else f"{job['model']}/{rid}/a3.09_p-6_normal")
            p = p / "result.json"
            if not p.exists():
                assert allow_partial, p
                continue
            d = json.loads(p.read_text())
            assert d["state"] == "complete"
            receipts.append(
                dict(
                    stack=rid,
                    model=job["model"],
                    input=job["condition"],
                    receipt=str(p),
                    sha256=digest(p),
                    seconds=d["seconds"],
                )
            )
    write_json(out / "inference_receipts.json", receipts)
    shutil.copy2(PUB / "superseded_stack_scores.csv", out / "superseded_stack_scores.csv")
    published_corr = json.loads((PUB / "crop_corrections.json").read_text())
    s10 = scores[scores["stack"] == "F3-H-S10"]
    write_json(
        out / "crop_corrections.json",
        dict(
            published=published_corr,
            republished=dict(
                note="Same registered F3-H-S10 full-field correction (seg_roi_enable false), re-run on "
                "BFS main defadd9e6 (#857 + #864); superseded ROI masks were not regenerated.",
                cases=[
                    dict(
                        model=r.model,
                        input=r.input,
                        ap50=r.ap50,
                        recall05=r.recall05,
                        prediction_path=r.prediction_path,
                        prediction_sha256=r.prediction_sha256,
                    )
                    for _, r in s10.iterrows()
                ],
            ),
        ),
    )
    pdir = out / "provenance"
    shutil.copytree(PUB / "provenance", pdir)
    engines = {}
    for case in sorted((R / "fig4").glob("fig4_*/republish_receipt.json")):
        rec = json.loads(case.read_text())
        for e in rec.get("engines", []):
            engines[e["plan"]] = dict(sha256=e["plan_sha256"], weights=e["weights"], weights_sha256=e["weights_sha256"])
        head = rec["tree_head"]
        versions = dict(rec["versions"])
    # The receipts read the stale "tensorrt" meta-package (11.1.0.106) left in the env; the library every run loaded
    # is tensorrt-cu13 11.4.0.106 (tensorrt.__version__ in /home/derekt/envs/bfs2-t114).
    assert versions.get("tensorrt") == "11.1.0.106", versions.get("tensorrt")
    versions["tensorrt"] = "11.4.0.106"
    versions["tensorrt_note"] = (
        "loaded library tensorrt-cu13 11.4.0.106 (tensorrt.__version__); the run receipts report the stale "
        "'tensorrt' meta-package distribution, 11.1.0.106"
    )
    write_json(
        pdir / "republish.json",
        dict(
            what="Figure 4 masks regenerated on BFS main defadd9e6 (#857 + #864) with seg_roi_extend_dim_edges=False",
            tree_head=head,
            versions=versions,
            settings_added_to_published_project=dict(
                seg_tile_grid="cellpose", seg_tile_grid_halo="False", seg_roi_extend_dim_edges="False"
            ),
            engines=engines,
            fig2_fig3_masks="raw/restored predictions and the restored cpdino references come from the Figure 2/3 "
            "republish (republish_v5/fig2, republish_v5/fig3), matched by the published mask sha256",
            assembly_status=status,
        ),
    )
    write_json(
        out / "completion.json",
        dict(
            primary_cases=len(scores),
            corrected_cases=8,
            primary_inference_cases=len(receipts),
            additional_repair_inference_cases=8,
            reused_endpoint_cases=396,
            reference_masks="republished by the Figure 2/3 lists",
            source_tables={p.name: digest(p) for p in sorted((assembly / "tables").iterdir())},
            checkpoint_hashes=json.loads((PUB / "provenance/checkpoint_hashes.json").read_text()),
        ),
    )
    empty = scores[scores.n_prediction_scored == 0]
    write_json(
        out / "validation.json",
        dict(
            cases=len(scores),
            comparisons=32,
            scenes_each=25,
            unresolved_empty_predictions=len(empty),
            corrected_cases=8,
            staged=time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        ),
    )
    readme = (PUB / "README.md").read_text()
    (out / "README.md").write_text(
        "> REPUBLISHED 2026-10-29/30: every mask regenerated on BFS main defadd9e6 (seg_roi_extend_dim_edges=False),\n"
        "> TensorRT 11.4 engines that match PyTorch fp32 (#864); see provenance/republish.json.\n"
        "> F2-L-S01 cpsam raw is an empty prediction scored AP 0 (0 objects in PyTorch fp32 and TensorRT 11.4; listed in DIAGNOSED_EMPTY_PREDICTIONS).\n"
        "> superseded_stack_scores.csv is unchanged: the initial pre-correction scores, not regenerated.\n\n"
        + readme
    )
    return scores


def stage_overlays(stage_root, out):
    """Run the published stage_figure4_overlays.py with its repo root pointed at a shadow of <stage>."""
    shadow = stage_root.parent / (stage_root.name + "_shadow_root")
    if shadow.exists():
        shutil.rmtree(shadow)
    (shadow / "data/figure2_matched").mkdir(parents=True)
    (shadow / "data/figure3_matched_review").mkdir(parents=True)
    (shadow / "data" / DATASET).symlink_to(stage_root / DATASET, target_is_directory=True)
    for d in ("figure2_matched", "figure3_matched_review"):
        shutil.copy2(FIGREPO / "data" / d / "metadata.json", shadow / "data" / d / "metadata.json")
    import stage_figure4_overlays as s

    s.ROOT = shadow
    argv = sys.argv
    sys.argv = ["stage_figure4_overlays.py", "--root", str(F4), "--output", str(out)]
    try:
        s.main()
    finally:
        sys.argv = argv
    shutil.copy2(FIGREPO / "data/figure4_overlays/README.md", out / "README.md")
    shutil.rmtree(shadow)


def check_like_the_figures(stage_root):
    import bfs_figures.library.data as data
    import bfs_figures.library.visualize.ablation_overlays as ov
    from bfs_figures.library.visualize.matched_ablation import check_coverage

    data.DATA_DIR = stage_root
    ov.DATA_DIR = stage_root
    scores = pd.read_csv(stage_root / DATASET / "stack_scores.csv", low_memory=False)
    # same rule as stage_tables: complete coverage, and empty masks only where DIAGNOSED_EMPTY lists them
    assert check_coverage(scores, allow_incomplete=True), "Figure 4 requires all 800 cases and 25 scenes per comparison"
    empty = {(int(r.figure), r.stack, r.model, r.input) for r in scores[scores.n_prediction_scored.eq(0)].itertuples()}
    assert empty == set(DIAGNOSED_EMPTY), f"Empty masks require diagnosis: empty {sorted(empty)}, diagnosed {sorted(DIAGNOSED_EMPTY)}"
    for figure, power in ((2, "high"), (2, "low"), (3, "high"), (3, "low")):
        views, info = ov.load_example(figure, power, scores)
        print("load_example OK", figure, power, info["scene"], flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--assembly", type=Path, required=True)
    ap.add_argument("--stage", type=Path, required=True)
    ap.add_argument("--allow-partial", action="store_true", help="test only: stage a partial assembly")
    a = ap.parse_args()
    assert not a.stage.exists() or not any(a.stage.iterdir()), f"{a.stage} must be a new, empty folder"
    a.stage.mkdir(parents=True, exist_ok=True)
    stage_tables(a.assembly, a.stage / DATASET, a.allow_partial)
    stage_overlays(a.stage, a.stage / "figure4_overlays")
    check_like_the_figures(a.stage)
    hashes = {str(p.relative_to(a.stage)): digest(p) for p in sorted(a.stage.rglob("*")) if p.is_file()}
    write_json(a.stage / "STAGE_SHA256.json", hashes)
    print(json.dumps(dict(staged=str(a.stage), files=len(hashes))), flush=True)


if __name__ == "__main__":
    main()
