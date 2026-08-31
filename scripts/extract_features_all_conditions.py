"""Extract features for every preprocessing variant of a project.

Feeds ``classifier_ablation.py``: one feature table per preprocessing stage, all
measured from the SAME reference masks, so a downstream comparison differs only
in the voxel data and not in which objects were found.

Both compartments and both image channels are measured in every project, because
one classifier is applied across datasets and the column sets have to match. The
parameter file can be taken from a DIFFERENT project (last argument) for the same
reason -- the features must match the project the model was trained on, not the
project being measured.

Note the extraction is cached per variant and skipped if already present, so a
re-run after a failure resumes rather than restarting.

Usage::

    python scripts/extract_features_all_conditions.py PROJECT_ROOT OUT_ROOT [ONLY] [PARAMS_PROJECT]
"""

from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

CONDITIONS = {
    "raw": "preprocessed/Raw_Crop",
    "BR_only": "preprocessed/BROffsetCorrected_Crop",
    "BR_atten": "preprocessed/BROffsetCorrected_AttenuationCorrected_Crop",
    "BR_atten_denoise": "preprocessed/BROffsetCorrected_AttenuationCorrected_Denoised_Crop",
}
GT_DIR = "segmented/BROffsetCorrected_AttenuationCorrected_Denoised_Crop_3d_flows"


def read_params(project: Path) -> dict[str, str]:
    """Project parameters, from configs/ or the project root (both layouts exist)."""
    for candidate in (project / "configs" / "processing_parameters.csv", project / "processing_parameters.csv"):
        if candidate.exists():
            out = {}
            with candidate.open(newline="") as fh:
                for row in csv.reader(fh):
                    if len(row) >= 2 and row[0] and not row[0].startswith("#"):
                        out[row[0].strip()] = row[1].strip()
            print(f"  params: {candidate}", flush=True)
            return out
    raise SystemExit(f"no processing_parameters.csv under {project}")


def as_bool(value: str | None, default: bool = False) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "on"} if value else default


def build_request(project: Path, cond: str, params: dict, out_dir: Path):
    from bfs2.types.requests import FeatureRequest

    return FeatureRequest(
        output_dir=out_dir,
        masks_dir=project / GT_DIR,
        raw_dir=project / CONDITIONS[cond],
        # BOTH compartments and BOTH image channels in every project. One
        # classifier is applied across datasets, so the feature set has to be
        # identical everywhere; a compartment or channel measured in one project
        # and not another would give the two different column sets and the model
        # would refuse them (or worse, silently align the wrong columns).
        compartments=["nuclei", "cell"],
        channels=["0", "1"],
        mask_pattern_nuclei_seg="*_C1_T0001_cp_masks.tif",
        mask_pattern_cyto_seg="*_C0_T0001_cp_masks.tif",
        gpu_basic_enabled=as_bool(params.get("feat_gpu_basic_enabled"), True),
        basic_metrics=params.get("feat_basic_metrics", "voxels,int_mean,int_std"),
        position_metrics=params.get("feat_position_metrics", "centroid,bbox"),
        # Every CellProfiler family ON, regardless of what the project config
        # happens to have toggled. The classifier separates mitotic phases, which
        # differ mainly in chromatin TEXTURE and nuclear SHAPE -- a metaphase
        # plate and a prophase nucleus are far apart in Haralick texture and
        # elongation while close in mean intensity and volume. Extracting the
        # config's subset would hand the model the features least able to make
        # that distinction. The colocalisation families are included because two
        # channels are measured.
        cp_enabled=True,
        cp_use_gpu=as_bool(params.get("cp_use_gpu"), True),
        cp_enable_intensity=True,
        cp_enable_sizeshape=True,
        cp_enable_texture=True,
        # Granularity and radial_distribution OFF: measured at 96.2 s and 29.5 s
        # per scene against ~1 s for every other family, they were 70% of a
        # 115-hour run. Everything else stays on, so the importance analysis
        # still sees a wide net; if it says these two would have mattered, run
        # them separately on a subset rather than across all twelve variants.
        cp_enable_granularity=False,
        cp_enable_neighbors=True,
        cp_enable_zernike=True,
        cp_enable_ferret=True,
        cp_enable_radial_distribution=False,
        cp_enable_radial_zernikes=True,
        # Colocalisation included, so this is every family CellProfiler offers.
        # The strategy is to measure the kitchen sink ONCE and let the trained
        # classifier's feature importances decide what future runs need. That
        # only works if nothing was excluded up front on a hunch: dropping the
        # colocalisation families because they "shouldn't" separate mitotic
        # phases would assume the very thing the importances are there to test,
        # and re-running to check later costs far more than measuring now.
        cp_enable_overlap=True,
        cp_enable_pearson=True,
        cp_enable_manders=True,
        cp_enable_costes=True,
        cp_enable_rwc=True,
        cp_texture_scale=params.get("cp_texture_scale", 3),
        cp_texture_gray_levels=int(params.get("cp_texture_gray_levels", 256) or 256),
    )


def main(argv):
    if len(argv) < 2:
        raise SystemExit(
            "usage: extract_features_all_conditions.py PROJECT_ROOT OUT_ROOT [ONLY_CONDITION] [PARAMS_PROJECT]\n"
            "  PARAMS_PROJECT lets one project be extracted with ANOTHER project's parameter file, which is\n"
            "  required when a single classifier is applied across datasets."
        )
    project = Path(argv[0])
    out_root = Path(argv[1])
    only = argv[2] if len(argv) > 2 else ""
    params_from = Path(argv[3]) if len(argv) > 3 else project

    from bfs2.api import run_features

    params = read_params(params_from)
    print(
        f"  ALL CellProfiler families enabled; texture_scale="
        f"{params.get('cp_texture_scale', 3)} gray_levels={params.get('cp_texture_gray_levels', 256)}",
        flush=True,
    )
    failed = []
    for cond in CONDITIONS:
        if only and cond != only:
            continue
        src = project / CONDITIONS[cond]
        if not src.is_dir():
            print(f"  {cond}: MISSING {src}", flush=True)
            failed.append(cond)
            continue
        dest = out_root / f"features_{cond}"
        if (dest / "features.csv").exists() or list(dest.glob("*.parquet")):
            print(f"  {cond}: already present, skipping", flush=True)
            continue
        dest.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        print(f"  {cond}: extracting -> {dest}", flush=True)
        result = run_features(build_request(project, cond, params, dest))
        ok = bool(getattr(result, "success", False))
        if not ok:
            failed.append(cond)
        print(f"  {cond}: {'ok' if ok else 'FAILED'} in {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
    if failed:
        # Non-zero, or a driver script chains straight past a variant that never
        # produced a table and the gap only surfaces at analysis time.
        print(f"  FAILED variants: {failed}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
