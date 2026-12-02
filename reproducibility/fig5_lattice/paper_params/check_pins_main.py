"""Check every Figure 5 / Table S3 parameter pin against a BFS checkout, on the CPU, without running a stage.

    cd <BFS checkout> && CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 <python> - \
        < <repro>/fig5_lattice/paper_params/check_pins_main.py > <out>

Per pin, on a copy in a temporary folder (the pin itself is only read):

1. the header has the four columns `bfs batch` requires;
2. the rows that are not in that checkout's DEFAULT_PARAMS, and which of them `migrate_params_csv` removes;
3. `migrate_params_csv` + `load_params_csv`, the first two steps of `bfs batch`;
4. `analyze_params`, what `bfs tune analyze --stages <stages>` runs, with the file list's drive paths written as
   /mnt/<drive>/ so the metadata check reads the lattice folder;
5. the request builders of the pin's stages (`params_to_preprocess_request`, `params_to_tracking_request`, and
   `seg_tile_grid` / `seg_nuclei_method` through the validators the segmentation stage uses), which raise on an
   invalid enum value.

It refuses to run unless bfs2 is imported from the current directory.
"""

import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path.cwd().resolve()
sys.path.insert(0, str(ROOT))
import bfs2  # noqa: E402

if not Path(bfs2.__file__).resolve().is_relative_to(ROOT):
    sys.exit(f"bfs2 is imported from {bfs2.__file__}, not from {ROOT}; cd to the checkout under test")

from bfs2.adapters.params_adapter import params_to_preprocess_request, params_to_tracking_request  # noqa: E402
from bfs2.config._default_params import DEFAULT_PARAMS  # noqa: E402
from bfs2.config.params_io import load_params_csv, migrate_params_csv  # noqa: E402
from bfs2.segmentation.band_run3d import tile_grid_of  # noqa: E402
from bfs2.tuning.analyze import analyze_params  # noqa: E402
from bfs2.types.requests import as_literal  # noqa: E402

HERE = Path(__file__).resolve().parent if "__file__" in globals() else None
REPRO = Path(os.environ.get("REPRO", "")) if os.environ.get("REPRO") else None
LAT = "/mnt/f/Lattice_20260626_AICS61_H2B_2.34_3.13"
PUB_MASKS = f"{LAT}/testing/ruleE_bridgefix_merged"
# The 2.37.2 masks: D:\BFS_tracking_figure moved to the VAST archive whole on 2026-11-09 (CTC_Tracking_Data); main()
# reads that copy unless RERUN_MASKS names another folder. PUB_MASKS is read from its sha256-identical archive copy.
RERUN_MASKS = os.environ.get("RERUN_MASKS", "rerun_2.37.2_dualgpu")
RERUN_REL = (
    "CTC_Tracking_Data/BFS_tracking_figure/exp/rerun_2.37.2_dualgpu/segmented/"
    "FixedOffsetCorrected_AttenuationCorrected_Denoised_Crop_3d_flows/stitched_with_metadata_S0"
)
F5 = "fig5_lattice/paper_params"
TAB = "tables/paper_params"
PINS = [
    # (pin, file list or None, stages, masks the track stage reads)
    (
        f"{F5}/training/lattice_training_cellpose.csv",
        f"{F5}/training/lattice_filelist_full.csv",
        "preprocess,segment,track",
        PUB_MASKS,
    ),
    (
        f"{F5}/published_masks/processing_parameters_20260911_135313.csv",
        f"{F5}/published_masks/file_list_20260910_144250.csv",
        "preprocess",
        None,
    ),
    (
        f"{F5}/published_masks/lattice_20260626_cellpose.csv",
        f"{F5}/published_masks/file_list_20260910_144250.csv",
        "segment",
        None,
    ),
    (
        f"{F5}/published_masks/lattice_20260626_ruleE_bridgefix_merged.csv",
        f"{F5}/published_masks/file_list_20260910_144250.csv",
        "segment",
        None,
    ),
    (
        f"{F5}/pr8/step2_processing_parameters.csv",
        f"{F5}/pr8/step2_lattice_filelist_full.csv",
        "segment,track",
        RERUN_MASKS,
    ),
    (f"{F5}/pr8/step3_processing_parameters.csv", None, "track", RERUN_MASKS),
    (
        f"{TAB}/tracking/rerun_2.37.2_dualgpu_processing_parameters.csv",
        f"{TAB}/file_lists/lattice_filelist_full.csv",
        "track",
        RERUN_MASKS,
    ),
    (
        f"{TAB}/tracking/rejoin_fix_20261022_v2_processing_parameters.csv",
        f"{TAB}/file_lists/lattice_filelist_full.csv",
        "track",
        RERUN_MASKS,
    ),
    (
        f"{TAB}/tracking/merge_fix_20261021_processing_parameters.csv",
        f"{TAB}/file_lists/lattice_filelist_full.csv",
        "track",
        RERUN_MASKS,
    ),
]


def drive_to_mnt(text: str) -> str:
    return re.sub(
        r"(?<![\w\\])([A-Za-z]):\\([^,\n\"]*)",
        lambda m: "/mnt/" + m.group(1).lower() + "/" + m.group(2).replace("\\", "/"),
        text,
    )


def main() -> int:
    repro = REPRO or Path(sys.argv[1] if len(sys.argv) > 1 else "")
    if not (repro / F5).is_dir():
        sys.exit("set REPRO=<path of the reproducibility/ folder>")
    sys.path.insert(0, str(repro / "common"))
    import repro_settings

    def on_vast(masks):  # the archive copy; without the VAST mount the folder is reported as not found
        try:
            return repro_settings.vast(RERUN_REL) if masks == "rerun_2.37.2_dualgpu" else repro_settings.resolve(masks)
        except SystemExit:
            return Path(masks)

    git = ROOT / ".git"
    print(
        f"# BFS checkout {ROOT} (bfs2 {bfs2.__version__}, imported from the checkout root); git dir present: {git.exists()}"
    )
    registered = {p["Parameter"] for p in DEFAULT_PARAMS}
    print(f"# DEFAULT_PARAMS: {len(registered)} rows")
    rc = 0
    with tempfile.TemporaryDirectory() as tmp_s:
        tmp = Path(tmp_s)
        for pin, fl, stages, masks in PINS:
            src = repro / pin
            print(f"\n## {pin} (stages {stages})")
            header = src.read_text(encoding="utf-8").splitlines()[0]
            print(f"header: {header}")
            raw_keys = [line.split(",", 1)[0] for line in src.read_text(encoding="utf-8").splitlines()[1:] if line]
            unreg = sorted(set(raw_keys) - registered)
            work = tmp / Path(pin).name
            shutil.copyfile(src, work)
            try:
                migrate_params_csv(work)
                params = load_params_csv(work)
            except Exception as exc:  # noqa: BLE001 - recorded
                print(f"REFUSED by migrate/load: {type(exc).__name__}: {exc}")
                rc = 1
                continue
            kept = sorted(k for k in unreg if k in params)
            print(
                f"rows not in DEFAULT_PARAMS: {len(unreg)}; removed by migration: {len(unreg) - len(kept)}; kept: {len(kept)}"
                + (f" ({', '.join(kept)})" if kept else "")
            )
            print(f"migrate + load: OK, {len(params)} keys")
            ds = None
            if fl:
                ds = tmp / ("mnt_" + Path(fl).name)
                ds.write_text(drive_to_mnt((repro / fl).read_text(encoding="utf-8-sig")), encoding="utf-8")
            findings = analyze_params(work, stages=stages.split(","), dataset_csv=ds)
            errors = [f for f in findings if f.severity == "ERROR"]
            print(f"analyze_params: {len(findings)} finding(s), {len(errors)} error(s)")
            for f in findings:
                print(f"  {f.severity} [{f.category}] {f.message}")
            rc |= bool(errors)
            checks = []
            try:
                if "preprocess" in stages:
                    r = params_to_preprocess_request(
                        params, input_path=Path("/nonexistent/in"), output_dir=tmp / "o", project_root=tmp
                    )
                    checks.append(f"preprocess request OK (denoise_model={r.denoise_model})")
                if "segment" in stages:
                    method = str(params.get("seg_nuclei_method", "") or "").strip() or "2d_stitched"
                    as_literal(method, ("2d_stitched", "3d_flows"), field="seg_nuclei_method")
                    checks.append(f"seg_nuclei_method={method} OK; seg_tile_grid={tile_grid_of(params)} OK")
                if "track" in stages:
                    mdir = on_vast(masks) if masks else tmp / "no_masks"
                    mdir = mdir if mdir.is_dir() else tmp / "no_masks"
                    t = params_to_tracking_request(params, masks_dir=mdir, output_dir=tmp / "t", channel="C1")
                    checks.append(
                        f"tracking request OK (method={t.tracking_method}, max_gap={t.max_gap_length}, "
                        f"output_format={t.output_format}; masks read: {'yes' if mdir.is_dir() else 'none found'})"
                    )
            except Exception as exc:  # noqa: BLE001 - recorded
                checks.append(f"REQUEST FAILED: {type(exc).__name__}: {exc}")
                rc = 1
            for c in checks:
                print(c)
    print(f"\nexit {rc}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
