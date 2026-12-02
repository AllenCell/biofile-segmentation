"""Lay out the Fig 6 (Liberali W1-P11 roi00) reproduction under one work folder.

    python setup_work.py segmentation --work W --bundle B --raw-zarr Z --cp3-python X
    python setup_work.py tracking     --work W [--copy]
    python setup_work.py hoct         --work W [--copy]

The work folder mirrors the original project, ``<W>/sweeps/...``, because the curation scripts
(``curation/``) address every run by its path under ``sweeps/``.

``segmentation`` makes three BFS projects that start from the raw OME-Zarr. Each runs
``--stages preprocess,segment``:

    sweeps/seg/S_dn_a        T1-T613    black-ref 100 + crop + CP3 denoise (raw_max 3200) + Cellpose
    sweeps/seg/S_dn_b        T614-T824  the same with raw_max 7780 (the second acquisition block)
    sweeps/ablation/S_raw    T1-T600    black-ref 100 + crop, no denoise; ROI threshold 75 for raw intensities

The published TensorRT engines are copied from the bundle into each project (``<project>/.trt_cache``
for Cellpose 4, ``<project>/engines/denoise`` for Cellpose 3). TensorRT picks different kernels on every
build, so the engine is part of the input: with these engines the outputs are byte-identical to the
published ones, and with freshly built engines they are not.

``tracking`` makes the tracking-only projects. Their names are the original run names, and each holds
the masks and denoised (or raw) images of exactly its frames. Tracking reads every mask file in
``segmented/``, so the frame range is set by which files are linked there, not by the file list. The
folder names (``FixedOffsetCorrected_Crop_3d_flows`` holding denoised masks, ``FixedOffsetCorrected_Crop``
holding denoised images) are the ones the original runs and the curation scripts used:

    sweeps/seg/H4_minv100              T7-T824  denoised masks + images
    sweeps/seg/B2_bfs_mitotic_group    T7-T824  denoised masks + images
    sweeps/seg/M5_mitofix              T7-T824  masks from sweeps/mitofix/masks_full (curation step 3)
    sweeps/seg/B4_bfs_T1_600           T1-T600  denoised masks + images
    sweeps/ablation/bfs_dn_mouse       T1-T600  denoised masks + images
    sweeps/ablation/bfs_raw_mouse      T1-T600  raw masks + raw images
    sweeps/seg/B7_bfs_T1_600_override_resolved   B4's inputs, plus the curated lineage override

``hoct`` stages the two HOCT arms (frame-renamed links ``t000.tif`` ..., ``frame_map.txt``).

Links are absolute symlinks by default; ``--copy`` copies the files instead (about 12 GB).
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
from collections.abc import Callable
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECTS = HERE / "projects"
GPU_DIR = "trt_engines_NVIDIA_RTX_PRO_5000_Blackwell_sm120"
SEG_ENGINE = "cpsam_c1_b32_256x256_fp16_v4.plan"
DENOISE_ENGINE = "denoise_cyto3_c1_b8_224x224_fp16_v4.plan"
POS = "fused.ome_S0"
CROP = "24,92,0,448,32,480"  # crop_z_min,crop_z_max,crop_y_min,crop_y_max,crop_x_min,crop_x_max

# name -> (template, first frame, last frame, project subfolder)
SEG_PROJECTS = {
    "S_dn_a": ("seg_denoised_T0001-0613", 1, 613, "seg"),
    "S_dn_b": ("seg_denoised_T0614-0824", 614, 824, "seg"),
    "S_raw": ("seg_raw_T0001-0600", 1, 600, "ablation"),
}
# name -> (template, first, last, subfolder, masks, images); masks/images name a source (see _sources)
TRACK_PROJECTS = {
    "H4_minv100": ("track_H4_minv100", 7, 824, "seg", "dn", "dn"),
    "B2_bfs_mitotic_group": ("track_B2_bfs_mitotic_group", 7, 824, "seg", "dn", "dn"),
    "M5_mitofix": ("track_M5_mitofix", 7, 824, "seg", "mitofix", "dn"),
    "B4_bfs_T1_600": ("track_B4_bfs_T1_600", 1, 600, "seg", "dn", "dn"),
    "bfs_dn_mouse": ("track_bfs_dn_mouse", 1, 600, "ablation", "dn", "dn"),
    "bfs_raw_mouse": ("track_bfs_raw_mouse", 1, 600, "ablation", "raw", "raw"),
    "B7_bfs_T1_600_override_resolved": ("track_B7_override", 1, 600, "seg", "dn", "dn"),
}
SEG_OUT = "segmented/FixedOffsetCorrected_Crop_3d_flows/" + POS
IMG_OUT = "preprocessed/FixedOffsetCorrected_Crop/" + POS


def _mask(t: int) -> str:
    return f"{POS}_C0_T{t:04d}_cp_masks.tif"


def _image(t: int) -> str:
    return f"{POS}_C0_T{t:04d}.tif"


def write_config(template: str, dst: Path, values: dict[str, str]) -> None:
    text = (PROJECTS / f"{template}.csv").read_text(encoding="utf-8")
    for key, value in values.items():
        text = text.replace("{" + key + "}", value)
    if "{" in "".join(line.split(",", 2)[1] for line in text.splitlines()[1:] if line.count(",") >= 2):
        raise SystemExit(f"{template}: a placeholder was not filled in")
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "processing_parameters.csv").write_text(text, encoding="utf-8")


def write_file_list(dst: Path, zarr: str, t0: int, t1: int) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    with open(dst / "file_list.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            "path,br_path,scene_index,valid,selected,scenes,tp_start,tp_end,channels,"
            "crop_z_min,crop_z_max,crop_y_min,crop_y_max,crop_x_min,crop_x_max".split(",")
        )
        w.writerow([zarr, "", 0, True, True, "Image:0", t0, t1, "all", *CROP.split(",")])


def place(src: Path, dst: Path, copy: bool) -> None:
    if not src.exists():
        raise SystemExit(f"missing input {src}: run the stage that writes it first")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    if copy:
        shutil.copy2(src.resolve(), dst)
    else:
        dst.symlink_to(src.resolve())


def segmentation(args: argparse.Namespace) -> None:
    work, bundle = Path(args.work).resolve(), Path(args.bundle).resolve()
    engines = bundle / "engines" / "liberali" / GPU_DIR
    for name, (template, t0, t1, sub) in SEG_PROJECTS.items():
        proj = work / "sweeps" / sub / name
        values = {"CP3_PYTHON": args.cp3_python, "ENGINES": str(proj / "engines")}
        write_config(template, proj / "configs", values)
        write_file_list(proj / "paths_csv", args.raw_zarr, t0, t1)
        place(engines / SEG_ENGINE, proj / ".trt_cache" / GPU_DIR / SEG_ENGINE, copy=True)
        if name != "S_raw":
            place(engines / DENOISE_ENGINE, proj / "engines" / "denoise" / GPU_DIR / DENOISE_ENGINE, copy=True)
        print(f"{proj}  T{t0}-T{t1}")


def _sources(work: Path) -> dict[str, tuple[Callable[[int], Path], Callable[[int], Path]]]:
    """Per source: (frame -> mask path, frame -> image path)."""
    seg = work / "sweeps" / "seg"
    raw = work / "sweeps" / "ablation" / "S_raw"

    def dn_block(t: int) -> Path:
        return seg / ("S_dn_a" if t <= 613 else "S_dn_b")

    return {
        "dn": (
            lambda t: dn_block(t) / "segmented/FixedOffsetCorrected_Denoised_Crop_3d_flows" / POS / _mask(t),
            lambda t: dn_block(t) / "preprocessed/FixedOffsetCorrected_Denoised_Crop" / POS / _image(t),
        ),
        "raw": (
            lambda t: raw / "segmented/FixedOffsetCorrected_Crop_3d_flows" / POS / _mask(t),
            lambda t: raw / "preprocessed/FixedOffsetCorrected_Crop" / POS / _image(t),
        ),
        "mitofix": (
            lambda t: work / "sweeps/mitofix/masks_full" / f"{POS}_C0_T{t:04d}_tracked.tif",
            lambda t: dn_block(t) / "preprocessed/FixedOffsetCorrected_Denoised_Crop" / POS / _image(t),
        ),
    }


def tracking(args: argparse.Namespace) -> None:
    work = Path(args.work).resolve()
    zarr = _file_list_zarr(work)
    sources = _sources(work)
    cp3 = _config_value(work / "sweeps/seg/S_dn_a/configs/processing_parameters.csv", "cp3_python")
    only = set(args.only.split(",")) if args.only else None
    for name, (template, t0, t1, sub, masks, images) in TRACK_PROJECTS.items():
        if only and name not in only:
            continue
        proj = work / "sweeps" / sub / name
        write_config(template, proj / "configs", {"CP3_PYTHON": cp3, "WORK": str(work)})
        write_file_list(proj / "paths_csv", zarr, t0, t1)
        mask_of, image_of = sources[masks][0], sources[images][1]
        for t in range(t0, t1 + 1):
            place(mask_of(t), proj / SEG_OUT / _mask(t), args.copy)
            place(image_of(t), proj / IMG_OUT / _image(t), args.copy)
        print(f"{proj}  T{t0}-T{t1}  masks={masks} images={images}")


def hoct(args: argparse.Namespace) -> None:
    work = Path(args.work).resolve()
    sources = _sources(work)
    for name, src in (("hoct_dn", "dn"), ("hoct_raw", "raw")):
        arm = work / "sweeps" / "ablation" / name
        frames = range(1, 601)
        for i, t in enumerate(frames):
            place(sources[src][0](t), arm / "stage" / "masks" / f"t{i:03d}.tif", args.copy)
            place(sources[src][1](t), arm / "stage" / "images" / f"t{i:03d}.tif", args.copy)
        (arm / "frame_map.txt").write_text("".join(f"t{i:03d} T{t:04d}\n" for i, t in enumerate(frames)))
        (arm / "RES").mkdir(exist_ok=True)
        print(f"{arm}  T1-T600 from {src}")


def _config_value(path: Path, key: str) -> str:
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.reader(f):
            if row and row[0] == key:
                return row[1]
    raise SystemExit(f"{path} has no {key} row")


def _file_list_zarr(work: Path) -> str:
    with open(work / "sweeps/seg/S_dn_a/paths_csv/file_list.csv", newline="", encoding="utf-8") as f:
        return next(csv.DictReader(f))["path"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("segmentation")
    s.add_argument("--work", required=True)
    s.add_argument("--bundle", required=True)
    s.add_argument("--raw-zarr", required=True, help="the raw fused.ome.zarr (bundle/liberali/raw/fused.ome.zarr)")
    s.add_argument("--cp3-python", required=True, help="python of the Cellpose 3 environment")
    s.set_defaults(func=segmentation)
    for name, func in (("tracking", tracking), ("hoct", hoct)):
        p = sub.add_parser(name)
        p.add_argument("--work", required=True)
        p.add_argument("--copy", action="store_true", help="copy inputs instead of symlinking them")
        if name == "tracking":
            p.add_argument("--only", default="", help="comma-separated project names (default: all)")
        p.set_defaults(func=func)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    sys.exit(main())
