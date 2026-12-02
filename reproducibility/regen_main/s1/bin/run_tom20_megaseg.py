"""Run the installed BFS MegaSeg predictor on TOM20 scene 0, first timepoint only.

Run with the GPU-capable Windows BFS Python. The project's active settings and
existing Nellie outputs are read-only. Outputs have a separate structure folder.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import logging
import platform
import sys
import time
from datetime import UTC, datetime
from pathlib import Path


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def record(path: Path) -> dict:
    return {"path": str(path), "sha256": digest(path), "bytes": path.stat().st_size}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path("F:/Tom20_str"))
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("C:/dev/megaseg_checkpoint/last.ckpt")
    )
    parser.add_argument("--device", default="cuda:1")
    args = parser.parse_args()
    import bfs2.segmentation.megaseg_prediction as implementation
    import numpy as np
    import tifffile
    import torch

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    stack = "3500008832_20260623_F7_10_S0"
    stem = f"{stack}_C1_T0001"
    source_dir = (
        args.project / "preprocessed/BROffsetCorrected_AttenuationCorrected_Denoised_Crop" / stack
    )
    image = source_dir / f"{stem}.tif"
    nellie = (
        source_dir
        / "nellie_output/nellie_necessities"
        / (f"{stem}-ZYX-Z0p3_Y0p16_X0p16-ch0-im_instance_label.ome.tif")
    )
    config = args.project / "configs/processing_parameters.csv"
    out = args.project / "segmented/structure_megaseg_denoised" / stack
    out.mkdir(parents=True, exist_ok=True)
    mask_path = out / f"{stem}_megaseg_masks.tif"
    receipt_path = out / "first_timepoint_receipt.json"
    if mask_path.exists() or receipt_path.exists():
        raise FileExistsError("Output already exists; verify its receipt instead of overwriting")
    with config.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    params = {r["Parameter"]: r["Value"] for r in rows}
    settings = dict(
        threshold=float(params.get("megaseg_threshold") or 0.5),
        overlap=float(params.get("megaseg_overlap") or 0.25),
        sw_batch_size=int(params.get("megaseg_sw_batch_size") or 1),
        use_amp=True,
    )
    roi = params.get("megaseg_roi_size", "").strip()
    if roi:
        settings["roi_size_override"] = [int(x) for x in roi.split(",")]
    receipt = dict(
        status="running",
        started_utc=datetime.now(UTC).isoformat(),
        scope="scene 0, C1 TOM20, exported T0001 only, native resolution",
        input=record(image),
        nellie_reference=record(nellie),
        checkpoint=record(args.checkpoint),
        source_config=record(config),
        source_code=record(Path(implementation.__file__)),
        runner=record(Path(__file__)),
        settings=settings,
        device=args.device,
        engine="BFS MegaSeg, PyTorch DynUNet GPU sliding-window inference",
        spacing_zyx_um=[
            float(params["voxel_z_um"]),
            float(params["voxel_xy_um"]),
            float(params["voxel_xy_um"]),
        ],
        nellie_spacing_note=(
            "Selected 0.16 um XY Nellie run; project calibration is "
            "0.1625 um. Earlier 1.0 um run is not used."
        ),
        runtime=dict(
            python=sys.version,
            executable=sys.executable,
            bfs2=importlib.metadata.version("bfs2"),
            torch=torch.__version__,
            platform=platform.platform(),
            gpu=torch.cuda.get_device_name(args.device),
        ),
    )
    (out / "source_processing_parameters.csv").write_bytes(config.read_bytes())
    (out / "request.json").write_text(json.dumps(receipt, indent=2) + "\n")
    start = time.perf_counter()
    predictor = None
    try:
        volume = tifffile.imread(image)
        if volume.ndim != 3:
            raise ValueError(f"Expected one ZYX stack, got {volume.shape}")
        with tifffile.TiffFile(nellie) as tif:
            if tuple(tif.series[0].shape) != volume.shape:
                raise ValueError("Nellie labels do not share the input image dimensions")
        print(f"Starting MegaSeg {volume.shape} on {args.device}: {image}", flush=True)
        predictor = implementation.MegasegPredictor(args.checkpoint, device=args.device, **settings)
        mask = predictor.predict(volume)
        foreground = int(np.count_nonzero(mask))
        if not 0 < foreground < mask.size:
            raise ValueError(
                f"Degenerate semantic mask: {foreground}/{mask.size} foreground voxels"
            )
        temp = mask_path.with_suffix(".tmp.tif")
        tifffile.imwrite(
            temp,
            mask.astype(np.uint8),
            compression="zstd",
            metadata={"axes": "ZYX", "spacing": receipt["spacing_zyx_um"][0], "unit": "um"},
        )
        if not np.array_equal(tifffile.imread(temp), mask):
            raise ValueError("Lossless mask roundtrip failed")
        temp.rename(mask_path)
        receipt.update(
            status="complete",
            completed_utc=datetime.now(UTC).isoformat(),
            seconds=time.perf_counter() - start,
            shape_zyx=list(mask.shape),
            foreground_voxels=foreground,
            foreground_fraction=foreground / mask.size,
            inference_args=predictor.inference_args,
            output=record(mask_path),
            compression="zstd lossless; array equality verified",
            nellie_unchanged=digest(nellie) == receipt["nellie_reference"]["sha256"],
        )
        receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
        print(
            json.dumps(
                {
                    k: receipt[k]
                    for k in (
                        "status",
                        "seconds",
                        "shape_zyx",
                        "foreground_fraction",
                        "output",
                        "nellie_unchanged",
                    )
                },
                indent=2,
            ),
            flush=True,
        )
    except Exception as error:
        receipt.update(status="failed", error=str(error), seconds=time.perf_counter() - start)
        (out / "failure.json").write_text(json.dumps(receipt, indent=2) + "\n")
        raise
    finally:
        if predictor is not None:
            predictor.close()


if __name__ == "__main__":
    main()
