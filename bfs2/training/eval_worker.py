"""Standalone single-GPU evaluation worker for multi-GPU ``bfs train`` eval.

Thread-based fan-out cannot use more than one GPU because Cellpose's eval/mask
dynamics holds Python's GIL, so the trainer launches ONE of these workers per GPU as
a separate process for true parallelism. Each worker evaluates its shard of the
held-out set on a single device and writes a small JSON result that the parent merges.

The worker is deliberately **CuPy-free** and warms PyTorch's cuBLAS (matmul + bmm)
before importing anything else, so it is immune to the Windows + Blackwell
PyTorch/CuPy cuBLAS conflict (see ``trainer.warmup_cublas_before_cupy``). It never
imports ``bfs2.utils.gpu_scheduler``.

Invoked as: ``python -m bfs2.training.eval_worker <spec.json>``. The spec carries the
device id, model path, eval mode ("slice"|"volume"), per-image work items, and the
output path. Per-image average precision is order-independent (the trainer reduces by
mean over images), so shards need no global ordering.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # never executed: this module must not import CuPy-pulling modules at import time
    from bfs2.training.class_filter import ObjectClassLut


def _warm_cublas(device: int) -> None:
    """Create PyTorch's cuBLAS handles (matmul + bmm) before any CuPy import."""
    import torch

    if not torch.cuda.is_available():
        return
    with torch.cuda.device(device):
        a = torch.empty((8, 8), device=f"cuda:{device}", dtype=torch.float32)
        torch.matmul(a, a)
        bg = torch.empty((1, 256 * 256, 3), device=f"cuda:{device}", dtype=torch.float32)
        th = torch.empty((1, 3, 2), device=f"cuda:{device}", dtype=torch.float32)
        bg.bmm(th)
        torch.cuda.synchronize(device)


def _run_slice(model, metrics, np, tifffile, spec) -> dict:
    """Slice AP: load (image, mask) tiffs, run 2D eval, return per-image AP rows."""
    pairs = spec["pairs"]
    if not pairs:
        return {"ap": []}
    imgs = [tifffile.imread(p[0]) for p in pairs]
    lbls = [tifffile.imread(p[1]) for p in pairs]
    preds = model.eval(imgs, channel_axis=None, batch_size=spec["eval_batch_size"], resample=spec["resample"])[0]
    ap = np.asarray(metrics.average_precision(lbls, preds, threshold=spec["thresholds"])[0])
    return {"ap": np.atleast_2d(ap).tolist()}


def _run_volume(model, metrics, np, spec, device) -> dict:
    """Volume AP: do_3D eval per held-out volume, return per-volume AP rows + per-object records."""
    import logging

    import torch

    from bfs2.training.dataset import SourcePair, load_pair_volumes, load_reference_intensity
    from bfs2.training.trainer import save_eval_volumes
    from bfs2.training.volumetric_eval import drop_small_objects, per_object_eval

    logger = logging.getLogger(__name__)
    thresholds = spec["thresholds"]
    save_masks = spec.get("save_eval_masks", False)
    save_iou = spec.get("save_iou_masks", False)
    save_cnr = spec.get("save_cnr_masks", False)
    mask_suffix = spec.get("mask_suffix", "_cp_masks.tif")
    reference_image_dir = spec.get("reference_image_dir") or None
    skip_classes = {c.lower() for c in spec.get("eval_skip_classes") or []}
    class_lut: ObjectClassLut | None = None
    if skip_classes and spec.get("classification_csv"):
        from bfs2.training.class_filter import load_object_class_lut

        class_lut = load_object_class_lut(
            spec["classification_csv"], min_confidence=spec.get("class_min_confidence", 0.0)
        )
    out_root = Path(spec["out_root"]) if spec.get("out_root") else None
    reuse_saved_masks = bool(spec.get("reuse_saved_masks", False))
    ap_rows: list = []
    records: list = []
    saved: list = []
    for vp in spec["pairs"]:
        pair = SourcePair(
            stem=vp["stem"],
            mask_path=Path(vp["mask_path"]) if vp["mask_path"] else None,
            image_paths=[Path(p) for p in vp["image_paths"]],
            dataset_dir=Path(vp["dataset_dir"]) if vp["dataset_dir"] else None,
        )
        image, mask = load_pair_volumes(pair, spec["compartment"])
        channel_axis = 1 if image.ndim == 4 else None
        # Reuse a prediction this same (condition, model) already wrote. AP is
        # only IoU matching between saved masks -- re-running do_3D inference to
        # recompute it is minutes of GPU per stack for nothing.
        #
        # Gated on an EXPLICIT caller flag, never on the file merely being there.
        # These directories are deliberately not cleared when the recorded input
        # fingerprint fails to match, so a mask on disk may well have come from a
        # different model or different images; only the caller knows the
        # fingerprint agreed.
        pred = None
        if reuse_saved_masks and out_root is not None:
            cached = out_root / "eval_masks" / f"{pair.stem}{mask_suffix}"
            if cached.exists():
                import tifffile as _tiff

                try:
                    candidate = np.asarray(_tiff.imread(str(cached)))
                except Exception as exc:  # noqa: BLE001 - corrupt cache: recompute
                    # Surfaced, not swallowed: a systematically unreadable cache
                    # means every stack silently pays for inference twice.
                    logger.warning("Saved prediction %s is unreadable (%s); re-inferring.", cached, exc)
                    candidate = None
                # A partial write (killed mid-save) must not be trusted as a
                # prediction, so the shape has to match the ground truth exactly.
                if candidate is not None and candidate.shape == mask.shape:
                    pred = candidate
                    logger.info("Reusing saved prediction for %s (no inference needed).", pair.stem)
                elif candidate is not None:
                    # Surfaced, not silent: a shape mismatch across a whole run
                    # means every stack pays for inference twice and nothing says
                    # why -- the usual cause is a cache written against a
                    # different crop of the same scene.
                    logger.warning(
                        "Saved prediction %s has shape %s, expected %s; re-inferring.",
                        cached,
                        candidate.shape,
                        mask.shape,
                    )
        if pred is None:
            pred = model.eval(
                image,
                do_3D=True,
                z_axis=0,
                channel_axis=channel_axis,
                anisotropy=spec["anisotropy"],
                batch_size=spec["eval_batch_size"],
            )[0]
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        intensity = image[:, 0] if image.ndim == 4 else image
        reference_intensity = (
            load_reference_intensity(
                reference_image_dir,
                # The channel the CNR is measured on -- NOT image_paths[0], which
                # for a cell compartment is the nuclei file (see
                # trainer.reference_channel_suffix).
                f"{vp['stem']}{spec.get('reference_suffix') or ''}"
                if spec.get("reference_suffix")
                else Path(vp["image_paths"][0]).name,
                stem=vp["stem"],
            )
            if reference_image_dir and vp["image_paths"]
            else None
        )
        # Filter what is SCORED, never what is SAVED. Baking the size filter into
        # the cached mask makes it unrecoverable: a re-score at a smaller
        # min_pred_size cannot restore objects already deleted from disk, which
        # would quietly defeat the whole reuse-and-re-score design.
        pred = np.asarray(pred)
        scored = drop_small_objects(pred, int(spec.get("min_pred_size", 0) or 0))
        ap = np.asarray(metrics.average_precision([mask], [scored], threshold=thresholds)[0])
        ap_rows.append(np.atleast_2d(ap)[0].tolist())
        frame = per_object_eval(
            mask,
            scored,
            intensity,
            reference_intensity=reference_intensity,
            class_lut=class_lut or None,
            skip_classes=skip_classes or None,
            iou_threshold=thresholds[0],
            volume=vp["name"],
            voxel_z_um=spec.get("voxel_z_um", 0.0),
        )
        records.extend(frame.to_dict("records"))
        if save_masks and out_root is not None:
            saved.extend(
                str(p)
                for p in save_eval_volumes(
                    vp["stem"],
                    mask,
                    pred,
                    out_root,
                    mask_suffix=mask_suffix,
                    per_object=frame,
                    save_iou=save_iou,
                    save_cnr=save_cnr,
                )
            )
    return {"ap_rows": ap_rows, "records": records, "saved": saved}


def main(spec_path: str) -> None:
    with open(spec_path) as f:
        spec = json.load(f)
    device = int(spec["device"])
    _warm_cublas(device)

    import numpy as np
    import torch
    from cellpose import metrics, models

    model = models.CellposeModel(
        gpu=True,
        pretrained_model=spec["model_path"],
        device=torch.device(f"cuda:{device}") if torch.cuda.is_available() else None,
    )
    with torch.cuda.device(device) if torch.cuda.is_available() else _nullctx():
        if spec["mode"] == "slice":
            import tifffile

            out = _run_slice(model, metrics, np, tifffile, spec)
        else:
            out = _run_volume(model, metrics, np, spec, device)
    with open(spec["out"], "w") as f:
        json.dump(out, f)


class _nullctx:
    def __enter__(self):
        return None

    def __exit__(self, *a):
        return False


if __name__ == "__main__":
    main(sys.argv[1])
