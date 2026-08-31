#!/usr/bin/env python
"""Evaluate fine-tuned Cellpose models on whole 3D stacks (do_3D) and write per-nucleus
IoU/CNR + instance / IoU-encoded / CNR-encoded masks for napari side-by-side comparison.

Reuses ``bfs2.training.trainer._volumetric_eval`` (multi-GPU subprocess eval workers, so
it is CuPy-safe on Windows + Blackwell). Pairs images with ground-truth masks via the BFS
folder layout (``--masks-dir``), so the SAME GT masks can be scored against different image
variants (e.g. raw vs fully preprocessed) — the BFS-paper head-to-head — by listing each
variant as a ``--conditions`` entry.

Outputs, per (condition x model), under ``<output-dir>/<condition>/model_<name>/``:
  eval_masks/<stem>_cp_masks.tif   predicted 3D instance masks (BFS-named for napari)
  iou_masks/<stem>_iou.tif         per-object IoU (NaN background)
  cnr_masks/<stem>_cnr.tif         per-object CNR
  volumetric_object_eval.csv       per-nucleus best_iou / matched / z_centroid_um / cnr
  eval_metrics.{png,csv}, accuracy_vs_{zcentroid,cnr}.{png,csv}
Plus ``<output-dir>/eval_command.txt`` (this exact invocation) and
``<output-dir>/head_to_head_summary.csv`` (AP@thresholds + detection% + mean IoU per row).

Examples
--------
Head-to-head of one model on raw vs fully-preprocessed images (shared GT masks):

  python scripts/eval_models.py \
    --models "cpdino=/proj/.../H2B_3D_compare_models/model_cpdino/models/models/H2B_3D_compare_cpdino" \
    --conditions "raw=/proj/preprocessed/Raw_Crop,preprocessed=/proj/preprocessed/BROffset..._Denoised_Crop" \
    --masks-dir "/proj/segmented/BROffset..._Denoised_Crop_3d_flows" \
    --output-dir "/proj/.../eval_raw_vs_preprocessed" \
    --channel 1 --mask-suffix _cp_masks.tif --anisotropy 1 \
    --eval-batch-size 64 --eval-gpu-devices 0,1
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path


def eval_fingerprint(
    *, model_path: str, image_dir: str, masks_dir: str, args, n_stacks: int
) -> dict[str, object]:
    """Canonical description of what a stored eval result was produced FROM.

    Resume keyed on filename alone would reuse a stale AP whenever anything that
    changes the numbers changed: a retrained checkpoint at the same path, a
    different image condition, other suffixes, a different anisotropy. These are
    paper figures -- silently publishing a previous run's AP is far worse than
    paying for the re-run.

    The model file's size and mtime are included so a checkpoint overwritten in
    place (exactly what a re-run of ``bfs train`` does) invalidates the result.
    """
    stat = None
    try:
        stat = Path(model_path).stat()
    except OSError:
        pass
    return {
        "model_path": str(model_path),
        "model_size": getattr(stat, "st_size", None),
        "model_mtime_ns": getattr(stat, "st_mtime_ns", None),
        "image_dir": str(image_dir),
        "masks_dir": str(masks_dir),
        "mask_suffix": args.mask_suffix,
        "image_suffix": args.image_suffix,
        "nuclei_suffix": args.nuclei_suffix,
        "cell_suffix": args.cell_suffix,
        "channel": args.channel,
        "compartment": args.compartment,
        "anisotropy": args.anisotropy,
        "eval_max_volumes": args.eval_max_volumes,
        "n_stacks": n_stacks,
    }


def completed_volume_ap(
    done_csv: Path, fingerprint: dict[str, object] | None = None, force: bool = False
) -> dict[str, float] | None:
    """AP of an already-finished (condition, model), or None if it must be run.

    ``eval_metrics.csv`` is written only after a combination completes, so its
    presence is the resume marker: a run killed mid-combination leaves no file
    and is redone rather than half-trusted. Returns None for a missing, empty or
    unparseable file, and when ``force`` is set.

    Resume matters here because the job is hours long -- 25 3D stacks per
    combination, 16 combinations -- and without it an interruption at hour nine
    restarts from zero.
    """
    if force or not done_csv.exists() or done_csv.stat().st_size == 0:
        return None
    if fingerprint is not None:
        # No sidecar (a result from before fingerprinting) is treated as
        # unverifiable and re-run: a stale AP in a figure is worse than the cost.
        sidecar = done_csv.with_name("eval_inputs.json")
        try:
            stored = json.loads(sidecar.read_text())
        except (OSError, ValueError):
            return None
        if stored != fingerprint:
            return None
    try:
        with done_csv.open(newline="") as fh:
            ap = {
                str(r["iou_threshold"]): float(r["average_precision"])
                for r in csv.DictReader(fh)
                if r.get("mode", "volume") == "volume"
            }
    except (KeyError, ValueError, OSError):
        return None  # truncated or foreign CSV: redo the combination
    return ap or None


def _parse_pairs(spec: str) -> list[tuple[str, str]]:
    """Parse ``name=value,name2=value2`` into an ordered list of (name, value)."""
    out: list[tuple[str, str]] = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"Expected name=value, got {item!r}")
        name, value = item.split("=", 1)
        out.append((name.strip(), value.strip()))
    return out


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Eval fine-tuned models on 3D stacks (do_3D).")
    ap.add_argument("--models", required=True, help='"name=model_path[,name2=path2]"')
    ap.add_argument(
        "--conditions", required=True, help='"label=image_dir[,label2=image_dir2]" (e.g. raw vs preprocessed)'
    )
    ap.add_argument("--masks-dir", required=True, help="GT mask tree (segmented/<variant>_3d_flows)")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--channel", type=int, default=1)
    ap.add_argument("--mask-suffix", default="_cp_masks.tif")
    ap.add_argument(
        "--force",
        action="store_true",
        help="re-evaluate combinations that already have eval_metrics.csv (default: resume/skip them)",
    )
    ap.add_argument("--compartment", default="nuclei")
    # The cell compartment pairs a nuclei image with a cell image per stack. The
    # defaults ("_nuclei.tif"/"_cell.tif") match neither BFS's channel exports nor
    # what `bfs train` was given, so without these the pairing silently yields 0
    # stacks and every model "evaluates" on nothing.
    ap.add_argument("--image-suffix", default=".tif", help="nuclei-compartment image suffix")
    ap.add_argument("--nuclei-suffix", default="_nuclei.tif", help="cell compartment: nuclei-channel suffix")
    ap.add_argument("--cell-suffix", default="_cell.tif", help="cell compartment: cell-channel suffix")
    ap.add_argument("--anisotropy", type=float, default=1.0)
    ap.add_argument("--eval-batch-size", type=int, default=64)
    ap.add_argument("--eval-max-volumes", type=int, default=0, help="0 = all stacks")
    ap.add_argument("--eval-gpu-devices", default="0", help='comma-separated GPU ids, e.g. "0,1"')
    ap.add_argument("--no-save-iou-masks", action="store_true")
    ap.add_argument("--no-save-cnr-masks", action="store_true")
    ap.add_argument(
        "--eval-skip-class",
        default="",
        help="comma-separated phenotype classes to EXCLUDE from per-object accuracy/IoU/CNR "
        "(e.g. 'apoptotic'); requires --classification-csv.",
    )
    ap.add_argument("--classification-csv", default="", help="BFS predictions.csv (scene_id,object_id,predicted_class)")
    ap.add_argument("--class-min-confidence", type=float, default=0.0)
    ap.add_argument("--eval-min-bin-n", type=int, default=0, help="drop accuracy/IoU bins with fewer than N objects")
    ap.add_argument(
        "--intrinsic-cnr-from",
        default="raw",
        help="condition label whose images define intrinsic CNR (default 'raw'); every "
        "condition's eval then also records intrinsic_cnr on that image so accuracy-vs-CNR is "
        "comparable across conditions. Empty/absent label disables it.",
    )
    args = ap.parse_args(argv)

    # Allow running from anywhere: ensure the repo root (parent of scripts/) is importable.
    repo_root = str(Path(__file__).resolve().parents[1])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

    from bfs2.training.dataset import collect_pairs
    from bfs2.training.reporting import plot_eval_metrics, write_eval_metrics_csv
    from bfs2.training.trainer import StagingInfo, _volumetric_eval
    from bfs2.types import TrainingRequest

    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    import shlex

    (out_root / "eval_command.txt").write_text(
        "# Exact command that produced this evaluation (rerun to reproduce).\n"
        "python scripts/eval_models.py " + " ".join(shlex.quote(a) for a in argv) + "\n"
    )
    devices = [int(d) for d in str(args.eval_gpu_devices).split(",") if d.strip()]
    models = _parse_pairs(args.models)
    conditions = _parse_pairs(args.conditions)

    # Intrinsic-CNR reference: the chosen condition's image tree. Every condition's eval then
    # also records intrinsic_cnr on that (e.g. raw) image, so accuracy-vs-CNR is comparable.
    cond_dirs = dict(conditions)
    reference_image_dir = cond_dirs.get(args.intrinsic_cnr_from) if args.intrinsic_cnr_from else None
    if args.intrinsic_cnr_from and reference_image_dir is None:
        print(
            f"WARNING: --intrinsic-cnr-from '{args.intrinsic_cnr_from}' not in conditions "
            f"{list(cond_dirs)}; intrinsic_cnr will equal per-condition cnr.",
            flush=True,
        )
    elif reference_image_dir:
        print(f"intrinsic CNR referenced to '{args.intrinsic_cnr_from}' images: {reference_image_dir}", flush=True)

    summary: list[dict] = []
    for cond, image_dir in conditions:
        pairs = collect_pairs(
            dataset_dirs=[Path(image_dir)],
            masks_dir=Path(args.masks_dir),
            compartment=args.compartment,
            mask_suffix=args.mask_suffix,
            image_suffix=args.image_suffix,
            nuclei_suffix=args.nuclei_suffix,
            cell_suffix=args.cell_suffix,
            channel=args.channel,
            recursive=True,
        )
        print(f"[{cond}] {len(pairs)} stacks from {image_dir}", flush=True)
        # A pairing miss (wrong mask/channel suffix) yields zero stacks, and the run
        # would otherwise "succeed" having evaluated nothing -- which cost a whole
        # night of idle GPU once. Fail loudly instead.
        if not pairs:
            # Print the VALUES, not just the flag names: the failure is almost
            # always a suffix that does not match this project's exports, and the
            # fastest way to see it is next to the filenames on disk.
            detail = (
                f"mask_suffix={args.mask_suffix!r}, channel={args.channel!r}, "
                f"compartment={args.compartment!r}, image_suffix={args.image_suffix!r}"
            )
            if args.compartment == "cell":
                detail += f", nuclei_suffix={args.nuclei_suffix!r}, cell_suffix={args.cell_suffix!r}"
            raise SystemExit(
                f"condition {cond!r}: no image/mask pairs under {image_dir} against "
                f"{args.masks_dir}.\nPairing used: {detail}.\n"
                f"For --compartment cell the mask suffix must strip the channel token too "
                f"(e.g. '_C0_T0001_cp_masks.tif'), so the nuclei/cell suffixes append to a "
                f"bare stem rather than one that already ends in a channel."
            )
        for name, model_path in models:
            model_out = out_root / cond / f"model_{name}"
            model_out.mkdir(parents=True, exist_ok=True)

            # Resume: a (condition, model) whose eval_metrics.csv exists is done.
            # This job is hours long -- 25 3D stacks per combination -- and without
            # this an interruption at hour nine restarts from zero. eval_metrics.csv
            # is written only after the combination completes, so a run killed
            # mid-combination leaves no file and is redone rather than half-trusted.
            done_csv = model_out / "eval_metrics.csv"
            fingerprint = eval_fingerprint(
                model_path=model_path, image_dir=image_dir,
                masks_dir=args.masks_dir, args=args, n_stacks=len(pairs),
            )
            vol_ap = completed_volume_ap(done_csv, fingerprint, force=args.force)
            if vol_ap is not None:
                print(f"  -> SKIP {name}/{cond}: already evaluated ({done_csv})", flush=True)
                row = {"condition": cond, "model": name, "n_stacks": len(pairs), "resumed": True}
                row.update({f"ap_{k}": v for k, v in vol_ap.items()})
                summary.append(row)
                continue

            staging = StagingInfo(
                train_dir=model_out,
                test_dir=model_out,
                n_source_volumes=len(pairs),
                n_train_volumes=0,
                n_test_volumes=len(pairs),
                n_train_slices=0,
                n_test_slices=0,
                mask_filter=args.mask_suffix,
                test_pairs=pairs,
            )
            request = TrainingRequest(
                dataset_dirs=[Path(image_dir)],
                masks_dir=Path(args.masks_dir),
                reference_image_dir=Path(reference_image_dir) if reference_image_dir else None,
                eval_skip_classes=[c.strip() for c in args.eval_skip_class.split(",") if c.strip()],
                classification_csv=args.classification_csv,
                class_min_confidence=args.class_min_confidence,
                eval_min_bin_n=args.eval_min_bin_n,
                output_dir=model_out,
                compartment=args.compartment,
                mask_suffix=args.mask_suffix,
                image_suffix=args.image_suffix,
                nuclei_suffix=args.nuclei_suffix,
                cell_suffix=args.cell_suffix,
                anisotropy=args.anisotropy,
                eval_mode="volume",
                eval_max_volumes=args.eval_max_volumes,
                eval_batch_size=args.eval_batch_size,
                save_eval_masks=True,
                save_iou_masks=not args.no_save_iou_masks,
                save_cnr_masks=not args.no_save_cnr_masks,
                eval_gpu_devices=devices,
                seed=0,
            )
            print(f"  -> eval model {name} on {cond} ({len(pairs)} stacks, GPUs {devices})", flush=True)
            vol_ap, csv_path, _ = _volumetric_eval(None, model_path, request, staging, model_out, devices)
            write_eval_metrics_csv({"volume": vol_ap}, model_out / "eval_metrics.csv")
            # Written AFTER the metrics, so an interrupted combination leaves no
            # sidecar and is re-run rather than resumed against unknown inputs.
            (model_out / "eval_inputs.json").write_text(json.dumps(fingerprint, indent=2, sort_keys=True))
            plot_eval_metrics({"volume": vol_ap}, model_out / "eval_metrics.png")
            row = {"condition": cond, "model": name, "n_stacks": len(pairs)}
            row.update({f"ap_{k}": v for k, v in vol_ap.items()})
            summary.append(row)
            print(f"     {name}/{cond}: AP@0.5={vol_ap.get('0.5')}", flush=True)

    if summary:
        cols = sorted({k for r in summary for k in r})
        with open(out_root / "head_to_head_summary.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(summary)
    print(f"\nDONE -> {out_root / 'head_to_head_summary.csv'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
