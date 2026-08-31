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
import hashlib
import json
import os
import sys
from pathlib import Path

#: Bytes read from each end of every paired file when fingerprinting.
_DIGEST_CHUNK = 64 * 1024


def pairs_digest(pairs, *, images_only: bool = False) -> str:
    """Content digest over every paired image and ground-truth mask.

    Directory paths alone do not change when the files inside them do, and this
    project regularly re-runs preprocessing and re-segments ground truth into
    the same trees. Without this, regenerated images or masks would silently
    reuse the previous run's predictions and AP.

    ``images_only`` covers what a PREDICTION depends on. Ground truth belongs to
    scoring, so a re-segmented mask must re-score without re-inferring -- but a
    regenerated IMAGE invalidates the saved masks themselves, and the image
    directory path does not change when the pixels inside it do.
    """
    h = hashlib.sha1()
    # Sort on the full paths, not the stem: recursive collection can yield the
    # same stem from different directories, and the digest must not depend on
    # which of them the walk happened to reach first.
    for pair in sorted(pairs, key=lambda p: (str(p.mask_path), [str(x) for x in (p.image_paths or [])])):
        paths = list(pair.image_paths or []) if images_only else [*(pair.image_paths or []), pair.mask_path]
        for path in paths:
            if path is None:
                continue
            h.update(str(path).encode("utf-8", "replace"))
            try:
                st = Path(path).stat()
                h.update(f"{st.st_size}:{st.st_mtime_ns}".encode())
                # Head and tail bytes as well as the stat: a file restored from
                # backup or copied with preserved metadata keeps its size and
                # mtime, and reusing a prediction against different pixels would
                # be invisible. Bounded so this stays trivial next to inference:
                # 128 KB per file, versus minutes of GPU per stack.
                with Path(path).open("rb") as fh:
                    h.update(fh.read(_DIGEST_CHUNK))
                    if st.st_size > 2 * _DIGEST_CHUNK:
                        fh.seek(-_DIGEST_CHUNK, os.SEEK_END)
                        h.update(fh.read(_DIGEST_CHUNK))
            except OSError:
                h.update(b"?")  # unreadable: force a mismatch rather than assume
    return h.hexdigest()


#: Fields that determine the PREDICTED MASKS. A change here means the saved
#: predictions are wrong and inference must run again.
#: Fields outside this set only affect how those masks are SCORED, which is
#: cheap to redo -- re-running inference for them wastes minutes per stack.
def inference_fingerprint(*, model_path: str, image_dir: str, masks_dir: str, args, n_stacks: int = 0, pairs=None):
    """What the CONTENT of a saved prediction depends on.

    Stack selection is excluded on purpose -- see selection_fingerprint.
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
        # Image CONTENT, not just the directory: preprocessing is regularly
        # re-run into the same tree, and a path-only key let regenerated images
        # reuse predictions made from the previous pixels.
        "images_digest": pairs_digest(pairs, images_only=True) if pairs is not None else None,
        # NOT masks_dir: a prediction is model(image), so ground truth cannot
        # change one voxel of it. It lives in selection_fingerprint, where a GT
        # swap correctly forces a RE-SCORE of the saved masks rather than hours
        # of identical re-inference.
        "mask_suffix": args.mask_suffix,
        "image_suffix": args.image_suffix,
        "nuclei_suffix": args.nuclei_suffix,
        "cell_suffix": args.cell_suffix,
        "channel": args.channel,
        "compartment": args.compartment,
        "anisotropy": args.anisotropy,
    }


def selection_fingerprint(*, args, n_stacks: int, pairs=None, masks_dir: str = ""):
    """Which stacks this combination covers.

    Deliberately NOT part of mask validity: a prediction for one stack is
    unaffected by how many other stacks the run evaluates. Keeping these here
    lets a 25-stack run inherit the 8 masks an n=8 preview already computed
    instead of deleting them and re-inferring.
    """
    return {
        "eval_max_volumes": args.eval_max_volumes,
        "n_stacks": n_stacks,
        # Which ground truth the predictions are scored against: swapping it
        # changes every metric while leaving the predictions themselves valid.
        "masks_dir": str(masks_dir),
        "pairs_digest": pairs_digest(pairs) if pairs is not None else None,
    }


#: Per-volume output directories written next to each other by an eval run. All
#: three describe the SAME predictions, so they are superseded together.
_VOLUME_OUTPUT_DIRS = ("eval_masks", "iou_masks", "cnr_masks")


def move_masks_aside(model_out: Path) -> list[Path]:
    """Move untrusted per-volume outputs out of the way, returning where they went.

    Never deletes: three schema changes each destroyed hours of finished work
    that way. But leaving them in place is not safe either -- re-inference only
    overwrites the stacks the CURRENT run covers, so a 10-stack run after a
    25-stack one left 15 masks built from different inputs in a directory every
    consumer globs, and two models' outputs would be read as one condition.

    iou_masks/ and cnr_masks/ are derived from the very same predictions, so
    moving only eval_masks/ would leave those describing masks that are no
    longer there.
    """
    moved = []
    for name in _VOLUME_OUTPUT_DIRS:
        d = model_out / name
        if not d.is_dir() or not any(d.iterdir()):
            continue
        n = 0
        while (aside := model_out / f"{name}_superseded_{n}").exists():
            n += 1
        d.rename(aside)
        moved.append(aside)
    return moved


def scoring_fingerprint(*, args):
    """What only affects the metrics computed FROM the predictions.

    Changing these must re-score, never re-infer: applying a size filter or a
    minimum bin count does not alter a single predicted voxel.
    """
    return {
        "min_pred_size": getattr(args, "min_pred_size", 0),
        "eval_min_bin_n": getattr(args, "eval_min_bin_n", 0),
        # Bin width changes the accuracy-vs-CNR curves and nothing else, so it is
        # a scoring input: leaving it out meant a re-run at a different width was
        # judged already-complete and silently kept the old figures.
        "cnr_bin_width": float(getattr(args, "cnr_bin_width", 0.0) or 0.0),
    }


def eval_fingerprint(*, model_path: str, image_dir: str, masks_dir: str, args, n_stacks: int, pairs=None):
    """Full sidecar record: inference identity plus scoring parameters."""
    return {
        # v3 splits inference from scoring so a scoring-only change reuses the
        # saved masks instead of recomputing them.
        "schema": 3,
        "inference": inference_fingerprint(
            model_path=model_path,
            image_dir=image_dir,
            masks_dir=masks_dir,
            args=args,
            pairs=pairs,
        ),
        "selection": selection_fingerprint(args=args, n_stacks=n_stacks, pairs=pairs, masks_dir=masks_dir),
        "scoring": scoring_fingerprint(args=args),
    }


def _legacy_inference(stored: dict) -> dict:
    """Inference part of a pre-v3 sidecar (a flat dict with no sections)."""
    return {
        k: v
        for k, v in stored.items()
        if k not in ("schema", "min_pred_size", "eval_min_bin_n", "eval_max_volumes", "n_stacks", "pairs_digest")
    }


def inference_agrees(stored: dict, current: dict) -> bool:
    """Whether the SAVED PREDICTIONS are still valid for the current inputs.

    Only the keys the stored record carries are compared, so a field added to
    the schema later reads as "not checked" rather than "changed" -- demanding
    it would discard predictions that are perfectly good and cost minutes per
    stack to recreate.
    """
    stored_inf = stored.get("inference") if "inference" in stored else _legacy_inference(stored)
    # Selection keys used to live in this section. A record written before they
    # moved must not read as an inference change -- that interpretation deleted
    # a whole preview's masks twice.
    # masks_dir moved here too: ground truth cannot change a prediction, so a
    # record written while it still lived in this section must not force hours
    # of identical re-inference just to score against a better reference.
    moved = ("eval_max_volumes", "n_stacks", "pairs_digest", "masks_dir")
    stored_inf = {k: v for k, v in stored_inf.items() if k not in moved}
    if not stored_inf:
        # Nothing comparable left: a record carrying only selection keys would
        # otherwise vacuously "agree" and license reusing masks of unknown origin.
        return False
    current_inf = current.get("inference", current)
    return all(stored_inf[k] == current_inf.get(k) for k in stored_inf)


def selection_agrees(stored: dict, current: dict) -> bool:
    """Whether the stored METRICS cover the same stack set as this run."""
    stored_sel = stored.get("selection")
    if stored_sel is None:
        # Pre-split record: the selection keys sat either at top level (flat v1/v2)
        # or inside `inference` (v3 before the split). Look in both, or an old
        # n=8 result would be accepted as a finished n=25 evaluation.
        flat = {**stored, **stored.get("inference", {})}
        stored_sel = {k: flat[k] for k in ("eval_max_volumes", "n_stacks", "pairs_digest") if k in flat}
    current_sel = current.get("selection", {})
    if not stored_sel:
        # Nothing comparable was recorded, so coverage is unknown. all() over an
        # empty dict is True, which would have accepted an old n=8 result as a
        # finished n=25 evaluation.
        return False
    return all(stored_sel[k] == current_sel.get(k) for k in stored_sel)


def scoring_agrees(stored: dict, current: dict) -> bool:
    """Whether the stored METRICS were computed with the current scoring settings."""
    stored_sc = (
        stored.get("scoring")
        if "scoring" in stored
        else {k: stored[k] for k in ("min_pred_size", "eval_min_bin_n") if k in stored}
    )
    current_sc = current.get("scoring", {})
    if not stored_sc:
        return not any(current_sc.values())  # pre-filter record: only matches "no filtering"
    return all(stored_sc[k] == current_sc.get(k) for k in stored_sc)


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
        if not (
            inference_agrees(stored, fingerprint)
            and selection_agrees(stored, fingerprint)
            and scoring_agrees(stored, fingerprint)
        ):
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
    ap.add_argument(
        "--min-pred-size",
        type=int,
        default=0,
        help="drop predicted objects smaller than N voxels before scoring "
        "(match the project's seg_cell_min_size; GT was filtered with it)",
    )
    ap.add_argument(
        "--cnr-bin-width",
        type=float,
        default=0.0,
        help="fixed CNR bin width for accuracy-vs-CNR figures (e.g. 0.5); 0 = 10 bins over the range",
    )
    ap.add_argument("--eval-min-bin-n", type=int, default=0, help="drop accuracy/IoU bins with fewer than N objects")
    ap.add_argument(
        "--intrinsic-cnr-from",
        default="raw",
        help="condition label whose images define intrinsic CNR (default 'raw'); every "
        "condition's eval then also records intrinsic_cnr on that image so accuracy-vs-CNR is "
        "comparable across conditions. Empty/absent label disables it.",
    )
    args = ap.parse_args(argv)
    # Parse-time, like plot_eval_comparison: a negative bin width makes the
    # binning nonsensical rather than disabled, and both read as "off" at a
    # glance. Zero stays valid for both (filter off / default bin count).
    for flag, value in (("--min-pred-size", args.min_pred_size), ("--cnr-bin-width", args.cnr_bin_width)):
        if value < 0:
            ap.error(f"{flag} must be >= 0, got {value}")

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
        # Accept a PATH as well as a condition label. Resolving only against the
        # conditions in THIS invocation meant that evaluating one condition at a
        # time silently dropped the reference: intrinsic_cnr collapsed onto the
        # per-condition cnr, and the raw-vs-preprocessed CNR curves stopped being
        # comparable -- the whole point of referencing them to a common image.
        as_path = Path(args.intrinsic_cnr_from)
        if as_path.is_dir():
            reference_image_dir = str(as_path)
        else:
            raise SystemExit(
                f"--intrinsic-cnr-from {args.intrinsic_cnr_from!r} is neither one of this run's "
                f"conditions {list(cond_dirs)} nor an existing directory. Pass every condition "
                f"in one invocation, or give the reference image directory as a path. "
                f"Continuing would silently make intrinsic_cnr equal the per-condition cnr and "
                f"the cross-condition CNR comparison invalid."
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
                model_path=model_path,
                image_dir=image_dir,
                masks_dir=args.masks_dir,
                args=args,
                n_stacks=len(pairs),
                pairs=pairs,
            )
            # Decide resume BEFORE touching anything: completed_volume_ap reads
            # the sidecar as it stands, so writing one first would make the
            # fingerprint match itself and mask a genuine input change.
            vol_ap = completed_volume_ap(done_csv, fingerprint, force=args.force)
            if vol_ap is not None:
                print(f"  -> SKIP {name}/{cond}: already evaluated ({done_csv})", flush=True)
                row = {"condition": cond, "model": name, "n_stacks": len(pairs), "resumed": True}
                row.update({f"ap_{k}": v for k, v in vol_ap.items()})
                summary.append(row)
                continue

            # This combination will run. Per-stack reuse of saved predictions is
            # only sound if everything already here came from these exact inputs,
            # so drop anything whose provenance does not check out: a recorded
            # fingerprint that differs (model or images changed), or none at all
            # (predictions from before fingerprinting, of unknown origin).
            sidecar = model_out / "eval_inputs.json"
            try:
                recorded = json.loads(sidecar.read_text())
            except (OSError, ValueError):
                recorded = None
            # Saved predictions survive a SCORING-only change. Applying a size
            # filter or a bin-count minimum does not alter one predicted voxel,
            # so re-inferring for them would waste minutes per stack -- the
            # metrics simply get recomputed from the masks already on disk.
            reusable = recorded is not None and inference_agrees(recorded, fingerprint)
            # This combination is about to run, so any previous completion marker
            # is stale regardless of which branch below applies. Clearing it
            # before the new sidecar is written stops a run interrupted part-way
            # from later being read as complete under the new fingerprint.
            done_csv.unlink(missing_ok=True)
            if reusable and args.force:
                # --force means recompute from scratch. Re-inference only rewrites
                # the stacks THIS run covers, so anything left over would sit
                # beside the new outputs in a directory consumers glob.
                aside = move_masks_aside(model_out)
                extra = f"; previous outputs kept as {', '.join(a.name for a in aside)}" if aside else ""
                print(f"  -> {name}/{cond}: --force, re-inferring everything{extra}", flush=True)
            elif reusable and not scoring_agrees(recorded, fingerprint):
                print(f"  -> {name}/{cond}: scoring changed; re-scoring saved masks (no inference)", flush=True)
            elif not reusable:
                # Untrusted masks are MOVED ASIDE, never deleted. A fingerprint
                # that cannot be matched means "do not trust these", not "destroy
                # them" -- three separate schema changes each wiped hours of
                # finished work before this.
                #
                # Leaving them in place was not safe either: re-inference only
                # overwrites the stacks THIS run covers, so a 10-stack run after a
                # 25-stack one left 15 masks from different inputs in the same
                # directory, and every consumer globs eval_masks/*.tif. Two models'
                # outputs would be read as one condition with nothing to show it.
                why = "inputs changed" if recorded is not None else "provenance unknown"
                aside = move_masks_aside(model_out)
                moved = f"; previous outputs kept as {', '.join(a.name for a in aside)}" if aside else ""
                print(f"  -> {name}/{cond}: re-inferring ({why}){moved}", flush=True)
            sidecar.write_text(json.dumps(fingerprint, indent=2, sort_keys=True))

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
                eval_min_pred_size=args.min_pred_size,
                eval_cnr_bin_width=args.cnr_bin_width,
                # --force means recompute from scratch; reusing a saved mask would
                # make it a no-op for exactly the case it exists to handle.
                eval_reuse_saved_masks=reusable and not args.force,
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
