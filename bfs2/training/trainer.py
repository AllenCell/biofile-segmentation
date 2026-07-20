"""
Fine-tune a Cellpose model from BFS 3D masks.

Pipeline: collect 3D (image, mask) source pairs across projects, split them at the
volume level into train/test, slice each volume into 2D crops, then run
``cellpose.train.train_seg`` on the staged crops and evaluate the held-out test set
with ``cellpose.metrics.average_precision``. The trained model can be plugged back
into BFS segmentation via the custom-model path (``model_nuc``/``model_cyto``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from bfs2.training.class_filter import (
    discover_predictions_csv,
    extract_timepoint,
    load_label_class_map,
    parse_class_rules,
)
from bfs2.training.dataset import SourcePair, collect_pairs, load_pair_volumes
from bfs2.training.sampling import (
    enumerate_candidates,
    materialize_slices,
    parse_class_fraction_rules,
    select_slices,
    write_training_set_csv,
)
from bfs2.training.slicing import write_training_slices
from bfs2.utils.logging_setup import get_logger

logger = get_logger(__name__)


def _resolve_label_class_map(pair: SourcePair, request) -> dict[int, str] | None:
    """Build a label->class map for a source volume from BFS classification results.

    Uses ``request.classification_csv`` when set, otherwise discovers
    ``classification/predictions.csv`` by walking up from the mask. The timepoint is
    parsed from the mask filename. Returns ``None`` (and warns) when no predictions are
    found so class filtering is simply skipped for that volume.
    """
    csv_path = Path(request.classification_csv) if request.classification_csv else None
    if csv_path is None:
        csv_path = discover_predictions_csv(pair.mask_path)
    if csv_path is None or not csv_path.exists():
        logger.warning(
            "Class rules set but no classification predictions found for %s; skipping class filtering for this volume.",
            pair.mask_path,
        )
        return None

    timepoint = extract_timepoint(pair.mask_path.name)
    return load_label_class_map(csv_path, timepoint=timepoint, min_confidence=request.class_min_confidence)


@dataclass
class StagingInfo:
    """Result of preparing 2D training/test staging directories."""

    train_dir: Path
    test_dir: Path
    n_source_volumes: int
    n_train_volumes: int
    n_test_volumes: int
    n_train_slices: int
    n_test_slices: int
    mask_filter: str = "_masks.tif"
    training_set_csv: Path | None = None
    test_pairs: list[SourcePair] = field(default_factory=list)


@dataclass
class TrainOutcome:
    """Result of a fine-tuning run."""

    model_path: Path
    train_losses: list[float] = field(default_factory=list)
    test_losses: list[float] = field(default_factory=list)
    loss_curve_path: Path | None = None
    # Mode-keyed average precision: {"slice"|"volume": {iou_threshold: ap}}.
    eval_metrics: dict[str, dict[str, float]] = field(default_factory=dict)
    volumetric_eval_csv: Path | None = None
    volumetric_plots: list[Path] = field(default_factory=list)


def _split_pairs(pairs: list[SourcePair], test_split: float, seed: int) -> tuple[list[SourcePair], list[SourcePair]]:
    """Split source pairs into (train, test) at the volume level."""
    if not pairs:
        return [], []
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(pairs))
    n_test = int(round(len(pairs) * test_split))
    # Keep at least one training volume; only hold out a test set if >1 volume.
    n_test = min(n_test, len(pairs) - 1) if len(pairs) > 1 else 0
    test_idx = set(order[:n_test].tolist())
    train = [p for i, p in enumerate(pairs) if i not in test_idx]
    test = [p for i, p in enumerate(pairs) if i in test_idx]
    return train, test


def prepare_staging(request, output_root: Path) -> StagingInfo:
    """Collect, split and slice source volumes into train/test staging dirs.

    This step is pure data preparation (no cellpose/GPU) so it can be tested
    independently of model training.
    """
    pairs = collect_pairs(
        dataset_dirs=list(request.dataset_dirs),
        compartment=request.compartment,
        mask_suffix=request.mask_suffix,
        image_suffix=request.image_suffix,
        nuclei_suffix=request.nuclei_suffix,
        cell_suffix=request.cell_suffix,
        recursive=request.recursive,
    )
    if not pairs:
        raise ValueError(
            f"No (image, mask) pairs found in {[str(d) for d in request.dataset_dirs]}. "
            f"Check mask_suffix={request.mask_suffix!r} and image suffixes."
        )

    train_pairs, test_pairs = _split_pairs(pairs, request.test_split, request.seed)

    train_dir = output_root / "train"
    test_dir = output_root / "test"

    skip_rules = parse_class_rules(request.skip_class_rules)
    boost_rules = parse_class_rules(request.boost_class_rules)
    class_fraction_rules = parse_class_fraction_rules(request.class_fraction_rules)
    use_classes = bool(skip_rules or boost_rules or class_fraction_rules)

    def _volumes(src_pairs: list[SourcePair]):
        for p in src_pairs:
            image, mask = load_pair_volumes(p, request.compartment)
            name = f"{p.dataset_dir.name}_{p.stem}" if p.dataset_dir else p.stem
            label_class_map = _resolve_label_class_map(p, request) if use_classes else None
            yield name, image, mask, label_class_map

    # Train set: global stratified sampling -> the training_set.csv record.
    candidates = enumerate_candidates(
        _volumes(train_pairs),
        planes=tuple(request.planes),
        anisotropy=request.anisotropy,
        min_objects_per_slice=request.min_objects_per_slice,
        max_objects_per_slice=request.max_objects_per_slice,
        skip_rules=skip_rules,
        boost_rules=boost_rules,
    )
    selected = select_slices(
        candidates,
        total_slices=request.total_slices,
        frac_xy=request.frac_xy,
        frac_yz=request.frac_yz,
        frac_xz=request.frac_xz,
        class_fraction_rules=class_fraction_rules,
        seed=request.seed,
    )
    n_train_slices = materialize_slices(
        _volumes(train_pairs),
        selected,
        train_dir,
        anisotropy=request.anisotropy,
        crop_size=request.crop_size,
        seed=request.seed,
    )
    training_set_csv = write_training_set_csv(selected, output_root / "training_set.csv", split="train")
    n_test_slices = 0
    if test_pairs:
        n_test_slices = write_training_slices(
            _volumes(test_pairs),
            test_dir,
            planes=tuple(request.planes),
            anisotropy=request.anisotropy,
            crop_size=request.crop_size,
            nimg_per_volume=request.nimg_per_volume,
            min_objects_per_slice=request.min_objects_per_slice,
            max_objects_per_slice=request.max_objects_per_slice,
            skip_rules=skip_rules,
            boost_rules=boost_rules,
            seed=request.seed + 1,
        )

    return StagingInfo(
        train_dir=train_dir,
        test_dir=test_dir if test_pairs else train_dir,
        n_source_volumes=len(pairs),
        n_train_volumes=len(train_pairs),
        n_test_volumes=len(test_pairs),
        n_train_slices=n_train_slices,
        n_test_slices=n_test_slices,
        training_set_csv=training_set_csv,
        test_pairs=test_pairs,
    )


def _plot_loss_curve(train_losses: list[float], test_losses: list[float], out_path: Path) -> Path | None:
    """Render a train/test loss curve PNG. Returns the path, or None on failure."""
    try:  # pragma: no cover - plotting is environment-dependent
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(range(1, len(train_losses) + 1), train_losses, label="train")
        if test_losses:
            ax.plot(range(1, len(test_losses) + 1), test_losses, label="test")
        ax.set_xlabel("epoch")
        ax.set_ylabel("loss")
        ax.set_title("Cellpose fine-tuning loss")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_path, dpi=120)
        plt.close(fig)
        return out_path
    except Exception as e:  # pragma: no cover
        logger.warning("Could not render loss curve: %s", e)
        return None


def _average_precision(
    model, test_data, test_labels, thresholds: tuple[float, ...]
) -> dict[str, float]:  # pragma: no cover - requires cellpose + GPU
    """Run the model on held-out test slices and compute mean AP@IoU."""
    from cellpose import metrics

    if not test_data:
        return {}
    preds = model.eval(test_data, channel_axis=None)[0]
    ap = np.asarray(metrics.average_precision(test_labels, preds, threshold=list(thresholds))[0])
    means = ap.mean(axis=0) if ap.ndim == 2 else ap
    return {str(t): float(m) for t, m in zip(thresholds, np.atleast_1d(means))}


def finetune(
    request, staging: StagingInfo, output_root: Path
) -> TrainOutcome:  # pragma: no cover - requires cellpose + GPU
    """Run cellpose fine-tuning on staged slices and evaluate the test set."""
    from cellpose import io, models, train

    model = models.CellposeModel(gpu=request.use_gpu, pretrained_model=request.base_model)

    train_out = io.load_train_test_data(str(staging.train_dir), mask_filter=staging.mask_filter)
    train_data, train_labels = train_out[0], train_out[1]

    # Load the held-out split once: it feeds both the loss curve and AP evaluation.
    test_data: list = []
    test_labels: list = []
    if staging.n_test_slices > 0:
        test_out = io.load_train_test_data(str(staging.test_dir), mask_filter=staging.mask_filter)
        test_data, test_labels = test_out[0], test_out[1]

    models_dir = output_root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    model_path, train_losses, test_losses = train.train_seg(
        model.net,
        train_data=train_data,
        train_labels=train_labels,
        test_data=test_data or None,
        test_labels=test_labels or None,
        channel_axis=None,
        batch_size=request.batch_size,
        n_epochs=request.n_epochs,
        learning_rate=request.learning_rate,
        weight_decay=request.weight_decay,
        nimg_per_epoch=max(2, len(train_data)),
        save_path=str(models_dir),
        model_name=request.model_name,
    )

    train_losses = [float(x) for x in np.atleast_1d(train_losses)]
    test_losses = [float(x) for x in np.atleast_1d(test_losses)] if test_losses is not None else []

    loss_curve_path = _plot_loss_curve(train_losses, test_losses, output_root / "loss_curve.png")

    thresholds = tuple(request.eval_iou_thresholds)
    eval_metrics: dict[str, dict[str, float]] = {}
    eval_mode = getattr(request, "eval_mode", "slice")
    if eval_mode in ("slice", "both"):
        slice_ap = _average_precision(model, test_data, test_labels, thresholds)
        if slice_ap:
            eval_metrics["slice"] = slice_ap

    volumetric_eval_csv: Path | None = None
    volumetric_plots: list[Path] = []
    if eval_mode in ("volume", "both") and staging.test_pairs:
        vol_ap, volumetric_eval_csv, volumetric_plots = _volumetric_eval(model, request, staging, output_root)
        if vol_ap:
            eval_metrics["volume"] = vol_ap

    return TrainOutcome(
        model_path=Path(model_path),
        train_losses=train_losses,
        test_losses=test_losses,
        loss_curve_path=loss_curve_path,
        eval_metrics=eval_metrics,
        volumetric_eval_csv=volumetric_eval_csv,
        volumetric_plots=volumetric_plots,
    )


def _volumetric_eval(
    model, request, staging: StagingInfo, output_root: Path
) -> tuple[dict[str, float], Path | None, list[Path]]:  # pragma: no cover - requires cellpose + GPU
    """Run 3D inference on held-out whole volumes; record per-object depth/CNR accuracy."""
    from cellpose import metrics

    from bfs2.training.dataset import load_pair_volumes
    from bfs2.training.volumetric_eval import (
        per_object_eval,
        plot_accuracy_vs,
        write_volumetric_object_eval_csv,
    )

    thresholds = list(request.eval_iou_thresholds)
    gt_list: list[np.ndarray] = []
    pred_list: list[np.ndarray] = []
    per_object_frames = []

    for pair in staging.test_pairs:
        image, mask = load_pair_volumes(pair, request.compartment)
        channel_axis = 1 if image.ndim == 4 else None
        pred = model.eval(image, do_3D=True, z_axis=0, channel_axis=channel_axis, anisotropy=request.anisotropy)[0]
        intensity = image[:, 0] if image.ndim == 4 else image
        name = f"{pair.dataset_dir.name}_{pair.stem}" if pair.dataset_dir else pair.stem
        gt_list.append(mask)
        pred_list.append(np.asarray(pred))
        per_object_frames.append(
            per_object_eval(mask, np.asarray(pred), intensity, iou_threshold=thresholds[0], volume=name)
        )

    ap = np.asarray(metrics.average_precision(gt_list, pred_list, threshold=thresholds)[0])
    means = ap.mean(axis=0) if ap.ndim == 2 else ap
    vol_ap = {str(t): float(m) for t, m in zip(thresholds, np.atleast_1d(means))}

    import pandas as pd

    obj_df = pd.concat(per_object_frames, ignore_index=True) if per_object_frames else pd.DataFrame()
    csv_path = None
    plots: list[Path] = []
    if not obj_df.empty:
        csv_path = write_volumetric_object_eval_csv(obj_df, output_root / "volumetric_object_eval.csv")
        z_plot = plot_accuracy_vs(
            obj_df, "z_centroid", output_root / "accuracy_vs_zcentroid.png", xlabel="z-centroid (slice)"
        )
        cnr_plot = plot_accuracy_vs(obj_df, "cnr", output_root / "accuracy_vs_cnr.png", xlabel="CNR")
        plots = [p for p in (z_plot, cnr_plot) if p]

    return vol_ap, csv_path, plots
