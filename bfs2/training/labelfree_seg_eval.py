"""
Segmentation-based held-out evaluation for label-free (brightfield -> fluorescence) models.

Regression metrics (PSNR/SSIM/Pearson, see ``labelfree_eval.py``) say how close the
predicted fluorescence is pixel-wise, but the prediction's real job is to feed downstream
segmentation. This module measures that directly: it runs the fine-tuned label-free model
on brightfield to synthesize the nuclei channel, segments that synthetic channel with the
*same* Cellpose model the project uses on real fluorescence, then matches the predicted
objects against the existing ground-truth nuclei masks (produced by segmenting the real
fluorescence). The result is the same object-detection accuracy axes reported for
fine-tuned Cellpose models, so a label-free model is benchmarked on equal footing:

  - average precision vs IoU threshold      (``accuracy_vs_iou.csv``)
  - detection accuracy vs object depth       (z-centroid in micrometers)
  - detection accuracy vs contrast-to-noise  (CNR)

The depth/CNR axes are written long-form (``row,condition,model,x,y``) to match the
reference ``accuracy_vs_depth_and_cnr_*.csv`` schema so label-free and Cellpose curves can
be overlaid by the same plotting code.

The dataframe/CSV builders are pure (numpy/pandas) and unit-tested; the Cellpose +
label-free inference orchestration is GPU-only and marked no-cover.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from bfs2.training.volumetric_eval import (
    accuracy_by_bins,
    per_object_eval,
    plot_accuracy_vs,
    plot_accuracy_vs_by_class,
    plot_pearson_vs_by_class,
    plot_recall_vs_iou_by_class,
    write_volumetric_object_eval_csv,
)
from bfs2.utils.logging_setup import get_logger

if TYPE_CHECKING:
    from bfs2.training.class_filter import ObjectClassLut

logger = get_logger(__name__)

# IoU thresholds for the AP-vs-IoU sweep (mirrors the Cellpose fine-tune reference grid).
DEFAULT_IOU_THRESHOLDS: tuple[float, ...] = (0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9)

# Standard mitotic sub-phases. A fine-grained classifier emits these instead of a single coarse
# "mitotic" label, so the per-class eval also pools them into one aggregate "mitotic" row -- then
# mitotic recall (and the sweep's --rank-by=mitotic_recall) reads the same for coarse and
# fine-grained classifiers. Names are lower-cased before matching.
MITOTIC_PHASE_CLASSES: frozenset[str] = frozenset({"prophase", "prometaphase", "metaphase", "anaphase", "telophase"})


def _mitotic_phase_subset(df: pd.DataFrame) -> pd.DataFrame | None:
    """Rows to pool into an aggregate ``"mitotic"`` class, or None when no aggregation is needed.

    Returns the fine-grained mitotic-phase rows (``gt_class`` in :data:`MITOTIC_PHASE_CLASSES`)
    when the table has phases but NOT an existing coarse ``"mitotic"`` class -- so a coarse
    classifier (which already reports ``"mitotic"``) is left untouched and never double-counted,
    while a fine-grained one gains the rolled-up bucket. None when neither applies.
    """
    if df is None or df.empty or "gt_class" not in df.columns:
        return None
    lc = df["gt_class"].astype(str).str.lower()  # match case-insensitively ("Prophase", "Mitotic")
    if "mitotic" in set(lc):
        return None  # coarse classifier already emits the aggregate
    subset = df[lc.isin(MITOTIC_PHASE_CLASSES)]
    return subset if not subset.empty else None


# Cap voxels used for the histogram/percentile sample so range estimation stays fast on
# full 3D volumes (hundreds of millions of voxels); subsampling is numerically fine here.
_RESCALE_SAMPLE_CAP = 8_000_000


def compute_uint16_rescale_range(
    volume: np.ndarray,
    *,
    max_percentile: float = 99.0,
    mode_offset_bins: int = 0,
    bins: int = 256,
) -> tuple[float, float]:
    """Pick constant (out_min, out_max) float thresholds for float32 -> uint16 rescaling.

    Mirrors the GUI label-free inference histogram step: ``out_min`` is the modal intensity
    (the noise floor / camera-offset peak) optionally nudged by ``mode_offset_bins``
    histogram bins, and ``out_max`` is an upper percentile (90-99.9) of the signal. Sample
    these once on a representative volume and reuse the same constants across the dataset so
    the contrast stretch ratio is fixed. Returns ``(out_min, out_max)`` with ``out_max``
    guaranteed strictly greater than ``out_min``.
    """
    flat = np.asarray(volume, dtype=np.float64).ravel()
    if flat.size > _RESCALE_SAMPLE_CAP:
        flat = flat[:: flat.size // _RESCALE_SAMPLE_CAP]

    hist, edges = np.histogram(flat, bins=bins)
    mode_idx = int(np.argmax(hist))
    bin_width = float(edges[1] - edges[0]) if len(edges) > 1 else 0.0
    out_min = float((edges[mode_idx] + edges[mode_idx + 1]) / 2.0) + mode_offset_bins * bin_width
    out_max = float(np.percentile(flat, max_percentile))
    if out_max - out_min < 1e-8:
        out_max = out_min + max(bin_width, 1e-6)
    return out_min, out_max


@dataclass
class LFSegEvalOutcome:
    """Artifacts produced by the label-free segmentation eval."""

    accuracy_vs_iou_csv: Path | None = None
    depth_cnr_csv: Path | None = None
    depth_cnr_by_class_csv: Path | None = None
    object_eval_csv: Path | None = None
    class_recall_csv: Path | None = None
    prediction_dir: Path | None = None
    plots: list[Path] = field(default_factory=list)
    # {iou_threshold: mean average precision across volumes}
    ap_by_threshold: dict[float, float] = field(default_factory=dict)
    # {gt_class: {iou_threshold: recall}} when a classifier LUT was supplied (else empty).
    recall_by_class: dict[str, dict[float, float]] = field(default_factory=dict)
    n_volumes: int = 0
    # Constant float32->uint16 stretch thresholds used for the predicted stacks.
    out_min: float | None = None
    out_max: float | None = None


# --------------------------------------------------------------------------------------
# Pure builders (unit-tested)
# --------------------------------------------------------------------------------------
def build_accuracy_vs_iou_rows(ap_by_threshold: dict[float, float], *, model: str, condition: str) -> pd.DataFrame:
    """Tidy ``model,condition,iou_threshold,average_precision`` rows.

    Matches the reference ``raw_vs_preprocessed_4model_eval.csv`` schema so label-free AP
    curves stack with the Cellpose ones.
    """
    rows = [
        {
            "model": model,
            "condition": condition,
            "iou_threshold": float(t),
            "average_precision": float(ap),
        }
        for t, ap in sorted(ap_by_threshold.items())
    ]
    return pd.DataFrame(rows, columns=["model", "condition", "iou_threshold", "average_precision"])


def build_class_recall_vs_iou_rows(
    obj_df: pd.DataFrame,
    iou_thresholds,
    *,
    model: str,
    condition: str,
) -> pd.DataFrame:
    """Per-phenotype-class recall vs IoU from a per-object eval table.

    ``recall(class, t)`` = fraction of that class's gold objects whose best-matched predicted
    object reaches IoU >= ``t``. Reuses the ``best_iou`` already computed per gold object by
    ``match_objects_3d`` (a gold object is "recovered" at ``t`` when its single best predicted
    overlap clears ``t``), so this is recall only -- no precision, which is undefined on a
    subset since predicted objects carry no phenotype label. This is the metric for "does the
    label-free model reconstruct MITOTIC nuclei", which the class-blind global AP barely moves
    because mitotics are rare.

    Objects with an empty ``gt_class`` (no classifier row) are pooled under ``"unlabeled"``.
    Returns tidy ``model,condition,gt_class,iou_threshold,recall,n_objects`` rows; empty when
    ``obj_df`` lacks a ``gt_class``/``best_iou`` column (no classifier LUT was supplied).
    """
    cols = ["model", "condition", "gt_class", "iou_threshold", "recall", "n_objects"]
    if obj_df is None or obj_df.empty or "gt_class" not in obj_df.columns or "best_iou" not in obj_df.columns:
        return pd.DataFrame(columns=cols)

    df = obj_df.copy()
    df["gt_class"] = df["gt_class"].replace("", "unlabeled").fillna("unlabeled")

    def _recall_rows(grp: pd.DataFrame, gt_class: str) -> list[dict]:
        ious = grp["best_iou"].to_numpy(dtype=float)
        n = int(len(ious))
        return [
            {
                "model": model,
                "condition": condition,
                "gt_class": gt_class,
                "iou_threshold": float(t),
                "recall": float((ious >= float(t)).mean()) if n else float("nan"),
                "n_objects": n,
            }
            for t in sorted(iou_thresholds)
        ]

    rows = []
    for cls, grp in df.groupby("gt_class"):
        rows += _recall_rows(grp, str(cls))
    # Roll fine-grained mitotic phases up into one "mitotic" bucket (no-op for a coarse classifier
    # that already reports "mitotic"), so mitotic recall reads the same regardless of granularity.
    mito = _mitotic_phase_subset(df)
    if mito is not None:
        rows += _recall_rows(mito, "mitotic")
    return pd.DataFrame(rows, columns=cols)


def write_class_recall_vs_iou_csv(df: pd.DataFrame, path: Path) -> Path:
    """Write the per-class recall-vs-IoU table (see :func:`build_class_recall_vs_iou_rows`)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, lineterminator="\n")
    return path


def build_depth_cnr_rows(
    obj_df: pd.DataFrame,
    *,
    model: str,
    condition: str,
    voxel_z_um: float,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Long-form ``row,condition,model,x,y`` accuracy-vs-depth and accuracy-vs-CNR rows.

    ``row`` is ``accuracy_vs_z_centroid_um`` or ``accuracy_vs_cnr``; ``x`` is the bin
    center (depth in micrometers, or CNR) and ``y`` is the fraction of objects matched in
    that bin. Mirrors the reference ``accuracy_vs_depth_and_cnr_*.csv`` schema.
    """
    columns = ["row", "condition", "model", "x", "y"]
    if obj_df is None or obj_df.empty:
        return pd.DataFrame(columns=columns)

    df = obj_df.copy()
    rows: list[dict] = []

    if "z_centroid" in df.columns:
        df["z_centroid_um"] = df["z_centroid"].astype(float) * float(voxel_z_um)
        for _, r in accuracy_by_bins(df, "z_centroid_um", n_bins=n_bins).iterrows():
            rows.append(
                {
                    "row": "accuracy_vs_z_centroid_um",
                    "condition": condition,
                    "model": model,
                    "x": float(r["bin_center"]),
                    "y": float(r["accuracy"]),
                }
            )

    if "cnr" in df.columns:
        for _, r in accuracy_by_bins(df, "cnr", n_bins=n_bins).iterrows():
            rows.append(
                {
                    "row": "accuracy_vs_cnr",
                    "condition": condition,
                    "model": model,
                    "x": float(r["bin_center"]),
                    "y": float(r["accuracy"]),
                }
            )

    return pd.DataFrame(rows, columns=columns)


def build_depth_cnr_by_class_rows(
    obj_df: pd.DataFrame,
    *,
    model: str,
    condition: str,
    voxel_z_um: float,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Per-phenotype-class accuracy-vs-depth and accuracy-vs-CNR rows.

    Same long-form schema as :func:`build_depth_cnr_rows` plus a ``gt_class`` column, with one
    accuracy curve per class. This is the phenotype split the aggregate curves hide: mitotic and
    apoptotic accuracy drops with depth/low-CNR and drags the pooled curve down, obscuring that
    the dominant **interphase** population stays accurate. The base (all-class) curves are still
    written separately; this only adds the per-class breakdown and only when a classifier LUT
    tagged the objects. Returns empty (right columns) when ``obj_df`` lacks a ``gt_class`` column.
    """
    columns = ["row", "condition", "model", "gt_class", "x", "y"]
    if obj_df is None or obj_df.empty or "gt_class" not in obj_df.columns:
        return pd.DataFrame(columns=columns)

    df = obj_df.copy()
    df["gt_class"] = df["gt_class"].replace("", "unlabeled").fillna("unlabeled")
    if "z_centroid" in df.columns:
        df["z_centroid_um"] = df["z_centroid"].astype(float) * float(voxel_z_um)

    def _curve_rows(grp: pd.DataFrame, gt_class: str) -> list[dict]:
        out: list[dict] = []
        for metric, label in (("z_centroid_um", "accuracy_vs_z_centroid_um"), ("cnr", "accuracy_vs_cnr")):
            if metric not in grp.columns:
                continue
            for _, r in accuracy_by_bins(grp, metric, n_bins=n_bins).iterrows():
                out.append(
                    {
                        "row": label,
                        "condition": condition,
                        "model": model,
                        "gt_class": gt_class,
                        "x": float(r["bin_center"]),
                        "y": float(r["accuracy"]),
                    }
                )
        return out

    rows: list[dict] = []
    for cls, grp in df.groupby("gt_class"):
        rows += _curve_rows(grp, str(cls))
    # Aggregate mitotic-phase curves into one "mitotic" curve (no-op for a coarse classifier).
    mito = _mitotic_phase_subset(df)
    if mito is not None:
        rows += _curve_rows(mito, "mitotic")
    return pd.DataFrame(rows, columns=columns)


def write_depth_cnr_by_class_csv(df: pd.DataFrame, path: Path) -> Path:
    """Write the per-class accuracy-vs-depth/CNR table (see :func:`build_depth_cnr_by_class_rows`)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, lineterminator="\n")
    return path


def write_accuracy_vs_iou_csv(df: pd.DataFrame, path: Path) -> Path:
    """Write the AP-vs-IoU-threshold record CSV (LF line endings)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, lineterminator="\n")
    logger.info("Wrote label-free accuracy-vs-IoU to %s", path)
    return path


def write_depth_cnr_csv(df: pd.DataFrame, path: Path) -> Path:
    """Write the long-form accuracy-vs-depth/CNR record CSV (LF line endings)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, lineterminator="\n")
    logger.info("Wrote label-free accuracy-vs-depth/CNR to %s", path)
    return path


def resolve_gold_mask_path(target_path: Path, project_dir: Path, compartment: str = "nuclei") -> Path | None:
    """Locate the full-volume ground-truth mask for a fluorescence ``target_path``.

    BFS writes the segment-stage mask next to the scene in
    ``<project>/segmented/<correction>_3d_flows/<scene>/<stem>_cp_masks.tif`` — a
    full-resolution label volume the same shape as the fluorescence target. The
    ``<correction>`` folder and ``<scene>`` are read back off ``target_path``
    (``.../preprocessed/<correction>/<scene>/<stem>.tif``); the channel embedded in the
    stem already identifies the compartment (e.g. ``_C1_`` = nuclei). Falls back to
    ``Training/Masks/<stem>_cp_masks.tif`` then returns None if nothing matches.

    NB: the sibling ``PreprocessCrops/*_masks_preprocessed.tif`` is a *downsampled* working
    crop (different shape) and must NOT be used for object matching.
    """
    target_path = Path(target_path)
    scene = target_path.parent.name
    correction = target_path.parent.parent.name
    project_dir = Path(project_dir)

    candidates = [
        project_dir / "segmented" / f"{correction}_3d_flows" / scene / f"{target_path.stem}_cp_masks.tif",
        project_dir / "Training" / "Masks" / f"{target_path.stem}_cp_masks.tif",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate

    scene_dir = project_dir / "segmented" / f"{correction}_3d_flows" / scene
    if scene_dir.is_dir():
        matches = sorted(scene_dir.glob(f"{target_path.stem}*cp_masks.tif"))
        if matches:
            return matches[0]
    return None


def remap_pairs_to_gold_source(test_pairs, gold_pairs):
    """Point each test pair's gold/intensity target at the matching gold-source target (by stem).

    For a fair raw-vs-preprocessed comparison the held-out models must be scored against ONE
    fixed gold (the fully-denoised segmentation) and its intensity reference, regardless of
    which fluorescence source they were trained on. This swaps each test pair's ``target_path``
    to the gold-source (e.g. preprocessed) target with the same ``stem`` while keeping the
    brightfield ``input_path`` (prediction is always from brightfield). Pairs with no gold-source
    match are dropped -- they cannot be scored against the requested gold.

    Returns ``(remapped_pairs, n_dropped)``.
    """
    from dataclasses import replace

    gold_by_stem = {p.stem: p for p in gold_pairs}
    remapped, dropped = [], 0
    for p in test_pairs:
        gold = gold_by_stem.get(p.stem)
        if gold is None:
            dropped += 1
            continue
        remapped.append(replace(p, target_path=gold.target_path))
    return remapped, dropped


# --------------------------------------------------------------------------------------
# GPU orchestration (no-cover: needs torch + cellpose + GPU)
# --------------------------------------------------------------------------------------
_CHANNEL_TOKEN_RE = re.compile(r"(_C)(\d+)(_)", re.IGNORECASE)


def sibling_channel_path(path: Path, channel_index: int) -> Path:
    """Return the sibling file for ``channel_index`` next to ``path`` (same scene/timepoint).

    Swaps the ``_C<n>_`` channel token in the stem, e.g. a cyto target ``..._C0_T0001.tif`` ->
    the nuclei sibling ``..._C1_T0001.tif`` in the same directory. Raises if ``path`` has no
    ``_C<n>_`` token (the label-free file naming always carries one). Pure/testable.
    """
    path = Path(path)
    new_name, n = _CHANNEL_TOKEN_RE.subn(lambda m: f"{m.group(1)}{channel_index}{m.group(3)}", path.name, count=1)
    if n == 0:
        raise ValueError(f"No _C<n>_ channel token in {path.name!r}; cannot resolve the sibling channel.")
    return path.with_name(new_name)


def segment_downsampled(
    volumes: Sequence[np.ndarray],
    downsample: int,
    segment: Callable[[list[np.ndarray]], np.ndarray],
) -> np.ndarray:
    """Run ``segment`` at the segment stage's working resolution and return full-resolution masks.

    Each ``(Z,Y,X)`` volume is downsampled by ``downsample`` with the stage's own
    ``resize_volume`` (edge-padded integer slicing), ``segment`` receives the downsampled list,
    and its masks are upsampled back to the first volume's shape with ``upsample_masks``
    (nearest-neighbour, label-preserving) -- the exact round trip that produced the gold masks.
    ``downsample == 1`` is a plain pass-through.
    """
    from bfs2.segmentation.orchestrator import resize_volume, upsample_masks

    full_shape = tuple(volumes[0].shape)
    if downsample <= 1:
        return np.asarray(segment(list(volumes)))
    small = [resize_volume(np.asarray(v), downsample) for v in volumes]
    masks = np.asarray(segment(small))
    return np.asarray(upsample_masks(masks, full_shape, downsample))


def _segment_masks(
    seg_model,
    volumes,
    *,
    anisotropy,
    min_size,
    downsample=1,
    channel_axis=None,
    gpu_device=None,
    cellpose_kwargs=None,
):  # pragma: no cover - GPU
    """Segment one ``(Z,Y,X)`` volume (nuclei) or a ``[cyto, nuclei]`` pair (cell) with a Cellpose model.

    Mirrors the segment stage: volumes are downsampled by ``downsample`` before inference and the
    masks upsampled after; a pair is composited with ``create_composite_image`` (``channel_axis=1``)
    the way cyto inference runs on the real channels; ``cellpose_kwargs`` carries the project's
    thresholds / flow smoothing / niter / normalize / batch_size (see ``cellpose_eval_kwargs``).
    """
    from bfs2.segmentation.cellpose_wrapper import eval_3d_flows

    def _run(small: list[np.ndarray]) -> np.ndarray:
        if len(small) == 2:
            from bfs2.segmentation.channel_utils import create_composite_image

            volume = create_composite_image(small[1], small[0])  # (Z, 2, Y, X): cyto ch0, nuclei ch1
        else:
            volume = small[0]
        masks, _flows, _styles = eval_3d_flows(
            seg_model,
            np.asarray(volume),
            anisotropy=anisotropy,
            min_size=min_size,
            channel_axis=channel_axis,
            gpu_device=gpu_device,
            return_flows=False,
            **(cellpose_kwargs or {}),
        )
        return np.asarray(masks)

    return segment_downsampled(volumes, downsample, _run)


def run_labelfree_segmentation_eval(  # pragma: no cover - requires torch + cellpose + GPU
    model_dir: Path,
    test_pairs,
    *,
    seg_model,
    project_dir: Path,
    device,
    ckpt_path: Path | None = None,
    output_root: Path,
    model_name: str,
    condition: str,
    voxel_z_um: float,
    compartment: str = "nuclei",
    voxel_xy_um: float = 0.15,
    roi_size: tuple[int, int, int] | None = None,
    overlap: float = 0.25,
    sw_batch_size: int = 4,
    use_amp: bool = True,
    anisotropy: float = 1.0,
    min_size: int = 1000,
    gpu_device: int | None = None,
    iou_thresholds: tuple[float, ...] = DEFAULT_IOU_THRESHOLDS,
    n_bins: int = 10,
    save_predictions: bool = True,
    save_masks: bool = True,
    save_float32_predictions: bool = False,
    out_min: float | None = None,
    out_max: float | None = None,
    out_max_percentile: float = 99.0,
    out_min_mode_offset_bins: int = 0,
    class_lut: ObjectClassLut | None = None,
    skip_classes: set[str] | None = None,
    cell_composite: bool = False,
    composite_required: bool = False,
    nuclei_channel_index: int = 1,
    downsample: int = 1,
    cellpose_kwargs: dict[str, Any] | None = None,
    temporal_context: int = 0,
) -> LFSegEvalOutcome:
    """Synthesize nuclei from brightfield, segment, and benchmark vs ground-truth masks.

    Reuses BFS's production label-free inference (``LabelFreePredictor``, pointed at the
    freshly-trained ``model_dir`` = ``config.yaml`` + a ``*.ckpt``) to synthesize the
    nuclei channel from brightfield, then segments it with ``seg_model`` (the project's
    Cellpose nuclei model) exactly as the segment stage would. Predicted objects are matched
    against the existing ground-truth mask (resolved via :func:`resolve_gold_mask_path`);
    CNR uses the *real* fluorescence target as the intrinsic-contrast reference. Writes the
    AP-vs-IoU, depth/CNR, and per-object CSVs plus accuracy plots into ``output_root``.
    Pairs with no resolvable gold mask are skipped.

    The float32 model output is rescaled to uint16 (what the segment stage consumes) with a
    fixed contrast stretch, mirroring the GUI label-free inference tab: ``out_min`` defaults
    to the modal noise floor (optionally nudged by ``out_min_mode_offset_bins``) and
    ``out_max`` to ``out_max_percentile``. When either is None they are sampled ONCE off the
    first volume and held constant across the dataset (so the stretch ratio is fixed); pass
    explicit ``out_min``/``out_max`` to fix them yourself. See
    :func:`compute_uint16_rescale_range`.
    """
    import tifffile
    from cellpose import metrics

    from bfs2.preprocessing.label_free_prediction import LabelFreePredictor, _find_checkpoint_file
    from bfs2.preprocessing.label_free_temporal import stack_frames
    from bfs2.training.labelfree_trainer import _load_volume

    if not test_pairs:
        return LFSegEvalOutcome()

    output_root = Path(output_root)
    prediction_dir = output_root / "predictions"
    if save_predictions or save_masks:
        prediction_dir.mkdir(parents=True, exist_ok=True)

    model_dir = Path(model_dir)
    if ckpt_path:
        resolved_ckpt = Path(ckpt_path)
    else:
        # The trainer stamps the run + best epoch into the filename, so there is no fixed name
        # to hardcode here; reuse the same discovery the preprocessing path uses (it accepts a
        # stamped name and legacy model.ckpt alike).
        found = _find_checkpoint_file(model_dir)
        if found is None:
            raise FileNotFoundError(
                f"No model checkpoint found in {model_dir}. Expected a '*.ckpt' written by the "
                f"label-free trainer (e.g. '{model_dir.name}_epoch090.ckpt'), or pass ckpt_path "
                f"explicitly."
            )
        resolved_ckpt = found
    predictor = LabelFreePredictor(
        config_path=model_dir / "config.yaml",
        ckpt_path=resolved_ckpt,
        device=device,
        roi_size_override=list(roi_size) if roi_size else None,
        overlap=overlap,
        sw_batch_size=sw_batch_size,
        use_amp=use_amp,
        temporal_context=temporal_context,
    )

    gt_list: list[np.ndarray] = []
    pred_mask_list: list[np.ndarray] = []
    per_object_frames: list[pd.DataFrame] = []
    shape_rows_all: list[dict] = []
    eff_out_min, eff_out_max = out_min, out_max  # filled from the first volume if None

    try:
        for pair in test_pairs:
            # Resolve gold from the pair's OWN project, not the single passed project_dir. In a
            # pooled multi-plate run the held-out set spans plates; using one plate's segmented/
            # dir for all pairs silently skips every other plate's volumes (their masks live under
            # their own project), shrinking the eval to a couple of same-plate volumes. Each pair
            # carries its source project in dataset_dir.
            pair_project = getattr(pair, "dataset_dir", None) or project_dir
            gold_path = resolve_gold_mask_path(pair.target_path, pair_project, compartment)
            if gold_path is None:
                logger.warning("No ground-truth mask found for %s; skipping in seg eval.", pair.stem)
                continue

            # Brightfield -> predicted nuclei (float32) via the production label-free path; with
            # temporal context the frames t-k..t+k, oldest first.
            brightfield = (
                stack_frames([_load_volume(p) for p in pair.context_paths], [p.name for p in pair.context_paths])
                if pair.context_paths
                else _load_volume(pair.input_path)
            )
            pred_float = predictor.predict(brightfield, return_float=True)

            # Fix the contrast stretch on the first volume, then reuse (constant for dataset).
            if eff_out_min is None or eff_out_max is None:
                eff_out_min, eff_out_max = compute_uint16_rescale_range(
                    pred_float,
                    max_percentile=out_max_percentile,
                    mode_offset_bins=out_min_mode_offset_bins,
                )
                logger.info(
                    "Label-free uint16 rescale range (constant): out_min=%.4f out_max=%.4f", eff_out_min, eff_out_max
                )

            pred_fl = LabelFreePredictor.rescale_float_to_uint16(pred_float, eff_out_min, eff_out_max)
            # Every write below is compressed: a sweep arm emits one prediction + one mask per
            # held-out stack and these were shipping raw (3.7 GB per arm). Measured on a
            # 274x621x724 stack: the uint16 prediction 246 -> 158 MB (1.6x) and the int32 mask
            # 493 -> 1.9 MB (257x, it is mostly-zero label runs), both in ~0.2 s. zstd, which is
            # what the downstream viewers and the F: archive expect (imagecodecs is installed).
            if save_predictions:
                tifffile.imwrite(prediction_dir / f"{pair.stem}_pred_{compartment}.tif", pred_fl, compression="zstd")
            if save_float32_predictions:
                tifffile.imwrite(
                    prediction_dir / f"{pair.stem}_pred_{compartment}_float32.tif",
                    pred_float.astype(np.float32),
                    compression="zstd",
                )

            # Cell gold masks were made from a 2-channel composite (real nuclei + real cyto), so
            # segmenting the single predicted cyto channel underscores the cell model and is not
            # apples-to-apples. When cell_composite is on, rebuild the SAME composite the segment
            # stage used -- real nuclei sibling + predicted cyto -- so only the cyto channel is the
            # label-free prediction (isolating what this model actually produces), matching the gold.
            use_composite = cell_composite and compartment == "cell"
            if use_composite:
                nuclei_path = sibling_channel_path(pair.target_path, nuclei_channel_index)
                if not nuclei_path.exists():
                    if composite_required:
                        # The Cellpose model was TensorRT-compiled for the 2-channel composite; a
                        # 1-channel volume would fail with "Static dimension mismatch" and take the
                        # whole eval down with it. Skip the pair instead.
                        logger.warning(
                            "Cell composite eval: no nuclei sibling %s for %s and the segmentation "
                            "engine is fixed at two channels; skipping this volume.",
                            nuclei_path.name,
                            pair.stem,
                        )
                        continue
                    logger.warning(
                        "Cell composite eval: no nuclei sibling %s for %s; falling back to single-channel.",
                        nuclei_path.name,
                        pair.stem,
                    )
                    use_composite = False
            if use_composite:
                nuclei_fl = _load_volume(nuclei_path).astype(pred_fl.dtype)
                pred_masks = _segment_masks(
                    seg_model,
                    [pred_fl, nuclei_fl],
                    anisotropy=anisotropy,
                    min_size=min_size,
                    downsample=downsample,
                    channel_axis=1,
                    gpu_device=gpu_device,
                    cellpose_kwargs=cellpose_kwargs,
                )
            else:
                pred_masks = _segment_masks(
                    seg_model,
                    [pred_fl],
                    anisotropy=anisotropy,
                    min_size=min_size,
                    downsample=downsample,
                    gpu_device=gpu_device,
                    cellpose_kwargs=cellpose_kwargs,
                )
            if save_masks:
                # uint16, not int32: napari refuses int32 label layers, and no run here has come
                # close to 65535 objects in one volume. Fall back to int32 only if one ever does,
                # so a wrap can never silently renumber objects.
                _m = np.asarray(pred_masks)
                _dt = np.uint16 if int(_m.max(initial=0)) <= 65535 else np.int32
                tifffile.imwrite(
                    prediction_dir / f"{pair.stem}_pred_{compartment}_masks.tif",
                    _m.astype(_dt),
                    compression="zstd",
                )
            gold_masks = _load_volume(gold_path).astype(np.int32)
            # Intrinsic contrast reference: the real fluorescence target.
            intensity = _load_volume(pair.target_path).astype(np.float32)

            gt_list.append(gold_masks)
            pred_mask_list.append(pred_masks)
            # Size-unbiased SHAPE metrics. IoU cannot rank a model on mitotic morphology -- it is
            # strongly size-biased and mitotic nuclei are small -- so elongation/solidity/surface
            # distance are recorded per object here, from the same matched pairs the AP uses.
            if class_lut is not None:
                try:
                    from bfs2.training.labelfree_shape_eval import shape_rows

                    lut_for_stack = {
                        int(lb): str(class_lut.lookup(pair.stem, int(lb)) or "")
                        for lb in np.unique(gold_masks)
                        if lb > 0
                    }
                    shape_rows_all.extend(
                        shape_rows(
                            gold_masks,
                            pred_masks,
                            {k: v for k, v in lut_for_stack.items() if v},
                            (float(voxel_z_um), float(voxel_xy_um), float(voxel_xy_um)),
                            volume=pair.stem,
                        )
                    )
                except Exception as e:  # noqa: BLE001 - shape metrics must never fail the eval
                    logger.warning("Shape metrics failed for %s (%s); accuracy outputs unaffected.", pair.stem, e)
            per_object_frames.append(
                per_object_eval(
                    gold_masks,
                    pred_masks,
                    intensity,
                    pred_intensity=pred_fl,  # synthesized FL -> per-object Pearson(pred, real FL)
                    iou_threshold=iou_thresholds[0],
                    volume=pair.stem,
                    class_lut=class_lut,
                    skip_classes=skip_classes,
                )
            )
    finally:
        predictor.close()

    if not gt_list:
        logger.warning("Label-free seg eval produced no comparable volumes (no gold masks resolved).")
        return LFSegEvalOutcome(prediction_dir=prediction_dir if (save_predictions or save_masks) else None)

    # AP per IoU threshold, averaged across volumes.
    ap = np.asarray(metrics.average_precision(gt_list, pred_mask_list, threshold=list(iou_thresholds))[0])
    means = ap.mean(axis=0) if ap.ndim == 2 else ap
    ap_by_threshold = {float(t): float(m) for t, m in zip(iou_thresholds, np.atleast_1d(means), strict=False)}

    obj_df = pd.concat(per_object_frames, ignore_index=True) if per_object_frames else pd.DataFrame()

    outcome = LFSegEvalOutcome(
        prediction_dir=prediction_dir if (save_predictions or save_masks) else None,
        ap_by_threshold=ap_by_threshold,
        n_volumes=len(gt_list),
        out_min=eff_out_min,
        out_max=eff_out_max,
    )

    outcome.accuracy_vs_iou_csv = write_accuracy_vs_iou_csv(
        build_accuracy_vs_iou_rows(ap_by_threshold, model=model_name, condition=condition),
        output_root / "accuracy_vs_iou.csv",
    )
    if not obj_df.empty:
        outcome.object_eval_csv = write_volumetric_object_eval_csv(obj_df, output_root / "volumetric_object_eval.csv")
        # Per-class recall vs IoU (mitotic-subset eval). Only meaningful when a classifier LUT
        # tagged the gold objects; build_class_recall_vs_iou_rows returns empty otherwise.
        class_recall_df = build_class_recall_vs_iou_rows(obj_df, iou_thresholds, model=model_name, condition=condition)
        if not class_recall_df.empty:
            outcome.class_recall_csv = write_class_recall_vs_iou_csv(
                class_recall_df, output_root / "recall_vs_iou_by_class.csv"
            )
            outcome.recall_by_class = {
                str(cls): {float(r.iou_threshold): float(r.recall) for r in grp.itertuples()}
                for cls, grp in class_recall_df.groupby("gt_class")
            }
            mito_rows = class_recall_df.loc[class_recall_df["gt_class"] == "mitotic"]
            mito = outcome.recall_by_class.get("mitotic", {})
            logger.info(
                "Mitotic-subset eval: n_mitotic=%d recall@0.5=%.4f",
                int(mito_rows["n_objects"].iloc[0]) if not mito_rows.empty else 0,
                mito.get(0.5, float("nan")),
            )
        outcome.depth_cnr_csv = write_depth_cnr_csv(
            build_depth_cnr_rows(obj_df, model=model_name, condition=condition, voxel_z_um=voxel_z_um, n_bins=n_bins),
            output_root / "accuracy_vs_depth_and_cnr.csv",
        )
        z_df = obj_df.assign(z_centroid_um=obj_df["z_centroid"].astype(float) * float(voxel_z_um))
        # Pooled overview (all objects, single axis).
        z_plot = plot_accuracy_vs(
            z_df, "z_centroid_um", output_root / "accuracy_vs_zcentroid.png", n_bins=n_bins, xlabel="z-centroid (um)"
        )
        cnr_plot = plot_accuracy_vs(obj_df, "cnr", output_root / "accuracy_vs_cnr.png", n_bins=n_bins, xlabel="CNR")
        # Per-class SUBPLOTS (one panel when no classifier tagged the objects) with the per-bin n
        # drawn as background bars, so the interphase population is inspectable on its own axis
        # instead of buried in an overlay. Accuracy AND FL-fidelity Pearson, each vs z-depth and CNR.
        cls_plots = [
            plot_accuracy_vs_by_class(
                z_df,
                "z_centroid_um",
                output_root / "accuracy_vs_zcentroid_by_class.png",
                n_bins=n_bins,
                xlabel="z-centroid (um)",
            ),
            plot_accuracy_vs_by_class(
                obj_df, "cnr", output_root / "accuracy_vs_cnr_by_class.png", n_bins=n_bins, xlabel="CNR"
            ),
            plot_pearson_vs_by_class(
                z_df,
                "z_centroid_um",
                output_root / "pearson_vs_zcentroid_by_class.png",
                n_bins=n_bins,
                xlabel="z-centroid (um)",
            ),
            plot_pearson_vs_by_class(
                obj_df, "cnr", output_root / "pearson_vs_cnr_by_class.png", n_bins=n_bins, xlabel="CNR"
            ),
            # Per-class analog of the global AP-vs-IoU curve: recall vs IoU threshold, one panel per
            # class (predicted objects carry no class, so per-class AP is ill-defined but recall isn't).
            plot_recall_vs_iou_by_class(class_recall_df, output_root / "recall_vs_iou_by_class.png")
            if not class_recall_df.empty
            else None,
        ]
        outcome.plots = [p for p in (z_plot, cnr_plot, *cls_plots) if p]

        # Per-class depth/CNR accuracy CSV (needs a classifier that tagged the gold objects).
        if "gt_class" in obj_df.columns and obj_df["gt_class"].replace("", pd.NA).notna().any():
            outcome.depth_cnr_by_class_csv = write_depth_cnr_by_class_csv(
                build_depth_cnr_by_class_rows(
                    obj_df, model=model_name, condition=condition, voxel_z_um=voxel_z_um, n_bins=n_bins
                ),
                output_root / "accuracy_vs_depth_and_cnr_by_class.csv",
            )

    if shape_rows_all:
        try:
            from bfs2.training.labelfree_shape_eval import plot_shape, summarize

            pd.DataFrame(shape_rows_all).to_csv(output_root / "shape_per_object.csv", index=False, lineterminator="\n")
            summary = summarize(shape_rows_all)
            if not summary.empty:
                summary.to_csv(output_root / "shape_metrics.csv", index=False, lineterminator="\n")
                rec = summary.get("elongation_recovery_pct")
                if rec is not None and len(rec):
                    logger.info(
                        "Shape: elongation recovery %.1f%% (100%% = matches gold mitotic, 0%% = interphase-shaped)",
                        float(rec.iloc[0]),
                    )
                sp = plot_shape(summary, output_root / "shape_by_class.png")
                if sp:
                    outcome.plots.append(sp)
        except Exception as e:  # noqa: BLE001 - never let shape reporting fail the eval
            logger.warning("Shape summary failed (%s); accuracy outputs unaffected.", e)

    iou_plot = _plot_accuracy_vs_iou(ap_by_threshold, output_root / "accuracy_vs_iou.png", model_name, condition)
    if iou_plot:
        outcome.plots.append(iou_plot)

    logger.info(
        "Label-free seg eval: %d volume(s), AP@0.5=%.4f -> %s",
        outcome.n_volumes,
        ap_by_threshold.get(0.5, float("nan")),
        output_root,
    )
    return outcome


def _plot_accuracy_vs_iou(  # pragma: no cover - plotting
    ap_by_threshold: dict[float, float], path: Path, model: str, condition: str
) -> Path | None:
    """Line plot of average precision vs IoU threshold."""
    if not ap_by_threshold:
        return None
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        thresholds = sorted(ap_by_threshold)
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(thresholds, [ap_by_threshold[t] for t in thresholds], "o-", label=f"{model} ({condition})")
        ax.set_xlabel("IoU threshold")
        ax.set_ylabel("average precision")
        ax.set_ylim(0, 1)
        ax.set_title("Label-free segmentation AP vs IoU threshold")
        ax.legend()
        fig.tight_layout()
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=120)
        plt.close(fig)
        return path
    except Exception as e:
        logger.warning("Could not render accuracy-vs-IoU plot: %s", e)
        return None


class _NullArtifacts:
    """Artifact sink for callers (e.g. the selection sweep) that don't keep a manifest."""

    def add_artifact(self, *args: object, **kwargs: object) -> None:  # no-op sink
        return None


def run_training_seg_eval(
    request,
    staging,
    output_root: Path,
    *,
    artifacts=None,
    log=None,
) -> None:  # pragma: no cover - requires torch + cellpose + GPU
    """Run the segmentation-based label-free eval for a finished training run; best-effort.

    Shared by ``bfs train_labelfree`` (single model) and ``bfs train_labelfree_select``
    (each ranked candidate) so both produce the same held-out validation bundle
    (``accuracy_vs_iou.csv`` + ``.png``, ``volumetric_object_eval.csv``, depth/CNR curves,
    predicted stacks). Synthesizes the target channel from brightfield with the freshly
    trained model, segments it with the project's Cellpose model, and benchmarks the
    predicted objects against the project's ground-truth masks. Only runs in project mode
    with a held-out split and a resolvable Cellpose model; otherwise it logs why it skipped
    and returns. Never raises — a failed eval must not fail the training run.
    """
    log = log or logger
    artifacts = artifacts or _NullArtifacts()

    if not getattr(request, "seg_eval", True):
        log.info("Label-free seg eval skipped: disabled via request.seg_eval=False.")
        return
    if not staging.test_pairs:
        log.info("Label-free seg eval skipped: no held-out test volumes.")
        return

    # Resolve the project from the held-out pairs themselves (set for project mode AND
    # training_csv mode), falling back to the first project_dirs entry. The ground-truth
    # masks + Cellpose settings live in that project. NB: a single project's config is used;
    # mixing projects with different voxel/anisotropy/models in one run is not supported here.
    pair_dirs = {p.dataset_dir for p in staging.test_pairs if p.dataset_dir}
    project_dir = next(iter(pair_dirs), None) or (request.project_dirs[0] if request.project_dirs else None)
    if project_dir is None:
        log.info("Label-free seg eval skipped: could not resolve a project for the ground-truth masks.")
        return
    if len(pair_dirs) > 1:
        log.warning(
            "Label-free seg eval: held-out volumes span %d projects; using %s for masks/config.",
            len(pair_dirs),
            project_dir,
        )

    try:
        from cellpose import models

        from .labelfree_project import discover_project_pairs, discover_seg_eval_config

        cfg = discover_seg_eval_config(project_dir, compartment="cell" if request.compartment == "cell" else "nuclei")
        seg_model_path = cfg.cell_model if request.compartment == "cell" else cfg.nuclei_model
        min_size = cfg.cell_min_size if request.compartment == "cell" else cfg.nuclei_min_size
        if seg_model_path is None:
            log.warning(
                "Label-free seg eval skipped: no Cellpose %s model resolved from the project config.",
                request.compartment,
            )
            return

        from bfs2.utils.gpu_scheduler import make_torch_device

        device = f"cuda:{request.gpu_device}" if request.use_gpu else "cpu"
        # Cellpose ignores torch.cuda.set_device(), so the ambient bind_gpu_device() around
        # the eval call cannot move a model that already resolved its own device. Passing
        # device=None let Cellpose pick cuda:0 for EVERY run: on a 2-GPU box two concurrent
        # fine-tunes both segmented on GPU 0 (~1.55x slower) while GPU 1 sat at 12 W, and a
        # --gpu-device 1 run put its label-free prediction on GPU 1 and its segmentation on
        # GPU 0. Pass the torch.device explicitly, as the segment orchestrator does.
        seg_model = models.CellposeModel(
            gpu=request.use_gpu,
            pretrained_model=str(seg_model_path),
            device=make_torch_device(request.gpu_device, use_gpu=request.use_gpu),
            use_bfloat16=cfg.use_bfloat16,
        )
        # The engine's channel count is fixed at compile time, so it must follow what the eval
        # will actually feed: the 2-channel composite only when the cell eval composites.
        use_cell_composite = request.compartment == "cell" and bool(getattr(request, "seg_eval_cell_composite", True))
        trt_in_channels: int | None = None
        if cfg.use_tensorrt and request.use_gpu:
            # Same engine cache the segment stage uses for a custom model (next to its weights,
            # or under $BFS2_TRT_CACHE_DIR),
            # so an engine built by either is reused by the other. compile_model_trt returns the
            # PyTorch model untouched when TensorRT is not installed or the build fails.
            from bfs2.segmentation.orchestrator import _extract_model_name, _trt_cache_for, _trt_in_channels
            from bfs2.segmentation.trt_compile import TRTEngineModule, compile_model_trt

            cp_kwargs = cfg.cell_cellpose_kwargs if request.compartment == "cell" else cfg.nuclei_cellpose_kwargs
            trt_in_channels = _trt_in_channels("cyto" if use_cell_composite else "nuclei")
            seg_model = compile_model_trt(
                seg_model,
                cache_dir=_trt_cache_for(str(seg_model_path), True, ""),
                device_id=request.gpu_device,
                use_bfloat16=cfg.use_bfloat16,
                batch_size=int(cp_kwargs.get("batch_size", 32)),
                model_name=_extract_model_name(str(seg_model_path)),
                in_channels=trt_in_channels,
                exact=cfg.tensorrt_exact,
            )
            if not isinstance(getattr(seg_model, "net", None), TRTEngineModule):
                trt_in_channels = None  # fell back to PyTorch, which takes either channel count
        log.info(
            "Seg-eval Cellpose recipe (from %s): downsample=%dx bf16=%s tensorrt=%s %s",
            project_dir,
            cfg.downsample,
            cfg.use_bfloat16,
            cfg.use_tensorrt,
            cfg.cell_cellpose_kwargs if request.compartment == "cell" else cfg.nuclei_cellpose_kwargs,
        )
        condition = request.fl_source  # preserve the actual source label (raw / preprocessed / folder)

        # Fixed-gold override: score against a single fl_source's gold masks + intensity reference
        # (e.g. the fully-denoised segmentations) regardless of the training target, so raw- and
        # preprocessed-trained models are compared against the SAME ground truth.
        eval_pairs = staging.test_pairs
        gold_fl = getattr(request, "gold_fl_source", "") or ""
        if gold_fl and gold_fl != request.fl_source:
            gold_pairs = discover_project_pairs(project_dir, request.compartment, gold_fl)
            remapped, dropped = remap_pairs_to_gold_source(staging.test_pairs, gold_pairs)
            log.info(
                "Seg-eval gold remapped to fl_source=%r: %d/%d held-out pairs matched (%d dropped).",
                gold_fl,
                len(remapped),
                len(staging.test_pairs),
                dropped,
            )
            if remapped:
                eval_pairs = remapped
            else:
                log.warning("Seg-eval gold remap matched no pairs; falling back to the training targets.")

        # Classifier LUT for the phenotype-aware eval: enables the mitotic-subset recall metric
        # and drops eval_skip_classes (e.g. apoptotic) from the per-object aggregates. Resolved
        # from the same predictions CSV the mitotic oversampler uses; absent -> class-blind eval
        # (global AP only), so this is a no-op when no classifier was run.
        from bfs2.training.class_filter import load_object_class_lut
        from bfs2.training.labelfree_oversample import resolve_predictions_csv

        class_lut = None
        predictions_csv = resolve_predictions_csv(project_dir, request.predictions_csv)
        if predictions_csv is not None:
            class_lut = load_object_class_lut(predictions_csv, request.class_min_confidence) or None
            log.info(
                "Seg-eval phenotype LUT: %d object(s) from %s",
                len(class_lut or {}),
                predictions_csv.name,
            )
        # getattr default: seg-eval must never crash on a request type lacking this field (a bare
        # AttributeError here is swallowed by the caller's try/except and silently disables ALL
        # seg-eval, which is how a missing field once zeroed out an entire arm's AP).
        skip_classes = {c.lower() for c in (getattr(request, "eval_skip_classes", None) or [])} or None

        outcome = run_labelfree_segmentation_eval(
            output_root,
            eval_pairs,
            seg_model=seg_model,
            project_dir=project_dir,
            device=device,
            output_root=output_root,
            model_name=request.model_name,
            condition=condition,
            voxel_z_um=cfg.voxel_z_um,
            compartment=request.compartment,
            voxel_xy_um=cfg.voxel_xy_um,
            roi_size=request.roi_size or None,
            overlap=request.overlap,
            sw_batch_size=request.sw_batch_size,
            use_amp=request.use_amp,
            anisotropy=cfg.anisotropy,
            min_size=min_size,
            gpu_device=request.gpu_device if request.use_gpu else None,
            save_predictions=request.seg_eval_save_predictions,
            save_float32_predictions=request.seg_eval_save_float32,
            out_min=request.seg_eval_out_min,
            out_max=request.seg_eval_out_max,
            out_max_percentile=request.seg_eval_out_max_percentile,
            out_min_mode_offset_bins=request.seg_eval_out_min_mode_offset_bins,
            class_lut=class_lut,
            skip_classes=skip_classes,
            cell_composite=use_cell_composite,
            composite_required=trt_in_channels == 2,
            nuclei_channel_index=cfg.nuclei_channel_index,
            downsample=cfg.downsample,
            cellpose_kwargs=cfg.cell_cellpose_kwargs if request.compartment == "cell" else cfg.nuclei_cellpose_kwargs,
            temporal_context=int(getattr(request, "temporal_context", 0)),
        )
        for key, path in (
            ("accuracy_vs_iou", outcome.accuracy_vs_iou_csv),
            ("accuracy_vs_depth_and_cnr", outcome.depth_cnr_csv),
            ("accuracy_vs_depth_and_cnr_by_class", outcome.depth_cnr_by_class_csv),
            ("seg_object_eval", outcome.object_eval_csv),
            ("recall_vs_iou_by_class", outcome.class_recall_csv),
        ):
            if path is not None:
                artifacts.add_artifact(key, path)
        for plot in outcome.plots:
            artifacts.add_artifact(f"plot_{plot.stem}", plot)
        if outcome.prediction_dir is not None:
            artifacts.add_artifact("predictions", outcome.prediction_dir)
        log.info("Label-free seg eval complete (%d volume(s)).", outcome.n_volumes)
    except Exception as e:
        log.warning("Label-free seg eval failed (continuing without it): %s", e)
