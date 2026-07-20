"""
App-side glue for contact-sheet export: builds a real volume provider from the
napari ``VisualizationState`` and drives :mod:`bfs2.visualization.contact_sheet`
from annotation/prediction state.

Kept separate from the pure ``contact_sheet`` module so the heavy/optional
imports (napari volume loaders) stay lazy and the pure rendering/selection logic
remains unit-testable without them.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from bfs2.visualization import contact_sheet as cs

logger = logging.getLogger(__name__)


def _to_numpy_timepoint(volume_obj: Any, t_idx: int) -> np.ndarray | None:
    """Materialize one timepoint (Z, Y, X) from a (T, Z, Y, X) dask/array.

    Accepts a single array or a multiscale pyramid ``list``/``tuple`` (uses the
    full-resolution level 0). Returns ``None`` for missing volumes or an
    out-of-range timepoint.
    """
    arr = volume_obj
    if isinstance(arr, (list, tuple)):
        arr = arr[0] if arr else None
    if arr is None:
        return None
    n_t = arr.shape[0]
    if t_idx < 0 or t_idx >= n_t:
        return None
    frame = arr[t_idx]
    if hasattr(frame, "compute"):
        frame = frame.compute()
    return np.asarray(frame)


def make_volume_provider(vis_state: Any) -> cs.VolumeProvider:
    """Build a ``(scene_id, storage_timepoint) -> (intensity_zyx, mask_zyx)`` provider.

    Loads each scene's volumes on demand via the napari position loader and caches
    the per-scene channel data so repeated objects in a scene reuse one load.
    """
    from bfs2.visualization.napari_viewer import load_position_data_auto

    raw_source = getattr(vis_state, "zarr_raw_dir", None) or getattr(vis_state, "raw_dir", None)
    mask_source = getattr(vis_state, "zarr_mask_dir", None) or getattr(vis_state, "mask_dir", None)
    source_type = getattr(vis_state, "source_type", "auto") or "auto"
    image_channels = getattr(vis_state, "image_channels", None)
    mask_channels = getattr(vis_state, "mask_channels", None)
    voxel_size = getattr(vis_state, "voxel_size", (0.5, 0.16, 0.16))

    scene_cache: dict[str, tuple[Any, Any]] = {}

    def provider(scene_id: str, storage_timepoint: int) -> tuple[np.ndarray | None, np.ndarray | None]:
        if scene_id not in scene_cache:
            try:
                result = load_position_data_auto(
                    position=scene_id,
                    raw_source=raw_source,
                    mask_source=mask_source,
                    source_type=source_type,
                    voxel_size=voxel_size,
                    image_channels=image_channels,
                    mask_channels=mask_channels,
                )
                channel_data = result[0] if isinstance(result, tuple) else result
            except Exception as exc:
                logger.warning(f"Could not load scene {scene_id!r} for contact sheet: {exc}")
                channel_data = None
            if channel_data:
                ch = sorted(channel_data.keys())[0]  # primary channel
                img_obj, lbl_obj = channel_data[ch][0], channel_data[ch][1]
                scene_cache[scene_id] = (img_obj, lbl_obj)
            else:
                scene_cache[scene_id] = (None, None)
        img_obj, lbl_obj = scene_cache[scene_id]
        t_idx = int(storage_timepoint) - 1  # 1-based storage -> 0-based stack index
        intensity = _to_numpy_timepoint(img_obj, t_idx)
        mask = _to_numpy_timepoint(lbl_obj, t_idx)
        return intensity, mask

    return provider


def default_output_root(vis_state: Any, state: Any) -> Path:
    """Pick a sensible base output directory for contact-sheet exports."""
    candidates = [
        getattr(state, "save_path", None),
        getattr(getattr(state, "annotation_manager", None), "save_path", None),
    ]
    for cand in candidates:
        if cand:
            return Path(cand).expanduser().parent / "contact_sheets"
    mask_dir = getattr(vis_state, "mask_dir", None)
    if mask_dir:
        return Path(mask_dir).expanduser().parent / "contact_sheets"
    return Path.cwd() / "contact_sheets"


def _template_version_name(state: Any, manager: Any) -> str:
    template = getattr(state, "template", None) or getattr(manager, "template", None)
    if template is not None:
        name = getattr(template, "name", "annotations") or "annotations"
        version = getattr(template, "version", "1.0") or "1.0"
        return f"{name}_v{version}"
    return "annotations"


def export_annotations(
    state: Any,
    vis_state: Any | None = None,
    output_root: str | Path | None = None,
    grid: tuple[int, int] = (10, 10),
) -> dict[str, Any]:
    """Export contact sheets for ALL annotated objects (joined with predictions)."""
    vis_state = vis_state or getattr(state, "_visualization_state", None)
    manager = getattr(state, "annotation_manager", None)
    if manager is None:
        raise ValueError("No annotation_manager available on state")
    annotations = manager.get_all_annotations()
    if not annotations:
        logger.warning("No annotations to export")
        return {"n_objects": 0, "n_skipped": 0, "pages_per_class": {}}

    predictions_df = getattr(state, "_predictions_df", None)
    if predictions_df is None and vis_state is not None:
        predictions_df = getattr(vis_state, "_predictions_df", None)
    records = cs.annotation_records(annotations, predictions_df)
    provider = make_volume_provider(vis_state) if vis_state is not None else (lambda s, t: (None, None))
    out_root = Path(output_root) if output_root else default_output_root(vis_state, state)
    version = _template_version_name(state, manager)
    summary = cs.export_contact_sheets(records, provider, out_root, version, group_by="annotation", grid=grid)
    logger.info(f"Annotation contact sheets: {summary['n_objects']} objects -> {summary['version_dir']}")
    return summary


def export_predictions(
    state: Any,
    vis_state: Any | None = None,
    prob_min: float = 0.0,
    prob_max: float = 1.0,
    max_count: int | None = 100,
    model_name: str | None = None,
    output_root: str | Path | None = None,
    grid: tuple[int, int] = (10, 10),
) -> dict[str, Any]:
    """Export contact sheets for predictions within a probability range.

    Keeps the lowest-confidence ``max_count`` objects in ``[prob_min, prob_max]``
    so they can be reviewed and added to the training set. The version subfolder
    is named after the model.
    """
    vis_state = vis_state or getattr(state, "_visualization_state", None)
    predictions_df = getattr(state, "_predictions_df", None)
    if predictions_df is None and vis_state is not None:
        predictions_df = getattr(vis_state, "_predictions_df", None)
    if predictions_df is None or len(predictions_df) == 0:
        logger.warning("No predictions to export")
        return {"n_objects": 0, "n_skipped": 0, "pages_per_class": {}}

    manager = getattr(state, "annotation_manager", None)
    annotations = manager.get_all_annotations() if manager is not None else None
    records = cs.prediction_records(
        predictions_df, prob_min=prob_min, prob_max=prob_max, max_count=max_count, annotations=annotations
    )
    provider = make_volume_provider(vis_state) if vis_state is not None else (lambda s, t: (None, None))
    out_root = Path(output_root) if output_root else default_output_root(vis_state, state)
    version = cs.sanitize_name(model_name or getattr(vis_state, "model_name", None) or "predictions")
    summary = cs.export_contact_sheets(records, provider, out_root, version, group_by="prediction", grid=grid)
    logger.info(f"Prediction contact sheets: {summary['n_objects']} objects -> {summary['version_dir']}")
    return summary
