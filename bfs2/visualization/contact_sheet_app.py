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
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from bfs2.visualization import contact_sheet as cs

logger = logging.getLogger(__name__)

# Image channels of one timepoint are read concurrently. A session has a
# handful of channels, so this bounds the pool rather than throttling it.
CHANNEL_READ_WORKERS = 4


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
    """Build a ``(scene_id, storage_timepoint) -> (intensity, mask, overlay_mask, ...)`` provider.

    Loads each scene's volumes on demand via the napari position loader and caches
    the per-scene channel data so repeated objects in a scene reuse one load.

    ``overlay_mask`` is a second label volume when the session loaded one (a
    nuclei mask beside a cell mask); it is ``None`` otherwise. The last two
    elements are the channels the two masks were loaded from, which is the
    image channel each was segmented from and so the one its CNR is measured
    against.

    Safe to call from several threads at once: the export reads volumes
    concurrently.
    """
    from bfs2.visualization.napari_viewer import load_position_data_auto

    raw_source = getattr(vis_state, "zarr_raw_dir", None) or getattr(vis_state, "raw_dir", None)
    mask_source = getattr(vis_state, "zarr_mask_dir", None) or getattr(vis_state, "mask_dir", None)
    source_type = getattr(vis_state, "source_type", "auto") or "auto"
    image_channels = getattr(vis_state, "image_channels", None)
    mask_channels = getattr(vis_state, "mask_channels", None)
    voxel_size = getattr(vis_state, "voxel_size", (0.5, 0.16, 0.16))

    # (image channels, primary label volume, second label volume or None,
    #  primary label channel, second label channel)
    scene_cache: dict[str, tuple[Any, Any, Any, int | None, int | None]] = {}
    # Held while a scene is set up, so two workers reading timepoints of the
    # same scene build its lazy stacks once rather than each walking every file
    # header in the series. Setting a scene up is cheap next to reading it, so
    # serialising it costs the other workers almost nothing.
    scene_lock = threading.Lock()

    def _load_scene(scene_id: str) -> tuple[Any, Any, Any, int | None, int | None]:
        """Lazy stacks for one scene: image channels, both label volumes and their channels."""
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
            # Keep EVERY image channel, not just the first. Taking
            # channel 0 alone rendered a CAAX-only sheet even when the
            # session had two channels loaded; the panel builder merges
            # them into a two-colour image. Labels stay on the primary
            # channel, since object_ids are defined by that segmentation.
            channels = sorted(channel_data.keys())
            # Keyed by channel NUMBER, not position. A positional list over
            # the discovered channels renumbers them whenever the set is not
            # 0..N-1: channels {0, 2} became positions [0, 1], so channel 2
            # was drawn with channel 1's tint and the sheet mislabelled
            # which marker was which.
            img_objs = {c: channel_data[c][0] for c in channels}
            # Labels define the object_ids, but they do not necessarily sit
            # on the lowest-numbered channel; assuming channel 0 exported
            # nothing at all for a scene whose masks live elsewhere.
            label_channels = [c for c in channels if channel_data[c][1] is not None]
            label_objs = [channel_data[c][1] for c in label_channels]
            lbl_obj = label_objs[0] if label_objs else None
            # A session with both a cell mask and a nuclei mask loads two
            # label volumes on different channels. The first defines the
            # object ids and the crop; the second is outlined inside it, so
            # a cell holding two nuclei is distinguishable from one nucleus
            # smeared across Z by the max-projection.
            overlay_obj = label_objs[1] if len(label_objs) > 1 else None
            if lbl_obj is None:
                logger.warning(f"Scene {scene_id!r}: no label volume on any channel {channels}")
            return (
                img_objs,
                lbl_obj,
                overlay_obj,
                label_channels[0] if label_channels else None,
                label_channels[1] if len(label_channels) > 1 else None,
            )
        return ({}, None, None, None, None)

    def provider(
        scene_id: str, storage_timepoint: int
    ) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, int | None, int | None]:
        with scene_lock:
            if scene_id not in scene_cache:
                scene_cache[scene_id] = _load_scene(scene_id)
            img_objs, lbl_obj, overlay_obj, lbl_channel, overlay_channel = scene_cache[scene_id]
        t_idx = int(storage_timepoint) - 1  # 1-based storage -> 0-based stack index
        # Keep each channel at its own index. Filtering missing channels out
        # of a positional list would shift the survivors, so a scene where
        # channel 0 failed to load would render channel 1 in channel 0's
        # colour — silently mislabelling which marker is which.
        # Dense list positioned by channel number, so index == channel index
        # downstream (which is what picks the tint). Gaps stay None.
        max_channel = max(img_objs) if img_objs else -1
        # Each channel is an independent dask read, and dask/tifffile release
        # the GIL while decompressing, so a two-channel volume costs about one
        # channel's wall clock instead of two. Order is preserved by index, and
        # index IS the channel index downstream (it picks the tint).
        per_channel: list[np.ndarray | None] = [None] * (max_channel + 1)
        if img_objs:
            with ThreadPoolExecutor(max_workers=min(CHANNEL_READ_WORKERS, len(img_objs))) as pool:
                futures = {c: pool.submit(_to_numpy_timepoint, obj, t_idx) for c, obj in img_objs.items()}
                for c, future in futures.items():
                    try:
                        per_channel[c] = future.result()
                    except Exception as exc:
                        # One unreadable channel must not cost the others; the
                        # gap is reported by the None check just below.
                        logger.warning(f"Scene {scene_id!r} t{t_idx}: channel {c} failed to read: {exc}")
        for idx, arr in enumerate(per_channel):
            if arr is None and idx in img_objs:
                logger.warning(f"Scene {scene_id!r} t{t_idx}: channel {idx} produced no data")
        present = [arr for arr in per_channel if arr is not None]
        if not present:
            intensity = None
        elif len(per_channel) == 1:
            intensity = present[0]
        elif len(present) == 1 and len(img_objs) == 1:
            # One real channel sitting at a non-zero index: render it alone
            # rather than padding zeros in front of it, which would merge a
            # blank channel 0 into the image.
            intensity = present[0]
        else:
            shapes = {arr.shape for arr in present}
            if len(shapes) == 1:
                # Pad the missing slots rather than dropping them: the stack
                # index IS the channel index downstream (it picks the tint), so
                # omitting channel 0 would render channel 1 in channel 0's
                # colour and mislabel which marker is which.
                # Filled in place: np.zeros hands back pages the OS has not
                # touched yet, so a padded slot costs nothing until written,
                # where zeros_like wrote every padded channel out and np.stack
                # then copied it again -- 1.2 GB of zeros per volume for
                # channels {2, 3} of a 152x1024x1024 stack.
                intensity = np.zeros((len(per_channel), *present[0].shape), dtype=np.result_type(*present))
                for c, arr in enumerate(per_channel):
                    if arr is not None:
                        intensity[c] = arr
            else:
                # Channels that disagree on shape can't be stacked; fall back to
                # the primary rather than failing the whole export.
                logger.warning(f"Scene {scene_id!r}: channel shapes differ {shapes}; using the primary channel only")
                intensity = next((arr for arr in per_channel if arr is not None), None)
        mask = _to_numpy_timepoint(lbl_obj, t_idx)
        overlay_mask = _to_numpy_timepoint(overlay_obj, t_idx) if overlay_obj is not None else None
        return intensity, mask, overlay_mask, lbl_channel, overlay_channel

    return provider


def console_progress(label: str, every: int = 25) -> Callable[[int, int], None]:
    """Print ``label: done/total`` every ``every`` objects, and at the end.

    An export spanning a couple of hundred volumes runs for minutes and writes
    nothing until every panel is rendered, so without this there is no way to
    tell how far it has got.
    """

    def report(done: int, total: int) -> None:
        if done == total or (done and done % every == 0):
            print(f"[INFO] {label}: {done}/{total} objects")

    return report


# The worker of the export now running, from any of the export buttons, or None.
# Each export sizes its volume pool against the RAM it sees free, and volumes it
# has just started have not allocated yet -- so two exports at once could each
# claim the same headroom. Only touched on the napari thread.
_running_export: Any = None


def start_export_worker(
    export: Callable[[], dict[str, Any]],
    button: Any,
    label: str,
    on_done: Callable[[dict[str, Any]], None],
    create_worker: Callable[..., Any] | None = None,
) -> Any:
    """Run one export off the napari thread, with ``button`` disabled until it ends.

    An export spanning a couple of hundred volumes takes minutes, and on the
    napari thread the whole window froze for all of it -- no repaint, no
    scrolling the layer list, no sign it was still going. ``on_done`` gets the
    summary on the napari thread, so it may touch widgets and state; a failure
    is printed with its traceback, as the synchronous handlers did.

    One export runs at a time, whichever button started it: while one is
    running another is refused with a message and None is returned. Keeping
    the button disabled says the same thing on the button that was clicked.
    Returns the worker, which napari keeps alive until it finishes.
    """
    global _running_export
    if _running_export is not None:
        print(f"[WARN] A contact-sheet export is still running; start the {label} export when it has finished")
        return None

    if create_worker is None:
        from napari.qt import threading as napari_threading

        create_worker = napari_threading.create_worker

    def failed(exc: BaseException) -> None:
        import traceback

        print(f"[ERROR] {label} export failed: {exc}")
        traceback.print_exception(exc)

    def finished() -> None:
        global _running_export
        _running_export = None
        button.enabled = True

    worker = create_worker(export)
    worker.returned.connect(on_done)
    worker.errored.connect(failed)
    worker.finished.connect(finished)
    button.enabled = False
    _running_export = worker
    try:
        worker.start()
    except BaseException:
        finished()
        raise
    return worker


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


def annotation_set_name(state: Any, manager: Any) -> str:
    """Name the export folder after the annotations JSON currently in use.

    The template name/version ("mitotic_v1.0") is shared by every annotation
    set built from that template, so exports from different sessions all
    landed in one folder and there was no way to tell which JSON produced a
    given sheet. The JSON's filename stem is what the user recognises.

    Falls back to the template name only when no save path is known.
    """
    for candidate in (
        getattr(state, "save_path", None),
        getattr(manager, "save_path", None),
    ):
        if candidate:
            stem = Path(candidate).stem
            if stem:
                return stem
    return _template_version_name(state, manager)


def _template_version_name(state: Any, manager: Any) -> str:
    template = getattr(state, "template", None) or getattr(manager, "template", None)
    if template is not None:
        name = getattr(template, "name", "annotations") or "annotations"
        version = getattr(template, "version", "1.0") or "1.0"
        return f"{name}_v{version}"
    return "annotations"


# Predictions-CSV columns that may name the model, best first.
MODEL_NAME_COLUMNS = ("model_name", "model_version", "model", "classifier")

# Filename stems too generic to identify a classifier run; when the predictions
# file is called one of these, its parent directory is the informative name
# (BFS writes them under reports/<model_type>_<timestamp>/).
GENERIC_PREDICTION_STEMS = {"predictions", "prediction", "results", "output", "classified"}


def prediction_set_name(
    state: Any,
    vis_state: Any | None = None,
    model_name: str | None = None,
) -> str:
    """Name the export folder after the classifier that produced the predictions.

    Everything landed in one ``predictions/`` folder, so two runs of different
    models — or the same model retrained — overwrote each other's sheets with
    no way to tell which classifier a sheet came from.

    Order of preference: an explicit name, a model column in the predictions
    table, then the predictions file itself (its parent directory when the
    filename is a generic one like ``predictions.csv``, since BFS writes those
    under ``reports/<model_type>_<timestamp>/``).
    """
    if model_name and str(model_name).strip():
        return cs.sanitize_name(str(model_name).strip())

    for holder in (state, vis_state):
        explicit = getattr(holder, "model_name", None)
        if explicit and str(explicit).strip():
            return cs.sanitize_name(str(explicit).strip())

    for holder in (state, vis_state):
        df = getattr(holder, "_predictions_df", None)
        if df is None or len(df) == 0:
            continue
        for column in MODEL_NAME_COLUMNS:
            if column not in df.columns:
                continue
            values = {str(v).strip() for v in df[column].dropna().unique() if str(v).strip()}
            # Several models in one table cannot name a single folder.
            if len(values) == 1:
                return cs.sanitize_name(values.pop())

    for holder in (state, vis_state):
        path = getattr(holder, "_predictions_path", None)
        if not path:
            continue
        path = Path(path)
        stem = path.stem
        if stem.lower() in GENERIC_PREDICTION_STEMS and path.parent.name:
            return cs.sanitize_name(path.parent.name)
        return cs.sanitize_name(stem)

    return "predictions"


def export_annotations(
    state: Any,
    vis_state: Any | None = None,
    output_root: str | Path | None = None,
    grid: tuple[int, int] = (10, 10),
    annotations: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Export contact sheets for ALL annotated objects (joined with predictions).

    ``annotations`` is the annotation set already read from the manager; pass it
    when running off the napari thread, so the export never iterates the live
    set while the user is still annotating.
    """
    vis_state = vis_state or getattr(state, "_visualization_state", None)
    manager = getattr(state, "annotation_manager", None)
    if manager is None:
        raise ValueError("No annotation_manager available on state")
    annotations = manager.get_all_annotations() if annotations is None else annotations
    if not annotations:
        logger.warning("No annotations to export")
        return {"n_objects": 0, "n_skipped": 0, "pages_per_class": {}}

    predictions_df = getattr(state, "_predictions_df", None)
    if predictions_df is None and vis_state is not None:
        predictions_df = getattr(vis_state, "_predictions_df", None)
    records = cs.annotation_records(annotations, predictions_df)
    provider = make_volume_provider(vis_state) if vis_state is not None else (lambda s, t: (None, None))
    out_root = Path(output_root) if output_root else default_output_root(vis_state, state)
    version = annotation_set_name(state, manager)
    summary = cs.export_contact_sheets(
        records,
        provider,
        out_root,
        version,
        group_by="annotation",
        grid=grid,
        progress=console_progress("Annotation contact sheets"),
    )
    logger.info(
        f"Annotation contact sheets: {summary['n_objects']} objects from "
        f"{summary['n_volumes']} volume(s) -> {summary['version_dir']}"
    )
    return summary


def export_disagreements(
    state: Any,
    vis_state: Any | None = None,
    output_root: str | Path | None = None,
    grid: tuple[int, int] = (10, 10),
    annotations: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Contact sheets for the confusion matrix's off-diagonal only.

    Every annotated object the classifier called differently, and nothing else.
    Each one is either a model error or a mislabelled training example, and only
    a human looking at the cell can say which — so this is the set to review
    before the next training round.

    Sheets are grouped by the *human* class, so a folder holds "everything I
    called interphase that the model did not". The index CSV carries both
    labels; correct ``annotation_class`` in it and append it back through the
    annotator's Append-from-CSV, which updates those labels in place.

    Returns the usual export summary, with ``n_objects`` 0 when the model and
    the human agree everywhere (or there are no predictions to compare).
    ``annotations`` is as for :func:`export_annotations`.
    """
    vis_state = vis_state or getattr(state, "_visualization_state", None)
    manager = getattr(state, "annotation_manager", None)
    if manager is None:
        raise ValueError("No annotation_manager available on state")
    annotations = manager.get_all_annotations() if annotations is None else annotations
    if not annotations:
        logger.warning("No annotations to compare against predictions")
        return {"n_objects": 0, "n_skipped": 0, "pages_per_class": {}}

    predictions_df = getattr(state, "_predictions_df", None)
    if predictions_df is None and vis_state is not None:
        predictions_df = getattr(vis_state, "_predictions_df", None)
    if predictions_df is None or len(predictions_df) == 0:
        # Without predictions every record has an empty prediction_class, so the
        # filter would return nothing — say why rather than write an empty sheet.
        logger.warning("No predictions loaded; there is nothing for the annotations to disagree with")
        return {"n_objects": 0, "n_skipped": 0, "pages_per_class": {}}

    records = cs.disagreement_records(cs.annotation_records(annotations, predictions_df))
    if not records:
        logger.info(f"No disagreements: the classifier matches all {len(annotations)} annotations")
        return {"n_objects": 0, "n_skipped": 0, "pages_per_class": {}}

    provider = make_volume_provider(vis_state) if vis_state is not None else (lambda s, t: (None, None))
    out_root = Path(output_root) if output_root else default_output_root(vis_state, state)
    version = f"{annotation_set_name(state, manager)}_disagreements"
    summary = cs.export_contact_sheets(
        records,
        provider,
        out_root,
        version,
        group_by="annotation",
        grid=grid,
        progress=console_progress("Disagreement contact sheets"),
    )
    logger.info(
        f"Disagreement contact sheets: {summary['n_objects']} of {len(annotations)} annotation(s) "
        f"from {summary['n_volumes']} volume(s) -> {summary['version_dir']}"
    )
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
    annotations: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Export contact sheets for predictions within a probability range.

    Keeps the lowest-confidence ``max_count`` objects in ``[prob_min, prob_max]``
    so they can be reviewed and added to the training set. The version subfolder
    is named after the model. ``annotations`` is as for :func:`export_annotations`.
    """
    vis_state = vis_state or getattr(state, "_visualization_state", None)
    predictions_df = getattr(state, "_predictions_df", None)
    if predictions_df is None and vis_state is not None:
        predictions_df = getattr(vis_state, "_predictions_df", None)
    if predictions_df is None or len(predictions_df) == 0:
        logger.warning("No predictions to export")
        return {"n_objects": 0, "n_skipped": 0, "pages_per_class": {}}

    manager = getattr(state, "annotation_manager", None)
    if annotations is None and manager is not None:
        annotations = manager.get_all_annotations()
    records = cs.prediction_records(
        predictions_df, prob_min=prob_min, prob_max=prob_max, max_count=max_count, annotations=annotations
    )
    provider = make_volume_provider(vis_state) if vis_state is not None else (lambda s, t: (None, None))
    out_root = Path(output_root) if output_root else default_output_root(vis_state, state)
    version = prediction_set_name(state, vis_state, model_name)
    summary = cs.export_contact_sheets(
        records,
        provider,
        out_root,
        version,
        group_by="prediction",
        grid=grid,
        progress=console_progress("Prediction contact sheets"),
    )
    logger.info(
        f"Prediction contact sheets: {summary['n_objects']} objects from "
        f"{summary['n_volumes']} volume(s) -> {summary['version_dir']}"
    )
    return summary
