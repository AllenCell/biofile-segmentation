"""
Per-track MP4 export for the Data Viewer.

Renders a cropped orthogonal-projection movie that follows a single track over
time (object mask contour drawn) alongside a synchronized feature-vs-time plot
with a moving playhead. Reuses the pure rendering helpers from
:mod:`bfs2.visualization.contact_sheet` (PR #465) for cropping/projection and the
source-agnostic ``load_position_data_auto`` loader for TIF/OME-Zarr volumes.

The per-frame image panel does NOT require track data: the object is located in
each frame by its ``object_id`` in the per-frame LABEL volume (segmentation
masks keyed by object id), and full-volume orthogonal max-intensity projections
are rendered as the base panel so a loaded-but-dark volume is still visible
(percentile contrast). When the object can be located the panel switches to the
object crop with the mask contour drawn.

The frame builders are pure (operate on numpy arrays) and unit-tested; the
orchestrator ``export_track_movie`` writes the file and is covered with a stubbed
writer so CI needs no ffmpeg. ``export_track_movie`` raises a clear, specific
error (which timepoint / what shape) on genuinely bad input rather than emitting
opaque black frames.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from bfs2.visualization import contact_sheet as cs

logger = logging.getLogger(__name__)

__all__ = [
    "composite_frame",
    "crop_volume_roi",
    "export_track_movie",
    "normalize_zyx_volume",
    "render_feature_plot_frame",
    "render_track_frame",
    "render_volume_panel",
    "roi_slices",
    "subsample_indices",
]

# Hard cap to keep exports bounded (mirrors visualize.py MAX_EXPORT_FRAMES intent).
MAX_EXPORT_FRAMES = 600
# When a track spans more frames than this, evenly subsample down to it so we do
# not perform hundreds of full-volume reads for one movie. Short tracks are kept
# frame-exact (no subsampling).
TARGET_EXPORT_FRAMES = 150
# Half-width (in voxels, per Z/Y/X) of the per-frame ROI cropped around the track
# centroid before normalization/projection, so the per-frame compute stays small.
DEFAULT_ROI_RADIUS = (24, 96, 96)


def normalize_zyx_volume(volume: np.ndarray) -> np.ndarray:
    """Coerce a loaded per-timepoint array to a 3D ``(Z, Y, X)`` volume.

    Handles the loader's "unusual shape / may need dimension reordering" cases
    robustly so projections are correct and we never raise on a real volume:

    - A 4D ``(T, Z, Y, X)`` array that wasn't time-indexed, or a ``(Z, Y, X, C)``
      / ``(C, Z, Y, X)`` array with a singleton channel axis, is squeezed of any
      size-1 axes first.
    - A genuine 2D ``(Y, X)`` plane is promoted to ``(1, Y, X)``.
    - Anything that still isn't 3D after squeezing raises ``ValueError`` naming
      the offending shape (surfaced by ``export_track_movie``).

    A large leading axis (e.g. ``(996, 917, 958)`` deep lattice stacks) is left
    as ``Z`` — Z is legitimately the largest axis for such data, so we do NOT
    transpose based on size; the loader's ``>200`` heuristic is only a warning.
    """
    arr = np.asarray(volume)
    if arr.ndim == 3:
        return arr
    if arr.ndim == 2:
        return arr[None, ...]
    if arr.ndim > 3:
        squeezed = np.squeeze(arr)
        if squeezed.ndim == 3:
            return squeezed
        if squeezed.ndim == 2:
            return squeezed[None, ...]
    raise ValueError(
        f"Cannot interpret volume of shape {arr.shape} as a 3D (Z, Y, X) image. "
        f"Expected 2D, 3D, or a 4D array reducible to 3D by dropping singleton axes."
    )


def subsample_indices(n_available: int, target: int) -> list[int]:
    """Evenly-spaced row indices selecting at most ``target`` of ``n_available``.

    Returns ``list(range(n_available))`` unchanged when the track already fits in
    ``target`` (short tracks stay frame-exact). Otherwise returns ``target``
    evenly-spaced indices spanning the full range (always including the first and
    last frame) so a long track does not trigger one full-volume read per frame.
    """
    if n_available <= 0:
        return []
    if target <= 0 or n_available <= target:
        return list(range(n_available))
    # np.linspace endpoints guarantee the first/last frame are kept.
    idx = np.linspace(0, n_available - 1, target)
    return sorted({int(round(v)) for v in idx})


def roi_slices(
    shape: tuple[int, int, int],
    center_zyx: tuple[float, float, float] | None,
    radius_zyx: tuple[int, int, int],
) -> tuple[slice, slice, slice]:
    """Clamped ``(Z, Y, X)`` slice window of half-size ``radius`` around ``center``.

    ``center_zyx`` is in voxel coordinates; out-of-range or ``None`` centers fall
    back to the full extent of that axis (the caller then relies on the object
    bbox instead). The window is clamped to the volume bounds and is always at
    least one voxel wide on each axis.
    """
    slices: list[slice] = []
    for axis in range(3):
        dim = int(shape[axis])
        if center_zyx is None:
            slices.append(slice(0, dim))
            continue
        c = center_zyx[axis]
        if c is None or not np.isfinite(c):
            slices.append(slice(0, dim))
            continue
        r = int(radius_zyx[axis])
        lo = max(0, int(round(c)) - r)
        hi = min(dim, int(round(c)) + r + 1)
        if hi <= lo:  # center landed outside the volume -> use the full axis
            lo, hi = 0, dim
        slices.append(slice(lo, hi))
    return slices[0], slices[1], slices[2]


def crop_volume_roi(
    img_zyx: np.ndarray | None,
    lbl_zyx: np.ndarray | None,
    object_id: int,
    center_zyx: tuple[float, float, float] | None,
    radius_zyx: tuple[int, int, int] = DEFAULT_ROI_RADIUS,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Crop intensity/label volumes to a window around the track for this frame.

    The window is centered on ``center_zyx`` (the per-frame centroid in voxel
    coordinates) when given; otherwise it is centered on the object's bounding box
    in ``lbl_zyx`` (located by ``object_id``). When neither is available the full
    volume is returned unchanged. The crop makes the subsequent normalize/MIP work
    on a small ROI rather than the whole ``(996, 917, 958)`` volume — the file
    read is unavoidable, but everything after must be ROI-sized.

    Both returned arrays share the same window so the mask contour stays aligned
    with the intensity crop. Either input may be ``None``.
    """
    ref = img_zyx if img_zyx is not None else lbl_zyx
    if ref is None:
        return img_zyx, lbl_zyx
    shape = normalize_zyx_volume(ref).shape  # type: ignore[union-attr]

    center = center_zyx
    if center is None and lbl_zyx is not None:
        lbl_norm = normalize_zyx_volume(lbl_zyx)
        coords = np.where(lbl_norm == int(object_id))
        if coords[0].size:
            center = (
                float(coords[0].mean()),
                float(coords[1].mean()),
                float(coords[2].mean()),
            )

    sl = roi_slices(shape, center, radius_zyx)  # type: ignore[arg-type]
    img_crop = None if img_zyx is None else normalize_zyx_volume(img_zyx)[sl]
    lbl_crop = None if lbl_zyx is None else normalize_zyx_volume(lbl_zyx)[sl]
    return img_crop, lbl_crop


def render_volume_panel(
    img_zyx: np.ndarray,
    thumb: int,
    gap: int = 2,
) -> np.ndarray:
    """Full-volume xy|xz|yz max-projection strip (percentile-contrast, no mask).

    Used as the base panel so a loaded-but-dark volume is visible even when the
    object cannot be located in the label volume. Returns ``(thumb, 3*thumb +
    2*gap, 3)`` uint8 RGB.
    """
    vol = normalize_zyx_volume(img_zyx)
    # Reuse the public panel builder with an all-zero mask: no contour is drawn
    # (boundary_mask_2d of a zero mask is empty), so this is the intensity MIP.
    zero_mask = np.zeros(vol.shape, dtype=np.uint8)
    return cs.build_object_panel(vol, zero_mask, thumb=thumb, gap=gap)


def render_track_frame(
    img_zyx: np.ndarray | None,
    lbl_zyx: np.ndarray | None,
    object_id: int,
    thumb: int = 128,
    contour_rgb: tuple[int, int, int] = (255, 255, 0),
) -> np.ndarray:
    """Render one timepoint's xy|xz|yz projection strip for ``object_id``.

    Locates the object in the per-frame LABEL volume by ``object_id`` (no track
    data required). When the object is present the panel is the object crop with
    its mask contour drawn. When the object is absent but the intensity volume
    loaded, the full-volume orthogonal MIPs are rendered (percentile contrast) so
    a dark-but-loaded volume stays visible instead of going black. Only when
    BOTH volumes are missing is a black panel returned (keeps the movie's frame
    size constant).

    Returns a ``(thumb, 3*thumb + 2*gap, 3)`` uint8 RGB image.
    """
    blank = np.zeros((thumb, 3 * thumb + 4, 3), dtype=np.uint8)

    img_norm = normalize_zyx_volume(img_zyx) if img_zyx is not None else None
    lbl_norm = normalize_zyx_volume(lbl_zyx) if lbl_zyx is not None else None

    if lbl_norm is not None:
        crop = cs.crop_to_object(img_norm, lbl_norm, int(object_id))
        if crop is not None:
            intensity_crop, mask_crop = crop
            return cs.build_object_panel(intensity_crop, mask_crop, thumb=thumb, contour_rgb=contour_rgb)

    # Object not found (or no labels) — fall back to whole-volume MIPs so a
    # loaded volume is still visible. Only a truly empty load is black.
    if img_norm is not None:
        return render_volume_panel(img_norm, thumb=thumb)
    return blank


def render_feature_plot_frame(
    times: list[float],
    values: list[float],
    current_t: float,
    width: int = 384,
    height: int = 128,
    categories: list[Any] | None = None,
    feature_name: str = "",
) -> np.ndarray:
    """Render a feature-vs-time plot with a playhead at ``current_t`` (RGB uint8).

    Uses the matplotlib Agg backend so it works headless.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dpi = 100
    fig = plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi)
    ax = fig.add_subplot(111)
    if times and values:
        ax.plot(times, values, color="#888888", linewidth=1, zorder=1)
        ax.scatter(times, values, c="#1f77b4", s=12, zorder=2)
        ax.axvline(current_t, color="#d62728", linewidth=1.5, zorder=3)
    ax.set_xlabel("timepoint", fontsize=7)
    if feature_name:
        ax.set_ylabel(feature_name, fontsize=7)
    ax.tick_params(labelsize=6)
    fig.tight_layout(pad=0.4)

    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())
    rgb = buf[:, :, :3].copy()
    plt.close(fig)
    return rgb


def composite_frame(image_panel: np.ndarray, plot_panel: np.ndarray) -> np.ndarray:
    """Stack the image panel and plot panel side by side (matched height)."""
    h = max(image_panel.shape[0], plot_panel.shape[0])
    left = cs.resize_nearest(image_panel, h, int(image_panel.shape[1] * h / image_panel.shape[0]))
    right = cs.resize_nearest(plot_panel, h, int(plot_panel.shape[1] * h / plot_panel.shape[0]))
    return np.concatenate([left, right], axis=1)


def _to_numpy_timepoint(volume_obj: Any, t_idx: int) -> np.ndarray | None:
    """Materialize one (Z, Y, X) timepoint from a (T, Z, Y, X) dask/array/pyramid."""
    arr = volume_obj
    if isinstance(arr, (list, tuple)):
        arr = arr[0] if arr else None
    if arr is None:
        return None
    if t_idx < 0 or t_idx >= arr.shape[0]:
        return None
    frame = arr[t_idx]
    if hasattr(frame, "compute"):
        frame = frame.compute()
    return np.asarray(frame)


def _build_volume_provider(
    raw_source: str,
    mask_source: str,
    source_type: str,
    voxel_size: tuple[float, float, float],
) -> Callable[[str, int], tuple[np.ndarray | None, np.ndarray | None]]:
    """Return ``(scene, timepoint_index) -> (intensity_zyx, mask_zyx)`` (primary channel)."""
    from bfs2.visualization.napari_viewer import load_position_data_auto

    cache: dict[str, tuple[Any, Any]] = {}

    def provider(scene_id: str, t_idx: int) -> tuple[np.ndarray | None, np.ndarray | None]:
        if scene_id not in cache:
            try:
                result = load_position_data_auto(
                    position=scene_id,
                    raw_source=raw_source,
                    mask_source=mask_source,
                    source_type=source_type,
                    voxel_size=voxel_size,
                )
                channel_data = result[0] if isinstance(result, tuple) else result
            except Exception as exc:
                logger.warning(f"Could not load scene {scene_id!r} for track movie: {exc}")
                channel_data = None
            if channel_data:
                ch = sorted(channel_data.keys())[0]
                cache[scene_id] = (channel_data[ch][0], channel_data[ch][1])
            else:
                cache[scene_id] = (None, None)
        img_obj, lbl_obj = cache[scene_id]
        return _to_numpy_timepoint(img_obj, t_idx), _to_numpy_timepoint(lbl_obj, t_idx)

    return provider


def detect_centroid_columns(columns: list[str]) -> dict[str, str]:
    """Map ``{'z','y','x'} -> column name`` for centroid columns by name.

    A centroid column's lowercased name contains ``centroid`` plus a standalone
    per-axis token (``_z_``/``_z``, etc.), mirroring the store's auto-detection so
    a feature like ``..._zscore_...`` is not mistaken for the ``z`` axis. Only the
    first match per axis is kept (deterministic by column order).
    """
    import re

    out: dict[str, str] = {}
    for col in columns:
        low = col.lower()
        if "centroid" not in low:
            continue
        for axis in ("z", "y", "x"):
            if axis in out:
                continue
            if re.search(rf"(?:^|_){axis}(?:_|$)", low):
                out[axis] = col
    return out


def _row_centroid_voxels(
    row: Any,
    centroid_cols: dict[str, str],
    voxel_size: tuple[float, float, float],
) -> tuple[float, float, float] | None:
    """Per-frame centroid (Z, Y, X) in voxels from a df row, or ``None``.

    Centroid columns measured in physical units (``..._um...``) are divided by the
    matching ``voxel_size`` (z, y, x) to convert to voxel indices; columns without
    a ``um``/``micron`` token are assumed to already be in voxels. Returns ``None``
    when any of the three axes is missing or non-finite so the caller falls back to
    the object bounding box.
    """
    # strict=True on the zip below would not cover the early `return None`
    # paths, so the arity is checked up front.
    if len(voxel_size) != 3:
        raise ValueError(
            f"voxel_size must have exactly 3 values in (z, y, x) order, got {len(voxel_size)}: "
            f"{voxel_size!r}. Pass the per-axis spacing as (voxel_z_um, voxel_y_um, voxel_x_um)."
        )
    mapping = row._asdict() if hasattr(row, "_asdict") else dict(row)
    center: list[float] = []
    for axis, vsize in zip(("z", "y", "x"), voxel_size, strict=True):
        col = centroid_cols.get(axis)
        if col is None or col not in mapping:
            return None
        try:
            val = float(mapping[col])
        except (TypeError, ValueError):
            return None
        if not np.isfinite(val):
            return None
        low = col.lower()
        if "um" in low or "micron" in low:
            val = val / float(vsize) if vsize else val
        center.append(val)
    return center[0], center[1], center[2]


def _write_movie(output_path: Path, frames: list[np.ndarray], fps: int) -> None:  # pragma: no cover - requires ffmpeg
    import imageio.v3 as iio

    iio.imwrite(output_path, np.stack(frames), fps=fps)


def export_track_movie(
    store: Any,
    scene: str,
    track_id: int,
    feature: str,
    raw_dir: str,
    mask_dir: str,
    source_type: str = "tif",
    color_by: str | None = None,
    voxel_size: tuple[float, float, float] = (0.5, 0.16, 0.16),
    output_path: str | Path = "track_movie.mp4",
    fps: int = 7,
    thumb: int = 128,
    max_frames: int = MAX_EXPORT_FRAMES,
    target_frames: int = TARGET_EXPORT_FRAMES,
    roi_radius: tuple[int, int, int] = DEFAULT_ROI_RADIUS,
    writer: Callable[[Path, list[np.ndarray], int], None] | None = None,
    provider: Callable[[str, int], tuple[np.ndarray | None, np.ndarray | None]] | None = None,
    on_progress: Callable[[int, int], None] | None = None,
) -> Path:
    """Export an MP4 following ``track_id`` with a synced feature plot.

    The export is BOUNDED and cheap per frame so it does not freeze on full-volume
    lattice data:

    - **Subsampling**: long tracks are first capped at ``max_frames`` then evenly
      subsampled to ``target_frames`` (so a 300-frame track does not perform 300
      full-volume reads). Short tracks stay frame-exact. The chosen vs available
      frame count is logged.
    - **Per-frame ROI**: each frame's volume is cropped to ``roi_radius`` around
      the track centroid (from the centroid columns, falling back to the object
      bbox in the label volume) BEFORE normalize/projection, so only the
      (unavoidable) file read touches the full volume.
    - **Progress**: ``on_progress(done, total)`` is called after each frame so the
      app can show progress.

    ``writer``/``provider`` are injectable for testing (default writer needs
    ffmpeg via imageio; default provider loads volumes via the napari loader).

    Raises ``ValueError`` with a specific message (which timepoint / what shape)
    when a frame's volume cannot be rendered, instead of silently emitting black
    frames, so the failure surfaces in the UI status line.
    """
    centroid_cols = detect_centroid_columns(store.all_columns()) if hasattr(store, "all_columns") else {}
    columns = [feature, "object_id"] + ([color_by] if color_by else []) + list(centroid_cols.values())
    # De-duplicate while preserving order (feature/color_by may also be a centroid).
    columns = list(dict.fromkeys(columns))
    df = store.get_track_timeseries([track_id], columns, scene=scene)
    if df is None or len(df) == 0:
        raise ValueError(
            f"No data for track {track_id} in scene {scene!r}. "
            f"Check the track exists and {feature!r} is a valid feature column."
        )
    df = df.sort_values("timepoint")
    if max_frames:
        df = df.head(max_frames)

    n_available = len(df)
    keep = subsample_indices(n_available, target_frames)
    df = df.iloc[keep]
    if len(df) < n_available:
        logger.info(
            "Track %s movie: using %d of %d frames (subsampled to target %d).",
            track_id,
            len(df),
            n_available,
            target_frames,
        )
    else:
        logger.info("Track %s movie: using all %d frames.", track_id, len(df))

    times = df["timepoint"].tolist()
    values = df[feature].tolist()
    categories = df[color_by].tolist() if color_by and color_by in df.columns else None
    have_centroids = bool(centroid_cols) and all(c in df.columns for c in centroid_cols.values())

    if provider is None:
        provider = _build_volume_provider(raw_dir, mask_dir, source_type, voxel_size)

    frames: list[np.ndarray] = []
    n_blank = 0
    total = len(df)
    for done, row in enumerate(df.itertuples(index=False), start=1):
        t = int(row.timepoint)
        object_id = int(row.object_id)
        img, lbl = provider(scene, t)
        center = _row_centroid_voxels(row, centroid_cols, voxel_size) if have_centroids else None
        try:
            img_roi, lbl_roi = crop_volume_roi(img, lbl, object_id, center, radius_zyx=roi_radius)
            image_panel = render_track_frame(img_roi, lbl_roi, object_id, thumb=thumb)
        except ValueError as exc:
            img_shape = None if img is None else getattr(img, "shape", None)
            lbl_shape = None if lbl is None else getattr(lbl, "shape", None)
            raise ValueError(
                f"Failed to render track {track_id} at timepoint {t} (scene {scene!r}): "
                f"{exc} [intensity shape={img_shape}, label shape={lbl_shape}]"
            ) from exc
        if img is None and lbl is None:
            n_blank += 1
        plot_panel = render_feature_plot_frame(times, values, current_t=t, categories=categories, feature_name=feature)
        frames.append(composite_frame(image_panel, plot_panel))
        if on_progress is not None:
            on_progress(done, total)

    if frames and n_blank == len(frames):
        raise ValueError(
            f"Could not load any volume for track {track_id} in scene {scene!r} "
            f"(raw_dir={raw_dir!r}, mask_dir={mask_dir!r}, source_type={source_type!r}). "
            f"All {len(frames)} frames would be black — check the raw/mask paths and that "
            f"the scene folder resolves to a loadable position."
        )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    (writer or _write_movie)(output_path, frames, fps)
    return output_path
