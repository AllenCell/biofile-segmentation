"""
Per-track MP4 export for the Data Viewer.

Renders a cropped orthogonal-projection movie that follows a single track over
time (object mask contour drawn) alongside a synchronized feature-vs-time plot
with a moving playhead. Reuses the pure rendering helpers from
:mod:`bfs2.visualization.contact_sheet` (PR #465) for cropping/projection and the
source-agnostic ``load_position_data_auto`` loader for TIF/OME-Zarr volumes.

The frame builders are pure (operate on numpy arrays) and unit-tested; the
orchestrator ``export_track_movie`` writes the file and is covered with a stubbed
writer so CI needs no ffmpeg.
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
    "export_track_movie",
    "render_feature_plot_frame",
    "render_track_frame",
]

# Cap to keep exports bounded (mirrors visualize.py MAX_EXPORT_FRAMES intent).
MAX_EXPORT_FRAMES = 600


def render_track_frame(
    img_zyx: np.ndarray | None,
    lbl_zyx: np.ndarray | None,
    object_id: int,
    thumb: int = 128,
    contour_rgb: tuple[int, int, int] = (255, 255, 0),
) -> np.ndarray:
    """Render one timepoint's xy|xz|yz projection strip for ``object_id``.

    Returns a ``(thumb, 3*thumb + 2*gap, 3)`` uint8 RGB image. When the object
    is absent (or volumes are missing) a black panel of the same size is returned
    so the movie keeps a constant frame size.
    """
    blank = np.zeros((thumb, 3 * thumb + 4, 3), dtype=np.uint8)
    if lbl_zyx is None:
        return blank
    crop = cs.crop_to_object(img_zyx, lbl_zyx, int(object_id))
    if crop is None:
        return blank
    intensity_crop, mask_crop = crop
    return cs.build_object_panel(intensity_crop, mask_crop, thumb=thumb, contour_rgb=contour_rgb)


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
    fps: int = 10,
    thumb: int = 128,
    max_frames: int = MAX_EXPORT_FRAMES,
    writer: Callable[[Path, list[np.ndarray], int], None] | None = None,
    provider: Callable[[str, int], tuple[np.ndarray | None, np.ndarray | None]] | None = None,
) -> Path:
    """Export an MP4 following ``track_id`` with a synced feature plot.

    ``writer``/``provider`` are injectable for testing (default writer needs
    ffmpeg via imageio; default provider loads volumes via the napari loader).
    """
    columns = [feature, "object_id"] + ([color_by] if color_by else [])
    df = store.get_track_timeseries([track_id], columns, scene=scene)
    if df is None or len(df) == 0:
        raise ValueError(
            f"No data for track {track_id} in scene {scene!r}. "
            f"Check the track exists and {feature!r} is a valid feature column."
        )
    df = df.sort_values("timepoint")
    if max_frames:
        df = df.head(max_frames)

    times = df["timepoint"].tolist()
    values = df[feature].tolist()
    categories = df[color_by].tolist() if color_by and color_by in df.columns else None

    if provider is None:
        provider = _build_volume_provider(raw_dir, mask_dir, source_type, voxel_size)

    frames: list[np.ndarray] = []
    for row in df.itertuples(index=False):
        t = int(row.timepoint)
        object_id = int(row.object_id)
        img, lbl = provider(scene, t)
        image_panel = render_track_frame(img, lbl, object_id, thumb=thumb)
        plot_panel = render_feature_plot_frame(times, values, current_t=t, categories=categories, feature_name=feature)
        frames.append(composite_frame(image_panel, plot_panel))

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    (writer or _write_movie)(output_path, frames, fps)
    return output_path
