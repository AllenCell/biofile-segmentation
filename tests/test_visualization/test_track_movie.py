"""Unit tests for per-track MP4 export frame builders and orchestrator."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bfs2.analytics.track_data import TrackDataStore, discover_sources
from bfs2.visualization.track_movie import (
    composite_frame,
    crop_volume_roi,
    detect_centroid_columns,
    export_track_movie,
    normalize_zyx_volume,
    render_feature_plot_frame,
    render_track_frame,
    render_volume_panel,
    roi_slices,
    subsample_indices,
)


def _volume(object_id: int = 1) -> tuple[np.ndarray, np.ndarray]:
    img = np.random.default_rng(0).random((4, 16, 16)).astype(np.float32)
    lbl = np.zeros((4, 16, 16), dtype=np.int32)
    lbl[1:3, 4:10, 4:10] = object_id
    return img, lbl


@pytest.mark.unit
def test_render_track_frame_returns_rgb():
    img, lbl = _volume(object_id=1)
    frame = render_track_frame(img, lbl, object_id=1, thumb=64)
    assert frame.dtype == np.uint8
    assert frame.ndim == 3 and frame.shape[2] == 3
    assert frame.shape[0] == 64


@pytest.mark.unit
def test_render_track_frame_missing_object_falls_back_to_volume_mip():
    # Object absent from labels but the intensity volume loaded -> render the
    # full-volume MIP (non-black) instead of going black (F8 dark-panel fix).
    img, lbl = _volume(object_id=1)
    frame = render_track_frame(img, lbl, object_id=999, thumb=64)
    assert frame.dtype == np.uint8
    assert frame.shape[0] == 64
    assert int(frame.sum()) > 0


@pytest.mark.unit
def test_render_track_frame_object_crop_without_track_data():
    # No track data is needed: the object is located in the per-frame LABEL
    # volume purely by object_id, and the crop differs from the whole-volume MIP.
    img, lbl = _volume(object_id=7)
    crop_frame = render_track_frame(img, lbl, object_id=7, thumb=64)
    mip_frame = render_track_frame(img, lbl, object_id=999, thumb=64)
    assert int(crop_frame.sum()) > 0
    # Contour (yellow) is drawn for the located object but never for the MIP.
    assert not np.array_equal(crop_frame, mip_frame)


@pytest.mark.unit
def test_render_track_frame_none_volume_is_blank():
    frame = render_track_frame(None, None, object_id=1, thumb=32)
    assert frame.shape[0] == 32
    assert int(frame.sum()) == 0


@pytest.mark.unit
def test_render_feature_plot_frame_shape():
    frame = render_feature_plot_frame([0, 1, 2], [10.0, 11.0, 12.0], current_t=1, width=300, height=120)
    assert frame.dtype == np.uint8
    assert frame.ndim == 3 and frame.shape[2] == 3


@pytest.mark.unit
def test_render_feature_plot_frame_empty():
    frame = render_feature_plot_frame([], [], current_t=0)
    assert frame.dtype == np.uint8


@pytest.mark.unit
def test_composite_frame_concatenates_width():
    left = np.zeros((64, 100, 3), dtype=np.uint8)
    right = np.zeros((128, 200, 3), dtype=np.uint8)
    out = composite_frame(left, right)
    assert out.shape[0] == 128
    assert out.shape[2] == 3
    assert out.shape[1] > 200


def _make_store(root: Path) -> TrackDataStore:
    feat = root / "features"
    feat.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "scene_id": ["S0"] * 3,
            "timepoint": [0, 1, 2],
            "object_id": [1, 1, 1],
            "volume": [10.0, 11.0, 12.0],
        }
    ).to_parquet(feat / "features.parquet")
    trk = root / "tracked" / "Position_S0"
    trk.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "scene_id": ["Position_S0"] * 3,
            "timepoint": [0, 1, 2],
            "object_id": [1, 1, 1],
            "track_id": [100, 100, 100],
            "parent_id": [-1, -1, -1],
        }
    ).to_csv(trk / "object_id_to_track_id.csv", index=False)
    return TrackDataStore(discover_sources(root))


@pytest.mark.unit
def test_export_track_movie_writes_file(tmp_path):
    store = _make_store(tmp_path)
    img, lbl = _volume(object_id=1)
    written = {}

    def fake_writer(path, frames, fps):
        written["path"] = path
        written["n"] = len(frames)
        Path(path).write_bytes(b"FAKEMP4")

    out = export_track_movie(
        store,
        scene="S0",
        track_id=100,
        feature="volume",
        raw_dir="",
        mask_dir="",
        output_path=tmp_path / "out" / "track100.mp4",
        provider=lambda s, t: (img, lbl),
        writer=fake_writer,
    )
    assert out.exists()
    assert written["n"] == 3  # one frame per timepoint


@pytest.mark.unit
def test_export_track_movie_unknown_track_raises(tmp_path):
    store = _make_store(tmp_path)
    with pytest.raises(ValueError, match="No data for track"):
        export_track_movie(
            store,
            scene="S0",
            track_id=999,
            feature="volume",
            raw_dir="",
            mask_dir="",
            output_path=tmp_path / "x.mp4",
            provider=lambda s, t: (None, None),
            writer=lambda p, f, fps: Path(p).write_bytes(b""),
        )


@pytest.mark.unit
def test_export_track_movie_respects_max_frames(tmp_path):
    store = _make_store(tmp_path)
    img, lbl = _volume(object_id=1)
    counted = {}

    def fake_writer(path, frames, fps):
        counted["n"] = len(frames)
        Path(path).write_bytes(b"x")

    export_track_movie(
        store,
        scene="S0",
        track_id=100,
        feature="volume",
        raw_dir="",
        mask_dir="",
        output_path=tmp_path / "m.mp4",
        max_frames=2,
        provider=lambda s, t: (img, lbl),
        writer=fake_writer,
    )
    assert counted["n"] == 2


@pytest.mark.unit
def test_normalize_zyx_volume_passthrough_odd_3d_shape():
    # A real per-frame lattice shape (Z largest) must NOT be transposed/squeezed.
    vol = np.zeros((37, 11, 13), dtype=np.float32)
    out = normalize_zyx_volume(vol)
    assert out.shape == (37, 11, 13)


@pytest.mark.unit
def test_normalize_zyx_volume_squeezes_singleton_axes():
    assert normalize_zyx_volume(np.zeros((1, 8, 9, 10), dtype=np.float32)).shape == (8, 9, 10)
    assert normalize_zyx_volume(np.zeros((8, 9, 10, 1), dtype=np.float32)).shape == (8, 9, 10)
    assert normalize_zyx_volume(np.zeros((9, 10), dtype=np.float32)).shape == (1, 9, 10)


@pytest.mark.unit
def test_normalize_zyx_volume_bad_shape_raises():
    with pytest.raises(ValueError, match="3D"):
        normalize_zyx_volume(np.zeros((2, 3, 4, 5), dtype=np.float32))


@pytest.mark.unit
def test_render_volume_panel_odd_shape_is_non_black():
    rng = np.random.default_rng(0)
    vol = (rng.random((37, 11, 13)) * 200 + 20).astype(np.float32)
    panel = render_volume_panel(vol, thumb=48)
    assert panel.dtype == np.uint8
    assert panel.shape[0] == 48
    assert panel.shape[2] == 3
    assert int(panel.sum()) > 0  # dark-but-loaded volume renders visibly


@pytest.mark.unit
def test_render_track_frame_4d_timepoint_odd_shape_non_black():
    # Index the timepoint from a 4D (T, Z, Y, X) array with an odd per-frame
    # shape; with no object present in the (empty) labels it must still produce
    # a non-black orthogonal-projection frame.
    rng = np.random.default_rng(1)
    stack = (rng.random((3, 37, 11, 13)) * 150 + 30).astype(np.float32)
    img_t = stack[2]  # one (Z, Y, X) timepoint
    lbl_t = np.zeros((37, 11, 13), dtype=np.int32)  # object absent -> MIP fallback
    frame = render_track_frame(img_t, lbl_t, object_id=5, thumb=48)
    assert frame.dtype == np.uint8
    assert frame.shape[0] == 48
    assert int(frame.sum()) > 0


@pytest.mark.unit
def test_export_track_movie_all_black_reports_clear_error(tmp_path):
    # Genuinely bad input: the volume never loads for any timepoint, so every
    # frame would be black -> the export must raise a specific, actionable error.
    store = _make_store(tmp_path)
    with pytest.raises(ValueError, match="would be black"):
        export_track_movie(
            store,
            scene="S0",
            track_id=100,
            feature="volume",
            raw_dir="/no/such/raw",
            mask_dir="/no/such/mask",
            output_path=tmp_path / "black.mp4",
            provider=lambda s, t: (None, None),
            writer=lambda p, f, fps: Path(p).write_bytes(b""),
        )


@pytest.mark.unit
def test_export_track_movie_bad_volume_shape_reports_timepoint(tmp_path):
    # A provider returning an un-reducible 4D volume -> the export surfaces which
    # timepoint and what shape failed (no opaque/black output).
    store = _make_store(tmp_path)
    bad = np.zeros((2, 3, 4, 5), dtype=np.float32)
    with pytest.raises(ValueError, match="timepoint"):
        export_track_movie(
            store,
            scene="S0",
            track_id=100,
            feature="volume",
            raw_dir="",
            mask_dir="",
            output_path=tmp_path / "bad.mp4",
            provider=lambda s, t: (bad, None),
            writer=lambda p, f, fps: Path(p).write_bytes(b""),
        )


# --------------------------------------------------------------------------- #
# F62 — bounded / cheap-per-frame export
# --------------------------------------------------------------------------- #
@pytest.mark.unit
def test_subsample_indices_short_track_is_exact():
    # A track shorter than the target keeps every frame in order.
    assert subsample_indices(5, 150) == [0, 1, 2, 3, 4]


@pytest.mark.unit
def test_subsample_indices_long_track_reduced_to_target():
    idx = subsample_indices(300, 150)
    assert len(idx) <= 150
    assert idx[0] == 0
    assert idx[-1] == 299  # first and last frame always kept
    assert idx == sorted(set(idx))  # strictly increasing, no duplicates


@pytest.mark.unit
def test_subsample_indices_empty():
    assert subsample_indices(0, 150) == []


@pytest.mark.unit
def test_roi_slices_centered_window_is_clamped():
    sl = roi_slices((40, 40, 40), center_zyx=(20, 5, 35), radius_zyx=(4, 4, 4))
    assert sl[0] == slice(16, 25)  # centered, in-bounds
    assert sl[1] == slice(1, 10)  # clamped at the low edge
    assert sl[2] == slice(31, 40)  # clamped at the high edge


@pytest.mark.unit
def test_roi_slices_none_center_returns_full_extent():
    sl = roi_slices((10, 12, 14), center_zyx=None, radius_zyx=(2, 2, 2))
    assert sl == (slice(0, 10), slice(0, 12), slice(0, 14))


@pytest.mark.unit
def test_crop_volume_roi_centroid_keeps_projection_object_centered():
    # A small object placed off-center; a centroid-driven ROI must shrink the
    # crop to a window around it, not return the whole big volume.
    img = np.zeros((40, 60, 60), dtype=np.float32)
    lbl = np.zeros((40, 60, 60), dtype=np.int32)
    img[18:22, 48:52, 48:52] = 200.0
    lbl[18:22, 48:52, 48:52] = 3
    center = (20.0, 50.0, 50.0)
    img_roi, lbl_roi = crop_volume_roi(img, lbl, object_id=3, center_zyx=center, radius_zyx=(6, 6, 6))
    assert img_roi.shape == (13, 13, 13)  # 2*6+1, clamped to bounds
    assert lbl_roi.shape == (13, 13, 13)
    # The object survives the crop (the ROI is centered on it).
    assert int((lbl_roi == 3).sum()) > 0
    assert float(img_roi.max()) == 200.0


@pytest.mark.unit
def test_crop_volume_roi_falls_back_to_object_bbox():
    # No centroid given -> the window is centered on the object's label bbox.
    img = np.zeros((30, 40, 40), dtype=np.float32)
    lbl = np.zeros((30, 40, 40), dtype=np.int32)
    img[10:14, 30:34, 30:34] = 150.0
    lbl[10:14, 30:34, 30:34] = 9
    img_roi, lbl_roi = crop_volume_roi(img, lbl, object_id=9, center_zyx=None, radius_zyx=(5, 5, 5))
    assert img_roi.shape[0] < 30 and img_roi.shape[1] < 40 and img_roi.shape[2] < 40
    assert int((lbl_roi == 9).sum()) > 0


@pytest.mark.unit
def test_crop_volume_roi_no_center_no_labels_returns_full():
    img = np.zeros((8, 9, 10), dtype=np.float32)
    img_roi, lbl_roi = crop_volume_roi(img, None, object_id=1, center_zyx=None)
    assert img_roi.shape == (8, 9, 10)
    assert lbl_roi is None


@pytest.mark.unit
def test_detect_centroid_columns_by_axis_token():
    cols = ["volume", "gpu_centroid_z_um_0", "gpu_centroid_y_um_0", "gpu_centroid_x_um_0", "zscore_intensity"]
    mapping = detect_centroid_columns(cols)
    assert mapping == {
        "z": "gpu_centroid_z_um_0",
        "y": "gpu_centroid_y_um_0",
        "x": "gpu_centroid_x_um_0",
    }


def _make_long_store(root: Path, n: int) -> TrackDataStore:
    feat = root / "features"
    feat.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "scene_id": ["S0"] * n,
            "timepoint": list(range(n)),
            "object_id": [1] * n,
            "volume": [float(i) for i in range(n)],
        }
    ).to_parquet(feat / "features.parquet")
    trk = root / "tracked" / "Position_S0"
    trk.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "scene_id": ["Position_S0"] * n,
            "timepoint": list(range(n)),
            "object_id": [1] * n,
            "track_id": [100] * n,
            "parent_id": [-1] * n,
        }
    ).to_csv(trk / "object_id_to_track_id.csv", index=False)
    return TrackDataStore(discover_sources(root))


@pytest.mark.unit
def test_export_track_movie_subsamples_long_track(tmp_path):
    # A 300-frame track must be reduced to <= target_frames (not 300 reads).
    store = _make_long_store(tmp_path, 300)
    img, lbl = _volume(object_id=1)
    reads = {"n": 0}
    counted = {}

    def counting_provider(s, t):
        reads["n"] += 1
        return img, lbl

    def fake_writer(path, frames, fps):
        counted["n"] = len(frames)
        Path(path).write_bytes(b"x")

    export_track_movie(
        store,
        scene="S0",
        track_id=100,
        feature="volume",
        raw_dir="",
        mask_dir="",
        output_path=tmp_path / "long.mp4",
        target_frames=40,
        provider=counting_provider,
        writer=fake_writer,
    )
    assert counted["n"] <= 40
    assert reads["n"] == counted["n"]  # one full-volume read per kept frame only


@pytest.mark.unit
def test_export_track_movie_default_fps_is_presentation_friendly(tmp_path):
    # F72: the default fps must be a slower, presentation-friendly value (7), and
    # the writer must actually receive it (fps reaches imageio).
    store = _make_store(tmp_path)
    img, lbl = _volume(object_id=1)
    captured = {}

    def fake_writer(path, frames, fps):
        captured["fps"] = fps
        Path(path).write_bytes(b"x")

    export_track_movie(
        store,
        scene="S0",
        track_id=100,
        feature="volume",
        raw_dir="",
        mask_dir="",
        output_path=tmp_path / "default_fps.mp4",
        provider=lambda s, t: (img, lbl),
        writer=fake_writer,
    )
    assert captured["fps"] == 7


@pytest.mark.unit
def test_export_track_movie_fps_override_reaches_writer(tmp_path):
    # A passed fps overrides the default and flows through to the writer.
    store = _make_store(tmp_path)
    img, lbl = _volume(object_id=1)
    captured = {}

    def fake_writer(path, frames, fps):
        captured["fps"] = fps
        Path(path).write_bytes(b"x")

    export_track_movie(
        store,
        scene="S0",
        track_id=100,
        feature="volume",
        raw_dir="",
        mask_dir="",
        output_path=tmp_path / "fast.mp4",
        fps=24,
        provider=lambda s, t: (img, lbl),
        writer=fake_writer,
    )
    assert captured["fps"] == 24


@pytest.mark.unit
def test_export_track_movie_calls_on_progress(tmp_path):
    store = _make_store(tmp_path)
    img, lbl = _volume(object_id=1)
    progress: list[tuple[int, int]] = []

    export_track_movie(
        store,
        scene="S0",
        track_id=100,
        feature="volume",
        raw_dir="",
        mask_dir="",
        output_path=tmp_path / "p.mp4",
        provider=lambda s, t: (img, lbl),
        writer=lambda p, f, fps: Path(p).write_bytes(b"x"),
        on_progress=lambda done, total: progress.append((done, total)),
    )
    # Called once per frame, monotonically, ending at total == total.
    assert len(progress) == 3
    assert [p[0] for p in progress] == [1, 2, 3]
    assert all(total == 3 for _, total in progress)


@pytest.mark.unit
def test_row_center_rejects_voxel_size_with_wrong_arity():
    """Test that a voxel_size without exactly three axes is rejected.

    The zip below the check uses strict=True, but that cannot cover the early
    `return None` paths: a two-element voxel_size previously raised IndexError
    from deep inside the loop, and a four-element one silently ignored the extra.
    """
    from bfs2.visualization.track_movie import _row_centroid_voxels

    row = {"centroid_z_um": 1.0, "centroid_y_um": 2.0, "centroid_x_um": 3.0}
    cols = {"z": "centroid_z_um", "y": "centroid_y_um", "x": "centroid_x_um"}

    for bad in ((1.0, 1.0), (1.0, 1.0, 1.0, 1.0)):
        with pytest.raises(ValueError, match=r"exactly 3 values in \(z, y, x\) order"):
            _row_centroid_voxels(row, cols, bad)
