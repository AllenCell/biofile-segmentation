"""Unit tests for per-track MP4 export frame builders and orchestrator."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bfs2.analytics.track_data import TrackDataStore, discover_sources
from bfs2.visualization.track_movie import (
    composite_frame,
    export_track_movie,
    render_feature_plot_frame,
    render_track_frame,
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
def test_render_track_frame_missing_object_is_blank():
    img, lbl = _volume(object_id=1)
    frame = render_track_frame(img, lbl, object_id=999, thumb=64)
    assert frame.dtype == np.uint8
    assert frame.shape[0] == 64
    assert int(frame.sum()) == 0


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
