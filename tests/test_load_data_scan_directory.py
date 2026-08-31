"""Unit tests for ``scan_directory_for_files`` in the Load Data page.

Covers directory-based zarr-store discovery (v2 and v3), ``.geff`` skipping,
and the empty-scan guard that previously crashed the file table with
``KeyError: 'selected'``. The scan's per-scene expansion needs the Streamlit
runtime, so it is monkeypatched to an identity to keep these tests pure.
"""

from __future__ import annotations

from pathlib import Path

import pytest


def _import_module():
    try:
        from bfs2.ui.streamlit_app.pages import load_data
    except ImportError as exc:  # pragma: no cover - env without Streamlit
        pytest.skip(f"load_data page unavailable: {exc}")
    return load_data


def _make_v3_zarr(path: Path) -> None:
    """A minimal Zarr v3 store: a single consolidated ``zarr.json`` at root."""
    path.mkdir(parents=True, exist_ok=True)
    (path / "zarr.json").write_text("{}")


def _make_v2_zarr(path: Path) -> None:
    """A minimal Zarr v2 group store: ``.zgroup`` at root."""
    path.mkdir(parents=True, exist_ok=True)
    (path / ".zgroup").write_text("{}")


@pytest.fixture
def scan(monkeypatch):
    load_data = _import_module()
    # The per-scene expansion reads Streamlit session state; bypass it so the
    # skeleton frame (one row per discovered input) is returned as-is.
    monkeypatch.setattr(load_data, "_expand_paths_to_per_scene_rows", lambda df: df)
    return load_data.scan_directory_for_files


@pytest.mark.unit
class TestScanDirectoryForFiles:
    def test_discovers_v3_zarr_stores(self, scan, tmp_path: Path):
        _make_v3_zarr(tmp_path / "a.zarr")
        _make_v3_zarr(tmp_path / "b.zarr")
        df = scan(str(tmp_path))
        assert sorted(Path(p).name for p in df["path"]) == ["a.zarr", "b.zarr"]

    def test_discovers_v2_zarr_stores(self, scan, tmp_path: Path):
        _make_v2_zarr(tmp_path / "legacy.zarr")
        df = scan(str(tmp_path))
        assert [Path(p).name for p in df["path"]] == ["legacy.zarr"]

    def test_skips_geff_sidecars(self, scan, tmp_path: Path):
        # .geff exports are Zarr stores too, but hold tracking graphs — skip them.
        _make_v3_zarr(tmp_path / "sample.zarr")
        _make_v3_zarr(tmp_path / "sample.geff")
        df = scan(str(tmp_path))
        assert [Path(p).name for p in df["path"]] == ["sample.zarr"]

    def test_does_not_descend_into_zarr_store(self, scan, tmp_path: Path):
        # A nested resolution level inside the store must not become its own row.
        store = tmp_path / "img.zarr"
        _make_v3_zarr(store)
        _make_v3_zarr(store / "0")
        df = scan(str(tmp_path))
        assert [Path(p).name for p in df["path"]] == ["img.zarr"]

    def test_discovers_regular_files(self, scan, tmp_path: Path):
        (tmp_path / "movie.nd2").write_bytes(b"")
        (tmp_path / "scan.czi").write_bytes(b"")
        df = scan(str(tmp_path))
        assert sorted(Path(p).name for p in df["path"]) == ["movie.nd2", "scan.czi"]

    def test_empty_directory_returns_shaped_frame(self, scan, tmp_path: Path):
        # Regression: a folder with no supported inputs must yield a frame that
        # still has the 'selected'/'valid' columns the file table reads, not a
        # column-less DataFrame that raises KeyError: 'selected'.
        df = scan(str(tmp_path))
        assert len(df) == 0
        for col in ("path", "selected", "valid"):
            assert col in df.columns

    def test_ignores_unsupported_files(self, scan, tmp_path: Path):
        (tmp_path / "notes.txt").write_text("hello")
        (tmp_path / "config.json").write_text("{}")
        df = scan(str(tmp_path))
        assert len(df) == 0

    def test_discovers_plugin_backed_formats(self, scan, tmp_path: Path):
        # Leica LIF and DeltaVision ship by default, so a scan must surface them
        # alongside the formats BFS2 has always read.
        for name in ("sample.lif", "img.dv", "legacy.r3d"):
            (tmp_path / name).write_bytes(b"")
        df = scan(str(tmp_path))
        assert sorted(Path(p).name for p in df["path"]) == ["img.dv", "legacy.r3d", "sample.lif"]

    def test_treats_sldy_bundle_as_a_directory_input(self, scan, tmp_path: Path):
        # .sldy is directory-shaped: the bundle is the input and its frame files
        # must not each become a row.
        bundle = tmp_path / "capture.sldy"
        (bundle / "inner").mkdir(parents=True)
        (bundle / "inner" / "frame.npy").write_bytes(b"")
        df = scan(str(tmp_path))
        assert [Path(p).name for p in df["path"]] == ["capture.sldy"]

    def test_ignores_bfs_own_output_artifacts(self, scan, tmp_path: Path):
        # Regression: bioio-bioformats declares .csv/.txt/.xml/.cfg/.dat among
        # its 162 extensions. Pointing a scan at an output folder must never
        # turn BFS2's own params/manifest/feature files into image inputs.
        for name in (
            "processing_parameters.csv",
            "manifest.json",
            "features.parquet",
            "meta.xml",
            "tool.cfg",
            "raw.dat",
            "run.log",
        ):
            (tmp_path / name).write_text("")
        (tmp_path / "real.lif").write_bytes(b"")
        df = scan(str(tmp_path))
        assert [Path(p).name for p in df["path"]] == ["real.lif"]
