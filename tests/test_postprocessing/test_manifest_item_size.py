"""Regression test for the network-copy KeyError on plugin artifacts.

`copy_zarr_outputs_to_network` read `item['size_mb']` directly, but plugin
per-label `.npy` artifacts (thickness maps, theta profiles, ...) are built
without that key, so postprocess "finished with errors" on every such artifact.
`_resolve_item_size_mb` now tolerates a missing key.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from bfs2.postprocessing.manifest_generator import _resolve_item_size_mb


@pytest.mark.unit
class TestResolveItemSizeMb:
    def test_uses_precomputed_size(self, tmp_path: Path):
        assert _resolve_item_size_mb({"size_mb": 12.5}, tmp_path / "whatever") == 12.5

    def test_missing_key_measures_file(self, tmp_path: Path):
        f = tmp_path / "thickness_map.npy"
        f.write_bytes(b"\0" * (2 * 1024 * 1024))  # 2 MB
        assert _resolve_item_size_mb({}, f) == pytest.approx(2.0, abs=0.01)

    def test_missing_key_measures_directory(self, tmp_path: Path):
        d = tmp_path / "store"
        (d / "sub").mkdir(parents=True)
        (d / "a").write_bytes(b"\0" * (1024 * 1024))
        (d / "sub" / "b").write_bytes(b"\0" * (1024 * 1024))
        assert _resolve_item_size_mb({}, d) == pytest.approx(2.0, abs=0.01)

    def test_missing_source_returns_zero(self, tmp_path: Path):
        assert _resolve_item_size_mb({}, tmp_path / "does_not_exist.npy") == 0.0
