"""The CP3 denoise runner writes an output that could pass 4 GiB as BigTIFF.

Its saver wrote every denoised stack with ``imwrite(..., compression=zstd)``,
which is classic TIFF for compressed data whatever the size, so a stack whose
file passed 4 GiB raised ``struct.error`` half-written.
"""

from __future__ import annotations

import numpy as np
import pytest
import tifffile

from bfs2.preprocessing import denoise_cp3_runner as runner


@pytest.mark.unit
def test_runner_bigtiff_limit_is_the_bfs2_limit():
    """Test that the runner's inlined limit equals bfs2's (the runner cannot import it)."""
    from bfs2.utils.tiff_writer import BIGTIFF_ABOVE_BYTES

    assert runner._BIGTIFF_ABOVE_BYTES == BIGTIFF_ABOVE_BYTES


@pytest.mark.unit
@pytest.mark.parametrize(("limit", "big"), [(0, True), (None, False)])
def test_pipelined_saver_writes_bigtiff_only_above_the_limit(tmp_path, monkeypatch, limit, big):
    """Test that the async saver picks BigTIFF from the stack's size, and keeps classic TIFF below it."""
    if limit is not None:
        monkeypatch.setattr(runner, "_BIGTIFF_ABOVE_BYTES", limit, raising=False)
    vol = np.arange(5 * 12 * 9, dtype=np.uint16).reshape(5, 12, 9)
    saver = runner.PipelinedSaver(max_pending=1, max_workers=1)
    path = tmp_path / "out.tif"
    saver.save_async(str(path), vol, compression="zstd")
    assert saver.shutdown() == 0
    with tifffile.TiffFile(path) as tif:
        assert tif.is_bigtiff is big
        assert tif.series[0].axes == "ZYX"
    np.testing.assert_array_equal(tifffile.imread(path), vol)
