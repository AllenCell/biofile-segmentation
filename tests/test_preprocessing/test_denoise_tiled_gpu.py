"""Tests for the GPU-resident port of Cellpose 3's tiled inference loop.

The geometry helpers are pure NumPy and run everywhere. ``run_net_tiled_gpu``
is exercised on the CPU with a stub network whose output is analytically known,
so the tiling/averaging arithmetic is checked without torch CUDA or Cellpose.
The comparison against upstream ``cellpose.core.run_net`` is guarded by
``importorskip`` — CI installs neither cellpose nor torch.
"""

import numpy as np
import pytest

from bfs2.preprocessing.denoise_tiled_gpu import pad_yx, run_net_tiled_gpu, taper_mask, tile_starts


@pytest.mark.unit
def test_pad_yx_pads_to_a_multiple_of_16_plus_one_extra_block():
    """Test that padding makes the axis divisible by 16 with a 16 px border."""
    ypad1, ypad2, xpad1, xpad2 = pad_yx(970, 1014)

    assert (970 + ypad1 + ypad2) % 16 == 0
    assert (1014 + xpad1 + xpad2) % 16 == 0
    assert (ypad1, ypad2, xpad1, xpad2) == (11, 11, 13, 13)


@pytest.mark.unit
def test_pad_yx_on_an_already_aligned_axis_adds_only_the_border():
    """Test that a multiple-of-16 axis gets 8 px on each side and nothing more."""
    assert pad_yx(1024, 1024) == (8, 8, 8, 8)


@pytest.mark.unit
def test_tile_starts_covers_the_axis_with_overlapping_tiles():
    """Test that the last tile ends exactly at the axis length."""
    starts, extent = tile_starts(992, 224, 0.1)

    assert extent == 224
    assert starts[0] == 0
    assert starts[-1] + extent == 992
    assert len(starts) == 6
    assert all(np.diff(starts) < extent), "tiles must overlap"


@pytest.mark.unit
def test_tile_starts_returns_one_tile_when_the_axis_fits():
    """Test that an axis no larger than bsize is not tiled."""
    starts, extent = tile_starts(200, 224, 0.1)

    assert list(starts) == [0]
    assert extent == 200


@pytest.mark.unit
def test_tile_starts_clamps_the_overlap_fraction_like_cellpose():
    """Test that overlaps outside [0.05, 0.5] are clamped, not honoured."""
    assert len(tile_starts(992, 224, 0.0)[0]) == len(tile_starts(992, 224, 0.05)[0])
    assert len(tile_starts(992, 224, 0.9)[0]) == len(tile_starts(992, 224, 0.5)[0])


@pytest.mark.unit
def test_taper_mask_is_symmetric_and_peaks_at_the_tile_centre():
    """Test that the blend mask down-weights tile edges symmetrically."""
    mask = taper_mask(224, 224)

    assert mask.shape == (224, 224)
    assert np.allclose(mask, mask[::-1, :])
    assert np.allclose(mask, mask[:, ::-1])
    assert mask[112, 112] == mask.max()
    assert mask[0, 0] < 0.05 * mask.max()


@pytest.mark.unit
def test_run_net_tiled_gpu_reconstructs_the_input_through_an_identity_net():
    """Test that weighted tile averaging is exact: sum(w*x)/sum(w) == x.

    An identity network makes the expected output analytic, so this checks the
    tiling geometry, the padding/unpadding and the averaging arithmetic without
    needing Cellpose or a GPU.
    """
    torch = pytest.importorskip("torch")

    class _Identity(torch.nn.Module):
        nout = 1

        def forward(self, x):
            return x, None

    rng = np.random.default_rng(0)
    img = rng.random((3, 300, 260, 1)).astype(np.float32)

    out = run_net_tiled_gpu(_Identity(), img, device=torch.device("cpu"), batch_size=8, plane_chunk=2, bsize=224)

    assert out.shape == img.shape
    np.testing.assert_allclose(out, img, atol=1e-5)


@pytest.mark.unit
def test_run_net_tiled_gpu_rejects_a_non_zyxc_stack():
    """Test that a 3-D array is refused rather than silently mis-tiled."""
    pytest.importorskip("torch")

    with pytest.raises(ValueError, match="Lz, Ly, Lx, nchan"):
        run_net_tiled_gpu(object(), np.zeros((4, 64, 64), np.float32), device="cpu")


@pytest.mark.gpu
def test_run_net_tiled_gpu_matches_cellpose_run_net():
    """Test that the GPU port reproduces upstream ``core.run_net`` numerically."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("cellpose")
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")

    from cellpose.core import run_net

    try:  # Cellpose 4 dropped DenoiseModel; this needs the bfs2-cp3 environment.
        from cellpose.denoise import DenoiseModel
    except ImportError:
        pytest.skip("needs Cellpose 3 (bfs2-cp3 env)")

    model = DenoiseModel(model_type="denoise_cyto3", gpu=True, nchan=1, chan2=False)
    net = model.net
    device = next(net.parameters()).device

    rng = np.random.default_rng(0)
    img = rng.random((2, 300, 260, 1)).astype(np.float32)

    ref, _ = run_net(net, img, bsize=224, tile_overlap=0.1)
    got = run_net_tiled_gpu(net, img, device=device, batch_size=32, plane_chunk=2)

    assert got.shape == ref.shape
    # Differences are cuDNN algorithm selection across batch sizes, which
    # upstream itself shows between its own batch_size settings.
    assert np.abs(got - ref).max() < 1e-3 * float(np.ptp(ref))
