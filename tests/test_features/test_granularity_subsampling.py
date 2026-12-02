"""GPU granularity subsamples the image exactly as cp_measure does.

The GPU path used to ignore ``subsample_size`` and ``image_sample_size`` and
measure at full resolution, so it and cp_measure measured different things
(in 3-D the GPU worked on 64x the voxels with a structuring element 4x
smaller physically). The reference below is cp_measure 0.2.0's
``get_granularity`` with the GPU path's three remaining definitions swapped
in -- background opening over object voxels only, starting mean from the
background-subtracted image, reconstruction iterated until ``allclose`` -- so
the comparison isolates the subsampling.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("cp_measure")
scipy_ndimage = pytest.importorskip("scipy.ndimage")
morphology = pytest.importorskip("skimage.morphology")

from bfs2.features.cp_measure_gpu import measuregranularity as mg  # noqa: E402


@pytest.fixture
def numpy_gpu(monkeypatch):
    """Run the GPU branch of the module on NumPy arrays.

    The cupy names are pointed at NumPy/SciPy too, so the pre-change module
    (which called ``cp``/``cp_ndimage`` directly) runs here as well.
    """
    monkeypatch.setattr(mg, "GPU_AVAILABLE", True)
    monkeypatch.setattr(mg, "to_gpu", lambda arr, stream=None: arr)
    monkeypatch.setattr(mg, "cp", np, raising=False)
    monkeypatch.setattr(mg, "cp_ndimage", scipy_ndimage, raising=False)


def _reference(mask, pixels, subsample_size, image_sample_size, element_size, granular_spectrum_length):
    """cp_measure's get_granularity, sampling verbatim, with the GPU's three definitions."""
    ndi = scipy_ndimage
    orig_shape = np.array(pixels.shape)
    orig_mask = mask
    new_shape = orig_shape.copy()
    if subsample_size < 1:
        new_shape = (orig_shape * subsample_size).astype(int)
        coords = np.mgrid[tuple(slice(0, n) for n in new_shape)].astype(float) / subsample_size
        pixels = ndi.map_coordinates(pixels, coords, order=1)
        mask = ndi.map_coordinates(mask, coords, order=0).astype(orig_mask.dtype)
    else:
        pixels = pixels.copy()
        mask = mask.copy()
    if image_sample_size < 1:
        back_shape = new_shape * image_sample_size
        if pixels.ndim == 2:
            coords = np.mgrid[0 : back_shape[0], 0 : back_shape[1]].astype(float) / image_sample_size
        else:
            coords = np.mgrid[0 : new_shape[0], 0 : new_shape[1], 0 : new_shape[2]].astype(float) / subsample_size
        back_pixels = ndi.map_coordinates(pixels, coords, order=1)
        back_mask = ndi.map_coordinates(mask, coords, order=0) > 0  # GPU: object voxels only
    else:
        back_pixels = pixels
        back_mask = mask > 0  # GPU: object voxels only
        back_shape = new_shape
    footprint = (morphology.disk if pixels.ndim == 2 else morphology.ball)(element_size, dtype=bool)
    back_pixels_mask = np.zeros_like(back_pixels)
    back_pixels_mask[back_mask] = back_pixels[back_mask]
    back_pixels = morphology.erosion(back_pixels_mask, footprint=footprint)
    back_pixels_mask = np.zeros_like(back_pixels)
    back_pixels_mask[back_mask] = back_pixels[back_mask]
    back_pixels = morphology.dilation(back_pixels_mask, footprint=footprint)
    if image_sample_size < 1:
        coords = np.mgrid[tuple(slice(0, n) for n in new_shape)].astype(float)
        for d in range(pixels.ndim):
            coords[d] *= (back_shape[d] - 1) / (new_shape[d] - 1)
        back_pixels = ndi.map_coordinates(back_pixels, coords, order=1)
    pixels -= back_pixels
    pixels[pixels < 0] = 0

    footprint = (morphology.disk if pixels.ndim == 2 else morphology.ball)(1, dtype=bool)
    range_ = np.arange(1, np.max(orig_mask) + 1)

    def means(img):
        if img.shape != orig_mask.shape:  # cp_measure's 3-D restore to the original scale
            coords = np.mgrid[tuple(slice(0, n) for n in orig_shape)].astype(float)
            for d in range(img.ndim):
                coords[d] *= float(new_shape[d] - 1) / float(orig_shape[d] - 1)
            img = ndi.map_coordinates(img, coords, order=1)
        return np.asarray(ndi.mean(img, orig_mask, range_))

    start_mean = np.maximum(means(pixels), np.finfo(float).eps)  # GPU: background-subtracted
    current_mean = start_mean.copy()
    ero = pixels.copy()
    results = {}
    for granularity_id in range(1, granular_spectrum_length + 1):
        ero = morphology.erosion(ero, footprint=footprint)
        rec = mg._morphological_reconstruction_gpu(ero, pixels, footprint)  # GPU: allclose stop
        new_mean = means(rec)
        results[f"Granularity_{granularity_id}"] = (current_mean - new_mean) * 100 / start_mean
        current_mean = new_mean
    return results


def _volume(shape, n_objects, seed):
    rng = np.random.default_rng(seed)
    mask = np.zeros(shape, dtype=np.int32)
    zz = np.indices(shape)
    for label in range(1, n_objects + 1):
        centre = [rng.uniform(0.15 * n, 0.85 * n) for n in shape]
        radius = [rng.uniform(0.08 * n, 0.2 * n) for n in shape]
        inside = sum(((zz[d] - centre[d]) / radius[d]) ** 2 for d in range(len(shape))) <= 1
        mask[inside & (mask == 0)] = label
    labels = np.unique(mask[mask > 0])
    mask = (np.searchsorted(labels, mask) + 1) * (mask > 0)  # contiguous 1..N, as the wrapper hands it
    blobs = scipy_ndimage.gaussian_filter(rng.random(shape), 1.5)
    pixels = (0.2 * blobs / blobs.max() + 0.05 * rng.random(shape) + 0.3 * (mask > 0)).astype(np.float32)
    return mask.astype(np.int32), pixels


CASES = [
    # (shape, subsample, image_sample, element_size)
    ((12, 48, 52), 0.25, 0.25, 10),
    ((16, 40, 44), 0.5, 0.5, 2),
    ((16, 40, 44), 0.5, 1.0, 2),
    ((10, 36, 40), 1.0, 0.5, 2),
    ((96, 104), 0.25, 0.25, 10),
    ((80, 88), 0.5, 0.5, 3),
]


@pytest.mark.unit
@pytest.mark.parametrize("shape,subsample,image_sample,element_size", CASES)
def test_gpu_granularity_subsamples_like_cp_measure(numpy_gpu, shape, subsample, image_sample, element_size):
    """Test that the GPU spectrum equals cp_measure's subsampled spectrum under the GPU's definitions."""
    mask, pixels = _volume(shape, 9, seed=len(shape) * 10 + int(subsample * 4))
    result = mg.get_granularity_gpu(mask, pixels, subsample, image_sample, element_size, 8, use_gpu=True)
    expected = _reference(mask, pixels, subsample, image_sample, element_size, 8)

    assert list(result) == list(expected)
    for key in expected:
        np.testing.assert_allclose(result[key], expected[key], rtol=1e-10, atol=1e-10, err_msg=key)


@pytest.mark.unit
def test_gpu_granularity_measures_a_one_plane_volume_as_2d(numpy_gpu):
    """Test that a 2-D image stored as one plane gets the subsampled 2-D result, not cp_measure's all-NaN."""
    mask, pixels = _volume((96, 104), 7, seed=3)
    plane = mg.get_granularity_gpu(mask[None], pixels[None], 0.25, 0.25, 10, 6, use_gpu=True)
    expected = _reference(mask, pixels, 0.25, 0.25, 10, 6)

    for key in expected:
        np.testing.assert_allclose(plane[key], expected[key], rtol=1e-10, atol=1e-10, err_msg=key)


@pytest.mark.unit
def test_gpu_granularity_too_thin_to_subsample_is_nan_like_cp_measure(numpy_gpu):
    """Test that an axis that subsamples below 2 samples gives NaN for every object, as cp_measure does."""
    from cp_measure.core.measuregranularity import get_granularity

    mask, pixels = _volume((7, 40, 44), 5, seed=4)  # int(7 * 0.25) == 1
    result = mg.get_granularity_gpu(mask, pixels, 0.25, 0.25, 10, 4, use_gpu=True)
    expected = get_granularity(mask, pixels, 0.25, 0.25, 10, 4)

    assert list(result) == list(expected)
    for key in expected:
        assert len(result[key]) == int(mask.max()) and np.isnan(result[key]).all() and np.isnan(expected[key]).all()


@pytest.mark.unit
def test_gpu_granularity_restores_means_in_slabs(numpy_gpu, monkeypatch):
    """Test that restoring the per-object means a few planes at a time gives the one-pass values."""
    mask, pixels = _volume((16, 40, 44), 9, seed=5)
    whole = mg.get_granularity_gpu(mask, pixels, 0.5, 0.5, 2, 5, use_gpu=True)
    monkeypatch.setattr(mg, "_RESTORE_SLAB_VOXELS", 3 * 40 * 44)
    slabs = mg.get_granularity_gpu(mask, pixels, 0.5, 0.5, 2, 5, use_gpu=True)

    for key in whole:
        np.testing.assert_allclose(slabs[key], whole[key], rtol=1e-12, atol=1e-12)
