"""CP measurements relabel each mask once per compartment and normalise each channel once.

``run_cp_measurements`` used to relabel the mask and normalise the image on every call,
and the CP stage calls it once per compartment x channel (twice when size/shape runs on
its own), so a timepoint repeated the same relabel 2*K*C times.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("cp_measure")
tifffile = pytest.importorskip("tifffile")

import bfs2.features.batch_processor as bp  # noqa: E402
import bfs2.features.cp_measure_wrapper as wrapper  # noqa: E402


def _scene(tmp_path):
    masks_dir = tmp_path / "masks"
    raw_dir = tmp_path / "raw"
    masks_dir.mkdir()
    raw_dir.mkdir()
    lab = np.zeros((4, 16, 16), dtype=np.uint16)
    lab[1:3, 2:6, 2:6] = 4
    lab[1:3, 9:14, 8:12] = 11
    tifffile.imwrite(masks_dir / "s_T0002_cp_masks.tif", lab)
    rng = np.random.default_rng(1)
    for c in (0, 1):
        tifffile.imwrite(raw_dir / f"s_C{c}_T0002.tif", rng.integers(0, 4000, lab.shape).astype(np.uint16))
    return masks_dir, raw_dir


@pytest.mark.unit
def test_one_relabel_per_compartment_and_one_normalisation_per_channel(tmp_path, monkeypatch):
    """Test that two channels with a split size/shape run still relabel the mask once."""
    calls = {"prep": 0, "norm": 0}
    real_prep, real_norm = wrapper.prepare_cp_mask, wrapper.normalize_cp_image

    def counting_prep(*args, **kwargs):
        calls["prep"] += 1
        return real_prep(*args, **kwargs)

    def counting_norm(*args, **kwargs):
        calls["norm"] += 1
        return real_norm(*args, **kwargs)

    monkeypatch.setattr(bp, "prepare_cp_mask", counting_prep)
    monkeypatch.setattr(bp, "normalize_cp_image", counting_norm)
    monkeypatch.setattr(wrapper, "prepare_cp_mask", counting_prep)
    monkeypatch.setattr(wrapper, "normalize_cp_image", counting_norm)

    masks_dir, raw_dir = _scene(tmp_path)
    config = wrapper.CPMeasureConfig(enable_intensity=True, enable_sizeshape=True, use_gpu=False)
    frames = bp._process_timepoint_cp_unified(
        2,
        [{"masks_dir": masks_dir, "pattern": "*_cp_masks*.tif", "label": "nuclei"}],
        [{"idx": 0, "name": None}, {"idx": 1, "name": None}],
        raw_dir,
        config,
        config.make_image_only_variant(),
        "S0",
        {},
    )
    assert len(frames) == 2  # one frame per channel
    assert calls == {"prep": 1, "norm": 2}
    assert frames[0]["object_id"].tolist() == [4, 11]


@pytest.mark.unit
def test_shared_prep_gives_the_same_results_as_preparing_inside(tmp_path):
    """Test that passing a prepared mask and image changes nothing in the measurements."""
    masks_dir, raw_dir = _scene(tmp_path)
    mask = tifffile.imread(masks_dir / "s_T0002_cp_masks.tif")
    image = tifffile.imread(raw_dir / "s_C0_T0002.tif")
    config = wrapper.CPMeasureConfig(enable_intensity=True, enable_sizeshape=True, use_gpu=False)

    inside = wrapper.run_cp_measurements(mask, image, config)
    shared = wrapper.run_cp_measurements(
        mask,
        image,
        config,
        mask_prep=wrapper.prepare_cp_mask(mask, use_gpu=False),
        image_norm=wrapper.normalize_cp_image(image),
    )
    assert inside.keys() == shared.keys()
    for key in inside:
        assert np.array_equal(np.asarray(inside[key]), np.asarray(shared[key]), equal_nan=True), key


@pytest.mark.unit
def test_prepare_cp_mask_is_sequential_in_label_order():
    """Test that the relabel maps ascending original labels to 1..N and keeps the inverse map."""
    mask = np.array([[[0, 9, 9], [4, 0, 70]]], dtype=np.uint16)
    prep = wrapper.prepare_cp_mask(mask, use_gpu=False)
    assert prep.relabeled.dtype == np.int32
    assert prep.relabeled.tolist() == [[[0, 2, 2], [1, 0, 3]]]
    assert prep.inverse_map.tolist() == [0, 4, 9, 70]
    assert prep.relabeled_gpu is None


@pytest.mark.unit
def test_normalize_cp_image_uses_the_dtype_aware_scale():
    """Test that uint16 divides by 65535 and a [0, 1] float image is left as is."""
    u16 = np.array([0, 65535], dtype=np.uint16)
    assert wrapper.normalize_cp_image(u16).tolist() == [0.0, 1.0]
    unit = np.array([0.25, 0.5], dtype=np.float32)
    assert wrapper.normalize_cp_image(unit).tolist() == [0.25, 0.5]
