"""Regression tests for N01: flags silently dropped by the percentile_values branch.

When ``percentile_values`` is supplied, ``normalize_then_filter`` does the
contrast stretch itself instead of calling ``cellpose.transforms.normalize_img``,
and that manual path used to ignore ``normalize`` and ``norm3D`` entirely.
``preprocess_flow_volume`` / ``preprocess_stitched_volume`` always supply
``percentile_values``, so the dead branch runs on every production preprocess.

Measured against cellpose 4.2.1.1:

* ``normalize=False`` is a genuine drop, and cellpose's own answer
  (``normalize_img(normalize=False)`` returns an all-zero volume) is not one we
  want either -> reject the combination.
* ``norm3D=False`` on 3D input is inert in *both* branches, because
  ``normalize_img`` branches on ``if img_norm.ndim == 3 or norm3D`` and reads a
  3D array as YXC -> warn, do not fail, do not invent a per-Z stretch.
* ``norm3D=False`` on 4D input is a real divergence -> reject.
"""

from __future__ import annotations

import logging

import numpy as np
import pytest

from bfs2.segmentation.percentile_stretch import (
    normalize_then_filter,
    preprocess_flow_volume,
    preprocess_stitched_volume,
)


def _requires_cellpose():
    """Guard the assertions that only mean something when cellpose is importable.

    ``normalize_then_filter`` wraps its whole body in ``try/except Exception``
    and returns the *input volume untouched* on failure, so a missing cellpose
    turns every assertion about the stretched result into a tautology (uint16
    input in, uint16 input out, same shape, "equal to the reference" because
    both sides are the input). CI installs ``requirements-ci.txt``, which has no
    torch and therefore no cellpose, so that is the CI configuration.

    The flag-validation tests deliberately do NOT call this:
    ``_check_percentile_values_flags`` runs *before* the try/except and never
    imports cellpose, so its raises and warnings are real coverage everywhere.
    """
    pytest.importorskip("cellpose")


def _volume(shape=(6, 16, 16)):
    rng = np.random.default_rng(0)
    return (rng.random(shape) * 1000 + 100).astype(np.uint16)


def _pv(volume):
    return (float(np.percentile(volume, 1)), float(np.percentile(volume, 90)))


def _assert_actually_stretched(result, volume):
    """Fail if ``result`` is the untouched input rather than a stretched volume."""
    assert result.shape == volume.shape
    assert result.dtype == np.float32, "uint16 output means the cellpose-import fallback ran"
    assert float(result.min()) >= 0.0
    assert float(result.max()) <= 1.0
    assert float(result.max()) > float(result.min()), "a constant result means nothing was stretched"


@pytest.mark.unit
def test_normalize_false_with_percentile_values_is_rejected():
    """The manual stretch cannot honour normalize=False, so it must not pretend to."""
    volume = _volume()

    with pytest.raises(ValueError) as exc:
        normalize_then_filter(volume, normalize=False, percentile_values=_pv(volume))

    assert "normalize=False" in str(exc.value)
    assert "percentile_values=None" in str(exc.value)


@pytest.mark.unit
def test_normalize_false_without_percentile_values_still_allowed():
    """Without pre-computed values the cellpose branch handles normalize=False."""
    _requires_cellpose()
    volume = _volume()

    result = normalize_then_filter(volume, normalize=False, percentile_values=None)

    assert result.shape == volume.shape
    # cellpose 4.2.1.1 normalize_img(normalize=False) returns an all-zero float32
    # volume. Asserting that (rather than just the shape) is what distinguishes
    # "the cellpose branch ran" from "the import failed and the uint16 input came
    # straight back out".
    assert result.dtype == np.float32
    assert float(result.max()) == 0.0


@pytest.mark.unit
@pytest.mark.parametrize("shape", [(6, 16, 16, 2), (3, 4, 8, 8, 2)])
def test_norm3d_false_with_percentile_values_is_rejected_for_4d(shape):
    """On 4D input cellpose normalizes per Z-slice; refuse rather than diverge."""
    volume = _volume(shape)

    with pytest.raises(ValueError) as exc:
        normalize_then_filter(volume, norm3D=False, percentile_values=_pv(volume))

    assert "norm3D=False" in str(exc.value)
    assert str(volume.ndim) in str(exc.value)


@pytest.mark.unit
def test_norm3d_false_with_percentile_values_warns_for_3d(caplog):
    """norm3D is inert for 3D in cellpose too, so warn instead of failing.

    Unguarded on purpose: the warning is emitted by the validator, ahead of the
    cellpose import, so this assertion is real coverage even without cellpose.
    """
    volume = _volume()

    with caplog.at_level(logging.WARNING, logger="bfs2.segmentation.percentile_stretch"):
        normalize_then_filter(volume, norm3D=False, percentile_values=_pv(volume))

    assert "norm3D=False has no effect" in caplog.text


@pytest.mark.unit
def test_norm3d_false_output_matches_norm3d_true_for_3d():
    """The inert flag must not change the stretched volume by so much as a bit."""
    _requires_cellpose()
    volume = _volume()
    percentile_values = _pv(volume)

    result = normalize_then_filter(volume, norm3D=False, percentile_values=percentile_values)
    reference = normalize_then_filter(volume, norm3D=True, percentile_values=percentile_values)

    _assert_actually_stretched(result, volume)
    _assert_actually_stretched(reference, volume)
    np.testing.assert_array_equal(result, reference)


@pytest.mark.unit
def test_norm3d_true_with_percentile_values_does_not_warn(caplog):
    """The warning must key on norm3D, not fire on every percentile_values call."""
    volume = _volume()

    with caplog.at_level(logging.WARNING, logger="bfs2.segmentation.percentile_stretch"):
        normalize_then_filter(volume, norm3D=True, percentile_values=_pv(volume))

    assert "norm3D=False has no effect" not in caplog.text


@pytest.mark.unit
def test_norm3d_false_without_percentile_values_does_not_warn(caplog):
    """The cellpose branch is left entirely alone."""
    volume = _volume()

    with caplog.at_level(logging.WARNING, logger="bfs2.segmentation.percentile_stretch"):
        normalize_then_filter(volume, norm3D=False, percentile=(1.0, 90.0))

    assert "norm3D=False has no effect" not in caplog.text


@pytest.mark.unit
@pytest.mark.parametrize("preprocess", [preprocess_flow_volume, preprocess_stitched_volume], ids=["flow", "stitched"])
def test_production_preprocess_surfaces_the_inert_norm3d_flag(preprocess, caplog):
    """Both production entry points always pass percentile_values, so both must warn."""
    volume = _volume()

    with caplog.at_level(logging.WARNING, logger="bfs2.segmentation.percentile_stretch"):
        preprocess(
            volume,
            enable=True,
            norm3D=False,
            percentile=(1.0, 90.0),
            percentile_values=_pv(volume),
        )

    assert "norm3D=False has no effect" in caplog.text


@pytest.mark.unit
@pytest.mark.parametrize("preprocess", [preprocess_flow_volume, preprocess_stitched_volume], ids=["flow", "stitched"])
@pytest.mark.parametrize("norm3D", [True, False], ids=["norm3D", "no_norm3D"])
def test_production_preprocess_still_stretches_after_the_flag_check(preprocess, norm3D):
    """The validator must gate the flags without short-circuiting the stretch itself."""
    _requires_cellpose()
    volume = _volume()

    result = preprocess(
        volume,
        enable=True,
        norm3D=norm3D,
        percentile=(1.0, 90.0),
        percentile_values=_pv(volume),
    )

    _assert_actually_stretched(result, volume)


@pytest.mark.unit
@pytest.mark.parametrize("preprocess", [preprocess_flow_volume, preprocess_stitched_volume], ids=["flow", "stitched"])
def test_production_preprocess_quiet_with_norm3d_true(preprocess, caplog):
    """No warning when the flag is set to the value the code actually implements."""
    volume = _volume()

    with caplog.at_level(logging.WARNING, logger="bfs2.segmentation.percentile_stretch"):
        preprocess(
            volume,
            enable=True,
            norm3D=True,
            percentile=(1.0, 90.0),
            percentile_values=_pv(volume),
        )

    assert "norm3D=False has no effect" not in caplog.text
