"""Regression tests for the synthetic-fixture generator.

`tests/fixtures/generate_test_data.py` is a ``__main__`` script that no test
imports, so a crash in it stays invisible to CI. It regressed exactly that way:
a fixed ``margin = 30`` exceeded the Z extent of every fixture configuration
(Z is 10-20), making ``np.random.randint(30, shape[0] - 30)`` raise
``ValueError: low >= high`` and breaking the documented regeneration command.
"""

import importlib.util
from pathlib import Path

import pytest

_GEN = Path(__file__).parent / "fixtures" / "generate_test_data.py"


def _load_generator():
    spec = importlib.util.spec_from_file_location("generate_test_data", _GEN)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.unit
@pytest.mark.parametrize("size", [1, 2, 3, 4, 10, 15, 20, 61, 256])
def test_axis_bounds_low_is_always_below_high(size):
    """Test that _axis_bounds yields a samplable interval for any axis length."""
    low, high = _load_generator()._axis_bounds(size)
    assert low < high, f"axis size {size} produced empty interval ({low}, {high})"
    assert 0 <= low
    assert high <= max(1, size)


@pytest.mark.unit
@pytest.mark.parametrize("shape", [(20, 256, 256), (10, 128, 128), (15, 200, 200)])
def test_create_synthetic_stack_supports_small_z_fixtures(shape):
    """Test that create_synthetic_stack builds every shape create_test_datasets asks for."""
    image, labels = _load_generator().create_synthetic_stack(shape=shape, n_nuclei=3)
    assert image.shape == shape
    assert labels.shape == shape
    assert labels.max() >= 1, "no nuclei were labeled"


@pytest.mark.unit
def test_create_moving_nucleus_series_supports_small_z_fixtures():
    """Test that the moving-nucleus series clips positions within a short Z axis."""
    images, labels = _load_generator().create_moving_nucleus_series(n_timepoints=5, shape=(15, 200, 200))
    assert images.shape == (5, 15, 200, 200)
    assert labels.shape == (5, 15, 200, 200)
