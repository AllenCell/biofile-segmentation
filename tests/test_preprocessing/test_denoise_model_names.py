"""Every Cellpose 3 denoise, deblur and one-click model can be chosen as ``denoise_model``.

The list used to hold only nine names, so deblur_nuclei's loss variants (and every cyto2 deblur
model) could not be picked in the GUI and were rejected from a project CSV.
"""

import pytest

from bfs2.preprocessing.denoise import resolve_denoise_model
from bfs2.types.requests import DENOISE_MODELS

_FAMILIES = ["cyto3"] + [f"{v}{f}" for f in ("cyto2", "nuclei") for v in ("", "per_", "seg_", "rec_")]


@pytest.mark.unit
@pytest.mark.parametrize("kind", ["denoise", "deblur", "oneclick"])
@pytest.mark.parametrize("family", _FAMILIES)
def test_every_denoise_deblur_and_oneclick_model_is_allowed(kind, family):
    name = f"{kind}_{family}"
    assert name in DENOISE_MODELS
    assert resolve_denoise_model({"denoise_model": name}) == name


@pytest.mark.unit
@pytest.mark.parametrize("name", ["upsample_per_nuclei", "upsample_cyto2", "aniso_nuclei", "aniso_cyto2"])
def test_models_that_resample_the_image_are_not_offered(name):
    """They return an image of a different size than the input, which no later stage expects."""
    assert name not in DENOISE_MODELS
    with pytest.raises(ValueError):
        resolve_denoise_model({"denoise_model": name})


@pytest.mark.unit
def test_every_listed_model_is_a_cellpose3_model_name():
    """Cellpose substitutes its default for an unknown name, so each entry must be a real one."""
    denoise = pytest.importorskip("cellpose.denoise")
    names = getattr(denoise, "MODEL_NAMES", None)
    if names is None:
        pytest.skip("cellpose 3 is not installed (Cellpose 4 has no MODEL_NAMES)")
    assert set(DENOISE_MODELS) <= set(names)
