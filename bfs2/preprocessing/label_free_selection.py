"""Pure label-free model-selection helpers.

Kept free of torch/monai imports so the selection logic can be unit-tested
in CI (which installs a lightweight, torch-less environment). ``label_free_prediction``
re-exports :func:`select_models_to_run` for backward-compatible imports.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .label_free_prediction import LabelFreeConfig


def select_models_to_run(models: dict[str, LabelFreeConfig], selection: str | None) -> dict[str, LabelFreeConfig]:
    """Filter discovered label-free models by user selection.

    ``selection`` is ``"both"`` (or falsey/``"all"``) to run every discovered
    model, or ``"nuclei"``/``"cell"`` to run only that compartment. Any other
    value raises ``ValueError`` so a typo or stale config fails fast instead of
    silently re-enabling both compartments.
    """
    sel = (selection or "both").strip().lower()
    if sel in ("both", "all"):
        return models
    if sel in ("nuclei", "cell"):
        return {name: cfg for name, cfg in models.items() if name == sel}
    raise ValueError(f"Invalid label-free model selection '{selection}'. Valid values: both (or all), nuclei, cell.")
