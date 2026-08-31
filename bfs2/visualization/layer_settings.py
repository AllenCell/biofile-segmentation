"""Carry napari layer display settings across scene changes.

Switching scene tears every layer down and rebuilds it, so contrast limits,
which layers were toggled off, and the Labels ``contour`` width all reverted to
defaults on each switch. Re-doing that by hand costs real time when a session
walks through many positions, which is the normal way both the annotation tool
and the Visualize tab get used.

Layer names embed the scene id (``"S12 Raw C0"``, built in
:mod:`bfs2.visualization.widgets`), so a raw name never matches across scenes.
Settings are keyed by the name with that prefix stripped — ``"Raw C0"`` — which
is stable for the same channel/role in every scene.

Everything here is duck-typed against the layer objects rather than importing
napari, so it is unit-testable without a Qt binding or a display.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

# Display properties carried across a scene switch.
#
# These follow the user: they express how the display was arranged, and are
# independent of what the pixels happen to contain.
#
# Two deliberate exclusions, both because the data should win instead:
#
# * ``contrast_limits`` — intensities differ enough between scenes that a
#   remembered range is usually wrong for the next one, so every layer is
#   re-auto-contrasted on load (see :func:`apply_layer_settings`). ``gamma`` is
#   left out for the same reason: it shapes the same LUT auto-contrast owns.
# * ``colormap`` — on Labels layers it belongs to the annotation/prediction
#   colouring paths, and restoring a stale one would fight them for control of
#   what the user sees.
REMEMBERED_PROPERTIES: tuple[str, ...] = (
    "visible",
    "contour",
    "opacity",
    "blending",
)


# Two naming conventions are live, and a key that handles only one silently
# never matches for the other — the settings then look like they simply don't
# persist for those layers:
#
#   "<scene_id> <role> C<channel>"    widgets.py builds this directly
#   "<scene_id>_C<channel> <suffix>"  add_image_layer/add_labels_layer, which
#                                     receive f"{scene_id}_C{channel}" as their
#                                     `position` argument (widgets.py:314, :332)
_SCENE_SEPARATORS = (" ", "_")


def layer_settings_key(layer_name: Any, scene_id: Any) -> str:
    """Return a scene-independent key for ``layer_name``.

    Strips a leading scene id joined by either a space or an underscore, so the
    same layer matches itself in the next scene. Names not carrying the prefix
    are used as-is.
    """
    name = str(layer_name)
    if not scene_id:
        return name
    for separator in _SCENE_SEPARATORS:
        prefix = f"{scene_id}{separator}"
        if name.startswith(prefix):
            return name[len(prefix) :]
    return name


def capture_layer_settings(layers: Any, scene_id: Any) -> dict[str, dict[str, Any]]:
    """Snapshot the display settings of every layer, keyed scene-independently.

    Only properties a layer actually has are recorded, so Image and Labels
    layers each contribute their own subset without needing to be told apart.
    """
    captured: dict[str, dict[str, Any]] = {}
    for layer in layers:
        key = layer_settings_key(getattr(layer, "name", ""), scene_id)
        settings: dict[str, Any] = {}
        for prop in REMEMBERED_PROPERTIES:
            if not hasattr(layer, prop):
                continue
            try:
                value = getattr(layer, prop)
            except (AttributeError, RuntimeError, ValueError) as exc:
                logger.debug(f"Could not read {prop} from layer {key!r}: {exc}")
                continue
            # Some napari properties are sequences the layer mutates in place;
            # copy them so a later edit to the live layer cannot rewrite the
            # snapshot.
            settings[prop] = list(value) if isinstance(value, (list, tuple)) else value
        if settings:
            captured[key] = settings
    return captured


def apply_layer_settings(
    layers: Any,
    scene_id: Any,
    remembered: dict[str, dict[str, Any]] | None,
    auto_contrast: bool = True,
) -> dict[str, list[str]]:
    """Re-apply remembered settings to freshly-created layers.

    Every layer that supports it is re-auto-contrasted via
    ``reset_contrast_limits()`` when ``auto_contrast`` is set — unconditionally,
    not just when nothing was remembered. Scenes differ enough in intensity
    that carrying one scene's limits into the next is usually wrong, and it is
    the step users were doing by hand on every load anyway. The call reads the
    already-loaded slice (``_auto_contrast_source`` defaults to ``'slice'``),
    so it costs no I/O even on lazily-loaded data.

    This does mean freshly-created layers are contrast-fitted twice: once by
    ``add_*_layer`` at creation, once here. That is deliberate. The two paths
    are not interchangeable — creation-time auto-contrast is what makes the
    layer look right before this runs, and this call is what guarantees the
    setting regardless of how the layer got made (additional overlays, a
    standalone call). Both read the current slice, so the duplicate is a
    percentile over one already-loaded 2D array, not a second volume read.

    Returns ``{"restored": [...], "auto_contrast": [...]}`` of layer keys, for
    logging and for tests.
    """
    remembered = remembered or {}
    outcome: dict[str, list[str]] = {"restored": [], "auto_contrast": []}

    for layer in layers:
        key = layer_settings_key(getattr(layer, "name", ""), scene_id)
        saved = remembered.get(key, {})

        applied_any = False
        for prop, value in saved.items():
            if not hasattr(layer, prop):
                continue
            try:
                setattr(layer, prop, value)
                applied_any = True
            except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
                # napari validates these; a rejected value (e.g. contrast
                # limits outside a new scene's dtype range) must not stop the
                # remaining properties from being restored.
                logger.debug(f"Could not restore {prop} on layer {key!r}: {exc}")
        if applied_any:
            outcome["restored"].append(key)

        if auto_contrast and hasattr(layer, "reset_contrast_limits"):
            try:
                layer.reset_contrast_limits()
                outcome["auto_contrast"].append(key)
            except (AttributeError, IndexError, RuntimeError, TypeError, ValueError) as exc:
                # An empty or not-yet-sliced layer has no range to compute.
                logger.debug(f"Could not auto-contrast layer {key!r}: {exc}")

    return outcome
