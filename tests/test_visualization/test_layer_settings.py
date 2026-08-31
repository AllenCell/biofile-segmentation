"""Layer display settings must survive a scene change.

Switching scene destroys and rebuilds every layer, so which layers were toggled
off and the Labels ``contour`` width reverted to defaults each time. Those are
carried across; contrast limits deliberately are not, because intensities
differ between scenes — every layer is re-auto-contrasted on load instead.

Layer names embed the scene id, so the settings have to be keyed by the name
with that prefix stripped or nothing matches across scenes.
"""

from __future__ import annotations

import pytest

from bfs2.visualization.layer_settings import (
    apply_layer_settings,
    capture_layer_settings,
    layer_settings_key,
)


class _FakeImage:
    """Duck-typed stand-in for a napari Image layer."""

    def __init__(self, name, contrast_limits=(0.0, 1.0), visible=True):
        self.name = name
        self.contrast_limits = list(contrast_limits)
        self.gamma = 1.0
        self.opacity = 1.0
        self.blending = "translucent"
        self.visible = visible
        self.reset_calls = 0

    def reset_contrast_limits(self):
        self.reset_calls += 1
        self.contrast_limits = [7.0, 77.0]


class _FakeLabels:
    """Duck-typed stand-in for a napari Labels layer (no contrast limits)."""

    def __init__(self, name, contour=0, visible=True):
        self.name = name
        self.contour = contour
        self.opacity = 0.7
        self.blending = "translucent"
        self.visible = visible


@pytest.mark.unit
def test_layer_settings_key_strips_the_scene_prefix():
    """Test that the key is scene-independent, or nothing ever matches."""
    assert layer_settings_key("S12 Raw C0", "S12") == "Raw C0"
    assert layer_settings_key("S3 masks tracked", "S3") == "masks tracked"


@pytest.mark.unit
def test_layer_settings_key_strips_an_underscore_joined_scene():
    """Test the OTHER live naming convention.

    add_image_layer/add_labels_layer receive f"{scene_id}_C{channel}" as their
    position argument and render "<scene>_C<n> <suffix>". A key handling only
    the space-joined form never matches these, so their settings silently
    failed to persist.
    """
    assert layer_settings_key("S1_C0 BROffsetCorrected", "S1") == "C0 BROffsetCorrected"
    assert layer_settings_key("S1_C1 tracked", "S1") == "C1 tracked"


@pytest.mark.unit
def test_layer_settings_key_leaves_unprefixed_names_alone():
    """Test that a layer not carrying the prefix is used as-is."""
    assert layer_settings_key("Raw C0", "S12") == "Raw C0"
    assert layer_settings_key("Raw C0", "") == "Raw C0"


@pytest.mark.unit
def test_layer_settings_key_does_not_strip_a_partial_match():
    """Test that scene 'S1' does not truncate a layer from scene 'S12'."""
    assert layer_settings_key("S12 Raw C0", "S1") == "S12 Raw C0"
    assert layer_settings_key("S12_C0 Raw", "S1") == "S12_C0 Raw"


@pytest.mark.unit
def test_capture_records_only_properties_a_layer_has():
    """Test that Image and Labels each contribute their own subset."""
    captured = capture_layer_settings(
        [_FakeImage("S1 Raw C0", visible=False), _FakeLabels("S1 cell masks", contour=1)],
        "S1",
    )

    assert captured["Raw C0"] == {"visible": False, "opacity": 1.0, "blending": "translucent"}
    assert captured["cell masks"]["contour"] == 1
    assert "contour" not in captured["Raw C0"], "an Image layer has no contour to record"


@pytest.mark.unit
def test_contrast_limits_are_not_remembered():
    """Test that contrast is left to auto-contrast rather than carried.

    Intensities differ enough between scenes that a remembered range is
    usually wrong for the next one.
    """
    layer = _FakeImage("S1 Raw C0", contrast_limits=(10.0, 20.0))
    layer.gamma = 2.5

    captured = capture_layer_settings([layer], "S1")

    assert "contrast_limits" not in captured["Raw C0"]
    # gamma shapes the same LUT auto-contrast owns, so it is left out too.
    assert "gamma" not in captured["Raw C0"]


@pytest.mark.unit
def test_settings_survive_a_scene_change():
    """Test the whole round trip: settings set in one scene land in the next."""
    before = [
        _FakeImage("S1 Raw C0", contrast_limits=(120.0, 900.0)),
        _FakeImage("S1 Raw C1", visible=False),
        _FakeLabels("S1 cell masks", contour=1),
    ]
    before[0].opacity = 0.35
    before[2].blending = "additive"
    captured = capture_layer_settings(before, "S1")

    after = [
        _FakeImage("S2 Raw C0"),
        _FakeImage("S2 Raw C1"),
        _FakeLabels("S2 cell masks"),
    ]
    apply_layer_settings(after, "S2", captured)

    assert after[1].visible is False, "a layer toggled off came back visible"
    assert after[2].contour == 1, "Labels contour reverted to default"
    assert after[0].opacity == 0.35, "opacity reverted to default"
    assert after[2].blending == "additive", "blending reverted to default"
    # Contrast follows the new scene's data, not the old scene's range.
    assert after[0].contrast_limits == [7.0, 77.0], "layer was not re-auto-contrasted"


@pytest.mark.unit
def test_new_channels_get_auto_contrast():
    """Test that a channel with nothing remembered is auto-contrasted.

    Otherwise every newly-seen channel loads at a default range and needs the
    contrast popup toggled by hand.
    """
    layer = _FakeImage("S2 Raw C9")

    outcome = apply_layer_settings([layer], "S2", remembered={})

    assert layer.reset_calls == 1
    assert layer.contrast_limits == [7.0, 77.0]
    assert outcome["auto_contrast"] == ["Raw C9"]


@pytest.mark.unit
def test_auto_contrast_runs_even_with_a_stale_remembered_range():
    """Test that auto-contrast is unconditional.

    A range left over from an older memory (or a hand-edited settings dict)
    must not suppress re-contrasting against the scene actually loaded.
    """
    layer = _FakeImage("S2 Raw C0")

    apply_layer_settings([layer], "S2", {"Raw C0": {"contrast_limits": [5.0, 6.0], "visible": True}})

    assert layer.reset_calls == 1
    assert layer.contrast_limits == [7.0, 77.0], "a stale remembered range suppressed auto-contrast"


@pytest.mark.unit
def test_labels_layers_are_not_auto_contrasted():
    """Test that auto-contrast only touches layers that support it."""
    labels = _FakeLabels("S2 cell masks")

    outcome = apply_layer_settings([labels], "S2", remembered={})

    assert outcome["auto_contrast"] == []


@pytest.mark.unit
def test_a_rejected_property_does_not_block_the_others():
    """Test that one bad value doesn't abort the rest of the restore.

    napari validates these, and a value captured under one scene can be
    rejected in the next; the remaining properties must still land.
    """

    class _PickyImage(_FakeImage):
        @property
        def opacity(self):
            return self._opacity

        @opacity.setter
        def opacity(self, value):
            if value == 0.25:
                raise ValueError("opacity 0.25 is invalid for this layer")
            self._opacity = value

    layer = _PickyImage("S2 Raw C0")

    # opacity IS a remembered property, so this is the shape a real snapshot
    # takes; contrast_limits would never appear in one.
    apply_layer_settings([layer], "S2", {"Raw C0": {"opacity": 0.25, "visible": False}})

    assert layer.visible is False, "a rejected opacity value aborted the rest of the restore"


@pytest.mark.unit
def test_apply_tolerates_no_memory():
    """Test the first scene of a session, where nothing has been captured."""
    layer = _FakeImage("S1 Raw C0")

    outcome = apply_layer_settings([layer], "S1", None)

    assert outcome["restored"] == []
    assert outcome["auto_contrast"] == ["Raw C0"]


@pytest.mark.unit
def test_unmatched_layers_are_left_alone():
    """Test that a layer absent from the previous scene keeps its defaults."""
    layer = _FakeLabels("S2 brand new masks", contour=0)

    apply_layer_settings([layer], "S2", {"cell masks": {"contour": 1}})

    assert layer.contour == 0
