"""Clicking an unannotated mask must give visual feedback.

Annotated masks answer "did I pick the right cell?" with their class color.
Unannotated ones gave nothing at all — the only sign of a click was the
object_id field changing in the widget. The clicked mask now turns grey while
every other mask keeps exactly the color it is already showing.
"""

from __future__ import annotations

import numpy as np
import pytest

from bfs2.visualization.annotation_widget import _CLICKED_MASK_RGBA, build_click_feedback_colors


class FakeColormap:
    """Stands in for napari's CyclicLabelColormap: label id -> RGBA."""

    def __init__(self):
        self.calls = []

    def map(self, ids):
        self.calls.append(list(ids))
        return np.array([[i / 100.0, 0.2, 0.3, 1.0] for i in ids], dtype=float)


@pytest.mark.unit
def test_the_clicked_mask_turns_grey():
    colors = build_click_feedback_colors(FakeColormap(), [5, 9, 12], clicked_id=9)
    assert colors[9] == _CLICKED_MASK_RGBA


@pytest.mark.unit
def test_every_other_mask_keeps_the_color_it_was_showing():
    base = FakeColormap()
    expected = {i: tuple(float(c) for c in base.map([i])[0]) for i in (5, 12)}

    colors = build_click_feedback_colors(base, [5, 9, 12], clicked_id=9)

    assert colors[5] == expected[5]
    assert colors[12] == expected[12], (
        "a colormap listing only the clicked label would flatten every other mask to one default"
    )


@pytest.mark.unit
def test_background_stays_transparent():
    colors = build_click_feedback_colors(FakeColormap(), [0, 5, 9], clicked_id=9)
    assert colors[None] == (0.0, 0.0, 0.0, 0.0)
    assert 0 not in colors, "label 0 is background and must not be given a fill"


@pytest.mark.unit
def test_no_labels_means_no_override_rather_than_a_flattened_view():
    assert build_click_feedback_colors(FakeColormap(), [], clicked_id=9) is None
    assert build_click_feedback_colors(FakeColormap(), None, clicked_id=9) is None
    assert build_click_feedback_colors(FakeColormap(), [0], clicked_id=9) is None


@pytest.mark.unit
def test_a_colormap_that_cannot_be_read_yields_no_override():
    class Broken:
        def map(self, ids):
            raise RuntimeError("nope")

    assert build_click_feedback_colors(Broken(), [5, 9], clicked_id=9) is None


@pytest.mark.unit
def test_clicking_a_label_not_in_the_volume_still_marks_it():
    colors = build_click_feedback_colors(FakeColormap(), [5, 12], clicked_id=99)
    assert colors[99] == _CLICKED_MASK_RGBA
    assert colors[5] != _CLICKED_MASK_RGBA


@pytest.mark.unit
def test_numpy_label_ids_are_accepted():
    colors = build_click_feedback_colors(FakeColormap(), np.array([5, 9], dtype=np.uint16), clicked_id=np.uint16(9))
    assert colors[9] == _CLICKED_MASK_RGBA
    assert all(isinstance(k, int) for k in colors if k is not None)
