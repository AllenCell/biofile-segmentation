"""Red/yellow frames marking the tiles that need a human look.

The per-tile probability text is small at 144 px, so scanning a sheet for
review-worthy cells is hard. Two states get a coloured frame instead: the
classifier disagreeing with an assigned training label (red), and the
classifier's "uncertain" placeholder (yellow).
"""

from __future__ import annotations

import numpy as np
import pytest

from bfs2.visualization.contact_sheet import (
    ATTENTION_BORDER_PX,
    DISAGREEMENT_RGB,
    UNCERTAIN_RGB,
    ObjectRecord,
    attention_border_color,
    disagreement_records,
    draw_attention_border,
    is_disagreement,
)


def _record(**kwargs) -> ObjectRecord:
    return ObjectRecord(scene_id="S0", object_id=1, timepoint=1, **kwargs)


@pytest.mark.unit
def test_a_disagreement_is_red():
    record = _record(annotation_class="interphase", prediction_class="anaphase")

    assert attention_border_color(record) == DISAGREEMENT_RGB


@pytest.mark.unit
def test_an_uncertain_prediction_is_yellow():
    assert attention_border_color(_record(prediction_class="uncertain")) == UNCERTAIN_RGB
    assert attention_border_color(_record(prediction_class="Uncertain")) == UNCERTAIN_RGB


@pytest.mark.unit
def test_agreement_gets_no_border():
    record = _record(annotation_class="interphase", prediction_class="interphase")

    assert attention_border_color(record) is None


@pytest.mark.unit
def test_case_and_whitespace_do_not_fake_a_disagreement():
    record = _record(annotation_class="Interphase", prediction_class=" interphase ")

    assert attention_border_color(record) is None, "a formatting difference is not a disagreement"


@pytest.mark.unit
def test_an_unannotated_cell_cannot_disagree():
    """Boxing every prediction would defeat the point of drawing the eye."""
    assert attention_border_color(_record(prediction_class="anaphase")) is None


@pytest.mark.unit
def test_a_prediction_free_tile_gets_no_border():
    assert attention_border_color(_record(annotation_class="interphase")) is None
    assert attention_border_color(_record()) is None


@pytest.mark.unit
def test_disagreement_wins_over_uncertain():
    """A disagreement on an already-labelled cell is the stronger signal."""
    record = _record(annotation_class="interphase", prediction_class="uncertain")

    assert attention_border_color(record) == DISAGREEMENT_RGB


@pytest.mark.unit
def test_the_border_frames_the_tile_without_covering_it():
    panel = np.zeros((40, 90, 3), dtype=np.uint8)
    panel[:] = 100

    out = draw_attention_border(panel, DISAGREEMENT_RGB)

    assert tuple(out[0, 0]) == DISAGREEMENT_RGB
    assert tuple(out[-1, -1]) == DISAGREEMENT_RGB
    assert tuple(out[0, 45]) == DISAGREEMENT_RGB
    assert tuple(out[20, 45]) == (100, 100, 100), "the image itself must survive"
    assert tuple(panel[0, 0]) == (100, 100, 100), "the input must not be mutated"


@pytest.mark.unit
def test_the_border_width_is_clamped_on_a_tiny_tile():
    out = draw_attention_border(np.zeros((3, 3, 3), dtype=np.uint8), UNCERTAIN_RGB, width=50)

    assert out.shape == (3, 3, 3)
    assert tuple(out[0, 0]) == UNCERTAIN_RGB


@pytest.mark.unit
def test_a_non_rgb_panel_is_returned_unchanged():
    grey = np.zeros((10, 10), dtype=np.uint8)

    assert draw_attention_border(grey, DISAGREEMENT_RGB).shape == grey.shape


@pytest.mark.unit
def test_the_export_frames_tiles_before_drawing_the_caption():
    """A border painted after the caption would cover the text."""
    import inspect

    from bfs2.visualization import contact_sheet

    source = inspect.getsource(contact_sheet.export_contact_sheets)
    assert source.index("attention_border_color(rec)") < source.index("draw_caption(panel")
    assert ATTENTION_BORDER_PX >= 2


@pytest.mark.unit
def test_the_border_and_the_filter_agree_on_what_a_disagreement_is():
    """One predicate behind both, so the framed tiles are the exported set.

    If these ever drift, the disagreements export and the red frames on the
    full sheet would name different objects, and neither would be trustworthy.
    """
    cases = [
        _record(annotation_class="interphase", prediction_class="anaphase"),
        _record(annotation_class="interphase", prediction_class="interphase"),
        _record(annotation_class="", prediction_class="anaphase"),
        _record(annotation_class="interphase", prediction_class=""),
        _record(annotation_class="Interphase", prediction_class=" interphase "),
        _record(prediction_class="uncertain"),
    ]
    assert [is_disagreement(r) for r in cases] == [attention_border_color(r) == DISAGREEMENT_RGB for r in cases]


@pytest.mark.unit
def test_disagreement_records_keeps_only_the_off_diagonal():
    kept = _record(annotation_class="interphase", prediction_class="anaphase")
    cases = [
        kept,
        _record(annotation_class="interphase", prediction_class="interphase"),
        _record(annotation_class="", prediction_class="anaphase"),
        _record(prediction_class="uncertain"),
    ]
    assert disagreement_records(cases) == [kept]


@pytest.mark.unit
def test_an_uncertain_prediction_is_not_a_disagreement():
    """It is framed for review, but it is not an off-diagonal training error.

    "uncertain" is the classifier's below-threshold placeholder, not a class,
    so it never enters a training set and must not be presented as a label the
    human should correct against.
    """
    record = _record(annotation_class="", prediction_class="uncertain")
    assert not is_disagreement(record)
    assert attention_border_color(record) == UNCERTAIN_RGB
