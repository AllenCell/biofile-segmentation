"""Class colors must be distinct — the canvas has nothing else to tell them apart.

Colors used to be assigned as ``palette[i % len(palette)]`` in two files that
each kept their own copy of the palette. That produced duplicates three ways:
the modulo wrapped, the palette itself held two greens (``#00FF00`` and
``#008000``, which is what made apoptotic and prophase both read as green), and
a color remembered by name for one class could equal the index-default of
another.
"""

from __future__ import annotations

import pytest

from bfs2.classification.class_palette import (
    DISTINCT_PALETTE,
    assign_distinct_colors,
    find_duplicate_colors,
    generated_color,
)


@pytest.mark.unit
def test_the_palette_itself_has_no_repeats():
    assert len(set(DISTINCT_PALETTE)) == len(DISTINCT_PALETTE)


@pytest.mark.unit
def test_the_seven_mitotic_classes_get_seven_colors():
    names = ["interphase", "prophase", "prometaphase", "metaphase", "anaphase", "telophase", "apoptotic"]
    colors = assign_distinct_colors(names)
    assert set(colors) == set(names)
    assert len(set(colors.values())) == len(names)


@pytest.mark.unit
def test_more_classes_than_the_palette_still_get_distinct_colors():
    names = [f"class_{i}" for i in range(len(DISTINCT_PALETTE) + 15)]
    colors = assign_distinct_colors(names)
    assert len(set(colors.values())) == len(names), "the old i % len(palette) wrapped and repeated"


@pytest.mark.unit
def test_a_saved_color_is_kept():
    colors = assign_distinct_colors(["a", "b"], {"a": "#123456"})
    assert colors["a"] == "#123456"
    assert colors["b"] != "#123456"


@pytest.mark.unit
def test_two_classes_asking_for_one_color_do_not_both_get_it():
    colors = assign_distinct_colors(["a", "b"], {"a": "#00FF00", "b": "#00FF00"})
    assert colors["a"] == "#00FF00", "the first class listed keeps the contested color"
    assert colors["b"] != "#00FF00"


@pytest.mark.unit
def test_case_and_shorthand_differences_still_count_as_the_same_color():
    colors = assign_distinct_colors(["a", "b", "c"], {"a": "#00ff00", "b": "#00FF00", "c": "#0f0"})
    assert len(set(colors.values())) == 3


@pytest.mark.unit
def test_an_unparsable_saved_color_falls_back_to_the_palette():
    colors = assign_distinct_colors(["a", "b"], {"a": "not-a-color"})
    assert colors["a"] in DISTINCT_PALETTE
    assert colors["a"] != colors["b"]


@pytest.mark.unit
def test_assignment_is_stable_across_calls():
    names = ["interphase", "prophase", "apoptotic"]
    assert assign_distinct_colors(names) == assign_distinct_colors(names)


@pytest.mark.unit
def test_generated_colors_are_valid_hex_and_spread_out():
    generated = [generated_color(i) for i in range(40)]
    assert all(len(c) == 7 and c.startswith("#") for c in generated)
    assert len(set(generated)) == len(generated)


@pytest.mark.unit
def test_duplicates_are_reported_for_colors_a_user_chose():
    dupes = find_duplicate_colors({"prophase": "#00FF00", "apoptotic": "#00ff00", "metaphase": "#FF0000"})
    assert dupes == {"#00FF00": ["prophase", "apoptotic"]}


@pytest.mark.unit
def test_no_duplicates_reports_nothing():
    assert find_duplicate_colors({"a": "#FF0000", "b": "#00FF00"}) == {}


# --- branches Codecov flagged as unreached -------------------------------


@pytest.mark.unit
@pytest.mark.parametrize(
    "value,expected",
    [
        ("#0f0", "#00FF00"),  # shorthand expands
        ("00ff00", "#00FF00"),  # missing hash
        ("  #00ff00  ", "#00FF00"),  # whitespace
        ("#00FF00", "#00FF00"),
    ],
)
def test_colors_are_normalised_before_comparison(value, expected):
    """Comparison is what enforces uniqueness, so spelling must not defeat it."""
    from bfs2.classification.class_palette import _normalize

    assert _normalize(value) == expected


@pytest.mark.unit
@pytest.mark.parametrize("value", [None, "", "not-a-color", "#12345", "#GGGGGG", "#1234567"])
def test_unparsable_colors_are_rejected_not_guessed(value):
    from bfs2.classification.class_palette import _normalize

    assert _normalize(value) is None


@pytest.mark.unit
def test_a_repeated_class_name_is_assigned_once():
    colors = assign_distinct_colors(["dup", "dup", "other"])

    assert set(colors) == {"dup", "other"}
    assert len(set(colors.values())) == 2


@pytest.mark.unit
def test_a_generated_color_colliding_with_a_saved_one_advances():
    """The generated-color loop must skip a colour already taken by hand."""
    from bfs2.classification.class_palette import DISTINCT_PALETTE, generated_color

    # Fill the palette, then claim the first generated colour for an extra class
    # so the next class past the palette has to step over it.
    names = [f"c{i}" for i in range(len(DISTINCT_PALETTE) + 2)]
    taken = generated_color(len(DISTINCT_PALETTE))
    existing = {names[-1]: taken}

    colors = assign_distinct_colors(names, existing)

    assert colors[names[-1]] == taken
    assert len(set(colors.values())) == len(names), "a collision must advance, not overwrite"


@pytest.mark.unit
def test_duplicate_detection_ignores_unparsable_values():
    dupes = find_duplicate_colors({"a": "not-a-color", "b": "also-bad", "c": "#FF0000"})

    assert dupes == {}, "two unreadable values are not a colour clash"


@pytest.mark.unit
def test_existing_entries_for_unlisted_classes_do_not_steal_colors():
    """A stale saved colour for a class no longer present must not block it."""
    colors = assign_distinct_colors(["a"], {"gone": "#E6194B", "a": "#E6194B"})

    assert colors == {"a": "#E6194B"}
