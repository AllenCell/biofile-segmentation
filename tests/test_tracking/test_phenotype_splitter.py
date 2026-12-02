"""Unit tests for bfs2.tracking.phenotype_splitter."""

from __future__ import annotations

import logging

import pandas as pd
import pytest

from bfs2.tracking.phenotype_splitter import (
    _resolve_predictions_to_track_ids,
    get_track_phenotype_sequence,
    split_tracks_on_phenotype_transition,
    split_tracks_on_phenotype_transition_json,
)


@pytest.mark.unit
def test_get_track_phenotype_sequence_duplicate_timepoints_resolve_by_confidence():
    """The most confident prediction wins a duplicated timepoint, whatever the row order."""
    df = pd.DataFrame(
        [
            {"object_id": 1, "timepoint": 0, "predicted_class": "interphase", "confidence": 0.9},
            {"object_id": 1, "timepoint": 1, "predicted_class": "mitotic", "confidence": 0.6},
            {"object_id": 1, "timepoint": 1, "predicted_class": "interphase", "confidence": 0.9},
        ]
    )

    timepoints = [0, 1]
    assert get_track_phenotype_sequence(1, df, timepoints) == ["interphase", "interphase"]
    assert get_track_phenotype_sequence(1, df.iloc[::-1], timepoints) == ["interphase", "interphase"]


@pytest.mark.unit
def test_get_track_phenotype_sequence_contradictory_duplicates_are_order_independent():
    """Equally confident, disagreeing duplicates are ambiguous - not "whichever row came first".

    Regression for BFS-04/BFS-13: ``drop_duplicates(keep="first")`` made the sequence
    (and therefore whether a phenotype transition existed) depend on row order.
    """
    df = pd.DataFrame({"object_id": [1, 1, 1], "timepoint": [0, 0, 1], "predicted_class": ["A", "B", "A"]})

    forward = get_track_phenotype_sequence(1, df, [0, 1])
    reversed_rows = get_track_phenotype_sequence(1, df.iloc[::-1], [0, 1])

    assert forward == reversed_rows == [None, "A"]


@pytest.mark.unit
def test_get_track_phenotype_sequence_identical_duplicates_keep_phenotype():
    """A harmless identical duplicate is not treated as a conflict."""
    df = pd.DataFrame({"object_id": [1, 1, 1], "timepoint": [0, 0, 1], "predicted_class": ["A", "A", "B"]})

    assert get_track_phenotype_sequence(1, df, [0, 1]) == ["A", "B"]
    assert get_track_phenotype_sequence(1, df.iloc[::-1], [0, 1]) == ["A", "B"]


@pytest.mark.unit
def test_resolve_predictions_to_track_ids_uses_lut_when_ids_overlap():
    """Numeric overlap with track_ids never bypasses the LUT.

    Regression for BFS-04: label_ids and track_ids both start at 1, so the old
    ">10% overlap means these are track_ids" heuristic assigned the phenotype of
    label 1 to track 1 instead of to the track the LUT names.
    """
    preds = pd.DataFrame({"object_id": [1], "timepoint": [5], "predicted_class": ["A"]})
    lut = pd.DataFrame({"object_id": [1], "timepoint": [5], "track_id": [99]})

    resolved = _resolve_predictions_to_track_ids(preds, {1, 99}, lut)

    assert resolved["object_id"].tolist() == [99]


@pytest.mark.unit
def test_resolve_predictions_to_track_ids_keeps_declared_track_space_ids():
    """A track_id column declares track space, so the LUT is not applied to it."""
    preds = pd.DataFrame({"object_id": [1], "timepoint": [5], "predicted_class": ["A"], "track_id": [7]})
    lut = pd.DataFrame({"object_id": [1], "timepoint": [5], "track_id": [99]})

    resolved = _resolve_predictions_to_track_ids(preds, {7, 99}, lut)

    assert resolved["object_id"].tolist() == [7]
    assert "track_id" not in resolved.columns


@pytest.mark.unit
def test_resolve_predictions_to_track_ids_drops_rows_absent_from_lut():
    """A label no track claims is dropped, not left masquerading as that track number."""
    preds = pd.DataFrame({"object_id": [1, 2], "timepoint": [5, 5], "predicted_class": ["A", "B"]})
    lut = pd.DataFrame({"object_id": [1], "timepoint": [5], "track_id": [99]})

    resolved = _resolve_predictions_to_track_ids(preds, {99}, lut)

    assert resolved["object_id"].tolist() == [99]
    assert resolved["predicted_class"].tolist() == ["A"]


@pytest.mark.unit
def test_resolve_predictions_to_track_ids_without_lut_raises():
    """Label-space predictions with no LUT are ambiguous and must not be guessed at."""
    preds = pd.DataFrame({"object_id": [1], "timepoint": [5], "predicted_class": ["A"]})

    with pytest.raises(ValueError, match="object_id_to_track_id"):
        _resolve_predictions_to_track_ids(preds, {1, 99}, None)


@pytest.mark.unit
def test_resolve_predictions_to_track_ids_incomplete_lut_raises():
    """A LUT without track_id cannot resolve anything; say so instead of passing labels through."""
    preds = pd.DataFrame({"object_id": [1], "timepoint": [5], "predicted_class": ["A"]})
    lut = pd.DataFrame({"object_id": [1], "timepoint": [5]})

    with pytest.raises(ValueError, match="track_id"):
        _resolve_predictions_to_track_ids(preds, {1, 99}, lut)


@pytest.mark.unit
def test_split_tracks_on_phenotype_transition_json_splits_the_lut_track():
    """End-to-end: the split lands on the track the LUT names, not on the label's number."""
    tracking_data = {
        "tracks": {
            "1": [{"timepoint": t, "object_id": 50, "label_id": 50} for t in (1, 2)],
            "99": [{"timepoint": t, "object_id": 7, "label_id": 7} for t in (1, 2)],
        },
        "next_track_id": 100,
    }
    preds = pd.DataFrame(
        {
            "object_id": [7, 7],
            "timepoint": [1, 2],
            "predicted_class": ["mitotic", "interphase"],
            "confidence": [0.9, 0.9],
        }
    )
    lut = pd.DataFrame({"object_id": [7, 7], "timepoint": [1, 2], "track_id": [99, 99]})

    updated, split_count = split_tracks_on_phenotype_transition_json(
        tracking_data, preds, split_transitions=[("mitotic", "interphase")], lut_df=lut
    )

    assert split_count == 1
    assert len(updated["tracks"]["1"]) == 2  # untouched
    assert len(updated["tracks"]["99"]) == 1
    assert updated["tracks"]["100"][0]["parent_id"] == 99


@pytest.mark.unit
def test_resolve_predictions_to_track_ids_joins_on_scene_id():
    """A multi-scene predictions file must not land another position's rows on these tracks.

    Regression: all_predictions.csv repeats every (timepoint, object_id) once per
    position, so a join without scene_id duplicated every row and the equal-confidence
    conflict rule then annihilated every phenotype.
    """
    preds = pd.DataFrame(
        {
            "scene_id": ["S0", "OTHER_S1"],
            "object_id": [1, 1],
            "timepoint": [5, 5],
            "predicted_class": ["A", "B"],
        }
    )
    lut = pd.DataFrame({"scene_id": ["S0"], "object_id": [1], "timepoint": [5], "track_id": [99]})

    resolved = _resolve_predictions_to_track_ids(preds, {99}, lut)

    assert resolved["object_id"].tolist() == [99]
    assert resolved["predicted_class"].tolist() == ["A"]


@pytest.mark.unit
def test_resolve_predictions_to_track_ids_scene_mismatch_raises():
    """Predictions from another position resolve to nothing; say which scenes disagree."""
    preds = pd.DataFrame({"scene_id": ["OTHER_S1"], "object_id": [1], "timepoint": [5], "predicted_class": ["A"]})
    lut = pd.DataFrame({"scene_id": ["S0"], "object_id": [1], "timepoint": [5], "track_id": [99]})

    with pytest.raises(ValueError, match="OTHER_S1"):
        _resolve_predictions_to_track_ids(preds, {99}, lut)


@pytest.mark.unit
def test_resolve_predictions_to_track_ids_nothing_resolves_raises():
    """Zero resolved rows is a mismatched pair of inputs, not a run with no transitions."""
    preds = pd.DataFrame({"object_id": [1], "timepoint": [500], "predicted_class": ["A"]})
    lut = pd.DataFrame({"object_id": [1], "timepoint": [5], "track_id": [99]})

    with pytest.raises(ValueError, match="None of the 1 predictions resolved"):
        _resolve_predictions_to_track_ids(preds, {99}, lut)


@pytest.mark.unit
def test_split_tracks_on_phenotype_transition_splits_the_lut_track():
    """The in-memory (batch) splitter resolves label_ids too, instead of splitting by number."""

    class _Nucleus:
        def __init__(self, timepoint, label_id, track_id):
            self.timepoint = timepoint
            self.label_id = label_id
            self.track_id = track_id
            self.parent_id = None
            self.children_ids: list[int] = []
            self.parent_object_number = None
            self.parent_image_number = None

    tracks = {
        7: [_Nucleus(1, 3, 7), _Nucleus(2, 3, 7)],
        99: [_Nucleus(1, 7, 99), _Nucleus(2, 7, 99)],
    }
    preds = pd.DataFrame(
        {
            "object_id": [7, 7],
            "timepoint": [1, 2],
            "predicted_class": ["mitotic", "interphase"],
            "confidence": [0.9, 0.9],
        }
    )
    lut = pd.DataFrame({"object_id": [7, 7, 3, 3], "timepoint": [1, 2, 1, 2], "track_id": [99, 99, 7, 7]})

    new_tracks, next_track_id = split_tracks_on_phenotype_transition(
        tracks, preds, next_track_id=100, split_transitions=[("mitotic", "interphase")], lut_df=lut
    )

    assert next_track_id == 101
    assert len(new_tracks[7]) == 2  # untouched: label 7 is not track 7
    assert len(new_tracks[99]) == 1
    assert new_tracks[100][0].parent_id == 99


@pytest.mark.unit
def test_resolve_predictions_to_track_ids_refuses_scene_predictions_against_a_sceneless_lut():
    """Without scene_id in the LUT a foreign scene's label could land on a local track."""
    preds = pd.DataFrame({"scene_id": ["S1"], "object_id": [1], "timepoint": [5], "predicted_class": ["A"]})
    lut = pd.DataFrame({"object_id": [1], "timepoint": [5], "track_id": [99]})
    with pytest.raises(ValueError, match="scene_id column but the LUT does not"):
        _resolve_predictions_to_track_ids(preds, {99}, lut)


@pytest.mark.unit
def test_resolve_predictions_to_track_ids_warns_about_track_ids_absent_from_tracking(caplog):
    preds = pd.DataFrame({"object_id": [1], "timepoint": [5], "predicted_class": ["A"]})
    lut = pd.DataFrame({"object_id": [1], "timepoint": [5], "track_id": [99]})
    with caplog.at_level(logging.WARNING, logger="bfs2.tracking.phenotype_splitter"):
        resolved = _resolve_predictions_to_track_ids(preds, {7}, lut)
    assert resolved["object_id"].tolist() == [99]
    assert "absent from the tracking data" in caplog.text


@pytest.mark.unit
def test_resolve_predictions_to_track_ids_refuses_sceneless_predictions_against_a_multi_scene_lut():
    """One (timepoint, object_id) would otherwise match a track in every scene of the LUT."""
    preds = pd.DataFrame({"object_id": [1], "timepoint": [5], "predicted_class": ["A"]})
    lut = pd.DataFrame({"scene_id": ["S0", "S1"], "object_id": [1, 1], "timepoint": [5, 5], "track_id": [99, 7]})
    with pytest.raises(ValueError, match="covers 2 scene"):
        _resolve_predictions_to_track_ids(preds, {7, 99}, lut)
    single = lut[lut["scene_id"] == "S0"]
    assert _resolve_predictions_to_track_ids(preds, {99}, single)["object_id"].tolist() == [99]


@pytest.mark.unit
def test_resolve_predictions_to_track_ids_refuses_a_lut_with_a_null_scene_id():
    """A null scene row is not "one scene": it can match a sceneless prediction alongside a real scene."""
    preds = pd.DataFrame({"object_id": [1], "timepoint": [5], "predicted_class": ["A"]})
    lut = pd.DataFrame({"scene_id": ["S0", None], "object_id": [1, 1], "timepoint": [5, 5], "track_id": [99, 7]})
    with pytest.raises(ValueError, match="covers 2 scene value"):
        _resolve_predictions_to_track_ids(preds, {7, 99}, lut)
