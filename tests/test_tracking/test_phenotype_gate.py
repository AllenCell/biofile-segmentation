"""WS1 Tier 1: phenotype-modulated mitosis gates.

Covers the pure phenotype_gate helpers and the opt-in behavior of
detect_mitosis_by_volume: OFF (predictions=None) must be byte-identical to before;
a mitotic parent recovers an off-band division; an interphase parent rejects an
in-band one.
"""

from __future__ import annotations

import pytest

from bfs2.tracking.mitosis_detection import detect_mitosis_by_volume
from bfs2.tracking.nucleus_tracker import Nucleus
from bfs2.tracking.phenotype_gate import (
    gate_bounds,
    parent_phenotype_state,
    predictions_by_obj_from_dataframe,
)


def _n(label_id, timepoint, centroid, area, track_id=None):
    n = Nucleus(label_id=label_id, mask=None, timepoint=timepoint, centroid=centroid, area=area)
    n.track_id = track_id
    return n


def _scenario(d1_vol, d2_vol, normal_vol=1000, condensed_vol=300):
    """Parent (4 normal frames + condensed) + 2 nearby daughters + population."""
    parent_track = [_n(1, t, (10.0, 100.0, 100.0), normal_vol, track_id=1) for t in range(1, 5)]
    parent_condensed = _n(1, 5, (10.0, 100.0, 100.0), condensed_vol, track_id=1)
    parent_track.append(parent_condensed)
    other_prev = [_n(i, 5, (10.0, 200.0 + i * 30, 200.0), normal_vol, track_id=i) for i in range(2, 8)]
    prev = [parent_condensed] + other_prev
    d1 = _n(10, 6, (10.0, 95.0, 100.0), d1_vol, track_id=20)
    d2 = _n(11, 6, (10.0, 105.0, 100.0), d2_vol, track_id=21)
    other_curr = [_n(i, 6, (10.0, 200.0 + i * 30, 200.0), normal_vol, track_id=i) for i in range(2, 8)]
    curr = [d1, d2] + other_curr
    tracks = {1: parent_track, 20: [d1], 21: [d2]}
    for n in other_prev + other_curr:
        tracks.setdefault(n.track_id, []).append(n)
    return prev, curr, tracks


# --- pure helpers ---


@pytest.mark.unit
def test_gate_bounds_unknown_reproduces_the_hardcoded_defaults():
    # This MUST match the literals detect_mitosis_by_volume used before Tier 1.
    assert gate_bounds("unknown") == (0.80, 1.30, 0.15)
    assert gate_bounds("support") == (0.55, 1.45, 0.05)
    assert gate_bounds("contradict") == (0.90, 1.15, 0.30)


@pytest.mark.unit
def test_parent_phenotype_state_support_contradict_unknown():
    track = [_n(5, 18, (0, 0, 0), 100), _n(5, 19, (0, 0, 0), 100), _n(5, 20, (0, 0, 0), 100)]
    assert parent_phenotype_state(track, {(19, 5): ("anaphase", 0.9)}) == "support"
    interphase = {(18, 5): ("interphase", 0.9), (19, 5): ("interphase", 0.9), (20, 5): ("interphase", 0.9)}
    assert parent_phenotype_state(track, interphase) == "contradict"
    assert parent_phenotype_state(track, None) == "unknown"
    assert parent_phenotype_state(track, {}) == "unknown"
    # low confidence / uncertain -> unknown (never contradicts on weak evidence)
    assert parent_phenotype_state(track, {(20, 5): ("uncertain", 0.9), (19, 5): ("interphase", 0.3)}) == "unknown"
    # NaN confidence (missing/undefined source value) must be gated out, not treated as
    # passing the min_confidence check -> a NaN-confidence mitotic label yields "unknown".
    assert parent_phenotype_state(track, {(19, 5): ("anaphase", float("nan"))}) == "unknown"


@pytest.mark.unit
def test_predictions_by_obj_from_dataframe():
    pd = pytest.importorskip("pandas")
    df = pd.DataFrame(
        {
            "object_id": [5, 6],
            "timepoint": [19, 20],
            "predicted_class": ["anaphase", "interphase"],
            "confidence": [0.9, 0.8],
        }
    )
    lut = predictions_by_obj_from_dataframe(df)
    assert lut[(19, 5)] == ("anaphase", 0.9)
    assert lut[(20, 6)] == ("interphase", 0.8)
    assert predictions_by_obj_from_dataframe(pd.DataFrame({"x": [1]})) == {}  # missing cols
    # A malformed confidence skips just that row, not the whole build.
    bad = pd.DataFrame(
        {
            "object_id": [5, 6],
            "timepoint": [19, 20],
            "predicted_class": ["anaphase", "interphase"],
            "confidence": ["oops", 0.8],
        }
    )
    bad_lut = predictions_by_obj_from_dataframe(bad)
    assert (19, 5) not in bad_lut
    assert bad_lut[(20, 6)] == ("interphase", 0.8)


# --- detector behavior: OFF is unchanged; ON recovers/rejects ---


@pytest.mark.unit
def test_detector_off_is_unchanged_accepts_inband_division():
    # combined 1000 = 1.0x normal -> in the default 0.8-1.3 band -> detected, predictions=None
    prev, curr, tracks = _scenario(500, 500)
    assert detect_mitosis_by_volume(prev, curr, tracks, {}, [100], avg_diameter=20.0, z_scale=3.125) == 1


@pytest.mark.unit
def test_detector_off_rejects_offband_division():
    # combined 700 = 0.7x normal < 0.8 default low bound -> rejected, predictions=None
    prev, curr, tracks = _scenario(400, 300)
    assert detect_mitosis_by_volume(prev, curr, tracks, {}, [100], avg_diameter=20.0, z_scale=3.125) == 0


@pytest.mark.unit
def test_detector_support_recovers_offband_division():
    # same 0.7x-combined division the default rejects is ACCEPTED when the parent is mitotic
    prev, curr, tracks = _scenario(400, 300)
    preds = {(5, 1): ("anaphase", 0.9)}  # parent (label 1) at its condensed frame t5
    assert (
        detect_mitosis_by_volume(
            prev, curr, tracks, {}, [100], avg_diameter=20.0, z_scale=3.125, predictions_by_obj=preds
        )
        == 1
    )


@pytest.mark.unit
def test_detector_contradict_rejects_inband_division():
    # a division the default accepts (0.85x, in band) is REJECTED when the parent is interphase
    prev, curr, tracks = _scenario(450, 400)  # combined 850 = 0.85x -> in default band, below contradict 0.9
    preds = {(t, 1): ("interphase", 0.9) for t in (3, 4, 5)}
    assert (
        detect_mitosis_by_volume(
            prev, curr, tracks, {}, [100], avg_diameter=20.0, z_scale=3.125, predictions_by_obj=preds
        )
        == 0
    )


@pytest.mark.unit
def test_swap_combined_band_unknown_is_the_exact_default():
    from bfs2.tracking.phenotype_gate import swap_combined_band

    assert swap_combined_band("unknown") == (0.60, 1.40)  # swap_if_better's literal default
    assert swap_combined_band("support") == (0.45, 1.55)  # widen
    assert swap_combined_band("contradict") == (0.75, 1.25)  # tighten


@pytest.mark.unit
def test_swap_if_better_accepts_predictions_arg_and_is_noop_without():
    # smoke: the new param is optional and defaults to no phenotype modulation
    import inspect

    from bfs2.tracking.cost_functions import swap_if_better

    sig = inspect.signature(swap_if_better)
    assert "predictions_by_obj" in sig.parameters
    assert sig.parameters["predictions_by_obj"].default is None
