"""The learned tracking scorer: tree evaluation, model loading, features, and where it may act."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from bfs2.tracking import learned_scorer, mitosis_detection
from bfs2.tracking.learned_scorer import (
    DIVISION_FEATURES,
    LINK_FEATURES,
    DivisionContext,
    TreeEnsemble,
    division_vetoer,
    link_candidate_observer,
    link_features,
    load_tracking_scorer,
)
from bfs2.tracking.nucleus_tracker import Nucleus, NucleusTracker


def _nuc(label, tp, centroid, area, track_id=None, planar=True):
    n = Nucleus(label_id=label, mask=None, timepoint=tp, centroid=centroid, area=area)
    n.track_id = track_id
    n.planar = planar
    n.volume_um3 = float(area)
    return n


def _constant(p: float, features=DIVISION_FEATURES, threshold=0.5) -> dict:
    """A tree-free model that scores every candidate ``p``."""
    return {"features": list(features), "threshold": threshold, "baseline": math.log(p / (1 - p)), "trees": []}


def _write(tmp_path, spec) -> str:
    path = tmp_path / "model.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    return str(path)


@pytest.mark.unit
def test_tree_ensemble_matches_sklearn_probabilities():
    sklearn = pytest.importorskip("sklearn.ensemble")
    rng = np.random.default_rng(0)
    x = rng.normal(size=(400, 4))
    x[rng.random(x.shape) < 0.1] = np.nan  # missing values take the learned branch
    y = ((np.nan_to_num(x[:, 0]) + 0.5 * np.nan_to_num(x[:, 1]) ** 2) > 0.3).astype(int)
    model = sklearn.HistGradientBoostingClassifier(max_iter=20, max_depth=3, random_state=0).fit(x, y)

    spec = learned_scorer.export_hist_gradient_boosting(model, ["a", "b", "c", "d"])
    ours = TreeEnsemble(json.loads(json.dumps(spec))).predict_proba(x)

    np.testing.assert_allclose(ours, model.predict_proba(x)[:, 1], atol=1e-5)
    single = TreeEnsemble(spec)  # one candidate at a time takes the list walk
    np.testing.assert_allclose([single.predict_proba(row)[0] for row in x], ours, atol=1e-12)


@pytest.mark.unit
@pytest.mark.parametrize("setting", [None, "", "none", "None", "off", "false"])
def test_load_tracking_scorer_off_values_load_nothing(setting):
    assert load_tracking_scorer(setting) is None


@pytest.mark.unit
def test_load_tracking_scorer_reads_a_model_file(tmp_path):
    models = load_tracking_scorer(_write(tmp_path, {"division": _constant(0.2)}))

    assert set(models) == {"division"}
    assert models["division"].predict_proba(np.zeros(len(DIVISION_FEATURES)))[0] == pytest.approx(0.2)


@pytest.mark.unit
def test_load_tracking_scorer_refuses_a_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="track_link_model"):
        load_tracking_scorer(str(tmp_path / "absent.json"))


@pytest.mark.unit
def test_load_tracking_scorer_refuses_a_model_trained_on_other_features(tmp_path):
    with pytest.raises(ValueError, match="Retrain"):
        load_tracking_scorer(_write(tmp_path, {"division": _constant(0.2, features=("centring",))}))


@pytest.mark.unit
def test_the_shipped_model_loads():
    models = load_tracking_scorer("default")

    assert set(models) == {"division"}
    assert 0.0 < models["division"].threshold < 0.5  # a veto needs the model to be confident
    assert learned_scorer.DEFAULT_MODEL_PATH.stat().st_size < 500_000


def _textbook_division():
    """Mother at (50, 50) whose daughters sit either side of her, each half her size."""
    mother = _nuc(1, 4, (0.0, 50.0, 50.0), 400, track_id=7)
    history = [_nuc(1, t, (0.0, 50.0, 50.0 - (4 - t)), 400, track_id=7) for t in range(4)]
    d1 = _nuc(1, 5, (0.0, 50.0, 42.0), 200, track_id=7)
    d2 = _nuc(2, 5, (0.0, 50.0, 58.0), 200)
    far = _nuc(3, 5, (0.0, 10.0, 10.0), 380)
    tracks = {7: [*history, mother, d1]}
    return mother, d1, d2, far, tracks


@pytest.mark.unit
def test_division_features_describe_a_textbook_division():
    mother, d1, d2, far, tracks = _textbook_division()
    cost = np.array([[0.3, 0.4, 2.0]])
    ctx = DivisionContext([mother], [d1, d2, far], cost, {0: 0}, tracks, 1.0)

    f = dict(zip(DIVISION_FEATURES, ctx.features(mother, d1, d2, source_split=True), strict=True))

    assert f["source_split"] == 1.0
    assert f["centring"] == pytest.approx(0.0)
    assert f["between"] == pytest.approx(0.5)
    assert f["conservation"] == pytest.approx(1.0)
    assert f["sisters"] == pytest.approx(1.0)
    assert f["sep_sisters"] == pytest.approx(16.0 / math.sqrt(400 / math.pi))
    assert f["track_age"] == 5.0
    assert f["speed"] == pytest.approx(1.0 / math.sqrt(400 / math.pi))
    assert f["cost_d1"] == pytest.approx(0.3)
    assert f["cost_d2"] == pytest.approx(0.4)
    assert math.isnan(f["alt_cost_d2"])  # a single previous nucleus has no alternative
    assert f["d2_held"] == 0.0
    assert math.isnan(f["signal_conservation"])  # no intensity image


@pytest.mark.unit
def test_division_vetoer_is_none_without_a_model_or_recorder():
    assert division_vetoer(None, lambda: None, source_split=True) is None


@pytest.mark.unit
def test_division_vetoer_vetoes_below_threshold_and_builds_its_context_once():
    mother, d1, d2, far, tracks = _textbook_division()
    built = []

    def context():
        built.append(1)
        return DivisionContext([mother], [d1, d2, far], None, {}, tracks, 1.0)

    low = division_vetoer({"division": TreeEnsemble(_constant(0.1))}, context, source_split=False)
    high = division_vetoer({"division": TreeEnsemble(_constant(0.9))}, context, source_split=False)

    assert low(mother, d1, d2) and low(mother, d1, d2)
    assert not high(mother, d1, d2)
    assert len(built) == 2  # one context per vetoer, however many candidates


@pytest.mark.unit
def test_division_vetoer_records_every_candidate(monkeypatch):
    mother, d1, d2, far, tracks = _textbook_division()
    rows = []
    monkeypatch.setattr(learned_scorer, "CANDIDATE_RECORDER", rows.append)

    vetoer = division_vetoer(None, lambda: DivisionContext([mother], [d1, d2, far], None, {}, tracks, 1.0), True)

    assert not vetoer(mother, d1, d2)
    assert rows[0]["t"] == 5 and rows[0]["parent"] == 1 and (rows[0]["d1"], rows[0]["d2"]) == (1, 2)
    assert set(DIVISION_FEATURES) <= set(rows[0])


def _split_frame():
    """A division the matcher split into continuation (track 7) + newborn, as the split detector sees it."""
    mother, d1, d2, far, tracks = _textbook_division()
    d2.track_id = 20
    tracks[20] = [d2]
    return mother, d1, d2, tracks


def _split(vetoer):
    mother, d1, d2, tracks = _split_frame()
    return mitosis_detection.detect_division_by_splitting(
        [mother], [d1, d2], tracks, {}, [100], search_radius=30.0, z_scale=1.0, division_refuted=vetoer
    )


@pytest.mark.unit
def test_the_split_detector_admits_the_textbook_division_the_model_accepts_and_refuses_the_one_it_vetoes():
    def vetoer(p):
        return division_vetoer(
            {"division": TreeEnsemble(_constant(p))}, lambda: DivisionContext([], [], None, {}, {}, 1.0), True
        )

    assert _split(None) == 1
    assert _split(vetoer(0.9)) == 1
    assert _split(vetoer(0.1)) == 0


@pytest.mark.unit
def test_tracker_link_model_none_builds_no_scorer():
    tracker = NucleusTracker(search_radius=30.0, link_model="none")

    assert tracker.link_models is None
    refuted = object()
    assert tracker._learned_refuters(refuted, [], [], None, {}) == (refuted, refuted, None)


@pytest.mark.unit
def test_link_features_rank_each_candidate_against_its_row_and_column():
    prev = [_nuc(1, 0, (0.0, 0.0, 0.0), 100), _nuc(2, 0, (0.0, 0.0, 30.0), 100)]
    curr = [_nuc(1, 1, (0.0, 0.0, 2.0), 100), _nuc(2, 1, (0.0, 0.0, 28.0), 120)]
    cost = np.array([[0.2, 0.5], [1.5, 0.1]])

    rows, cols, x = link_features(prev, curr, cost, {}, 1.0)
    f = {(int(r), int(c)): dict(zip(LINK_FEATURES, v, strict=True)) for r, c, v in zip(rows, cols, x, strict=True)}

    assert set(f) == {(0, 0), (0, 1), (1, 1)}
    assert f[(0, 0)]["row_gap"] == pytest.approx(-0.3)
    assert f[(0, 1)]["row_gap"] == pytest.approx(0.3)
    assert f[(0, 1)]["col_gap"] == pytest.approx(0.4)
    assert math.isnan(f[(0, 0)]["col_gap"])  # nothing else competes for current nucleus 1
    assert (f[(0, 1)]["row_n"], f[(0, 1)]["col_n"]) == (2.0, 2.0)
    assert f[(0, 0)]["dist"] == pytest.approx(2.0 / math.sqrt(100 / math.pi))
    assert f[(1, 1)]["size_ratio"] == pytest.approx(math.log(1.2))


@pytest.mark.unit
def test_link_candidate_observer_records_every_candidate_link(monkeypatch):
    prev = [_nuc(1, 0, (0.0, 0.0, 0.0), 100), _nuc(2, 0, (0.0, 0.0, 30.0), 100)]
    curr = [_nuc(5, 1, (0.0, 0.0, 2.0), 100), _nuc(6, 1, (0.0, 0.0, 28.0), 100)]
    seen = []
    monkeypatch.setattr(learned_scorer, "LINK_RECORDER", lambda *a: seen.append(a))

    link_candidate_observer(prev, curr, {}, 1.0)(np.array([[0.2, 0.5], [1.5, 0.1]]))

    ((t, prev_labels, curr_labels, x),) = seen
    assert t == 1
    assert list(zip(prev_labels, curr_labels, strict=True)) == [(1, 5), (1, 6), (2, 6)]
    assert x.shape == (3, len(LINK_FEATURES))


@pytest.mark.unit
def test_link_candidate_observer_is_none_without_a_recorder():
    assert link_candidate_observer([], [], {}, 1.0) is None
