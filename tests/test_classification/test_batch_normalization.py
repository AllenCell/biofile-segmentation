"""Stage 3: per-batch robust z-score.

The existing `cls_normalize` fits ONE scaler over the whole pooled table,
which centres the mixture and leaves per-plate offsets intact. These tests
pin the difference, and the inference asymmetry that makes this a contract
rather than a parameter: a new plate must be normalised against its OWN
statistics, never the training plates'.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bfs2.classification.batch_normalization import (
    MIN_ROWS_FOR_BATCH_STATS,
    compute_batch_stats,
    normalize_new_batch,
    normalize_per_batch,
)

FEATURES = ["volume", "int_mean"]


def _plate(dataset_id: str, offset: float, n: int = 60, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "dataset_id": [dataset_id] * n,
            "volume": rng.normal(100 + offset, 5, n),
            "int_mean": rng.normal(50 + offset, 3, n),
        }
    )


@pytest.mark.unit
def test_a_per_plate_offset_is_removed():
    """The point of the exercise: two plates shifted apart come back aligned."""
    pooled = pd.concat([_plate("plateA", 0.0, seed=1), _plate("plateB", 40.0, seed=2)], ignore_index=True)
    before = pooled.groupby("dataset_id")["volume"].median()
    assert abs(before["plateA"] - before["plateB"]) > 30

    normalized, stats, _ = normalize_per_batch(pooled, FEATURES)

    after = normalized.groupby("dataset_id")["volume"].median()
    assert abs(after["plateA"] - after["plateB"]) < 0.2
    assert set(stats) == {"plateA", "plateB"}


@pytest.mark.unit
def test_a_single_global_scaler_would_not_have_done_that():
    """Contrast with cls_normalize: one scaler centres the mixture."""
    pooled = pd.concat([_plate("plateA", 0.0, seed=1), _plate("plateB", 40.0, seed=2)], ignore_index=True)

    globally = (pooled["volume"] - pooled["volume"].median()) / pooled["volume"].std()
    gap = abs(globally[pooled["dataset_id"] == "plateA"].median() - globally[pooled["dataset_id"] == "plateB"].median())

    assert gap > 1.0, "a global scaler leaves the plates separated; that is why Stage 3 exists"


@pytest.mark.unit
def test_each_batch_is_centred_on_its_own_median():
    pooled = pd.concat([_plate("plateA", 0.0, seed=1), _plate("plateB", 40.0, seed=2)], ignore_index=True)

    normalized, _, _ = normalize_per_batch(pooled, FEATURES)

    for _, group in normalized.groupby("dataset_id"):
        assert abs(group["volume"].median()) < 1e-9


@pytest.mark.unit
def test_a_constant_feature_does_not_produce_infinities():
    frame = pd.DataFrame({"dataset_id": ["p"] * 40, "volume": [7.0] * 40, "int_mean": [1.0] * 40})

    normalized, _, _ = normalize_per_batch(frame, FEATURES)

    assert np.isfinite(normalized[FEATURES].to_numpy()).all(), "a zero MAD must not divide by zero"


@pytest.mark.unit
def test_a_batch_too_small_to_estimate_is_left_alone_and_named():
    small = pd.DataFrame({"dataset_id": ["tiny"] * 4, "volume": [1.0, 2, 3, 4], "int_mean": [1.0, 2, 3, 4]})
    pooled = pd.concat([_plate("plateA", 0.0, seed=1), small], ignore_index=True)

    normalized, stats, report = normalize_per_batch(pooled, FEATURES)

    assert "tiny" not in stats
    assert report["batches_left_alone"] == {"tiny": 4}
    tiny_rows = normalized[normalized["dataset_id"] == "tiny"]
    assert tiny_rows["volume"].tolist() == [1.0, 2.0, 3.0, 4.0], "an estimate from 4 cells is not a correction"


@pytest.mark.unit
def test_a_table_with_no_batch_column_says_how_to_get_one():
    frame = pd.DataFrame({"volume": [1.0] * 40, "int_mean": [1.0] * 40})

    with pytest.raises(ValueError, match="assemble_training_table"):
        normalize_per_batch(frame, FEATURES)


@pytest.mark.unit
def test_a_new_plate_is_normalised_against_itself():
    """Using the training plates' stats here would reintroduce the offset."""
    new_plate = _plate("plateC", 100.0, seed=3).drop(columns=["dataset_id"])

    normalized, stats = normalize_new_batch(new_plate, FEATURES, dataset_id="plateC")

    assert abs(normalized["volume"].median()) < 1e-9
    assert stats.dataset_id == "plateC"
    assert abs(stats.median["volume"] - new_plate["volume"].median()) < 1e-9


@pytest.mark.unit
def test_predicting_too_few_cells_raises_rather_than_guessing():
    tiny = pd.DataFrame({"volume": [1.0, 2.0], "int_mean": [1.0, 2.0]})

    with pytest.raises(ValueError, match=f"at least {MIN_ROWS_FOR_BATCH_STATS}"):
        normalize_new_batch(tiny, FEATURES, dataset_id="plateC")


@pytest.mark.unit
def test_stats_round_trip_for_persistence():
    from bfs2.classification.batch_normalization import BatchStats

    stats = compute_batch_stats(_plate("plateA", 0.0, seed=1), FEATURES, dataset_id="plateA")

    restored = BatchStats.from_dict(stats.to_dict())

    assert restored.dataset_id == "plateA"
    assert restored.median == stats.median
    assert restored.scale == stats.scale


@pytest.mark.unit
def test_outliers_do_not_drag_the_centre():
    """Median/MAD, not mean/std: a few saturated cells must not move the plate."""
    clean = _plate("plateA", 0.0, n=60, seed=5)
    with_outliers = clean.copy()
    with_outliers.loc[:4, "volume"] = 100000.0

    clean_stats = compute_batch_stats(clean, FEATURES, "plateA")
    dirty_stats = compute_batch_stats(with_outliers, FEATURES, "plateA")

    assert abs(clean_stats.median["volume"] - dirty_stats.median["volume"]) < 2.0


@pytest.mark.unit
def test_integer_feature_columns_accept_float_z_scores():
    """Assigning floats into an int column warns today and will raise later."""
    import warnings

    frame = pd.DataFrame(
        {
            "dataset_id": ["p"] * 40,
            "volume": np.arange(40, dtype=np.int64),
            "int_mean": np.arange(40, dtype=np.int32),
        }
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        normalized, _, _ = normalize_per_batch(frame, FEATURES)

    assert normalized["volume"].dtype.kind == "f"
    assert abs(normalized["volume"].median()) < 1e-9


@pytest.mark.unit
def test_statistics_come_from_the_population_not_the_rows_being_transformed():
    """BFS-07: training and prediction have to land on the same coordinates.

    ``normalize_new_batch`` estimates from the whole plate at prediction time,
    so estimating here from the labelled subset gave the same real cell one
    value while training and another while predicting — both halves succeeding.
    """
    plate = _plate("small", 0.0, n=40, seed=4).drop(columns=["dataset_id"])
    labelled = plate.iloc[:20].copy()
    labelled["dataset_id"] = "small"
    population = plate.copy()
    population["dataset_id"] = "small"

    train, _, report = normalize_per_batch(labelled, FEATURES, population=population)
    infer, _ = normalize_new_batch(plate, FEATURES, dataset_id="small")

    assert report["batches_left_alone"] == {}
    assert report["stats_rows_per_batch"] == {"small": 40}
    for column in FEATURES:
        assert train.loc[0, column] == pytest.approx(infer.loc[0, column])


@pytest.mark.unit
def test_a_batch_whose_population_is_too_small_is_still_left_alone_and_named():
    labelled = pd.DataFrame({"dataset_id": ["tiny"] * 4, "volume": [1.0, 2, 3, 4], "int_mean": [1.0, 2, 3, 4]})
    population = pd.DataFrame({"dataset_id": ["tiny"] * 10, "volume": [1.0] * 10, "int_mean": [1.0] * 10})

    normalized, stats, report = normalize_per_batch(labelled, FEATURES, population=population)

    assert stats == {}
    assert report["batches_left_alone"] == {"tiny": 10}, "the population size decides, not the labelled count"
    assert normalized["volume"].tolist() == [1.0, 2.0, 3.0, 4.0]


@pytest.mark.unit
def test_a_batch_missing_from_the_population_is_named():
    labelled = pd.concat([_plate("plateA", 0.0, seed=1), _plate("plateB", 40.0, seed=2)], ignore_index=True)
    population = _plate("plateA", 0.0, seed=1)

    with pytest.raises(ValueError, match="plateB"):
        normalize_per_batch(labelled, FEATURES, population=population)


@pytest.mark.unit
def test_a_population_without_the_batch_column_says_where_to_get_one():
    labelled = _plate("plateA", 0.0, seed=1)
    population = _plate("plateA", 0.0, seed=1).drop(columns=["dataset_id"])

    with pytest.raises(ValueError, match="population_batch_stats"):
        normalize_per_batch(labelled, FEATURES, population=population)


def _blocks_of(frame: pd.DataFrame, size: int):
    def frames():
        for start in range(0, len(frame), size):
            yield frame.iloc[start : start + size].reset_index(drop=True)

    return frames


def _random_table(seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = int(rng.integers(40, 900))
    frame = pd.DataFrame(
        {
            "dataset_id": rng.choice(["plateA", "plateB", "plateC", None], n, p=[0.45, 0.35, 0.15, 0.05]),
            "volume": rng.normal(100, 25, n),
            "int_mean": rng.integers(0, 40, n),  # many ties
            "texture": rng.standard_normal(n) * 1e-300,
            "text": rng.choice(["1.5", "2", "oops", ""], n),
        }
    )
    frame.loc[rng.random(n) < 0.1, "volume"] = np.nan
    frame.loc[rng.random(n) < 0.02, "volume"] = np.inf
    frame.loc[frame.index[:3], "texture"] = [-0.0, 0.0, -0.0]
    return frame


STREAM_FEATURES = ["volume", "int_mean", "texture", "text", "absent_cells"]


@pytest.mark.unit
@pytest.mark.parametrize("seed", range(6))
def test_stream_batch_stats_equals_compute_batch_stats_per_group(seed):
    """Streaming median/MAD per plate is the in-memory np.median arithmetic, bit for bit."""
    from bfs2.classification.batch_normalization import stream_batch_stats

    frame = _random_table(seed)
    frame["absent_cells"] = np.nan
    expected = [
        (key, compute_batch_stats(group, STREAM_FEATURES, dataset_id=str(key)))
        for key, group in frame.groupby("dataset_id", sort=False)
    ]
    got = stream_batch_stats(_blocks_of(frame, 37 + seed), STREAM_FEATURES, batch_column="dataset_id")
    assert [k for k, _ in got] == [k for k, _ in expected]
    for (_, mine), (_, theirs) in zip(got, expected, strict=True):
        assert mine.to_dict() == theirs.to_dict()
        for column in STREAM_FEATURES:
            assert np.float64(mine.median[column]).tobytes() == np.float64(theirs.median[column]).tobytes()
            assert np.float64(mine.scale[column]).tobytes() == np.float64(theirs.scale[column]).tobytes()

    whole = compute_batch_stats(frame, STREAM_FEATURES, dataset_id="(predicted batch)")
    [(key, single)] = stream_batch_stats(_blocks_of(frame, 50), STREAM_FEATURES, dataset_id="(predicted batch)")
    assert key is None and single.to_dict() == whole.to_dict()


@pytest.mark.unit
def test_normalize_per_batch_from_population_stats_equals_from_population_rows():
    from bfs2.classification.batch_normalization import stream_batch_stats

    population = pd.concat(
        [_plate("plateA", 0.0, n=80, seed=1), _plate("plateB", 40.0, n=90, seed=2)], ignore_index=True
    )
    labelled = population.sample(n=50, random_state=3).sort_index()
    stats = {str(k): s for k, s in stream_batch_stats(_blocks_of(population, 33), FEATURES, batch_column="dataset_id")}

    from_rows = normalize_per_batch(labelled, FEATURES, population=population)
    from_stats = normalize_per_batch(labelled, FEATURES, population_stats=stats)

    pd.testing.assert_frame_equal(from_stats[0], from_rows[0])
    assert {k: v.to_dict() for k, v in from_stats[1].items()} == {k: v.to_dict() for k, v in from_rows[1].items()}
    assert from_stats[2] == from_rows[2]
    with pytest.raises(ValueError, match="not both"):
        normalize_per_batch(labelled, FEATURES, population=population, population_stats=stats)
