"""The training join must give the pre-change code's X, y and sample ids, bit for bit.

Three loaders see the same table and the same annotations: the frozen copy of
the old in-memory FeatureLoader (``_legacy_classification``), today's
FeatureLoader (whose object-level expansion no longer scans the table once per
annotation), and StreamingFeatureLoader reading the table from disk in small
row blocks. Every output -- detected features, fitted scaler, X (values and
dtype), y, sample ids, class names, and the error when there is one -- must
agree.
"""

from __future__ import annotations

import copy
import warnings

import numpy as np
import pandas as pd
import pytest

from bfs2.classification.annotation_manager import CellAnnotationManager
from bfs2.classification.feature_loader import FeatureLoader, StreamingFeatureLoader
from bfs2.classification.feature_table import FeatureTable

from ._legacy_classification import LegacyFeatureLoader

pq = pytest.importorskip("pyarrow.parquet")

pytestmark = pytest.mark.unit


def _features(rng: np.random.Generator, one_based: bool, with_dataset: bool, float32: bool) -> pd.DataFrame:
    rows = []
    for scene in ("S0", "S1"):
        for t in range(int(one_based), 6 + int(one_based)):
            n = int(rng.integers(8, 25))
            rows.append(
                pd.DataFrame(
                    {
                        "scene_id": scene,
                        "timepoint": t,
                        "object_id": rng.permutation(40)[:n] + 1,
                    }
                )
            )
    frame = pd.concat(rows, ignore_index=True)
    n = len(frame)
    frame["int_mean"] = rng.standard_normal(n) * 50 + 100
    frame["volume"] = rng.integers(10, 5000, n)
    frame["texture_contrast"] = rng.standard_normal(n)
    frame.loc[rng.random(n) < 0.1, "texture_contrast"] = np.nan
    frame["shape_area"] = rng.standard_normal(n) ** 2
    poisoned = frame["shape_area"].map(repr).astype(object)
    poisoned[rng.random(n) < 0.05] = "1.#INF"
    frame["poisoned_feature"] = poisoned  # text in both formats; mostly numbers
    frame["neighbors"] = [f"{a},{b}" for a, b in rng.integers(0, 9, (n, 2))]
    if float32:
        # Every feature float32 (the text columns dropped), so X is float32 and
        # the scalers take their float32 paths.
        for column in ("int_mean", "volume", "texture_contrast", "shape_area"):
            frame[column] = frame[column].astype(np.float32)
        frame = frame.drop(columns=["poisoned_feature", "neighbors"])
    if with_dataset:
        frame["dataset_id"] = np.where(rng.random(n) < 0.5, "plateA", "plateB")
    return frame


def _annotations(rng: np.random.Generator, features: pd.DataFrame, kind: str, conflicts: bool = False):
    sample = features.sample(n=min(60, len(features)), random_state=int(rng.integers(1 << 30)))
    labels = rng.choice(["healthy", "apoptotic", "mitotic", "unlabeled"], len(sample), p=[0.4, 0.3, 0.2, 0.1])
    timepoints = sample["timepoint"].to_numpy() - (1 if rng.random() < 0.5 else 0)
    object_level = rng.random(len(sample)) < 0.25
    timepoints = np.where(object_level, -1, timepoints)
    if kind == "manager":
        manager = CellAnnotationManager(class_names=["unlabeled", "healthy", "apoptotic", "mitotic"])
        seen = set()
        for row, label, tp in zip(sample.itertuples(), labels, timepoints, strict=True):
            dataset = getattr(row, "dataset_id", "") if rng.random() < 0.7 else ""
            key = (row.scene_id, row.object_id, tp, dataset)
            if key in seen:
                continue
            seen.add(key)
            manager.annotate(
                object_id=int(row.object_id),
                timepoint=int(tp),
                class_label=str(label),
                scene_id=row.scene_id if rng.random() < 0.9 else "",
                dataset_id=dataset,
            )
        return manager
    frame = pd.DataFrame(
        {
            "object_id": sample["object_id"].to_numpy(),
            "timepoint": timepoints,
            "label": labels,
        }
    )
    if rng.random() < 0.6:
        frame["scene_id"] = sample["scene_id"].to_numpy()
    if not conflicts:
        # One annotation per object (per scene when the join uses scenes), so
        # the object-level rows cannot collide with a differently labelled row.
        frame = frame.drop_duplicates(subset=[c for c in ("object_id", "scene_id") if c in frame.columns])
    if kind == "frame_numeric":
        frame["label"] = pd.Series(labels).map({"healthy": 1, "apoptotic": 2, "mitotic": 3, "unlabeled": 0})
        frame["confidence"] = 0.5
    return frame


def _run(loader_cls, source, annotations, method):
    loader = loader_cls(source)
    if method != "none":
        loader.normalize(method=method)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        X, y, ids = loader.get_training_data(copy.deepcopy(annotations))
    return loader, X, y, ids


def _outcome(loader_cls, source, annotations, method):
    try:
        return _run(loader_cls, source, annotations, method), None
    except Exception as exc:  # noqa: BLE001 - the error itself is compared
        return None, (type(exc), str(exc))


def _assert_same_arrays(a: np.ndarray, b: np.ndarray, what: str):
    assert a.dtype == b.dtype, (what, a.dtype, b.dtype)
    assert a.shape == b.shape, (what, a.shape, b.shape)
    if a.dtype.kind == "f":
        assert np.array_equal(np.ascontiguousarray(a).view(np.uint8), np.ascontiguousarray(b).view(np.uint8)), what
    else:
        assert np.array_equal(a, b), what


def _compare(reference, other, label):
    (ref, ref_error), (got, got_error) = reference, other
    assert got_error == ref_error, (label, ref_error, got_error)
    if ref_error is not None:
        return
    (ref_loader, rX, ry, rids), (got_loader, gX, gy, gids) = ref, got
    assert got_loader.feature_columns == ref_loader.feature_columns, label
    _assert_same_arrays(gX, rX, f"{label} X")
    _assert_same_arrays(gy, ry, f"{label} y")
    _assert_same_arrays(gids, rids, f"{label} sample ids")
    if len(rX):
        assert got_loader.get_training_class_names() == ref_loader.get_training_class_names(), label
    if ref_loader.scaler is not None:
        for name, value in vars(ref_loader.scaler).items():
            mine = vars(got_loader.scaler)[name]
            if isinstance(value, np.ndarray) and name not in ("data_min_", "data_max_"):
                _assert_same_arrays(np.atleast_1d(mine), np.atleast_1d(value), f"{label} scaler {name}")


@pytest.fixture
def small_blocks(monkeypatch):
    """Parquet blocks of 13 rows, so every table spans many blocks."""
    original = FeatureTable.block_rows

    def block_rows(self, n_columns=None):
        return 13 if self.format == "parquet" else original(self, n_columns)

    monkeypatch.setattr(FeatureTable, "block_rows", block_rows)


CASES = [
    # kind, one_based, with_dataset, float32, conflicts
    ("manager", True, False, False, False),
    ("manager", False, True, False, False),
    ("manager", True, True, True, False),
    ("frame", True, False, False, False),
    ("frame", False, True, True, False),
    ("frame", True, False, False, True),
    ("frame_numeric", False, False, False, False),
    ("frame_numeric", True, True, True, False),
    ("frame_numeric", False, False, False, True),
]


@pytest.mark.parametrize("case", range(len(CASES)))
@pytest.mark.parametrize("method", ["none", "standard", "robust", "minmax"])
def test_training_join_matches_the_pre_change_loader(tmp_path, small_blocks, case, method):
    kind, one_based, with_dataset, float32, conflicts = CASES[case]
    rng = np.random.default_rng(case)
    features = _features(rng, one_based=one_based, with_dataset=with_dataset, float32=float32)
    annotations = _annotations(rng, features, kind, conflicts=conflicts)

    parquet = tmp_path / "features.parquet"
    features.to_parquet(parquet, index=False)
    csv = tmp_path / "features.csv"
    features.to_csv(csv, index=False)

    for path, read in ((parquet, pd.read_parquet), (csv, pd.read_csv)):
        whole = read(path)
        reference = _outcome(LegacyFeatureLoader, whole.copy(), annotations, method)
        _compare(reference, _outcome(FeatureLoader, whole.copy(), annotations, method), f"FeatureLoader {path.name}")
        _compare(reference, _outcome(StreamingFeatureLoader, path, annotations, method), f"streaming {path.name}")


def test_object_level_annotation_expands_to_every_timepoint_in_table_order(tmp_path, small_blocks):
    features = pd.DataFrame(
        {
            "scene_id": ["S0", "S0", "S1", "S0", "S0", "S1"],
            "timepoint": [3, 1, 1, 2, 3, 2],
            "object_id": [7, 7, 7, 7, 8, 7],
            "int_mean": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        }
    )
    path = tmp_path / "f.parquet"
    features.to_parquet(path, index=False)
    annotations = pd.DataFrame(
        {"object_id": [7, 7], "timepoint": [-1, 2], "label": ["a", "b"], "scene_id": ["S0", "S0"]}
    )
    for loader in (FeatureLoader(features.copy()), StreamingFeatureLoader(path)):
        X, y, ids = loader.get_training_data(annotations.copy())
        # S0 object 7 at t=3, 1 (object-level label "a") and t=2 (its own label "b"), in table order.
        assert ids.tolist() == [[7, 3], [7, 1], [7, 2]]
        assert X[:, 0].tolist() == [1.0, 2.0, 4.0]
        assert [loader.get_training_class_names()[i] for i in y] == ["a", "a", "b"]


def test_object_level_expansion_does_not_scan_the_table_per_annotation(monkeypatch):
    """The old loop compared the whole object-id column once per object-level annotation."""
    n_objects = 300
    features = pd.DataFrame(
        {
            "object_id": np.repeat(np.arange(n_objects), 4),
            "timepoint": np.tile(np.arange(4), n_objects),
            "int_mean": np.arange(4 * n_objects, dtype=float),
        }
    )
    annotations = pd.DataFrame({"object_id": np.arange(n_objects), "timepoint": -1, "label": "a"})
    calls = {"n": 0}
    original_eq = pd.Series.__eq__

    def counting_eq(self, other):
        if self.name == "object_id":
            calls["n"] += 1
        return original_eq(self, other)

    monkeypatch.setattr(pd.Series, "__eq__", counting_eq)
    X, _, _ = FeatureLoader(features).get_training_data(annotations)
    assert len(X) == 4 * n_objects
    assert calls["n"] < 10, f"{calls['n']} full-column comparisons for {n_objects} annotations"


def test_streaming_loader_reads_only_labelled_rows_into_memory(tmp_path, small_blocks, monkeypatch):
    rng = np.random.default_rng(9)
    features = _features(rng, one_based=True, with_dataset=False, float32=False)
    path = tmp_path / "f.parquet"
    features.to_parquet(path, index=False)
    monkeypatch.setattr(FeatureTable, "read", lambda *a, **k: pytest.fail("the whole table was read"))
    loader = StreamingFeatureLoader(path)
    loader.normalize("standard")
    X, _, _ = loader.get_training_data(_annotations(rng, features, "frame"))
    assert 0 < len(X) <= len(features)
    assert len(loader) == len(features)


def test_streaming_side_keeps_only_annotated_object_scene_pairs(tmp_path, small_blocks):
    """Mask labels repeat in every scene: only the annotated (object, scene)'s rows are collected."""
    from bfs2.classification.feature_loader import _TableFeatures

    scenes = [f"S{i}" for i in range(50)]
    features = pd.DataFrame(
        {
            "scene_id": np.repeat(scenes, 4 * 3),
            "timepoint": np.tile(np.repeat(np.arange(4), 3), 50),
            "object_id": np.tile([7, 8, 9], 50 * 4),
            "int_mean": np.arange(600, dtype=float),
        }
    )
    path = tmp_path / "f.parquet"
    features.to_parquet(path, index=False)
    side = _TableFeatures(StreamingFeatureLoader(path), "scene_id", "dataset_id")
    side.cast_ids("object_id", "timepoint", {(7, "S3")}, "scene_id")
    assert sum(len(part) for part in side._timepoint_rows) == 4

    annotations = pd.DataFrame({"object_id": [7], "timepoint": [-1], "label": ["a"], "scene_id": ["S3"]})
    X, _, ids = StreamingFeatureLoader(path).get_training_data(annotations)
    expected, _, expected_ids = FeatureLoader(features.copy()).get_training_data(annotations.copy())
    np.testing.assert_array_equal(X, expected)
    np.testing.assert_array_equal(ids, expected_ids)


@pytest.mark.parametrize("annotated_datasets", [False, True])
def test_categorical_keys_join_like_the_whole_table(tmp_path, small_blocks, annotated_datasets):
    """Parquet written from categoricals (or partitioned by plate) reads scene/dataset ids as categories."""
    rng = np.random.default_rng(3)
    features = _features(rng, one_based=True, with_dataset=True, float32=False)
    features["scene_id"] = pd.Categorical(features["scene_id"])
    features["dataset_id"] = pd.Categorical(features["dataset_id"])
    path = tmp_path / "f.parquet"
    features.to_parquet(path, index=False, row_group_size=50)
    sample = features.sample(n=40, random_state=1)
    annotations = pd.DataFrame(
        {"object_id": sample["object_id"].to_numpy(), "timepoint": sample["timepoint"].to_numpy(), "label": "a"}
    )
    annotations["scene_id"] = sample["scene_id"].astype(str).to_numpy()
    annotations.loc[annotations.index[::2], "label"] = "b"
    if annotated_datasets:
        annotations["dataset_id"] = sample["dataset_id"].astype(str).to_numpy()
    annotations = annotations.drop_duplicates(subset=["object_id", "timepoint", "scene_id"])
    reference = _outcome(LegacyFeatureLoader, pd.read_parquet(path), annotations, "standard")
    _compare(reference, _outcome(StreamingFeatureLoader, path, annotations, "standard"), "categorical keys")
