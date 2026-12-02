"""Tests for annotation manager."""

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bfs2.classification.annotation_manager import CellAnnotation as Annotation
from bfs2.classification.annotation_manager import CellAnnotationManager
from bfs2.classification.annotation_manager import CellAnnotationManager as AnnotationManager


class TestAnnotation:
    """Tests for Annotation dataclass."""

    def test_annotation_creation(self):
        """Test creating an annotation."""
        annotation = Annotation(
            object_id=1,
            timepoint=5,
            class_label="healthy",
            class_id=1,
        )
        assert annotation.object_id == 1
        assert annotation.timepoint == 5
        assert annotation.class_label == "healthy"
        assert annotation.class_id == 1
        assert annotation.confidence == 1.0
        assert annotation.source == "manual"

    def test_annotation_with_centroid(self):
        """Test annotation with centroid."""
        annotation = Annotation(
            object_id=1,
            timepoint=5,
            class_label="healthy",
            class_id=1,
            centroid=(10.5, 100.2, 200.3),
        )
        assert annotation.centroid == (10.5, 100.2, 200.3)

    def test_annotation_to_dict(self):
        """Test converting annotation to dict."""
        annotation = Annotation(
            object_id=1,
            timepoint=5,
            class_label="healthy",
            class_id=1,
            centroid=(10.0, 20.0, 30.0),
        )
        d = annotation.to_dict()
        assert d["object_id"] == 1
        assert d["timepoint"] == 5
        assert d["class_label"] == "healthy"
        assert d["centroid"] == [10.0, 20.0, 30.0]

    def test_annotation_from_dict(self):
        """Test creating annotation from dict."""
        d = {
            "track_id": 2,
            "timepoint": 10,
            "class_label": "apoptotic",
            "class_id": 2,
            "centroid": [5.0, 15.0, 25.0],
            "confidence": 0.8,
            "source": "predicted",
        }
        annotation = Annotation.from_dict(d)
        assert annotation.object_id == 2
        assert annotation.timepoint == 10
        assert annotation.class_label == "apoptotic"
        assert annotation.centroid == (5.0, 15.0, 25.0)
        assert annotation.confidence == 0.8


class TestAnnotationManager:
    """Tests for AnnotationManager."""

    def test_create_manager(self):
        """Test creating annotation manager."""
        manager = AnnotationManager()
        assert len(manager) == 0
        assert "unlabeled" in manager.class_names

    def test_create_manager_with_classes(self):
        """Test creating manager with initial classes."""
        manager = AnnotationManager(class_names=["unlabeled", "healthy", "apoptotic"])
        assert len(manager.class_names) == 3
        assert "healthy" in manager.class_names

    def test_add_class(self):
        """Test adding a class."""
        manager = AnnotationManager()
        class_id = manager.add_class("healthy")
        assert class_id == 1
        assert "healthy" in manager.class_names

    def test_add_duplicate_class(self):
        """Test adding duplicate class returns existing ID."""
        manager = AnnotationManager()
        id1 = manager.add_class("healthy")
        id2 = manager.add_class("healthy")
        assert id1 == id2
        assert manager.class_names.count("healthy") == 1

    def test_annotate(self):
        """Test annotating a cell."""
        manager = AnnotationManager()
        annotation = manager.annotate(
            track_id=1,
            timepoint=5,
            class_label="healthy",
        )
        assert len(manager) == 1
        assert annotation.object_id == 1
        assert annotation.class_label == "healthy"

    def test_annotate_track(self):
        """Test annotating entire track."""
        manager = AnnotationManager()
        annotation = manager.annotate_track(track_id=1, class_label="healthy")
        assert annotation.timepoint == -1

    def test_get_annotation(self):
        """Test getting annotation."""
        manager = AnnotationManager()
        manager.annotate(track_id=1, timepoint=5, class_label="healthy")

        annotation = manager.get_annotation(1, 5)
        assert annotation is not None
        assert annotation.class_label == "healthy"

        # Non-existent annotation
        assert manager.get_annotation(99, 99) is None

    def test_get_annotation_fallback_to_track(self):
        """Test fallback to track-level annotation."""
        manager = AnnotationManager()
        manager.annotate_track(track_id=1, class_label="healthy")

        # Should fall back to track-level annotation
        annotation = manager.get_annotation(1, 10)
        assert annotation is not None
        assert annotation.class_label == "healthy"

    def test_remove_annotation(self):
        """Test removing annotation."""
        manager = AnnotationManager()
        manager.annotate(track_id=1, timepoint=5, class_label="healthy")
        assert len(manager) == 1

        removed = manager.remove_annotation(1, 5)
        assert removed is True
        assert len(manager) == 0

        # Remove non-existent
        removed = manager.remove_annotation(99, 99)
        assert removed is False

    def test_get_class_counts(self):
        """Test getting class counts."""
        manager = AnnotationManager()
        manager.annotate(track_id=1, timepoint=1, class_label="healthy")
        manager.annotate(track_id=2, timepoint=1, class_label="healthy")
        manager.annotate(track_id=3, timepoint=1, class_label="apoptotic")

        counts = manager.get_class_counts()
        assert counts["healthy"] == 2
        assert counts["apoptotic"] == 1

    def test_get_annotated_track_ids(self):
        """Test getting annotated track IDs."""
        manager = AnnotationManager()
        manager.annotate(track_id=1, timepoint=1, class_label="healthy")
        manager.annotate(track_id=2, timepoint=1, class_label="healthy")
        manager.annotate(track_id=1, timepoint=2, class_label="healthy")

        track_ids = manager.get_annotated_track_ids()
        assert track_ids == {1, 2}

    def test_to_dataframe(self):
        """Test converting to DataFrame."""
        manager = AnnotationManager()
        manager.annotate(track_id=1, timepoint=1, class_label="healthy")
        manager.annotate(track_id=2, timepoint=2, class_label="apoptotic")

        df = manager.to_dataframe()
        assert len(df) == 2
        assert "object_id" in df.columns
        assert "class_label" in df.columns

    def test_from_dataframe(self):
        """Test importing from DataFrame."""
        df = pd.DataFrame(
            {
                "track_id": [1, 2, 3],
                "timepoint": [1, 1, 1],
                "class_label": ["healthy", "healthy", "apoptotic"],
            }
        )

        manager = AnnotationManager()
        count = manager.from_dataframe(df)
        assert count == 3
        assert len(manager) == 3

    def test_save_and_load_json(self):
        """Test saving and loading JSON."""
        manager = AnnotationManager()
        manager.annotate(track_id=1, timepoint=1, class_label="healthy")
        manager.annotate(track_id=2, timepoint=2, class_label="apoptotic")

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "annotations.json"
            manager.save(path)

            loaded = AnnotationManager.load(path)
            assert len(loaded) == 2
            assert loaded.get_class_label(1, 1) == "healthy"

    def test_save_and_load_csv(self):
        """Test saving and loading CSV."""
        manager = AnnotationManager()
        manager.annotate(track_id=1, timepoint=1, class_label="healthy")
        manager.annotate(track_id=2, timepoint=2, class_label="apoptotic")

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "annotations.csv"
            manager.save_csv(path)

            loaded = AnnotationManager.load_csv(path)
            assert len(loaded) == 2

    def test_merge(self):
        """Test merging annotation managers."""
        manager1 = AnnotationManager()
        manager1.annotate(track_id=1, timepoint=1, class_label="healthy")

        manager2 = AnnotationManager()
        manager2.annotate(track_id=2, timepoint=1, class_label="apoptotic")
        manager2.annotate(track_id=3, timepoint=1, class_label="mitotic")

        count = manager1.merge(manager2)
        assert count == 2
        assert len(manager1) == 3

    def test_merge_no_overwrite(self):
        """Test merge without overwriting."""
        manager1 = AnnotationManager()
        manager1.annotate(track_id=1, timepoint=1, class_label="healthy")

        manager2 = AnnotationManager()
        manager2.annotate(track_id=1, timepoint=1, class_label="apoptotic")

        count = manager1.merge(manager2, overwrite=False)
        assert count == 0  # Not overwritten
        assert manager1.get_class_label(1, 1) == "healthy"

    def test_merge_with_overwrite(self):
        """Test merge with overwriting."""
        manager1 = AnnotationManager()
        manager1.annotate(track_id=1, timepoint=1, class_label="healthy")

        manager2 = AnnotationManager()
        manager2.annotate(track_id=1, timepoint=1, class_label="apoptotic")

        count = manager1.merge(manager2, overwrite=True)
        assert count == 1
        assert manager1.get_class_label(1, 1) == "apoptotic"

    def test_clear(self):
        """Test clearing annotations."""
        manager = AnnotationManager()
        manager.annotate(track_id=1, timepoint=1, class_label="healthy")
        assert len(manager) == 1

        manager.clear()
        assert len(manager) == 0
        # Class names should be preserved
        assert "healthy" in manager.class_names


def _legacy_rows_imported(df, **kwargs):
    """from_dataframe as it was (iterrows), for the comparison below."""
    from ._legacy_classification import legacy_from_dataframe

    manager = CellAnnotationManager(class_names=["unlabeled"])
    count = legacy_from_dataframe(manager, df.copy(), **kwargs)
    return count, manager


@pytest.mark.unit
@pytest.mark.parametrize("case", range(5))
def test_from_dataframe_imports_what_the_iterrows_version_imported(monkeypatch, case):
    rng = np.random.default_rng(case)
    n = 200
    frame = pd.DataFrame(
        {
            "object_id": rng.integers(1, 50, n).astype(float),
            "timepoint": rng.integers(0, 5, n),
            "class_label": rng.choice(["A", " B ", "uncertain", "", None, "Uncertain"], n),
        }
    )
    frame.loc[rng.random(n) < 0.05, "object_id"] = np.nan
    if case >= 1:
        frame["scene_id"] = rng.choice(["S0", "S1", None], n)
        frame["label_id"] = np.where(rng.random(n) < 0.5, rng.integers(1, 9, n), np.nan)
    if case >= 2:
        frame["dataset_id"] = rng.choice(["p1", "p2", None], n)
    if case == 3:
        # All numeric: iterrows hands out floats, so class 2 is the label "2.0".
        frame = frame.drop(columns=["scene_id", "dataset_id"])
        frame["class_label"] = rng.integers(1, 4, n)
    if case == 4:
        frame = frame.rename(columns={"class_label": "predicted_class"})
    expected_count, expected = _legacy_rows_imported(frame)

    monkeypatch.setattr(pd.DataFrame, "iterrows", lambda self: pytest.fail("from_dataframe used iterrows"))
    manager = CellAnnotationManager(class_names=["unlabeled"])
    count = manager.from_dataframe(frame.copy())

    assert count == expected_count
    assert manager.class_names == expected.class_names
    columns = ["object_id", "timepoint", "class_label", "class_id", "label_id", "scene_id", "dataset_id", "source"]
    pd.testing.assert_frame_equal(manager.to_dataframe()[columns], expected.to_dataframe()[columns])
