"""Stages 1-4 composed: pool two projects and measure whether it was sound.

Stage 1 is the one with teeth here. Without dataset_id in the key, two plates
holding the same (scene_id, object_id, timepoint) collapse into one annotation
and one plate's cells quietly acquire the other's labels — data corruption
that fails silently, which is why the plan puts provenance first.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

# sklearn is in requirements-ci today, but the guard is one line and the
# alternative is a collection ERROR rather than a skip if that changes.
pytest.importorskip("sklearn")

from sklearn.tree import DecisionTreeClassifier  # noqa: E402

from bfs2.classification.annotations import AnnotationManager, AnnotationTemplate
from bfs2.classification.batch_normalization import normalize_per_batch
from bfs2.classification.cross_validation import batch_effect_report
from bfs2.classification.training_manifest import assemble_training_table


@pytest.mark.unit
def test_two_plates_sharing_a_scene_id_do_not_collapse():
    """Stage 1. The same key in two projects must stay two annotations."""
    manager = AnnotationManager(AnnotationTemplate())

    manager.add_annotation(object_id=5, timepoint=1, label="interphase", scene_id="S0", dataset_id="plateA")
    manager.add_annotation(object_id=5, timepoint=1, label="anaphase", scene_id="S0", dataset_id="plateB")

    rows = manager.get_all_annotations()
    assert len(rows) == 2
    assert {r["label"] for r in rows} == {"interphase", "anaphase"}
    assert {r["dataset_id"] for r in rows} == {"plateA", "plateB"}


@pytest.mark.unit
def test_without_provenance_they_still_collapse_as_before():
    """Back-compat: a single-project file behaves exactly as it always did."""
    manager = AnnotationManager(AnnotationTemplate())

    manager.add_annotation(object_id=5, timepoint=1, label="interphase", scene_id="S0")
    manager.add_annotation(object_id=5, timepoint=1, label="anaphase", scene_id="S0")

    assert len(manager.get_all_annotations()) == 1, "same key, same project — still an update"


@pytest.mark.unit
def test_the_feature_join_respects_dataset_id():
    """Stage 1. A pooled feature table must not take another plate's labels."""
    manager = AnnotationManager(AnnotationTemplate())
    manager.add_annotation(object_id=5, timepoint=1, label="interphase", scene_id="S0", dataset_id="plateA")
    manager.add_annotation(object_id=5, timepoint=1, label="anaphase", scene_id="S0", dataset_id="plateB")

    features = pd.DataFrame(
        {
            "object_id": [5, 5],
            "timepoint": [1, 1],
            "scene_id": ["S0", "S0"],
            "dataset_id": ["plateA", "plateB"],
            "volume": [10.0, 20.0],
        }
    )

    merged = manager.merge_with_features(features)

    by_plate = dict(zip(merged["dataset_id"], merged["annotation"], strict=False))
    assert by_plate == {"plateA": "interphase", "plateB": "anaphase"}


@pytest.mark.unit
def test_stages_two_through_four_compose():
    """Assemble -> normalise -> measure, on plates with a deliberate offset."""
    rng = np.random.default_rng(11)

    def plate(offset):
        rows = []
        for label in (0, 1):
            rows.append(
                pd.DataFrame(
                    {
                        "object_id": range(30),
                        "volume": rng.normal(10 + 5 * label + offset, 0.5, 30),
                        "y": label,
                    }
                )
            )
        return pd.concat(rows, ignore_index=True)

    frames = {"plateA": plate(0.0), "plateB": plate(40.0), "plateC": plate(80.0)}

    # Stage 2
    pooled, report = assemble_training_table(frames, id_columns={"object_id", "y"})
    assert report["n_rows"] == 180
    assert set(pooled["dataset_id"]) == {"plateA", "plateB", "plateC"}

    # Stage 4 first — the plan runs the measurement BEFORE building Stage 3.
    before = batch_effect_report(
        pooled[["volume"]].to_numpy(),
        pooled["y"].to_numpy(),
        pooled["dataset_id"],
        lambda: DecisionTreeClassifier(random_state=0),
    )
    assert before["accuracy_gap"] > 0.1, "the offset should show up as a real gap"

    # Stage 3, now justified by that number.
    normalized, _, _ = normalize_per_batch(pooled, ["volume"])
    after = batch_effect_report(
        normalized[["volume"]].to_numpy(),
        normalized["y"].to_numpy(),
        normalized["dataset_id"],
        lambda: DecisionTreeClassifier(random_state=0),
    )

    assert after["accuracy_gap"] < before["accuracy_gap"], (
        "per-batch normalisation should close the gap it was built to close"
    )
    assert after["leave_one_plate_out"]["mean_accuracy"] > 0.9


@pytest.mark.unit
def test_a_pooled_set_survives_a_json_round_trip(tmp_path):
    """Saving and reloading must not collapse two plates into one.

    load() rebuilt the key without dataset_id, so a saved pooled set came
    back with one annotation where there were two — the exact corruption the
    column exists to prevent, reintroduced at the persistence layer.
    """
    from bfs2.classification.annotation_manager import CellAnnotationManager

    manager = CellAnnotationManager()
    manager.annotate(object_id=5, timepoint=1, class_label="interphase", scene_id="S0", dataset_id="plateA")
    manager.annotate(object_id=5, timepoint=1, class_label="anaphase", scene_id="S0", dataset_id="plateB")
    path = tmp_path / "pooled.json"
    manager.save(path)

    reloaded = CellAnnotationManager.load(path)

    assert len(reloaded.annotations) == 2
    assert {a.dataset_id for a in reloaded.annotations.values()} == {"plateA", "plateB"}
    assert {a.class_label for a in reloaded.annotations.values()} == {"interphase", "anaphase"}


@pytest.mark.unit
def test_csv_import_keeps_dataset_provenance():
    import pandas as pd

    from bfs2.classification.annotation_csv import apply_rows_to_manager
    from bfs2.classification.annotations import AnnotationManager, AnnotationTemplate

    manager = AnnotationManager(AnnotationTemplate())
    rows = pd.DataFrame(
        {
            "object_id": [5, 5],
            "timepoint": [1, 1],
            "scene_id": ["S0", "S0"],
            "dataset_id": ["plateA", "plateB"],
            "class_label": ["interphase", "anaphase"],
        }
    )

    result = apply_rows_to_manager(manager, rows)

    assert result["applied"] == 2, "without dataset_id the second row would overwrite the first"
    assert {a["dataset_id"] for a in manager.get_all_annotations()} == {"plateA", "plateB"}
