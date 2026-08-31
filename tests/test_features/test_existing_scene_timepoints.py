"""N11 — skip-if-exists must not walk the features CSV row by row.

The CSV holds one row per object, so a real run means millions of rows for a few
hundred distinct ``(scene_id, timepoint)`` pairs. ``DataFrame.iterrows()``
constructs a Series per row; deduplicating first is ~300x faster and must give
exactly the same set.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bfs2.features.batch_processor import read_existing_scene_timepoints

pytestmark = pytest.mark.unit


def _write_csv(tmp_path, frame, name="features.csv"):
    path = tmp_path / name
    frame.to_csv(path, index=False)
    return path


def test_returns_distinct_pairs_from_many_object_rows(tmp_path):
    """Test that repeated object rows collapse to one pair per (scene, timepoint)."""
    frame = pd.DataFrame(
        {
            "scene_id": ["S0"] * 6 + ["S1"] * 4,
            "timepoint": [0, 0, 0, 1, 1, 1, 0, 0, 2, 2],
            "object_id": range(10),
            "volume": np.arange(10, dtype=float),
        }
    )

    assert read_existing_scene_timepoints(_write_csv(tmp_path, frame)) == {
        ("S0", 0),
        ("S0", 1),
        ("S1", 0),
        ("S1", 2),
    }


def test_matches_the_row_by_row_result_exactly(tmp_path):
    """Test set equality with the original iterrows formulation."""
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(
        {
            "scene_id": rng.choice(["A_S0", "A_S1", "B_S0"], size=2000),
            "timepoint": rng.integers(0, 25, size=2000),
            "object_id": np.arange(2000),
        }
    )
    path = _write_csv(tmp_path, frame)

    reference = {(str(r["scene_id"]), int(r["timepoint"])) for _, r in pd.read_csv(path).iterrows()}

    assert read_existing_scene_timepoints(path) == reference


def test_timepoints_are_ints_not_strings(tmp_path):
    """Test the pair type, which the caller's membership test depends on."""
    frame = pd.DataFrame({"scene_id": ["S0"], "timepoint": [7], "object_id": [1]})

    pairs = read_existing_scene_timepoints(_write_csv(tmp_path, frame))

    assert pairs == {("S0", 7)}
    ((scene, tp),) = pairs
    assert isinstance(scene, str) and isinstance(tp, int)


def test_numeric_scene_ids_are_stringified(tmp_path):
    """Test that a purely numeric scene column still yields str keys."""
    frame = pd.DataFrame({"scene_id": [0, 0, 1], "timepoint": [0, 1, 0], "object_id": [1, 2, 3]})

    assert read_existing_scene_timepoints(_write_csv(tmp_path, frame)) == {("0", 0), ("0", 1), ("1", 0)}


def test_zero_padded_and_bare_scene_labels_stay_distinct(tmp_path):
    """Test that scene ``001`` and scene ``1`` are not the same skip key.

    Left to infer the dtype, ``pd.read_csv`` parses both labels as the number 1,
    so the two scenes shared one skip set: a timepoint measured in ``1`` was
    skipped in ``001`` and never measured at all.
    """
    frame = pd.DataFrame(
        {
            "scene_id": ["001", "001", "1"],
            "timepoint": [0, 1, 2],
            "object_id": [1, 2, 3],
        }
    )

    assert read_existing_scene_timepoints(_write_csv(tmp_path, frame)) == {("001", 0), ("001", 1), ("1", 2)}


def test_a_zero_padded_scene_key_matches_its_folder_name(tmp_path):
    """Test the key the caller actually compares against.

    The pipeline filters with ``{tp for (s, tp) in pairs if s == scene_key}`` where
    ``scene_key`` is the scene *directory* name, so a key of ``"1"`` for a folder
    named ``001`` skips nothing and the whole scene is re-measured.
    """
    frame = pd.DataFrame({"scene_id": ["001"] * 3, "timepoint": [0, 1, 2], "object_id": [1, 2, 3]})

    pairs = read_existing_scene_timepoints(_write_csv(tmp_path, frame))

    assert {tp for (s, tp) in pairs if s == "001"} == {0, 1, 2}


def test_rows_with_missing_keys_are_dropped_not_fatal(tmp_path):
    """Test that a NaN timepoint costs one row, not the whole skip set.

    ``astype(int)`` over a column containing NaN raises, and the caller's
    catch-all would have thrown away every pair — silently reprocessing an
    entire finished run.
    """
    frame = pd.DataFrame(
        {
            "scene_id": ["S0", "S0", None, "S1"],
            "timepoint": [0, None, 3, 2],
            "object_id": [1, 2, 3, 4],
        }
    )

    assert read_existing_scene_timepoints(_write_csv(tmp_path, frame)) == {("S0", 0), ("S1", 2)}


def test_empty_csv_returns_empty_set(tmp_path):
    """Test that a header-only CSV yields no pairs."""
    frame = pd.DataFrame({"scene_id": [], "timepoint": [], "object_id": []})

    assert read_existing_scene_timepoints(_write_csv(tmp_path, frame)) == set()


def test_missing_columns_are_reported_and_return_empty(tmp_path, capsys):
    """Test that a CSV without the key columns degrades to 'reprocess all'."""
    frame = pd.DataFrame({"object_id": [1, 2], "volume": [1.0, 2.0]})

    assert read_existing_scene_timepoints(_write_csv(tmp_path, frame)) == set()
    assert "Could not read existing features CSV" in capsys.readouterr().err


def test_missing_file_returns_empty(tmp_path, capsys):
    """Test that a nonexistent path is a warning, not an exception."""
    assert read_existing_scene_timepoints(tmp_path / "nope.csv") == set()
    assert "Could not read existing features CSV" in capsys.readouterr().err


def test_the_warning_names_the_file_the_consequence_and_the_remedy(tmp_path, capsys):
    """Test that the degraded-skip warning is actionable.

    A bare "could not read" line leaves the user unable to tell *which* table
    failed, that the whole run is about to be re-measured, or how to stop it.
    """
    path = _write_csv(tmp_path, pd.DataFrame({"object_id": [1], "volume": [1.0]}))

    read_existing_scene_timepoints(path)

    err = capsys.readouterr().err
    assert str(path) in err
    assert "re-measured" in err
    assert "feat_skip_if_exists" in err


def test_a_non_integral_timepoint_does_not_skip_the_truncated_one(tmp_path):
    """Test that a corrupt ``1.5`` never becomes the skip key ``T1``.

    ``astype(int)`` truncates toward zero, so a single malformed row claimed T1
    was already measured and the run skipped a timepoint it had never written.
    """
    frame = pd.DataFrame(
        {
            "scene_id": ["S0", "S0"],
            "timepoint": [0, 1.5],
            "object_id": [1, 2],
        }
    )

    assert read_existing_scene_timepoints(_write_csv(tmp_path, frame)) == {("S0", 0)}


def test_a_non_numeric_timepoint_costs_its_row_not_the_whole_set(tmp_path):
    """Test that unparseable text drops one row instead of every pair.

    ``astype(int)`` raises on ``"bad"``, and the catch-all then returned an empty
    set — re-measuring a finished run because of one corrupt row.
    """
    frame = pd.DataFrame(
        {
            "scene_id": ["S0", "S0", "S1"],
            "timepoint": ["0", "bad", "2"],
            "object_id": [1, 2, 3],
        }
    )

    assert read_existing_scene_timepoints(_write_csv(tmp_path, frame)) == {("S0", 0), ("S1", 2)}


def test_float_spellings_of_whole_timepoints_are_still_kept(tmp_path):
    """Test that ``2.0`` is a whole number, not a rejected non-integral value."""
    frame = pd.DataFrame({"scene_id": ["S0"] * 2, "timepoint": [1.0, 2.0], "object_id": [1, 2]})

    assert read_existing_scene_timepoints(_write_csv(tmp_path, frame)) == {("S0", 1), ("S0", 2)}
