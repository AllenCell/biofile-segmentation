"""N11 follow-up — ``feat_skip_if_exists`` must not delete the rows it skipped.

The skip filter removes already-measured ``(scene_id, timepoint)`` pairs from the
task list, so the final assembly holds only the pairs measured this run. That
frame was then written straight over ``features.csv``, so a rerun that added one
timepoint left a CSV containing *only* that timepoint — every previously measured
row was silently deleted.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import tifffile

from bfs2.api import run_features
from bfs2.features.batch_processor import merge_retained_feature_rows
from bfs2.types.requests import FeatureRequest
from bfs2.types.results import FeatureResult

# No module-level marker: every helper-level test below is @pytest.mark.unit, but
# test_skip_if_exists_rerun_keeps_the_timepoints_it_skipped drives the real
# run_features pipeline and is @pytest.mark.integration -- a module marker would
# have made `pytest -m unit` run it.


def _frame(pairs, value=1.0):
    """One row per ``(scene_id, timepoint, object_id)`` triple."""
    return pd.DataFrame(
        {
            "scene_id": [s for s, _t, _o in pairs],
            "timepoint": [t for _s, t, _o in pairs],
            "object_id": [o for _s, _t, o in pairs],
            "gpu_volume_um3": [value] * len(pairs),
        }
    )


def _triples(frame):
    return sorted(
        (str(s), int(t), int(o))
        for s, t, o in zip(frame["scene_id"], frame["timepoint"], frame["object_id"], strict=True)
    )


# --------------------------------------------------------------------------
# merge_retained_feature_rows
# --------------------------------------------------------------------------


@pytest.mark.unit
def test_previously_measured_rows_survive_a_partial_rerun(tmp_path):
    """Test that rows for skipped timepoints are carried into the new table."""
    existing = tmp_path / "features.csv"
    _frame([("S0", 0, 1), ("S0", 0, 2), ("S0", 1, 1)]).to_csv(existing, index=False)

    merged = merge_retained_feature_rows(existing, _frame([("S0", 2, 1), ("S0", 2, 2)]))

    assert _triples(merged) == [("S0", 0, 1), ("S0", 0, 2), ("S0", 1, 1), ("S0", 2, 1), ("S0", 2, 2)]


@pytest.mark.unit
def test_a_remeasured_row_replaces_the_old_one_instead_of_doubling_it(tmp_path):
    """Test that new rows win on the (scene, timepoint, object) key."""
    existing = tmp_path / "features.csv"
    _frame([("S0", 0, 1), ("S0", 1, 1)], value=10.0).to_csv(existing, index=False)

    merged = merge_retained_feature_rows(existing, _frame([("S0", 1, 1)], value=99.0))

    assert _triples(merged) == [("S0", 0, 1), ("S0", 1, 1)]
    assert merged.loc[merged["timepoint"] == 1, "gpu_volume_um3"].tolist() == [99.0]
    assert merged.loc[merged["timepoint"] == 0, "gpu_volume_um3"].tolist() == [10.0]


@pytest.mark.unit
def test_rows_of_other_scenes_are_kept_untouched(tmp_path):
    """Test that a rerun of one scene does not drop the other scenes' rows."""
    existing = tmp_path / "features.csv"
    _frame([("S0", 0, 1), ("S1", 0, 1), ("S2", 0, 1)]).to_csv(existing, index=False)

    merged = merge_retained_feature_rows(existing, _frame([("S1", 1, 1)]))

    assert _triples(merged) == [("S0", 0, 1), ("S1", 0, 1), ("S1", 1, 1), ("S2", 0, 1)]


@pytest.mark.unit
def test_int_and_float_spellings_of_the_same_key_collapse(tmp_path):
    """Test that a float timepoint read back from CSV still matches an int one.

    A NaN anywhere in a column promotes it to float on read, so the retained rows
    can carry ``1.0`` where the fresh rows carry ``1``. Comparing them as strings
    would keep both and duplicate the object.
    """
    existing = tmp_path / "features.csv"
    old = _frame([("S0", 0, 1), ("S0", 1, 1)], value=10.0)
    old["timepoint"] = old["timepoint"].astype(float)
    old["object_id"] = old["object_id"].astype(float)
    old.to_csv(existing, index=False)

    merged = merge_retained_feature_rows(existing, _frame([("S0", 1, 1)], value=99.0))

    assert _triples(merged) == [("S0", 0, 1), ("S0", 1, 1)]
    assert merged["gpu_volume_um3"].tolist() == [10.0, 99.0]


@pytest.mark.unit
def test_purely_numeric_scene_ids_still_match(tmp_path):
    """Test the key comparison for a scene column pandas parses as numbers."""
    existing = tmp_path / "features.csv"
    _frame([(0, 0, 1), (1, 0, 1)], value=10.0).to_csv(existing, index=False)

    merged = merge_retained_feature_rows(existing, _frame([(1, 0, 1)], value=99.0))

    assert _triples(merged) == [("0", 0, 1), ("1", 0, 1)]
    assert sorted(merged["gpu_volume_um3"].tolist()) == [10.0, 99.0]


@pytest.mark.unit
def test_new_columns_are_added_without_dropping_old_rows(tmp_path):
    """Test that a rerun measuring extra features leaves old rows present (NaN-filled)."""
    existing = tmp_path / "features.csv"
    _frame([("S0", 0, 1)]).to_csv(existing, index=False)
    new = _frame([("S0", 1, 1)])
    new["cp_area"] = [42.0]

    merged = merge_retained_feature_rows(existing, new)

    assert _triples(merged) == [("S0", 0, 1), ("S0", 1, 1)]
    assert merged.loc[merged["timepoint"] == 0, "cp_area"].isna().all()
    assert merged.loc[merged["timepoint"] == 1, "cp_area"].tolist() == [42.0]


@pytest.mark.unit
def test_missing_file_returns_the_new_rows_unchanged(tmp_path):
    """Test that no prior table means nothing to preserve."""
    new = _frame([("S0", 0, 1)])

    assert merge_retained_feature_rows(tmp_path / "nope.csv", new) is new


@pytest.mark.unit
def test_empty_existing_table_returns_the_new_rows_unchanged(tmp_path):
    """Test that a header-only prior table adds no rows."""
    existing = tmp_path / "features.csv"
    _frame([]).to_csv(existing, index=False)
    new = _frame([("S0", 0, 1)])

    assert merge_retained_feature_rows(existing, new) is new


@pytest.mark.unit
def test_unreadable_existing_table_degrades_to_the_new_rows(tmp_path, capsys):
    """Test that an unreadable prior table warns and still writes this run's work.

    Losing the older rows is bad; writing nothing at all is worse.
    """
    existing = tmp_path / "features.csv"
    existing.mkdir()  # exists, but pd.read_csv cannot open it
    new = _frame([("S0", 0, 1)])

    assert merge_retained_feature_rows(existing, new) is new
    assert "preserve skipped rows" in capsys.readouterr().err


@pytest.mark.unit
def test_a_prior_table_without_key_columns_is_concatenated_not_dropped(tmp_path):
    """Test that rows survive even when the de-duplication key is unavailable.

    De-duplicating on a *partial* key would be worse than not de-duplicating:
    ``object_id`` alone is shared by every scene and every timepoint, so it would
    silently delete real rows.
    """
    existing = tmp_path / "features.csv"
    pd.DataFrame({"object_id": [1, 2], "gpu_volume_um3": [1.0, 2.0]}).to_csv(existing, index=False)

    merged = merge_retained_feature_rows(existing, _frame([("S0", 0, 1)]))

    assert len(merged) == 3


@pytest.mark.unit
def test_scene_id_present_on_only_one_side_disables_de_duplication(tmp_path):
    """Test that mismatched layouts concatenate rather than collapse across scenes.

    A flat (scene-less) table and a per-scene one cannot be aligned on
    ``(timepoint, object_id)`` without merging unrelated objects together.
    """
    existing = tmp_path / "features.csv"
    _frame([("S0", 0, 1), ("S1", 0, 1)]).to_csv(existing, index=False)
    new = pd.DataFrame({"timepoint": [0], "object_id": [1], "gpu_volume_um3": [99.0]})

    merged = merge_retained_feature_rows(existing, new)

    assert len(merged) == 3


@pytest.mark.unit
def test_the_same_object_in_two_scenes_is_not_collapsed(tmp_path):
    """Test that the key includes scene_id, so object 1 of S0 and S1 both survive."""
    existing = tmp_path / "features.csv"
    _frame([("S0", 0, 1), ("S1", 0, 1)], value=10.0).to_csv(existing, index=False)

    merged = merge_retained_feature_rows(existing, _frame([("S2", 0, 1)], value=99.0))

    assert _triples(merged) == [("S0", 0, 1), ("S1", 0, 1), ("S2", 0, 1)]


@pytest.mark.unit
def test_zero_padded_and_bare_scene_labels_are_not_merged(tmp_path):
    """Test that scene ``001`` and scene ``1`` keep their own rows.

    ``pd.read_csv`` parses both labels as the number 1, and the key was then
    normalized numerically a second time — so the de-duplication collapsed rows
    belonging to *different* scenes and threw one of them away.
    """
    existing = tmp_path / "features.csv"
    _frame([("001", 0, 1), ("1", 0, 1)], value=10.0).to_csv(existing, index=False)

    merged = merge_retained_feature_rows(existing, _frame([("001", 1, 1)], value=99.0))

    assert _triples(merged) == [("001", 0, 1), ("001", 1, 1), ("1", 0, 1)]
    assert sorted(merged["gpu_volume_um3"].tolist()) == [10.0, 10.0, 99.0]


@pytest.mark.unit
def test_a_zero_padded_scene_is_still_de_duplicated_against_itself(tmp_path):
    """Test that comparing scene_id as text does not stop a real re-measure winning."""
    existing = tmp_path / "features.csv"
    _frame([("001", 0, 1)], value=10.0).to_csv(existing, index=False)

    merged = merge_retained_feature_rows(existing, _frame([("001", 0, 1)], value=99.0))

    assert _triples(merged) == [("001", 0, 1)]
    assert merged["gpu_volume_um3"].tolist() == [99.0]


# --------------------------------------------------------------------------
# End to end: the pipeline path that actually lost the rows
# --------------------------------------------------------------------------


def _write_scene(root, scene, timepoints):
    masks = root / "segmented" / "Raw_Denoised_3d_flows" / scene
    raw = root / "preprocessed" / "Raw_Denoised" / scene
    masks.mkdir(parents=True, exist_ok=True)
    raw.mkdir(parents=True, exist_ok=True)
    for tp in timepoints:
        vol = np.zeros((4, 12, 12), dtype=np.uint16)
        vol[1:3, 2:5, 2:5] = 1
        vol[1:3, 7:10, 7:10] = 2
        tifffile.imwrite(str(masks / f"{scene}_C0_T{tp:04d}_cp_masks.tif"), vol, photometric="minisblack")
        tifffile.imwrite(
            str(raw / f"{scene}_C0_T{tp:04d}.tif"),
            np.full((4, 12, 12), 100, dtype=np.uint16),
            photometric="minisblack",
        )


def _run_features(root):
    """Run the stage the way production does: a typed request through the API."""
    request = FeatureRequest(
        masks_dir=root / "segmented" / "Raw_Denoised_3d_flows",
        raw_dir=root / "preprocessed" / "Raw_Denoised",
        output_dir=root,
        channels=["0"],
        use_gpu=False,
        voxel_xy_um=1.0,
        voxel_z_um=1.0,
        # CP is auto-enabled by any shape/percentile request; keep it off so the
        # test measures the assembly path, not cp_measure.
        shape_basic="",
        shape_advanced="",
        percentiles="",
        skip_existing=True,
        # Keep the CSV the assembly path wrote; parquet conversion would unlink it.
        output_format="csv",
    )

    result = run_features(request)

    assert isinstance(result, FeatureResult)
    assert result.success, result.error_message
    return result


@pytest.mark.integration
def test_skip_if_exists_rerun_keeps_the_timepoints_it_skipped(tmp_path):
    """Test the real regression: adding T2 must not delete T0 and T1 from the CSV."""
    root = tmp_path / "project"
    _write_scene(root, "plate_S0", [0, 1])

    first = _run_features(root)
    assert _triples(pd.read_csv(first.features_path)) == [
        ("plate_S0", 0, 1),
        ("plate_S0", 0, 2),
        ("plate_S0", 1, 1),
        ("plate_S0", 1, 2),
    ]

    _write_scene(root, "plate_S0", [2])
    second = _run_features(root)

    assert _triples(pd.read_csv(second.features_path)) == [
        ("plate_S0", 0, 1),
        ("plate_S0", 0, 2),
        ("plate_S0", 1, 1),
        ("plate_S0", 1, 2),
        ("plate_S0", 2, 1),
        ("plate_S0", 2, 2),
    ]
