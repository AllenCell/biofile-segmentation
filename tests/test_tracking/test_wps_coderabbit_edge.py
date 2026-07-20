"""CodeRabbit edge-case regression tests for the WPS-H7 track filter and the
classify_type -> cls_model_type CSV migration.

- 2D edge gate: with a 2D frame shape (z_max==1) ``remove_edge`` must NOT drop
  interior tracks. The old z-border test ``z >= (z_max - 1) - margin`` was always
  true for 2D (z==0, z_max==1), wrongly flagging every track as on-edge.
- Migration last-wins: a CSV with duplicate ``classify_type`` rows must migrate
  the LAST value into ``cls_model_type`` (matching the CSV loader's last-wins
  duplicate resolution), not the first.
"""

from __future__ import annotations

import pandas as pd
import pytest

from bfs2.config.params_io import load_params_csv, migrate_params_csv
from bfs2.tracking.nucleus_tracker import Nucleus
from bfs2.tracking.track_postprocessing import filter_tracks_by_rules


def _make_nucleus(timepoint, centroid):
    return Nucleus(1, None, timepoint, centroid, 1000)


_DISABLED = {
    "min_track_length": 1,
    "max_track_length": 0,
    "min_displacement": 0.0,
    "max_displacement": 0.0,
    "must_start_before": 0,
    "must_end_after": 0,
    "max_gap_fraction": 1.0,
    "remove_edge": False,
    "remove_incomplete": False,
    "remove_division_artifacts": False,
    "n_timepoints": 0,
}


@pytest.mark.unit
@pytest.mark.parametrize("shape", [(1, 100, 100), (100, 100)])
def test_remove_edge_keeps_interior_track_on_2d_shape(shape):
    """remove_edge=True on a 2D frame must keep an interior (y, x) track.

    In 2D the centroid z is 0 and z_max is 1; the z-border check must be
    skipped, otherwise every centroid is wrongly flagged as on-edge.
    """
    # Interior centroid: z=0 (2D), y/x well away from the 0/99 borders.
    interior = {1: [_make_nucleus(0, (0.0, 50.0, 50.0)), _make_nucleus(1, (0.0, 51.0, 51.0))]}
    kept, counts = filter_tracks_by_rules(
        interior,
        image_shape=shape,
        **{**_DISABLED, "remove_edge": True},
    )
    assert 1 in kept, "interior 2D track was wrongly dropped by the z-edge check"
    assert counts["edge"] == 0


@pytest.mark.unit
@pytest.mark.parametrize("shape", [(1, 100, 100), (100, 100)])
def test_remove_edge_still_drops_yx_border_track_on_2d_shape(shape):
    """The y/x border check must still fire on 2D shapes (only z is skipped)."""
    on_border = {1: [_make_nucleus(0, (0.0, 0.0, 50.0))]}  # y on top border
    kept, counts = filter_tracks_by_rules(
        on_border,
        image_shape=shape,
        **{**_DISABLED, "remove_edge": True},
    )
    assert 1 not in kept
    assert counts["edge"] == 1


@pytest.mark.unit
def test_migrate_classify_type_duplicate_migrates_last_value(tmp_path):
    """A duplicate legacy classify_type migrates the LAST value (last-wins)."""
    csv_path = tmp_path / "processing_parameters.csv"
    pd.DataFrame(
        [
            {
                "Parameter": "classify_type",
                "Value": "random_forest",
                "Stage": "classification",
                "Description": "legacy first",
            },
            {
                "Parameter": "classify_type",
                "Value": "xgboost",
                "Stage": "classification",
                "Description": "legacy last",
            },
        ]
    ).to_csv(csv_path, index=False)

    migrate_params_csv(csv_path)
    params = load_params_csv(csv_path)

    assert params.get("cls_model_type") == "xgboost"
    assert "classify_type" not in params


@pytest.mark.unit
def test_migrate_classify_type_does_not_clobber_explicit_cls_model(tmp_path):
    """An explicit cls_model_type survives migration; the LAST legacy duplicate
    is read but never overwrites a deliberate non-default choice."""
    csv_path = tmp_path / "processing_parameters.csv"
    pd.DataFrame(
        [
            {
                "Parameter": "classify_type",
                "Value": "random_forest",
                "Stage": "classification",
                "Description": "legacy first",
            },
            {
                "Parameter": "classify_type",
                "Value": "xgboost",
                "Stage": "classification",
                "Description": "legacy last",
            },
            {
                "Parameter": "cls_model_type",
                "Value": "logistic_regression",
                "Stage": "classification",
                "Description": "explicit",
            },
        ]
    ).to_csv(csv_path, index=False)

    migrate_params_csv(csv_path)
    params = load_params_csv(csv_path)

    assert params.get("cls_model_type") == "logistic_regression"
