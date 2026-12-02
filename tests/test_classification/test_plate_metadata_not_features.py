"""Plate metadata columns (bfs2.io.plate_metadata) must never be classifier features.

A plate run puts Metadata_Plate/Well/Site and the perturbation annotation on every
object row. A text column that mostly parses as numbers counts as a feature, so a
barcode, a site number or a dose would leak the label into training.
"""

from __future__ import annotations

import pandas as pd
import pytest

from bfs2.classification.feature_loader import FeatureLoader
from bfs2.classification.multi_project import _feature_columns

pytestmark = pytest.mark.unit


def _plate_table() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "scene_id": ["P1_A01_site1_S0"] * 3,
            "timepoint": [1, 1, 1],
            "object_id": [1, 2, 3],
            "Metadata_Plate": pd.array(["110000293081"] * 3, dtype="string"),
            "Metadata_Site": pd.array(["1", "2", "3"], dtype="string"),
            "Metadata_dose": [0.1, 1.0, 10.0],
            "gpu_area": [10.0, 20.0, 30.0],
        }
    )


def test_feature_loader_excludes_metadata_columns():
    assert FeatureLoader(_plate_table()).feature_columns == ["gpu_area"]


def test_multi_project_feature_columns_exclude_metadata():
    assert _feature_columns(_plate_table()) == ["gpu_area"]
