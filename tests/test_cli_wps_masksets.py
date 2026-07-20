"""Tests for CLI feat_mask_sets JSON-blob mask-dir rehydration (WPS-H11).

The GUI registers indexed feat_mask_dir_{i} rows that are unregistered and get
pruned on a fresh-defaults reload, but the aggregate feat_mask_sets JSON blob
survives. Headless feature extraction must rehydrate the mask dirs from that blob
when no indexed feat_mask_dir_{i} resolves.
"""

import json
from unittest.mock import MagicMock, patch

import pytest


@pytest.mark.unit
@patch("bfs2.cli.run_features")
def test_features_resolves_masks_dir_from_feat_mask_sets_blob(mock_run_features, tmp_path):
    """masks_dir resolves from the feat_mask_sets JSON blob when no indexed dir is present."""
    from bfs2.cli import BFS2CLI

    project_root = tmp_path / "project"
    # The mask dir the blob points at must exist relative to output_dir.
    mask_subdir = project_root / "segmented" / "Nuclei_S0"
    mask_subdir.mkdir(parents=True)
    # The raw input source dir referenced by feat_input_source.
    (project_root / "preprocessed" / "LabelFree_Crop").mkdir(parents=True)

    captured = {}

    def _capture(request, *args, **kwargs):
        captured["masks_dir"] = request.masks_dir
        result = MagicMock()
        result.success = True
        result.features_path = project_root / "features" / "out.parquet"
        return result

    mock_run_features.side_effect = _capture

    params = {
        "feat_input_source": "preprocessed/LabelFree_Crop",
        # No indexed feat_mask_dir_{i} keys -> must fall back to the blob.
        "feat_mask_sets": json.dumps([{"dir": "segmented/Nuclei_S0", "label": "Nuclei"}]),
        "feature_output_format": "parquet",
    }

    cli = BFS2CLI()
    cli._run_batch_pipeline(
        input_path=str(tmp_path / "dummy_input.nd2"),
        output_dir=str(project_root),
        stages=["features"],
        params=params,
        gpu=False,
        verbose=False,
    )

    mock_run_features.assert_called_once()
    assert captured["masks_dir"] == mask_subdir


@pytest.mark.unit
@patch("bfs2.cli.run_features")
def test_features_blob_ignored_when_indexed_mask_dir_resolves(mock_run_features, tmp_path):
    """An indexed feat_mask_dir_{i} that exists takes precedence over the blob."""
    from bfs2.cli import BFS2CLI

    project_root = tmp_path / "project"
    indexed_dir = project_root / "segmented" / "Indexed_S0"
    indexed_dir.mkdir(parents=True)
    blob_dir = project_root / "segmented" / "Blob_S0"
    blob_dir.mkdir(parents=True)
    (project_root / "preprocessed" / "LabelFree_Crop").mkdir(parents=True)

    captured = {}

    def _capture(request, *args, **kwargs):
        captured["masks_dir"] = request.masks_dir
        result = MagicMock()
        result.success = True
        result.features_path = project_root / "features" / "out.parquet"
        return result

    mock_run_features.side_effect = _capture

    params = {
        "feat_input_source": "preprocessed/LabelFree_Crop",
        "feat_masks_count": "1",
        "feat_mask_dir_0": "segmented/Indexed_S0",
        "feat_mask_sets": json.dumps([{"dir": "segmented/Blob_S0", "label": "Blob"}]),
        "feature_output_format": "parquet",
    }

    cli = BFS2CLI()
    cli._run_batch_pipeline(
        input_path=str(tmp_path / "dummy_input.nd2"),
        output_dir=str(project_root),
        stages=["features"],
        params=params,
        gpu=False,
        verbose=False,
    )

    mock_run_features.assert_called_once()
    assert captured["masks_dir"] == indexed_dir
