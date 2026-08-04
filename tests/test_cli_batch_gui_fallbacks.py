"""Headless stage runners must fall back the way the GUI does, not abort.

The GUI computes three values at runtime that have no static default, so a params CSV
tuned without visiting the corresponding page leaves the cell blank:

- `feat_input_source`  -> GUI derives it from `scan_preprocessing_directories`
- `post_manifest_name` -> GUI defaults it to the project directory name
- `anisotropy_ratio`   -> derived from `voxel_z_um / voxel_xy_um`

Headless used `require_param` for all three, which raises on a blank cell and
poison-pills that file out of every later stage.

Also covered: classify's features auto-detect probed only the legacy uppercase
`FEATURES/`, while `run_features` writes to `features/` — a no-op on Windows but a
hard failure on Linux/Beaker.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from bfs2.cli import BFS2CLI


def _seg_free_params(**overrides) -> dict[str, str]:
    params = {"feature_output_format": "parquet"}
    params.update(overrides)
    return params


@pytest.mark.unit
@patch("bfs2.cli.run_features")
def test_features_runs_with_a_blank_feat_input_source(mock_run_features, tmp_path):
    project_root = tmp_path / "project"
    masks = project_root / "segmented" / "Raw_Denoised_3d_flows"
    masks.mkdir(parents=True)
    (masks / "a_cp_masks.tif").write_bytes(b"")
    (project_root / "preprocessed" / "Raw_Denoised").mkdir(parents=True)

    captured: dict = {}

    def _capture(request, *args, **kwargs):
        captured["raw_dir"] = request.raw_dir
        result = MagicMock()
        result.success = True
        result.features_path = project_root / "features" / "out.parquet"
        return result

    mock_run_features.side_effect = _capture

    cli = BFS2CLI()
    result = cli._run_batch_pipeline(
        input_path=str(tmp_path / "in.nd2"),
        output_dir=str(project_root),
        stages=["features"],
        params=_seg_free_params(feat_input_source=""),
        gpu=False,
        verbose=False,
    )

    assert result is not False
    mock_run_features.assert_called_once()
    # Resolved from the masks variant, exactly as the GUI would.
    assert captured["raw_dir"] == project_root / "preprocessed" / "Raw_Denoised"


@pytest.mark.unit
@patch("bfs2.cli.run_classification")
def test_classify_finds_the_lowercase_features_dir(mock_run_classification, tmp_path):
    """`run_features` writes to features/; only FEATURES/ was probed before."""
    project_root = tmp_path / "project"
    features_dir = project_root / "features"
    features_dir.mkdir(parents=True)
    table = features_dir / "Raw_Denoised_features.parquet"
    table.write_bytes(b"")

    captured: dict = {}

    def _capture(request, *args, **kwargs):
        captured["features_path"] = request.features_path
        result = MagicMock()
        result.success = True
        result.predictions_path = project_root / "classification" / "predictions.csv"
        return result

    mock_run_classification.side_effect = _capture

    cli = BFS2CLI()
    result = cli._run_batch_pipeline(
        input_path=str(tmp_path / "in.nd2"),
        output_dir=str(project_root),
        stages=["classify"],
        params=_seg_free_params(cls_model_type="random_forest"),
        gpu=False,
        verbose=False,
    )

    assert result is not False, "classify must not fail when features/ holds the table"
    assert captured["features_path"] == table


@pytest.mark.unit
@patch("bfs2.cli.run_classification")
def test_classify_picks_the_newest_features_table_across_prefixes(mock_run_classification, tmp_path):
    """The newest table by mtime wins, whatever its feat_input_source prefix — name
    order would pick by variant instead of by recency."""
    import os

    project_root = tmp_path / "project"
    features_dir = project_root / "features"
    features_dir.mkdir(parents=True)
    stale = features_dir / "Raw_Denoised_features.parquet"
    newest = features_dir / "LabelFree_features.parquet"
    for table in (stale, newest):
        table.write_bytes(b"")
    # "LabelFree..." sorts before "Raw..." but is the run the user just finished.
    os.utime(stale, (1_000_000, 1_000_000))
    os.utime(newest, (2_000_000, 2_000_000))

    captured: dict = {}

    def _capture(request, *args, **kwargs):
        captured["features_path"] = request.features_path
        result = MagicMock()
        result.success = True
        result.predictions_path = project_root / "classification" / "predictions.csv"
        return result

    mock_run_classification.side_effect = _capture

    cli = BFS2CLI()
    cli._run_batch_pipeline(
        input_path=str(tmp_path / "in.nd2"),
        output_dir=str(project_root),
        stages=["classify"],
        params=_seg_free_params(cls_model_type="random_forest"),
        gpu=False,
        verbose=False,
    )

    assert captured["features_path"] == newest


@pytest.mark.unit
@patch("bfs2.cli.run_classification")
def test_classify_picks_the_newest_table_across_both_feature_dirs(mock_run_classification, tmp_path):
    """features/ and FEATURES/ are distinct dirs on a case-sensitive filesystem.
    Stopping at the first dir that has any match let a stale table win on position."""
    import os

    project_root = tmp_path / "project"
    lower = project_root / "features"
    upper = project_root / "FEATURES"
    lower.mkdir(parents=True)
    upper.mkdir(exist_ok=True)
    if lower.resolve() == upper.resolve() or (upper / "probe").parent.samefile(lower):
        pytest.skip("case-insensitive filesystem: features/ and FEATURES/ are one dir")
    stale = lower / "Raw_features.parquet"
    newest = upper / "Raw_features.parquet"
    for table in (stale, newest):
        table.write_bytes(b"")
    os.utime(stale, (1_000_000, 1_000_000))
    os.utime(newest, (2_000_000, 2_000_000))

    captured: dict = {}

    def _capture(request, *args, **kwargs):
        captured["features_path"] = request.features_path
        result = MagicMock()
        result.success = True
        result.predictions_path = project_root / "classification" / "predictions.csv"
        return result

    mock_run_classification.side_effect = _capture

    BFS2CLI()._run_batch_pipeline(
        input_path=str(tmp_path / "in.nd2"),
        output_dir=str(project_root),
        stages=["classify"],
        params=_seg_free_params(cls_model_type="random_forest"),
        gpu=False,
        verbose=False,
    )

    assert captured["features_path"] == newest


@pytest.mark.unit
@patch("bfs2.cli.run_classification")
def test_classify_fallback_picks_the_newest_across_formats(mock_run_classification, tmp_path):
    """When nothing matches the configured format, the fallback used to take the first
    non-empty extension in parquet/csv/h5 order rather than the newest file."""
    import os

    project_root = tmp_path / "project"
    features_dir = project_root / "features"
    features_dir.mkdir(parents=True)
    stale = features_dir / "Raw_features.parquet"
    newest = features_dir / "Raw_features.csv"
    for table in (stale, newest):
        table.write_bytes(b"")
    os.utime(stale, (1_000_000, 1_000_000))
    os.utime(newest, (2_000_000, 2_000_000))

    captured: dict = {}

    def _capture(request, *args, **kwargs):
        captured["features_path"] = request.features_path
        result = MagicMock()
        result.success = True
        result.predictions_path = project_root / "classification" / "predictions.csv"
        return result

    mock_run_classification.side_effect = _capture

    BFS2CLI()._run_batch_pipeline(
        input_path=str(tmp_path / "in.nd2"),
        output_dir=str(project_root),
        # hdf5 -> *.h5, which matches neither file, so the fallback runs.
        params=_seg_free_params(cls_model_type="random_forest", feature_output_format="hdf5"),
        stages=["classify"],
        gpu=False,
        verbose=False,
    )

    assert captured["features_path"] == newest


@pytest.mark.unit
@patch("bfs2.cli.run_classification")
def test_classify_uses_registered_classify_use_gpu_default(mock_run_classification, tmp_path):
    """classify_use_gpu is required headless; it must be satisfiable from the CSV."""
    from bfs2.config.params_io import ensure_default_params, load_params_csv

    project_root = tmp_path / "project"
    features_dir = project_root / "features"
    features_dir.mkdir(parents=True)
    (features_dir / "f.parquet").write_bytes(b"")

    params_csv = tmp_path / "p.csv"
    ensure_default_params(params_csv)
    params = load_params_csv(params_csv)
    assert "classify_use_gpu" in params, "the key must reach the CSV, else classify raises"

    mock_run_classification.return_value = MagicMock(success=True, predictions_path=None)

    cli = BFS2CLI()
    result = cli._run_batch_pipeline(
        input_path=str(tmp_path / "in.nd2"),
        output_dir=str(project_root),
        stages=["classify"],
        params=params,
        gpu=False,
        verbose=False,
    )

    assert result is not False
    mock_run_classification.assert_called_once()


@pytest.mark.unit
@patch("bfs2.cli.run_tracking")
def test_tracking_accepts_the_shipped_auto_gpu_device(mock_run_tracking, tmp_path):
    """track_gpu_device ships as "auto"; optional_param_int cannot parse it, so a stock
    CSV aborted the tracking stage before any work started."""
    from bfs2.config.params_io import ensure_default_params, load_params_csv

    project_root = tmp_path / "project"
    (project_root / "segmented" / "Raw_3d_flows").mkdir(parents=True)
    params_csv = tmp_path / "p.csv"
    ensure_default_params(params_csv)
    params = load_params_csv(params_csv)
    assert params["track_gpu_device"] == "auto", "fixture assumes the shipped default"
    params["voxel_xy_um"] = "0.1"
    params["voxel_z_um"] = "0.3"

    mock_run_tracking.return_value = MagicMock(success=True, num_tracks=0)

    result = BFS2CLI()._run_batch_pipeline(
        input_path="",
        output_dir=str(project_root),
        stages=["track"],
        params=params,
        gpu=False,
        verbose=False,
        masks_path_hint=project_root / "segmented" / "Raw_3d_flows",
    )

    assert result is not False
    mock_run_tracking.assert_called_once()


@pytest.mark.unit
def test_postprocess_manifest_name_defaults_to_the_project_dir_name(tmp_path):
    from bfs2.config.params_io import ensure_default_params, load_params_csv

    project_root = tmp_path / "MyPlate"
    project_root.mkdir()
    params_csv = tmp_path / "p.csv"
    ensure_default_params(params_csv)
    params = load_params_csv(params_csv)
    assert params["post_manifest_name"] == "", "fixture assumes the blank shipped default"

    captured: dict = {}

    cli = BFS2CLI()

    def _fake_do_postprocess(**kwargs):
        captured.update(kwargs)
        return True

    cli._do_postprocess = _fake_do_postprocess  # type: ignore[method-assign]
    result = cli._run_batch_pipeline(
        input_path=str(tmp_path / "in.nd2"),
        output_dir=str(project_root),
        stages=["postprocess"],
        params=params,
        gpu=False,
        verbose=False,
    )

    assert result is not False
    assert captured["manifest_name"] == "MyPlate"


@pytest.mark.unit
def test_postprocess_manifest_name_honours_an_explicit_value(tmp_path):
    from bfs2.config.params_io import ensure_default_params, load_params_csv

    project_root = tmp_path / "MyPlate"
    project_root.mkdir()
    params_csv = tmp_path / "p.csv"
    ensure_default_params(params_csv)
    params = load_params_csv(params_csv)
    params["post_manifest_name"] = "custom_name"

    captured: dict = {}
    cli = BFS2CLI()
    cli._do_postprocess = lambda **kwargs: captured.update(kwargs) or True  # type: ignore[method-assign]
    cli._run_batch_pipeline(
        input_path=str(tmp_path / "in.nd2"),
        output_dir=str(project_root),
        stages=["postprocess"],
        params=params,
        gpu=False,
        verbose=False,
    )

    assert captured["manifest_name"] == "custom_name"


@pytest.mark.unit
@patch("bfs2.cli.run_classification")
def test_classify_tolerates_a_blank_feature_output_format(mock_run_classification, tmp_path):
    """The features stage reads this key with a "parquet" default, so a blank cell that
    features runs fine on must not abort classify with require_param."""
    project_root = tmp_path / "project"
    features_dir = project_root / "features"
    features_dir.mkdir(parents=True)
    table = features_dir / "Raw_Denoised_features.parquet"
    table.write_bytes(b"")

    captured: dict = {}

    def _capture(request, *args, **kwargs):
        captured["features_path"] = request.features_path
        result = MagicMock()
        result.success = True
        result.predictions_path = project_root / "classification" / "predictions.csv"
        return result

    mock_run_classification.side_effect = _capture

    cli = BFS2CLI()
    result = cli._run_batch_pipeline(
        input_path=str(tmp_path / "in.nd2"),
        output_dir=str(project_root),
        stages=["classify"],
        params=_seg_free_params(cls_model_type="random_forest", feature_output_format=""),
        gpu=False,
        verbose=False,
    )

    assert result is not False, "a blank feature_output_format must not abort classify"
    assert captured["features_path"] == table
