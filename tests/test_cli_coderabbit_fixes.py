"""Regression tests for CodeRabbit review findings on the BFS2 CLI PR."""

from __future__ import annotations

import pytest


@pytest.mark.unit
def test_params_csv_no_match_returns_nonzero(capsys):
    """CSV parameter listing should fail when filters match no rows."""
    from bfs2.cli_entry import BFS2Console

    exit_code = BFS2Console().params(stage="definitely_missing_stage", format="csv")
    captured = capsys.readouterr().out

    assert exit_code == 1
    assert "No matching BFS2 parameters found" in captured
    assert "Parameter,Value,Stage,Description" not in captured


@pytest.mark.unit
def test_direct_segment_accepts_canonical_raw_and_channel_kwargs(tmp_path):
    """Required-argument guards should honor canonical CSV keys in **kwargs."""
    from bfs2.cli_entry import BFS2Console

    cli = BFS2Console()
    captured: dict = {}

    def fake_run_batch_pipeline(**kwargs):
        captured.update(kwargs)
        return {"success": True}

    cli._run_batch_pipeline = fake_run_batch_pipeline  # type: ignore[method-assign]

    exit_code = cli.segment(
        output_dir=str(tmp_path / "project"),
        raw=str(tmp_path / "raw.nd2"),
        seg_nuclei_channel_index="1",
        seg_model_nuc="custom_nuclei_model",
    )

    assert exit_code == 0
    assert captured["input_path"] == str(tmp_path / "raw.nd2")
    params = captured["params"]
    assert params["raw"] == str(tmp_path / "raw.nd2")
    assert params["seg_nuclei_channel_index"] == "1"
    assert params["seg_model_nuc"] == "custom_nuclei_model"


@pytest.mark.unit
def test_direct_features_accepts_canonical_paths(tmp_path):
    """Feature guards should honor canonical feature/mask/raw path keys."""
    from bfs2.cli_entry import BFS2Console

    cli = BFS2Console()
    captured: dict = {}

    def fake_run_batch_pipeline(**kwargs):
        captured.update(kwargs)
        return {"success": True}

    cli._run_batch_pipeline = fake_run_batch_pipeline  # type: ignore[method-assign]

    exit_code = cli.features(
        output_dir=str(tmp_path / "project"),
        feat_masks_dir=str(tmp_path / "masks"),
        feat_raw_dir=str(tmp_path / "raw"),
        feat_channels="0,1",
    )

    assert exit_code == 0
    params = captured["params"]
    assert params["feat_masks_dir"] == str(tmp_path / "masks")
    assert params["feat_raw_dir"] == str(tmp_path / "raw")
    assert params["feat_channels"] == "0,1"


@pytest.mark.unit
def test_classify_empty_strings_clear_packaged_defaults(monkeypatch, tmp_path):
    """Explicit empty classifier model/annotation paths should clear defaults."""
    from bfs2 import cli_parity
    from bfs2.cli_entry import BFS2Console

    monkeypatch.setattr(
        cli_parity,
        "_default_params",
        lambda: {
            "classification_model": "/stale/default/classifier.pkl",
            "classification_annotations_path": "/stale/default/annotations.csv",
            "project_root": str(tmp_path / "project"),
        },
    )

    cli = BFS2Console()
    captured: dict = {}

    def fake_run_batch_pipeline(**kwargs):
        captured.update(kwargs)
        return {"success": True}

    cli._run_batch_pipeline = fake_run_batch_pipeline  # type: ignore[method-assign]

    exit_code = cli.classify(
        features_path=str(tmp_path / "features.parquet"),
        output_dir=str(tmp_path / "project"),
        model_path="",
        annotations_path="",
    )

    assert exit_code == 0
    params = captured["params"]
    assert params["classification_model"] == ""
    assert params["classification_annotations_path"] == ""


@pytest.mark.unit
def test_direct_postprocess_preserves_sharding_arguments(tmp_path):
    """Postprocess should preserve the sharding arguments in params.

    Under the canonical post_* names: the pp_* spelling these used to be written as is
    registered nowhere and read by nothing, so the flags never reached the stage.
    """
    from bfs2.cli_entry import BFS2Console

    cli = BFS2Console()
    captured: dict = {}

    def fake_run_batch_pipeline(**kwargs):
        captured.update(kwargs)
        return {"success": True}

    cli._run_batch_pipeline = fake_run_batch_pipeline  # type: ignore[method-assign]

    exit_code = cli.postprocess(
        project_dir=str(tmp_path / "project"),
        enable_sharding=True,
        shard_z_blocks=4,
    )

    assert exit_code == 0
    params = captured["params"]
    assert params["post_sharding_enabled"] == "True"
    assert params["post_shard_z_blocks"] == "4"


@pytest.mark.unit
def test_align_summary_prints_na_for_a_row_missing_metrics(monkeypatch, capsys, tmp_path):
    """A channel skipped by skip_missing_channels has no metrics, and `:.3f` on the missing
    value used to raise TypeError AFTER alignment had already written its artifacts — the user
    saw a traceback instead of the report path."""
    from bfs2.cli_entry import BFS2Console

    def fake_align_projects(*_args, **_kwargs):
        return {
            "projects": [
                {
                    "barcode": "3500008771",
                    "rows": [
                        {"channel": "488", "reference": "638", "n_beads": 12, "pre_median_um": None},
                    ],
                    "qc_written": False,
                    "qc_dir": "",
                }
            ],
            "failed": [],
            "report_path": str(tmp_path / "alignment_report.csv"),
        }

    monkeypatch.setattr("bfs2.preprocessing.alignment_run.align_projects", fake_align_projects)

    exit_code = BFS2Console().align(project_root=str(tmp_path))
    out = capsys.readouterr().out

    assert exit_code == 0
    assert "n/a" in out
    assert "alignment_report.csv" in out


@pytest.mark.unit
def test_align_summary_survives_a_result_without_a_report_path(monkeypatch, capsys, tmp_path):
    """`result['report_path']` was read unconditionally, so a run that produced no rows
    raised KeyError on the very last line instead of reporting the outcome."""
    from bfs2.cli_entry import BFS2Console

    monkeypatch.setattr(
        "bfs2.preprocessing.alignment_run.align_projects",
        lambda *_a, **_k: {"projects": [], "failed": []},
    )

    exit_code = BFS2Console().align(project_root=str(tmp_path))
    out = capsys.readouterr().out

    assert exit_code == 0
    assert "No alignment report written" in out


@pytest.mark.unit
def test_align_summary_rejects_bools_and_non_finite_metrics(monkeypatch, capsys, tmp_path):
    """bool is an int subclass, so True would print as "1.000", and a failed fit yields
    nan/inf — both read as real measurements rather than missing ones."""
    from bfs2.cli_entry import BFS2Console

    monkeypatch.setattr(
        "bfs2.preprocessing.alignment_run.align_projects",
        lambda *_a, **_k: {
            "projects": [
                {
                    "barcode": "B1",
                    "rows": [
                        {
                            "channel": "488",
                            "reference": "638",
                            "n_beads": 3,
                            "pre_median_um": True,
                            "post_median_um": float("nan"),
                            "ncc_pre": float("inf"),
                            "ncc_post": 0.5,
                        }
                    ],
                    "qc_written": False,
                    "qc_dir": "",
                }
            ],
            "failed": [],
            "report_path": str(tmp_path / "r.csv"),
        },
    )

    BFS2Console().align(project_root=str(tmp_path))
    out = capsys.readouterr().out

    assert "1.000" not in out
    assert "nan" not in out
    assert "inf" not in out
    assert out.count("n/a") == 3
    assert "0.500" in out  # the one real metric still renders
