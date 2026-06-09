"""Unit tests for `bfs tune analyze`."""

from __future__ import annotations

import pandas as pd
import pytest

from bfs2.tuning.analyze import analyze_params, discover_required_params


def _write_params(path, rows):
    pd.DataFrame([[k, v, "", ""] for k, v in rows.items()]).to_csv(path, header=False, index=False)


@pytest.mark.unit
class TestDiscoverRequired:
    def test_discovers_known_required_from_cli_source(self):
        req = discover_required_params()
        # Keys we hit live as headless-required, by stage:
        assert "feat_input_source" in req["features"]
        assert "seg_nuclei_input_source" in req["segment"]
        assert "post_manifest_name" in req["postprocess"]
        # allow_empty=True calls must be excluded:
        assert "post_network_base" not in req["postprocess"]
        assert "post_manifest_output" not in req["postprocess"]

    def test_indent_classification_against_synthetic_source(self):
        src = (
            "def _run_batch_pipeline(self):\n"
            '        if "segment" in stages:\n'
            '            x = require_param("always_key")\n'
            "            if cond:\n"
            '                y = require_param("conditional_key")\n'
            '        if "features" in stages:\n'
            '            z = require_param("feat_key")\n'
        )
        req = discover_required_params(source=src)
        assert req["segment"]["always_key"] is True  # base indent → unconditional
        assert req["segment"]["conditional_key"] is False  # nested → conditional
        assert req["features"]["feat_key"] is True


@pytest.mark.unit
class TestAnalyzeParams:
    def test_flags_missing_required(self, tmp_path):
        p = tmp_path / "params.csv"
        _write_params(p, {"feat_selected_channels": "1"})  # feat_input_source absent
        findings = analyze_params(p, stages=["features"])
        msgs = [f.message for f in findings if f.severity == "ERROR"]
        assert any("feat_input_source" in m for m in msgs)

    def test_complete_features_config_has_no_required_error(self, tmp_path):
        p = tmp_path / "params.csv"
        # Provide every unconditionally-required features key discovered from source.
        req = discover_required_params()
        rows = {k: "x" for k, unconditional in req["features"].items() if unconditional}
        rows["feat_input_source"] = "preprocessed/Raw_Crop"
        _write_params(p, rows)
        findings = analyze_params(p, stages=["features"])
        assert [f for f in findings if f.severity == "ERROR"] == []

    def test_anisotropy_mismatch_warns(self, tmp_path, monkeypatch):
        p = tmp_path / "params.csv"
        _write_params(p, {"anisotropy_ratio": "1.0", "feat_input_source": "x"})
        ds = tmp_path / "ds.csv"
        ds.write_text("path\n/fake.ome.zarr\n")

        class _Meta:
            voxel_size_x_um = 0.27
            voxel_size_z_um = 2.88  # → expected ratio ~10.6, far from 1.0
            n_channels = 3

        monkeypatch.setattr("bfs2.io.metadata_extractor.extract_metadata", lambda *_a, **_k: _Meta())
        findings = analyze_params(p, stages=["segment"], dataset_csv=ds)
        assert any(f.category == "anisotropy" and f.severity == "WARN" for f in findings)

    def test_channel_index_out_of_range_errors(self, tmp_path, monkeypatch):
        p = tmp_path / "params.csv"
        _write_params(p, {"nuclei_channel_index": "5", "seg_nuclei_input_source": "x"})
        ds = tmp_path / "ds.csv"
        ds.write_text("scene_path\n/fake.ome.zarr\n")

        class _Meta:
            voxel_size_x_um = 0.27
            voxel_size_z_um = 0.27
            n_channels = 3

        monkeypatch.setattr("bfs2.io.metadata_extractor.extract_metadata", lambda *_a, **_k: _Meta())
        findings = analyze_params(p, stages=["segment"], dataset_csv=ds)
        assert any(f.category == "channel" and f.severity == "ERROR" for f in findings)
