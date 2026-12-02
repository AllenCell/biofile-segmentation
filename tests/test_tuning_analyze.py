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
        assert "seg_nuclei_flow_threshold" in req["segment"]
        assert "post_output_dir_name" in req["postprocess"]
        assert "cls_model_type" in req["classify"]
        # allow_empty=True calls must be excluded:
        assert "post_network_base" not in req["postprocess"]
        assert "post_manifest_output" not in req["postprocess"]

    def test_gui_computed_values_are_not_headless_required(self):
        """`feat_input_source`, `post_manifest_name` and `anisotropy_ratio` have no
        static default — the GUI derives each at runtime. Requiring them headless
        aborted features/postprocess/segment on any CSV where the cell was blank, and
        a stage that raises poison-pills its file out of every later stage."""
        req = discover_required_params()
        assert "feat_input_source" not in req["features"]
        assert "post_manifest_name" not in req["postprocess"]
        assert "anisotropy_ratio" not in req["segment"]
        # Blank means the registry default, auto: the folder the enabled preprocessing writes.
        assert "seg_nuclei_input_source" not in req["segment"]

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
        _write_params(p, {"post_clevel": "1"})  # post_xy_chunk absent
        findings = analyze_params(p, stages=["postprocess"])
        msgs = [f.message for f in findings if f.severity == "ERROR"]
        assert any("post_xy_chunk" in m for m in msgs)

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


@pytest.mark.unit
class TestFallbackAndTupleStages:
    def test_or_fallback_required_is_conditional(self):
        # `x = optional_param("alt") or require_param("b")` → b only needed when
        # alt is unset, so it must be classified conditional (not an ERROR), even
        # at the stage block's base indent.
        src = (
            "def _run_batch_pipeline(self):\n"
            '        if "segment" in stages:\n'
            '            x = optional_param("seg_nuclei_method") or require_param("seg_method")\n'
            '            y = require_param("always_key")\n'
        )
        req = discover_required_params(source=src)
        assert req["segment"]["seg_method"] is False  # fallback → conditional
        assert req["segment"]["always_key"] is True

    def test_analyze_cli_accepts_tuple_stages(self, tmp_path):
        # Fire parses `--stages a,b` into a tuple; analyze must not do
        # tuple.split(",") (regression for "'tuple' object has no attribute 'split'").
        from bfs2.cli import TuneCommands

        p = tmp_path / "params.csv"
        _write_params(p, {"feat_input_source": "x", "feat_selected_channels": "1"})
        rc = TuneCommands().analyze(str(p), stages=("features",))  # tuple, like Fire
        assert rc in (0, 1)
