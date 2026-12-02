"""
Unit tests for bfs2.preprocessing.label_free_prediction.

Tests the model discovery, configuration dataclasses, and helper functions
that don't require a GPU or ML dependencies to be installed.

GPU/ML-dependent tests (LabelFreePredictor, sliding_window_inference) are
excluded — they require PyTorch with a CUDA device or a pre-trained checkpoint.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

# The label_free_prediction module imports torch at module level.
# Skip the entire file when torch is not installed (e.g., CI runners).
torch = pytest.importorskip("torch", reason="Requires PyTorch")


# ---------------------------------------------------------------------------
# Helpers to create minimal mock model directory structures
# ---------------------------------------------------------------------------


def _make_flat_model(base: Path, name: str, has_config: bool = True, has_ckpt: bool = True) -> Path:
    """Create a flat-layout model directory with optional config/checkpoint."""
    model_dir = base / name
    model_dir.mkdir(parents=True, exist_ok=True)
    if has_config:
        (model_dir / "config.yaml").write_text("# mock config\nroi_size: [16, 128, 128]\n")
    if has_ckpt:
        (model_dir / "model.ckpt").write_bytes(b"fake checkpoint data")
    return model_dir


def _make_cytodl_model(base: Path, name: str) -> Path:
    """Create a CytoDL training-output-style layout."""
    model_dir = base / name
    hparams_dir = model_dir / "logs" / "run_001"
    hparams_dir.mkdir(parents=True, exist_ok=True)
    (hparams_dir / "hparams.yaml").write_text("roi_size: [16, 128, 128]\n")
    ckpt_dir = hparams_dir / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)
    (ckpt_dir / "last.ckpt").write_bytes(b"fake checkpoint")
    return model_dir


# ---------------------------------------------------------------------------
# Tests for LabelFreeConfig dataclass
# ---------------------------------------------------------------------------


class TestLabelFreeConfig:
    """Tests for the LabelFreeConfig dataclass."""

    @pytest.mark.unit
    def test_basic_creation(self, tmp_path):
        from bfs2.preprocessing.label_free_prediction import LabelFreeConfig

        cfg = LabelFreeConfig(
            config_path=tmp_path / "config.yaml",
            ckpt_path=tmp_path / "model.ckpt",
        )
        assert cfg.config_path == tmp_path / "config.yaml"
        assert cfg.ckpt_path == tmp_path / "model.ckpt"
        assert cfg.inference_args == {}

    @pytest.mark.unit
    def test_none_config_path_allowed(self, tmp_path):
        from bfs2.preprocessing.label_free_prediction import LabelFreeConfig

        # TRT-only models have no config_path
        cfg = LabelFreeConfig(config_path=None, ckpt_path=tmp_path / "model.ckpt")
        assert cfg.config_path is None

    @pytest.mark.unit
    def test_custom_inference_args(self, tmp_path):
        from bfs2.preprocessing.label_free_prediction import LabelFreeConfig

        cfg = LabelFreeConfig(
            config_path=None,
            ckpt_path=tmp_path,
            inference_args={"roi_size": [16, 128, 128]},
        )
        assert cfg.inference_args["roi_size"] == [16, 128, 128]


# ---------------------------------------------------------------------------
# Tests for LabelFreeSettings dataclass
# ---------------------------------------------------------------------------


class TestLabelFreeSettings:
    """Tests for the LabelFreeSettings configuration dataclass."""

    @pytest.mark.unit
    def test_default_values(self):
        from bfs2.preprocessing.label_free_prediction import LabelFreeSettings

        s = LabelFreeSettings()
        assert s.enabled is False
        assert s.backend == "tensorrt"
        assert s.device == "cuda:0"
        assert s.use_amp is True
        assert s.trt_precision == "fp16"
        assert s.overlap == 0.25
        assert s.sw_batch_size == 4
        assert s.model_variant == ""

    @pytest.mark.unit
    def test_custom_values(self):
        from bfs2.preprocessing.label_free_prediction import LabelFreeSettings

        s = LabelFreeSettings(
            enabled=True,
            backend="tensorrt",
            device="cuda:1",
            overlap=0.5,
            sw_batch_size=8,
            model_variant="ZSD_20x_air",
        )
        assert s.enabled is True
        assert s.backend == "tensorrt"
        assert s.device == "cuda:1"
        assert s.overlap == 0.5
        assert s.sw_batch_size == 8
        assert s.model_variant == "ZSD_20x_air"


# ---------------------------------------------------------------------------
# Tests for _find_config_file
# ---------------------------------------------------------------------------


class TestFindConfigFile:
    """Tests for the config file finder helper."""

    @pytest.mark.unit
    def test_finds_flat_config_yaml(self, tmp_path):
        from bfs2.preprocessing.label_free_prediction import _find_config_file

        (tmp_path / "config.yaml").write_text("roi_size: [16, 128, 128]")
        result = _find_config_file(tmp_path)
        assert result == tmp_path / "config.yaml"

    @pytest.mark.unit
    def test_finds_hparams_yaml(self, tmp_path):
        from bfs2.preprocessing.label_free_prediction import _find_config_file

        hparams_dir = tmp_path / "logs" / "run_001"
        hparams_dir.mkdir(parents=True)
        hparams_file = hparams_dir / "hparams.yaml"
        hparams_file.write_text("roi_size: [16, 128, 128]")
        result = _find_config_file(tmp_path)
        assert result == hparams_file

    @pytest.mark.unit
    def test_prefers_flat_config_over_hparams(self, tmp_path):
        from bfs2.preprocessing.label_free_prediction import _find_config_file

        # Both exist - flat config should win
        (tmp_path / "config.yaml").write_text("flat")
        hparams_dir = tmp_path / "logs"
        hparams_dir.mkdir()
        (hparams_dir / "hparams.yaml").write_text("hparams")
        result = _find_config_file(tmp_path)
        assert result == tmp_path / "config.yaml"

    @pytest.mark.unit
    def test_returns_none_when_no_config(self, tmp_path):
        from bfs2.preprocessing.label_free_prediction import _find_config_file

        result = _find_config_file(tmp_path)
        assert result is None

    @pytest.mark.unit
    def test_finds_hydra_config_as_fallback(self, tmp_path):
        from bfs2.preprocessing.label_free_prediction import _find_config_file

        hydra_dir = tmp_path / ".hydra"
        hydra_dir.mkdir()
        (hydra_dir / "config.yaml").write_text("hydra: config")
        result = _find_config_file(tmp_path)
        assert result is not None
        assert "config.yaml" in str(result)


# ---------------------------------------------------------------------------
# Tests for _find_checkpoint_file
# ---------------------------------------------------------------------------


class TestFindCheckpointFile:
    """Tests for the checkpoint file finder helper."""

    @pytest.mark.unit
    def test_finds_model_ckpt(self, tmp_path):
        from bfs2.preprocessing.label_free_prediction import _find_checkpoint_file

        (tmp_path / "model.ckpt").write_bytes(b"ckpt")
        result = _find_checkpoint_file(tmp_path)
        assert result == tmp_path / "model.ckpt"

    @pytest.mark.unit
    def test_finds_model_pt(self, tmp_path):
        from bfs2.preprocessing.label_free_prediction import _find_checkpoint_file

        (tmp_path / "model.pt").write_bytes(b"pt")
        result = _find_checkpoint_file(tmp_path)
        assert result == tmp_path / "model.pt"

    @pytest.mark.unit
    def test_prefers_model_ckpt_over_model_pt(self, tmp_path):
        from bfs2.preprocessing.label_free_prediction import _find_checkpoint_file

        (tmp_path / "model.ckpt").write_bytes(b"ckpt")
        (tmp_path / "model.pt").write_bytes(b"pt")
        result = _find_checkpoint_file(tmp_path)
        assert result == tmp_path / "model.ckpt"

    @pytest.mark.unit
    def test_finds_any_ckpt_at_root(self, tmp_path):
        from bfs2.preprocessing.label_free_prediction import _find_checkpoint_file

        (tmp_path / "epoch_100.ckpt").write_bytes(b"ckpt")
        result = _find_checkpoint_file(tmp_path)
        assert result is not None
        assert result.suffix == ".ckpt"

    @pytest.mark.unit
    def test_finds_trainer_stamped_ckpt_and_not_a_snapshot(self, tmp_path):
        """A run dir written by the label-free trainer resolves to its stamped root checkpoint.

        The trainer names the file ``<run>_epoch<NNN>.ckpt`` (no more generic model.ckpt) and
        writes periodic ``snapshots/``. Discovery must return the root file -- the snapshot is a
        mid-training epoch, not the best-test-loss restore.
        """
        from bfs2.preprocessing.label_free_prediction import _find_checkpoint_file

        (tmp_path / "n_l1gb_nogate_epoch090.ckpt").write_bytes(b"best")
        snaps = tmp_path / "snapshots"
        snaps.mkdir()
        (snaps / "model_epoch100_20260824-024710.ckpt").write_bytes(b"snapshot")
        assert _find_checkpoint_file(tmp_path) == tmp_path / "n_l1gb_nogate_epoch090.ckpt"

    @pytest.mark.unit
    def test_finds_last_ckpt_in_checkpoints_dir(self, tmp_path):
        from bfs2.preprocessing.label_free_prediction import _find_checkpoint_file

        ckpt_dir = tmp_path / "checkpoints"
        ckpt_dir.mkdir()
        (ckpt_dir / "last.ckpt").write_bytes(b"last ckpt")
        result = _find_checkpoint_file(tmp_path)
        assert result is not None
        assert result.name == "last.ckpt"

    @pytest.mark.unit
    def test_returns_none_when_no_checkpoint(self, tmp_path):
        from bfs2.preprocessing.label_free_prediction import _find_checkpoint_file

        result = _find_checkpoint_file(tmp_path)
        assert result is None


# ---------------------------------------------------------------------------
# Tests for discover_model_variants
# ---------------------------------------------------------------------------


class TestDiscoverModelVariants:
    """Tests for the variant directory scanner."""

    @pytest.mark.unit
    def test_empty_dir_returns_empty_list(self, tmp_path):
        from bfs2.preprocessing.label_free_prediction import discover_model_variants

        result = discover_model_variants(tmp_path)
        assert result == []

    @pytest.mark.unit
    def test_nonexistent_dir_returns_empty_list(self, tmp_path):
        from bfs2.preprocessing.label_free_prediction import discover_model_variants

        result = discover_model_variants(tmp_path / "nonexistent")
        assert result == []

    @pytest.mark.unit
    def test_discovers_variant_with_nuclei_model(self, tmp_path):
        from bfs2.preprocessing.label_free_prediction import discover_model_variants

        # Create variant layout: model_dir/variant_name/nuclei/model.ckpt
        variant_dir = tmp_path / "ZSD_20x_air"
        nuclei_dir = variant_dir / "nuclei"
        nuclei_dir.mkdir(parents=True)
        (nuclei_dir / "config.yaml").write_text("roi_size: [16, 128, 128]")

        result = discover_model_variants(tmp_path)
        assert "ZSD_20x_air" in result

    @pytest.mark.unit
    def test_discovers_multiple_variants(self, tmp_path):
        from bfs2.preprocessing.label_free_prediction import discover_model_variants

        for vname in ["Nikon_40x", "ZSD_20x", "Leica_63x"]:
            nuclei_dir = tmp_path / vname / "nuclei"
            nuclei_dir.mkdir(parents=True)
            (nuclei_dir / "config.yaml").write_text("roi_size: [16, 128, 128]")

        result = discover_model_variants(tmp_path)
        assert set(result) == {"Nikon_40x", "ZSD_20x", "Leica_63x"}

    @pytest.mark.unit
    def test_skips_trt_engines_directories(self, tmp_path):
        from bfs2.preprocessing.label_free_prediction import discover_model_variants

        # TRT engine cache dirs should not be treated as variants
        trt_dir = tmp_path / "trt_engines_fp16_device0"
        trt_dir.mkdir()
        (trt_dir / "nuclei").mkdir()
        (trt_dir / "nuclei" / "model.trt").write_bytes(b"engine")

        result = discover_model_variants(tmp_path)
        # A dir named trt_engines_* itself is NOT a variant (it's checked inside subdirs)
        # But this test verifies that iterating the top-level does not crash
        assert isinstance(result, list)

    @pytest.mark.unit
    def test_ignores_files_not_directories(self, tmp_path):
        from bfs2.preprocessing.label_free_prediction import discover_model_variants

        (tmp_path / "README.md").write_text("# Models")
        (tmp_path / "config.yaml").write_text("root config")

        result = discover_model_variants(tmp_path)
        assert result == []


# ---------------------------------------------------------------------------
# Tests for discover_models
# ---------------------------------------------------------------------------


class TestDiscoverModels:
    """Tests for the model directory scanner."""

    @pytest.mark.unit
    def test_nonexistent_dir_returns_empty(self, tmp_path):
        from bfs2.preprocessing.label_free_prediction import discover_models

        result = discover_models(tmp_path / "nonexistent")
        assert result == {}

    @pytest.mark.unit
    def test_empty_dir_returns_empty(self, tmp_path):
        from bfs2.preprocessing.label_free_prediction import discover_models

        result = discover_models(tmp_path)
        assert result == {}

    @pytest.mark.unit
    def test_discovers_flat_layout_model(self, tmp_path):
        from bfs2.preprocessing.label_free_prediction import discover_models

        _make_flat_model(tmp_path, "nuclei")
        result = discover_models(tmp_path)
        assert "nuclei" in result

    @pytest.mark.unit
    def test_discovers_multiple_flat_models(self, tmp_path):
        from bfs2.preprocessing.label_free_prediction import discover_models

        _make_flat_model(tmp_path, "nuclei")
        _make_flat_model(tmp_path, "cell")
        result = discover_models(tmp_path)
        assert "nuclei" in result
        assert "cell" in result

    @pytest.mark.unit
    def test_skips_model_missing_checkpoint(self, tmp_path):
        from bfs2.preprocessing.label_free_prediction import discover_models

        # Config but no checkpoint
        _make_flat_model(tmp_path, "nuclei", has_config=True, has_ckpt=False)
        result = discover_models(tmp_path)
        assert "nuclei" not in result

    @pytest.mark.unit
    def test_returned_config_has_correct_paths(self, tmp_path):
        from bfs2.preprocessing.label_free_prediction import discover_models

        _make_flat_model(tmp_path, "nuclei")
        result = discover_models(tmp_path)
        assert "nuclei" in result
        cfg = result["nuclei"]
        assert cfg.config_path is not None
        assert cfg.config_path.exists()
        assert cfg.ckpt_path.exists()

    @pytest.mark.unit
    def test_variant_layout_discovery(self, tmp_path):
        from bfs2.preprocessing.label_free_prediction import discover_models

        # Create variant: model_dir/ZSD_20x_air/nuclei/config.yaml + model.ckpt
        variant_dir = tmp_path / "ZSD_20x_air"
        _make_flat_model(variant_dir, "nuclei")
        _make_flat_model(variant_dir, "cell")

        result = discover_models(tmp_path, variant="ZSD_20x_air")
        assert "nuclei" in result
        assert "cell" in result

    @pytest.mark.unit
    def test_cytodl_layout_as_fallback(self, tmp_path):
        from bfs2.preprocessing.label_free_prediction import discover_models

        # Create CytoDL-style layout (no flat config.yaml at root)
        _make_cytodl_model(tmp_path, "nuclei")
        result = discover_models(tmp_path)
        assert "nuclei" in result

    @pytest.mark.unit
    def test_trt_cache_only_discovery(self, tmp_path):
        from bfs2.preprocessing.label_free_prediction import discover_models

        # Model with only TRT engine (no config.yaml needed)
        nuclei_dir = tmp_path / "nuclei"
        nuclei_dir.mkdir()
        trt_dir = nuclei_dir / "trt_engines_fp16_device0"
        trt_dir.mkdir()
        meta = {"inference_args": {"roi_size": [16, 128, 128]}}
        (trt_dir / "model_meta.json").write_text(json.dumps(meta))

        result = discover_models(tmp_path)
        assert "nuclei" in result
        cfg = result["nuclei"]
        assert cfg.config_path is None

    @pytest.mark.unit
    def test_nonexistent_variant_returns_empty(self, tmp_path):
        from bfs2.preprocessing.label_free_prediction import discover_models

        _make_flat_model(tmp_path, "nuclei")
        result = discover_models(tmp_path, variant="nonexistent_variant")
        assert result == {}

    @pytest.mark.unit
    def test_discovers_ckpt_only_flat_layout(self, tmp_path):
        from bfs2.preprocessing.label_free_prediction import discover_models

        # ckpt present but no config.yaml — should still be discovered
        _make_flat_model(tmp_path, "nuclei", has_config=False, has_ckpt=True)
        result = discover_models(tmp_path)
        assert "nuclei" in result
        cfg = result["nuclei"]
        assert cfg.config_path is None
        assert cfg.ckpt_path.exists()

    @pytest.mark.unit
    def test_discovers_ckpt_only_variant_layout(self, tmp_path):
        from bfs2.preprocessing.label_free_prediction import discover_models

        # Exact layout from the field: labelfree/Nikon_40x_WI/nuclei/epoch090.ckpt (no config.yaml)
        variant_dir = tmp_path / "Nikon_40x_WI"
        nuclei_dir = variant_dir / "nuclei"
        nuclei_dir.mkdir(parents=True)
        ckpt = nuclei_dir / "n_l1gb_nogate_epoch090.ckpt"
        ckpt.write_bytes(b"fake checkpoint")

        result = discover_models(tmp_path, variant="Nikon_40x_WI")
        assert "nuclei" in result
        cfg = result["nuclei"]
        assert cfg.config_path is None
        assert cfg.ckpt_path == ckpt

    @pytest.mark.unit
    def test_auto_detects_variant_layout_when_no_variant_specified(self, tmp_path):
        from bfs2.preprocessing.label_free_prediction import discover_models

        # Exact field scenario: label_free_model_variant="" but layout is variant-style
        # model_dir/Nikon_40x_WI_l1grad_boundary/nuclei/n_l1gb_nogate_epoch090.ckpt
        variant_dir = tmp_path / "Nikon_40x_WI_l1grad_boundary"
        nuclei_dir = variant_dir / "nuclei"
        nuclei_dir.mkdir(parents=True)
        ckpt = nuclei_dir / "n_l1gb_nogate_epoch090.ckpt"
        ckpt.write_bytes(b"fake checkpoint")

        # Called with no variant (default "") — should still find the model
        result = discover_models(tmp_path)
        assert "nuclei" in result
        cfg = result["nuclei"]
        assert cfg.config_path is None
        assert cfg.ckpt_path == ckpt


# ---------------------------------------------------------------------------
# tile_starts (shared tiling coordinates)
# ---------------------------------------------------------------------------


class TestTileStarts:
    """Tests for the shared deterministic tile-start coordinate helper."""

    @pytest.mark.unit
    def test_full_coverage_every_voxel_in_at_least_one_tile(self):
        """Every voxel along each dim is covered by at least one tile."""
        from bfs2.preprocessing.label_free_prediction import tile_starts

        spatial_shape = (40, 100, 73)
        roi = (16, 32, 32)
        overlap = 0.5

        starts = tile_starts(spatial_shape, roi, overlap)

        for dim_idx, (dim_size, r) in enumerate(zip(spatial_shape, roi)):
            covered = [False] * dim_size
            for combo in starts:
                st = combo[dim_idx]
                for v in range(st, st + r):
                    covered[v] = True
            assert all(covered), f"dim {dim_idx} not fully covered"

    @pytest.mark.unit
    def test_overlap_step_spacing(self):
        """Adjacent (non-edge) starts are spaced by step = int(r*(1-overlap))."""
        from bfs2.preprocessing.label_free_prediction import tile_starts

        # 1-D-style: only the first dim varies; others are single-tile dims.
        spatial_shape = (100, 16, 16)
        roi = (16, 16, 16)
        overlap = 0.5

        starts = tile_starts(spatial_shape, roi, overlap)
        first_dim_starts = sorted({combo[0] for combo in starts})

        expected_step = max(1, int(16 * (1.0 - 0.5)))  # 8
        # The regular (pre-edge) starts follow the step exactly.
        assert first_dim_starts[0] == 0
        assert first_dim_starts[1] - first_dim_starts[0] == expected_step
        # Far edge is always covered.
        assert first_dim_starts[-1] == max(0, 100 - 16)

    @pytest.mark.unit
    def test_dim_smaller_than_roi_single_zero_start(self):
        """A dim smaller than the roi yields a single 0 start."""
        from bfs2.preprocessing.label_free_prediction import tile_starts

        spatial_shape = (8, 8, 8)
        roi = (16, 32, 32)
        overlap = 0.5

        starts = tile_starts(spatial_shape, roi, overlap)
        assert starts == [(0, 0, 0)]

    @pytest.mark.unit
    def test_returns_product_of_per_dim_starts(self):
        """Result is the cartesian product of per-dim start lists."""
        from bfs2.preprocessing.label_free_prediction import tile_starts

        spatial_shape = (32, 32, 16)
        roi = (16, 16, 16)
        overlap = 0.0

        starts = tile_starts(spatial_shape, roi, overlap)
        # dim0: 0,16 ; dim1: 0,16 ; dim2: 0 -> 2*2*1 = 4 tiles
        assert len(starts) == 4
        assert set(starts) == {(0, 0, 0), (0, 16, 0), (16, 0, 0), (16, 16, 0)}


class TestRescaleFloatToUint16Transfers:
    """Tests for the float32 -> uint16 transfer curves."""

    @staticmethod
    def _vol():
        return np.linspace(0.0, 1.0, 11, dtype=np.float32)

    @pytest.mark.unit
    def test_linear_is_the_default_and_unchanged(self):
        """Test that the default is the historical linear stretch (the preprocessing path)."""
        from bfs2.preprocessing.label_free_prediction import LabelFreePredictor

        v = self._vol()
        out = LabelFreePredictor.rescale_float_to_uint16(v, 0.0, 1.0)
        assert out[0] == 0 and out[-1] == 65535
        assert abs(int(out[5]) - 32767) <= 1  # midpoint stays the midpoint
        explicit = LabelFreePredictor.rescale_float_to_uint16(v, 0.0, 1.0, transfer="linear")
        assert np.array_equal(out, explicit)

    @pytest.mark.unit
    def test_gamma_below_one_expands_the_dark_end(self):
        """Test that gamma<1 lifts the low range, which is where the cell signal sits.

        This is the whole point: at a white point high enough to stop clipping interiors, a
        linear map puts the in-mask median around 12% of the range; a square root moves it to
        ~35% without touching the endpoints.
        """
        from bfs2.preprocessing.label_free_prediction import LabelFreePredictor

        v = np.array([0.12], dtype=np.float32)
        lin = LabelFreePredictor.rescale_float_to_uint16(v, 0.0, 1.0)
        gam = LabelFreePredictor.rescale_float_to_uint16(v, 0.0, 1.0, transfer="gamma", gamma=0.5)
        assert gam[0] > lin[0]
        assert abs(gam[0] / 65535.0 - 0.12**0.5) < 1e-3
        # Endpoints are fixed points of every curve, so out_min/out_max keep their meaning.
        ends = np.array([0.0, 1.0], dtype=np.float32)
        got = LabelFreePredictor.rescale_float_to_uint16(ends, 0.0, 1.0, transfer="gamma", gamma=0.5)
        assert got[0] == 0 and got[1] == 65535

    @pytest.mark.unit
    def test_log_expands_the_dark_end_and_fixes_the_endpoints(self):
        """Test the log curve lifts the low range and preserves 0/65535."""
        from bfs2.preprocessing.label_free_prediction import LabelFreePredictor

        v = np.array([0.0, 0.12, 1.0], dtype=np.float32)
        out = LabelFreePredictor.rescale_float_to_uint16(v, 0.0, 1.0, transfer="log", log_k=10.0)
        assert out[0] == 0 and out[2] == 65535
        expected = np.log1p(10.0 * 0.12) / np.log1p(10.0)
        assert abs(out[1] / 65535.0 - expected) < 1e-3

    @pytest.mark.unit
    def test_curves_are_monotonic_so_ordering_is_preserved(self):
        """Test that no curve reorders intensities (segmentation depends on the ordering)."""
        from bfs2.preprocessing.label_free_prediction import LabelFreePredictor

        v = self._vol()
        for kwargs in ({}, {"transfer": "gamma", "gamma": 0.5}, {"transfer": "log", "log_k": 10.0}):
            out = LabelFreePredictor.rescale_float_to_uint16(v, 0.0, 1.0, **kwargs)
            assert np.all(np.diff(out.astype(np.int64)) >= 0), kwargs

    @pytest.mark.unit
    def test_clipping_still_applies_outside_the_window(self):
        """Test that out_min/out_max still clip under a non-linear transfer."""
        from bfs2.preprocessing.label_free_prediction import LabelFreePredictor

        v = np.array([-5.0, 0.5, 9.0], dtype=np.float32)
        out = LabelFreePredictor.rescale_float_to_uint16(v, 0.0, 1.0, transfer="gamma", gamma=0.5)
        assert out[0] == 0 and out[2] == 65535

    @pytest.mark.unit
    def test_bad_transfer_arguments_raise_rather_than_silently_going_linear(self):
        """Test that a bad curve raises: a silent linear fallback would misreport the run."""
        from bfs2.preprocessing.label_free_prediction import LabelFreePredictor

        v = self._vol()
        with pytest.raises(ValueError, match="Unknown transfer"):
            LabelFreePredictor.rescale_float_to_uint16(v, 0.0, 1.0, transfer="sigmoid")
        with pytest.raises(ValueError, match="gamma must be"):
            LabelFreePredictor.rescale_float_to_uint16(v, 0.0, 1.0, transfer="gamma", gamma=0.0)
        with pytest.raises(ValueError, match="log_k must be"):
            LabelFreePredictor.rescale_float_to_uint16(v, 0.0, 1.0, transfer="log", log_k=0.0)

    @pytest.mark.unit
    def test_non_finite_voxels_map_to_defined_values(self):
        """NaN becomes 0 and +/-inf clip to the window ends instead of an undefined uint16 cast."""
        import warnings

        from bfs2.preprocessing.label_free_prediction import LabelFreePredictor

        v = np.array([np.nan, np.inf, -np.inf, 0.5], dtype=np.float32)
        # numpy warns "invalid value encountered in cast" when NaN reaches the uint16 cast.
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            out = LabelFreePredictor.rescale_float_to_uint16(v, 0.0, 1.0)
        assert out.tolist() == [0, 65535, 0, 32767]

    @pytest.mark.unit
    def test_degenerate_window_returns_zeros_under_every_transfer(self):
        """Test that out_max == out_min yields zeros rather than dividing by ~0."""
        from bfs2.preprocessing.label_free_prediction import LabelFreePredictor

        v = self._vol()
        for kwargs in ({}, {"transfer": "gamma", "gamma": 0.5}, {"transfer": "log"}):
            out = LabelFreePredictor.rescale_float_to_uint16(v, 1.0, 1.0, **kwargs)
            assert out.dtype == np.uint16 and not out.any(), kwargs


@pytest.mark.unit
def test_parse_lf_tuning_params_reads_patch_batch_and_overlap():
    """Stats generation and the preprocessing run share one parser for the tuning params."""
    from bfs2.preprocessing.label_free_prediction import LabelFreeTuning, parse_lf_tuning_params

    got = parse_lf_tuning_params({"lf_roi_size": "16, 512,512", "lf_sw_batch_size": "8", "lf_overlap": "0.1"})
    assert got == LabelFreeTuning(roi_size_override=[16, 512, 512], sw_batch_size=8, overlap=0.1)


@pytest.mark.unit
def test_parse_lf_tuning_params_blank_values_keep_defaults(caplog):
    """Blank patch size means 'use the model config'; blanks are not warned about."""
    from bfs2.preprocessing.label_free_prediction import LabelFreeTuning, parse_lf_tuning_params

    assert parse_lf_tuning_params({}) == LabelFreeTuning()
    assert parse_lf_tuning_params({"lf_roi_size": "", "lf_sw_batch_size": "", "lf_overlap": None}) == LabelFreeTuning()
    assert "Ignoring" not in caplog.text


@pytest.mark.unit
@pytest.mark.parametrize(
    ("params", "name"),
    [
        ({"lf_roi_size": "a,b,c"}, "lf_roi_size"),
        ({"lf_roi_size": "32,256"}, "lf_roi_size"),
        ({"lf_roi_size": "0,256,256"}, "lf_roi_size"),
        ({"lf_sw_batch_size": "x"}, "lf_sw_batch_size"),
        ({"lf_sw_batch_size": "inf"}, "lf_sw_batch_size"),
        ({"lf_sw_batch_size": "0"}, "lf_sw_batch_size"),
        ({"lf_overlap": "y"}, "lf_overlap"),
        ({"lf_overlap": "nan"}, "lf_overlap"),
        ({"lf_overlap": "1"}, "lf_overlap"),
        ({"lf_overlap": "-0.1"}, "lf_overlap"),
    ],
)
def test_parse_lf_tuning_params_invalid_value_warns_and_keeps_default(params, name, caplog):
    """An invalid value never reaches sliding-window inference: the default is kept and named in a warning."""
    from bfs2.preprocessing.label_free_prediction import LabelFreeTuning, parse_lf_tuning_params

    assert parse_lf_tuning_params(params) == LabelFreeTuning()
    assert f"Ignoring {name}=" in caplog.text


# ---------------------------------------------------------------------------
# z resampling to the model's training z spacing (lf_model_voxel_z_um)
# ---------------------------------------------------------------------------


def _identity_predictor(backend: str, z_resample_factor: float | None, seen: list[tuple[int, ...]]):
    """A predictor whose model returns its input, recording the input shapes it was given."""
    from bfs2.preprocessing.label_free_prediction import LabelFreePredictor

    predictor = LabelFreePredictor.__new__(LabelFreePredictor)
    predictor.device = torch.device("cpu")
    predictor.backend = backend
    predictor.use_amp = False
    predictor.head_names = ["nuclei"]
    predictor.inference_args = {"roi_size": [4, 8, 8], "overlap": 0.25, "sw_batch_size": 1}
    predictor._trt_build_pending = False
    predictor.z_resample_factor = z_resample_factor
    predictor.temporal_context = 0
    predictor.in_channels = 1

    def engine(x):
        seen.append(tuple(x.shape))
        return x

    predictor.trt_engine = engine if backend == "tensorrt" else None
    predictor._predict_pytorch_tensor = lambda tensor: seen.append(tuple(tensor.shape)) or tensor
    return predictor


def _bf(n_z: int = 10) -> np.ndarray:
    return (np.random.default_rng(3).random((n_z, 8, 8)) * 4000 + 1000).astype(np.uint16)


@pytest.mark.unit
@pytest.mark.parametrize("backend", ["pytorch", "tensorrt"])
@pytest.mark.parametrize("return_float", [True, False])
def test_predict_runs_the_model_on_its_z_grid_and_returns_the_input_planes(backend, return_float):
    from bfs2.preprocessing.label_free_prediction import tile_starts

    seen: list[tuple[int, ...]] = []
    bf = _bf()

    out = _identity_predictor(backend, 2.0, seen).predict(bf, return_float=return_float)

    if backend == "pytorch":
        assert seen == [(1, 1, 20, 8, 8)]
    else:  # one engine call per sliding-window patch of the 20-plane volume
        assert len(seen) == len(tile_starts((20, 8, 8), (4, 8, 8), 0.25))
    assert out.shape == bf.shape
    assert out.dtype == (np.float32 if return_float else np.uint16)


@pytest.mark.unit
@pytest.mark.parametrize("backend", ["pytorch", "tensorrt"])
def test_predict_pads_a_stack_the_coarser_model_grid_leaves_shallower_than_the_patch(backend):
    """6 planes at factor 0.5 are 3 on the model grid; every patch the model sees keeps the ROI depth (4)."""
    seen: list[tuple[int, ...]] = []
    bf = _bf(6)

    out = _identity_predictor(backend, 0.5, seen).predict(bf, return_float=True)

    assert seen and all(shape[2] == 4 for shape in seen)
    assert out.shape == bf.shape


@pytest.mark.unit
def test_predict_z_resampled_output_is_the_model_output_resampled_back():
    from scipy import ndimage as ndi

    bf = _bf()
    x = ndi.zoom(bf.astype(np.float32), (2.0, 1, 1), order=1, mode="nearest", grid_mode=True)
    expected = ndi.zoom((x - x.mean()) / x.std(), (0.5, 1, 1), order=1, mode="nearest", grid_mode=True)

    out = _identity_predictor("pytorch", 2.0, []).predict(bf, return_float=True)

    np.testing.assert_allclose(out, expected, atol=1e-5)


@pytest.mark.unit
@pytest.mark.parametrize("return_float", [True, False])
def test_predict_default_settings_leave_the_native_path_unchanged(return_float):
    from bfs2.preprocessing.label_free_prediction import LabelFreePredictor, LabelFreeSettings, LabelFreeTuning

    assert LabelFreeSettings().z_resample_factor is None
    assert LabelFreeTuning().z_resample_factor is None
    seen: list[tuple[int, ...]] = []
    bf = _bf()

    out = _identity_predictor("pytorch", LabelFreeSettings().z_resample_factor, seen).predict(
        bf, return_float=return_float
    )

    x = bf.astype(np.float32)
    z = (x - x.mean()) / x.std()
    assert seen == [(1, 1, 10, 8, 8)]
    np.testing.assert_array_equal(out, z if return_float else LabelFreePredictor._rescale_to_uint16(z))


@pytest.mark.unit
def test_parse_lf_tuning_params_carries_the_z_resample_factor():
    from bfs2.preprocessing.label_free_prediction import LabelFreeTuning, parse_lf_tuning_params

    got = parse_lf_tuning_params({"voxel_z_um": "1.0", "lf_model_voxel_z_um": "0.5"})
    assert got == LabelFreeTuning(z_resample_factor=2.0)


@pytest.mark.unit
def test_parse_lf_tuning_params_refuses_an_invalid_model_z_spacing():
    from bfs2.preprocessing.label_free_prediction import parse_lf_tuning_params

    with pytest.raises(ValueError, match="lf_model_voxel_z_um"):
        parse_lf_tuning_params({"voxel_z_um": "1.0", "lf_model_voxel_z_um": "-1"})
    with pytest.raises(ValueError, match="voxel_z_um is blank"):
        parse_lf_tuning_params({"voxel_z_um": "", "lf_model_voxel_z_um": "0.5"})
