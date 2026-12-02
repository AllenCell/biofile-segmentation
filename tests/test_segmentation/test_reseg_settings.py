"""Re-segmentation settings, and whether re-segmentation can run at all.

Both are pure, so both run on CI where there is no CuPy, no cellpose and no GPU —
which is exactly the configuration the availability check exists to describe.
"""

from __future__ import annotations

import importlib.util

import pytest

from bfs2.segmentation.reseg_settings import ResegSettings, RoleSettings, reseg_availability


@pytest.mark.unit
class TestFromParams:
    def test_defaults_match_the_eval_functions_own(self):
        """A settings object built from nothing must reproduce the pipeline."""
        settings = ResegSettings.from_params({})
        assert settings.eval_kwargs() == {
            "flow_threshold": 0.0,
            "cellprob_threshold": 0.0,
            "min_size": 1000,
            "flow3D_smooth": 1.5,
            "niter": 0,
            "normalize": True,
        }

    def test_it_reads_the_seg_reseg_family(self):
        settings = ResegSettings.from_params(
            {
                "seg_reseg_flow_threshold": "0.4",
                "seg_reseg_cellprob_threshold": "-2.0",
                "seg_reseg_min_size": "250",
                "seg_reseg_flow3d_smooth": "0.5",
                "seg_reseg_batch_size": "8",
            }
        )
        assert settings.eval_kwargs() == {
            "flow_threshold": 0.4,
            "cellprob_threshold": -2.0,
            "min_size": 250,
            # The scalar key seeds both axes, so it stays isotropic rather than
            # silently becoming anisotropic now the field is split in two.
            "flow3D_smooth": 0.5,
            "niter": 0,
            "normalize": True,
        }
        assert settings.batch_size == 8

    def test_zero_crop_smooth_radius_means_unset_not_zero(self):
        """The orchestrator gotcha, reproduced here or the GUI splits differently.

        The shipped CSV carries seg_crop_smooth_radius="0" — a PRESENT value — so
        an ordinary read returns 0.0 and silently drops the smoothing the merge
        path expects. Only a positive value is an override.
        """
        settings = ResegSettings.from_params({"seg_crop_smooth_radius": "0", "seg_merged_smoothing_sigma": "1.25"})
        assert settings.crop_smooth_radius == 1.25

    def test_a_positive_crop_smooth_radius_is_honoured(self):
        settings = ResegSettings.from_params({"seg_crop_smooth_radius": "3", "seg_merged_smoothing_sigma": "1.25"})
        assert settings.crop_smooth_radius == 3.0

    def test_a_blank_value_falls_back_rather_than_crashing(self):
        """float("") raises; a present-but-empty CSV cell is common."""
        assert ResegSettings.from_params({"seg_reseg_min_size": ""}).nuclei.min_size == 1000

    def test_an_unparsable_value_falls_back(self):
        assert ResegSettings.from_params({"seg_reseg_flow_threshold": "high"}).nuclei.flow_threshold == 0.0

    def test_padding_is_parsed_from_the_csv_string(self):
        assert ResegSettings.from_params({"seg_merged_padding": "2,3,4"}).padding == (2, 3, 4)

    def test_malformed_padding_falls_back(self):
        assert ResegSettings.from_params({"seg_merged_padding": "2,3"}).padding == (1, 1, 1)
        assert ResegSettings.from_params({"seg_merged_padding": "a,b,c"}).padding == (1, 1, 1)

    @pytest.mark.parametrize("value,expected", [("True", True), ("false", False), ("1", True), ("0", False)])
    def test_booleans_read_the_csv_spellings(self, value, expected):
        assert ResegSettings.from_params({"seg_crop_invert": value}).crop_invert is expected


@pytest.mark.unit
class TestKwargSpellings:
    def test_eval_kwargs_uses_the_callees_capital_d(self):
        """eval_3d_flows_for_resegmentation spells it flow3D_smooth."""
        assert "flow3D_smooth" in ResegSettings().eval_kwargs()
        assert "flow3d_smooth" not in ResegSettings().eval_kwargs()

    def test_crop_kwargs_use_the_callees_capital_d(self):
        """preprocess_merged_nucleus_crop spells it norm3D."""
        kwargs = ResegSettings().crop_preprocess_kwargs()
        assert "norm3D" in kwargs and "norm3d" not in kwargs

    def test_the_percentiles_are_a_single_tuple(self):
        kwargs = ResegSettings(crop_percentile_low=2.0, crop_percentile_high=98.0).crop_preprocess_kwargs()
        assert kwargs["percentile"] == (2.0, 98.0)

    def test_the_kwargs_match_the_real_signatures(self):
        """Guards against a rename on either callee going unnoticed."""
        import inspect

        from bfs2.segmentation.percentile_stretch import preprocess_merged_nucleus_crop

        crop_params = set(inspect.signature(preprocess_merged_nucleus_crop).parameters)
        assert set(ResegSettings().crop_preprocess_kwargs()) <= crop_params

        cellpose_wrapper = pytest.importorskip(
            "bfs2.segmentation.cellpose_wrapper", reason="needs the cellpose wrapper's imports"
        )
        eval_params = set(inspect.signature(cellpose_wrapper.eval_3d_flows_for_resegmentation).parameters)
        assert set(ResegSettings().eval_kwargs()) <= eval_params


@pytest.mark.unit
class TestRoundTrip:
    def test_to_params_round_trips_through_from_params(self):
        """So a setting found in the GUI can be pasted into the project's CSV."""
        original = ResegSettings(
            nuclei=RoleSettings(
                flow_threshold=0.4,
                cellprob_threshold=-1.5,
                min_size=300,
                flow3d_smooth_z=0.75,
                flow3d_smooth_xy=0.75,
            ),
            batch_size=8,
            padding=(2, 3, 4),
            min_overlap_ratio=0.7,
            crop_percentile_low=2.0,
            crop_percentile_high=98.0,
            crop_smooth_radius=2.5,
        )
        assert ResegSettings.from_params(original.to_params()) == original

    def test_with_values_leaves_the_original_alone(self):
        original = ResegSettings()
        tuned = original.with_role("nuclei", cellprob_threshold=-2.0)
        assert tuned.nuclei.cellprob_threshold == -2.0
        assert original.nuclei.cellprob_threshold == 0.0


@pytest.mark.unit
class TestAvailability:
    def test_a_missing_dependency_is_named(self, monkeypatch):
        """'CuPy is missing' and 'nothing to split' are otherwise the same result.

        Every layer below returns an empty result from an except that also
        catches ImportError, so without this a reviewer concludes the mask is fine.
        """
        monkeypatch.setattr(importlib.util, "find_spec", lambda name: None if name == "cupy" else object())
        availability = reseg_availability()
        assert not availability.available
        assert availability.missing == ("cupy",)
        assert "cupy" in availability.reason

    def test_both_missing_are_named(self, monkeypatch):
        monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
        availability = reseg_availability()
        assert availability.missing == ("cupy", "cellpose")
        assert "cupy and cellpose" in availability.reason

    def test_it_does_not_import_the_gpu_stack_to_find_out(self, monkeypatch):
        """Importing CuPy costs seconds and a CUDA context a reviewer may never need."""
        imported = []
        real_find_spec = importlib.util.find_spec

        def spy(name, *args, **kwargs):
            imported.append(name)
            return real_find_spec(name, *args, **kwargs)

        monkeypatch.setattr(importlib.util, "find_spec", spy)
        reseg_availability(require_gpu=False)
        assert "cupy" in imported

    def test_present_dependencies_without_a_gpu_check_are_available(self, monkeypatch):
        monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
        assert reseg_availability(require_gpu=False).available

    def test_a_broken_cupy_is_as_unusable_as_a_missing_one(self, monkeypatch):
        monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
        import builtins

        real_import = builtins.__import__

        def explode(name, *args, **kwargs):
            if name == "cupy":
                raise RuntimeError("libcuda.so not found")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", explode)
        availability = reseg_availability(require_gpu=True)
        assert not availability.available
        assert "libcuda" in availability.reason
