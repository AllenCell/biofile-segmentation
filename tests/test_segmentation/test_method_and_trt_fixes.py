"""Regression tests for four bugs found running segmentation on a real lattice series.

Each one shipped green: none of them raises, and three of the four only change
*which* code path runs, so the stage reports success either way.
"""

import sys
import types
from pathlib import Path

import pytest


class TestNucleiMethodUsesTheCanonicalKey:
    """``seg_method`` is the migrate-deleted duplicate of ``seg_nuclei_method``.

    A migrated project CSV carries only the canonical key, so reading
    ``seg_method`` with a ``"2d_stitched"`` default ran 2D+stitching for every
    project configured as ``3d_flows`` — silently, and with different object
    counts (150 vs 168 on one real timepoint).
    """

    @pytest.mark.unit
    def test_canonical_key_alone_selects_3d_flows(self):
        """Test that seg_nuclei_method wins when seg_method is absent."""
        from bfs2.segmentation.orchestrator import select_compartment_preproc_prefix

        method, prefix = select_compartment_preproc_prefix({"seg_nuclei_method": "3d_flows"}, "nuclei")

        assert method == "3d_flows"
        assert prefix == "seg_flow_"

    @pytest.mark.unit
    def test_no_call_site_reads_the_deleted_key_with_a_default(self):
        """Test that no code resolves the nuclei method from `seg_method` alone.

        This is the actual defect: three separate call sites did
        ``params.get("seg_method", "2d_stitched")``, which cannot see a migrated
        CSV's ``seg_nuclei_method`` and so never ran 3D flows.
        """
        source = Path("bfs2/segmentation/orchestrator.py").read_text(encoding="utf-8")

        assert 'params.get("seg_method"' not in source


class TestOnnxExportRestoresNetDtype:
    """bf16 + TensorRT was mutually exclusive, and the failure was silent.

    Cellpose ViT backbones keep precision in a plain ``_dtype`` attribute that
    ``nn.Module.to()`` never touches, and emit a placeholder style vector as
    ``torch.randn(..., dtype=self._dtype)``. Exporting a bf16 model therefore
    traced a bf16 ``RandomNormal``, which TensorRT rejects — so
    ``seg_use_bfloat16=True`` disabled TensorRT with only a WARNING. Worse, the
    export cast the caller's weights to fp32 in place and never restored them,
    so the eager fallback then died on a dtype mismatch.
    """

    @pytest.mark.unit
    def test_dtype_scope_switches_and_restores_a_cellpose_style_net(self):
        """Test that the export scope moves _dtype and puts it back."""
        torch = pytest.importorskip("torch")

        from bfs2.segmentation.trt_compile import _net_export_dtype

        # The property is declared on a BASE class and inherited, exactly as
        # Cellpose declares `dtype` on CPSAM and CPDINO inherits it. A fixture
        # that declares it directly on the concrete class hides the MRO bug
        # this test exists to catch.
        class _Base(torch.nn.Module):
            @property
            def dtype(self):
                return self._dtype

            @dtype.setter
            def dtype(self, value):
                if self._dtype != value:
                    self.to(value)
                    self._dtype = value

        class _Net(_Base):
            def __init__(self):
                super().__init__()
                self._dtype = torch.bfloat16
                self.lin = torch.nn.Linear(4, 4).to(torch.bfloat16)

        net = _Net()

        with _net_export_dtype(net, torch.float32):
            assert net._dtype is torch.float32
            assert net.lin.weight.dtype is torch.float32

        assert net._dtype is torch.bfloat16
        assert net.lin.weight.dtype is torch.bfloat16

    @pytest.mark.unit
    def test_dtype_scope_is_inert_for_a_net_without_the_property(self):
        """Test that a plain net (the CP3 denoise CPnet) is left alone."""
        torch = pytest.importorskip("torch")

        from bfs2.segmentation.trt_compile import _net_export_dtype

        net = torch.nn.Linear(4, 4)

        with _net_export_dtype(net, torch.float32):
            pass

        assert not hasattr(net, "_dtype")


class TestStreamlitEntryWarmsCublasBeforeCupy:
    """Warming after CuPy is imported does not work (measured: both GPUs still raise).

    The CLI warms at ``main()``; the Streamlit entrypoint is the other process
    start and ``streamlit_app.app`` imports CuPy, so a GUI segmentation run could
    never build a TensorRT engine on Windows + Blackwell.
    """

    @pytest.mark.unit
    def test_the_ui_entrypoint_warms_before_importing_the_app(self):
        """Test that the warmup call precedes the bfs2 UI import in BFS.py."""
        source = Path("BFS.py").read_text(encoding="utf-8")

        warm = source.index("_warmup_cublas_before_cupy_import()\n", source.index("def run_streamlit_ui"))
        app_import = source.index("from bfs2.ui.streamlit_app.app import main")

        assert warm < app_import


class TestFlatPreprocessedLayoutResolves:
    """The TIFF-folder + crop chain writes flat stage folders, scene in the filename.

    ``_resolve_batch_scene_inputs`` only accepted ``{file_stem}_S*`` subdirectories,
    so segmentation aborted with "Could not resolve segmentation input source" on
    data that was present and readable.
    """

    @pytest.mark.unit
    def test_a_flat_folder_of_tiffs_resolves_as_one_scene(self, tmp_path):
        """Test that TIFFs directly inside the stage folder are found."""
        from bfs2.cli import BFS2CLI

        stage = tmp_path / "Raw_AttenuationCorrected_Denoised_Crop"
        stage.mkdir()
        (stage / "AttenuationCorrected_Crop_C1_T0100.tif").touch()

        assert BFS2CLI._resolve_batch_scene_inputs(stage, file_stem="stitched", scene_value=None) == [stage]

    @pytest.mark.unit
    def test_scene_subdirectories_still_win_when_present(self, tmp_path):
        """Test that the canonical layout is unchanged by the flat fallback."""
        from bfs2.cli import BFS2CLI

        stage = tmp_path / "Raw"
        scene = stage / "stitched_S0"
        scene.mkdir(parents=True)
        (scene / "stitched_S0_C1_T0100.tif").touch()
        (stage / "stray.tif").touch()

        assert BFS2CLI._resolve_batch_scene_inputs(stage, file_stem="stitched", scene_value=None) == [scene]

    @pytest.mark.unit
    def test_an_empty_folder_still_resolves_to_nothing(self, tmp_path):
        """Test that a folder with no TIFFs does not masquerade as a scene."""
        from bfs2.cli import BFS2CLI

        stage = tmp_path / "Empty"
        stage.mkdir()

        assert BFS2CLI._resolve_batch_scene_inputs(stage, file_stem="stitched", scene_value=None) == []

    @pytest.mark.unit
    def test_a_flat_folder_honours_the_scene_selector(self, tmp_path):
        """Test that a flat folder of another scene is not returned for a selected scene."""
        from bfs2.cli import BFS2CLI

        stage = tmp_path / "Raw_Crop"
        stage.mkdir()
        (stage / "plate_S2_C1_T0000.tif").touch()

        assert BFS2CLI._resolve_batch_scene_inputs(stage, file_stem="plate", scene_value="0") == []
        assert BFS2CLI._resolve_batch_scene_inputs(stage, file_stem="plate", scene_value="2") == [stage]

    @pytest.mark.unit
    def test_a_flat_folder_mixing_scenes_is_refused(self, tmp_path):
        """Test that two scenes in one flat folder are not segmented as one."""
        from bfs2.cli import BFS2CLI

        stage = tmp_path / "Raw_Crop"
        stage.mkdir()
        (stage / "plate_S0_C1_T0000.tif").touch()
        (stage / "plate_S1_C1_T0000.tif").touch()

        with pytest.raises(ValueError, match="2 scenes in one flat folder"):
            BFS2CLI._resolve_batch_scene_inputs(stage, file_stem="plate", scene_value="0")


class TestDenoisedFolderNameMismatch:
    """The denoise stage names output after the chain it ran, not the UI label.

    A fixed-offset black reference yields ``Raw_AttenuationCorrected_Denoised``
    while the "Black Ref + Attenuation + Denoised" label maps to
    ``BROffsetCorrected_AttenuationCorrected_Denoised``.
    """

    @pytest.mark.unit
    def test_the_sole_denoised_folder_is_used_when_the_mapped_name_is_absent(self, tmp_path):
        """Test that one unambiguous denoised folder is preferred over aborting."""
        from bfs2.cli import _folder_present, _sole_denoised_folder

        (tmp_path / "Raw_AttenuationCorrected_Denoised_Crop").mkdir()
        (tmp_path / "AttenuationCorrected_Crop").mkdir()

        assert not _folder_present(tmp_path, "BROffsetCorrected_AttenuationCorrected_Denoised")
        found = _sole_denoised_folder(tmp_path)
        assert found is not None and found.name == "Raw_AttenuationCorrected_Denoised_Crop"

    @pytest.mark.unit
    def test_two_denoised_folders_stay_ambiguous(self, tmp_path):
        """Test that an ambiguous choice is refused rather than guessed."""
        from bfs2.cli import _sole_denoised_folder

        (tmp_path / "Raw_Denoised").mkdir()
        (tmp_path / "FixedOffsetCorrected_Denoised").mkdir()

        assert _sole_denoised_folder(tmp_path) is None

    @pytest.mark.unit
    def test_no_denoised_folder_returns_none(self, tmp_path):
        """Test that a project with no denoised output is not coerced into one."""
        from bfs2.cli import _sole_denoised_folder

        (tmp_path / "Raw").mkdir()

        assert _sole_denoised_folder(tmp_path) is None


class TestBf16DeconvWorkaround:
    """A bf16 TRT build failure on Blackwell is a compiler bug, not missing hardware.

    Blackwell runs bf16 ConvTranspose natively; TensorRT's Myelin pass fails when
    the Casts it inserts for bf16 conversion sit either side of the deconv.
    NVIDIA's workaround is to separate them, which pinning the layer to fp32 does.
    """

    @pytest.mark.unit
    def test_deconv_layers_are_pinned_and_the_constraint_flag_is_set(self):
        """Test that deconvolution layers are constrained to fp32 for a bf16 build."""
        from types import SimpleNamespace

        pytest.importorskip("torch", reason="trt_compile imports torch at module load")
        from bfs2.segmentation.trt_compile import _pin_deconv_layers_to_fp32

        class _Layer:
            def __init__(self, layer_type):
                self.type = layer_type
                self.num_outputs = 1
                self.precision = None
                self.output_types = {}

            def set_output_type(self, index, dtype):
                self.output_types[index] = dtype

        deconv, conv = _Layer("DECONV"), _Layer("CONV")
        network = SimpleNamespace(num_layers=2, get_layer=lambda i: (deconv, conv)[i])
        flags = []
        config = SimpleNamespace(set_flag=flags.append)
        trt = SimpleNamespace(
            BuilderFlag=SimpleNamespace(PREFER_PRECISION_CONSTRAINTS="CONSTRAIN"),
            LayerType=SimpleNamespace(DECONVOLUTION="DECONV"),
            float32="FP32",
        )

        assert _pin_deconv_layers_to_fp32(trt, config, network) == 1
        assert deconv.precision == "FP32" and deconv.output_types == {0: "FP32"}
        assert conv.precision is None, "only deconvolution layers may be constrained"
        assert flags == ["CONSTRAIN"]

    @pytest.mark.unit
    def test_a_binding_without_the_constraint_api_degrades_instead_of_raising(self):
        """Test that an older/newer TRT binding falls back rather than aborting the build."""
        from types import SimpleNamespace

        pytest.importorskip("torch", reason="trt_compile imports torch at module load")
        from bfs2.segmentation.trt_compile import _pin_deconv_layers_to_fp32

        trt = SimpleNamespace(BuilderFlag=SimpleNamespace(), LayerType=SimpleNamespace(), float32="FP32")

        assert _pin_deconv_layers_to_fp32(trt, SimpleNamespace(), SimpleNamespace()) == 0

    @pytest.mark.unit
    def test_the_bf16_fallback_reports_the_real_tensorrt_error(self):
        """Test that the warning carries the exception, not a guess about the cause.

        The old message asserted "GPU may lack bf16 ConvTranspose support" while
        ``except RuntimeError:`` discarded the real error, so the actual Myelin
        failure was never visible to anyone.
        """
        source = Path("bfs2/segmentation/trt_compile.py").read_text(encoding="utf-8")

        assert "GPU may lack bf16 ConvTranspose support" not in source
        assert "except RuntimeError as exc:" in source
        assert "Underlying error: %s" in source


class TestPlaceholderStyleIsNotExported:
    """Cellpose ViT nets return `torch.randn(...)` as a backwards-compat style stub."""

    @pytest.mark.unit
    def test_a_nondeterministic_style_is_detected(self):
        """Test that a random style output is recognised as a placeholder."""
        torch = pytest.importorskip("torch")

        from bfs2.segmentation.trt_compile import _emits_placeholder_style

        class _Random(torch.nn.Module):
            nchan = 1

            def __init__(self):
                super().__init__()
                self.lin = torch.nn.Conv2d(1, 1, 1)

            def forward(self, x):
                return self.lin(x), torch.randn(x.shape[0], 256)

        assert _emits_placeholder_style(_Random(), 64, 1) is True

    @pytest.mark.unit
    def test_a_computed_style_is_preserved(self):
        """Test that a real (deterministic) style is not mistaken for a placeholder."""
        torch = pytest.importorskip("torch")

        from bfs2.segmentation.trt_compile import _emits_placeholder_style

        class _Computed(torch.nn.Module):
            nchan = 1

            def __init__(self):
                super().__init__()
                self.lin = torch.nn.Conv2d(1, 1, 1)

            def forward(self, x):
                return self.lin(x), x.mean(dim=(2, 3)).repeat(1, 256)

        assert _emits_placeholder_style(_Computed(), 64, 1) is False

    @pytest.mark.unit
    def test_the_probe_uses_the_export_tile_size(self):
        """Test that the probe runs at the tile size the export will use.

        cpsam's position embeddings are fixed at 256x256 and raise on anything
        else, so a probe hardcoded to 64 raised, the broad except answered
        "not a placeholder", and the export shipped the RandomNormalLike node
        TensorRT cannot compile.
        """
        torch = pytest.importorskip("torch")

        from bfs2.segmentation.trt_compile import _emits_placeholder_style

        class _FixedSize(torch.nn.Module):
            nchan = 1

            def __init__(self):
                super().__init__()
                self.lin = torch.nn.Conv2d(1, 1, 1)

            def forward(self, x):
                if x.shape[-1] != 256:
                    raise RuntimeError(f"position embeddings require 256x256, got {tuple(x.shape[-2:])}")
                return self.lin(x), torch.randn(x.shape[0], 256)

        assert _emits_placeholder_style(_FixedSize(), 64, 1) is False, "a 64px probe cannot see this net's style"
        assert _emits_placeholder_style(_FixedSize(), 256, 1) is True

    @pytest.mark.unit
    def test_the_probe_uses_the_export_channel_count(self):
        """Test that the probe tensor carries the export's in_channels, not net.nchan.

        A net whose ``nchan`` attribute disagrees with (or is missing for) the
        channels the export feeds it raised on the probe, which answered "not a
        placeholder" and shipped the node TensorRT cannot compile.
        """
        torch = pytest.importorskip("torch")

        from bfs2.segmentation.trt_compile import _emits_placeholder_style

        class _ThreeChannel(torch.nn.Module):
            nchan = 1

            def __init__(self):
                super().__init__()
                self.lin = torch.nn.Conv2d(3, 1, 1)

            def forward(self, x):
                return self.lin(x), torch.randn(x.shape[0], 256)

        assert _emits_placeholder_style(_ThreeChannel(), 64, 3) is True

    @pytest.mark.unit
    def test_the_probe_restores_the_nets_training_mode(self):
        """Test that probing in eval mode does not leave the net switched.

        `torch.inference_mode()` does not disable dropout, so the probe must call
        `eval()` -- and must put back whatever mode the caller had.
        """
        torch = pytest.importorskip("torch")

        from bfs2.segmentation.trt_compile import _emits_placeholder_style

        class _Dropout(torch.nn.Module):
            nchan = 1

            def __init__(self):
                super().__init__()
                self.lin = torch.nn.Conv2d(1, 1, 1)
                self.drop = torch.nn.Dropout(p=0.9)

            def forward(self, x):
                return self.lin(x), self.drop(torch.ones(x.shape[0], 256))

        net = _Dropout()
        net.train()
        # Dropout makes a COMPUTED style look random; eval mode is what tells
        # the two apart.
        assert _emits_placeholder_style(net, 64, 1) is False
        assert net.training is True, "the probe must restore the caller's mode"

    @pytest.mark.unit
    def test_the_wrapper_zeroes_only_when_asked(self):
        """Test that zero_style=False leaves the style untouched."""
        torch = pytest.importorskip("torch")

        from bfs2.segmentation.trt_compile import _CPNetWrapper

        class _Net(torch.nn.Module):
            def forward(self, x):
                return x, torch.ones(x.shape[0], 4)

        x = torch.zeros(2, 1, 4, 4)

        assert torch.equal(_CPNetWrapper(_Net(), zero_style=True)(x)[1], torch.zeros(2, 4))
        assert torch.equal(_CPNetWrapper(_Net(), zero_style=False)(x)[1], torch.ones(2, 4))


class TestBf16DoesNotSelectTheEngineePrecision:
    """`seg_use_bfloat16` governs the eager fallback, not the TensorRT engine.

    Measured on an RTX PRO 5000 Blackwell with cpdino, identical real tiles:
    PyTorch fp32 47.228 ms/tile, PyTorch bf16 24.204 (1.95x), TRT fp16 12.267
    (3.85x), TRT bf16 12.365 (3.82x). bf16 engines were 0.8-2.0% slower than fp16
    and numerically equivalent, while bf16 on the fallback is worth 1.95x — so the
    engine stays fp16 and the flag keeps its value where it actually pays.
    """

    @pytest.mark.unit
    def test_bf16_alone_does_not_request_a_bf16_engine(self):
        """Test that the engine precision is gated on the explicit opt-in."""
        source = Path("bfs2/segmentation/trt_compile.py").read_text(encoding="utf-8")

        assert "engine_bf16 = bool(use_bfloat16 and prefer_bf16_engine)" in source

    @pytest.mark.unit
    def test_the_plan_cache_key_follows_the_engine_actually_built(self):
        """Test that the cached .plan filename cannot be mislabelled.

        Keying the cache on the *requested* precision while building another
        would make a later run load an engine whose name lies about its dtype.
        """
        source = Path("bfs2/segmentation/trt_compile.py").read_text(encoding="utf-8")

        assert "_plan_filename(batch_size, bsize, engine_bf16, model_name, in_channels)" in source
        assert "_plan_filename(batch_size, bsize, use_bfloat16, model_name, in_channels)" not in source

    @pytest.mark.unit
    def test_precision_flag_still_honours_an_explicit_bf16_request(self):
        """Test that the low-level helper is not itself hard-wired to fp16."""
        from types import SimpleNamespace

        pytest.importorskip("torch", reason="trt_compile imports torch at module load")
        from bfs2.segmentation.trt_compile import _set_precision_flag

        flags = []
        trt = SimpleNamespace(BuilderFlag=SimpleNamespace(BF16="BF16", FP16="FP16"))
        config = SimpleNamespace(set_flag=flags.append)

        assert _set_precision_flag(trt, config, use_bfloat16=True) == "bf16"
        assert flags == ["BF16"]

    @pytest.mark.unit
    def test_precision_flag_falls_back_to_fp16_when_bf16_is_absent(self):
        """Test that a binding without BF16 still builds an fp16 engine."""
        from types import SimpleNamespace

        pytest.importorskip("torch", reason="trt_compile imports torch at module load")
        from bfs2.segmentation.trt_compile import _set_precision_flag

        flags = []
        trt = SimpleNamespace(BuilderFlag=SimpleNamespace(FP16="FP16"))

        assert _set_precision_flag(trt, SimpleNamespace(set_flag=flags.append), use_bfloat16=True) == "fp16"
        assert flags == ["FP16"]


class TestCublasWarmupRunsOncePerProcess:
    """Streamlit re-executes BFS.py top to bottom on EVERY rerun.

    An unguarded warmup therefore fires a matmul + bmm on every GPU on every
    widget interaction. Observed in a real session log: 10 rounds in one process.
    The cuBLAS handles are process-wide and survive reruns, so repeating the work
    buys nothing and only adds latency and log noise.

    The guard therefore cannot be a module global -- the re-execution rebinds it.
    ``tests/test_bfs_entrypoint.py`` covers that by executing the module twice;
    these tests cover the in-process contract.
    """

    @pytest.fixture(autouse=True)
    def _clear_warmup_flag(self):
        """The guard outlives a module execution by design, so tests must clear it."""
        attr = "_bfs2_cublas_warmed"
        had = hasattr(sys, attr)
        previous = getattr(sys, attr, None)
        if had:
            delattr(sys, attr)
        yield
        if hasattr(sys, attr):
            delattr(sys, attr)
        if had:
            setattr(sys, attr, previous)

    @staticmethod
    def _load_entrypoint():
        import importlib.util

        spec = importlib.util.spec_from_file_location("bfs_entry_under_test", "BFS.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    @pytest.mark.unit
    def test_repeated_script_runs_warm_only_once(self, monkeypatch):
        """Test that rerun 2..N skip the warmup entirely."""
        pytest.importorskip("torch")
        module = self._load_entrypoint()

        calls = []
        import bfs2.training.trainer as trainer

        monkeypatch.setattr(trainer, "warmup_cublas_before_cupy", lambda *a, **k: calls.append(1))

        module._warmup_cublas_before_cupy_import()
        first_round = len(calls)
        for _ in range(4):
            module._warmup_cublas_before_cupy_import()

        assert len(calls) == first_round, "warmup must not repeat on later Streamlit reruns"

    @pytest.mark.unit
    def test_the_guard_is_set_before_the_work_not_after(self, monkeypatch):
        """Test that a raising warmup cannot cause it to retry on every rerun.

        Setting the flag after the try block would make a GPU that always raises
        re-run the whole probe on every single rerun, which is the noisiest
        possible failure mode.
        """
        probes = []

        def _raise():
            probes.append("probed")
            raise RuntimeError("driver went away")

        monkeypatch.setitem(
            sys.modules, "torch", types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=_raise))
        )
        module = self._load_entrypoint()

        module._warmup_cublas_before_cupy_import()
        module._warmup_cublas_before_cupy_import()

        assert probes == ["probed"], "a failing warmup must not be retried on every rerun"


class TestHeadlessMatchesGuiParamResolution:
    """The headless request round-trip dropped what the GUI passes directly.

    The GUI hands the orchestrator the full params dict (781 keys on a real
    project), so voxel sizes and the canonical method key are both present.
    `api.run_segmentation` instead rebuilds orchestrator params FROM the request,
    and `SegmentationRequest` carries `anisotropy` but no voxel fields and derives
    its method from the legacy `cellpose_3d` boolean. Both gaps made headless
    segmentation behave differently from the GUI on the same CSV.
    """

    @pytest.mark.unit
    def test_the_canonical_method_key_wins_over_the_legacy_boolean(self, tmp_path):
        """Test that seg_nuclei_method decides the method, not cellpose_3d."""
        from bfs2.adapters.params_adapter import params_to_segmentation_request

        # tmp_path, not Path("/tmp"): "/tmp" is relative on Windows and the request rejects it.
        req = params_to_segmentation_request(
            {"seg_nuclei_method": "3d_flows", "cellpose_3d": "False", "anisotropy_ratio": "1.0"},
            tmp_path,
            tmp_path,
            "1",
        )

        assert req.nuclei_method == "3d_flows"
        assert req.use_3d is True

    @pytest.mark.unit
    def test_the_legacy_boolean_still_works_when_the_canonical_key_is_absent(self, tmp_path):
        """Test that an old CSV carrying only cellpose_3d is unchanged."""
        from bfs2.adapters.params_adapter import params_to_segmentation_request

        req = params_to_segmentation_request(
            {"cellpose_3d": "True", "anisotropy_ratio": "1.0"}, tmp_path, tmp_path, "1"
        )

        assert req.nuclei_method == "3d_flows"

    @pytest.mark.unit
    def test_an_explicit_ratio_alone_resolves_without_voxel_sizes(self):
        """Test that a ratio-only params dict is enough for the ratio resolver.

        `api.run_segmentation` builds orchestrator params containing
        `anisotropy_ratio` and NO voxel keys, so requiring voxels here aborted
        every headless run with "Pixel sampling is undefined" on a project whose
        calibration was perfectly well defined.
        """
        from bfs2.config.voxel_sampling import resolve_anisotropy_ratio

        assert resolve_anisotropy_ratio({"anisotropy_ratio": "1.0"}) == pytest.approx(1.0)
        assert resolve_anisotropy_ratio({"anisotropy_ratio": "3.0769"}) == pytest.approx(3.0769)

    @pytest.mark.unit
    @pytest.mark.parametrize("bad", ["", "0", "-1", "nan", "inf", "abc", None])
    def test_an_unusable_ratio_still_raises_rather_than_defaulting(self, bad):
        """Test that the fallback never invents a silent 1.0."""
        from bfs2.config.voxel_sampling import resolve_anisotropy_ratio

        with pytest.raises(ValueError):
            resolve_anisotropy_ratio({"anisotropy_ratio": bad})

    @pytest.mark.unit
    def test_voxel_sizes_still_take_precedence_over_the_ratio(self):
        """Test that the fallback is last resort, not a shortcut past the voxels."""
        from bfs2.config.voxel_sampling import resolve_anisotropy_ratio

        ratio = resolve_anisotropy_ratio({"voxel_xy_um": "0.16", "voxel_z_um": "0.5", "anisotropy_ratio": "999"})

        assert ratio == pytest.approx(0.5 / 0.16)


class TestTrtEngineChannelsMatchTheMethod:
    """A 3-channel engine cannot serve the single-channel 3d_flows input."""

    @pytest.mark.unit
    def test_3d_flows_requests_a_single_channel_engine(self):
        """Test that 3d_flows builds a 1-channel engine.

        cpsam sees 3 channels on the 2D+stitch path because cellpose builds a
        composite, but 3d_flows evals the raw single-channel volume. The engine
        was built 3-channel and TensorRT rejected it at runtime: "Set dimensions
        are [32,1,256,256]. Expected dimensions are [-1,3,256,256]". It was never
        seen because the adapter bug meant 3d_flows never reached TensorRT.
        """
        from bfs2.segmentation.orchestrator import _trt_in_channels

        assert _trt_in_channels("nuclei", "sam_vitl", "3d_flows") == 1

    @pytest.mark.unit
    def test_2d_stitched_still_derives_from_the_backbone(self):
        """Test that the 2D path keeps its backbone-derived channel count."""
        from bfs2.segmentation.orchestrator import _trt_in_channels

        assert _trt_in_channels("nuclei", "sam_vitl", "2d_stitched") is None
        assert _trt_in_channels("nuclei", "sam_vitl", None) is None

    @pytest.mark.unit
    def test_the_cyto_composite_rule_is_unchanged(self):
        """Test that a dino cyto engine stays 2-channel regardless of method."""
        from bfs2.segmentation.orchestrator import _trt_in_channels

        assert _trt_in_channels("cyto", "dino_vitl", "3d_flows") == 2
        assert _trt_in_channels("cyto", "dino_vitl", "2d_stitched") == 2

    @pytest.mark.unit
    def test_the_plan_filename_distinguishes_channel_counts(self):
        """Test that a 1-channel engine cannot collide with a 3-channel cache entry."""
        pytest.importorskip("torch")
        from bfs2.segmentation.trt_compile import _plan_filename

        three = _plan_filename(32, 256, False, "cpsam", 3)
        one = _plan_filename(32, 256, False, "cpsam", 1)

        assert three != one
        assert "_c1_" in one
