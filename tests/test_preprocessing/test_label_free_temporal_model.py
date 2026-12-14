"""Label-free temporal context in the model: prediction input, checkpoint refusal, TensorRT, inflation."""

from __future__ import annotations

import json
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import tifffile

torch = pytest.importorskip("torch", reason="Requires PyTorch")
pytest.importorskip("monai", reason="Requires MONAI")

from monai.networks.nets.dynunet import DynUNet  # noqa: E402

from bfs2.preprocessing import lf_trt_compile  # noqa: E402
from bfs2.preprocessing.label_free_prediction import (  # noqa: E402
    LabelFreePredictor,
    LabelFreeSettings,
    LabelFreeTuning,
    parse_lf_tuning_params,
    preload_lf_models,
)
from bfs2.preprocessing.label_free_temporal import TemporalContextMismatchError  # noqa: E402
from bfs2.training.labelfree_arch import (  # noqa: E402
    emit_inference_config,
    inflate_input_weights,
    plan_input_inflation,
)
from bfs2.training.labelfree_trainer import (  # noqa: E402
    build_checkpoint_payload,
    checkpoint_backbone_state,
    load_base_weights,
)

_ARCH = {
    "_target_": "monai.networks.nets.DynUNet",
    "spatial_dims": 3,
    "in_channels": 1,
    "out_channels": 1,
    "strides": [1, 2, 2],
    "kernel_size": [3, 3, 3],
    "upsample_kernel_size": [2, 2],
    "res_block": True,
}
_ROI = [8, 16, 16]


def _dynunet(in_channels: int) -> torch.nn.Module:
    torch.manual_seed(0)
    return DynUNet(**{**{k: v for k, v in _ARCH.items() if k != "_target_"}, "in_channels": in_channels}).eval()


def _write_ckpt(path: Path, temporal_context: int, *, as_snapshot: bool = False) -> Path:
    """A checkpoint as the trainer saves it at the end of a run, or as it saves an epoch snapshot: the weights alone."""
    n = 2 * temporal_context + 1
    state = checkpoint_backbone_state(_dynunet(n))
    payload = build_checkpoint_payload(
        state,
        {**_ARCH, "in_channels": n},
        roi=_ROI,
        overlap=0.25,
        sw_batch_size=1,
        mode="gaussian",
        temporal_context=temporal_context,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state if as_snapshot else payload, str(path))
    return path


# ---------------------------------------------------------------------------
# predict(): one channel per frame, each z-scored on its own
# ---------------------------------------------------------------------------


def _identity_predictor(temporal_context: int, z_resample_factor: float | None, seen: list[torch.Tensor]):
    predictor = LabelFreePredictor.__new__(LabelFreePredictor)
    predictor.device = torch.device("cpu")
    predictor.backend = "pytorch"
    predictor.use_amp = False
    predictor.head_names = ["nuclei"]
    predictor.inference_args = {"roi_size": [4, 8, 8], "overlap": 0.25, "sw_batch_size": 1}
    predictor._trt_build_pending = False
    predictor.trt_engine = None
    predictor.z_resample_factor = z_resample_factor
    predictor.temporal_context = temporal_context
    predictor.in_channels = 2 * temporal_context + 1
    # The "model" returns the centre channel, so the output is frame t's normalized input.
    predictor._predict_pytorch_tensor = lambda t: seen.append(t) or t[:, temporal_context : temporal_context + 1]
    return predictor


def _frames(n_frames: int = 3, n_z: int = 6) -> np.ndarray:
    rng = np.random.default_rng(5)
    return np.stack([(rng.random((n_z, 8, 8)) * 1000 * (i + 1) + 500 * i).astype(np.uint16) for i in range(n_frames)])


@pytest.mark.unit
def test_predict_feeds_each_frame_as_a_channel_zscored_on_its_own():
    seen: list[torch.Tensor] = []
    frames = _frames()

    out = _identity_predictor(1, None, seen).predict(frames, return_float=True)

    assert tuple(seen[0].shape) == (1, 3, 6, 8, 8)
    for c in range(3):
        x = frames[c].astype(np.float32)
        np.testing.assert_allclose(seen[0][0, c].numpy(), (x - x.mean()) / x.std(), atol=1e-5)
    np.testing.assert_allclose(out, seen[0][0, 1].numpy(), atol=1e-6)


@pytest.mark.unit
def test_predict_resamples_every_frame_onto_the_model_z_grid():
    seen: list[torch.Tensor] = []
    frames = _frames(n_z=6)

    out = _identity_predictor(1, 2.0, seen).predict(frames, return_float=True)

    assert tuple(seen[0].shape) == (1, 3, 12, 8, 8)
    assert out.shape == (6, 8, 8)


@pytest.mark.unit
@pytest.mark.parametrize(("temporal_context", "shape"), [(1, (6, 8, 8)), (1, (5, 6, 8, 8)), (0, (3, 6, 8, 8))])
def test_predict_refuses_an_input_with_another_frame_count(temporal_context, shape):
    predictor = _identity_predictor(temporal_context, None, [])
    with pytest.raises(ValueError, match=f"takes {2 * temporal_context + 1} brightfield frame"):
        predictor.predict(np.zeros(shape, dtype=np.uint16))


@pytest.mark.unit
def test_parse_lf_tuning_params_carries_the_temporal_context():
    assert parse_lf_tuning_params({"lf_temporal_context": "1"}) == LabelFreeTuning(temporal_context=1)
    assert parse_lf_tuning_params({}).temporal_context == 0 == LabelFreeSettings().temporal_context
    with pytest.raises(ValueError, match="lf_temporal_context"):
        parse_lf_tuning_params({"lf_temporal_context": "-2"})


# ---------------------------------------------------------------------------
# A checkpoint refuses another temporal context
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_a_temporal_context_checkpoint_runs_with_its_own_context_and_refuses_any_other(tmp_path):
    ckpt = _write_ckpt(tmp_path / "nuclei" / "tc1_epoch001.ckpt", 1)

    with pytest.raises(TemporalContextMismatchError, match=r"temporal context 1 \(3 brightfield frame"):
        LabelFreePredictor(config_path=None, ckpt_path=ckpt, device="cpu", backend="pytorch")

    predictor = LabelFreePredictor(
        config_path=None, ckpt_path=ckpt, device="cpu", backend="pytorch", temporal_context=1
    )
    out = predictor.predict(_frames(3, 8)[:, :, :, :8].repeat(2, axis=2).repeat(2, axis=3), return_float=True)
    assert out.shape == (8, 16, 16)


@pytest.mark.unit
def test_a_single_frame_checkpoint_refuses_a_temporal_context(tmp_path):
    ckpt = _write_ckpt(tmp_path / "nuclei" / "one_epoch001.ckpt", 0)
    with pytest.raises(TemporalContextMismatchError, match=r"trained with temporal context 0 \(1 brightfield"):
        LabelFreePredictor(config_path=None, ckpt_path=ckpt, device="cpu", backend="pytorch", temporal_context=1)


@pytest.mark.unit
def test_an_epoch_snapshot_is_checked_against_the_config_written_beside_it(tmp_path):
    """Snapshots hold weights only; the trainer's config.yaml carries the temporal context."""
    pytest.importorskip("omegaconf")
    folder = tmp_path / "nuclei"
    ckpt = _write_ckpt(folder / "snapshot_epoch010.ckpt", 1, as_snapshot=True)
    config = emit_inference_config(
        {**_ARCH, "in_channels": 3},
        folder / "config.yaml",
        roi_size=(8, 16, 16),
        overlap=0.25,
        sw_batch_size=1,
        temporal_context=1,
    )

    with pytest.raises(TemporalContextMismatchError):
        LabelFreePredictor(config_path=config, ckpt_path=ckpt, device="cpu", backend="pytorch")
    predictor = LabelFreePredictor(
        config_path=config, ckpt_path=ckpt, device="cpu", backend="pytorch", temporal_context=1
    )
    assert predictor.in_channels == 3


@pytest.mark.unit
def test_an_epoch_snapshot_predicts_as_the_checkpoint_holding_the_same_weights(tmp_path):
    pytest.importorskip("omegaconf")
    checkpoint = _write_ckpt(tmp_path / "final" / "run_epoch010.ckpt", 0)
    snapshot = _write_ckpt(tmp_path / "snapshot" / "model_epoch010.ckpt", 0, as_snapshot=True)
    config = emit_inference_config(_ARCH, tmp_path / "config.yaml", roi_size=(8, 16, 16), overlap=0.25, sw_batch_size=1)
    volume = (np.random.default_rng(0).random((8, 16, 16)) * 1000).astype(np.uint16)

    def predict(ckpt_path: Path) -> np.ndarray:
        predictor = LabelFreePredictor(config_path=config, ckpt_path=ckpt_path, device="cpu", backend="pytorch")
        return predictor.predict(volume, return_float=True)

    expected = predict(checkpoint)
    assert expected.std() > 0
    np.testing.assert_array_equal(predict(snapshot), expected)


@pytest.mark.unit
def test_an_epoch_snapshot_is_refused_beside_a_config_whose_model_it_does_not_fill(tmp_path):
    """The config asks for residual blocks the snapshot was not trained with: their weights would stay random."""
    pytest.importorskip("omegaconf")
    plain = DynUNet(**{k: v for k, v in _ARCH.items() if k != "_target_"} | {"res_block": False})
    snapshot = tmp_path / "nuclei" / "model_epoch010.ckpt"
    snapshot.parent.mkdir()
    torch.save(checkpoint_backbone_state(plain), str(snapshot))
    config = emit_inference_config(_ARCH, tmp_path / "config.yaml", roi_size=(8, 16, 16), overlap=0.25, sw_batch_size=1)

    with pytest.raises(ValueError, match=r"does not supply \d+ weight\(s\).*conv3.*its own training run"):
        LabelFreePredictor(config_path=config, ckpt_path=snapshot, device="cpu", backend="pytorch")


@pytest.mark.unit
def test_an_epoch_snapshot_without_its_config_is_refused_with_what_to_add(tmp_path):
    """Without the config nothing records its patch size or frame count; built from tensor shapes it would still run."""
    snapshot = _write_ckpt(tmp_path / "nuclei" / "model_epoch010.ckpt", 1, as_snapshot=True)

    with pytest.raises(ValueError, match=r"is an epoch snapshot.*config\.yaml"):
        LabelFreePredictor(config_path=None, ckpt_path=snapshot, device="cpu", backend="pytorch", temporal_context=1)


@pytest.mark.unit
def test_preload_raises_the_mismatch_instead_of_dropping_the_model(tmp_path):
    """A failed build is only logged; a mismatch must not turn into an empty pool and an install hint."""
    _write_ckpt(tmp_path / "labelfree" / "nuclei" / "tc1_epoch001.ckpt", 1)
    settings = LabelFreeSettings(enabled=True, model_dir=tmp_path / "labelfree", backend="pytorch")

    with pytest.raises(TemporalContextMismatchError, match="lf_temporal_context=1"):
        preload_lf_models(settings, devices=[])


# ---------------------------------------------------------------------------
# TensorRT: engines are built, verified and cached for the frame count
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_plan_names_carry_the_frame_count_past_one():
    assert lf_trt_compile._plan_filename(_ROI, "fp16", "nuclei", 4) == lf_trt_compile._plan_filename(
        _ROI, "fp16", "nuclei", 4, 1
    )
    assert "_c3_" in lf_trt_compile._plan_filename(_ROI, "fp16", "nuclei", 4, 3)
    assert "_c" not in lf_trt_compile._plan_filename(_ROI, "fp16", "nuclei", 4).replace("_cell", "")


class _Single(torch.nn.Module):
    def __init__(self, net: torch.nn.Module):
        super().__init__()
        self.net = net

    def forward_single(self, x):
        return self.net(x)


@pytest.mark.unit
def test_trt_verification_feeds_the_model_its_frame_count():
    model = _Single(_dynunet(3))
    ok, stats = lf_trt_compile._verify_trt_engine_3d(
        model, model.net, _ROI, torch.device("cpu"), "fp32", overlap=0.25, sw_batch_size=1, in_channels=3
    )
    assert ok and stats["volume_max_diff"] == 0.0


@pytest.mark.unit
def test_onnx_export_has_one_input_channel_per_frame(tmp_path):
    onnx = pytest.importorskip("onnx")
    path = tmp_path / "lf.onnx"
    lf_trt_compile._export_onnx_3d(_Single(_dynunet(3)), path, _ROI, torch.device("cpu"), "fp32", in_channels=3)
    assert onnx.load(str(path)).graph.input[0].type.tensor_type.shape.dim[1].dim_value == 3


@pytest.mark.unit
def test_compile_builds_verifies_and_records_the_frame_count(tmp_path, monkeypatch):
    import sys
    import types

    calls: dict[str, object] = {}
    monkeypatch.setitem(sys.modules, "tensorrt", types.ModuleType("tensorrt"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(lf_trt_compile, "_free_vram_mb", lambda _d: 5000)
    monkeypatch.setattr(lf_trt_compile, "_should_use_torch_tensorrt", lambda: False)
    monkeypatch.setattr(lf_trt_compile, "_prepare_model_for_export", lambda m: m)
    monkeypatch.setattr(lf_trt_compile, "_export_onnx_3d", lambda *a, **k: calls.update(export=a[5]))

    def build(onnx_path, plan_path, roi, batch, vram_mb):
        calls["plan"] = plan_path.name
        plan_path.parent.mkdir(parents=True, exist_ok=True)
        plan_path.write_bytes(b"plan")

    monkeypatch.setattr(lf_trt_compile, "_build_trt_engine_3d", build)
    monkeypatch.setattr(lf_trt_compile, "LFTRTEngineModule", lambda path, device: "engine")
    monkeypatch.setattr(
        lf_trt_compile,
        "_verify_trt_engine_3d",
        lambda *a, **k: (
            calls.update(verify=k["in_channels"])
            or (
                True,
                {
                    "patch_max_diff": 0.0,
                    "patch_mean_diff": 0.0,
                    "volume_max_diff": 0.0,
                    "volume_mean_diff": 0.0,
                },
            )
        ),
    )

    engine = lf_trt_compile.compile_lf_model_trt(
        _Single(_dynunet(3)), ["nuclei"], {"roi_size": _ROI}, tmp_path, in_channels=3
    )

    assert engine == "engine"
    assert calls["export"] == 3 and calls["verify"] == 3 and "_c3_" in str(calls["plan"])
    meta = json.loads(next(tmp_path.rglob("*_meta.json")).read_text(encoding="utf-8"))
    assert meta["in_channels"] == 3


def _write_engine(folder: Path, in_channels: int) -> Path:
    engines = folder / lf_trt_compile._gpu_cache_subdir(0)
    engines.mkdir(parents=True)
    (engines / "nucleus_fp16.plan").write_bytes(b"plan")
    (engines / "nucleus_fp16_meta.json").write_text(
        json.dumps(
            {
                "engine_version": lf_trt_compile.LF_TRT_ENGINE_VERSION,
                "precision": "fp16",
                "in_channels": in_channels,
                "inference_args": {"roi_size": _ROI},
                "head_names": ["seg"],
            }
        ),
        encoding="utf-8",
    )
    return engines / "nucleus_fp16.plan"


@pytest.mark.unit
def test_an_engine_only_folder_loads_only_an_engine_of_its_frame_count(tmp_path, monkeypatch):
    model_dir = tmp_path / "models" / "nucleus"
    plan = _write_engine(model_dir, 3)
    monkeypatch.setattr(lf_trt_compile, "LFTRTEngineModule", lambda path, _device: path)

    with pytest.raises(TemporalContextMismatchError, match="temporal context 1"):
        LabelFreePredictor(config_path=None, ckpt_path=model_dir, device="cuda:0", backend="tensorrt")
    predictor = LabelFreePredictor(
        config_path=None, ckpt_path=model_dir, device="cuda:0", backend="tensorrt", temporal_context=1
    )
    assert predictor.trt_engine == plan


# ---------------------------------------------------------------------------
# Initializing a temporal-context model from a single-frame checkpoint
# ---------------------------------------------------------------------------


def _inflated(one: torch.nn.Module, temporal_context: int) -> torch.nn.Module:
    n = 2 * temporal_context + 1
    wide = _dynunet(n)
    state = dict(one.state_dict())
    keys = plan_input_inflation(
        {k: tuple(v.shape) for k, v in state.items()}, {k: tuple(v.shape) for k, v in wide.state_dict().items()}, n
    )
    inflate_input_weights(state, keys, temporal_context)
    wide.load_state_dict(state)
    return wide


@pytest.mark.unit
@pytest.mark.parametrize("temporal_context", [1, 2])
def test_an_inflated_model_starts_exactly_at_the_single_frame_model(temporal_context):
    one = _dynunet(1)
    wide = _inflated(one, temporal_context).double()
    one = one.double()
    torch.manual_seed(1)
    centre = torch.randn(1, 1, *_ROI, dtype=torch.float64)
    frames = torch.randn(1, 2 * temporal_context + 1, *_ROI, dtype=torch.float64)
    frames[:, temporal_context] = centre[:, 0]

    with torch.no_grad():
        torch.testing.assert_close(wide(frames), one(centre), rtol=1e-12, atol=1e-12)


@pytest.mark.unit
def test_inflation_widens_only_the_weights_that_read_the_input():
    one, wide = _dynunet(1), _dynunet(3)
    keys = plan_input_inflation(
        {k: tuple(v.shape) for k, v in one.state_dict().items()},
        {k: tuple(v.shape) for k, v in wide.state_dict().items()},
        3,
    )
    # DynUNet registers its input block twice (input_block and skip_layers.downsample alias it).
    assert sorted(keys) == [
        "input_block.conv1.conv.weight",
        "input_block.conv3.conv.weight",
        "skip_layers.downsample.conv1.conv.weight",
        "skip_layers.downsample.conv3.conv.weight",
    ]


@pytest.mark.unit
def test_load_base_weights_inflates_a_single_frame_checkpoint(tmp_path):
    ckpt = _write_ckpt(tmp_path / "one.ckpt", 0)
    wide = _dynunet(3)

    load_base_weights(wide, ckpt, inflate_to=1)

    one = _dynunet(1)
    centre = torch.randn(1, 1, *_ROI)
    frames = torch.cat([torch.randn_like(centre), centre, torch.randn_like(centre)], dim=1)
    with torch.no_grad():
        torch.testing.assert_close(wide.eval()(frames), one(centre), rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# The preprocessing run predicts each timepoint from its own frames
# ---------------------------------------------------------------------------


class _RecordingPredictor:
    def __init__(self):
        self.inputs: dict[int, list[int]] = {}

    def predict(self, stack, return_float=False):
        frames = stack if stack.ndim == 4 else stack[None]
        self.inputs[len(self.inputs)] = [int(f.flat[0]) for f in frames]
        return np.zeros(frames.shape[1:], dtype=np.uint16)


class _Scheduler:
    def __init__(self, *a, **k):
        pass

    def next_device(self):
        return 0

    def acquire(self, dev):
        return nullcontext()


def _run_tiff_dir(
    tmp_path: Path, timepoints, temporal_context: str, tp_range: str = "", name: str = "sample_C0_T{t:04d}.tif"
):
    from bfs2.preprocessing.orchestrator import _process_tiff_directory

    tiff_dir = tmp_path / "input"
    tiff_dir.mkdir()
    for t in timepoints:
        tifffile.imwrite(str(tiff_dir / name.format(t=t)), np.full((2, 4, 4), t, dtype=np.uint16))
    predictor = _RecordingPredictor()
    with (
        patch("bfs2.preprocessing.label_free_prediction.discover_models", return_value=["nuclei"]),
        patch("bfs2.preprocessing.label_free_prediction.preload_lf_models", return_value={"nuclei": {}}),
        patch("bfs2.preprocessing.label_free_prediction.borrow_lf_model", return_value=predictor),
        patch("bfs2.preprocessing.label_free_prediction.return_lf_model"),
        patch("bfs2.utils.gpu_scheduler.GPUDeviceScheduler", _Scheduler),
        patch("bfs2.utils.gpu_scheduler.resolve_gpu_devices", return_value=[0]),
        patch("bfs2.utils.gpu_scheduler.autotune_gpu_slots_per_device", return_value=1),
    ):
        result = _process_tiff_directory(
            tiff_dir=tiff_dir,
            output_dir=tmp_path / "output",
            params={
                "bf_channel_index": "0",
                "channel_count": 1,
                "use_gpu": False,
                "lf_temporal_context": temporal_context,
                "tp_range": tp_range,
            },
            black_reference=False,
            black_reference_mode="offset",
            black_reference_offset=0,
            black_reference_path=None,
            z_attenuation=False,
            z_attenuation_model="",
            denoise=False,
            denoise_model="",
            label_free_enabled=True,
        )
    return result, sorted(predictor.inputs.values())


@pytest.mark.unit
def test_tiff_run_predicts_each_timepoint_from_its_neighbouring_frames(tmp_path):
    result, inputs = _run_tiff_dir(tmp_path, [1, 2, 3], "1")
    assert result["success"] is True, result
    assert inputs == [[1, 1, 2], [1, 2, 3], [2, 3, 3]]


@pytest.mark.unit
def test_tiff_run_without_temporal_context_reads_each_frame_alone(tmp_path):
    result, inputs = _run_tiff_dir(tmp_path, [1, 2, 3], "0")
    assert result["success"] is True, result
    assert inputs == [[1], [2], [3]]


@pytest.mark.unit
def test_tiff_run_keeps_the_context_inside_its_tp_range(tmp_path):
    result, inputs = _run_tiff_dir(tmp_path, [1, 2, 3, 4], "1", tp_range="2-3")
    assert result["success"] is True, result
    assert inputs == [[2, 2, 3], [2, 3, 3]]


@pytest.mark.unit
def test_tiff_run_repeats_a_one_timepoint_window_that_staging_copied_alone(tmp_path):
    """A raw folder is staged with tp_range applied, so the staged scene holds T3 alone: still a timelapse."""
    result, inputs = _run_tiff_dir(tmp_path, range(1, 6), "1", tp_range="3-3", name="pos_tp{t:03d}.tif")
    assert result["success"] is True, result
    assert inputs == [[3, 3, 3]]
    assert [p.name for p in (tmp_path / "output" / "Raw" / "input_S0").iterdir()] == ["input_S0_C0_T0003.tif"]


@pytest.mark.unit
def test_tiff_run_refuses_a_one_timepoint_scene_inside_a_window(tmp_path):
    """Guard: a raw folder of one timepoint is refused with a one-timepoint window, as without one."""
    result, inputs = _run_tiff_dir(tmp_path, [1], "1", tp_range="1-1", name="pos_tp{t:03d}.tif")
    assert result["success"] is False
    assert "is the only timepoint of its series" in result["error"]
    assert inputs == []


@pytest.mark.unit
def test_csv_row_repeats_a_one_timepoint_window_of_its_raw_tiff_folder(tmp_path):
    """A file-list row stages its raw folder (T3 alone) before the TIFF path runs; the count comes from the raw folder."""
    import pandas as pd

    from bfs2.preprocessing.orchestrator import _process_csv_row

    tiff_dir = tmp_path / "input"
    tiff_dir.mkdir()
    for t in range(1, 6):
        tifffile.imwrite(str(tiff_dir / f"pos_tp{t:03d}.tif"), np.full((2, 4, 4), t, dtype=np.uint16))
    predictor = _RecordingPredictor()
    row = pd.Series({"path": str(tiff_dir), "scene_index": 0, "tp_start": 3, "tp_end": 3})
    with (
        patch("bfs2.preprocessing.label_free_prediction.discover_models", return_value=["nuclei"]),
        patch("bfs2.preprocessing.label_free_prediction.preload_lf_models", return_value={"nuclei": {}}),
        patch("bfs2.preprocessing.label_free_prediction.borrow_lf_model", return_value=predictor),
        patch("bfs2.preprocessing.label_free_prediction.return_lf_model"),
        patch("bfs2.utils.gpu_scheduler.GPUDeviceScheduler", _Scheduler),
        patch("bfs2.utils.gpu_scheduler.resolve_gpu_devices", return_value=[0]),
        patch("bfs2.utils.gpu_scheduler.autotune_gpu_slots_per_device", return_value=1),
    ):
        result = _process_csv_row(
            row=row,
            path_col="path",
            output_dir=tmp_path / "output",
            params={"bf_channel_index": "0", "channel_count": 1, "use_gpu": False, "lf_temporal_context": "1"},
            black_reference=False,
            black_reference_mode="offset",
            black_reference_offset=0,
            black_reference_path=None,
            z_attenuation=False,
            z_attenuation_model="",
            denoise=False,
            denoise_model="",
            label_free_enabled=True,
        )
    assert result["success"] is True, result
    assert sorted(predictor.inputs.values()) == [[3, 3, 3]]


@pytest.mark.unit
def test_tiff_run_refuses_a_gap_in_the_series(tmp_path):
    result, inputs = _run_tiff_dir(tmp_path, [1, 3], "1")
    assert result["success"] is False
    assert "needs T2" in result["error"]
    assert inputs == []


# ---------------------------------------------------------------------------
# Training runs (CPU, tiny)
# ---------------------------------------------------------------------------


def _tiny_timelapse_project(root: Path, n_t: int = 4) -> Path:
    (root / "configs").mkdir(parents=True)
    (root / "configs" / "processing_parameters.csv").write_text(
        "Parameter,Value,Stage,Description\nnuclei_channel_index,1,io,n\ncyto_channel_index,0,io,c\n"
        "bf_channel_index,3,io,b\nchannel_count,4,io,c\n"
    )
    rng = np.random.default_rng(0)
    for folder, ch in (("Raw_Crop", 3), ("BROffsetCorrected_AttenuationCorrected_Denoised_Crop", 1)):
        d = root / "preprocessed" / folder / "exp_S1"
        d.mkdir(parents=True)
        for t in range(1, n_t + 1):
            tifffile.imwrite(
                str(d / f"exp_S1_C{ch}_T{t:04d}.tif"), rng.integers(100, 4000, (8, 16, 16), dtype=np.uint16)
            )
    return root


def _train(tmp_path: Path, **overrides):
    from bfs2.cli import BFS2CLI

    kwargs = {
        "project_dirs": str(_tiny_timelapse_project(tmp_path / "proj")),
        "output_dir": str(tmp_path / "out"),
        "model_name": "m",
        "n_epochs": 1,
        "batch_size": 2,
        "gpu": False,
        "seg_eval": False,
        "cnr_gate": False,
        "torch_compile": False,
        "holdout_stems": "T0004",
        "roi_size": "8,16,16",
    }
    kwargs.update(overrides)
    return BFS2CLI().train_labelfree(**kwargs)


@pytest.mark.unit
def test_scratch_training_takes_the_frame_count_asked_for_not_the_borrowed_architecture(tmp_path):
    """--init <k=1 checkpoint> --from-scratch with k = 0 must build a one-channel model."""
    base = _write_ckpt(tmp_path / "tc1.ckpt", 1)
    assert _train(tmp_path, init=str(base), from_scratch=True, temporal_context=0) == 0
    (ckpt,) = (tmp_path / "out" / "training" / "m").glob("m_epoch*.ckpt")
    assert torch.load(str(ckpt), weights_only=True)["hyper_parameters"]["backbone"]["in_channels"] == 1


@pytest.mark.unit
@pytest.mark.timeout(120)
def test_a_stack_that_fails_to_load_in_the_prefetch_worker_stops_training(tmp_path, monkeypatch):
    """The worker used to die silently and leave the training thread waiting on the queue forever."""
    import bfs2.training.labelfree_trainer as trainer

    real = trainer._load_volume

    def flaky(path):
        if Path(path).name == "exp_S1_C3_T0003.tif":
            raise OSError("disk went away")
        return real(path)

    monkeypatch.setattr(trainer, "_load_volume", flaky)
    base = _write_ckpt(tmp_path / "one.ckpt", 0)
    with pytest.raises(SystemExit) as err:  # the CLI reports the failed run and exits non-zero
        _train(tmp_path, init=str(base), temporal_context=1, cache_normalized_stacks=False)
    assert err.value.code == 1


@pytest.mark.unit
def test_temporal_context_refuses_a_backbone_without_in_channels(tmp_path, caplog):
    """A HieraMAE-style backbone takes input_channels; the run says so instead of failing in instantiate."""
    base = tmp_path / "hiera.ckpt"
    torch.save(
        {"state_dict": {}, "hyper_parameters": {"backbone": {"_target_": "cyto_dl.nn.vits.mae.HieraMAE"}}},
        str(base),
    )
    with pytest.raises(SystemExit):
        _train(tmp_path, init=str(base), from_scratch=True, temporal_context=1)
    assert "has no in_channels parameter" in caplog.text


@pytest.mark.unit
def test_crop_preview_builds_only_the_compartments_the_run_predicts(tmp_path, monkeypatch):
    """A cell model trained with another temporal context must not stop a nuclei-only preview."""
    from bfs2.preprocessing import label_free_prediction as lfp
    from bfs2.preprocessing.label_free_prediction import LabelFreeConfig
    from bfs2.ui.streamlit_app.pages import load_data

    built: list[str] = []

    class _Predictor:
        device = "cpu"

        def __init__(self, ckpt_path, **_kw):
            built.append(Path(ckpt_path).parent.name)

        def predict(self, vol):
            return vol

    configs = {n: LabelFreeConfig(config_path=None, ckpt_path=tmp_path / n / "x.ckpt") for n in ("nuclei", "cell")}
    monkeypatch.setattr(lfp, "discover_models", lambda *_a, **_k: configs)
    monkeypatch.setattr(lfp, "LabelFreePredictor", _Predictor)
    monkeypatch.setattr(load_data, "_lf_predictor_cache", {})
    monkeypatch.setattr(load_data, "_lf_prediction_cache", {})
    params = {"bf_channel_index": "3", "lf_models_to_run": "nuclei", "label_free_model_dir": str(tmp_path)}

    out = load_data._run_lf_prediction_cached("x.nd2", 0, 0, params, zstack_loader=lambda *_a: np.zeros((2, 4, 4)))

    assert built == ["nuclei"]
    assert list(out) == ["nuclei"]
