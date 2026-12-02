"""TensorRT is on by default for every inference path, and falls back to PyTorch cleanly.

The default is decided in many places: the registry row, the typed requests, the params
adapter's and the CLI's fallback for a missing row, the API's getattr fallbacks, the
orchestrators' reads, the GUI widgets and the configuration schema. A run's backend must
not depend on which of them it went through.
"""

from __future__ import annotations

import ast
import dataclasses
import inspect
import logging
import sys
import types
from pathlib import Path

import pytest

import bfs2
from bfs2.config._default_params import DEFAULT_PARAMS

pytestmark = pytest.mark.unit

ON_VALUE = {"use_tensorrt": True, "backend": "tensorrt"}


def _trt_family() -> dict[str, object]:
    """Every registry row that switches a model's inference onto TensorRT, with its ON value."""
    family: dict[str, object] = {}
    for row in DEFAULT_PARAMS:
        name = str(row["Parameter"])
        if name.endswith("_use_tensorrt"):
            family[name] = True
        elif name.endswith("_backend") and "tensorrt" in str(row["Description"]).lower():
            family[name] = "tensorrt"
    return family


def _is_on(value: object, on: object) -> bool:
    if on is True:
        return str(value).strip().lower() == "true"
    return value == on


def test_tensorrt_is_the_default_in_the_registry_and_every_typed_contract(tmp_path):
    from bfs2.adapters.params_adapter import params_to_preprocess_request, params_to_segmentation_request
    from bfs2.config.parameter_schema import BFS2Configuration
    from bfs2.preprocessing import orchestrator as preprocessing_orchestrator
    from bfs2.training.labelfree_project import SegEvalConfig
    from bfs2.types import PreprocessRequest, SegmentationRequest

    # A new TensorRT toggle must be added to the checks below, not silently skipped by them.
    assert set(_trt_family()) == {"seg_use_tensorrt", "denoise_use_tensorrt", "label_free_backend"}
    registry = {str(r["Parameter"]): r["Value"] for r in DEFAULT_PARAMS}
    for name, on in _trt_family().items():
        assert _is_on(registry[name], on), name

    # The configuration schema carries every family key it declares at the ON value.
    config = BFS2Configuration()
    for section in dataclasses.fields(config):
        sub = getattr(config, section.name)
        for name, on in _trt_family().items():
            if dataclasses.is_dataclass(sub) and hasattr(sub, name):
                assert _is_on(getattr(sub, name), on), f"{section.name}.{name}"

    # Bare requests, and requests adapted from a CSV with no TensorRT rows at all.
    assert SegmentationRequest(output_dir=tmp_path).use_tensorrt is True
    assert PreprocessRequest(input_path=tmp_path, output_dir=tmp_path).label_free_backend == "tensorrt"
    seg = params_to_segmentation_request({"voxel_xy_um": "0.145", "voxel_z_um": "0.145"}, tmp_path, tmp_path, "C1")
    assert seg.use_tensorrt is True
    pre = params_to_preprocess_request({}, input_path=tmp_path, output_dir=tmp_path)
    assert pre.label_free_backend == "tensorrt"

    # The label-free orchestrator entry points default to the same backend.
    for fn in vars(preprocessing_orchestrator).values():
        if inspect.isfunction(fn) and "label_free_backend" in inspect.signature(fn).parameters:
            assert inspect.signature(fn).parameters["label_free_backend"].default == "tensorrt", fn.__name__
    assert SegEvalConfig.__dataclass_fields__["use_tensorrt"].default is True


def test_every_literal_fallback_for_a_trt_key_is_the_on_value():
    """Scan the package for reads of a family key (or the request field) with a literal default.

    Covers ``params.get(key, d)``, ``get_param(params, key, d)``, ``_get_param(...)``,
    ``optional_param_bool(key, default=d)``, ``getattr(request, "use_tensorrt", d)`` and the GUI
    widgets' ``sm.checkbox(label, key, default=d)``: a missing CSV row or field must mean ON on
    every path, not only the ones a hand-written list remembered.
    """
    family = _trt_family()
    keys = {**family, "use_tensorrt": True}
    violations: list[str] = []
    seen: set[str] = set()
    root = Path(bfs2.__file__).parent
    for path in sorted(root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            for i, arg in enumerate(node.args):
                if not (isinstance(arg, ast.Constant) and arg.value in keys):
                    continue
                key = arg.value
                default = node.args[i + 1] if i + 1 < len(node.args) else None
                default = next((k.value for k in node.keywords if k.arg == "default"), default)
                if not isinstance(default, ast.Constant):
                    continue
                seen.add(key)
                if not _is_on(default.value, keys[key]):
                    violations.append(f"{path.relative_to(root.parent)}:{node.lineno} {key} -> {default.value!r}")
    assert not violations, "TensorRT key read with an OFF default:\n" + "\n".join(violations)
    # The scan must actually find the reads it guards, or it passes vacuously.
    assert set(family) <= seen


def _fake_trt_module(monkeypatch, calls: list) -> None:
    fake = types.ModuleType("bfs2.segmentation.trt_compile")

    def _compile(model, **kwargs):
        calls.append(kwargs)
        return model

    fake.compile_model_trt = _compile  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "bfs2.segmentation.trt_compile", fake)


def test_a_csv_without_the_row_builds_the_segmentation_engine(monkeypatch):
    import bfs2.segmentation.orchestrator as orch

    calls: list = []
    _fake_trt_module(monkeypatch, calls)

    class _CudaModel:
        device = types.SimpleNamespace(type="cuda")

    model = _CudaModel()
    assert orch._maybe_compile_model(model, {}, device_id=0, cache_dir=Path("x")) is model
    assert len(calls) == 1


def test_a_cpu_segmentation_model_skips_tensorrt_with_an_info_note(monkeypatch, caplog):
    import bfs2.segmentation.orchestrator as orch

    calls: list = []
    _fake_trt_module(monkeypatch, calls)

    class _CpuModel:
        device = types.SimpleNamespace(type="cpu")

    model = _CpuModel()
    with caplog.at_level(logging.INFO, logger=orch.logger.name):
        assert orch._maybe_compile_model(model, {}, device_id=0, cache_dir=Path("x"), model_name="cpdino") is model
    assert calls == []  # no engine is built for a model whose inputs stay on the CPU
    notes = [r for r in caplog.records if "TensorRT needs a CUDA device" in r.getMessage()]
    assert len(notes) == 1 and notes[0].levelno == logging.INFO


def test_without_tensorrt_the_segmentation_model_runs_unchanged_and_says_why_once(monkeypatch, caplog):
    pytest.importorskip("torch", reason="trt_compile imports torch at module load")
    from bfs2.segmentation import trt_compile

    monkeypatch.setitem(sys.modules, "tensorrt", None)  # import tensorrt -> ImportError
    monkeypatch.setattr(trt_compile, "_unavailable_reasons_logged", set(), raising=False)

    class _Model:
        net = object()
        backbone = "dino_vitl"

    model = _Model()
    with caplog.at_level(logging.WARNING, logger=trt_compile.logger.name):
        for _ in range(3):  # one call per model instance: every slot on every GPU
            assert trt_compile.compile_model_trt(model, cache_dir=Path("x")) is model
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    # The real exception, not a guess at its cause.
    assert "cannot import tensorrt (ModuleNotFoundError: import of tensorrt halted" in warnings[0]
    assert "running on PyTorch" in warnings[0]


def test_a_cpu_label_free_predictor_uses_pytorch_without_building_an_engine(monkeypatch, tmp_path, caplog):
    torch = pytest.importorskip("torch", reason="label_free_prediction imports torch at module load")
    pytest.importorskip("monai")
    from monai.networks.nets.dynunet import DynUNet

    from bfs2.preprocessing import label_free_prediction as lfp
    from bfs2.preprocessing import lf_trt_compile

    cfg = {
        "spatial_dims": 3,
        "in_channels": 1,
        "out_channels": 1,
        "kernel_size": [3, 3, 3],
        "strides": [1, 2, 2],
        "upsample_kernel_size": [2, 2],
    }
    backbone = DynUNet(**cfg)
    ckpt = tmp_path / "model" / "model.ckpt"
    ckpt.parent.mkdir()
    torch.save(
        {
            "state_dict": {f"backbone.{k}": v for k, v in backbone.state_dict().items()},
            "hyper_parameters": {
                "backbone": {"_target_": "monai.networks.nets.DynUNet", **cfg},
                "inference_args": {"roi_size": [8, 16, 16]},
            },
        },
        ckpt,
    )

    def _no_engine(**_kwargs):
        raise AssertionError("a TensorRT engine was requested for a CPU predictor")

    monkeypatch.setattr(lf_trt_compile, "compile_lf_model_trt", _no_engine)
    with caplog.at_level(logging.INFO, logger=lfp.logger.name):
        predictor = lfp.LabelFreePredictor(config_path=None, ckpt_path=ckpt, device="cpu", backend="tensorrt")
    assert predictor.backend == "pytorch" and predictor.trt_engine is None
    assert any("TensorRT needs a CUDA device" in r.getMessage() for r in caplog.records)
    out = predictor.predict(lfp.np.random.default_rng(0).random((8, 16, 16)).astype("float32"))
    assert out.shape == (8, 16, 16)


def test_the_standalone_label_free_widget_defaults_to_tensorrt(tmp_path):
    """``label_free_ui`` (exported for embedding) offers the same default backend as the registry."""
    pytest.importorskip("torch", reason="label_free_prediction imports torch at module load")
    from streamlit.testing.v1 import AppTest

    model = tmp_path / "nuclei"
    model.mkdir()
    (model / "config.yaml").write_text("model: {}\n", encoding="utf-8")
    (model / "model.ckpt").write_bytes(b"")

    def _app(model_dir: str) -> None:
        import streamlit as st

        from bfs2.preprocessing.label_free_prediction import label_free_ui

        st.session_state["lf_backend"] = label_free_ui(model_dir).backend

    at = AppTest.from_function(_app, args=(str(tmp_path),))
    at.run()
    at.checkbox[0].check().run()
    assert not at.exception
    assert at.radio[0].value == "TensorRT"
    assert at.session_state["lf_backend"] == "tensorrt"
