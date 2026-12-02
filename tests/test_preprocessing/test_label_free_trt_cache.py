"""Where LabelFreePredictor looks for, and saves, TensorRT engines.

Saving, the cache-only lookup and the compile call must all resolve the same folder
(``bfs2.utils.trt_cache.label_free_trt_cache_dir``): next to the checkpoint by default,
under ``$BFS2_TRT_CACHE_DIR/labelfree/<key>`` when that is set. An engine-only model
folder (no checkpoint) can only use the engines inside it.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch", reason="Requires PyTorch")

from bfs2.preprocessing import lf_trt_compile  # noqa: E402
from bfs2.preprocessing.label_free_prediction import LabelFreePredictor  # noqa: E402
from bfs2.utils.trt_cache import TRT_CACHE_DIR_ENV, weights_cache_key  # noqa: E402

_SMALL_DYNUNET = {
    "_target_": "monai.networks.nets.DynUNet",
    "spatial_dims": 3,
    "in_channels": 1,
    "out_channels": 1,
    "strides": [1, 2, 2],
    "kernel_size": [3, 3, 3],
    "upsample_kernel_size": [2, 2],
    "res_block": True,
}


@pytest.fixture(params=["unset", "set"])
def cache_mode(request, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> str:
    if request.param == "set":
        monkeypatch.setenv(TRT_CACHE_DIR_ENV, str(tmp_path / "shared_cache"))
    else:
        monkeypatch.delenv(TRT_CACHE_DIR_ENV, raising=False)
    return request.param


def _write_engine(folder: Path, precision: str) -> Path:
    engines = folder / lf_trt_compile._gpu_cache_subdir(0)
    engines.mkdir(parents=True)
    (engines / "nucleus_fp16.plan").write_bytes(b"plan")
    (engines / "nucleus_fp16_meta.json").write_text(
        json.dumps(
            {
                "engine_version": lf_trt_compile.LF_TRT_ENGINE_VERSION,
                "precision": precision,
                "inference_args": {"roi_size": [8, 16, 16]},
                "head_names": ["seg"],
            }
        ),
        encoding="utf-8",
    )
    return engines / "nucleus_fp16.plan"


@pytest.mark.unit
def test_engine_only_folder_loads_its_own_engine(cache_mode, tmp_path, monkeypatch):
    model_dir = tmp_path / "models" / "nucleus"
    plan = _write_engine(model_dir, "fp16")
    loaded: list[Path] = []
    monkeypatch.setattr(lf_trt_compile, "LFTRTEngineModule", lambda path, _device: loaded.append(path) or "engine")

    predictor = LabelFreePredictor(config_path=None, ckpt_path=model_dir, device="cpu", backend="tensorrt")

    assert loaded == [plan]
    assert predictor.trt_engine == "engine"
    assert predictor.head_names == ["seg"]


@pytest.mark.unit
def test_engine_only_folder_without_a_matching_engine_says_so(cache_mode, tmp_path):
    """It used to hand the FOLDER to torch.load as a checkpoint and fail with an OS error."""
    model_dir = tmp_path / "models" / "nucleus"
    _write_engine(model_dir, "fp32")

    with pytest.raises(FileNotFoundError, match="has no checkpoint and no usable TensorRT engine"):
        LabelFreePredictor(
            config_path=None, ckpt_path=model_dir, device="cpu", backend="tensorrt", trt_precision="fp16"
        )


@pytest.mark.unit
def test_checkpoint_file_compiles_into_the_resolved_cache_folder(cache_mode, tmp_path, monkeypatch):
    """No config.yaml: the engine is built or loaded through compile_lf_model_trt, in the
    shared folder when BFS2_TRT_CACHE_DIR is set and beside the checkpoint when not."""
    pytest.importorskip("monai")
    from monai.networks.nets.dynunet import DynUNet

    kwargs = {k: v for k, v in _SMALL_DYNUNET.items() if k != "_target_"}
    ckpt = tmp_path / "models" / "nucleus" / "epoch_090.ckpt"
    ckpt.parent.mkdir(parents=True)
    torch.save(
        {
            "state_dict": {f"backbone.{k}": v for k, v in DynUNet(**kwargs).state_dict().items()},
            "hyper_parameters": {"backbone": dict(_SMALL_DYNUNET), "inference_args": {"roi_size": [8, 16, 16]}},
        },
        str(ckpt),
    )
    compiled_into: list[Path] = []

    def fake_compile(**kwargs):
        compiled_into.append(kwargs["cache_dir"])
        return None  # no engine: the predictor falls back to PyTorch

    monkeypatch.setattr(lf_trt_compile, "compile_lf_model_trt", fake_compile)

    LabelFreePredictor(config_path=None, ckpt_path=ckpt, device="cpu", backend="tensorrt")

    if cache_mode == "set":
        expected = tmp_path / "shared_cache" / "labelfree" / weights_cache_key(ckpt)
    else:
        expected = ckpt.parent
    assert compiled_into == [expected]
