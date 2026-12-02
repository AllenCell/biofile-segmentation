"""Tests for label-free request wiring and batch success honesty (Issue #234)."""

from __future__ import annotations

import types

import pytest

from bfs2.preprocessing.label_free_selection import _derive_dynunet_config_from_ckpt
from bfs2.preprocessing.orchestrator import _batch_success, _skipped_enabled_stages
from bfs2.ui.streamlit_app.pages.preprocessing import (
    _resolve_local_raw_tif,
    build_label_free_request_kwargs,
)


@pytest.mark.unit
def test_build_label_free_request_kwargs_uses_configured_model_dir():
    """Issue #234: a user-configured label_free_model_dir must reach the request."""
    params = {
        "label_free_enabled": "true",
        "label_free_backend": "pytorch",  # not the default, so the mapping is what is tested
        "label_free_model_dir": "/data/custom/labelfree_models",
        "lf_model_variant": "v2",
    }

    kwargs = build_label_free_request_kwargs(params)

    assert kwargs["label_free_model_dir"] == "/data/custom/labelfree_models"
    assert kwargs["label_free_enabled"] is True
    assert kwargs["label_free_backend"] == "pytorch"
    assert kwargs["label_free_model_variant"] == "v2"


@pytest.mark.unit
def test_build_label_free_request_kwargs_defaults_when_unset():
    """Falls back to the request default model dir when params omit it."""
    kwargs = build_label_free_request_kwargs({})

    assert kwargs["label_free_model_dir"] == "models/labelfree"
    assert kwargs["label_free_enabled"] is False
    assert kwargs["label_free_backend"] == "tensorrt"
    assert kwargs["label_free_model_variant"] == ""


@pytest.mark.unit
def test_skipped_enabled_stages_flags_skipped_label_free():
    """Issue #234: an enabled LF stage that never ran is reported as skipped."""
    expected = ["extraction", "label_free_prediction"]
    stages_run = ["extraction"]

    skipped = _skipped_enabled_stages(expected, stages_run)

    assert skipped == ["label_free_prediction"]


@pytest.mark.unit
def test_skipped_enabled_stages_empty_when_all_ran():
    """No skipped stages when every enabled stage executed."""
    expected = ["extraction", "z_attenuation", "label_free_prediction"]
    stages_run = ["extraction", "z_attenuation", "label_free_prediction"]

    assert _skipped_enabled_stages(expected, stages_run) == []


@pytest.mark.unit
def test_batch_success_false_when_enabled_label_free_skipped():
    """Issue #234: enabling label-free but never running it -> success=False."""
    success, skipped = _batch_success(["extraction"], label_free_enabled=True, stages_run=["extraction"])

    assert success is False
    assert skipped == ["label_free_prediction"]


@pytest.mark.unit
def test_batch_success_true_when_all_enabled_stages_ran():
    """All enabled stages ran (label-free off) -> success=True, nothing skipped."""
    success, skipped = _batch_success(
        ["extraction", "z_attenuation"], label_free_enabled=False, stages_run=["extraction", "z_attenuation"]
    )

    assert success is True
    assert skipped == []


# ---------------------------------------------------------------------------
# Tests for _resolve_local_raw_tif (Generate Float Stats Raw-folder resolution)
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_resolve_local_raw_tif_finds_in_raw_crop(tmp_path):
    """Cropped projects write to Raw_Crop; the resolver must find it there."""
    stem = "exp_20260501_5"
    scene_dir = tmp_path / "Raw_Crop" / f"{stem}_S0"
    scene_dir.mkdir(parents=True)
    tif = scene_dir / f"{stem}_S0_C3_T0001.tif"
    tif.write_bytes(b"x")

    result = _resolve_local_raw_tif(tmp_path, "_Crop", stem, scene=0, bf_channel=3, timepoint=1)
    assert result == tif


@pytest.mark.unit
def test_resolve_local_raw_tif_finds_plain_raw(tmp_path):
    stem = "exp"
    scene_dir = tmp_path / "Raw" / f"{stem}_S2"
    scene_dir.mkdir(parents=True)
    tif = scene_dir / f"{stem}_S2_C0_T0005.tif"
    tif.write_bytes(b"x")

    result = _resolve_local_raw_tif(tmp_path, "", stem, scene=2, bf_channel=0, timepoint=5)
    assert result == tif


@pytest.mark.unit
def test_resolve_local_raw_tif_tolerates_ome_tif(tmp_path):
    stem = "exp"
    scene_dir = tmp_path / "Raw" / f"{stem}_S0"
    scene_dir.mkdir(parents=True)
    tif = scene_dir / f"{stem}_S0_C1_T0001.ome.tif"
    tif.write_bytes(b"x")

    result = _resolve_local_raw_tif(tmp_path, "", stem, scene=0, bf_channel=1, timepoint=1)
    assert result == tif


@pytest.mark.unit
def test_resolve_local_raw_tif_returns_none_when_absent(tmp_path):
    (tmp_path / "Raw").mkdir()
    result = _resolve_local_raw_tif(tmp_path, "", "exp", scene=0, bf_channel=3, timepoint=1)
    assert result is None


@pytest.mark.unit
def test_resolve_local_raw_tif_ignores_other_channel(tmp_path):
    """A tif for a different channel must not be returned."""
    stem = "exp"
    scene_dir = tmp_path / "Raw" / f"{stem}_S0"
    scene_dir.mkdir(parents=True)
    (scene_dir / f"{stem}_S0_C0_T0001.tif").write_bytes(b"x")

    result = _resolve_local_raw_tif(tmp_path, "", stem, scene=0, bf_channel=3, timepoint=1)
    assert result is None


# ---------------------------------------------------------------------------
# Tests for params_adapter label_free_model_dir resolution (Issue #712)
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_params_adapter_lf_model_dir_falls_back_to_cwd(tmp_path, monkeypatch):
    """When label_free_model_dir is relative and output_dir has no models,
    adapter should fall back to CWD (the BFS install dir in Streamlit runs)."""
    import bfs2.adapters.params_adapter as adapter

    # CWD has the models, output_dir does not
    models_dir = tmp_path / "models" / "labelfree"
    models_dir.mkdir(parents=True)
    monkeypatch.chdir(tmp_path)

    output_dir = tmp_path / "project_root"
    output_dir.mkdir()

    params = {
        "label_free_model_dir": "models/labelfree",
        "label_free_enabled": "false",
    }
    req = adapter.params_to_preprocess_request(
        params,
        input_path=tmp_path / "fake.nd2",
        output_dir=output_dir,
        project_root=output_dir,
        scenes=[0],
    )
    assert req.label_free_model_dir == str(models_dir)


@pytest.mark.unit
def test_params_adapter_lf_model_dir_prefers_output_dir(tmp_path, monkeypatch):
    """When label_free_model_dir is relative and output_dir DOES have models,
    adapter should use output_dir (standard project-local layout)."""
    import bfs2.adapters.params_adapter as adapter

    output_dir = tmp_path / "project_root"
    models_dir = output_dir / "models" / "labelfree"
    models_dir.mkdir(parents=True)

    # CWD has models too — output_dir wins
    cwd_dir = tmp_path / "cwd"
    cwd_dir.mkdir()
    (cwd_dir / "models" / "labelfree").mkdir(parents=True)
    monkeypatch.chdir(cwd_dir)

    params = {
        "label_free_model_dir": "models/labelfree",
        "label_free_enabled": "false",
    }
    req = adapter.params_to_preprocess_request(
        params,
        input_path=tmp_path / "fake.nd2",
        output_dir=output_dir,
        project_root=output_dir,
        scenes=[0],
    )
    assert req.label_free_model_dir == str(models_dir)


# ---------------------------------------------------------------------------
# Tests for CSV-batch label-free scene filtering (Issue #711)
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_csv_batch_lf_scene_filter_only_processes_selected_scenes(tmp_path):
    """Label-free in CSV batch mode must only process scenes from the selected CSV rows.

    Before the fix, _process_csv_batch's label-free stage called:
        scene_subdirs = sorted(d for d in raw_input_dir.iterdir() if d.is_dir())
    which ignored scene selection and ran label-free on every extracted scene.
    These call the production helpers used by _process_csv_batch, so an
    orchestrator regression fails here too.
    """
    import pandas as pd

    from bfs2.preprocessing.orchestrator import _filter_scene_subdirs, _lf_selected_scene_names

    raw_dir = tmp_path / "Raw"
    for scene_idx in [0, 1, 2]:
        (raw_dir / f"MyFile_S{scene_idx}").mkdir(parents=True)

    # Simulate df already filtered to selected rows (only scene 1 selected)
    df = pd.DataFrame({"path": ["MyFile.nd2"], "scene_index": [1]})

    scene_subdirs = _filter_scene_subdirs(raw_dir, _lf_selected_scene_names(df, "path"))

    assert len(scene_subdirs) == 1
    assert scene_subdirs[0].name == "MyFile_S1"


@pytest.mark.unit
def test_csv_batch_lf_scene_filter_falls_back_to_all_when_no_scene_index(tmp_path):
    """When df has no scene_index column, all scene dirs are processed."""
    import pandas as pd

    from bfs2.preprocessing.orchestrator import _filter_scene_subdirs, _lf_selected_scene_names

    raw_dir = tmp_path / "Raw"
    for scene_idx in [0, 1]:
        (raw_dir / f"MyFile_S{scene_idx}").mkdir(parents=True)

    df = pd.DataFrame({"path": ["MyFile.nd2", "MyFile.nd2"]})

    scene_subdirs = _filter_scene_subdirs(raw_dir, _lf_selected_scene_names(df, "path"))

    assert len(scene_subdirs) == 2


# ---------------------------------------------------------------------------
# Tests for _derive_dynunet_config_from_ckpt (ckpt-only model auto-derive)
# ---------------------------------------------------------------------------


def _fake_weight(shape: tuple) -> types.SimpleNamespace:
    """Minimal tensor stub with .shape and .ndim for the derive helper."""
    ns = types.SimpleNamespace()
    ns.shape = shape
    ns.ndim = len(shape)
    return ns


def _make_dynunet_state_dict(
    in_channels: int = 1,
    out_channels: int = 1,
    n_downsamples: int = 3,
    spatial_dims: int = 3,
    res_block: bool = True,
) -> dict:
    """Build a minimal state_dict with the key/shape structure DynUNet produces."""
    sd: dict = {}
    kernel = (3,) * spatial_dims
    upsample_kernel = (2,) * spatial_dims
    filters = [min(2**i * 32, 320) for i in range(n_downsamples + 2)]

    sd["backbone.input_block.conv1.conv.weight"] = _fake_weight((filters[0], in_channels) + kernel)
    if res_block:
        sd["backbone.input_block.conv3.conv.weight"] = _fake_weight((filters[0], in_channels) + (1,) * spatial_dims)
    for i in range(n_downsamples):
        sd[f"backbone.downsamples.{i}.conv1.conv.weight"] = _fake_weight((filters[i + 1], filters[i]) + kernel)
    for i in range(n_downsamples + 1):
        sd[f"backbone.upsamples.{i}.transp_conv.conv.weight"] = _fake_weight(
            (filters[n_downsamples + 1 - i], filters[n_downsamples - i]) + upsample_kernel
        )
    sd["backbone.output_block.conv.conv.weight"] = _fake_weight((out_channels, filters[0]) + (1,) * spatial_dims)
    return sd


@pytest.mark.unit
def test_derive_dynunet_config_from_ckpt_standard():
    """Standard 3-downsample Nikon model config is correctly derived."""
    sd = _make_dynunet_state_dict(in_channels=1, out_channels=1, n_downsamples=3)
    cfg = _derive_dynunet_config_from_ckpt(sd)

    assert cfg["spatial_dims"] == 3
    assert cfg["in_channels"] == 1
    assert cfg["out_channels"] == 1
    assert cfg["strides"] == [1, 2, 2, 2, 2]
    assert cfg["kernel_size"] == [3, 3, 3, 3, 3]
    assert cfg["upsample_kernel_size"] == [2, 2, 2, 2]
    assert cfg["res_block"] is True
    assert cfg["dropout"] == 0.0


@pytest.mark.unit
def test_derive_dynunet_config_from_ckpt_no_res_block():
    """A non-residual backbone (no conv3 shortcut) sets res_block=False."""
    sd = _make_dynunet_state_dict(res_block=False)
    cfg = _derive_dynunet_config_from_ckpt(sd)
    assert cfg["res_block"] is False


@pytest.mark.unit
def test_derive_dynunet_config_from_ckpt_multichannel():
    """in_channels and out_channels are read directly from weight shapes."""
    sd = _make_dynunet_state_dict(in_channels=3, out_channels=2)
    cfg = _derive_dynunet_config_from_ckpt(sd)
    assert cfg["in_channels"] == 3
    assert cfg["out_channels"] == 2
