"""Tests for BFS2 standalone CLI parity modes."""

from __future__ import annotations

import csv

import pytest


@pytest.mark.unit
def test_pipeline_params_csv_single_file_delegates_to_batch_engine(monkeypatch, tmp_path):
    """`bfs pipeline --params-csv ... --input-path ...` must use _run_batch_pipeline."""
    from bfs2 import cli_parity
    from bfs2.cli_entry import BFS2Console

    monkeypatch.setattr(
        cli_parity,
        "load_params_csv",
        lambda _path: {
            "project_root": str(tmp_path / "project_from_csv"),
            "raw": "/stale/input.nd2",
            "ch0_name": "H2B",
            "cp3_env_path": "/envs/bfs2-cp3",
            "blackref_mode": "image",
        },
    )

    cli = BFS2Console()
    captured: dict = {}

    def fake_run_batch_pipeline(**kwargs):
        captured.update(kwargs)
        return {"success": True}

    cli._run_batch_pipeline = fake_run_batch_pipeline  # type: ignore[method-assign]

    exit_code = cli.pipeline(
        input_path=str(tmp_path / "input.nd2"),
        params_csv=str(tmp_path / "project" / "configs" / "processing_parameters.csv"),
        stages="preprocess,segment,features,track",
        output_dir="project",
        gpu=False,
        verbose=True,
    )

    assert exit_code == 0
    assert captured["input_path"] == str(tmp_path / "input.nd2")
    assert captured["stages"] == ["preprocess", "segment", "features", "track"]
    assert captured["gpu"] is False
    assert captured["verbose"] is True
    assert captured["params"]["ch0_name"] == "H2B"
    assert captured["params"]["cp3_env_path"] == "/envs/bfs2-cp3"
    assert captured["params"]["blackref_mode"] == "image"
    assert captured["output_dir"] == str((tmp_path / "project_from_csv").resolve())


@pytest.mark.unit
def test_stage_params_csv_dataset_delegates_to_batch(monkeypatch, tmp_path):
    """A saved file-list CSV should route stage commands through `batch`."""
    from bfs2 import cli_parity
    from bfs2.cli_entry import BFS2Console

    params_csv = tmp_path / "processing_parameters.csv"
    dataset_csv = tmp_path / "file_list.csv"
    monkeypatch.setattr(
        cli_parity,
        "load_params_csv",
        lambda _path: {
            "project_root": str(tmp_path / "project"),
            "input_mode": "CSV File of Paths",
            "file_list_csv": str(dataset_csv),
            "raw": str(dataset_csv),
        },
    )

    cli = BFS2Console()
    captured: dict = {}

    def fake_batch(**kwargs):
        captured.update(kwargs)
        return 0

    cli.batch = fake_batch  # type: ignore[method-assign]

    exit_code = cli.segment(
        params_csv=str(params_csv),
        output_dir="project",
        gpu=True,
    )

    assert exit_code == 0
    assert captured["params_csv"] == str(params_csv)
    assert captured["dataset_csv"] == str(dataset_csv)
    assert captured["stages"] == "segment"
    assert captured["output_dir"] == str((tmp_path / "project").resolve())
    assert captured["gpu"] is True


@pytest.mark.unit
def test_explicit_input_path_overrides_saved_file_list(monkeypatch, tmp_path):
    """A one-off input path should not be hijacked by stale file_list_csv in params."""
    from bfs2 import cli_parity
    from bfs2.cli_entry import BFS2Console

    params_csv = tmp_path / "processing_parameters.csv"
    dataset_csv = tmp_path / "saved_file_list.csv"
    explicit_input = tmp_path / "single_file.nd2"

    monkeypatch.setattr(
        cli_parity,
        "load_params_csv",
        lambda _path: {
            "project_root": str(tmp_path / "project"),
            "input_mode": "CSV File of Paths",
            "file_list_csv": str(dataset_csv),
            "raw": str(dataset_csv),
            "blackref_mode": "image",
        },
    )

    cli = BFS2Console()
    captured: dict = {}

    def fake_run_batch_pipeline(**kwargs):
        captured.update(kwargs)
        return {"success": True}

    def unexpected_batch(**_kwargs):  # pragma: no cover - only reached on regression
        raise AssertionError("explicit --input-path should bypass saved file_list_csv")

    cli._run_batch_pipeline = fake_run_batch_pipeline  # type: ignore[method-assign]
    cli.batch = unexpected_batch  # type: ignore[method-assign]

    exit_code = cli.pipeline(
        params_csv=str(params_csv),
        input_path=str(explicit_input),
        output_dir="project",
        stages="segment",
    )

    assert exit_code == 0
    assert captured["input_path"] == str(explicit_input)
    assert captured["stages"] == ["segment"]
    assert captured["params"]["raw"] == str(explicit_input)
    assert captured["params"]["input_mode"] == "Single Path"
    assert captured["params"]["blackref_mode"] == "image"


@pytest.mark.unit
def test_explicit_dataset_csv_forces_batch(monkeypatch, tmp_path):
    """Explicit --dataset-csv should take precedence over --input-path."""
    from bfs2 import cli_parity
    from bfs2.cli_entry import BFS2Console

    params_csv = tmp_path / "processing_parameters.csv"
    explicit_input = tmp_path / "single_file.nd2"
    explicit_dataset = tmp_path / "explicit_file_list.csv"

    monkeypatch.setattr(
        cli_parity,
        "load_params_csv",
        lambda _path: {
            "project_root": str(tmp_path / "project"),
            "raw": str(explicit_input),
        },
    )

    cli = BFS2Console()
    captured: dict = {}

    def fake_batch(**kwargs):
        captured.update(kwargs)
        return 0

    cli.batch = fake_batch  # type: ignore[method-assign]

    exit_code = cli.pipeline(
        params_csv=str(params_csv),
        input_path=str(explicit_input),
        dataset_csv=str(explicit_dataset),
        output_dir="project",
        stages="preprocess,segment",
    )

    assert exit_code == 0
    assert captured["dataset_csv"] == str(explicit_dataset)
    assert captured["stages"] == "preprocess,segment"


@pytest.mark.unit
def test_postprocess_params_csv_delegates_to_batch_engine(monkeypatch, tmp_path):
    """`bfs postprocess --params-csv ...` should use CSV/batch semantics."""
    from bfs2 import cli_entry, cli_parity
    from bfs2.cli_entry import BFS2Console

    monkeypatch.setattr(
        cli_entry,
        "load_params_csv",
        lambda _path: {"project_root": str(tmp_path / "project")},
    )
    monkeypatch.setattr(
        cli_parity,
        "load_params_csv",
        lambda _path: {"project_root": str(tmp_path / "project")},
    )

    cli = BFS2Console()
    captured: dict = {}

    def fake_run_batch_pipeline(**kwargs):
        captured.update(kwargs)
        return {"success": True}

    cli._run_batch_pipeline = fake_run_batch_pipeline  # type: ignore[method-assign]

    exit_code = cli.postprocess(params_csv=str(tmp_path / "project" / "configs" / "processing_parameters.csv"))

    assert exit_code == 0
    assert captured["stages"] == ["postprocess"]
    assert captured["input_path"] == str(tmp_path / "project")
    assert captured["output_dir"] == str((tmp_path / "project").resolve())


@pytest.mark.unit
def test_direct_pipeline_args_build_params_without_csv(tmp_path):
    """Direct CLI args should be the source of truth when no params CSV is supplied."""
    from bfs2.cli_entry import BFS2Console

    cli = BFS2Console()
    captured: dict = {}

    def fake_run_batch_pipeline(**kwargs):
        captured.update(kwargs)
        return {"success": True}

    cli._run_batch_pipeline = fake_run_batch_pipeline  # type: ignore[method-assign]

    input_file = tmp_path / "input.nd2"
    output_dir = tmp_path / "project"
    exit_code = cli.pipeline(
        input_path=str(input_file),
        output_dir=str(output_dir),
        stages="preprocess,segment,features,track",
        channel="1",
        channels="0,1",
        model="cpsam",
        use_3d=True,
        gpu=False,
        seg_roi_enable=False,
        track_search_radius="auto",
        voxel_xy_um=0.16,
        voxel_z_um=0.5,
    )

    assert exit_code == 0
    assert captured["input_path"] == str(input_file)
    assert captured["output_dir"] == str(output_dir)
    assert captured["stages"] == ["preprocess", "segment", "features", "track"]
    params = captured["params"]
    assert params["raw"] == str(input_file)
    assert params["project_root"] == str(output_dir)
    assert params["input_mode"] == "Single Path"
    assert params["file_list_csv"] == ""
    assert params["scene"] == ""
    assert params["tp_range"] == ""
    assert params["seg_model_nuc"] == "cpsam"
    assert params["seg_method"] == "3d_flows"
    assert params["seg_roi_enable"] == "False"
    assert params["nuclei_channel_index"] == "1"
    assert params["seg_nuclei_channel_index"] == "1"
    assert params["feat_channels"] == "0,1"
    assert params["track_search_radius"] == "auto"
    assert params["voxel_xy_um"] == "0.16"
    assert params["voxel_z_um"] == "0.5"
    assert params["track_use_gpu"] == "False"


@pytest.mark.unit
def test_direct_segment_args_build_stage_params_without_csv(tmp_path):
    """Direct stage commands should also build full params and use batch pipeline engine."""
    from bfs2.cli_entry import BFS2Console

    cli = BFS2Console()
    captured: dict = {}

    def fake_run_batch_pipeline(**kwargs):
        captured.update(kwargs)
        return {"success": True}

    cli._run_batch_pipeline = fake_run_batch_pipeline  # type: ignore[method-assign]

    exit_code = cli.segment(
        input_path=str(tmp_path / "preprocessed"),
        output_dir=str(tmp_path / "project"),
        channel="H2B",
        model="custom_model_path",
        diameter=35.0,
        flow_threshold=0.4,
        cellprob_threshold=-1.0,
        min_size=500,
        use_3d=False,
        seg_enable_merged=True,
        seg_roi_percentile_value=97.5,
    )

    assert exit_code == 0
    assert captured["stages"] == ["segment"]
    params = captured["params"]
    assert params["seg_channel_name"] == "H2B"
    assert params["seg_model_nuc"] == "custom_model_path"
    assert params["seg_method"] == "2d_stitched"
    assert params["seg_diameter"] == "35.0"
    assert params["seg_flow_threshold"] == "0.4"
    assert params["seg_cellprob_threshold"] == "-1.0"
    assert params["seg_min_object_volume"] == "500"
    assert params["seg_enable_merged"] == "True"
    assert params["seg_roi_percentile_value"] == "97.5"


@pytest.mark.unit
def test_direct_pipeline_supports_custom_cellpose_discovery_params(tmp_path):
    """Cellpose model discovery params should be callable from direct CLI."""
    from bfs2.cli_entry import BFS2Console

    cli = BFS2Console()
    captured: dict = {}

    def fake_run_batch_pipeline(**kwargs):
        captured.update(kwargs)
        return {"success": True}

    cli._run_batch_pipeline = fake_run_batch_pipeline  # type: ignore[method-assign]

    model_root = tmp_path / "models" / "segmentation_models"
    exit_code = cli.pipeline(
        input_path=str(tmp_path / "input.nd2"),
        output_dir=str(tmp_path / "project"),
        stages="segment",
        channel="1",
        cellpose_model_dir=str(model_root),
        cellpose_variant="Nikon_40x_WI",
        seg_model_nuc="best_nuclei_model",
        seg_model_cyto="best_cell_model",
        seg_run_cyto=True,
    )

    assert exit_code == 0
    params = captured["params"]
    assert params["cellpose_model_dir"] == str(model_root)
    assert params["cellpose_variant"] == "Nikon_40x_WI"
    assert params["seg_model_nuc"] == "best_nuclei_model"
    assert params["seg_model_cyto"] == "best_cell_model"
    assert params["seg_run_cyto"] == "True"


@pytest.mark.unit
def test_direct_postprocess_args_route_through_pipeline_engine(tmp_path):
    """Direct postprocess should no longer bypass the shared execution engine."""
    from bfs2.cli_entry import BFS2Console

    cli = BFS2Console()
    captured: dict = {}

    def fake_run_batch_pipeline(**kwargs):
        captured.update(kwargs)
        return {"success": True}

    cli._run_batch_pipeline = fake_run_batch_pipeline  # type: ignore[method-assign]

    exit_code = cli.postprocess(
        project_dir=str(tmp_path / "project"),
        xy_chunk=512,
        z_chunk=32,
        zarr_format=3,
        overwrite=True,
    )

    assert exit_code == 0
    assert captured["stages"] == ["postprocess"]
    params = captured["params"]
    assert params["pp_enabled"] == "True"
    assert params["pp_xy_chunk"] == "512"
    assert params["pp_z_chunk"] == "32"
    assert params["pp_zarr_format"] == "3"
    assert params["pp_overwrite"] == "True"


@pytest.mark.unit
def test_direct_cli_can_export_params_csv(tmp_path):
    """Direct CLI should be able to serialize its arg-built params for reproducibility."""
    from bfs2.cli_entry import BFS2Console

    cli = BFS2Console()
    cli._run_batch_pipeline = lambda **_kwargs: {"success": True}  # type: ignore[method-assign]

    params_csv = tmp_path / "configs" / "processing_parameters.csv"
    exit_code = cli.pipeline(
        input_path=str(tmp_path / "input.nd2"),
        output_dir=str(tmp_path / "project"),
        stages="segment",
        channel="0",
        model="cpsam",
        save_params_csv=str(params_csv),
    )

    assert exit_code == 0
    rows = list(csv.DictReader(params_csv.open("r", encoding="utf-8")))
    values = {row["Parameter"]: row["Value"] for row in rows}
    assert values["raw"] == str(tmp_path / "input.nd2")
    assert values["project_root"] == str(tmp_path / "project")
    assert values["seg_model_nuc"] == "cpsam"
    assert values["nuclei_channel_index"] == "0"


@pytest.mark.unit
def test_params_helper_lists_stage_parameters(capsys):
    """`bfs params` should expose callable parameter keys by stage/search."""
    from bfs2.cli_entry import BFS2Console

    exit_code = BFS2Console().params(stage="segment", search="cellpose")
    captured = capsys.readouterr().out

    assert exit_code == 0
    assert "cellpose_model_dir" in captured
    assert "--cellpose-model-dir" in captured
    assert "seg_model_nuc" in captured


@pytest.mark.unit
def test_params_helper_can_emit_csv(capsys):
    """Parameter listing should support CSV output for docs/scripts."""
    from bfs2.cli_entry import BFS2Console

    exit_code = BFS2Console().params(stage="track", search="radius", format="csv")
    captured = capsys.readouterr().out

    assert exit_code == 0
    assert "Parameter,Value,Stage,Description" in captured
    assert "track_search_radius" in captured


@pytest.mark.unit
def test_direct_pipeline_requires_input_path_without_params_csv():
    """Direct standalone mode remains explicit when no params CSV is provided."""
    from bfs2.cli_entry import BFS2Console

    assert BFS2Console().pipeline(input_path="") == 1


@pytest.mark.unit
def test_labelfree_training_commands_exposed_on_console():
    """Fire only dispatches commands present in ``dir(console)``.

    These must be explicitly defined on ``CSVParityBFS2CLI`` (not just reachable
    via ``__getattr__``), otherwise Fire reports "Could not consume arg".
    """
    from bfs2.cli_entry import BFS2Console

    names = dir(BFS2Console())
    for command in ("train_labelfree", "train_labelfree_select", "train_sweep"):
        assert command in names


@pytest.mark.unit
def test_console_exposes_train_commands_for_fire():
    """Fire dispatches only methods present in dir(); train/train_sweep must be explicit.

    Regression: train/train_sweep existed on the base BFS2CLI but were only
    reachable via __getattr__, so Fire reported "Could not consume arg: train".
    """
    from bfs2.cli_entry import BFS2Console

    cli = BFS2Console()
    assert "train" in dir(cli)
    assert "train_sweep" in dir(cli)


@pytest.mark.unit
def test_console_train_delegates_to_base(monkeypatch):
    """BFS2Console.train forwards its arguments to the composed BFS2CLI.train."""
    from bfs2.cli_entry import BFS2Console

    cli = BFS2Console()
    captured: dict = {}

    def fake_train(*args, **kwargs):
        captured["kwargs"] = kwargs
        return 0

    monkeypatch.setattr(cli._base, "train", fake_train)

    rc = cli.train(dataset_dirs="x", channel=1)

    assert rc == 0
    assert captured["kwargs"]["channel"] == 1


@pytest.mark.unit
def test_console_train_sweep_delegates_to_base(monkeypatch):
    """BFS2Console.train_sweep forwards its arguments to BFS2CLI.train_sweep."""
    from bfs2.cli_entry import BFS2Console

    cli = BFS2Console()
    captured: dict = {}

    def fake_train_sweep(*args, **kwargs):
        captured["kwargs"] = kwargs
        return 0

    monkeypatch.setattr(cli._base, "train_sweep", fake_train_sweep)

    rc = cli.train_sweep(dataset_dirs="x", channel=2)

    assert rc == 0
    assert captured["kwargs"]["channel"] == 2
