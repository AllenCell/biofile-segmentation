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
    assert params["seg_nuclei_method"] == "3d_flows"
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
        ch0_name="H2B",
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
    assert params["seg_nuclei_channel_index"] == "0"
    assert params["seg_model_nuc"] == "custom_model_path"
    assert params["seg_nuclei_method"] == "2d_stitched"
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
    # post_* is what the postprocess stage reads. These used to be written as pp_*,
    # which nothing reads and nothing registers, so every flag was silently discarded.
    assert params["post_xy_chunk"] == "512"
    assert params["post_z_chunk"] == "32"
    assert params["post_zarr_format"] == "3"
    assert params["post_overwrite"] == "True"


@pytest.mark.unit
def test_direct_postprocess_flags_reach_the_postprocess_stage(tmp_path):
    """Assert the values `_do_postprocess` actually receives, not just the params dict,
    so a future key rename can't silently kill the flags again."""
    from bfs2.cli_entry import BFS2Console

    project = tmp_path / "project"
    project.mkdir()
    cli = BFS2Console()
    captured: dict = {}
    # The stage calls self._do_postprocess on the BASE CLI, which the console composes.
    cli._base._do_postprocess = lambda **kwargs: captured.update(kwargs) or True  # type: ignore[method-assign]

    exit_code = cli.postprocess(
        project_dir=str(project),
        xy_chunk=512,
        z_chunk=32,
        workers=16,
        threads=24,
        clevel=4,
        copy_workers=12,
        manifest_name="explicit_name",
        overwrite=True,
    )

    assert exit_code == 0
    assert captured["xy_chunk"] == 512
    assert captured["z_chunk"] == 32
    assert captured["workers"] == 16
    assert captured["threads"] == 24
    assert captured["clevel"] == 4
    assert captured["copy_workers"] == 12
    assert captured["manifest_name"] == "explicit_name"
    assert captured["overwrite"] is True


@pytest.mark.unit
def test_direct_cli_produces_no_pp_prefixed_keys(tmp_path):
    """The pp_/post_ split is the root of this whole class of bug."""
    from bfs2.cli_entry import BFS2Console

    cli = BFS2Console()
    captured: dict = {}
    cli._run_batch_pipeline = lambda **kwargs: captured.update(kwargs) or {"success": True}  # type: ignore[method-assign]

    cli.postprocess(project_dir=str(tmp_path / "project"), xy_chunk=512)

    assert [k for k in captured["params"] if k.startswith("pp_")] == []


@pytest.mark.unit
def test_default_param_rows_prefer_the_registry_over_the_packaged_csv():
    """The packaged CSV is a checked-in working file carrying one machine's paths and
    debug flags; the registry is what a fresh project is seeded with."""
    from bfs2.cli_parity import _default_params
    from bfs2.config._default_params import DEFAULT_PARAMS

    registry = {str(p["Parameter"]): str(p["Value"]) for p in DEFAULT_PARAMS}
    defaults = _default_params()

    for key, value in registry.items():
        if key in {"cp3_python", "cp3_env_path"}:
            continue
        assert defaults[key] == value, f"{key} was overridden by the packaged CSV"
    assert defaults["project_root"] == ""
    assert defaults["seg_debug_mode"] == "False"


@pytest.mark.unit
def test_default_param_rows_keep_the_installer_patched_cp3_paths():
    """install.ps1 rewrites these two in the packaged CSV with absolute paths."""
    import csv as _csv
    from pathlib import Path

    import bfs2.config
    from bfs2.cli_parity import _default_params

    csv_path = Path(bfs2.config.__file__).parent / "processing_parameters.csv"
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        packaged = {r["Parameter"].strip(): r["Value"] for r in _csv.DictReader(handle) if r.get("Parameter")}

    defaults = _default_params()
    for key in ("cp3_python", "cp3_env_path"):
        if key in packaged:
            assert defaults[key] == packaged[key]


@pytest.mark.unit
def test_default_param_rows_still_carry_csv_only_keys():
    """Keys the registry does not define must survive the merge."""
    from bfs2.cli_parity import _default_params
    from bfs2.config._default_params import DEFAULT_PARAMS

    registry = {str(p["Parameter"]) for p in DEFAULT_PARAMS}
    defaults = _default_params()
    assert set(defaults) - registry, "the packaged CSV contributes rows of its own"


@pytest.mark.unit
def test_direct_gpu_flags_reach_the_per_stage_keys(tmp_path):
    """Segmentation and features read their own prefixed keys; the generic gpu_* ones
    only reach preprocessing."""
    from bfs2.cli_entry import BFS2Console

    cli = BFS2Console()
    params = cli._build_params_from_cli(
        input_path=str(tmp_path / "in.nd2"),
        output_dir=str(tmp_path / "project"),
        stage="segment",
        gpu=True,
        gpu_devices="0,1",
        gpu_slots_per_device=4,
    )

    assert params["seg_gpu_devices"] == "0,1"
    assert params["seg_gpu_slots_per_device"] == "4"
    assert params["feat_gpu_device"] == "0,1"
    assert params["feat_gpu_slots"] == "4"
    assert params["track_gpu_devices"] == "0,1"


@pytest.mark.unit
def test_singular_gpu_device_reaches_the_per_stage_keys(tmp_path):
    """--gpu-device is a single index, --gpu-devices a CSV string. Gating the per-stage
    keys on the plural form left `--gpu-device 1` segmenting on GPU 0."""
    from bfs2.cli_entry import BFS2Console

    params = BFS2Console()._build_params_from_cli(
        input_path=str(tmp_path / "in.nd2"),
        output_dir=str(tmp_path / "project"),
        stage="segment",
        gpu=True,
        gpu_device=1,
    )

    assert params["seg_gpu_devices"] == "1"
    assert params["feat_gpu_device"] == "1"
    assert params["track_gpu_devices"] == "1"
    # params_adapter builds the request's gpu_device from these SINGULAR keys. They ship
    # as "auto" and _get_param swallows the int("auto") ValueError into 0, so leaving
    # them alone kept the request on GPU 0.
    assert params["seg_gpu_device"] == "1"
    assert params["track_gpu_device"] == "1"


@pytest.mark.unit
def test_singular_gpu_device_keys_take_the_first_of_a_device_list(tmp_path):
    """seg_gpu_device/track_gpu_device hold ONE index; params_adapter int()s them, so a
    whole "0,1" list there would fail the cast and silently fall back to 0."""
    from bfs2.cli_entry import BFS2Console

    params = BFS2Console()._build_params_from_cli(
        input_path=str(tmp_path / "in.nd2"),
        output_dir=str(tmp_path / "project"),
        stage="segment",
        gpu=True,
        gpu_devices="2,3",
    )

    assert params["seg_gpu_devices"] == "2,3"
    assert params["seg_gpu_device"] == "2"
    assert params["track_gpu_device"] == "2"


@pytest.mark.unit
def test_non_numeric_gpu_device_leaves_the_singular_keys_alone(tmp_path):
    """A non-index value must not be written over the registry default."""
    from bfs2.cli_entry import BFS2Console

    params = BFS2Console()._build_params_from_cli(
        input_path=str(tmp_path / "in.nd2"),
        output_dir=str(tmp_path / "project"),
        stage="segment",
        gpu=True,
        gpu_device="auto",
    )

    assert params["seg_gpu_device"] == "auto"


@pytest.mark.unit
def test_no_gpu_disables_every_stage_gpu_toggle(tmp_path):
    """An exported params CSV must not claim GPU for a run built with --no-gpu."""
    from bfs2.cli_entry import BFS2Console

    params = BFS2Console()._build_params_from_cli(
        input_path=str(tmp_path / "in.nd2"),
        output_dir=str(tmp_path / "project"),
        stage="pipeline",
        gpu=False,
    )

    for key in (
        "crop_use_gpu",
        "zatt_use_gpu",
        "denoise_use_gpu",
        "seg_use_gpu",
        "feature_use_gpu",
        "cp_use_gpu",
        "classify_use_gpu",
        "track_use_gpu",
    ):
        assert params[key] == "False", f"{key} still enables GPU under --no-gpu"


@pytest.mark.unit
def test_track_gpu_auto_tune_follows_gpu_auto_tune_not_gpu(tmp_path):
    """It sat in the use_gpu loop while its seg_/feat_ siblings read gpu_auto_tune."""
    from bfs2.cli_entry import BFS2Console

    params = BFS2Console()._build_params_from_cli(
        input_path=str(tmp_path / "in.nd2"),
        output_dir=str(tmp_path / "project"),
        stage="track",
        gpu=True,
        gpu_auto_tune=False,
    )

    assert params["track_gpu_auto_tune"] == "False"
    assert params["seg_gpu_auto_tune"] == "False"
    assert params["feat_gpu_auto_tune"] == "False"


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


# Every BFS2CLI command is currently routed. Anything added here is a command
# users cannot run, so an entry needs a reason to exist -- not just a green
# suite.
UNROUTED_COMMANDS: frozenset[str] = frozenset()


@pytest.mark.unit
def test_console_exposes_every_base_command_to_fire():
    """Every BFS2CLI command must be defined on the console class, not just reachable.

    Fire lists what `dir()` reports, so a command that BFS2Console inherits only
    via `__getattr__` is unreachable from the command line: `bfs <command>` exits
    with "Could not consume arg". Each such command therefore needs an explicit
    delegating wrapper, and forgetting one ships a command that never runs --
    tests that call BFS2CLI directly cannot catch it.
    """
    from bfs2.cli import BFS2CLI
    from bfs2.cli_entry import BFS2Console

    base = BFS2CLI()
    console = BFS2Console()

    base_commands = {name for name in dir(base) if not name.startswith("_") and callable(getattr(base, name, None))}
    routed = {name for name in dir(console) if not name.startswith("_")}

    missing = base_commands - routed - UNROUTED_COMMANDS
    assert not missing, (
        f"BFS2CLI command(s) {sorted(missing)} are not defined on BFS2Console, so Fire cannot "
        f"route them and `bfs {sorted(missing)[0].replace('_', '-')}` fails. Add a delegating "
        f"wrapper on CSVParityBFS2CLI alongside merge_fragments."
    )


@pytest.mark.unit
def test_console_exposes_every_base_subcommand_group_to_fire():
    """Every BFS2CLI subcommand GROUP must be an attribute of the console too.

    A group (`bfs beaker ...`, `bfs tune ...`, `bfs analytics ...`) is an object
    bound in `BFS2CLI.__init__`, not a method, so it is NOT callable -- which is
    why the command check above cannot see it. `analytics` shipped unreachable
    for exactly that reason while `docs/cli.md` listed it as a top-level
    subcommand: `dir()` does not report a name answered only by `__getattr__`,
    so Fire exits with "Could not consume arg: analytics".
    """
    from bfs2.cli import BFS2CLI
    from bfs2.cli_entry import BFS2Console

    base = BFS2CLI()
    console = BFS2Console()

    # A group is an instance of a class defined in bfs2.cli (BeakerCommands,
    # TuneCommands, AnalyticsCommands) -- not a bound method and not plain data.
    base_groups = {
        name for name in vars(base) if not name.startswith("_") and type(getattr(base, name)).__module__ == "bfs2.cli"
    }
    assert base_groups, "expected BFS2CLI to bind at least one subcommand group"

    missing = base_groups - {name for name in dir(console) if not name.startswith("_")}
    assert not missing, (
        f"BFS2CLI subcommand group(s) {sorted(missing)} are not attributes of BFS2Console, so "
        f"Fire cannot route them and `bfs {sorted(missing)[0]} <subcommand>` fails with "
        f"'Could not consume arg'. Bind them in CSVParityBFS2CLI.__init__ alongside self.beaker."
    )

    # Presence of the name is not enough: Fire dispatches to whatever object the
    # attribute holds, so a group bound to None or to the wrong instance would
    # satisfy the check above and still break `bfs <group> <subcommand>`.
    for name in sorted(base_groups):
        assert getattr(console, name) is getattr(console._base, name), (
            f"BFS2Console.{name} is not the same object as BFS2CLI.{name}; Fire would dispatch "
            f"`bfs {name} <subcommand>` to the wrong target."
        )


@pytest.mark.unit
def test_console_profile_timing_delegates_to_base(monkeypatch):
    """BFS2Console.profile_timing forwards its arguments to BFS2CLI.profile_timing."""
    from bfs2.cli_entry import BFS2Console

    cli = BFS2Console()
    captured: dict = {}

    def fake_profile_timing(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs

    monkeypatch.setattr(cli._base, "profile_timing", fake_profile_timing)

    cli.profile_timing("manifest.csv", scene="all", path_column="file_path")

    assert captured["args"] == ("manifest.csv",)
    assert captured["kwargs"] == {"scene": "all", "path_column": "file_path"}


@pytest.mark.unit
def test_console_review_sheets_delegates_to_base(monkeypatch):
    """BFS2Console.review_sheets forwards its arguments to BFS2CLI.review_sheets."""
    from bfs2.cli_entry import BFS2Console

    cli = BFS2Console()
    captured: dict = {}

    def fake_review_sheets(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        return 0

    monkeypatch.setattr(cli._base, "review_sheets", fake_review_sheets)

    assert cli.review_sheets("index.csv", "annotations.json", reviewer="dt") == 0
    assert captured["args"] == ("index.csv", "annotations.json")
    assert captured["kwargs"] == {"reviewer": "dt"}


@pytest.mark.unit
def test_console_review_tracks_delegates_to_base(monkeypatch):
    """BFS2Console.review_tracks forwards its arguments to BFS2CLI.review_tracks."""
    from bfs2.cli_entry import BFS2Console

    cli = BFS2Console()
    captured: dict = {}

    def fake_review_tracks(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        return 0

    monkeypatch.setattr(cli._base, "review_tracks", fake_review_tracks)

    assert cli.review_tracks("review.json", annotations_file="mine.csv", validate=True) == 0
    assert captured["args"] == ("review.json",)
    assert captured["kwargs"] == {"annotations_file": "mine.csv", "validate": True}


@pytest.mark.unit
def test_console_make_review_cases_delegates_to_base(monkeypatch):
    """BFS2Console.make_review_cases forwards its arguments to BFS2CLI.make_review_cases."""
    from bfs2.cli_entry import BFS2Console

    cli = BFS2Console()
    captured: dict = {}

    def fake_make_review_cases(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        return 0

    monkeypatch.setattr(cli._base, "make_review_cases", fake_make_review_cases)

    assert cli.make_review_cases("tracked/S0", "preprocessed/S0", "review", voxel_z_um=0.5, voxel_xy_um=0.25) == 0
    assert captured["args"] == ("tracked/S0", "preprocessed/S0", "review")
    assert captured["kwargs"] == {"voxel_z_um": 0.5, "voxel_xy_um": 0.25}


@pytest.mark.unit
def test_console_formats_delegates_to_base(monkeypatch):
    """BFS2Console.formats forwards to BFS2CLI.formats."""
    from bfs2.cli_entry import BFS2Console

    cli = BFS2Console()
    called: list[bool] = []

    monkeypatch.setattr(cli._base, "formats", lambda *a, **k: called.append(True))

    cli.formats()

    assert called == [True]


# ---------------------------------------------------------------- cls_feature_families parity


@pytest.mark.unit
def test_direct_classify_feature_families_reach_the_csv_key(tmp_path):
    """``bfs classify --feature-families emb`` lands on ``cls_feature_families``, the row the GUI picker writes."""
    from bfs2.cli_entry import BFS2Console

    cli = BFS2Console()
    captured: dict = {}
    cli._run_batch_pipeline = lambda **kwargs: captured.update(kwargs) or {"success": True}  # type: ignore[method-assign]

    assert cli.classify(features_path=str(tmp_path / "features.parquet"), feature_families="emb:celldino3d_v1+gpu") == 0
    assert captured["params"]["cls_feature_families"] == "emb:celldino3d_v1+gpu"


@pytest.mark.unit
def test_cls_feature_families_reaches_the_classification_request_from_every_builder(tmp_path):
    """The adapter (REST), the batch classify stage (``bfs batch``) and the GUI all read one row."""
    import ast
    import inspect

    from bfs2 import cli as cli_module
    from bfs2.adapters import params_to_classification_request
    from bfs2.types import ClassificationRequest

    assert ClassificationRequest(features_path=tmp_path / "f.parquet", output_dir=tmp_path).feature_families == ""
    request = params_to_classification_request({"cls_feature_families": "gpu,cp"}, tmp_path / "f.parquet", tmp_path)
    assert request.feature_families == "gpu,cp"
    assert params_to_classification_request({}, tmp_path / "f.parquet", tmp_path).feature_families == ""

    # The batch stage builds its request inline; its ClassificationRequest(...) call must bind the field
    # from the CSV row, not leave it at the dataclass default.
    source = inspect.getsource(cli_module)
    tree = ast.parse(source)
    stage_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "ClassificationRequest"
        and any(k.arg == "use_gpu" and "classify_use_gpu" in ast.unparse(k.value) for k in node.keywords)
    ]
    assert len(stage_calls) == 1, "the bfs batch classify stage"
    families = next(k for k in stage_calls[0].keywords if k.arg == "feature_families")
    assert "cls_feature_families" in ast.unparse(families.value)
