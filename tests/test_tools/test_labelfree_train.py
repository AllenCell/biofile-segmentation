"""Tests for bfs2/tools/labelfree_train.py — label-free training orchestration."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from bfs2.tools import labelfree_train as lft


def test_training_device_plan_dual_gpu_parallel():
    parallel, devs = lft.training_device_plan("0,1", 2)
    assert parallel is True and devs == ["0", "1"]  # nuclei->0, cell->1 in parallel


def test_training_device_plan_single_gpu_sequential():
    parallel, devs = lft.training_device_plan("0", 2)
    assert parallel is False and devs == ["0", "0"]  # both jobs on GPU 0, sequential


def test_training_device_plan_one_job_not_parallel():
    parallel, devs = lft.training_device_plan("0,1", 1)
    assert parallel is False and devs == ["0,1"]  # single job keeps the full list


def test_training_device_plan_three_gpus_three_jobs():
    parallel, devs = lft.training_device_plan("0,1,2", 3)
    assert parallel is True and devs == ["0", "1", "2"]


pytestmark = pytest.mark.unit


PROJECTS = {"3500008771": "/proj/3500008771", "3500008806": "/proj/3500008806"}
INIT = {"nuclei": ["/ckpts/anm_a.ckpt", "/ckpts/anm_b.ckpt"], "cell": ["/ckpts/acm.ckpt"]}


def test_plan_both_scope_per_barcode_and_pooled():
    jobs = lft.plan_training_jobs(PROJECTS, compartments=["nuclei", "cell"], init_ckpts=INIT, scope="both")
    # 2 compartments × (2 per-barcode + 1 pooled) = 6 jobs
    assert len(jobs) == 6
    names = {j.model_name for j in jobs}
    assert "lf_select_nuclei_3500008771" in names
    assert "lf_select_nuclei_pooled" in names
    assert "lf_select_cell_3500008806" in names
    pooled = [j for j in jobs if j.scope == "pooled" and j.compartment == "nuclei"][0]
    assert pooled.project_dirs == ["/proj/3500008771", "/proj/3500008806"]  # all projects pooled


def test_plan_per_barcode_only():
    jobs = lft.plan_training_jobs(PROJECTS, compartments=["nuclei"], init_ckpts=INIT, scope="per-barcode")
    assert len(jobs) == 2 and all(j.scope == "per-barcode" for j in jobs)
    assert all(len(j.project_dirs) == 1 for j in jobs)


def test_plan_pooled_only():
    jobs = lft.plan_training_jobs(PROJECTS, compartments=["cell"], init_ckpts=INIT, scope="pooled")
    assert len(jobs) == 1 and jobs[0].scope == "pooled"
    assert jobs[0].project_dirs == list(PROJECTS.values())


def test_plan_missing_ckpts_raises():
    with pytest.raises(ValueError, match="No base checkpoints"):
        lft.plan_training_jobs(PROJECTS, compartments=["nuclei"], init_ckpts={"nuclei": []}, scope="pooled")


def test_plan_bad_compartment_raises():
    with pytest.raises(ValueError, match="Unknown compartment"):
        lft.plan_training_jobs(PROJECTS, compartments=["blob"], init_ckpts=INIT, scope="pooled")


def test_build_select_command():
    job = lft.TrainJob(
        compartment="nuclei",
        project_dirs=["/proj/a", "/proj/b"],
        ckpts=["/ck/1.ckpt", "/ck/2.ckpt"],
        model_name="lf_select_nuclei_pooled",
        scope="pooled",
    )
    cmd = lft.build_select_command(job, output_dir="/train", gpu_devices="0,1", n_epochs=15)
    assert cmd[:2] == ["bfs", "train_labelfree_select"]

    # key flags present with the right values
    def _val(flag):
        return cmd[cmd.index(flag) + 1]

    assert _val("--project-dirs") == "/proj/a,/proj/b"
    assert _val("--ckpts") == "/ck/1.ckpt,/ck/2.ckpt"
    assert _val("--compartment") == "nuclei"
    assert _val("--model-name") == "lf_select_nuclei_pooled"
    assert _val("--gpu-devices") == "0,1"
    assert _val("--n-epochs") == "15"


def test_build_select_command_threads_test_split():
    job = lft.TrainJob("nuclei", ["/p"], ["/c.ckpt"], "m", "pooled")
    cmd = lft.build_select_command(job, output_dir="/t", n_epochs=1, test_split=0.5)
    assert cmd[cmd.index("--test-split") + 1] == "0.5"


def test_build_select_command_seg_eval_on_by_default():
    job = lft.TrainJob("nuclei", ["/p"], ["/c.ckpt"], "m", "pooled")
    cmd = lft.build_select_command(job, output_dir="/t")
    assert cmd[cmd.index("--seg-eval") + 1] == "True"
    # the experiment recipe's 99.5 white-point rides along when seg-eval is on
    assert cmd[cmd.index("--seg-eval-out-max-percentile") + 1] == "99.5"


def test_build_select_command_seg_eval_off_omits_percentile():
    job = lft.TrainJob("nuclei", ["/p"], ["/c.ckpt"], "m", "pooled")
    cmd = lft.build_select_command(job, output_dir="/t", seg_eval=False)
    assert cmd[cmd.index("--seg-eval") + 1] == "False"
    assert "--seg-eval-out-max-percentile" not in cmd


def test_build_select_command_no_gpu_devices_flag_when_empty():
    job = lft.TrainJob("cell", ["/p"], ["/c.ckpt"], "m", "pooled")
    cmd = lft.build_select_command(job, output_dir="/t", gpu_devices="")
    assert "--gpu-devices" not in cmd


def test_selection_csv_path():
    job = lft.TrainJob("nuclei", ["/p"], ["/c.ckpt"], "lf_select_nuclei_X", "per-barcode", barcode="X")
    assert lft.selection_csv_path("/train", job) == Path(
        "/train/training/lf_select_nuclei_X_selection/model_selection.csv"
    )


def test_parse_projects_named_and_bare():
    assert lft._parse_projects("3500008771=/p/a,3500008806=/p/b") == {
        "3500008771": "/p/a",
        "3500008806": "/p/b",
    }
    assert lft._parse_projects("/proj/3500008771") == {"3500008771": "/proj/3500008771"}


def test_ensure_project_config_copies_params(tmp_path):
    proj = tmp_path / "proj"
    proj.mkdir()
    params = tmp_path / "3500008771.processing_parameters.csv"
    params.write_text("nuclei_channel_index,1,io,x\n")
    dest = lft.ensure_project_config(proj, params)
    assert dest == proj / "configs" / "processing_parameters.csv"
    assert dest.read_text() == "nuclei_channel_index,1,io,x\n"


def test_ensure_project_config_keeps_existing(tmp_path):
    proj = tmp_path / "proj"
    (proj / "configs").mkdir(parents=True)
    (proj / "configs" / "processing_parameters.csv").write_text("existing\n")
    # a different params file must not overwrite an existing config
    other = tmp_path / "other.csv"
    other.write_text("other\n")
    dest = lft.ensure_project_config(proj, other)
    assert dest.read_text() == "existing\n"


def test_ensure_project_config_none_when_nothing(tmp_path):
    assert lft.ensure_project_config(tmp_path / "proj", None) is None


# --- Beaker planning (pure) ---


def test_remap_container_path():
    assert lft.remap_container_path("/proj/3500008771", "/proj", "/projects") == "/projects/3500008771"
    assert lft.remap_container_path("/zoo/case1/nuclei/e.ckpt", "/zoo", "/zoo") == "/zoo/case1/nuclei/e.ckpt"
    # trailing slash on the root is tolerated
    assert lft.remap_container_path("/proj/a/b", "/proj/", "/projects") == "/projects/a/b"


def test_remap_container_path_not_under_root_raises():
    with pytest.raises(ValueError, match="not under root"):
        lft.remap_container_path("/elsewhere/x", "/proj", "/projects")


def test_common_root_multiple_and_single():
    assert lft._common_root(["/proj/a", "/proj/b"]) == "/proj"
    assert lft._common_root(["/proj/only"]) == "/proj"  # parent of a lone path


def test_plan_beaker_train_remaps_paths_and_builds_command():
    job = lft.TrainJob(
        compartment="nuclei",
        project_dirs=["/proj/3500008771"],
        ckpts=["/zoo/case1/nuclei/epoch_590.ckpt"],
        model_name="lf_select_nuclei_3500008771",
        scope="per-barcode",
        barcode="3500008771",
    )
    plan = lft.plan_beaker_train(
        job,
        projects_root="/proj",
        zoo_root="/zoo",
        projects_source="ai2/projects",
        zoo_source="ai2/zoo",
        n_epochs=5,
    )
    # task name is DNS-friendly (underscores -> dashes)
    assert plan.task_name == "lf-train-lf-select-nuclei-3500008771"
    # command uses container paths, no leading "bfs", no --gpu-devices
    assert plan.command_args[0] == "train_labelfree_select"
    assert "bfs" not in plan.command_args
    assert "--gpu-devices" not in plan.command_args

    def _val(flag):
        return plan.command_args[plan.command_args.index(flag) + 1]

    assert _val("--project-dirs") == "/projects/3500008771"
    assert _val("--ckpts") == "/zoo/case1/nuclei/epoch_590.ckpt"
    assert _val("--output-dir") == "/results"
    assert _val("--n-epochs") == "5"
    # mounts keyed by container path -> source
    assert plan.extra_data_mounts == {"/projects": "ai2/projects", "/zoo": "ai2/zoo"}


def test_plan_beaker_train_pooled_multi_project():
    job = lft.TrainJob(
        compartment="cell",
        project_dirs=["/proj/a", "/proj/b"],
        ckpts=["/zoo/c/cell/e.ckpt"],
        model_name="lf_select_cell_pooled",
        scope="pooled",
    )
    plan = lft.plan_beaker_train(job, projects_root="/proj", zoo_root="/zoo")
    idx = plan.command_args.index("--project-dirs") + 1
    assert plan.command_args[idx] == "/projects/a,/projects/b"
    # sources default to the host roots when not given (keyed by mount path)
    assert plan.extra_data_mounts == {"/projects": "/proj", "/zoo": "/zoo"}


def test_plan_beaker_train_identical_mounts_raises():
    job = lft.TrainJob("nuclei", ["/proj/x"], ["/zoo/c.ckpt"], "m", "per-barcode", barcode="x")
    with pytest.raises(ValueError, match="must differ"):
        lft.plan_beaker_train(
            job, projects_root="/proj", zoo_root="/zoo", projects_mount="/shared", zoo_mount="/shared"
        )


# --- run_beaker orchestration ---


def _beaker_args(tmp_path, **overrides):
    from types import SimpleNamespace

    args = SimpleNamespace(
        output_dir=str(tmp_path / "out"),
        beaker_projects_root="/proj",
        beaker_zoo_root="/zoo",
        beaker_spec_dir="",
        beaker_projects_source="ai2/projects",
        beaker_projects_mount="/projects",
        beaker_zoo_source="ai2/zoo",
        beaker_zoo_mount="/zoo",
        beaker_output_mount="/results",
        fl_source="preprocessed",
        use_aligned="auto",
        n_epochs=5,
        test_split=0.1,
        seg_eval=True,
        seg_eval_out_max_percentile=99.5,
        beaker_docker_image="img:latest",
        beaker_cluster="ai2/c",
        beaker_budget="ai2/b",
        beaker_gpu_count=1,
        beaker_gpu_type="h100",
        beaker_submit=False,
        dry_run=False,
        beaker_workspace="",
    )
    for k, v in overrides.items():
        setattr(args, k, v)
    return args


def _one_job():
    return lft.TrainJob(
        compartment="nuclei",
        project_dirs=["/proj/3500008771"],
        ckpts=["/zoo/case1/nuclei/e.ckpt"],
        model_name="lf_select_nuclei_x",
        scope="per-barcode",
        barcode="x",
    )


def test_run_beaker_writes_spec_no_submit(tmp_path, capsys):
    pytest.importorskip("yaml")
    rc = lft.run_beaker([_one_job()], _beaker_args(tmp_path))
    assert rc == 0
    specs = list((tmp_path / "out" / "beaker").glob("*.yaml"))
    assert len(specs) == 1
    assert "Wrote 1 Beaker spec" in capsys.readouterr().out


def test_run_beaker_submits_when_requested(tmp_path, monkeypatch):
    pytest.importorskip("yaml")
    import bfs2.beaker.submit as submit_mod

    calls = []
    monkeypatch.setattr(submit_mod, "submit_spec", lambda spec, workspace=None: calls.append((spec, workspace)))
    args = _beaker_args(tmp_path, beaker_submit=True, beaker_workspace="ai2/ws")
    rc = lft.run_beaker([_one_job()], args)
    assert rc == 0
    assert len(calls) == 1 and calls[0][1] == "ai2/ws"


def test_run_beaker_leaves_sys_path_alone(tmp_path, monkeypatch):
    """A ``<repo>/bfs2`` entry on sys.path makes ``import beaker`` find ``bfs2/beaker`` for the rest of the process."""
    pytest.importorskip("yaml")
    monkeypatch.setattr(sys, "path", list(sys.path))
    before = list(sys.path)
    assert lft.run_beaker([_one_job()], _beaker_args(tmp_path)) == 0
    assert sys.path == before


def test_run_beaker_submit_without_workspace_errors(tmp_path):
    pytest.importorskip("yaml")
    args = _beaker_args(tmp_path, beaker_submit=True, beaker_workspace="")
    assert lft.run_beaker([_one_job()], args) == 1


def test_build_select_command_forwards_extra_args():
    """Unknown flags (e.g. --cnr-gate) forward to train_labelfree_select for feature parity."""
    job = lft.TrainJob(
        project_dirs=["/p"],
        ckpts=["/c.ckpt"],
        compartment="nuclei",
        model_name="m",
        barcode=None,
        scope="per-barcode",
    )
    cmd = lft.build_select_command(job, output_dir="/o", extra_args=["--cnr-gate", "True", "--tile-overlap", "0"])
    assert "--cnr-gate" in cmd and "--tile-overlap" in cmd
    assert cmd.index("--cnr-gate") > cmd.index("train_labelfree_select")  # appended after core args


def test_train_labelfree_select_has_training_arg_parity():
    """train_labelfree_select must accept every training arg train_labelfree does (feature parity)."""
    import ast

    cli = Path(__file__).resolve().parent.parent.parent / "bfs2" / "cli.py"
    # Force UTF-8: cli.py contains non-ASCII (e.g. ×, →) and Path.read_text() defaults to the
    # locale codec (cp1252 on Windows), which raises UnicodeDecodeError there.
    tree = ast.parse(cli.read_text(encoding="utf-8"))

    def args_of(name):
        for n in ast.walk(tree):
            if isinstance(n, ast.FunctionDef) and n.name == name:
                return {a.arg for a in n.args.args if a.arg != "self"}
        return set()

    tl, ts = args_of("train_labelfree"), args_of("train_labelfree_select")
    # Intentional interface differences: select uses ckpts (not init), runs project-mode only,
    # and multiplexes gpus via gpu_devices; these direct-mode-only flags are not part of parity.
    interface = {
        "init",
        "dataset_dirs",
        "input_suffix",
        "target_suffix",
        "dry_run",
        "gpu_device",
        "verbose",
        "recursive",
        "from_scratch",
    }
    gap = (tl - ts) - interface
    assert gap == set(), f"train_labelfree_select missing training args: {sorted(gap)}"
    # The CNR gate specifically (this test's motivating case).
    assert {"cnr_gate", "cnr_gate_min", "cnr_gate_min_good_fraction", "cnr_gate_fl_source"} <= ts
