"""Tests for scripts/labelfree_train.py — label-free training orchestration."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "scripts"))

import labelfree_train as lft  # noqa: E402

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
