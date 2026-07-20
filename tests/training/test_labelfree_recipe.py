"""Unit tests for label-free training recipe export."""

from __future__ import annotations

import pytest

from bfs2.training.labelfree_recipe import (
    build_train_labelfree_command,
    export_training_recipe,
)
from bfs2.types.requests import LabelFreeTrainingRequest


def _project_request(tmp_path, **overrides):
    """Build a project-mode label-free request rooted under tmp_path."""
    kwargs = {
        "project_dirs": [tmp_path / "exp1"],
        "compartment": "nuclei",
        "fl_source": "preprocessed",
        "base_ckpt": tmp_path / "acm_v2.ckpt",
        "output_dir": tmp_path / "proj",
        "model_name": "lf_nuclei_preprocessed_acm_v2",
    }
    kwargs.update(overrides)
    return LabelFreeTrainingRequest(**kwargs)


@pytest.mark.unit
def test_build_train_labelfree_command_contains_core_flags(tmp_path):
    """Command includes the project path and the key CLI flags."""
    request = _project_request(tmp_path)
    cmd = build_train_labelfree_command(request)

    assert cmd.startswith("bfs train_labelfree")
    assert str(tmp_path / "exp1") in cmd
    assert "--compartment" in cmd
    assert "--fl-source" in cmd
    assert "--init" in cmd
    assert "--model-name" in cmd
    assert str(tmp_path / "acm_v2.ckpt") in cmd


@pytest.mark.unit
def test_build_train_labelfree_command_scratch_init(tmp_path):
    """from_scratch renders --init scratch (no checkpoint)."""
    request = _project_request(tmp_path, base_ckpt=None, from_scratch=True)
    cmd = build_train_labelfree_command(request)

    assert "--init scratch" in cmd


@pytest.mark.unit
def test_build_train_labelfree_command_quotes_paths_with_spaces(tmp_path):
    """A project path containing a space is shell-quoted."""
    spaced = tmp_path / "my exp"
    request = _project_request(tmp_path, project_dirs=[spaced])
    cmd = build_train_labelfree_command(request)

    assert "'" + str(spaced) + "'" in cmd


@pytest.mark.unit
def test_build_train_labelfree_command_includes_roi_when_set(tmp_path):
    """An explicit roi_size renders --roi-size Z,Y,X."""
    request = _project_request(tmp_path, roi_size=(16, 128, 128))
    cmd = build_train_labelfree_command(request)

    assert "--roi-size 16,128,128" in cmd


@pytest.mark.unit
def test_build_train_labelfree_command_emits_tiling_and_schedule_flags(tmp_path):
    """The high-performance tiled-training + LR-schedule flags are reproduced."""
    request = _project_request(tmp_path)
    cmd = build_train_labelfree_command(request)

    assert "--patch-sampling tile" in cmd
    assert "--tile-overlap 0.5" in cmd
    assert "--gpu-resident-stacks True" in cmd
    assert "--prefetch True" in cmd
    assert "--augment True" in cmd
    assert "--aug-gamma 0.9,1.5" in cmd
    assert "--aug-flip True" in cmd
    assert "--aug-rot90 True" in cmd
    assert "--aug-noise-std 0.0" in cmd
    assert "--lr-schedule cosine" in cmd
    assert "--warmup-frac 0.04" in cmd
    assert "--lr-peak 0.0002" in cmd
    assert "--min-lr-ratio 0.005" in cmd
    assert "--exponential-gamma 0.995" in cmd
    assert "--grad-accum-steps 1" in cmd


@pytest.mark.unit
def test_build_train_labelfree_command_emits_l1_loss_default(tmp_path):
    """The loss default (l1) is emitted in the command."""
    cmd = build_train_labelfree_command(_project_request(tmp_path))
    assert "--loss l1" in cmd


@pytest.mark.unit
def test_build_train_labelfree_command_aug_gamma_none_renders_empty(tmp_path):
    """aug_gamma=None renders an empty --aug-gamma token (disabled)."""
    request = _project_request(tmp_path, aug_gamma=None)
    cmd = build_train_labelfree_command(request)
    assert "--aug-gamma ''" in cmd


@pytest.mark.unit
def test_build_train_labelfree_command_omits_oversample_flags_when_off(tmp_path):
    """Oversample/early-stop/snapshot flags are omitted at off/default values."""
    cmd = build_train_labelfree_command(_project_request(tmp_path))

    assert "--oversample-fraction" not in cmd
    assert "--interphase-class" not in cmd
    assert "--class-fraction-rules" not in cmd
    assert "--class-min-confidence" not in cmd
    assert "--predictions-csv" not in cmd
    assert "--early-stop-patience" not in cmd
    assert "--early-stop-min-delta" not in cmd
    assert "--snapshot-every-n-epochs" not in cmd


@pytest.mark.unit
def test_build_train_labelfree_command_emits_oversample_flags_when_set(tmp_path):
    """Oversample/early-stop/snapshot flags are reproduced when configured."""
    request = _project_request(
        tmp_path,
        oversample_fraction=0.3,
        interphase_class="g1",
        class_fraction_rules=["mitotic>=1:0.3", "apoptosis>=1:0.1"],
        class_min_confidence=0.5,
        predictions_csv=tmp_path / "predictions.csv",
        early_stop_patience=5,
        early_stop_min_delta=0.001,
        snapshot_every_n_epochs=10,
    )
    cmd = build_train_labelfree_command(request)

    assert "--oversample-fraction 0.3" in cmd
    assert "--interphase-class g1" in cmd
    assert "--class-fraction-rules 'mitotic>=1:0.3;apoptosis>=1:0.1'" in cmd
    assert "--class-min-confidence 0.5" in cmd
    assert str(tmp_path / "predictions.csv") in cmd
    assert "--early-stop-patience 5" in cmd
    assert "--early-stop-min-delta 0.001" in cmd
    assert "--snapshot-every-n-epochs 10" in cmd


@pytest.mark.unit
def test_build_train_labelfree_command_default_interphase_omitted(tmp_path):
    """interphase_class is omitted when it is the default even with oversampling on."""
    request = _project_request(tmp_path, oversample_fraction=0.2)
    cmd = build_train_labelfree_command(request)

    assert "--oversample-fraction 0.2" in cmd
    assert "--interphase-class" not in cmd


@pytest.mark.unit
def test_export_training_recipe_writes_files_with_command(tmp_path):
    """recipe.md and run.sh are written and contain the reproduce command."""
    request = _project_request(tmp_path)
    out_root = tmp_path / "model_out"

    recipe_path = export_training_recipe(request, out_root, extra={"timestamp": "2026-06-25T10:00:00"})

    assert recipe_path == out_root / "recipe.md"
    assert recipe_path.exists()
    run_sh = out_root / "run.sh"
    assert run_sh.exists()

    command = build_train_labelfree_command(request)
    recipe_text = recipe_path.read_text(encoding="utf-8")
    run_text = run_sh.read_text(encoding="utf-8")

    assert command in recipe_text
    assert command in run_text
    assert "2026-06-25T10:00:00" in recipe_text
    assert "| compartment | nuclei |" in recipe_text
    assert run_text.startswith("#!/usr/bin/env bash\nset -euo pipefail")


@pytest.mark.unit
def test_export_training_recipe_uses_lf_endings(tmp_path):
    """Both files use LF line endings, never CRLF."""
    request = _project_request(tmp_path)
    out_root = tmp_path / "model_out"

    export_training_recipe(request, out_root)

    for name in ("recipe.md", "run.sh"):
        raw = (out_root / name).read_bytes()
        assert b"\r\n" not in raw


@pytest.mark.unit
def test_export_training_recipe_no_timestamp_renders_unknown(tmp_path):
    """Missing timestamp never crashes and renders 'unknown'."""
    request = _project_request(tmp_path)
    out_root = tmp_path / "model_out"

    recipe_path = export_training_recipe(request, out_root)

    assert "Generated: unknown" in recipe_path.read_text(encoding="utf-8")


@pytest.mark.unit
def test_export_training_recipe_quotes_spaced_paths_in_recipe(tmp_path):
    """A spaced project path stays quoted inside the written recipe command."""
    spaced = tmp_path / "my exp"
    request = _project_request(tmp_path, project_dirs=[spaced])
    out_root = tmp_path / "model_out"

    recipe_path = export_training_recipe(request, out_root)

    assert "'" + str(spaced) + "'" in recipe_path.read_text(encoding="utf-8")


@pytest.mark.unit
def test_recipe_init_modes_roundtrip(tmp_path):
    """The recipe distinguishes fine-tune, scratch+default, and scratch+ckpt-architecture."""
    from bfs2.training.labelfree_recipe import _q, build_train_labelfree_command
    from bfs2.types.requests import LabelFreeTrainingRequest

    ck = tmp_path / "case1.ckpt"

    ft = LabelFreeTrainingRequest(
        project_dirs=[tmp_path],
        compartment="nuclei",
        base_ckpt=ck,
        from_scratch=False,
        output_dir=tmp_path,
        model_name="ft",
    )
    cmd = build_train_labelfree_command(ft)
    # _q() so the assertion matches the command's own quoting (paths quote on Windows)
    assert f"--init {_q(ck)}" in cmd and "--from-scratch" not in cmd

    sa = LabelFreeTrainingRequest(
        project_dirs=[tmp_path],
        compartment="nuclei",
        base_ckpt=ck,
        from_scratch=True,
        output_dir=tmp_path,
        model_name="sa",
    )
    assert f"--init {_q(ck)} --from-scratch True" in build_train_labelfree_command(sa)

    sd = LabelFreeTrainingRequest(
        project_dirs=[tmp_path],
        compartment="nuclei",
        from_scratch=True,
        output_dir=tmp_path,
        model_name="sd",
    )
    cmd = build_train_labelfree_command(sd)
    assert "--init scratch" in cmd and "--from-scratch" not in cmd
