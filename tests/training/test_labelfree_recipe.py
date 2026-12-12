"""Unit tests for label-free training recipe export."""

from __future__ import annotations

import dataclasses
import shlex
from types import SimpleNamespace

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
def test_build_train_labelfree_command_emits_l1grad_boundary_flags(tmp_path):
    """l1grad_boundary emits its gradient + boundary tuning flags for reproducibility."""
    request = _project_request(tmp_path, loss="l1grad_boundary")
    cmd = build_train_labelfree_command(request)

    assert "--loss l1grad_boundary" in cmd
    assert "--grad-weight 0.5" in cmd
    assert "--grad-z-weight 0.5" in cmd
    assert "--boundary-weight-alpha 3.0" in cmd
    assert "--boundary-weight-sigma 2.0" in cmd


@pytest.mark.unit
def test_build_train_labelfree_command_emits_dice_and_deep_supervision_flags(tmp_path):
    """The soft-Tversky footprint + deep-supervision flags are reproduced when set."""
    request = _project_request(
        tmp_path, dice_weight=0.3, tversky_alpha=0.3, tversky_beta=0.7, deep_supervision=True, deep_supr_num=3
    )
    cmd = build_train_labelfree_command(request)

    assert "--dice-weight 0.3" in cmd
    assert "--tversky-alpha 0.3" in cmd
    assert "--tversky-beta 0.7" in cmd
    assert "--dice-foreground-pctl 70.0" in cmd
    assert "--tversky-gate intensity" in cmd
    assert "--deep-supervision True" in cmd
    assert "--deep-supr-num 3" in cmd


@pytest.mark.unit
def test_build_train_labelfree_command_emits_mask_gate(tmp_path):
    """The mask gate is captured in the recipe when the footprint is enabled."""
    request = _project_request(tmp_path, dice_weight=0.3, tversky_gate="mask")
    cmd = build_train_labelfree_command(request)

    assert "--tversky-gate mask" in cmd


@pytest.mark.unit
def test_build_train_labelfree_command_emits_gold_fl_source_when_set(tmp_path):
    """A fixed gold fl_source (fair raw-vs-preprocessed comparison) is captured."""
    request = _project_request(tmp_path, fl_source="raw", gold_fl_source="preprocessed")
    cmd = build_train_labelfree_command(request)

    assert "--gold-fl-source preprocessed" in cmd


@pytest.mark.unit
def test_build_train_labelfree_command_omits_gold_fl_source_by_default(tmp_path):
    """With no gold override, the flag stays out of the recipe."""
    cmd = build_train_labelfree_command(_project_request(tmp_path))

    assert "--gold-fl-source" not in cmd
    assert "--require-gold-masks" not in cmd  # off by default


@pytest.mark.unit
def test_build_train_labelfree_command_emits_require_gold_masks(tmp_path):
    """The strict gold-mask preflight flag is captured when enabled."""
    request = _project_request(tmp_path, loss="l1grad_boundary", require_gold_masks=True)
    cmd = build_train_labelfree_command(request)

    assert "--require-gold-masks True" in cmd


@pytest.mark.unit
def test_build_train_labelfree_command_emits_cnr_gate(tmp_path):
    """An active low-CNR crop gate is captured in the recipe (it changes which crops train)."""
    request = _project_request(
        tmp_path,
        cnr_gate=True,
        cnr_gate_min=4.0,
        cnr_gate_min_good_fraction=0.6,
        cnr_gate_fl_source="preprocessed",
        cnr_gate_require_both=True,
    )
    cmd = build_train_labelfree_command(request)

    assert "--cnr-gate True" in cmd
    assert "--cnr-gate-min 4.0" in cmd
    assert "--cnr-gate-min-good-fraction 0.6" in cmd
    assert "--cnr-gate-fl-source preprocessed" in cmd
    assert "--cnr-gate-require-both True" in cmd


@pytest.mark.unit
def test_build_train_labelfree_command_emits_cnr_gate_by_default(tmp_path):
    """The gate is ON by default, so its flags are recorded for reproducibility (raw source omitted)."""
    cmd = build_train_labelfree_command(_project_request(tmp_path))

    assert "--cnr-gate True" in cmd
    assert "--cnr-gate-min 5.0" in cmd
    assert "--cnr-gate-min-good-fraction 0.3" in cmd
    assert "--cnr-gate-fl-source" not in cmd  # raw default source stays out


@pytest.mark.unit
def test_build_train_labelfree_command_records_cnr_gate_off(tmp_path):
    """The CLI default is on, so a disabled gate must be written as --cnr-gate False or a
    replay silently trains on a different crop set."""
    cmd = build_train_labelfree_command(_project_request(tmp_path, cnr_gate=False))

    assert "--cnr-gate False" in cmd
    assert "--cnr-gate-min" not in cmd
    assert "--cnr-gate-fl-source" not in cmd


@pytest.mark.unit
def test_recipe_run_sh_initializes_conda(tmp_path):
    """Generated run.sh sources the Conda hook before `conda activate` (non-interactive safe)."""
    from bfs2.training.labelfree_recipe import export_training_recipe

    export_training_recipe(_project_request(tmp_path), tmp_path / "out")
    run_sh = (tmp_path / "out" / "run.sh").read_text()
    assert 'source "$(conda info --base)/etc/profile.d/conda.sh"' in run_sh
    assert run_sh.index("conda info --base") < run_sh.index("conda activate")  # hook before activate


@pytest.mark.unit
def test_build_train_labelfree_command_omits_dice_and_efficiency_defaults(tmp_path):
    """Off-by-default footprint and on-by-default efficiency flags stay out of the recipe."""
    cmd = build_train_labelfree_command(_project_request(tmp_path))

    assert "--dice-weight" not in cmd  # dice_weight=0 -> omitted
    assert "--deep-supervision" not in cmd  # deep_supervision=False -> omitted
    # efficiency knobs default on and are only emitted when disabled
    assert "--torch-compile" not in cmd
    assert "--channels-last" not in cmd
    assert "--cache-normalized-stacks" not in cmd


@pytest.mark.unit
def test_build_train_labelfree_command_emits_disabled_efficiency_flags(tmp_path):
    """Disabling an efficiency knob is captured so the run reproduces exactly."""
    request = _project_request(tmp_path, torch_compile=False, channels_last=False, cache_normalized_stacks=False)
    cmd = build_train_labelfree_command(request)

    assert "--torch-compile False" in cmd
    assert "--channels-last False" in cmd
    assert "--cache-normalized-stacks False" in cmd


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
    """Oversample flags are omitted at off/default values."""
    cmd = build_train_labelfree_command(_project_request(tmp_path))

    assert "--oversample-fraction" not in cmd
    assert "--interphase-class" not in cmd
    assert "--class-fraction-rules" not in cmd
    assert "--class-min-confidence" not in cmd
    assert "--predictions-csv" not in cmd


@pytest.mark.unit
def test_build_train_labelfree_command_emits_early_stop_and_snapshots_by_default(tmp_path):
    """Early-stop + snapshots are ON by default, so the recipe records them for reproducibility."""
    cmd = build_train_labelfree_command(_project_request(tmp_path))

    assert "--early-stop-patience 12" in cmd
    assert "--early-stop-min-delta 0.0001" in cmd
    assert "--snapshot-every-n-epochs 5" in cmd


@pytest.mark.unit
def test_build_train_labelfree_command_records_early_stop_off(tmp_path):
    """Early stopping defaults on (patience 12): a full-cosine run must replay as patience 0."""
    cmd = build_train_labelfree_command(
        _project_request(tmp_path, early_stop_patience=0, early_stop_min_delta=0.0, snapshot_every_n_epochs=0)
    )

    assert "--early-stop-patience 0" in cmd
    assert "--early-stop-min-delta" not in cmd
    # Snapshots default on as well (every 5 epochs): left out, a run without them replayed with them.
    assert "--snapshot-every-n-epochs 0" in cmd


@pytest.mark.unit
def test_build_train_labelfree_command_records_explicit_zero_min_delta(tmp_path):
    """min_delta=0.0 with early stopping on must be written: the CLI default is 1e-4, not 0."""
    cmd = build_train_labelfree_command(_project_request(tmp_path, early_stop_patience=12, early_stop_min_delta=0.0))

    assert "--early-stop-patience 12" in cmd
    assert "--early-stop-min-delta 0.0" in cmd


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


@pytest.mark.unit
def test_build_train_labelfree_command_emits_pinned_holdout_and_tile_gate(tmp_path):
    """A pinned holdout and the per-tile gate both decide what trains, so both replay."""
    request = _project_request(
        tmp_path,
        holdout_stems=["S0_T0001", "S3_T0001"],
        include_stems=["B2"],
        tile_cnr_gate=True,
        tile_cnr_min=1.5,
        tile_cnr_fl_source="preprocessed",
    )
    cmd = build_train_labelfree_command(request)

    assert "--holdout-stems S0_T0001,S3_T0001" in cmd
    assert "--include-stems B2" in cmd
    assert "--tile-cnr-gate True --tile-cnr-min 1.5" in cmd
    assert "--tile-cnr-fl-source preprocessed" in cmd


@pytest.mark.unit
def test_build_train_labelfree_command_omits_mitotic_levers_by_default(tmp_path):
    """Every mitotic lever defaults off and stays out of a plain recipe."""
    cmd = build_train_labelfree_command(_project_request(tmp_path))

    for flag in (
        "--holdout-stems",
        "--include-stems",
        "--tile-cnr-gate",
        "--mitotic-centered-fraction",
        "--shallow-centered-fraction",
        "--mitotic-weight",
        "--perceptual-weight",
        "--hf-weight",
        "--adv-weight",
    ):
        assert flag not in cmd


@pytest.mark.unit
def test_build_train_labelfree_command_emits_mitotic_levers_when_set(tmp_path):
    """Centred crops, voxel weighting and the three texture terms reproduce with their sub-flags."""
    request = _project_request(
        tmp_path,
        mitotic_centered_fraction=0.5,
        mitotic_center_jitter=4,
        mitotic_center_pad=False,
        shallow_centered_fraction=0.25,
        mitotic_weight=3.0,
        perceptual_weight=0.3,
        perceptual_gate="mitotic",
        hf_weight=1.0,
        hf_sigma=2.5,
        adv_weight=0.2,
        adv_lr=5e-5,
        adv_gate="mitotic",
    )
    cmd = build_train_labelfree_command(request)

    assert "--mitotic-centered-fraction 0.5 --mitotic-center-jitter 4 --mitotic-center-pad False" in cmd
    assert "--shallow-centered-fraction 0.25" in cmd
    assert "--mitotic-weight 3.0" in cmd
    assert "--perceptual-weight 0.3 --perceptual-gate mitotic" in cmd
    assert "--hf-weight 1.0 --hf-sigma 2.5" in cmd
    assert "--adv-weight 0.2 --adv-lr 5e-05 --adv-gate mitotic" in cmd


# ---- run.sh replays the request it was written from ----
# Every field of the request is put through the written command and the real console and has to come back as it was,
# or is named below with the reason it is not checked. A new field has to reach the command before these tests pass.

# Fields `bfs train_labelfree` has no option for: only the Python API sets them, so no command can carry them.
_NO_CLI_OPTION = ("use_amp", "seg_eval_save_predictions", "eval_skip_classes")
# Fields that are not a setting of the training run.
_NOT_A_RUN_SETTING = (
    "analysis_id",  # generated for each request
    "run_id",  # generated for each request
    "config_path",  # request bookkeeping; the trainer reads neither
    "config_hash",
    "project_root",  # anchors a relative output_dir; the command carries the resolved one
    "base_model",  # a label the CLI derives from --init
    "dry_run",  # a dry run stages the data and stops; its run.sh is the command that trains
)
_REPLAYED_FIELDS = tuple(
    f.name
    for f in dataclasses.fields(LabelFreeTrainingRequest)
    if f.name not in _NO_CLI_OPTION and f.name not in _NOT_A_RUN_SETTING
)
# The option that sets a field, where it is not the field's own name.
_CLI_OPTION = {"base_ckpt": "init", "use_gpu": "gpu"}


def _replay_base(root):
    return {
        "dataset_dirs": [root / "data"],
        "base_ckpt": root / "init.ckpt",
        "output_dir": root / "out",
        "model_name": "arm",
    }


def _other_values(root):
    """Values other than the default for the fields that are not a plain number or switch."""
    return {
        "project_dirs": [[root / "plate one", root / "plate2"]],
        "training_csv": [root / "projects.csv"],
        "compartment": ["cell"],
        "fl_source": ["Raw Crop"],
        "use_aligned": ["aligned", "unaligned"],
        "gold_fl_source": ["Raw_Crop"],
        "dataset_dirs": [[root / "more", root / "data"]],
        "input_suffix": ["_bf.tif"],
        "target_suffix": ["_fl.tif"],
        "base_ckpt": [root / "other.ckpt"],
        "model_name": ["arm b"],
        "roi_size": [(16, 64, 64)],
        "loss": ["mse", "l1_msssim", "l1_grad", "l1_boundary", "l1grad_boundary"],
        "perceptual_gate": ["mitotic"],
        "adv_gate": ["mitotic"],
        "tversky_gate": ["mask"],
        "holdout_stems": [["B2-2_S0", "fovA_t0"]],
        "include_stems": [["B2-2_S0", "fovA_t0"]],
        "cnr_gate_fl_source": ["preprocessed", ""],
        "tile_cnr_fl_source": ["preprocessed", ""],
        "patch_sampling": ["random"],
        "aug_gamma": [None, (0.8, 1.2)],
        "noise_aug_f_range": [(0.05, 0.9)],
        "noise_aug_camera": [(120.0, 0.3, 2.0)],
        "noise_aug_native_dirs": [[root / "native a", root / "native_b"]],
        "holdout_copy_dirs": [[root / "dim copies"]],
        "lr_schedule": ["plateau", "constant", "exponential"],
        "gpu_devices": [[1, 0]],
        "seg_eval_out_min": [0.0, 12.5],
        "seg_eval_out_max": [0.0, 4000.0],
        "interphase_class": ["resting"],
        "class_fraction_rules": [["mitotic>=1:0.3", "apoptosis>=1:0.1"]],
        "predictions_csv": [root / "predictions.csv"],
        "output_dir": [root / "elsewhere"],
    }


def _in_effect_with(root):
    """The settings that bring a field into effect, for the fields the trainer reads only with another option on.

    The command leaves such a field out while it is not in effect. Each entry is one way of bringing it into effect.
    """
    noise = {"noise_aug": True, "noise_aug_camera": (100.0, 0.25, 1.5), "noise_aug_native_dirs": [root / "native"]}
    centred = [{"mitotic_centered_fraction": 0.5}, {"shallow_centered_fraction": 0.2}]
    return {
        "from_scratch": [{}, {"base_ckpt": None}],
        "base_ckpt": [{}, {"from_scratch": True}],
        "patches_per_volume": [{"patch_sampling": "random"}],
        "msssim_weight": [{"loss": "l1_msssim"}],
        "msssim_warmup_epochs": [{"loss": "l1_msssim"}],
        "grad_weight": [{"loss": "l1_grad"}, {"loss": "l1grad_boundary"}],
        "grad_z_weight": [{"loss": "l1_grad"}, {"loss": "l1grad_boundary"}],
        "boundary_weight_alpha": [{"loss": "l1_boundary"}, {"loss": "l1grad_boundary"}],
        "boundary_weight_sigma": [{"loss": "l1_boundary"}, {"loss": "l1grad_boundary"}],
        "tversky_alpha": [{"dice_weight": 0.2}],
        "tversky_beta": [{"dice_weight": 0.2}],
        "dice_foreground_pctl": [{"dice_weight": 0.2}],
        "tversky_gate": [{"dice_weight": 0.2}],
        "deep_supr_num": [{"deep_supervision": True}],
        "tile_cnr_min": [{"tile_cnr_gate": True}],
        "tile_cnr_fl_source": [{"tile_cnr_gate": True}],
        "mitotic_center_jitter": centred,
        "mitotic_center_pad": centred,
        "perceptual_gate": [{"perceptual_weight": 0.1}],
        "hf_sigma": [{"hf_weight": 0.1}],
        "adv_lr": [{"adv_weight": 0.05}],
        "adv_gate": [{"adv_weight": 0.05}],
        "interphase_class": [{"oversample_fraction": 0.3}, {"class_fraction_rules": ["mitotic>=1:0.3"]}],
        "noise_aug": [{k: v for k, v in noise.items() if k != "noise_aug"}],
        "noise_aug_prob": [noise],
        "noise_aug_f_range": [noise],
        "noise_aug_camera": [noise],
        "noise_aug_native_dirs": [noise],
    }


def _switch_and_number_values(default):
    """Values other than the default for a switch or a number: the other state, or 0, 1 and one more.

    0 and 1 are the two values a "written only when set" rule leaves out, which is how a flag gets dropped.
    """
    if isinstance(default, bool):
        return [not default]
    if isinstance(default, int):
        return [v for v in (0, 1, default + 2) if v != default]
    if isinstance(default, float):
        return [v for v in dict.fromkeys((0.0, 1.0, default / 2 or 0.25)) if v != default]
    return []


def _replay(command, monkeypatch):
    """The request `bfs train_labelfree` builds when the written command goes through the real console."""
    fire = pytest.importorskip("fire")
    from bfs2 import cli
    from bfs2.cli_entry import BFS2Console

    captured = {}

    def fake_run(request, progress_callback=None):
        captured["request"] = request
        return SimpleNamespace(success=True)

    monkeypatch.setattr(cli, "run_labelfree_training", fake_run)
    monkeypatch.setattr(cli, "_print_result", lambda *a, **k: None)
    tokens = shlex.split(command)
    assert tokens[:2] == ["bfs", "train_labelfree"]
    fire.Fire(BFS2Console(), command=tokens[1:])
    return captured["request"]


def _not_replayed(request, again):
    return {
        name: (getattr(request, name), getattr(again, name))
        for name in _REPLAYED_FIELDS
        if getattr(request, name) != getattr(again, name)
    }


@pytest.mark.unit
def test_the_fields_left_out_of_the_replay_check_are_the_ones_the_cli_cannot_set():
    """Every option of `bfs train_labelfree` is a field the replay tests check, apart from --dry-run and --verbose."""
    import inspect

    from bfs2.cli import BFS2CLI

    options = set(inspect.signature(BFS2CLI.train_labelfree).parameters) - {"self"}
    names = {f.name for f in dataclasses.fields(LabelFreeTrainingRequest)}

    assert set(_NO_CLI_OPTION) | set(_NOT_A_RUN_SETTING) <= names
    assert not {name for name in _NO_CLI_OPTION if _CLI_OPTION.get(name, name) in options}
    assert options - {_CLI_OPTION.get(name, name) for name in _REPLAYED_FIELDS} == {"dry_run", "verbose"}


@pytest.mark.unit
def test_the_written_command_replays_a_request_left_at_its_defaults(tmp_path, monkeypatch):
    """A flag left out is replayed at the CLI default, so that default has to be the request's own."""
    request = LabelFreeTrainingRequest(**_replay_base(tmp_path.resolve()))

    assert not _not_replayed(request, _replay(build_train_labelfree_command(request), monkeypatch))


@pytest.mark.unit
@pytest.mark.parametrize("name", _REPLAYED_FIELDS)
def test_the_written_command_replays_every_field_of_the_request(tmp_path, monkeypatch, name):
    """run.sh carries each setting at every value: replayed, the command builds the request it was written from.

    It left out --eval-every-n-epochs at 1 and --snapshot-every-n-epochs at 0, and both default to 5, so a replay
    evaluated every fifth epoch (and could keep another best epoch) and wrote snapshots the run had turned off.
    """
    root = tmp_path.resolve()
    field = next(f for f in dataclasses.fields(LabelFreeTrainingRequest) if f.name == name)
    default = field.default if field.default is not dataclasses.MISSING else field.default_factory()
    chosen = _other_values(root).get(name)
    values = chosen if chosen is not None else _switch_and_number_values(default)
    assert values, f"{name} has no value to replay: add one to _other_values."

    replayed = 0
    for effect in _in_effect_with(root).get(name, [{}]):
        for value in values:
            assert value != default
            try:
                request = LabelFreeTrainingRequest(**{**_replay_base(root), **effect, name: value})
            except ValueError:
                # 0 or 1 is not a value every number takes; a value chosen by hand has to be one the request takes.
                assert chosen is None, f"{name}={value!r} is refused by the request."
                continue
            changed = _not_replayed(request, _replay(build_train_labelfree_command(request), monkeypatch))
            assert not changed, f"{name}={value!r} with {effect} is replayed as {changed}"
            replayed += 1
    assert replayed, f"The request refused every value tried for {name}."
