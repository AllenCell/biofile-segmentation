"""Training recipe export for label-free fine-tuning.

Writes a self-contained, runnable record (``recipe.md`` + ``run.sh``) into every
trained model directory so the run can be reproduced outside this environment.
The recipe captures the resolved configuration and an exact, copy-pasteable
``bfs train_labelfree ...`` command rebuilt from the request fields.
"""

from __future__ import annotations

import shlex
from pathlib import Path

from bfs2.types.requests import LabelFreeTrainingRequest

__all__ = ["build_train_labelfree_command", "export_training_recipe"]

# Conda environment used to run the main pipeline (see CLAUDE.md dual-env note).
_CONDA_ENV = "bfs2"
# Load Conda's shell hook so `conda activate` works in a non-interactive script (a bare
# `conda activate` fails when the shell RC that defines the function has not been sourced).
_CONDA_INIT = 'source "$(conda info --base)/etc/profile.d/conda.sh"'


def _q(value: object) -> str:
    """Shell-quote a single token (quotes paths/values containing spaces)."""
    return shlex.quote(str(value))


def _join_paths(paths: list[Path]) -> str:
    """Join a list of paths into a single comma-separated, shell-safe token."""
    return ",".join(str(p) for p in paths)


def build_train_labelfree_command(request: LabelFreeTrainingRequest) -> str:
    """Build an exact, copy-pasteable ``bfs train_labelfree`` command.

    Reconstructs the CLI invocation from the resolved request fields so the run
    can be reproduced. Paths (including comma-joined lists) are shell-quoted, so
    spaces in any path survive a copy-paste into a shell.

    Args:
        request: The resolved label-free training request.

    Returns:
        A single-line shell command string.
    """
    parts: list[str] = ["bfs", "train_labelfree"]

    # --- Data source: project mode and/or suffix mode. ---
    if request.project_dirs:
        parts += ["--project-dirs", _q(_join_paths(request.project_dirs))]
    if request.training_csv is not None:
        parts += ["--training-csv", _q(request.training_csv)]
    if request.dataset_dirs:
        parts += ["--dataset-dirs", _q(_join_paths(request.dataset_dirs))]

    # --- Initialization (fine-tune | scratch+default-arch | scratch+ckpt-arch). ---
    if request.from_scratch:
        if request.base_ckpt is not None:
            # Random weights using this checkpoint's architecture.
            parts += ["--init", _q(str(request.base_ckpt)), "--from-scratch", "True"]
        else:
            parts += ["--init", "scratch"]
    else:
        parts += ["--init", _q(str(request.base_ckpt) if request.base_ckpt else "")]

    # --- Target selection. ---
    parts += ["--compartment", _q(request.compartment)]
    parts += ["--fl-source", _q(request.fl_source)]
    parts += ["--use-aligned", _q(request.use_aligned)]

    # --- Suffix-mode pairing. ---
    parts += ["--input-suffix", _q(request.input_suffix)]
    parts += ["--target-suffix", _q(request.target_suffix)]

    # --- Output / naming. ---
    parts += ["--output-dir", _q(request.output_dir)]
    parts += ["--model-name", _q(request.model_name)]

    # --- Patch sampling / sliding-window inference. ---
    if request.roi_size:
        parts += ["--roi-size", _q(",".join(str(v) for v in request.roi_size))]
    parts += ["--overlap", str(request.overlap)]
    parts += ["--sw-batch-size", str(request.sw_batch_size)]
    # The model's input frame count: replaying without it trains a different (single-frame) model.
    if request.temporal_context:
        parts += ["--temporal-context", str(request.temporal_context)]

    # --- High-performance tiled training. ---
    parts += ["--patch-sampling", _q(request.patch_sampling)]
    parts += ["--tile-overlap", str(request.tile_overlap)]
    parts += ["--gpu-resident-stacks", str(request.gpu_resident_stacks)]
    parts += ["--prefetch", str(request.prefetch)]

    # --- On-GPU augmentation. ---
    parts += ["--augment", str(request.augment)]
    if request.aug_gamma is None:
        parts += ["--aug-gamma", _q("")]
    else:
        parts += ["--aug-gamma", _q(f"{request.aug_gamma[0]},{request.aug_gamma[1]}")]
    parts += ["--aug-flip", str(request.aug_flip)]
    parts += ["--aug-rot90", str(request.aug_rot90)]
    parts += ["--aug-noise-std", str(request.aug_noise_std)]
    # Simulated dim transmitted light, held-out copies and the EMA: replayed only when used, so a run without them
    # keeps its exact line.
    if request.noise_aug:
        parts += ["--noise-aug", "True", "--noise-aug-prob", str(request.noise_aug_prob)]
        parts += ["--noise-aug-f-range", _q(f"{request.noise_aug_f_range[0]},{request.noise_aug_f_range[1]}")]
        parts += ["--noise-aug-camera", _q(",".join(str(v) for v in request.noise_aug_camera))]
        parts += ["--noise-aug-native-dirs", _q(",".join(str(d) for d in request.noise_aug_native_dirs))]
    if request.holdout_copy_dirs:
        parts += ["--holdout-copy-dirs", _q(",".join(str(d) for d in request.holdout_copy_dirs))]
    if request.ema_decay:
        parts += ["--ema-decay", str(request.ema_decay)]

    # --- LR schedule. ---
    parts += ["--lr-schedule", _q(request.lr_schedule)]
    parts += ["--warmup-frac", str(request.warmup_frac)]
    parts += ["--lr-peak", str(request.lr_peak)]
    parts += ["--min-lr-ratio", str(request.min_lr_ratio)]
    parts += ["--exponential-gamma", str(request.exponential_gamma)]
    parts += ["--grad-accum-steps", str(request.grad_accum_steps)]

    # --- Hyperparameters. ---
    parts += ["--n-epochs", str(request.n_epochs)]
    parts += ["--learning-rate", str(request.learning_rate)]
    parts += ["--weight-decay", str(request.weight_decay)]
    parts += ["--batch-size", str(request.batch_size)]
    # patches_per_volume only applies to random sampling; tiling covers the whole stack.
    if request.patch_sampling != "tile":
        parts += ["--patches-per-volume", str(request.patches_per_volume)]
    parts += ["--loss", _q(request.loss)]
    if request.loss == "l1_msssim":
        parts += ["--msssim-weight", str(request.msssim_weight)]
        if request.msssim_warmup_epochs and request.msssim_warmup_epochs > 0:
            parts += ["--msssim-warmup-epochs", str(request.msssim_warmup_epochs)]
    if request.loss == "l1_grad":
        parts += ["--grad-weight", str(request.grad_weight), "--grad-z-weight", str(request.grad_z_weight)]
    if request.loss == "l1_boundary":
        parts += [
            "--boundary-weight-alpha",
            str(request.boundary_weight_alpha),
            "--boundary-weight-sigma",
            str(request.boundary_weight_sigma),
        ]
    if request.loss == "l1grad_boundary":
        parts += [
            "--grad-weight",
            str(request.grad_weight),
            "--grad-z-weight",
            str(request.grad_z_weight),
            "--boundary-weight-alpha",
            str(request.boundary_weight_alpha),
            "--boundary-weight-sigma",
            str(request.boundary_weight_sigma),
        ]
    if request.dice_weight and request.dice_weight > 0:
        parts += [
            "--dice-weight",
            str(request.dice_weight),
            "--tversky-alpha",
            str(request.tversky_alpha),
            "--tversky-beta",
            str(request.tversky_beta),
            "--dice-foreground-pctl",
            str(request.dice_foreground_pctl),
            "--tversky-gate",
            _q(request.tversky_gate),
        ]
    if request.deep_supervision:
        parts += ["--deep-supervision", "True", "--deep-supr-num", str(request.deep_supr_num)]
    # Efficiency knobs default on; emit only when disabled so recipes stay minimal but reproducible.
    if not request.torch_compile:
        parts += ["--torch-compile", "False"]
    if not request.channels_last:
        parts += ["--channels-last", "False"]
    if not request.cache_normalized_stacks:
        parts += ["--cache-normalized-stacks", "False"]
    if request.grad_clip_norm and request.grad_clip_norm > 0:
        parts += ["--grad-clip-norm", str(request.grad_clip_norm)]
    parts += ["--test-split", str(request.test_split)]
    # A pinned holdout overrides test_split; without it the recipe re-draws a random split.
    if request.holdout_stems:
        parts += ["--holdout-stems", _q(",".join(request.holdout_stems))]
    if request.include_stems:
        parts += ["--include-stems", _q(",".join(request.include_stems))]
    # Low-CNR crop gate changes which crops train, so record it whenever active (default on).
    if request.cnr_gate:
        parts += ["--cnr-gate", "True"]
        parts += ["--cnr-gate-min", str(request.cnr_gate_min)]
        parts += ["--cnr-gate-min-good-fraction", str(request.cnr_gate_min_good_fraction)]
        if request.cnr_gate_fl_source != "raw":
            parts += ["--cnr-gate-fl-source", _q(request.cnr_gate_fl_source)]
        if request.cnr_gate_require_both:
            parts += ["--cnr-gate-require-both", "True"]
    else:
        # The CLI default is on: an omitted flag would re-enable the gate on replay.
        parts += ["--cnr-gate", "False"]
    if request.tile_cnr_gate:
        parts += ["--tile-cnr-gate", "True", "--tile-cnr-min", str(request.tile_cnr_min)]
        if request.tile_cnr_fl_source != "raw":
            parts += ["--tile-cnr-fl-source", _q(request.tile_cnr_fl_source)]
    parts += ["--recursive", str(request.recursive)]

    # --- Mitotic levers (all default off; each changes what a gradient step sees or rewards). ---
    if request.mitotic_centered_fraction:
        parts += ["--mitotic-centered-fraction", str(request.mitotic_centered_fraction)]
    # Mitotic-centred and shallow-centred crops are placed with the same jitter and padding.
    if request.mitotic_centered_fraction or request.shallow_centered_fraction:
        parts += ["--mitotic-center-jitter", str(request.mitotic_center_jitter)]
        if not request.mitotic_center_pad:
            parts += ["--mitotic-center-pad", "False"]
    if request.shallow_centered_fraction:
        parts += ["--shallow-centered-fraction", str(request.shallow_centered_fraction)]
    if request.mitotic_weight != 1.0:
        parts += ["--mitotic-weight", str(request.mitotic_weight)]
    if request.perceptual_weight:
        parts += ["--perceptual-weight", str(request.perceptual_weight)]
        if request.perceptual_gate != "none":
            parts += ["--perceptual-gate", _q(request.perceptual_gate)]
    if request.hf_weight:
        parts += ["--hf-weight", str(request.hf_weight), "--hf-sigma", str(request.hf_sigma)]
    if request.adv_weight:
        parts += ["--adv-weight", str(request.adv_weight), "--adv-lr", str(request.adv_lr)]
        if request.adv_gate != "none":
            parts += ["--adv-gate", _q(request.adv_gate)]

    # --- Compute. ---
    parts += ["--gpu", str(request.use_gpu)]
    parts += ["--gpu-device", str(request.gpu_device)]
    if request.gpu_devices:
        parts += ["--gpu-devices", _q(",".join(str(d) for d in request.gpu_devices))]
    parts += ["--seed", str(request.seed)]

    # --- Held-out segmentation eval (captured so the fixed contrast stretch reproduces). ---
    parts += ["--seg-eval", str(request.seg_eval)]
    if request.gold_fl_source:
        parts += ["--gold-fl-source", _q(request.gold_fl_source)]
    if request.require_gold_masks:
        parts += ["--require-gold-masks", "True"]
    if request.seg_eval_save_float32:
        parts += ["--seg-eval-save-float32", "True"]
    if not request.seg_eval_cell_composite:
        parts += ["--seg-eval-cell-composite", "False"]
    if request.seg_eval_out_min is not None:
        parts += ["--seg-eval-out-min", str(request.seg_eval_out_min)]
    if request.seg_eval_out_max is not None:
        parts += ["--seg-eval-out-max", str(request.seg_eval_out_max)]
    parts += ["--seg-eval-out-max-percentile", str(request.seg_eval_out_max_percentile)]
    if request.seg_eval_out_min_mode_offset_bins:
        parts += ["--seg-eval-out-min-mode-offset-bins", str(request.seg_eval_out_min_mode_offset_bins)]

    # --- Phenotype oversampling (omitted at off/default values to keep recipes clean). ---
    if request.oversample_fraction:
        parts += ["--oversample-fraction", str(request.oversample_fraction)]
    # interphase_class only matters when oversampling is active (by fraction or by rules); emit it if non-default.
    if (request.oversample_fraction or request.class_fraction_rules) and request.interphase_class != "interphase":
        parts += ["--interphase-class", _q(request.interphase_class)]
    if request.class_fraction_rules:
        parts += ["--class-fraction-rules", _q(";".join(request.class_fraction_rules))]
    # Not tied to oversampling: the mitotic-centred crops, the mitotic voxel weight, the mitotic gates and the
    # held-out segmentation eval all read the classifier predictions through this threshold.
    if request.class_min_confidence:
        parts += ["--class-min-confidence", str(request.class_min_confidence)]
    if request.predictions_csv is not None:
        parts += ["--predictions-csv", _q(request.predictions_csv)]

    # --- Early stop, snapshots and the held-out loss interval. All three default on (patience 12, every 5 epochs),
    # so each is written whatever its value: left out at 0 or at 1, it would replay at its default. ---
    if request.early_stop_patience:
        parts += ["--early-stop-patience", str(request.early_stop_patience)]
        # Always written: the CLI default is 1e-4, so an explicit 0.0 would otherwise replay differently.
        parts += ["--early-stop-min-delta", str(request.early_stop_min_delta)]
    else:
        parts += ["--early-stop-patience", "0"]
    parts += ["--snapshot-every-n-epochs", str(request.snapshot_every_n_epochs)]
    parts += ["--eval-every-n-epochs", str(request.eval_every_n_epochs)]

    return " ".join(parts)


def _data_source_desc(request: LabelFreeTrainingRequest) -> str:
    """Human-readable description of the configured training data source."""
    bits: list[str] = []
    if request.project_dirs:
        bits.append("project_dirs=" + _join_paths(request.project_dirs))
    if request.training_csv is not None:
        bits.append(f"training_csv={request.training_csv}")
    if request.dataset_dirs:
        bits.append("dataset_dirs=" + _join_paths(request.dataset_dirs))
    return "; ".join(bits) if bits else "(none)"


def export_training_recipe(
    request: LabelFreeTrainingRequest,
    output_root: Path,
    *,
    extra: dict | None = None,
) -> Path:
    """Write a runnable training recipe (``recipe.md`` + ``run.sh``).

    Produces a self-contained record of a label-free training run: the resolved
    configuration as a table and an exact ``bfs train_labelfree ...`` command.
    Never calls ``datetime.now()``; an optional ``extra["timestamp"]`` is used
    if present, otherwise the timestamp is reported as ``"unknown"``.

    Args:
        request: The resolved label-free training request.
        output_root: The trained model directory to write into.
        extra: Optional metadata; ``"timestamp"`` is rendered in the header.

    Returns:
        Path to the written ``recipe.md``.
    """
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    timestamp = "unknown"
    if extra and extra.get("timestamp"):
        timestamp = str(extra["timestamp"])

    command = build_train_labelfree_command(request)
    init = "scratch" if request.from_scratch else (request.base_ckpt.name if request.base_ckpt else "scratch")
    roi = ",".join(str(v) for v in request.roi_size) if request.roi_size else "default"

    rows: list[tuple[str, str]] = [
        ("data source", _data_source_desc(request)),
        ("compartment", request.compartment),
        ("fl_source", request.fl_source),
        ("use_aligned", request.use_aligned),
        ("init", init),
        ("model_name", request.model_name),
        ("roi_size (patch, from ckpt)", roi),
        ("n_epochs", str(request.n_epochs)),
        ("learning_rate", str(request.learning_rate)),
        ("weight_decay", str(request.weight_decay)),
        ("batch_size", str(request.batch_size)),
        ("patch_sampling", request.patch_sampling),
    ]
    if request.temporal_context:
        rows.append(("temporal_context (frames each side of t)", str(request.temporal_context)))
    # Show only the sampler that is actually in effect: full-coverage tiling uses
    # tile_overlap; random sampling uses patches_per_volume (the other is ignored).
    if request.patch_sampling == "tile":
        rows.append(("tile_overlap (training)", str(request.tile_overlap)))
    else:
        rows.append(("patches_per_volume", str(request.patches_per_volume)))
    rows += [
        ("overlap (sliding-window inference)", str(request.overlap)),
        (
            "loss",
            request.loss
            + (f" (msssim_weight={request.msssim_weight})" if request.loss == "l1_msssim" else "")
            + (
                f" (grad_weight={request.grad_weight}, grad_z_weight={request.grad_z_weight})"
                if request.loss in ("l1_grad", "l1grad_boundary")
                else ""
            )
            + (
                f" + tversky(dice_weight={request.dice_weight}, alpha={request.tversky_alpha}, "
                f"beta={request.tversky_beta}, gate={request.tversky_gate})"
                if request.dice_weight and request.dice_weight > 0
                else ""
            ),
        ),
        ("deep_supervision", f"{request.deep_supervision} (heads={request.deep_supr_num})"),
        ("lr_schedule", request.lr_schedule),
        ("test_split", str(request.test_split)),
        ("seed", str(request.seed)),
        ("gpu", f"{request.use_gpu} (device {request.gpu_device})"),
    ]
    if request.gpu_devices:
        rows.append(("gpu_devices (DataParallel)", ",".join(str(d) for d in request.gpu_devices)))

    lines: list[str] = [
        f"# Training Recipe: {request.model_name}",
        "",
        f"- Generated: {timestamp}",
        f"- Base model: {request.base_model}",
        "",
        "## Configuration",
        "",
        "| Parameter | Value |",
        "| --- | --- |",
    ]
    lines += [f"| {name} | {value} |" for name, value in rows]
    lines += [
        "",
        "## Reproduce this run",
        "",
        "```bash",
        command,
        "```",
        "",
        "## Run outside Claude",
        "",
        f"```bash\n{_CONDA_INIT}\nconda activate {_CONDA_ENV}\n{command}\n```",
        "",
    ]

    recipe_path = output_root / "recipe.md"
    recipe_path.write_text("\n".join(lines), encoding="utf-8", newline="\n")

    # Plain-text training record (recipe.txt) — same content without markdown, so the run
    # is documented in a universally-readable file alongside recipe.md.
    txt_lines = [
        f"TRAINING RECIPE: {request.model_name}",
        f"Generated: {timestamp}",
        f"Base model: {request.base_model}",
        "",
        "Configuration:",
    ]
    width = max(len(name) for name, _ in rows)
    txt_lines += [f"  {name.ljust(width)} : {value}" for name, value in rows]
    txt_lines += ["", "Reproduce this run:", f"  {_CONDA_INIT}", f"  conda activate {_CONDA_ENV}", f"  {command}", ""]
    recipe_txt = output_root / "recipe.txt"
    recipe_txt.write_text("\n".join(txt_lines), encoding="utf-8", newline="\n")

    run_sh = output_root / "run.sh"
    script = "\n".join(
        [
            "#!/usr/bin/env bash",
            "set -euo pipefail",
            _CONDA_INIT,
            f"conda activate {_CONDA_ENV}",
            command,
            "",
        ]
    )
    run_sh.write_text(script, encoding="utf-8", newline="\n")

    return recipe_path
