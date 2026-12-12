"""
Fine-tune a label-free (brightfield -> fluorescence) model from BFS volumes.

Pipeline: collect 3D ``(input, target)`` volume pairs across dataset directories,
split them at the volume level into train/test, then fine-tune the registry-selected
backbone (a MONAI ``DynUNet`` for ``acm_v2``/``anm``) on random 3D patches with an
MSE/L1 regression loss, starting from a released checkpoint's weights. The trained
model is written as ``<run>_epoch<NNN>.ckpt`` + ``config.yaml`` so it drops directly into the
label-free preprocessing path (:class:`bfs2.preprocessing.label_free_prediction.LabelFreePredictor`).

Staging (collection + split, :func:`prepare_lf_staging`) is GPU-free and unit-tested;
:func:`finetune_labelfree` requires torch + GPU.
"""

from __future__ import annotations

import contextlib
import math
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import tifffile

from bfs2.training.labelfree_arch import (
    BACKBONE_PREFIX,
    emit_inference_config,
    inflate_input_weights,
    plan_input_inflation,
    read_checkpoint_arch,
    reconstruct_backbone,
    resolve_roi_size,
)
from bfs2.utils.logging_setup import get_logger

logger = get_logger(__name__)

#: Intra-epoch progress is logged every this many optimizer steps.
_LOG_EVERY_STEPS = 50

# Weights the trainer creates rather than loads (a from-scratch backbone, deep-supervision heads, the texture critic)
# are drawn from request.seed + one of these, apart from the tile and augmentation generators.
_BACKBONE_INIT_SEED_OFFSET = 0x4249
_CRITIC_INIT_SEED_OFFSET = 0x4352
# `bfs train_labelfree_select` trains its candidates on threads of one process, and they share the generator.
_NEW_WEIGHTS_LOCK = threading.Lock()


@contextlib.contextmanager
def _seeded_new_weights(seed: int):  # pragma: no cover - requires torch
    """Draw the weights of every module created inside the block from ``seed``.

    ``torch.nn`` fills a new module from PyTorch's process-wide CPU generator, which starts in a different state in
    every process and which ``--seed`` does not otherwise reach. One thread is in the block at a time, and the
    generator is put back afterwards, so nothing else that draws from it changes.
    """
    import torch

    with _NEW_WEIGHTS_LOCK:
        state = torch.get_rng_state()
        torch.default_generator.manual_seed(int(seed))
        try:
            yield
        finally:
            torch.set_rng_state(state)


def _primary_output(z):
    """Reduce a backbone's forward output to the single prediction tensor.

    A MONAI ``DynUNet`` returns the output tensor directly (returned unchanged). ViT / masked-
    autoencoder backbones (e.g. ``cyto_dl`` ``HieraMAE``) may return a ``(out, ...)`` tuple/list
    or a ``{head: out}`` dict; take the first element / value so the training forward matches the
    inference forward regardless of backbone family. Torch-free (isinstance only) so it is unit-
    testable without a GPU.
    """
    if isinstance(z, (tuple, list)):
        return z[0]
    if isinstance(z, dict):
        return next(iter(z.values()))
    return z


@dataclass
class LFSourcePair:
    """A single 3D ``(input, target)`` sample for label-free training."""

    stem: str
    input_path: Path
    target_path: Path
    dataset_dir: Path | None = None
    # Temporal context k > 0: the brightfield frames t-k..t+k (input_path in the middle), oldest
    # first, which become the model's input channels. Empty = input_path alone.
    context_paths: tuple[Path, ...] = ()


@dataclass
class LFStagingInfo:
    """Result of collecting and splitting label-free source volumes."""

    train_pairs: list[LFSourcePair] = field(default_factory=list)
    test_pairs: list[LFSourcePair] = field(default_factory=list)
    n_source_volumes: int = 0
    training_set_csv: Path | None = None
    n_rejected_cnr: int = 0  # crops dropped by the low-CNR gate (0 when the gate is off)
    crop_cnr_gate_csv: Path | None = None  # per-crop CNR report (written when the gate runs)


@dataclass
class LFTrainOutcome:
    """Result of a label-free fine-tuning run."""

    model_path: Path
    train_losses: list[float] = field(default_factory=list)
    test_losses: list[float] = field(default_factory=list)
    loss_curve_path: Path | None = None
    # {"volume": {"psnr": ..., "pearson": ..., "mse": ...}}
    eval_metrics: dict[str, dict[str, float]] = field(default_factory=dict)
    # Run report (training_report.md/json) + any timestamped epoch snapshots.
    report_md_path: Path | None = None
    report_json_path: Path | None = None
    snapshots_dir: Path | None = None


def collect_lf_pairs(
    dataset_dirs: list[Path],
    input_suffix: str,
    target_suffix: str,
    recursive: bool = True,
) -> list[LFSourcePair]:
    """Discover ``(input, target)`` volume pairs across one or more directories.

    Targets are located by ``target_suffix``; the matching input is derived from the
    stem. Targets whose input partner is missing are skipped with a warning.

    Raises:
        ValueError: If ``dataset_dirs`` is empty.
    """
    if not dataset_dirs:
        raise ValueError("dataset_dirs is empty; provide at least one directory of input/target pairs.")

    pairs: list[LFSourcePair] = []
    for raw_dir in dataset_dirs:
        dataset_dir = Path(raw_dir)
        if not dataset_dir.is_dir():
            logger.warning("Skipping dataset_dir (not a directory): %s", dataset_dir)
            continue

        target_paths = dataset_dir.rglob(f"*{target_suffix}") if recursive else dataset_dir.glob(f"*{target_suffix}")
        for target_path in sorted(target_paths):
            stem = target_path.name[: -len(target_suffix)]
            input_path = target_path.parent / f"{stem}{input_suffix}"
            if not input_path.exists():
                logger.warning("No input for target %s (expected %s); skipping.", target_path, input_path)
                continue
            pairs.append(
                LFSourcePair(stem=stem, input_path=input_path, target_path=target_path, dataset_dir=dataset_dir)
            )

    logger.info("Collected %d label-free pair(s) from %d directory(ies).", len(pairs), len(dataset_dirs))
    return pairs


def _split_pairs(
    pairs: list[LFSourcePair],
    test_split: float,
    seed: int,
    holdout_stems: list[str] | None = None,
) -> tuple[list[LFSourcePair], list[LFSourcePair]]:
    """Split source pairs into (train, test) at the volume level.

    When ``holdout_stems`` is non-empty it PINS the test set: a pair is test when any entry is a
    substring of its ``stem`` (so a full stem or a scene prefix both work), and every other pair
    trains -- ignoring ``test_split``. This keeps the held-out set identical as the training set
    grows (a learning curve needs a fixed test set; a fractional split cannot guarantee that).
    Otherwise falls back to the seeded random fractional split. Keeps at least one training volume;
    only holds out a test set when >1 volume.
    """
    if not pairs:
        return [], []
    if holdout_stems:
        held = [s for s in holdout_stems if s]
        test = [p for p in pairs if any(s in p.stem for s in held)]
        train = [p for p in pairs if not any(s in p.stem for s in held)]
        # A pinned holdout that pins nothing would silently train on the stacks meant to be held out.
        unmatched = [s for s in held if not any(s in p.stem for p in pairs)]
        if not test:
            raise ValueError(
                f"holdout_stems={held!r} matched none of the {len(pairs)} discovered pair(s), so nothing "
                f"would be held out. Example stems: {[p.stem for p in pairs[:3]]!r}. Check the spelling, "
                f'or pass the list as one quoted string: --holdout-stems "a;b".'
            )
        if unmatched:
            logger.warning(f"holdout_stems entries matched no discovered pair and hold out nothing: {unmatched!r}")
        return train, test
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(pairs))
    n_test = int(round(len(pairs) * test_split))
    n_test = min(n_test, len(pairs) - 1) if len(pairs) > 1 else 0
    test_idx = set(order[:n_test].tolist())
    train = [p for i, p in enumerate(pairs) if i not in test_idx]
    test = [p for i, p in enumerate(pairs) if i in test_idx]
    return train, test


def _load_volume(path: Path) -> np.ndarray:
    """Load a TIFF as a squeezed 3D ``(Z, Y, X)`` float32 array.

    Raises:
        ValueError: If the array is not 3D after squeezing.
    """
    arr = np.squeeze(np.asarray(tifffile.imread(str(path))))
    if arr.ndim != 3:
        raise ValueError(
            f"Expected a 3D volume (Z, Y, X) from {path}, got shape {arr.shape}. "
            f"Multi-channel volumes must be split into single-channel files first."
        )
    return arr.astype(np.float32)


def _volume_shape(path: Path) -> tuple[int, int, int]:
    """``(Z, Y, X)`` of a TIFF volume, read from the header without decoding pixels.

    Matches :func:`_load_volume`'s squeeze-then-require-3D contract, so callers that
    only need the shape (steps-per-epoch estimate, per-stack report table) do not
    decompress and cast every training volume to float32 — a full extra pass over
    the whole training set, twice, before the first training step.

    Raises:
        ValueError: If the volume is not 3D after dropping size-1 axes.
    """
    with tifffile.TiffFile(str(path)) as tf:
        raw_shape = tuple(int(n) for n in tf.series[0].shape)
    squeezed = tuple(n for n in raw_shape if n != 1)
    if len(squeezed) != 3:
        raise ValueError(
            f"Expected a 3D volume (Z, Y, X) from {path}, got shape {raw_shape}. "
            f"Multi-channel volumes must be split into single-channel files first."
        )
    return squeezed  # type: ignore[return-value]


def resolve_oversample_sources(
    pairs: Sequence[LFSourcePair],
    *,
    fallback_project: Path | None,
    explicit_predictions_csv: Path | None,
) -> list[tuple[LFSourcePair, Path, Path]]:
    """Resolve ``(pair, project_dir, predictions_csv)`` for each oversamplable stack.

    Each pair carries its own source project in ``dataset_dir``. Resolving one
    arbitrary project for the whole run (``next(iter({p.dataset_dir ...}))`` over a
    *set*, so the winner also varied between launches) meant that in a pooled
    multi-plate run every other plate's stacks looked up gold masks under the wrong
    plate, found none, and silently trained unweighted. Mirrors the per-pair
    resolution ``labelfree_seg_eval.run_seg_eval`` already does.

    Pairs whose project or predictions CSV cannot be resolved are dropped (with a
    warning) rather than mapped onto a neighbour's project.
    """
    from bfs2.training.labelfree_oversample import resolve_predictions_csv

    csv_cache: dict[Path, Path | None] = {}
    resolved: list[tuple[LFSourcePair, Path, Path]] = []
    for pair in pairs:
        project = pair.dataset_dir or fallback_project
        if project is None:
            logger.warning(
                "Oversampling: %s has no source project (dataset_dir unset and no project_dirs); "
                "that stack trains unweighted. Stage it from a project dir, or pass --project-dirs.",
                pair.stem,
            )
            continue
        if project not in csv_cache:
            csv_cache[project] = resolve_predictions_csv(project, explicit_predictions_csv)
        predictions_csv = csv_cache[project]
        if predictions_csv is None:
            logger.warning(
                "Oversampling: no classifier predictions CSV under %s (for %s); that stack trains "
                "unweighted. Run the classifier for that project, or pass --predictions-csv.",
                project,
                pair.stem,
            )
            continue
        resolved.append((pair, project, predictions_csv))
    return resolved


def zscore(volume: np.ndarray) -> np.ndarray:
    """Z-score normalize a volume, matching the label-free inference transform.

    Mirrors ``NormalizeIntensityd(channel_wise=True)`` used by both CytoDL training and
    :meth:`LabelFreePredictor.predict` (global per-volume mean/std). Applied to BOTH
    input and target so the MSE/L1 loss is computed in the same space the released
    model was trained in.
    """
    x = volume.astype(np.float32)
    std = float(x.std())
    if std < 1e-8:
        return np.zeros_like(x, dtype=np.float32)
    return (x - float(x.mean())) / std


def _zscore_cache_key(path: Path) -> str:
    """Content-sensitive cache-file stem for a volume's z-scored fp16 cache.

    Fingerprints the resolved path PLUS the file's current size and mtime, so distinct files that
    share a stem never collide AND replacing a source TIFF in place invalidates the stale cache
    (the key changes when the bytes change). Keeps the readable stem as a prefix for inspection.
    Assumes the file exists -- it is always about to be read in :func:`_load_normalized`.
    """
    import hashlib

    stat = path.stat()
    identity = f"zscore-v1\0{path.resolve()}\0{stat.st_size}\0{stat.st_mtime_ns}"
    digest = hashlib.sha1(identity.encode("utf-8"), usedforsecurity=False).hexdigest()[:16]
    return f"{path.stem}_{digest}"


def _save_npy_atomic(path: Path, arr: np.ndarray) -> None:
    """Write ``arr`` to ``path`` so a reader only ever sees the complete file.

    The z-score cache is shared by every model under one output dir, so concurrently trained
    models (a loss sweep runs arms in parallel) can race on the same key. ``np.save`` straight to
    ``path`` would let a reader's ``exists()`` win against a half-written file and mmap a
    truncated volume -- silently corrupt training data. Writing to a private temp name and
    renaming makes publication atomic on both POSIX and Windows. The temp name carries pid+thread
    so two writers never share one.

    Losing a publish race is success, not failure: the key is content-addressed, so a winner that
    beat us wrote byte-identical content. Windows raises ``PermissionError`` when renaming onto a
    target another process holds open, which would otherwise surface as a spurious "cache write
    failed" warning on every concurrent run. Only a race whose destination does NOT exist is a
    real error, and that still propagates.
    """
    import os
    import threading

    tmp = path.parent / f"{path.stem}.{os.getpid()}-{threading.get_ident()}.tmp.npy"
    try:
        np.save(tmp, arr)
        os.replace(tmp, path)
    except OSError:
        if not path.exists():  # nobody published it -- a genuine write failure
            raise
    finally:
        if tmp.exists():  # rename never happened -- never leave a stray temp behind
            tmp.unlink(missing_ok=True)


def write_training_set_csv(pairs: list[LFSourcePair], path: Path, split: str) -> Path:
    """Record the staged source volumes (provenance, single source of truth).

    With temporal context a ``context_paths`` column lists each pair's input frames, oldest first.
    """
    import csv

    with_context = any(p.context_paths for p in pairs)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")  # LF-only per repo policy
        header = ["split", "dataset_dir", "stem", "input_path", "target_path"]
        writer.writerow([*header, "context_paths"] if with_context else header)
        for p in pairs:
            row = [split, str(p.dataset_dir or ""), p.stem, str(p.input_path), str(p.target_path)]
            writer.writerow([*row, ";".join(str(c) for c in p.context_paths)] if with_context else row)
    return path


def holdout_copy_sets(
    copy_dirs: list[Path],
    test_pairs: list[LFSourcePair],
    compartment: str,
    fl_source: str,
    use_aligned: str = "auto",
    temporal_context: int = 0,
) -> list[tuple[str, list[LFSourcePair]]]:
    """Extra held-out copies, one per project dir: the held-out stems' pairs found there, in ``test_pairs`` order.

    A copy holds the same frames as the held-out set with a different input (e.g. the transmitted light dimmed). The
    mean of the held-out loss and each copy's then stands in for the held-out loss everywhere it is used: checkpoint
    selection, early stopping and the loss curve. With ``temporal_context`` each copy needs its own neighbouring
    brightfield frames, as the held-out set does. ``[]`` when ``copy_dirs`` is empty.

    Raises:
        ValueError: If there is no held-out set, two held-out frames share a stem (copies are matched to held-out
            frames by file name), a copy does not hold exactly the held-out stems, or two copies share a folder name
            (the name is the copy's column in ``holdout_copies_loss.csv``).
    """
    from bfs2.training.labelfree_project import discover_project_pairs

    if not copy_dirs:
        return []
    if not test_pairs:
        raise ValueError("holdout_copy_dirs needs a held-out set (holdout_stems or test_split).")
    names = [Path(d).name for d in copy_dirs]
    if len(set(names)) != len(names):
        raise ValueError(f"holdout_copy_dirs must have distinct folder names, got {names}.")
    stems = [p.stem for p in test_pairs]
    repeated = sorted({s for s in stems if stems.count(s) > 1})
    if repeated:
        raise ValueError(
            f"holdout_copy_dirs matches copy frames to held-out frames by file name, and more than one held-out "
            f"frame is named {repeated[:5]}. Hold out frames whose names differ, or drop holdout_copy_dirs."
        )
    out = []
    for d in copy_dirs:
        found = {p.stem: p for p in discover_project_pairs(Path(d), compartment, fl_source, use_aligned)}
        if set(found) != set(stems):
            raise ValueError(
                f"held-out copy {d} holds stems {sorted(found)}, the held-out set {sorted(stems)}; they must be the same"
            )
        out.append((Path(d).name, attach_temporal_context([found[s] for s in stems], temporal_context)))
    return out


def write_epoch_losses(path: Path, columns: list[str], rows: list[list[float]]) -> Path:
    """A table of per-epoch losses: ``epoch`` then ``columns``, one row per evaluated epoch."""
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["epoch", *columns])
        writer.writerows([[int(r[0]), *(f"{v:.8f}" for v in r[1:])] for r in rows])
    return path


def attach_temporal_context(pairs: list[LFSourcePair], temporal_context: int) -> list[LFSourcePair]:
    """Give each pair its brightfield frames t-k..t+k from the folder its input lives in.

    Frames are found among every file of the input's series in its folder (not only the paired
    ones), the edge frame repeated at the series' first and last timepoint, exactly as prediction
    does. ``temporal_context`` 0 returns ``pairs`` unchanged.

    Raises:
        ValueError: Naming each stem whose input has no ``_T<timepoint>`` or whose series has a gap.
    """
    from dataclasses import replace

    from bfs2.preprocessing.label_free_temporal import temporal_context_paths

    if not temporal_context:
        return pairs
    fix = "exclude those stems (--include-stems), or train with --temporal-context 0"
    context = temporal_context_paths([p.input_path for p in pairs], temporal_context, fix=fix)
    # Checked from the headers here, before training: a mismatch found while loading would stop the run mid-epoch.
    mismatched = [
        f"{p.stem}: {c.name} is {_volume_shape(c)}, {p.input_path.name} is {_volume_shape(p.input_path)}"
        for p in pairs
        for c in dict.fromkeys(context[p.input_path])
        if _volume_shape(c) != _volume_shape(p.input_path)
    ]
    if mismatched:
        raise ValueError(
            f"Temporal context frames differ in shape from their stem's input: {'; '.join(mismatched[:5])}. "
            f"Every timepoint of a scene must share one (Z, Y, X) crop; {fix}."
        )
    return [replace(p, context_paths=tuple(context[p.input_path])) for p in pairs]


def load_lf_input(pair: LFSourcePair) -> np.ndarray:
    """A pair's model input, each frame z-scored on its own: ``(Z, Y, X)``, or ``(C, Z, Y, X)`` with context."""
    from bfs2.preprocessing.label_free_temporal import stack_frames

    if not pair.context_paths:
        return zscore(_load_volume(pair.input_path))
    return stack_frames([zscore(_load_volume(p)) for p in pair.context_paths], [p.name for p in pair.context_paths])


# The two names MONAI's DynUNet registers each deep-supervision head under: the ``deep_supervision_heads`` list, and
# the ``super_head`` of the skip layer the head hangs off. One tensor, two state-dict keys.
_DEEP_SUPERVISION_HEAD_MODULES = ("deep_supervision_heads", "super_head")


def is_deep_supervision_head_key(key: str) -> bool:
    """True for the state-dict key of a deep-supervision head, under either of its two names."""
    return any(part in _DEEP_SUPERVISION_HEAD_MODULES for part in key.split("."))


def checkpoint_backbone_state(backbone) -> dict:
    """``backbone``'s weights as a saved file holds them: on the CPU, under ``backbone.``, without the heads.

    The deep-supervision heads are training-only. The emitted inference config builds a model without them, so a
    file that kept them (under either name) would hold weights no inference model has.
    """
    return {
        f"{BACKBONE_PREFIX}{k}": v.cpu()
        for k, v in backbone.state_dict().items()
        if not is_deep_supervision_head_key(k)
    }


def build_checkpoint_payload(
    backbone_state: dict,
    backbone_cfg: dict,
    *,
    roi,
    overlap: float,
    sw_batch_size: int,
    mode: str,
    temporal_context: int = 0,
) -> dict:
    """Build the checkpoint dict written at the end of a label-free training run.

    Carries the architecture, not just the inference args. Without ``hyper_parameters.backbone``
    the checkpoint is only loadable NEXT TO its ``config.yaml``: ``read_checkpoint_arch`` raises
    "no 'hyper_parameters.backbone' architecture config", so ``--init <our own checkpoint>``
    fails -- a fine-tuned model could not be fine-tuned again or re-scored through the CLI, and
    a checkpoint copied out on its own was unusable. The released checkpoints we fine-tune FROM
    carry it, so omitting it made our own output a second-class citizen.

    ``backbone_cfg`` must be the pristine INFERENCE config (no deep-supervision heads), matching
    the ``backbone_state`` the caller stripped them from, and must hold only primitives:
    ``read_checkpoint_arch`` loads with ``weights_only=True`` and would refuse an OmegaConf node.

    ``temporal_context`` k > 0 is recorded as ``hyper_parameters.temporal_context``: the model
    takes 2k+1 brightfield frames, and prediction refuses to run it with any other count.
    """
    hyper_parameters: dict = {
        "backbone": backbone_cfg,
        "inference_args": {
            "roi_size": list(roi),
            "overlap": overlap,
            "sw_batch_size": sw_batch_size,
            "mode": mode,
        },
    }
    if temporal_context:
        hyper_parameters["temporal_context"] = int(temporal_context)
    return {"state_dict": backbone_state, "hyper_parameters": hyper_parameters}


def prepare_lf_staging(request, output_root: Path) -> LFStagingInfo:
    """Collect and volume-split label-free source pairs (GPU-free, testable).

    Project mode (``project_dirs``/``training_csv``) autodiscovers the brightfield input
    and ``compartment`` fluorescence target from each project's parameter CSV; suffix
    mode (``dataset_dirs``) pairs files by ``input_suffix``/``target_suffix``.
    """
    if request.project_dirs or request.training_csv:
        from bfs2.training.labelfree_project import discover_pairs

        pairs = discover_pairs(
            project_dirs=list(request.project_dirs),
            training_csv=request.training_csv,
            compartment=request.compartment,
            fl_source=request.fl_source,
            use_aligned=request.use_aligned,
        )
        if not pairs:
            raise ValueError(
                f"No (input, target) pairs autodiscovered for compartment={request.compartment!r}, "
                f"fl_source={request.fl_source!r}. Check the project's processing_parameters.csv "
                f"channel indices and preprocessed/ folders."
            )
    else:
        pairs = collect_lf_pairs(
            dataset_dirs=list(request.dataset_dirs),
            input_suffix=request.input_suffix,
            target_suffix=request.target_suffix,
            recursive=request.recursive,
        )
        if not pairs:
            raise ValueError(
                f"No (input, target) pairs found in {[str(d) for d in request.dataset_dirs]}. "
                f"Check input_suffix={request.input_suffix!r} and target_suffix={request.target_suffix!r}."
            )

    # Restrict the discovered universe to an explicit include set (substring match on stem) before
    # splitting. Used by the data-scaling learning curve: with include = {fixed holdout} + {N train}
    # stacks, the excluded stacks are absent from BOTH train and eval, so the held-out set (the
    # holdout subset of `include`) stays byte-identical as N grows. Empty = keep every pair.
    include = [s for s in (getattr(request, "include_stems", None) or []) if s]
    if include:
        kept = [p for p in pairs if any(s in p.stem for s in include)]
        if not kept:
            raise ValueError(
                f"include_stems={include!r} matched none of the {len(pairs)} discovered pair(s); "
                f"check the stems (substring match against each pair's stem)."
            )
        pairs = kept

    # Temporal context: every kept stem needs its neighbouring brightfield frames (refused otherwise).
    pairs = attach_temporal_context(pairs, int(getattr(request, "temporal_context", 0)))

    # Low-CNR crop rejection: drop crops whose high-z slices attenuate below the CNR floor so the
    # model does not learn the fluorescence z-attenuation of faded top slices. Runs after the
    # include filter and before the split, and always writes a per-crop crop_cnr_gate.csv report;
    # cnr_gate_min_good_fraction=0 rejects nothing (a report-only dry run for threshold tuning).
    n_rejected_cnr = 0
    crop_cnr_gate_csv: Path | None = None
    if getattr(request, "cnr_gate", False):
        from bfs2.training.labelfree_cnr_gate import apply_cnr_gate, write_crop_cnr_gate_csv

        gate = apply_cnr_gate(pairs, request)
        crop_cnr_gate_csv = write_crop_cnr_gate_csv(gate.rows, output_root / "crop_cnr_gate.csv")
        n_rejected_cnr = len(gate.rejected)
        logger.info(
            "CNR gate (min=%.2f, min_good_fraction=%.2f, measure=%s): kept %d, rejected %d, "
            "unevaluable %d of %d crop(s) -> %s",
            request.cnr_gate_min,
            request.cnr_gate_min_good_fraction,
            (request.cnr_gate_fl_source or request.fl_source),
            len(gate.kept),
            len(gate.rejected),
            gate.n_unevaluable,
            len(pairs),
            crop_cnr_gate_csv,
        )
        if gate.rejected:
            logger.info("CNR gate rejected crop(s): %s", ", ".join(sorted(p.stem for p in gate.rejected)))
        if not gate.kept:
            raise ValueError(
                f"CNR gate rejected all {len(pairs)} crop(s) (cnr_gate_min={request.cnr_gate_min}, "
                f"cnr_gate_min_good_fraction={request.cnr_gate_min_good_fraction}). Lower the threshold "
                f"(--cnr-gate-min-good-fraction / --cnr-gate-min) or disable --cnr-gate; "
                f"see {crop_cnr_gate_csv}."
            )
        pairs = gate.kept

    train_pairs, test_pairs = _split_pairs(
        pairs, request.test_split, request.seed, getattr(request, "holdout_stems", None)
    )
    if not train_pairs:
        # An explicit holdout_stems that matches every discovered pair leaves nothing to train on;
        # fail with an actionable message instead of an obscure downstream error (empty loader).
        raise ValueError(
            f"No training pairs left after the split: holdout_stems="
            f"{getattr(request, 'holdout_stems', None)!r} matched all {len(pairs)} discovered pair(s). "
            f"Hold out fewer stems, or widen include_stems."
        )
    training_set_csv = write_training_set_csv(train_pairs, output_root / "training_set.csv", split="train")

    return LFStagingInfo(
        train_pairs=train_pairs,
        test_pairs=test_pairs,
        n_source_volumes=len(pairs),
        training_set_csv=training_set_csv,
        n_rejected_cnr=n_rejected_cnr,
        crop_cnr_gate_csv=crop_cnr_gate_csv,
    )


def _plot_loss_curve(train_losses: list[float], test_losses: list[float], out_path: Path) -> Path | None:
    """Render a train/test loss curve PNG. Returns the path, or None on failure."""
    try:  # pragma: no cover - plotting is environment-dependent
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(range(1, len(train_losses) + 1), train_losses, label="train")
        if test_losses:
            # Skip NaN (epochs not evaluated under eval_every_n_epochs) so the test line connects
            # the evaluated epochs at their true x positions instead of breaking into gaps.
            te = [(i + 1, v) for i, v in enumerate(test_losses) if v == v]
            if te:
                ax.plot([e for e, _ in te], [v for _, v in te], marker="o", label="test")
        ax.set_xlabel("epoch")
        ax.set_ylabel("loss")
        ax.set_title("Label-free fine-tuning loss")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_path, dpi=120)
        plt.close(fig)
        return out_path
    except Exception as e:  # pragma: no cover
        logger.warning("Could not render loss curve: %s", e)
        return None


def load_base_weights(model, base_ckpt: Path, inflate_to: int = 0) -> None:  # pragma: no cover - requires torch + ckpt
    """Load a released checkpoint's backbone weights into a bare backbone module.

    The released checkpoints store weights under ``backbone.*`` (from MultiTaskIm2Im);
    the BFS training model is the bare backbone, so the prefix is stripped. Non-backbone
    keys (task-head/optimizer/metric state) are ignored.

    ``inflate_to`` k > 0 loads a single-frame checkpoint into a temporal-context-k model: the
    weights that read the input are widened to 2k+1 frames, the checkpoint's in the centre and
    zeros around it, so the model starts out computing exactly what the checkpoint did.
    """
    import torch

    # weights_only=True avoids the pickle RCE vector; released checkpoints hold only
    # tensors + primitive hyper_parameters.
    ckpt = torch.load(str(base_ckpt), map_location="cpu", weights_only=True)
    state_dict = ckpt.get("state_dict", ckpt)
    backbone_state = {k[len(BACKBONE_PREFIX) :]: v for k, v in state_dict.items() if k.startswith(BACKBONE_PREFIX)}
    if not backbone_state:
        raise ValueError(
            f"No 'backbone.*' weights found in {base_ckpt}. Is this a label-free checkpoint "
            f"(acm_v2/anm)? Found top-level state_dict keys like: {list(state_dict)[:5]}."
        )
    if inflate_to:
        n_frames = 2 * inflate_to + 1
        keys = plan_input_inflation(
            {k: tuple(v.shape) for k, v in backbone_state.items()},
            {k: tuple(v.shape) for k, v in model.state_dict().items()},
            n_frames,
        )
        inflate_input_weights(backbone_state, keys, inflate_to)
        logger.info(
            "Inflated %s from 1 to %d input frames: frame t keeps the checkpoint's weights, the others start at zero.",
            keys,
            n_frames,
        )
    missing, unexpected = model.load_state_dict(backbone_state, strict=False)
    if missing:
        logger.warning("Backbone keys missing from base checkpoint: %s ...", list(missing)[:10])
    if unexpected:
        logger.warning("Unexpected backbone keys in base checkpoint: %s ...", list(unexpected)[:10])


def _random_patch(
    vol_in: np.ndarray, vol_tgt: np.ndarray, roi: tuple[int, int, int], rng
) -> tuple[np.ndarray, np.ndarray]:  # pragma: no cover - exercised only in GPU training
    """Crop a random ``roi`` patch from a matched (input, target) pair, padding if smaller."""
    out_in = np.zeros(roi, dtype=np.float32)
    out_tgt = np.zeros(roi, dtype=np.float32)
    starts_src = []
    starts_dst = []
    sizes = []
    for dim, r in zip(vol_in.shape, roi, strict=False):
        if dim >= r:
            s = int(rng.integers(0, dim - r + 1))
            starts_src.append(s)
            starts_dst.append(0)
            sizes.append(r)
        else:
            starts_src.append(0)
            starts_dst.append((r - dim) // 2)
            sizes.append(dim)
    sl_src = tuple(slice(s, s + n) for s, n in zip(starts_src, sizes, strict=False))
    sl_dst = tuple(slice(s, s + n) for s, n in zip(starts_dst, sizes, strict=False))
    out_in[sl_dst] = vol_in[sl_src]
    out_tgt[sl_dst] = vol_tgt[sl_src]
    return out_in, out_tgt


def _chunk_coords(
    coords: list[tuple[int, ...]], batch_size: int, drop_last: bool = False
) -> list[list[tuple[int, ...]]]:
    """Split a flat list of tile-start coords into consecutive batches of ``batch_size``.

    The final chunk may be shorter when ``len(coords)`` is not a multiple of ``batch_size``.
    ``drop_last`` drops that trailing partial chunk so every training batch has a FIXED shape,
    which keeps ``torch.compile`` from recompiling once per stack (a different final-batch size
    per stack otherwise blows dynamo's recompile limit and falls back to eager). Never drops the
    only chunk -- a stack with fewer than ``batch_size`` tiles must still train -- and reshuffling
    each epoch means the few dropped tiles are covered across epochs. ``batch_size`` is floored at
    1. Pure, testable core of the GPU tile-batching loop.
    """
    bs = max(1, batch_size)
    chunks = [coords[i : i + bs] for i in range(0, len(coords), bs)]
    if drop_last and len(chunks) > 1 and len(chunks[-1]) < bs:
        chunks = chunks[:-1]
    return chunks


def _stack_tile_order(
    coords: list[tuple[int, ...]],
    tile_flags: list[bool] | None,
    oversample_fraction: float,
    rng: np.random.Generator,
) -> list[tuple[int, ...]]:
    """Per-epoch shuffled tile-coord order for one stack under ``patch_sampling='tile'``.

    Biases toward oversample tiles via :func:`build_oversampled_order` (which DUPLICATES oversample
    tiles, so the order can be longer than ``coords``) when ``tile_flags`` line up with ``coords``;
    otherwise a plain permutation (every tile once). Shared by the training loop
    (:func:`_iter_stack_tiles`) and the run-report trained-tile count so they agree on exactly what
    the model trains on. Pure/testable: the count depends only on ``tile_flags``/``oversample_fraction``.
    """
    if tile_flags is not None and len(tile_flags) == len(coords):
        from bfs2.training.labelfree_oversample import build_oversampled_order

        order = build_oversampled_order(tile_flags, oversample_fraction, rng)
    else:
        order = list(rng.permutation(len(coords)))
    return [coords[i] for i in order]


def _random_tile_starts(
    spatial: tuple[int, ...],
    roi: tuple[int, int, int],
    patches_per_volume: int,
    rng: np.random.Generator,
) -> list[tuple[int, ...]]:
    """``max(1, patches_per_volume)`` random tile-start coords for one stack under
    ``patch_sampling='random'``.

    Shared by the training loop (:func:`_iter_random_tiles`) and the run-report trained-tile count
    so both agree the loop draws ``max(1, patches_per_volume)`` crops per stack (NOT the raw tile
    grid). Pure/testable: only the COUNT is load-bearing for the report.
    """
    n_patches = max(1, patches_per_volume)
    return [
        tuple(int(rng.integers(0, max(1, d - r) + 1)) for d, r in zip(spatial, roi, strict=False))
        for _ in range(n_patches)
    ]


def _should_early_stop(test_losses: list[float], patience: int, min_delta: float) -> bool:
    """True when test loss hasn't improved by ``min_delta`` for the last ``patience`` epochs.

    ``patience <= 0`` disables early stopping (always ``False``). "Improvement" is measured
    against the best (lowest) test loss seen *before* the trailing ``patience`` window: if no
    epoch in that window beat the prior best by at least ``min_delta``, the run has plateaued.
    NaN entries (epochs skipped by ``eval_every_n_epochs``) are dropped first, so ``patience``
    counts evaluated epochs. Pure/testable; the GPU loop calls it after each epoch's test pass.
    """
    evaluated = [v for v in test_losses if v == v]  # drop NaN (skipped-eval epochs)
    if patience <= 0 or len(evaluated) <= patience:
        return False
    best_before = min(evaluated[:-patience])
    recent_best = min(evaluated[-patience:])
    return recent_best > best_before - min_delta


def _snapshot_name(epoch: int, ts: str) -> str:
    """Build a non-overwriting snapshot filename ``model_epoch{e:03d}_{ts}.ckpt``.

    ``ts`` is stamped by the caller (e.g. ``datetime.now().strftime('%Y%m%d-%H%M%S')``) and
    passed in so this helper stays pure/testable (no clock). ``epoch`` is 1-based.
    """
    return f"model_epoch{epoch:03d}_{ts}.ckpt"


def _stack_oversample_flags(  # pragma: no cover - exercised only with real project gold masks
    pair: LFSourcePair,
    project_dir: Path,
    predictions_csv: Path,
    roi: tuple[int, int, int],
    overlap: float,
    *,
    compartment: str,
    interphase_class: str,
    rules,
    min_confidence: float,
) -> list[bool] | None:
    """Per-tile oversample flags for one training stack, aligned to ``tile_starts`` order.

    Resolves the stack's full-resolution gold mask, builds its ``{label: class}`` map from
    the classifier predictions (timepoint/scene parsed from the pair), then marks each tile
    as an oversample tile when its objects' centroids fall in a non-interphase tile (see
    :func:`bfs2.training.labelfree_oversample.is_oversample_tile`). Returns ``None`` (and logs)
    when the gold mask can't be resolved, so the caller falls back to unweighted training.
    """
    from bfs2.preprocessing.label_free_prediction import tile_starts
    from bfs2.training.class_filter import extract_timepoint, load_label_class_map
    from bfs2.training.labelfree_oversample import (
        is_oversample_tile,
        object_centroids,
        tile_class_counts,
    )
    from bfs2.training.labelfree_seg_eval import resolve_gold_mask_path

    gold_path = resolve_gold_mask_path(pair.target_path, project_dir, compartment)
    if gold_path is None:
        logger.warning("No gold mask for %s; oversampling disabled for this stack.", pair.stem)
        return None

    mask = np.asarray(tifffile.imread(str(gold_path)))
    centroids = object_centroids(mask)
    if not centroids:
        logger.info("Gold mask %s has no objects; oversampling skipped for this stack.", gold_path.name)
        return [False] * len(tile_starts(tuple(mask.shape), tuple(roi), overlap))

    timepoint = extract_timepoint(pair.stem)
    scene = pair.target_path.parent.name
    label_class_map = load_label_class_map(predictions_csv, timepoint, scene, min_confidence)

    flags: list[bool] = []
    # `roi`, not tuple(roi): roi is already a 3-tuple and re-wrapping it
    # widens it back to tuple[int, ...].
    for start in tile_starts(tuple(mask.shape), roi, overlap):
        # start comes back as tuple[int, ...] from tile_starts; rebuild it at
        # the 3-D width tile_class_counts declares.
        counts = tile_class_counts(centroids, label_class_map, (start[0], start[1], start[2]), roi)
        flags.append(is_oversample_tile(counts, interphase_class, rules))
    return flags


def _crop_padded(t, start, roi):  # pragma: no cover - requires torch
    """Crop ``roi`` at ``start``, which may fall outside ``t``; out-of-range edges replicate.

    Returns ``(patch, valid)`` where ``valid`` is 1 inside the real volume and 0 in the padded
    margin, so a weighted loss can be told to ignore fabricated voxels rather than learn to
    predict them. ``t`` is ``(C, Z, Y, X)``.
    """
    import torch
    import torch.nn.functional as F  # noqa: N812

    dims = t.shape[1:]
    lo = [max(0, int(start[i])) for i in range(3)]
    hi = [min(int(dims[i]), int(start[i]) + int(roi[i])) for i in range(3)]
    if any(hi[i] <= lo[i] for i in range(3)):  # centroid outside the volume: nothing to crop
        raise ValueError(f"crop start {tuple(start)} roi {tuple(roi)} misses volume {tuple(dims)}")
    core = t[:, lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]]
    pad_lo = [lo[i] - int(start[i]) for i in range(3)]
    pad_hi = [int(roi[i]) - (hi[i] - lo[i]) - pad_lo[i] for i in range(3)]
    if not any(pad_lo) and not any(pad_hi):
        return core, None
    # F.pad takes the last axis first and needs a batch dim for 3D replicate padding.
    spec = (pad_lo[2], pad_hi[2], pad_lo[1], pad_hi[1], pad_lo[0], pad_hi[0])
    patch = F.pad(core.unsqueeze(0).float(), spec, mode="replicate").squeeze(0).to(core.dtype)
    valid = F.pad(torch.ones((1, *core.shape[1:]), dtype=core.dtype, device=core.device).unsqueeze(0), spec)
    return patch, valid.squeeze(0)


def _make_l1_msssim_loss(ssim_weight: float = 0.1):  # pragma: no cover - requires torch + monai
    """``L1 + ssim_weight * (1 - SSIM)`` loss module (MONAI ``SSIMLoss``, spatial_dims=3).

    MONAI 1.5.x ships only single-scale ``SSIMLoss`` (no ``MultiScaleSSIMLoss``); the name
    "msssim" is historical. SSIM's stabilizer constants ``C1=(k1*data_range)^2`` and
    ``C2=(k2*data_range)^2`` assume inputs span ``[0, data_range]``. The training tensors are
    z-scored (mean~0, std~1, signed, ~6-10 units peak-to-peak), so the default ``data_range=1.0``
    miscalibrates the constants by ~100x and the luminance term degenerates near mean 0. We
    min-max normalize the target to ``[0, 1]`` and apply the SAME affine to the prediction, then
    score SSIM with ``data_range=1.0`` so the structural term is correctly scaled.
    """
    from monai.losses import SSIMLoss
    from torch import nn

    class _L1MSSSIMLoss(nn.Module):
        def __init__(self, ssim_weight: float):
            super().__init__()
            self.l1 = nn.L1Loss()
            self.ssim = SSIMLoss(spatial_dims=3, data_range=1.0)
            self.ssim_weight = float(ssim_weight)
            # Optional weight warmup: ramp the SSIM weight 0 -> ssim_weight over the first
            # ``warmup_steps`` training batches so it doesn't fight the LR warmup (which is what
            # makes a large constant SSIM weight diverge). 0 = constant weight from step 1.
            self.warmup_steps = 0
            self._step = 0

        def set_warmup_steps(self, n: int) -> None:
            self.warmup_steps = int(n)

        def advance_warmup(self) -> None:
            """Move the warm-up on by one training batch. Not done in ``forward``: deep supervision scores every
            output head."""
            self._step += 1

        def current_weight(self) -> float:
            # The ramp is a training schedule. In eval mode the weight is the target, so a held-out loss
            # inside the warm-up compares with one after it.
            if self.training and self.warmup_steps > 0 and self._step < self.warmup_steps:
                return self.ssim_weight * (self._step / self.warmup_steps)
            return self.ssim_weight

        def forward(self, pred, target):
            w = self.current_weight()
            # Normalize to [0, 1] (SSIM data_range=1.0). The affine uses the target's span as
            # DETACHED calibration constants (not a gradient path), floored at 1.0 -- z-scored
            # data has std~1, so a low-variance tile must not divide by a near-zero scale.
            t_min = target.amin().detach()
            scale = (target.amax().detach() - t_min).clamp_min(1.0)
            p = (pred - t_min) / scale
            t = (target - t_min) / scale
            return self.l1(pred, target) + w * self.ssim(p, t)

    return _L1MSSSIMLoss(ssim_weight)


def _make_l1_grad_loss(grad_weight: float = 0.5, z_weight: float = 0.5):  # pragma: no cover - requires torch
    """``L1 + grad_weight * gradient-difference`` loss (sharpens edges Cellpose follows).

    The gradient term matches first-order spatial differences of pred and target along each
    axis: ``|d/dz pred - d/dz target| + |d/dy ...| + |d/dx ...|``, with the z term scaled by
    ``z_weight`` so the anisotropic, lower-resolution z axis does not dominate. Penalizing the
    gradient field directly discourages the smooth, ramped edges that pure L1 (regression to the
    conditional median) tolerates.
    """
    from torch import nn

    class _L1GradLoss(nn.Module):
        def __init__(self, grad_weight: float, z_weight: float):
            super().__init__()
            self.l1 = nn.L1Loss()
            self.grad_weight = float(grad_weight)
            self.z_weight = float(z_weight)

        @staticmethod
        def _axis_grad_l1(pred, target, dim):
            return (pred.diff(dim=dim) - target.diff(dim=dim)).abs().mean()

        def forward(self, pred, target):
            # dims: (B, C, Z=2, Y=3, X=4)
            grad = (
                self.z_weight * self._axis_grad_l1(pred, target, 2)
                + self._axis_grad_l1(pred, target, 3)
                + self._axis_grad_l1(pred, target, 4)
            )
            return self.l1(pred, target) + self.grad_weight * grad

    return _L1GradLoss(grad_weight, z_weight)


def _make_l1_boundary_loss():  # pragma: no cover - requires torch
    """Boundary-weighted L1: ``sum(w * |pred - target|) / sum(w)``.

    ``w`` is a per-voxel weight (>=1, larger on nucleus rims) derived from the FL instance masks
    (see :func:`bfs2.training.labelfree_oversample.boundary_weight_volume`). It steers L1 capacity
    onto the boundaries the downstream Cellpose follows, without the SSIM instability. ``forward``
    takes a THIRD ``weight`` argument (the training loop passes the aligned weight tile)."""
    from torch import nn

    class _L1BoundaryLoss(nn.Module):
        def forward(self, pred, target, weight):
            num = (weight * (pred - target).abs()).sum()
            den = weight.sum().clamp_min(1.0)
            return num / den

    return _L1BoundaryLoss()


def _make_l1grad_boundary_loss(grad_weight: float = 0.5, z_weight: float = 0.5):  # pragma: no cover - requires torch
    """Boundary-weighted ``L1 + gradient-difference`` -- composes the two edge losses.

    The per-voxel rim weight ``w`` (>=1 on nucleus boundaries, from the FL instance masks --
    see :func:`_make_l1_boundary_loss`) steers BOTH the L1 term and the first-order
    gradient-difference term (from :func:`_make_l1_grad_loss`) onto the boundaries Cellpose
    follows. The gradient term along axis ``d`` is weighted by ``w`` sliced to the diff length
    (``w.narrow(d, 0, size-1)``), with the z axis scaled by ``z_weight`` so the coarse z axis
    does not dominate. With a uniform weight this reduces exactly to ``l1_grad``. ``forward``
    takes a THIRD ``weight`` argument (the aligned rim-weight tile passed by the training loop).
    """
    from torch import nn

    class _L1GradBoundaryLoss(nn.Module):
        def __init__(self, grad_weight: float, z_weight: float):
            super().__init__()
            self.grad_weight = float(grad_weight)
            self.z_weight = float(z_weight)

        @staticmethod
        def _weighted_mean(values, weight):
            return (weight * values).sum() / weight.sum().clamp_min(1.0)

        def _wgrad(self, pred, target, weight, dim):
            d = (pred.diff(dim=dim) - target.diff(dim=dim)).abs()
            w = weight.narrow(dim, 0, weight.shape[dim] - 1)
            return self._weighted_mean(d, w)

        def forward(self, pred, target, weight):
            l1 = self._weighted_mean((pred - target).abs(), weight)
            grad = (
                self.z_weight * self._wgrad(pred, target, weight, 2)
                + self._wgrad(pred, target, weight, 3)
                + self._wgrad(pred, target, weight, 4)
            )
            return l1 + self.grad_weight * grad

    return _L1GradBoundaryLoss(grad_weight, z_weight)


def _make_tversky_footprint(  # pragma: no cover - requires torch
    dice_weight: float, alpha: float = 0.5, beta: float = 0.5, foreground_pctl: float = 70.0
):
    """Additive soft-Tversky footprint term: ``dice_weight * (1 - Tversky(pred, target))``.

    Aligns training with the downstream segmentation objective. The soft PREDICTION foreground
    is always a detached percentile threshold + sigmoid of the intensity. The TARGET foreground
    (``t``) comes from one of two gates, selectable per run (``tversky_gate``):

    - **intensity** (default): threshold the z-scored target the same way as the prediction --
      no instance-mask plumbing, composes with any base loss.
    - **mask**: use the supplied gold-mask foreground ``fg`` (0/1, aligned to the augmented
      tile) -- the *annotated* footprint Cellpose is scored against. Passed by the training loop.

    ``alpha < beta`` penalizes false-negatives (missed rim) harder, tightening boundaries;
    ``alpha == beta == 0.5`` is soft-Dice. When ``fg`` is None the mask gate degrades to the
    intensity gate for that tile (e.g. a stack whose gold mask is missing).
    """
    import torch
    from torch import nn

    class _TverskyFootprint(nn.Module):
        def __init__(self, weight: float, alpha: float, beta: float, foreground_pctl: float):
            super().__init__()
            self.weight = float(weight)
            self.alpha = float(alpha)
            self.beta = float(beta)
            self.q = float(foreground_pctl) / 100.0

        def _foreground_threshold(self, target):
            # torch.quantile caps input size (~16M elems); stride-subsample large batches
            # deterministically so the detached threshold never errors or introduces RNG.
            flat = target.detach().reshape(-1)
            if flat.numel() > 1_000_000:
                flat = flat[:: (flat.numel() // 1_000_000 + 1)]
            return torch.quantile(flat, self.q)

        def forward(self, pred, target, fg=None):
            thr = self._foreground_threshold(target)
            scale = target.detach().std().clamp_min(1e-3)
            p = torch.sigmoid((pred - thr) / scale)
            # gate="mask": gold-mask foreground; else (intensity gate / mask missing): threshold target.
            t = fg if fg is not None else torch.sigmoid((target - thr) / scale)
            tp = (p * t).sum()
            fp = (p * (1.0 - t)).sum()
            fn = ((1.0 - p) * t).sum()
            tversky = (tp + 1.0) / (tp + self.alpha * fp + self.beta * fn + 1.0)
            return self.weight * (1.0 - tversky)

    return _TverskyFootprint(dice_weight, alpha, beta, foreground_pctl)


def _make_composite_loss(base, footprint):  # pragma: no cover - requires torch
    """Wrap ``base`` so an additive footprint term is always included.

    Preserves the base loss's weight contract: a per-voxel ``weight`` (boundary-weighted losses)
    flows to ``base``; the ``fg`` gold-mask foreground (mask gate) flows to the footprint. Both
    are optional -- ``base`` never sees ``fg`` and the footprint never sees ``weight``.
    """
    from torch import nn

    class _CompositeLoss(nn.Module):
        def __init__(self, base, footprint):
            super().__init__()
            self.base = base
            self.footprint = footprint

        def forward(self, pred, target, weight=None, fg=None):
            base_loss = self.base(pred, target, weight) if weight is not None else self.base(pred, target)
            return base_loss + self.footprint(pred, target, fg)

    return _CompositeLoss(base, footprint)


def _deep_supervision_weights(n: int) -> list[float]:
    """Normalized ``0.5**i`` weights for ``n`` DynUNet deep-supervision outputs.

    The main head (i=0) gets the largest weight; deeper heads decay geometrically. Weights sum
    to 1 so the deep-supervised loss stays on the same scale as the single-head loss.
    """
    if n <= 0:
        raise ValueError(f"deep-supervision output count must be >= 1, got {n}.")
    raw = [0.5**i for i in range(n)]
    total = sum(raw)
    return [r / total for r in raw]


def _call_loss(loss_fn, pred, target, weight, fg):  # pragma: no cover - requires torch
    """Invoke ``loss_fn`` with the arguments it expects.

    ``fg`` (gold-mask foreground) is only ever non-None for the composite loss (mask gate), which
    accepts ``(pred, target, weight, fg)``; plain/boundary losses take ``(pred, target[, weight])``.
    """
    if fg is not None:
        return loss_fn(pred, target, weight, fg)
    if weight is not None:
        return loss_fn(pred, target, weight)
    return loss_fn(pred, target)


def _deep_supervision_loss(preds, target, weight, loss_fn, fg=None):  # pragma: no cover - requires torch
    """Weighted multi-scale loss over a DynUNet deep-supervision output.

    ``preds`` is the ``(B, n_heads, C, Z, Y, X)`` stack MONAI returns in training mode (every
    head already upsampled to the full output size), so each head is scored against the same
    ``target`` / ``weight`` / ``fg`` and combined with :func:`_deep_supervision_weights`.
    """
    weights = _deep_supervision_weights(preds.shape[1])
    total = None
    for i, wi in enumerate(weights):
        li = _call_loss(loss_fn, preds[:, i], target, weight, fg)
        total = li * wi if total is None else total + li * wi
    return total


def _loss_needs_weight(loss: str) -> bool:
    """True when the loss's forward takes a per-voxel weight tile (boundary-weighted losses)."""
    return loss in ("l1_boundary", "l1grad_boundary")


def missing_gold_stems(pairs, resolve) -> list[str]:
    """Stems of pairs whose gold mask does not resolve (``resolve(pair)`` returns None).

    Drives the strict preflight that fails a gold-dependent run up front (mask-gate footprint or a
    boundary loss) rather than silently falling back to uniform/intensity per stack -- which would
    quietly turn a controlled sweep into a mixed-gating run.
    """
    return [p.stem for p in pairs if resolve(p) is None]


def gold_target_for_pair(pair, gold_lookup):
    """Gold-source target path for resolving a training pair's boundary/footprint masks.

    ``gold_lookup`` maps ``(dataset_dir, stem)`` -> the gold-source (e.g. fully-denoised) target
    path. Falls back to the pair's own ``target_path`` when there is no override or no match, so
    gold resolution never breaks. The model still TRAINS on the pair's own target; only the gold
    used to derive the supervision masks is redirected -- letting a raw-target model be supervised
    (and later scored) against the SAME denoised segmentation as the preprocessed model.
    """
    return gold_lookup.get((pair.dataset_dir, pair.stem), pair.target_path)


def _clip_grad_norm(params, max_norm: float) -> float | None:
    """Clip the global grad-norm of ``params`` in-place when ``max_norm > 0``; else no-op.

    Returns the total grad-norm BEFORE clipping (so callers can log it), or ``None`` when
    clipping is disabled. Stabilizes training when a sharp loss (e.g. l1_msssim on
    high-contrast oversampled tiles) produces occasional large-gradient batches that would
    otherwise blow up the optimizer step.
    """
    if not max_norm or max_norm <= 0:
        return None
    from torch.nn.utils import clip_grad_norm_

    return float(clip_grad_norm_(params, max_norm))


def _build_base_loss(request):
    """Construct the base regression loss module from ``request.loss`` (no footprint term).

    ``l1`` -> :class:`torch.nn.L1Loss`; ``mse`` -> :class:`torch.nn.MSELoss`;
    ``l1_msssim`` -> ``L1 + msssim_weight * (1 - SSIM)`` (MONAI ``SSIMLoss``, falls back to L1
    with a warning if monai is unavailable); ``l1_grad`` -> ``L1 + grad_weight * gradient-diff``;
    ``l1_boundary`` -> rim-weighted L1; ``l1grad_boundary`` -> rim-weighted ``L1 + gradient``.
    Raises ``ValueError`` on an unrecognized loss name so a typo never silently trains plain L1.
    """
    from torch import nn

    if request.loss == "l1":
        return nn.L1Loss()
    if request.loss == "mse":
        return nn.MSELoss()
    if request.loss == "l1_msssim":
        try:
            return _make_l1_msssim_loss(getattr(request, "msssim_weight", 0.1))
        except Exception:
            logger.warning("monai MS-SSIM loss unavailable; falling back to L1 for loss='l1_msssim'.")
            return nn.L1Loss()
    if request.loss == "l1_grad":
        return _make_l1_grad_loss(getattr(request, "grad_weight", 0.5), getattr(request, "grad_z_weight", 0.5))
    if request.loss == "l1_boundary":
        return _make_l1_boundary_loss()
    if request.loss == "l1grad_boundary":
        return _make_l1grad_boundary_loss(getattr(request, "grad_weight", 0.5), getattr(request, "grad_z_weight", 0.5))
    raise ValueError(
        f"Unknown loss {request.loss!r}. Valid: 'l1', 'mse', 'l1_msssim', 'l1_grad', 'l1_boundary', 'l1grad_boundary'."
    )


def _build_loss(request):
    """Construct the training loss: the base loss (:func:`_build_base_loss`), optionally wrapped
    with an additive soft-Tversky footprint term when ``dice_weight > 0`` so training is pulled
    toward the downstream segmentation objective (see :func:`_make_tversky_footprint`).
    """
    base = _build_base_loss(request)
    dice_weight = getattr(request, "dice_weight", 0.0)
    if dice_weight and dice_weight > 0:
        footprint = _make_tversky_footprint(
            dice_weight,
            getattr(request, "tversky_alpha", 0.5),
            getattr(request, "tversky_beta", 0.5),
            getattr(request, "dice_foreground_pctl", 70.0),
        )
        return _make_composite_loss(base, footprint)
    return base


def _set_msssim_warmup(loss_fn, warmup_epochs: float, batches_per_epoch: int):
    """Set an ``l1_msssim`` loss's SSIM-weight warm-up; return that loss, or None when no warm-up was set.

    The warm-up is counted in training batches (micro-batches), not optimizer steps: the trainer calls the returned
    loss's ``advance_warmup()`` once per batch. A footprint term (``dice_weight``) wraps the base loss, so the SSIM
    loss is looked for inside that wrapper too.
    """
    ssim_loss = getattr(loss_fn, "base", loss_fn)
    if not warmup_epochs or warmup_epochs <= 0 or not hasattr(ssim_loss, "set_warmup_steps"):
        return None
    ssim_loss.set_warmup_steps(int(warmup_epochs * batches_per_epoch))
    return ssim_loss if ssim_loss.warmup_steps else None


def cosine_lr_factor(step: int, total_steps: int, warmup_steps: int, min_lr_ratio: float) -> float:
    """LR multiplier at optimizer step ``step``: linear warmup, cosine decay, then HELD at the floor.

    ``CosineAnnealingLR`` is periodic -- past ``T_max`` it climbs back toward the peak -- and the
    trainer's step estimate is only an estimate, so any epoch that runs longer than estimated used
    to finish on a RISING learning rate (the texture-sweep arms reached ``eta_min`` at epoch 24 of
    30 and ended at 8x the floor, with the test loss rising over those last epochs). Clamping at
    ``total_steps`` makes an under-estimate cost a slightly early floor, never a re-warm.
    """
    warm_start = min_lr_ratio if min_lr_ratio > 0 else 1e-3
    if warmup_steps > 0 and step < warmup_steps:
        return warm_start + (1.0 - warm_start) * step / warmup_steps
    decay_steps = max(1, total_steps - warmup_steps)
    t = min(max(0, step - warmup_steps), decay_steps)
    return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * t / decay_steps))


def epoch_step_counts(stack_batches: Sequence[int], grad_accum_steps: int) -> tuple[int, int]:
    """(micro-batches, optimizer steps) per epoch from the measured per-stack batch counts.

    The two units are not interchangeable: the scheduler steps once per optimizer step, while
    the SSIM-weight warmup and the heartbeat count micro-batches.
    """
    batches = max(1, sum(stack_batches))
    return batches, max(1, -(-batches // max(1, grad_accum_steps)))


def _build_scheduler(optimizer, request, steps_per_epoch: int, n_epochs: int):
    """Build the LR scheduler and report whether it steps per optimizer-step.

    Returns ``(scheduler_or_None, step_per_optimizer_step)``:

    - ``cosine``: linear warmup (``warmup_frac`` of total steps) into a cosine decay to the floor
      ``lr_peak*min_lr_ratio``, held there past the estimated total (:func:`cosine_lr_factor`),
      stepped **per optimizer step** -> ``step_per_optimizer_step=True``.
    - ``exponential``: ``ExponentialLR(gamma=exponential_gamma)``, stepped **per epoch**.
    - ``plateau``: ``ReduceLROnPlateau`` on the train loss, stepped **per epoch**.
    - ``constant``: no scheduler (``None``); LR stays at ``learning_rate``.
    """
    from torch.optim import lr_scheduler

    if request.lr_schedule == "constant":
        return None, False

    if request.lr_schedule == "exponential":
        return lr_scheduler.ExponentialLR(optimizer, gamma=request.exponential_gamma), False

    if request.lr_schedule == "plateau":
        sched = lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)
        return sched, False

    # cosine: linear warmup -> cosine annealing -> floor, stepped per optimizer step.
    total_steps = max(1, steps_per_epoch * max(1, n_epochs))
    warmup_steps = int(total_steps * request.warmup_frac)
    min_lr_ratio = float(request.min_lr_ratio)
    sched = lr_scheduler.LambdaLR(
        optimizer, lambda step: cosine_lr_factor(step, total_steps, warmup_steps, min_lr_ratio)
    )
    return sched, True


def _select_training_devices(use_gpu: bool, gpu_device: int, gpu_devices: list[int] | None) -> list[int]:
    """Resolve the CUDA device ids for training.

    Returns ``[]`` on CPU, a single ``[gpu_device]`` for one card, or the de-duplicated
    ``gpu_devices`` list (primary first) for DataParallel. The trainer only wraps in
    ``nn.DataParallel`` when this returns >1 id and that many CUDA devices are present.
    """
    if not use_gpu:
        return []
    if gpu_devices:
        seen: list[int] = []
        for d in gpu_devices:
            di = int(d)
            if di not in seen:
                seen.append(di)
        return seen
    return [int(gpu_device)]


def finetune_labelfree(
    request, staging: LFStagingInfo, output_root: Path
) -> LFTrainOutcome:  # pragma: no cover - requires torch + GPU
    """Fine-tune the backbone on staged volumes and write a drop-in model directory."""
    import torch
    from torch import optim

    from bfs2.training.labelfree_arch import DEFAULT_LF_DYNUNET, DEFAULT_LF_INFERENCE_ARGS

    if request.from_scratch:
        # Random-init the default label-free DynUNet (or a base_ckpt's architecture if given).
        if request.base_ckpt is not None:
            arch = read_checkpoint_arch(request.base_ckpt)
            backbone_cfg, inf_args = arch.backbone_cfg, arch.inference_args
        else:
            backbone_cfg, inf_args = dict(DEFAULT_LF_DYNUNET), dict(DEFAULT_LF_INFERENCE_ARGS)
    else:
        if request.base_ckpt is None:
            raise ValueError("base_ckpt is required unless from_scratch=True.")
        # The checkpoint is self-describing — reconstruct the exact backbone from its
        # embedded hyper_parameters, then resolve the patch size from the same source.
        arch = read_checkpoint_arch(request.base_ckpt)
        backbone_cfg, inf_args = arch.backbone_cfg, arch.inference_args

    # Temporal context k: the model takes 2k+1 brightfield frames. A single-frame --init checkpoint is
    # inflated (see load_base_weights), so fine-tuning starts exactly at the single-frame model.
    temporal_context = int(getattr(request, "temporal_context", 0))
    if temporal_context and "in_channels" not in backbone_cfg:
        raise ValueError(
            f"--temporal-context {temporal_context} widens the backbone's input to {2 * temporal_context + 1} "
            f"channels, but {backbone_cfg.get('_target_')} has no in_channels parameter. Temporal context "
            f"supports DynUNet-style backbones; train this one with --temporal-context 0."
        )
    inflate_to = 0
    if request.from_scratch:
        # Also k = 0: a scratch model may borrow the architecture of a checkpoint trained with context.
        if temporal_context or "in_channels" in backbone_cfg:
            backbone_cfg = {**backbone_cfg, "in_channels": 2 * temporal_context + 1}
    elif arch.temporal_context != temporal_context:
        if arch.temporal_context or int(backbone_cfg.get("in_channels", 1)) != 1:
            raise ValueError(
                f"--init {Path(request.base_ckpt).name} was trained with temporal context {arch.temporal_context} "
                f"({backbone_cfg.get('in_channels')} input channels) and cannot start a temporal-context "
                f"{temporal_context} model. Initialize from a single-frame checkpoint (it is inflated) or from "
                f"one trained with --temporal-context {temporal_context}."
            )
        backbone_cfg = {**backbone_cfg, "in_channels": 2 * temporal_context + 1}
        inflate_to = temporal_context

    roi = resolve_roi_size(backbone_cfg, inf_args, request.roi_size)
    mode = inf_args.get("mode", "gaussian")
    device = torch.device(f"cuda:{request.gpu_device}" if request.use_gpu and torch.cuda.is_available() else "cpu")

    # Deep supervision (DynUNet only): train with extra multi-scale output heads for sharper
    # boundaries. The heads are kept OUT of the emitted inference config (``backbone_cfg`` stays
    # pristine) and stripped from the saved weights, so only ``train_backbone_cfg`` carries them
    # and the reloaded inference model is byte-identical to the non-deep-supervision case.
    train_backbone_cfg = dict(backbone_cfg)
    deep_supervision = False
    if request.deep_supervision:
        target = str(backbone_cfg.get("_target_", ""))
        if target.endswith("DynUNet"):
            strides = backbone_cfg.get("strides") or []
            max_ds = max(1, len(strides) - 2)
            n_ds = min(int(request.deep_supr_num), max_ds)
            if n_ds < request.deep_supr_num:
                logger.warning(
                    "deep_supr_num=%d exceeds the max %d for a %d-level DynUNet; using %d.",
                    request.deep_supr_num,
                    max_ds,
                    len(strides),
                    n_ds,
                )
            train_backbone_cfg["deep_supervision"] = True
            train_backbone_cfg["deep_supr_num"] = n_ds
            deep_supervision = True
        else:
            logger.warning("deep_supervision requested but backbone %s is not a DynUNet; ignoring.", target)

    # Whatever the base checkpoint does not supply keeps the values it is created with: every weight of a
    # from-scratch model, and the deep-supervision heads of a fine-tune.
    with _seeded_new_weights(int(request.seed) + _BACKBONE_INIT_SEED_OFFSET):
        backbone = reconstruct_backbone(train_backbone_cfg).to(device)
    if not request.from_scratch:
        load_base_weights(backbone, Path(request.base_ckpt), inflate_to=inflate_to)
        logger.info("Fine-tuning from %s", Path(request.base_ckpt).name)
    else:
        logger.info("Training from scratch (random init), backbone=%s", backbone_cfg.get("_target_"))

    # Wrap so the TRAINING forward matches inference (_CombinedModel: head(backbone(x))) for ANY
    # backbone, not just DynUNet. DynUNet returns a (B,1,Z,Y,X) tensor (no-op here); ViT/MAE
    # backbones (e.g. HieraMAE) may return a tuple/list/dict, which _primary_output reduces to the
    # prediction tensor. The label-free head is parameter-free, so a torch Identity head matches
    # emit_inference_config without needing cyto_dl to instantiate the checkpoint's BaseHead.
    class _LFForward(torch.nn.Module):
        def __init__(self, bb: torch.nn.Module):
            super().__init__()
            self.backbone = bb
            self.head = torch.nn.Identity()

        def forward(self, t: torch.Tensor) -> torch.Tensor:
            return self.head(_primary_output(self.backbone(t)))

    model = _LFForward(backbone).to(device)

    # Multi-GPU: DataParallel scatters each tile-batch across cards (primary = gpu_device,
    # which __post_init__ pins to gpu_devices[0]). Wrap AFTER base weights load so the master
    # copy carries them; unwrap via `.module` before state_dict()/eval (see below).
    from torch import nn as _nn

    devices = _select_training_devices(request.use_gpu, request.gpu_device, request.gpu_devices)
    if len(devices) > 1 and device.type == "cuda" and torch.cuda.device_count() >= len(devices):
        model = _nn.DataParallel(model, device_ids=devices)
        logger.info("DataParallel training across GPUs %s (batch split per card).", devices)

    # channels_last_3d: lay out (B,C,Z,Y,X) activations channel-last for faster cuDNN 3D convs.
    if request.channels_last and device.type == "cuda":
        model = model.to(memory_format=torch.channels_last_3d)

    # torch.compile the TRAINING forward only. ROI + batch are fixed so shapes are static
    # (dynamic=False, no recompiles). The eager ``model`` is kept for optimizer/eval/save/unwrap;
    # the compiled handle shares its parameters. Skipped under DataParallel (compile doesn't
    # compose with it) and on CPU; any compile failure falls back to eager.
    forward_model = model
    if request.torch_compile and device.type == "cuda" and not isinstance(model, _nn.DataParallel):
        try:
            forward_model = torch.compile(model, dynamic=False)
            logger.info("torch.compile enabled for the training forward (dynamic=False).")
        except Exception as e:
            logger.warning("torch.compile failed (%s); training in eager mode.", e)
            forward_model = model

    loss_fn = _build_loss(request).to(device)
    # Perceptual term: frozen copy of the pretrained encoder, feature-space L1. Built once, only
    # when asked for -- perceptual_weight=0.0 must leave every existing run byte-identical.
    perceptual_fn = None
    _pw = float(getattr(request, "perceptual_weight", 0.0))
    _hfw = float(getattr(request, "hf_weight", 0.0))
    _hfs = float(getattr(request, "hf_sigma", 2.0))
    _advw = float(getattr(request, "adv_weight", 0.0))
    _adv_gate = str(getattr(request, "adv_gate", "none")).lower()
    if _adv_gate not in ("none", "mitotic"):
        raise ValueError(f"adv_gate must be 'none' or 'mitotic', got {_adv_gate!r}.")
    if _adv_gate == "mitotic":
        if _advw <= 0.0:
            raise ValueError("adv_gate='mitotic' requires adv_weight > 0.")
        if request.dice_weight > 0:
            raise ValueError("adv_gate='mitotic' is incompatible with dice_weight > 0.")
    if _pw > 0.0:
        if request.base_ckpt is None:
            raise ValueError("perceptual_weight needs --init: the frozen encoder comes from the base checkpoint.")
        from bfs2.training.labelfree_perceptual import build_perceptual_loss

        # Every weight of the frozen encoder is loaded, but creating it draws from the generator the seeded blocks use.
        with _NEW_WEIGHTS_LOCK:
            perceptual_fn = build_perceptual_loss(request.base_ckpt, device)
    # AdamW: fused kernel on CUDA (single fused step over all params); peak LR is the
    # schedule's starting LR for cosine/exponential, else request.learning_rate.
    init_lr = request.lr_peak if request.lr_schedule in ("cosine", "exponential") else request.learning_rate
    optimizer = optim.AdamW(
        model.parameters(),
        lr=init_lr,
        weight_decay=request.weight_decay,
        fused=(device.type == "cuda"),
    )
    # EMA of the weights (labelfree_ema), off unless ema_decay > 0: a shadow of the unwrapped model, updated after every
    # optimizer step and never fed back to training. The held-out loss, the best-epoch selection, the epoch snapshots
    # and the saved checkpoint then use the shadow; the raw weights' held-out loss is logged beside it.
    _unwrapped_model = model.module if isinstance(model, _nn.DataParallel) else model
    from bfs2.training.labelfree_ema import make_ema, update_ema_after_step

    ema = None
    _ema_rows: list[list[float]] = []
    if request.ema_decay > 0:
        ema = make_ema(_unwrapped_model, request.ema_decay)
        logger.info(
            "EMA of the weights on: decay %.8f per optimizer step (half-life %.0f steps).",
            request.ema_decay,
            math.log(0.5) / math.log(request.ema_decay),
        )

    # AMP dtype: prefer bf16 (no GradScaler needed — wide exponent range) when CUDA
    # supports it; fall back to fp16 + GradScaler otherwise.
    use_amp = request.use_amp and device.type == "cuda"
    use_bf16 = use_amp and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and not use_bf16))
    # Texture terms (labelfree_texture_loss). The critic is built on the first batch, when the
    # channel counts are known; it runs in fp32 with its own Adam, outside the model's scaler.
    disc = None
    d_opt = None
    if _advw > 0.0 or _hfw > 0.0:
        from bfs2.training.labelfree_texture_loss import (
            PatchDiscriminator3D,
            highpass_l1,
            hinge_d_loss,
            hinge_g_loss,
        )
    adv_g_sum = adv_d_sum = 0.0

    rng = np.random.default_rng(request.seed)
    gen = torch.Generator(device=device)
    gen.manual_seed(int(request.seed))

    # Noise augmentation (simulated dim transmitted light, labelfree_noise_aug): off unless asked for. Its draws come
    # from a generator of its own, so rng and gen -- every tile order, flip and gamma -- are the same as without it.
    _na = request.noise_aug
    if _na:
        from bfs2.training import labelfree_noise_aug as _nam

        _na_camera = _nam.Camera(*request.noise_aug_camera)
        _na_gen = torch.Generator(device=device)
        _na_gen.manual_seed(int(request.seed) + _nam.SEED_OFFSET)
        _na_stacks = _nam.load_native_stacks(staging.train_pairs, request.noise_aug_native_dirs, _na_camera)
        logger.info(
            "Noise augmentation on: p=%.3f, f log-uniform in [%g, %g], camera offset=%.5f gain=%.3f read noise=%.5f; "
            "native stacks for %d training input(s) verified against their model-grid inputs.",
            request.noise_aug_prob,
            request.noise_aug_f_range[0],
            request.noise_aug_f_range[1],
            *_na_camera,
            len(_na_stacks),
        )
    # Extra held-out copies (e.g. the held-out frames dimmed): the selection loss becomes the mean over the held-out
    # set and them.
    _copy_sets = holdout_copy_sets(
        request.holdout_copy_dirs,
        staging.test_pairs,
        request.compartment,
        request.fl_source,
        request.use_aligned,
        temporal_context,
    )
    _copy_names = [name for name, _pairs in _copy_sets]
    _copy_rows: list[list[float]] = []

    # Shared across every model under this output dir (NOT per-model): the cache key fingerprints
    # the source file alone, and z-scoring is independent of loss/init/compartment, so each model
    # would otherwise re-derive a byte-identical copy. A loss sweep or train_labelfree_select run
    # fine-tunes N models over ONE dataset, so a per-model dir cost N x the decode+z-score and
    # N x the disk. Siblings bweight_cache/fg_cache stay per-model -- they key on pair.stem only,
    # which does not capture gold_fl_source, so sharing them WOULD collide.
    _zscore_cache_dir = request.output_dir / "zscore_cache"

    def _load_normalized(path: Path) -> np.ndarray:
        """Z-scored ``(Z, Y, X)`` float32 volume, cached to disk as fp16 to skip re-decode+zscore.

        The first epoch pays the ``tifffile.imread`` + z-score; later epochs (and reruns) mmap the
        cached fp16 array -- cutting the per-stack host cost the depth-1 prefetch is hiding when
        stacks are many/distinct or disk is slow. Best-effort: a cache-write failure never fails
        training. Mirrors the fp16 ``.npy`` caching used for the boundary-weight volumes.
        """
        if not request.cache_normalized_stacks:
            return zscore(_load_volume(path))
        cache = _zscore_cache_dir / f"{_zscore_cache_key(path)}.npy"
        if cache.exists():
            return np.asarray(np.load(cache, mmap_mode="r"), dtype=np.float32)
        arr = zscore(_load_volume(path))
        try:
            _zscore_cache_dir.mkdir(parents=True, exist_ok=True)
            _save_npy_atomic(cache, arr.astype(np.float16))
        except OSError as e:  # caching is best-effort; never fail training on a cache-write error
            logger.warning("z-score cache write failed for %s (%s); proceeding uncached.", path.name, e)
        return arr

    def _stack_to_device(path: Path) -> torch.Tensor:
        """Load a TIFF -> z-score -> ``(1, Z, Y, X)`` GPU tensor (one host->device copy)."""
        arr = _load_normalized(path)  # (Z, Y, X) float32, host
        host = torch.from_numpy(arr)[None]  # (1, Z, Y, X)
        del arr
        if device.type == "cuda":
            host = host.pin_memory()
        t = host.to(device, non_blocking=True)
        del host
        return t

    def _input_to_device(pair: LFSourcePair) -> torch.Tensor:
        """The pair's input frames -> ``(C, Z, Y, X)`` GPU tensor, each frame z-scored on its own."""
        if not pair.context_paths:
            return _stack_to_device(pair.input_path)
        from bfs2.preprocessing.label_free_temporal import stack_frames

        loaded = {path: _load_normalized(path) for path in dict.fromkeys(pair.context_paths)}  # an edge frame repeats
        host = torch.from_numpy(
            stack_frames([loaded[p] for p in pair.context_paths], [p.name for p in pair.context_paths])
        )
        del loaded
        if device.type == "cuda":
            host = host.pin_memory()
        return host.to(device, non_blocking=True)

    def _stack_pair_to_device(pair: LFSourcePair) -> tuple[torch.Tensor, torch.Tensor]:
        return _input_to_device(pair), _stack_to_device(pair.target_path)

    _mit_cents: list[tuple[float, float, float]] = []
    _shal_cents: list[tuple[float, float, float]] = []
    # The tile starts of the batch _iter_stack_tiles last yielded, for the noise augmentation.
    _batch_tile_starts: list[list[tuple[int, ...]]] = [[]]

    def _iter_stack_tiles(
        stack_in: torch.Tensor,
        stack_tgt: torch.Tensor,
        tile_flags: list[bool] | None = None,
        stack_w: torch.Tensor | None = None,
        stack_fg: torch.Tensor | None = None,
        drop_last: bool = False,
        cnr_keep: list[bool] | None = None,
    ):
        """Yield ``(x, y, w, fg)`` GPU tile batches covering the resident stacks.

        ``w`` is None unless ``stack_w`` (a CPU boundary-weight volume) is supplied for a boundary
        loss; ``fg`` is None unless ``stack_fg`` (a CPU gold-mask foreground volume) is supplied
        for the mask-gate Tversky footprint. Tile-start coords come from the shared ``tile_starts``
        helper, shuffled per stack, then chunked into batches. Each tile is sliced directly from
        the GPU-resident stack (zero per-patch host->device copy) and ``.clone()``-d so it is
        contiguous for in-place augmentation. When ``tile_flags`` is supplied (phenotype
        oversampling on), the per-epoch order is biased toward oversample tiles via
        :func:`bfs2.training.labelfree_oversample.build_oversampled_order` instead of a plain
        permutation. The weight/foreground tiles are sliced from the CPU volumes (same spatial
        coords) and moved to the tile's device per batch -- kept off-GPU-resident to spare VRAM.
        """
        from bfs2.preprocessing.label_free_prediction import tile_starts

        spatial = tuple(stack_in.shape[1:])  # (Z, Y, X)
        coords = tile_starts(spatial, tuple(roi), request.tile_overlap)
        if cnr_keep:
            from bfs2.training.labelfree_tile_cnr import filter_tiles

            # Drop attenuated tiles BEFORE the order is built, so the oversample
            # duplication is computed over the tiles that will actually train.
            coords, tile_flags = filter_tiles(coords, tile_flags, cnr_keep)
        shuffled = _stack_tile_order(coords, tile_flags, eff_oversample_fraction, rng)
        if (_mcf > 0.0 and _mit_cents) or (_scf > 0.0 and _shal_cents):
            # Replace a FRACTION of this epoch's crops with mitotic-centred ones. Replacement, not
            # addition, so crops/epoch (and the crop budget) are unchanged.
            from bfs2.training.labelfree_oversample import centered_tile_starts

            # Each population is sized on its own fraction, and the total is clamped to the epoch so
            # the replacement never grows it: `shuffled[: len - n_c]` with n_c > len would wrap to a
            # negative index and desynchronise crops/epoch from the scheduler's step count.
            n_m = int(round(_mcf * len(shuffled))) if _mit_cents else 0
            n_s = int(round(_scf * len(shuffled))) if _shal_cents else 0
            if n_m + n_s > len(shuffled):
                n_s = max(0, len(shuffled) - n_m)
                n_m = min(n_m, len(shuffled))
            n_c = n_m + n_s
            if n_c > 0:
                picks = [_mit_cents[int(i)] for i in rng.integers(0, len(_mit_cents), size=n_m)] if n_m else []
                picks += [_shal_cents[int(i)] for i in rng.integers(0, len(_shal_cents), size=n_s)] if n_s else []
                # Rebuild as fixed-width 3-tuples: tuple(seq) widens to tuple[int, ...] and the
                # helper's contract (and the slicing below) is (Z, Y, X).
                _sp3 = (int(spatial[0]), int(spatial[1]), int(spatial[2]))
                _roi3 = (int(roi[0]), int(roi[1]), int(roi[2]))
                cs = centered_tile_starts(
                    picks,
                    _sp3,
                    _roi3,
                    int(getattr(request, "mitotic_center_jitter", 8)),
                    rng,
                    allow_pad=bool(getattr(request, "mitotic_center_pad", True)),
                )
                shuffled = shuffled[: len(shuffled) - n_c] + [tuple(c) for c in cs]
                rng.shuffle(shuffled)
        for chunk in _chunk_coords(shuffled, request.batch_size, drop_last=drop_last):
            xs, ys, ws, fgs = [], [], [], []
            for combo in chunk:
                if any(int(st) < 0 or int(st) + roi[i] > stack_in.shape[1 + i] for i, st in enumerate(combo)):
                    xp, valid = _crop_padded(stack_in, combo, roi)
                    yp, _ = _crop_padded(stack_tgt, combo, roi)
                    xs.append(xp.clone())
                    ys.append(yp.clone())
                    if stack_w is not None:
                        # Take this crop's OWN validity mask: stack_w may live on the CPU while
                        # stack_in is GPU-resident, and multiplying by the input's mask mixes
                        # devices. Zero the weight in the replicated margin so the fabricated
                        # voxels supply no gradient, or the model learns to draw nuclei above the
                        # coverslip.
                        wp, w_valid = _crop_padded(stack_w, combo, roi)
                        ws.append((wp * w_valid if w_valid is not None else wp).to(stack_tgt.device, non_blocking=True))
                    if stack_fg is not None:
                        fp, _ = _crop_padded(stack_fg, combo, roi)
                        fgs.append(fp.to(stack_tgt.device, non_blocking=True))
                    continue
                sl = (slice(None),) + tuple(slice(st, st + roi[i]) for i, st in enumerate(combo))
                xs.append(stack_in[sl].clone())
                ys.append(stack_tgt[sl].clone())
                if stack_w is not None:
                    ws.append(stack_w[sl].to(stack_tgt.device, non_blocking=True))
                if stack_fg is not None:
                    fgs.append(stack_fg[sl].to(stack_tgt.device, non_blocking=True))
            x = torch.stack(xs, dim=0)  # (B, 1, Z, Y, X)
            y = torch.stack(ys, dim=0)
            w = torch.stack(ws, dim=0) if stack_w is not None else None
            fg = torch.stack(fgs, dim=0) if stack_fg is not None else None
            _batch_tile_starts[0] = chunk
            yield x, y, w, fg

    def _iter_random_tiles(
        stack_in: torch.Tensor,
        stack_tgt: torch.Tensor,
        tile_flags: list[bool] | None = None,
        stack_w: torch.Tensor | None = None,
        stack_fg: torch.Tensor | None = None,
        drop_last: bool = False,
        cnr_keep: list[bool] | None = None,
    ):
        """Per-epoch-resampled random crops (legacy ``patch_sampling='random'`` path).

        Yields ``(x, y, None, fg)`` -- the random path does not support boundary weighting
        (boundary losses require ``patch_sampling='tile'``, enforced at request validation), so
        ``stack_w`` is accepted but ignored. The mask-gate foreground ``stack_fg`` IS sliced (the
        Tversky footprint composes with non-boundary base losses under random sampling too).

        ``cnr_keep`` exists only to keep this signature identical to ``_iter_stack_tiles``
        (``iter_tiles`` binds to one or the other, so a mismatch is a call-site TypeError).
        It cannot be honoured here -- the per-tile keep flags are indexed by ``tile_starts``
        position and this path draws fresh random crops each epoch -- so it RAISES rather
        than silently training on tiles the gate rejected. Normally unreachable:
        ``tile_cnr_gate`` with ``patch_sampling='random'`` is refused at request validation.
        """
        if cnr_keep:
            raise ValueError(
                "The per-tile CNR gate requires patch_sampling='tile'; the random sampler has no "
                "stable tile index to gate. This should have been caught at request validation."
            )
        spatial = tuple(stack_in.shape[1:])
        coords = _random_tile_starts(spatial, roi, request.patches_per_volume, rng)
        for chunk in _chunk_coords(coords, request.batch_size, drop_last=drop_last):
            xs, ys, fgs = [], [], []
            for combo in chunk:
                sl = (slice(None),) + tuple(
                    slice(min(st, max(0, d - r)), min(st, max(0, d - r)) + min(r, d))
                    for st, d, r in zip(combo, spatial, roi, strict=False)
                )
                xs.append(stack_in[sl].clone())
                ys.append(stack_tgt[sl].clone())
                if stack_fg is not None:
                    fgs.append(stack_fg[sl].to(stack_tgt.device, non_blocking=True))
            fg = torch.stack(fgs, dim=0) if stack_fg is not None else None
            yield torch.stack(xs, dim=0), torch.stack(ys, dim=0), None, fg

    iter_tiles = _iter_stack_tiles if request.patch_sampling == "tile" else _iter_random_tiles

    # ---- Gold-source override: resolve boundary/footprint masks from a fixed fl_source (e.g. the
    # fully-denoised segmentation) instead of the training target, so a raw-target model is
    # supervised against the SAME gold as the preprocessed model. Built once per run. ----
    _gold_fl = getattr(request, "gold_fl_source", "") or ""
    _gold_lookup: dict = {}
    if _gold_fl and _gold_fl != request.fl_source:
        from bfs2.training.labelfree_project import discover_project_pairs as _discover_gold

        for _pd in {p.dataset_dir for p in staging.train_pairs if p.dataset_dir}:
            try:
                for _gp in _discover_gold(_pd, request.compartment, _gold_fl):
                    _gold_lookup[(_pd, _gp.stem)] = _gp.target_path
            except Exception as e:  # never let gold discovery break training
                logger.warning(
                    "gold_fl_source=%r discovery failed for %s (%s); using training targets.", _gold_fl, _pd, e
                )
        logger.info("Gold masks sourced from fl_source=%r for %d stack(s).", _gold_fl, len(_gold_lookup))

    def _gold_target(pair) -> Path:
        return gold_target_for_pair(pair, _gold_lookup)

    # ---- Strict preflight: fail a gold-dependent run up front if any training stack lacks a
    # resolvable gold mask, instead of silently falling back per stack (a mixed-gating run). ----
    if request.require_gold_masks and (
        _loss_needs_weight(request.loss) or (request.dice_weight > 0 and request.tversky_gate == "mask")
    ):
        from bfs2.training.labelfree_seg_eval import resolve_gold_mask_path as _rgmp

        def _resolve_gold(pair):
            _pd = pair.dataset_dir or (request.project_dirs[0] if request.project_dirs else None)
            return _rgmp(_gold_target(pair), _pd, request.compartment) if _pd is not None else None

        _missing = missing_gold_stems(staging.train_pairs, _resolve_gold)
        if _missing:
            raise ValueError(
                f"require_gold_masks=True but {len(_missing)} training stack(s) have no resolvable gold mask for "
                f"loss={request.loss!r}/tversky_gate={request.tversky_gate!r}: {_missing[:10]}"
                f"{' ...' if len(_missing) > 10 else ''}. Provide the gold masks (segment the "
                f"{request.gold_fl_source or request.fl_source!r} fluorescence) or set require_gold_masks=False "
                f"to allow per-stack fallback to uniform/intensity."
            )

    # ---- Boundary-weight (l1_boundary): per-voxel rim weight from the FL instance masks ----
    needs_weight = _loss_needs_weight(request.loss)
    _bweight_cache_dir = output_root / "bweight_cache"

    def _load_boundary_weight_cpu(pair, tgt_spatial: tuple[int, ...]) -> torch.Tensor:
        """Return a CPU ``(1, Z, Y, X)`` boundary weight aligned to the target, or all-ones.

        Computes :func:`boundary_weight_volume` from the stack's gold mask ONCE and caches it to
        disk (float16) so later epochs just reload. Falls back to a uniform weight (== plain L1
        for that stack) when the mask is missing or its shape doesn't match the target.
        """
        import numpy as _np

        ones = lambda: torch.ones((1, *tgt_spatial), dtype=torch.float32)  # noqa: E731
        # The cache key carries the class weight: a weighted run reloading an unweighted
        # cache would silently train with no emphasis at all.
        _mw = float(getattr(request, "mitotic_weight", 1.0))
        _suffix = "" if _mw == 1.0 else f"_mw{_mw:g}"
        cache = _bweight_cache_dir / f"{pair.stem}{_suffix}.npy"
        try:
            if cache.exists():
                w = _np.load(cache)
            else:
                from bfs2.training.labelfree_oversample import boundary_weight_volume
                from bfs2.training.labelfree_seg_eval import resolve_gold_mask_path

                project_dir = pair.dataset_dir or (request.project_dirs[0] if request.project_dirs else None)
                gold = (
                    resolve_gold_mask_path(_gold_target(pair), project_dir, request.compartment)
                    if project_dir is not None
                    else None
                )
                if gold is None:
                    logger.warning("No gold mask for %s; l1_boundary uses uniform weight (=L1) for it.", pair.stem)
                    return ones()
                mask = _np.asarray(tifffile.imread(str(gold)))
                w = boundary_weight_volume(mask, request.boundary_weight_alpha, request.boundary_weight_sigma)
                # Per-VOXEL class emphasis, on top of the rim emphasis. Tile oversampling cannot
                # reach this: mitotic nuclei are ~4% of objects but ~2.4% of foreground voxels,
                # so their gradient share is unchanged no matter how often their tiles are drawn.
                if float(getattr(request, "mitotic_weight", 1.0)) != 1.0:
                    from bfs2.training.class_filter import _volume_scene_id, extract_timepoint, load_label_class_map
                    from bfs2.training.labelfree_oversample import (
                        MITOTIC_CLASSES,
                        class_weight_volume,
                        resolve_predictions_csv,
                    )

                    # Resolve per-PAIR, not once for the run: in a pooled multi-plate run a single
                    # project would send every other plate's stacks to the wrong predictions CSV.
                    _explicit = getattr(request, "predictions_csv", None)
                    preds = resolve_predictions_csv(project_dir, Path(_explicit) if _explicit else None)
                    if preds is None:
                        logger.warning(
                            "mitotic_weight=%s but no predictions CSV for %s; skipping class weighting.",
                            request.mitotic_weight,
                            pair.stem,
                        )
                    else:
                        lut = load_label_class_map(
                            preds,
                            timepoint=extract_timepoint(pair.stem),
                            scene=_volume_scene_id(pair.stem),
                            min_confidence=request.class_min_confidence,
                        )
                        cw = class_weight_volume(mask, lut, {c: float(request.mitotic_weight) for c in MITOTIC_CLASSES})
                        n_w = int((cw != 1.0).sum())
                        logger.info(
                            "%s: mitotic voxel weight x%s on %d voxels (%.2f%% of foreground)",
                            pair.stem,
                            request.mitotic_weight,
                            n_w,
                            100.0 * n_w / max(1, int((mask > 0).sum())),
                        )
                        w = w * cw
                _bweight_cache_dir.mkdir(parents=True, exist_ok=True)
                _np.save(cache, w.astype(_np.float16))
            if tuple(w.shape) != tuple(tgt_spatial):
                logger.warning(
                    "Boundary weight %s shape %s != target %s; using uniform.", pair.stem, w.shape, tgt_spatial
                )
                return ones()
            return torch.from_numpy(_np.ascontiguousarray(w, dtype=_np.float32)).unsqueeze(0)
        except Exception as e:  # never let weighting break training
            logger.warning("Boundary weight load failed for %s (%s); using uniform.", pair.stem, e)
            return ones()

    # ---- Mask-gate foreground (tversky_gate="mask"): binary gold footprint from the instance masks ----
    _pgate = str(getattr(request, "perceptual_gate", "none")).lower()
    if _pgate not in ("none", "mitotic"):
        raise ValueError(f"perceptual_gate must be 'none' or 'mitotic', got {_pgate!r}.")
    if _pgate == "mitotic":
        if _pw <= 0.0:
            raise ValueError("perceptual_gate='mitotic' requires perceptual_weight > 0.")
        if request.dice_weight > 0:
            # The fg tile carries the Tversky mask gate when dice is on; the mitotic gate reuses
            # that channel, so the two are mutually exclusive rather than silently conflicting.
            raise ValueError("perceptual_gate='mitotic' is incompatible with dice_weight > 0.")
    # Either gated term rides the fg channel as a MITOTIC footprint instead of the Tversky mask.
    _mitgate = _pgate == "mitotic" or _adv_gate == "mitotic"
    needs_fg = (request.dice_weight > 0 and request.tversky_gate == "mask") or _mitgate
    _fg_cache_dir = output_root / "fg_cache"

    def _load_foreground_cpu(pair, tgt_spatial: tuple[int, ...]) -> torch.Tensor | None:
        """Return a CPU ``(1, Z, Y, X)`` gold-mask foreground (``mask > 0``, float32), or None.

        With ``perceptual_gate='mitotic'`` the footprint is the MITOTIC-ONLY labels instead, and
        feeds the per-tile perceptual gate rather than the Tversky mask gate.

        Caches the fp16 footprint to disk like the boundary weight. Returns None when the gold
        mask is missing or shape-mismatched, so the mask gate degrades to the intensity gate for
        that stack (never crashes training).
        """
        import numpy as _np

        # When the perceptual gate rides this channel the cached footprint is MITOTIC-ONLY --
        # a different array than the full foreground, so it gets its own cache key.
        cache = _fg_cache_dir / (f"{pair.stem}_mitgate.npy" if _mitgate else f"{pair.stem}.npy")
        try:
            if cache.exists():
                fg = _np.load(cache)
            else:
                from bfs2.training.labelfree_seg_eval import resolve_gold_mask_path

                project_dir = pair.dataset_dir or (request.project_dirs[0] if request.project_dirs else None)
                gold = (
                    resolve_gold_mask_path(_gold_target(pair), project_dir, request.compartment)
                    if project_dir is not None
                    else None
                )
                if gold is None:
                    logger.warning("No gold mask for %s; mask-gate Tversky falls back to intensity gate.", pair.stem)
                    return None
                mask = _np.asarray(tifffile.imread(str(gold)))
                if _mitgate:
                    from bfs2.training.class_filter import _volume_scene_id, extract_timepoint, load_label_class_map
                    from bfs2.training.labelfree_oversample import (
                        MITOTIC_CLASSES,
                        resolve_predictions_csv,
                    )

                    preds_csv = resolve_predictions_csv(
                        project_dir,
                        Path(request.predictions_csv) if getattr(request, "predictions_csv", None) else None,
                    )
                    if preds_csv is None:
                        logger.warning(
                            "perceptual_gate: no predictions CSV for %s; gate disabled for that stack.", pair.stem
                        )
                        return None
                    lut = load_label_class_map(
                        preds_csv,
                        timepoint=extract_timepoint(pair.stem),
                        scene=_volume_scene_id(pair.stem),
                        min_confidence=request.class_min_confidence,
                    )
                    mit_labels = [int(k) for k, v in lut.items() if str(v).lower() in MITOTIC_CLASSES]
                    fg = _np.isin(mask, mit_labels).astype(_np.float32)
                    logger.info(
                        "perceptual_gate %s: %d mitotic labels, %d voxels.", pair.stem, len(mit_labels), int(fg.sum())
                    )
                else:
                    fg = (mask > 0).astype(_np.float32)
                _fg_cache_dir.mkdir(parents=True, exist_ok=True)
                _np.save(cache, fg.astype(_np.float16))
            if tuple(fg.shape) != tuple(tgt_spatial):
                logger.warning(
                    "Foreground %s shape %s != target %s; mask-gate falls back to intensity gate.",
                    pair.stem,
                    fg.shape,
                    tgt_spatial,
                )
                return None
            return torch.from_numpy(_np.ascontiguousarray(fg, dtype=_np.float32)).unsqueeze(0)
        except Exception as e:  # never let the mask gate break training
            logger.warning("Foreground load failed for %s (%s); using intensity gate.", pair.stem, e)
            return None

    class _StackPrefetcher:
        """Double-buffer: a worker thread loads the next stack pair to GPU while training.

        Depth-1 queue; ``prefetch=False`` makes ``next()`` load synchronously instead.
        """

        def __init__(self, pairs: list[LFSourcePair]):
            import queue
            import threading

            self._pairs = pairs
            self._enabled = request.prefetch and len(pairs) > 1
            self._q: queue.Queue = queue.Queue(maxsize=1)
            self._idx = 0
            self._thread = None
            if self._enabled:
                self._thread = threading.Thread(target=self._worker, daemon=True)
                self._thread.start()

        def _worker(self):
            try:
                for pair in self._pairs:
                    self._q.put((pair, _stack_pair_to_device(pair)))
            except BaseException as e:  # the training thread would otherwise wait on the queue forever
                self._q.put(e)
                return
            self._q.put(None)

        def __iter__(self):
            if self._enabled:
                while True:
                    item = self._q.get()
                    if item is None:
                        break
                    if isinstance(item, BaseException):
                        raise item
                    pair, (stack_in, stack_tgt) = item
                    yield pair, stack_in, stack_tgt
            else:
                for pair in self._pairs:
                    stack_in, stack_tgt = _stack_pair_to_device(pair)
                    yield pair, stack_in, stack_tgt

    # Drop the trailing partial batch per stack ONLY when compilation is actually active, so every
    # training batch is the same shape and torch.compile does not recompile once per stack.
    # forward_model is the compiled wrapper only when compile succeeded (not CPU / DataParallel /
    # a setup failure); in those eager paths keep partial batches -- they cost nothing and preserve
    # full per-epoch tile coverage.
    drop_partial = forward_model is not model

    # ---- Mitotic-CENTRED crop starts: per-stack centroids, built once ----
    _mcf = float(getattr(request, "mitotic_centered_fraction", 0.0))
    _scf = float(getattr(request, "shallow_centered_fraction", 0.0))
    # Keyed by pair.input_path, not pair.stem -- stems collide across pooled plates (see
    # oversample_flags below); a stem key would hand the second plate the first plate's centroids.
    _mit_centroids: dict[Path, list[tuple[float, float, float]]] = {}
    _shallow_centroids: dict[Path, list[tuple[float, float, float]]] = {}

    def _mitotic_centroids_for(pair) -> list[tuple[float, float, float]]:
        """Centroids of this stack's mitotic-class gold objects (cached; [] when unavailable).

        Resolved per PAIR, not once per run: each project carries its own classification CSV, so a
        single resolution would send every other plate's stacks to the wrong labels and silently
        centre on nothing.
        """
        if pair.input_path in _mit_centroids:
            return _mit_centroids[pair.input_path]
        out: list[tuple[float, float, float]] = []
        try:
            from bfs2.training.class_filter import _volume_scene_id, extract_timepoint, load_label_class_map
            from bfs2.training.labelfree_oversample import (
                MITOTIC_CLASSES,
                object_centroids,
                resolve_predictions_csv,
            )
            from bfs2.training.labelfree_seg_eval import resolve_gold_mask_path

            project_dir = pair.dataset_dir or (request.project_dirs[0] if request.project_dirs else None)
            gold = resolve_gold_mask_path(_gold_target(pair), project_dir, request.compartment) if project_dir else None
            preds = resolve_predictions_csv(
                project_dir, Path(request.predictions_csv) if getattr(request, "predictions_csv", None) else None
            )
            if gold is None:
                logger.warning("centred crops: no gold mask for %s; grid tiles only there.", pair.stem)
            else:
                cents = object_centroids(tifffile.imread(str(gold)))
                # Objects within half an ROI of the coverslip face, ANY class -- needs only the gold
                # mask, so it is populated even without a classifier CSV. Clamping is what
                # de-centres them, so before the padding fix these were the one population that
                # could never sit at a crop centre -- measured as the depth band where the model
                # reproduces fluorescence intensity worst (RF AUC 0.620 vs 0.883 for real FL).
                _shallow_centroids[pair.input_path] = [c for c in cents.values() if c[0] < roi[0] / 2]
                logger.info(
                    "shallow-centred: %s has %d objects within %d planes of the coverslip.",
                    pair.stem,
                    len(_shallow_centroids[pair.input_path]),
                    roi[0] // 2,
                )
                if preds is None:
                    logger.warning("mitotic-centred: no predictions CSV for %s; no mitotic centring there.", pair.stem)
                else:
                    lut = load_label_class_map(
                        preds,
                        timepoint=extract_timepoint(pair.stem),
                        scene=_volume_scene_id(pair.stem),
                        min_confidence=request.class_min_confidence,
                    )
                    out = [c for lb, c in cents.items() if str(lut.get(int(lb), "")).lower() in MITOTIC_CLASSES]
                    logger.info("mitotic-centred: %s has %d mitotic objects to centre on.", pair.stem, len(out))
        except Exception as e:  # never let sampling break training
            logger.warning("mitotic-centred: centroid lookup failed for %s (%s); grid tiles only.", pair.stem, e)
        _mit_centroids[pair.input_path] = out
        _shallow_centroids.setdefault(pair.input_path, [])
        return out

    # ---- Phenotype (mitotic) oversampling plan: per-stack tile flags (built once) ----
    # Active when oversample_fraction>0 or class_fraction_rules are set; needs the project's
    # gold masks + classifier predictions. Skips gracefully (training runs unweighted) when
    # the project / predictions / gold masks can't be resolved.
    # Keyed by pair.input_path, NOT pair.stem: collect_lf_pairs globs several dataset_dirs
    # and derives the stem from the file name, so two plates that both hold e.g.
    # "scene0_bf.tif" produce two pairs with the same stem. Keying by stem let the second
    # plate's flags overwrite the first's, and every read then applied one stack's mitotic
    # tile map to the other stack. input_path is unique per pair.
    oversample_flags: dict[Path, list[bool]] = {}
    oversample_rules = []
    if request.class_fraction_rules:
        from bfs2.training.sampling import parse_class_fraction_rules

        oversample_rules = parse_class_fraction_rules(request.class_fraction_rules)
    # Boost target for build_oversampled_order: the explicit convenience fraction wins; when it
    # is 0 but class-fraction rules are set, use the largest rule fraction so rules-only
    # oversampling actually boosts (otherwise a 0 target yields a plain, unboosted order).
    eff_oversample_fraction = request.oversample_fraction
    if eff_oversample_fraction <= 0.0 and oversample_rules:
        eff_oversample_fraction = max(frac for _rule, frac in oversample_rules)
    oversample_active = (
        request.oversample_fraction > 0.0 or bool(oversample_rules)
    ) and request.patch_sampling == "tile"
    if oversample_active:
        sources = resolve_oversample_sources(
            staging.train_pairs,
            fallback_project=request.project_dirs[0] if request.project_dirs else None,
            explicit_predictions_csv=request.predictions_csv,
        )
        if not sources:
            logger.warning("Oversampling requested but no project/predictions CSV resolved; training unweighted.")
        else:
            logger.info(
                "Phenotype oversampling on: %d/%d stacks resolved, predictions=%s target_fraction=%.3f",
                len(sources),
                len(staging.train_pairs),
                ", ".join(sorted({csv.name for _p, _d, csv in sources})),
                request.oversample_fraction,
            )
            for pair, pair_project, predictions_csv in sources:
                flags = _stack_oversample_flags(
                    pair,
                    pair_project,
                    predictions_csv,
                    roi,
                    request.tile_overlap,
                    compartment=request.compartment,
                    interphase_class=request.interphase_class,
                    rules=oversample_rules,
                    min_confidence=request.class_min_confidence,
                )
                if flags is not None and any(flags):
                    oversample_flags[pair.input_path] = flags
            if not oversample_flags:
                logger.warning("Oversampling: no oversample tiles found across stacks; training unweighted.")

    # ---- Per-TILE local-CNR gate (independent of the stack gate, which ran before the split) ----
    # Scores each tile against the background of its OWN z-planes and drops only the attenuated
    # tiles, so a stack with a clean bottom and an unusable top contributes its clean tiles
    # instead of being kept or discarded whole. tile_cnr_min <= 0 is a report-only pass.
    tile_cnr_keep: dict[Path, list[bool]] = {}
    if getattr(request, "tile_cnr_gate", False):
        from bfs2.training.labelfree_tile_cnr import apply_tile_cnr_gate, write_tile_cnr_csv

        gate = apply_tile_cnr_gate(staging.train_pairs, request, roi, request.tile_overlap)
        tile_cnr_keep = gate.flags_by_input_path
        if gate.rows:
            tile_cnr_csv = write_tile_cnr_csv(gate.rows, output_root / "tile_cnr_gate.csv")
            logger.info(
                "Tile CNR gate (min=%.2f, measure=%s): %d tile(s) across %d stack(s), %d measurable, %d rejected -> %s",
                float(getattr(request, "tile_cnr_min", 0.0) or 0.0),
                (getattr(request, "tile_cnr_fl_source", "") or request.fl_source),
                gate.n_tiles,
                len(staging.train_pairs),
                gate.n_measurable,
                gate.n_rejected,
                tile_cnr_csv,
            )

    # ---- Per-stack report stats (z-slices / tiles / oversample tiles), built once ----
    from bfs2.preprocessing.label_free_prediction import tile_starts as _tile_starts
    from bfs2.training.labelfree_report import StackStat

    stack_stats: list[StackStat] = []
    stack_batches: list[int] = []
    _stat_rng = np.random.default_rng(request.seed)
    # Flags AFTER the per-tile CNR filter, keyed by input_path. The crops_per_epoch block below
    # re-reads them and gates on len(flags) == s.n_tiles, so it must see the same filtered list
    # the stats loop counted -- otherwise the report silently drops the oversample boost.
    report_flags: dict[Path, list[bool]] = {}
    for p in staging.train_pairs:
        spatial = _volume_shape(p.input_path)
        coords = _tile_starts(spatial, tuple(roi), request.tile_overlap)
        flags = oversample_flags.get(p.input_path, [])
        # Apply the same tile filter _iter_stack_tiles does, or the report counts tiles the model
        # never sees: crops_per_epoch / crops_seen_total are what runs are budget-matched on.
        keep = tile_cnr_keep.get(p.input_path)
        if keep:
            from bfs2.training.labelfree_tile_cnr import filter_tiles as _filter_tiles

            coords, filtered = _filter_tiles(coords, flags or None, keep)
            flags = list(filtered or [])
        report_flags[p.input_path] = flags
        n_tiles = len(coords)
        # Tiles actually trained/epoch: derive from the SAME per-stack sampling order the training
        # loop draws -- random crops (max(1, patches_per_volume)) for patch_sampling="random", or the
        # (possibly duplicated) oversampled/permuted tile order for "tile" -- then apply the loop's
        # _chunk_coords with drop_last=drop_partial. So the report matches what the model really trains
        # on for BOTH sampling modes (not the raw tile grid). drop_partial drops the trailing partial
        # batch per stack when compile is active (keeps torch.compile warm); eager keeps it.
        if request.patch_sampling == "tile":
            order = _stack_tile_order(coords, flags or None, eff_oversample_fraction, _stat_rng)
        else:
            order = _random_tile_starts(spatial, roi, request.patches_per_volume, _stat_rng)
        batches = _chunk_coords(order, request.batch_size, drop_last=drop_partial)
        n_trained = sum(len(c) for c in batches)
        stack_batches.append(len(batches))
        stack_stats.append(
            StackStat(
                stem=p.stem,
                n_z_slices=int(spatial[0]),
                n_tiles=int(n_tiles),
                n_oversample_tiles=int(sum(flags)),
                n_trained_tiles=int(n_trained),
            )
        )
    # crops_per_epoch + achieved fraction reflect the BOOSTED training order (oversample tiles
    # are duplicated to hit the target), not the raw per-stack tile counts, so the report shows
    # what the model actually trains on.
    if oversample_active and any(s.n_oversample_tiles for s in stack_stats):
        from bfs2.training.labelfree_oversample import build_oversampled_order as _bos

        _rep_rng = np.random.default_rng(request.seed)
        crops_per_epoch, boosted_over = 0, 0
        for p, s in zip(staging.train_pairs, stack_stats, strict=False):
            # input_path, not stem (#618): stems collide across plates. report_flags, not
            # oversample_flags: these must be the CNR-filtered flags the stats loop counted.
            flags = report_flags.get(p.input_path, [])
            if flags and len(flags) == s.n_tiles:
                # Not `order`: that name already holds the list[tuple[int, ...]]
                # coordinate order from the stack-stats loop above, whereas _bos
                # returns tile INDICES into `flags`.
                boost_order = _bos(flags, eff_oversample_fraction, _rep_rng)
                crops_per_epoch += len(boost_order)
                boosted_over += sum(1 for i in boost_order if flags[i])
            else:
                crops_per_epoch += s.n_tiles
        achieved_fraction = (boosted_over / crops_per_epoch) if crops_per_epoch else 0.0
    elif request.patch_sampling == "tile":
        crops_per_epoch = sum(s.n_tiles for s in stack_stats)
        achieved_fraction = 0.0
    else:
        # Random sampling draws max(1, patches_per_volume) crops per stack, NOT the raw tile grid.
        crops_per_epoch = max(1, request.patches_per_volume) * len(stack_stats)
        achieved_fraction = 0.0

    # Steps/epoch for the cosine schedule, from the SAME per-stack order the loop draws: the
    # oversampled order DUPLICATES phenotype tiles (+~20% on the mitotic sweep), and the CNR filter
    # drops some, so the raw tile grid is the wrong count -- with it the cosine reached its floor at
    # epoch 24 of 30. One scheduler step per optimizer step, i.e. per grad_accum_steps batches.
    batches_per_epoch, steps_per_epoch = epoch_step_counts(stack_batches, request.grad_accum_steps)
    scheduler, sched_per_step = _build_scheduler(optimizer, request, steps_per_epoch, request.n_epochs)

    # SSIM-weight warmup (l1_msssim only): ramp the SSIM weight 0 -> target over the first
    # ``msssim_warmup_epochs`` epochs so it doesn't fight the LR warmup. Lets a larger target
    # weight train stably (a large constant weight diverges during warmup).
    _warmup_epochs = getattr(request, "msssim_warmup_epochs", 0.0)
    _ssim_loss = _set_msssim_warmup(loss_fn, _warmup_epochs, batches_per_epoch)
    if _ssim_loss is not None:
        logger.info(
            "SSIM-weight warmup: ramping weight 0 -> %.3f over %d steps (%.2f epochs).",
            request.msssim_weight,
            _ssim_loss.warmup_steps,
            _warmup_epochs,
        )

    train_losses: list[float] = []
    test_losses: list[float] = []
    snapshots_dir: Path | None = None
    plateau_epoch: int | None = None
    best_test_loss = float("inf")
    # Best (lowest test-loss) backbone weights seen so far, kept on CPU. The final saved
    # The saved checkpoint is this pre-overfit one -- not the last epoch -- so early-stop +
    # snapshots protect against overfitting. None until the first held-out eval (or when
    # there is no test set), in which case the last epoch's weights are saved as before.
    best_backbone_state: dict[str, torch.Tensor] | None = None
    early_stopped = False
    epochs_completed = 0
    # Wall-clock timing for the run report: total training time + per-epoch seconds. Measured
    # inside the training fn (import here, not at module top) so the GPU-free import path is unaffected.
    import time

    def _held_out_loss(net: torch.nn.Module, pairs: list[LFSourcePair]) -> float:
        """Mean loss of ``net`` over the grid tiles of ``pairs``; the tile orders draw from ``rng``.

        The loss is in eval mode for the pass, so an ``l1_msssim`` loss scores it at its target SSIM weight, wherever
        its warm-up stands. No other loss depends on the mode.
        """
        loss_fn.eval()
        total, count = 0.0, 0
        with torch.no_grad():
            for _pair, stack_in, stack_tgt in _StackPrefetcher(pairs):
                for x, y, _w, _fg in _iter_stack_tiles(stack_in, stack_tgt):
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                        pred = net(x)
                        # test loss is monitoring-only: uniform weight makes l1_boundary == L1,
                        # and the footprint (if any) uses the intensity gate here.
                        loss = loss_fn(pred, y, torch.ones_like(y)) if needs_weight else loss_fn(pred, y)
                    total += float(loss) * x.shape[0]
                    count += x.shape[0]
                    del x, y, loss
                del stack_in, stack_tgt
        loss_fn.train()
        return total / max(1, count)

    per_epoch_s: list[float] = []
    _train_start = time.monotonic()
    for epoch in range(request.n_epochs):
        _epoch_start = time.monotonic()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        model.train()
        epoch_loss, n = 0.0, 0
        optimizer.zero_grad(set_to_none=True)
        micro = 0
        adv_g_sum = adv_d_sum = 0.0
        x_adv = None
        _na_fs: list[float] = []
        _na_tiles = 0
        for pair, stack_in, stack_tgt in _StackPrefetcher(staging.train_pairs):
            _tgt_spatial = tuple(stack_tgt.shape[1:])
            _mit_cents = _mitotic_centroids_for(pair) if (_mcf > 0.0 or _scf > 0.0) else []
            _shal_cents = _shallow_centroids.get(pair.input_path, []) if _scf > 0.0 else []
            stack_w = _load_boundary_weight_cpu(pair, _tgt_spatial) if needs_weight else None
            stack_fg = _load_foreground_cpu(pair, _tgt_spatial) if needs_fg else None
            if _na:
                _na_ns = _na_stacks[pair.input_path]
                _na_dev = torch.from_numpy(_na_ns.raw.astype(np.float32)).to(device)
            for x, y, w, fg in iter_tiles(
                stack_in,
                stack_tgt,
                oversample_flags.get(pair.input_path),
                stack_w,
                stack_fg,
                drop_last=drop_partial,
                cnr_keep=tile_cnr_keep.get(pair.input_path),
            ):
                if _na:
                    # Before every other augmentation: the dimming acts on raw counts, gamma on the z-scored tile.
                    x, _fs = _nam.apply_noise_aug(
                        x,
                        _batch_tile_starts[0],
                        _na_dev,
                        _na_ns,
                        roi,
                        _na_gen,
                        prob=request.noise_aug_prob,
                        f_range=request.noise_aug_f_range,
                        camera=_na_camera,
                    )
                    _na_tiles += len(_fs)
                    _na_fs += [v for v in _fs if v is not None]
                if request.augment:
                    from bfs2.training.labelfree_augment import augment_batch

                    aug = augment_batch(
                        x,
                        y,
                        gen=gen,
                        flip=request.aug_flip,
                        rot90=request.aug_rot90,
                        gamma=request.aug_gamma,
                        noise_std=request.aug_noise_std,
                        weight=w,
                        mask=fg,
                    )
                    aug = aug + (None,) * (4 - len(aug))  # pad (x,y[,w[,fg]]) -> (x, y, w, fg)
                    x, y, w, fg = aug
                if request.channels_last and device.type == "cuda":
                    x = x.contiguous(memory_format=torch.channels_last_3d)
                    y = y.contiguous(memory_format=torch.channels_last_3d)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    # torch.compile is lazy: a compile error can surface on the FIRST forward, not
                    # at torch.compile() setup. On failure, fall back to eager for the rest of the
                    # run (once); a genuine eager error (forward_model is model) still propagates.
                    try:
                        pred = forward_model(x)
                    except Exception as e:
                        if forward_model is model:
                            raise
                        logger.warning("Compiled forward failed (%s); falling back to eager mode.", e)
                        forward_model = model
                        pred = forward_model(x)
                    # With the mitotic gate, fg is the GATE channel, not the Tversky mask --
                    # keep it out of the base loss (whose 3-arg form would reject it).
                    fg_loss = None if _mitgate else fg
                    if deep_supervision and pred.dim() == y.dim() + 1:
                        # DynUNet training-mode output: (B, n_heads, C, Z, Y, X) multi-scale stack.
                        loss = _deep_supervision_loss(pred, y, w, loss_fn, fg_loss)
                        p_main = pred[:, 0]
                    else:
                        loss = _call_loss(loss_fn, pred, y, w, fg_loss)
                        p_main = pred
                    if _ssim_loss is not None:
                        _ssim_loss.advance_warmup()
                    if perceptual_fn is not None:
                        if _pgate == "mitotic":
                            # Undiluted: feature loss only on tiles that CONTAIN mitotic voxels.
                            g = (fg.flatten(1).amax(dim=1) > 0) if fg is not None else None
                            if g is not None and bool(g.any()):
                                loss = loss + _pw * perceptual_fn(p_main[g], y[g])
                        else:
                            loss = loss + _pw * perceptual_fn(p_main, y)
                    if _hfw > 0.0:
                        loss = loss + _hfw * highpass_l1(p_main, y, w, sigma=_hfs)
                    if _advw > 0.0:
                        if disc is None:
                            with _seeded_new_weights(int(request.seed) + _CRITIC_INIT_SEED_OFFSET):
                                disc = PatchDiscriminator3D(in_channels=x.shape[1] + y.shape[1]).to(device)
                            d_opt = optim.Adam(disc.parameters(), lr=float(request.adv_lr), betas=(0.0, 0.9))
                        # Gate: the whole game is played on mitotic-containing tiles when asked.
                        if _adv_gate == "mitotic":
                            g_adv = (fg.flatten(1).amax(dim=1) > 0) if fg is not None else None
                            x_adv = x[g_adv] if g_adv is not None and bool(g_adv.any()) else None
                        else:
                            g_adv, x_adv = None, x
                        # Ramp over the first two epochs so an untrained critic does not steer
                        # the fine-tune away from the checkpoint before it can tell real from fake.
                        adv_w = _advw * min(1.0, (epoch + 1) / 2.0)
                        if x_adv is not None:
                            p_adv = p_main[g_adv] if g_adv is not None else p_main
                            with torch.amp.autocast("cuda", enabled=False):
                                g_loss = hinge_g_loss(disc(torch.cat([x_adv.float(), p_adv.float()], 1)))
                            loss = loss + adv_w * g_loss
                            adv_g_sum += float(g_loss.detach()) * x_adv.shape[0]
                bs = x.shape[0]
                epoch_loss += float(loss.detach()) * bs
                n += bs
                scaler.scale(loss / request.grad_accum_steps).backward()
                if disc is not None and x_adv is not None:
                    # Critic step on the SAME tiles, prediction detached. zero_grad first: the
                    # generator backward above also deposited gradients in the critic.
                    d_opt.zero_grad(set_to_none=True)
                    y_adv = y[g_adv] if g_adv is not None else y
                    with torch.amp.autocast("cuda", enabled=False):
                        d_loss = hinge_d_loss(
                            disc(torch.cat([x_adv.float(), y_adv.float()], 1)),
                            disc(torch.cat([x_adv.float(), p_adv.detach().float()], 1)),
                        )
                    d_loss.backward()
                    d_opt.step()
                    adv_d_sum += float(d_loss.detach()) * x_adv.shape[0]
                    del y_adv, d_loss
                micro += 1
                if micro % request.grad_accum_steps == 0:
                    if request.grad_clip_norm and request.grad_clip_norm > 0:
                        if scaler.is_enabled():
                            scaler.unscale_(optimizer)
                        _clip_grad_norm(model.parameters(), request.grad_clip_norm)
                    _scale_before = scaler.get_scale() if ema is not None else 0.0
                    scaler.step(optimizer)
                    scaler.update()
                    if ema is not None:
                        update_ema_after_step(ema, _unwrapped_model, scaler, _scale_before)
                    optimizer.zero_grad(set_to_none=True)
                    if sched_per_step and scheduler is not None:
                        scheduler.step()
                del x, y, w, fg, pred, loss
                # Intra-epoch heartbeat: per-epoch logging alone is too sparse when full
                # tiling makes an epoch hundreds of steps long.
                if micro % _LOG_EVERY_STEPS == 0:
                    logger.info(
                        "  epoch %d/%d step %d/~%d running_loss=%.4f lr=%.2e",
                        epoch + 1,
                        request.n_epochs,
                        micro,
                        batches_per_epoch,
                        epoch_loss / max(1, n),
                        optimizer.param_groups[0]["lr"],
                    )
            del stack_in, stack_tgt
            if _na:
                del _na_dev
        # Flush a trailing partial accumulation window.
        if micro % request.grad_accum_steps != 0:
            if request.grad_clip_norm and request.grad_clip_norm > 0:
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                _clip_grad_norm(model.parameters(), request.grad_clip_norm)
            _scale_before = scaler.get_scale() if ema is not None else 0.0
            scaler.step(optimizer)
            scaler.update()
            if ema is not None:
                update_ema_after_step(ema, _unwrapped_model, scaler, _scale_before)
            optimizer.zero_grad(set_to_none=True)
            if sched_per_step and scheduler is not None:
                scheduler.step()
        train_losses.append(epoch_loss / max(1, n))
        if _na:
            logger.info(
                "noise aug epoch %d: dimmed %d/%d tiles (%.3f); f median %.4f, min %.4f, max %.4f",
                epoch + 1,
                len(_na_fs),
                _na_tiles,
                len(_na_fs) / max(1, _na_tiles),
                float(np.median(_na_fs)) if _na_fs else float("nan"),
                min(_na_fs, default=float("nan")),
                max(_na_fs, default=float("nan")),
            )

        # Held-out loss every eval_every_n_epochs (always the final epoch); skipped epochs append
        # NaN so the curve/report/early-stop stay epoch-aligned. This is the big between-epoch gap
        # on large volumes -- tiling + forwarding the held-out stacks -- and only feeds monitoring.
        _eval_every = max(1, getattr(request, "eval_every_n_epochs", 1))
        _do_eval = ((epoch + 1) % _eval_every == 0) or (epoch + 1 == request.n_epochs)
        if staging.test_pairs and _do_eval:
            model.eval()
            eval_model = ema.module if ema is not None else model
            # The test loss must cover the holdout GRID, never centred crops: the centroid lists
            # are the last TRAINING stack's, and with padding on a foreign centroid can miss the
            # held-out volume entirely (S9 coordinates inside S11 -> "crop start misses volume").
            _mit_cents, _shal_cents = [], []
            _held_out = _held_out_loss(eval_model, staging.test_pairs)
            # Everything scored after this is extra monitoring, and must leave the numpy stream that training's
            # tile orders draw from as the held-out loss left it.
            _rng_state = rng.bit_generator.state
            if not _copy_sets:
                test_losses.append(_held_out)
            else:
                # Each copy is scored exactly like the held-out set; the selection loss is their mean.
                _losses = [_held_out, *(_held_out_loss(eval_model, _cpairs) for _name, _cpairs in _copy_sets)]
                test_losses.append(float(np.mean(_losses)))
                _copy_rows.append([epoch + 1, *_losses, test_losses[-1]])
                write_epoch_losses(
                    output_root / "holdout_copies_loss.csv", ["held_out", *_copy_names, "mean"], _copy_rows
                )
                logger.info(
                    "held-out loss epoch %d: %s; mean %.5f (selection loss)",
                    epoch + 1,
                    ", ".join(f"{n}={v:.5f}" for n, v in zip(["held_out", *_copy_names], _losses, strict=True)),
                    test_losses[-1],
                )
            if ema is not None:
                # The raw weights' held-out loss, logged beside the EMA weights' and never used.
                _raw_held_out = _held_out_loss(model, staging.test_pairs)
                _ema_rows.append([epoch + 1, _held_out, _raw_held_out])
                write_epoch_losses(output_root / "ema_heldout_loss.csv", ["ema", "raw"], _ema_rows)
                logger.info(
                    "held-out loss epoch %d: EMA weights %.5f (selected on), raw weights %.5f",
                    epoch + 1,
                    _held_out,
                    _raw_held_out,
                )
            rng.bit_generator.state = _rng_state
        elif staging.test_pairs:
            test_losses.append(float("nan"))  # skipped-eval epoch; keeps lists epoch-aligned

        if scheduler is not None and not sched_per_step:
            if request.lr_schedule == "plateau":
                scheduler.step(train_losses[-1])
            else:
                scheduler.step()

        cur_lr = optimizer.param_groups[0]["lr"]
        peak_gb = (torch.cuda.max_memory_allocated(device) / 2**30) if device.type == "cuda" else 0.0
        logger.info(
            "epoch %d/%d train_loss=%.5f%s%s lr=%.2e peak_mem=%.2fGB",
            epoch + 1,
            request.n_epochs,
            train_losses[-1],
            f" test_loss={test_losses[-1]:.5f}" if (test_losses and test_losses[-1] == test_losses[-1]) else "",
            f" adv_g={adv_g_sum / max(1, n):.4f} adv_d={adv_d_sum / max(1, n):.4f}" if disc is not None else "",
            cur_lr,
            peak_gb,
        )
        if device.type == "cuda":
            torch.cuda.empty_cache()

        epochs_completed = epoch + 1
        per_epoch_s.append(time.monotonic() - _epoch_start)

        # Track the best (lowest) test-loss epoch (1-based) for the plateau report, and snapshot
        # its backbone weights to CPU so the saved checkpoint is the best (pre-overfit) one.
        if test_losses and test_losses[-1] < best_test_loss:
            best_test_loss = test_losses[-1]
            plateau_epoch = epoch + 1
            _best_core = ema.module if ema is not None else _unwrapped_model
            best_backbone_state = {k: v.detach().cpu().clone() for k, v in _best_core.backbone.state_dict().items()}

        # Timestamped epoch snapshot of the *unwrapped* backbone (never overwrites).
        if request.snapshot_every_n_epochs > 0 and (epoch + 1) % request.snapshot_every_n_epochs == 0:
            from datetime import datetime

            if snapshots_dir is None:
                snapshots_dir = output_root / "snapshots"
                snapshots_dir.mkdir(parents=True, exist_ok=True)
            # With the EMA on, the weights the held-out loss was measured on.
            snap_core = (ema.module if ema is not None else _unwrapped_model).backbone
            ts = datetime.now().strftime("%Y%m%d-%H%M%S")
            snap_path = snapshots_dir / _snapshot_name(epoch + 1, ts)
            torch.save(checkpoint_backbone_state(snap_core), str(snap_path))
            logger.info("Saved epoch snapshot %s", snap_path.name)

        # Optional early stopping on a test-loss plateau.
        if request.early_stop_patience > 0 and _should_early_stop(
            test_losses, request.early_stop_patience, request.early_stop_min_delta
        ):
            early_stopped = True
            logger.info(
                "Early stopping at epoch %d/%d (test loss plateaued, patience=%d).",
                epoch + 1,
                request.n_epochs,
                request.early_stop_patience,
            )
            break

    # ---- Write a drop-in model directory (<run>_epoch<NNN>.ckpt + config.yaml) ----
    output_root.mkdir(parents=True, exist_ok=True)
    # Name the checkpoint after the run and the epoch whose weights it actually holds, so a
    # file lifted out of its directory still says where it came from. A generic "model.ckpt"
    # loses both the arm and the epoch the moment it is copied, and this trainer restores the
    # BEST test-loss epoch -- rarely the last one -- so the epoch is not guessable from the log.
    # Discovery accepts any root-level *.ckpt (_find_checkpoint_file), so this stays drop-in.
    # plateau_epoch and best_backbone_state are set together, so a None plateau means there was
    # no held-out set to select on and these weights are simply the last epoch's.
    ckpt_epoch = epochs_completed if plateau_epoch is None else plateau_epoch
    ckpt_name = f"{output_root.name}_epoch{ckpt_epoch:03d}.ckpt"
    ckpt_path = output_root / ckpt_name
    # Unwrap DataParallel so the saved keys/inference use the bare backbone (no "module." prefix).
    core = model.module if isinstance(model, torch.nn.DataParallel) else model  # _LFForward wrapper
    # Restore the best (lowest test-loss) weights so the saved checkpoint AND the held-out eval
    # below reflect the pre-overfit checkpoint rather than the last (possibly overfit) epoch.
    if best_backbone_state is not None:
        core.backbone.load_state_dict(best_backbone_state)
        logger.info(
            "Restored best test-loss weights (epoch %s, test_loss=%.5f) for the final model.",
            plateau_epoch,
            best_test_loss,
        )
    elif ema is not None:  # no held-out set to select on: the last epoch's EMA weights
        core.backbone.load_state_dict(ema.module.backbone.state_dict())
    # Save the bare backbone weights (the Identity head is parameter-free); config.yaml emits the
    # Identity head so LabelFreePredictor reloads the exact model.
    # Drop the deep-supervision heads (training-only) so the saved weights match the emitted
    # inference config (deep_supervision=False) and LabelFreePredictor reloads them cleanly.
    torch.save(
        build_checkpoint_payload(
            checkpoint_backbone_state(core.backbone),
            backbone_cfg,
            roi=roi,
            overlap=request.overlap,
            sw_batch_size=request.sw_batch_size,
            mode=mode,
            temporal_context=temporal_context,
        ),
        str(ckpt_path),
    )
    emit_inference_config(
        backbone_cfg,
        output_root / "config.yaml",
        roi_size=roi,
        overlap=request.overlap,
        sw_batch_size=request.sw_batch_size,
        mode=mode,
        temporal_context=temporal_context,
    )

    loss_curve_path = _plot_loss_curve(train_losses, test_losses, output_root / "loss_curve.png")

    eval_metrics: dict[str, dict[str, float]] = {}
    if staging.test_pairs:
        from bfs2.training.labelfree_eval import evaluate_labelfree

        vol_metrics = evaluate_labelfree(
            core,
            staging.test_pairs,
            roi_size=roi,
            overlap=request.overlap,
            sw_batch_size=request.sw_batch_size,
            mode=mode,
            device=device,
            use_amp=use_amp,
            out_dir=output_root,  # writes z_profile.csv/png (surfaces z-attenuation)
        )
        if vol_metrics:
            eval_metrics["volume"] = vol_metrics

    # ---- Human + machine run report (stacks/crops/oversampling/plateau/early-stop) ----
    from bfs2.training.labelfree_report import LFRunReport, write_run_report

    crops_seen_total = crops_per_epoch * max(0, epochs_completed)
    total_runtime_s = time.monotonic() - _train_start
    report = LFRunReport(
        n_stacks=len(stack_stats),
        stacks=stack_stats,
        roi=(int(roi[0]), int(roi[1]), int(roi[2])),
        tile_overlap=float(request.tile_overlap),
        crops_per_epoch=int(crops_per_epoch),
        oversample_fraction_target=float(request.oversample_fraction),
        oversample_fraction_achieved=float(achieved_fraction),
        n_epochs_run=int(epochs_completed),
        early_stopped=bool(early_stopped),
        plateau_epoch=plateau_epoch,
        crops_seen_total=int(crops_seen_total),
        crops_seen_at_plateau=int(crops_per_epoch * (plateau_epoch or 0)),
        stacks_seen_per_epoch=len(stack_stats),
        train_losses=train_losses,
        test_losses=test_losses,
        n_rejected_cnr=getattr(staging, "n_rejected_cnr", 0),
        cnr_gate_csv=str(staging.crop_cnr_gate_csv) if getattr(staging, "crop_cnr_gate_csv", None) else None,
        total_runtime_s=float(total_runtime_s),
        per_epoch_s=[float(s) for s in per_epoch_s],
        checkpoint_name=ckpt_name,
        checkpoint_is_best=best_backbone_state is not None,
    )
    report_md_path, report_json_path = write_run_report(report, output_root)

    return LFTrainOutcome(
        model_path=output_root,
        train_losses=train_losses,
        test_losses=test_losses,
        loss_curve_path=loss_curve_path,
        eval_metrics=eval_metrics,
        report_md_path=report_md_path,
        report_json_path=report_json_path,
        snapshots_dir=snapshots_dir,
    )
