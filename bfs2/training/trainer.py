"""
Fine-tune a Cellpose model from BFS 3D masks.

Pipeline: collect 3D (image, mask) source pairs across projects, split them at the
volume level into train/test, slice each volume into 2D crops, then run
``cellpose.train.train_seg`` on the staged crops and evaluate the held-out test set
with ``cellpose.metrics.average_precision``. The trained model can be plugged back
into BFS segmentation via the custom-model path (``model_nuc``/``model_cyto``).
"""

from __future__ import annotations

import os
import random
import shutil
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from bfs2.training.class_filter import (
    discover_predictions_csv,
    extract_timepoint,
    load_label_class_map,
    parse_class_rules,
)
from bfs2.training.dataset import SourcePair, collect_pairs, load_pair_volumes
from bfs2.training.flows import labels_to_training_flows
from bfs2.training.sampling import (
    build_wanted_index,
    candidates_for_volume,
    materialize_volume_slices,
    parse_class_fraction_rules,
    select_slices,
    write_training_set_csv,
)
from bfs2.training.slicing import write_volume_test_slices
from bfs2.utils.logging_setup import get_logger

if TYPE_CHECKING:
    from bfs2.training.class_filter import ObjectClassLut

logger = get_logger(__name__)


def warmup_cublas_before_cupy(device: int | None, use_gpu: bool = True) -> None:  # pragma: no cover - GPU only
    """Initialize PyTorch's cuBLAS handles (plain + batched) before CuPy is imported.

    On Windows + Blackwell (sm_120) GPUs, importing CuPy (``cupy-cuda13x``) loads a
    cuBLAS runtime that conflicts with PyTorch's. Once CuPy is imported, PyTorch's
    *batched* ``cublasSgemm`` — the path Cellpose 4.2.x's torchvision data
    augmentation uses (``random_rotate_and_resize`` -> ``_gen_affine_grid`` ->
    ``Tensor.bmm``) — fails with ``CUBLAS_STATUS_NOT_INITIALIZED`` after the large
    cpsam model is loaded, even with tens of GB of free VRAM. Forcing PyTorch to
    create its cuBLAS handles for BOTH the plain (``matmul``) and batched (``bmm``)
    paths *before* any CuPy import makes PyTorch's runtime win the DLL race, after
    which CuPy can be imported harmlessly.

    This is harmless on Linux (where the conflict does not occur) and must be called
    **before the first CuPy import in the process**. For ``bfs train`` that is the very
    top of :func:`bfs2.cli.main` (the parity console transitively imports the
    preprocessing pipeline, which imports CuPy), so the CLI warms every visible GPU
    there. :func:`bfs2.api.run_training` also calls it as a secondary guard for API/UI
    callers. Best-effort and silent on failure so a genuinely unusable GPU still
    surfaces its real error later.
    """
    if not use_gpu:
        return
    try:
        import torch

        if not torch.cuda.is_available():
            return
        dev = 0 if device is None else int(device)
        with torch.cuda.device(dev):
            a = torch.empty((8, 8), device=f"cuda:{dev}", dtype=torch.float32)
            torch.matmul(a, a)  # plain cublasSgemm handle
            bg = torch.empty((1, 256 * 256, 3), device=f"cuda:{dev}", dtype=torch.float32)
            th = torch.empty((1, 3, 2), device=f"cuda:{dev}", dtype=torch.float32)
            bg.bmm(th)  # batched cublasSgemm handle (the torchvision-augmentation path)
            x = torch.empty((64, 256), device=f"cuda:{dev}", dtype=torch.float32)
            w = torch.empty((512, 256), device=f"cuda:{dev}", dtype=torch.float32)
            b = torch.empty((512,), device=f"cuda:{dev}", dtype=torch.float32)
            # cuBLASLt handle: a Linear with bias, the call segmentation fails on
            # (``cublasLtMatmulAlgoGetHeuristic``); plain matmul/bmm do not reach it.
            torch.nn.functional.linear(x, w, b)
            torch.cuda.synchronize(dev)
        logger.info("Initialized PyTorch cuBLAS (matmul+bmm+cuBLASLt) on cuda:%d before CuPy import.", dev)
    except Exception as e:
        logger.debug("PyTorch cuBLAS pre-warm skipped: %s", e)


def _resolve_num_workers(num_workers: int, n_items: int) -> int:
    """Resolve a bounded staging worker count (``0`` = auto = ``min(4, cpu)``).

    Capped at the number of volumes so we never spawn idle workers, and bounded low by
    default to limit how many large volumes are held in RAM at once on lattice data.
    """
    n_items = max(1, n_items)
    if num_workers and num_workers > 0:
        return min(num_workers, n_items)
    return min(min(4, os.cpu_count() or 1), n_items)


def _count_staged_images(staged_dir: Path, mask_filter: str = "_masks.tif") -> int:
    """Count staged image slices (``*.tif`` that are not the ``mask_filter`` masks)."""
    if not staged_dir.is_dir():
        return 0
    return sum(1 for p in staged_dir.glob("*.tif") if not p.name.endswith(mask_filter))


def _staging_map(fn: Callable[[Any], Any], items: list[Any], num_workers: int, desc: str) -> list[Any]:
    """Run ``fn`` over ``items`` (≤ ``num_workers`` at a time), returning results in order.

    Threads overlap TIFF I/O and GIL-releasing numpy/scipy work; results are reassembled
    by input index so the output is identical to a sequential run regardless of worker
    count. Progress is logged on each completion.
    """
    n = len(items)
    if n == 0:
        return []
    if num_workers <= 1:
        out: list[Any] = []
        for i, item in enumerate(items, start=1):
            logger.info("Staging (%s) volume %d/%d", desc, i, n)
            out.append(fn(item))
        return out
    indexed: dict[int, Any] = {}
    with ThreadPoolExecutor(max_workers=num_workers) as ex:
        fut_to_idx = {ex.submit(fn, item): i for i, item in enumerate(items)}
        done = 0
        for fut in as_completed(fut_to_idx):
            indexed[fut_to_idx[fut]] = fut.result()
            done += 1
            logger.info("Staging (%s) %d/%d volumes done", desc, done, n)
    return [indexed[i] for i in range(n)]


def cellpose_mask_filter(mask_filter: str) -> str:
    """Convert a BFS mask suffix to the form Cellpose's loader expects.

    BFS writes mask slices as ``<stem><mask_filter>`` where ``mask_filter`` carries
    the extension (e.g. ``"_masks.tif"``). Cellpose's ``io.load_train_test_data`` /
    ``train_seg`` instead append ``.tif`` to ``mask_filter`` themselves, so passing
    ``"_masks.tif"`` makes Cellpose look for ``<stem>_masks.tif.tif`` and fail with
    "labels not provided with correct --mask_filter". Strip a trailing ``.tif`` so the
    written ``<stem>_masks.tif`` files are found.
    """
    if mask_filter.endswith(".tif"):
        return mask_filter[: -len(".tif")]
    if mask_filter.endswith(".tiff"):
        return mask_filter[: -len(".tiff")]
    return mask_filter


#: Fallback for :func:`builtin_cellpose_model_names` when cellpose isn't importable
#: (CI ships no cellpose). Mirrors ``cellpose.models.MODEL_NAMES`` for the pinned
#: 4.2.1.1 release.
_BUILTIN_MODEL_NAMES_FALLBACK: tuple[str, ...] = ("cpsam_v2", "cpdino", "cpdino-vitb", "cpsam")


def builtin_cellpose_model_names() -> list[str]:
    """Return cellpose's built-in ``MODEL_NAMES``, with a pinned fallback.

    Imports lazily from ``cellpose.models`` so this stays importable in
    environments without cellpose (CI). Any import/attribute failure falls back
    to the names shipped with the pinned cellpose release.
    """
    try:
        from cellpose.models import MODEL_NAMES  # pragma: no cover - cellpose absent in CI

        return list(MODEL_NAMES)  # pragma: no cover - cellpose absent in CI
    except Exception:
        return list(_BUILTIN_MODEL_NAMES_FALLBACK)


def resolve_base_model(base_model: str, model_names: Iterable[str]) -> str:
    """Validate the fine-tune base model, returning it unchanged when valid.

    Cellpose silently falls back to its default ``cpsam`` when ``pretrained_model`` is
    an unrecognized name, so ``--base-model cpsam_v2`` can quietly train from ``cpsam``
    instead. Fail loudly: accept an existing weights-file path or a name present in
    cellpose's ``MODEL_NAMES``; otherwise raise listing the valid built-ins.
    """
    if os.path.exists(base_model):
        return base_model
    names = list(model_names)
    if base_model in names:
        return base_model
    from bfs2.io.remote_file_utils import url_for_display
    from bfs2.segmentation.model_urls import cached_model_path, is_model_url

    if is_model_url(base_model):
        raise ValueError(
            f"base_model {url_for_display(base_model)!r} is a URL, but fine-tuning starts from a Cellpose "
            f"built-in {sorted(names)} or a weights file on this computer. Only seg_model_nuc and "
            "seg_model_cyto download weights from a URL: segment once with it set there, then pass the "
            f"copy BFS2 caches at {cached_model_path(base_model)}."
        )
    raise ValueError(
        f"base_model {base_model!r} is not a Cellpose built-in and is not an existing "
        f"weights file, so Cellpose would silently fall back to its default model. "
        f"Use one of the built-ins {sorted(names)} or pass a path to a custom model."
    )


def _resolve_label_class_map(pair: SourcePair, request) -> dict[int, str] | None:
    """Build a label->class map for a source volume from BFS classification results.

    Uses ``request.classification_csv`` when set, otherwise discovers
    ``classification/predictions.csv`` by walking up from the mask. The timepoint is
    parsed from the mask filename. Returns ``None`` (and warns) when no predictions are
    found so class filtering is simply skipped for that volume.
    """
    csv_path = Path(request.classification_csv) if request.classification_csv else None
    if csv_path is None:
        csv_path = discover_predictions_csv(pair.mask_path)
    if csv_path is None or not csv_path.exists():
        logger.warning(
            "Class rules set but no classification predictions found for %s; skipping class filtering for this volume.",
            pair.mask_path,
        )
        return None

    timepoint = extract_timepoint(pair.mask_path.name)
    return load_label_class_map(csv_path, timepoint=timepoint, min_confidence=request.class_min_confidence)


@dataclass
class StagingInfo:
    """Result of preparing 2D training/test staging directories."""

    train_dir: Path
    test_dir: Path
    n_source_volumes: int
    n_train_volumes: int
    n_test_volumes: int
    n_train_slices: int
    n_test_slices: int
    mask_filter: str = "_masks.tif"
    training_set_csv: Path | None = None
    test_pairs: list[SourcePair] = field(default_factory=list)


@dataclass
class TrainOutcome:
    """Result of a fine-tuning run."""

    model_path: Path
    train_losses: list[float] = field(default_factory=list)
    test_losses: list[float] = field(default_factory=list)
    loss_curve_path: Path | None = None
    # Mode-keyed average precision: {"slice"|"volume": {iou_threshold: ap}}.
    eval_metrics: dict[str, dict[str, float]] = field(default_factory=dict)
    volumetric_eval_csv: Path | None = None
    volumetric_plots: list[Path] = field(default_factory=list)


def staging_name(pair: SourcePair) -> str:
    """Readable, collision-resistant staging/eval identifier for one source pair.

    Includes the pair's subfolder under its dataset dir, so scenes that share a filename
    stem (``data/sceneA/sample`` and ``data/sceneB/sample``) do not stage to the same
    slice filenames and silently overwrite each other.
    """
    if pair.dataset_dir is None:
        return pair.stem
    source = pair.image_paths[0] if pair.image_paths else pair.mask_path
    rel: tuple[str, ...] = ()
    if source is not None:
        try:
            rel = source.parent.relative_to(pair.dataset_dir).parts
        except ValueError:  # image lives outside dataset_dir (separate masks_dir tree)
            rel = ()
    return "_".join([pair.dataset_dir.name, *rel, pair.stem])


def _split_pairs(pairs: list[SourcePair], test_split: float, seed: int) -> tuple[list[SourcePair], list[SourcePair]]:
    """Split source pairs into (train, test) at the volume level."""
    if not pairs:
        return [], []
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(pairs))
    n_test = int(round(len(pairs) * test_split))
    # Keep at least one training volume; only hold out a test set if >1 volume.
    n_test = min(n_test, len(pairs) - 1) if len(pairs) > 1 else 0
    test_idx = set(order[:n_test].tolist())
    train = [p for i, p in enumerate(pairs) if i not in test_idx]
    test = [p for i, p in enumerate(pairs) if i in test_idx]
    return train, test


def prepare_staging(request, output_root: Path) -> StagingInfo:
    """Collect, split and slice source volumes into train/test staging dirs.

    This step is pure data preparation (no cellpose/GPU) so it can be tested
    independently of model training.
    """
    pairs = collect_pairs(
        dataset_dirs=list(request.dataset_dirs),
        compartment=request.compartment,
        mask_suffix=request.mask_suffix,
        image_suffix=request.image_suffix,
        nuclei_suffix=request.nuclei_suffix,
        cell_suffix=request.cell_suffix,
        recursive=request.recursive,
        channel=request.channel,
        masks_dir=getattr(request, "masks_dir", None),
    )
    if not pairs:
        raise ValueError(
            f"No (image, mask) pairs found in {[str(d) for d in request.dataset_dirs]}. "
            f"Check mask_suffix={request.mask_suffix!r} and image suffixes."
        )

    # A dataset dir listed more than once (as str and Path, or with a trailing slash)
    # yields the same source files twice: that is a duplicate entry, not a name collision.
    staged_names: dict[str, SourcePair] = {}
    seen_sources: set[tuple[Path, tuple[Path, ...]]] = set()
    unique_pairs: list[SourcePair] = []
    for pair in pairs:
        source_key = (pair.mask_path.resolve(), tuple(p.resolve() for p in pair.image_paths))
        if source_key in seen_sources:
            continue
        seen_sources.add(source_key)
        unique_pairs.append(pair)
        name = staging_name(pair)
        clash = staged_names.setdefault(name, pair)
        if clash is not pair:
            if clash.mask_path == pair.mask_path:
                raise ValueError(
                    f"Mask {pair.mask_path} stages as {name!r} twice: once with images "
                    f"{', '.join(str(p) for p in clash.image_paths)} and once with "
                    f"{', '.join(str(p) for p in pair.image_paths)}; their staged slices would overwrite "
                    "each other. If the same directory appears more than once in dataset_dirs, "
                    "remove the duplicate; otherwise pass dataset_dirs whose directory names "
                    "differ (the staged name is <dataset dir name>_<subfolders>_<stem>)."
                )
            raise ValueError(
                f"Source pairs {clash.mask_path} (images {', '.join(str(p) for p in clash.image_paths)}) "
                f"and {pair.mask_path} (images {', '.join(str(p) for p in pair.image_paths)}) both stage "
                f"as {name!r}; their staged slices would overwrite each other. The staged name is "
                "<dataset dir name>_<subfolders>_<stem> joined with '_', so rename one of the "
                "folders or files above, or pass dataset_dirs whose directory names differ."
            )
    if len(unique_pairs) < len(pairs):
        logger.info(
            "Dropped %d duplicate source pair(s): the same directory is listed more than once in %s.",
            len(pairs) - len(unique_pairs),
            [str(d) for d in request.dataset_dirs],
        )
    pairs = unique_pairs

    train_pairs, test_pairs = _split_pairs(pairs, request.test_split, request.seed)
    train_dir = output_root / "train"
    test_dir = output_root / "test"

    # Resume: reuse already-staged slices (skip the multi-minute load+slice) when asked
    # and the staged train dir already holds slices. The pair split is recomputed (cheap,
    # deterministic) so volumetric eval still has its source SourcePairs.
    staged_train = _count_staged_images(train_dir)
    staged_test = _count_staged_images(test_dir) if test_pairs else 0
    can_reuse = staged_train > 0 and (not test_pairs or staged_test > 0)
    if getattr(request, "reuse_staged", False) and can_reuse:
        n_train_slices = staged_train
        n_test_slices = staged_test
        logger.info(
            "Reusing %d existing staged train + %d test slice(s) in %s (skipping re-staging).",
            n_train_slices,
            n_test_slices,
            output_root,
        )
        existing_csv = output_root / "training_set.csv"
        return StagingInfo(
            train_dir=train_dir,
            test_dir=test_dir if test_pairs else train_dir,
            n_source_volumes=len(pairs),
            n_train_volumes=len(train_pairs),
            n_test_volumes=len(test_pairs),
            n_train_slices=n_train_slices,
            n_test_slices=n_test_slices,
            training_set_csv=existing_csv if existing_csv.exists() else None,
            test_pairs=test_pairs,
        )

    nw_train = _resolve_num_workers(request.num_workers, len(train_pairs))
    nw_test = _resolve_num_workers(request.num_workers, len(test_pairs))
    logger.info(
        "Staging %d train + %d test source volume(s) into 2D slices "
        "(CPU-bound; %d worker(s)). Loading and slicing each volume can take a few minutes...",
        len(train_pairs),
        len(test_pairs),
        max(nw_train, nw_test),
    )

    skip_rules = parse_class_rules(request.skip_class_rules)
    boost_rules = parse_class_rules(request.boost_class_rules)
    class_fraction_rules = parse_class_fraction_rules(request.class_fraction_rules)
    use_classes = bool(skip_rules or boost_rules or class_fraction_rules)

    def _prep(pair: SourcePair):
        image, mask = load_pair_volumes(pair, request.compartment)
        name = staging_name(pair)
        label_class_map = _resolve_label_class_map(pair, request) if use_classes else None
        return name, image, mask, label_class_map

    # Train set: global stratified sampling -> the training_set.csv record. Each source
    # volume is scanned independently across a bounded thread pool; results are gathered
    # in input order so selection stays deterministic.
    candidate_lists = _staging_map(
        lambda p: candidates_for_volume(
            _prep(p),
            planes=tuple(request.planes),
            anisotropy=request.anisotropy,
            min_objects_per_slice=request.min_objects_per_slice,
            max_objects_per_slice=request.max_objects_per_slice,
            skip_rules=skip_rules,
            boost_rules=boost_rules,
        ),
        train_pairs,
        nw_train,
        "scan",
    )
    candidates = [meta for sub in candidate_lists for meta in sub]

    selected = select_slices(
        candidates,
        total_slices=request.total_slices,
        frac_xy=request.frac_xy,
        frac_yz=request.frac_yz,
        frac_xz=request.frac_xz,
        class_fraction_rules=class_fraction_rules,
        seed=request.seed,
    )

    wanted = build_wanted_index(selected)
    if train_dir.exists():
        shutil.rmtree(train_dir)  # drop stale slices from a previous, differently-sampled run
    train_dir.mkdir(parents=True, exist_ok=True)
    n_train_slices = sum(
        _staging_map(
            lambda p: materialize_volume_slices(
                _prep(p),
                wanted,
                train_dir,
                anisotropy=request.anisotropy,
                crop_size=request.crop_size,
                seed=request.seed,
            ),
            train_pairs,
            nw_train,
            "write-train",
        )
    )
    training_set_csv = write_training_set_csv(selected, output_root / "training_set.csv", split="train")

    n_test_slices = 0
    if test_pairs:
        if test_dir.exists():
            shutil.rmtree(test_dir)  # drop stale test slices before a fresh stage
        test_dir.mkdir(parents=True, exist_ok=True)
        n_test_slices = sum(
            _staging_map(
                lambda p: write_volume_test_slices(
                    _prep(p),
                    test_dir,
                    planes=tuple(request.planes),
                    anisotropy=request.anisotropy,
                    crop_size=request.crop_size,
                    nimg_per_volume=request.nimg_per_volume,
                    min_objects_per_slice=request.min_objects_per_slice,
                    max_objects_per_slice=request.max_objects_per_slice,
                    skip_rules=skip_rules,
                    boost_rules=boost_rules,
                    seed=request.seed + 1,
                ),
                test_pairs,
                nw_test,
                "write-test",
            )
        )

    return StagingInfo(
        train_dir=train_dir,
        test_dir=test_dir if test_pairs else train_dir,
        n_source_volumes=len(pairs),
        n_train_volumes=len(train_pairs),
        n_test_volumes=len(test_pairs),
        n_train_slices=n_train_slices,
        n_test_slices=n_test_slices,
        training_set_csv=training_set_csv,
        test_pairs=test_pairs,
    )


def _plot_loss_curve(train_losses: list[float], test_losses: list[float], out_path: Path) -> Path | None:
    """Render a train/test loss curve PNG. Returns the path, or None on failure."""
    try:  # pragma: no cover - plotting is environment-dependent
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 4))
        # marker="o" so a single-epoch run (n_epochs=1) shows a visible point, not a
        # zero-length (invisible) line.
        ax.plot(range(1, len(train_losses) + 1), train_losses, marker="o", label="train")
        # Cellpose only computes test loss on eval epochs (0/5/10/...), leaving 0.0
        # elsewhere; plot ONLY those real points so the curve doesn't sawtooth to zero.
        test_pts = [(i + 1, v) for i, v in enumerate(test_losses or []) if v > 0]
        if test_pts:
            ax.plot([x for x, _ in test_pts], [y for _, y in test_pts], marker="o", label="test (eval epochs)")
        if len(train_losses) == 1:
            ax.set_xticks([1])
            ax.annotate(f"{train_losses[0]:.4f}", (1, train_losses[0]), textcoords="offset points", xytext=(6, 0))
        ax.set_xlabel("epoch")
        ax.set_ylabel("loss")
        ax.set_title("Cellpose fine-tuning loss")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_path, dpi=120)
        plt.close(fig)
        return out_path
    except Exception as e:  # pragma: no cover
        logger.warning("Could not render loss curve: %s", e)
        return None


def _eval_devices(request) -> list[int]:
    """Resolve the device list used to fan out evaluation inference."""
    if not getattr(request, "use_gpu", True):
        return []
    devices = [int(d) for d in (getattr(request, "eval_gpu_devices", None) or [])]
    return devices or [int(request.gpu_device)]


def _shard(seq: list, k: int) -> list[list]:
    """Split ``seq`` into ``k`` contiguous, roughly equal shards (drops empties)."""
    n = len(seq)
    bounds = [round(i * n / k) for i in range(k + 1)]
    return [seq[bounds[i] : bounds[i + 1]] for i in range(k) if bounds[i] < bounds[i + 1]]


def _run_eval_workers(
    base_spec: dict, shards: list[list], devices: list[int]
) -> list[dict]:  # pragma: no cover - GPU/subprocess
    """Run one ``eval_worker`` subprocess per device (true multi-GPU) and return their JSON results.

    Each worker sees only its physical GPU (via ``CUDA_VISIBLE_DEVICES``) addressed as
    cuda:0, so workers cannot contend for a device. The worker is CuPy-free and warms
    cuBLAS first, so this is safe on Windows + Blackwell.
    """
    import json
    import os
    import subprocess
    import sys
    import tempfile

    tmp = Path(tempfile.mkdtemp(prefix="bfs_eval_"))
    procs = []
    for i, (shard, phys_dev) in enumerate(zip(shards, devices, strict=False)):
        out_path = tmp / f"out_{i}.json"
        spec = {**base_spec, "device": 0, "pairs": shard, "out": str(out_path)}
        spec_path = tmp / f"spec_{i}.json"
        spec_path.write_text(json.dumps(spec))
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(int(phys_dev))}
        proc = subprocess.Popen([sys.executable, "-m", "bfs2.training.eval_worker", str(spec_path)], env=env)
        procs.append((proc, out_path, phys_dev))

    results = []
    for proc, out_path, phys_dev in procs:
        ret = proc.wait()
        if ret != 0 or not out_path.exists():
            raise RuntimeError(f"Eval worker on GPU {phys_dev} failed (exit {ret}).")
        results.append(json.loads(out_path.read_text()))
    return results


def _average_precision(
    model,
    model_path,
    test_data,
    test_labels,
    thresholds: tuple[float, ...],
    eval_batch_size: int,
    resample: bool,
    devices: list[int],
    slice_file_pairs: list | None = None,
) -> dict[str, float]:  # pragma: no cover - requires cellpose + GPU
    """Compute mean slice AP@IoU. Fans out across GPUs (subprocess per device) when
    >1 device is given and staged slice files are available; else runs in-process."""
    from cellpose import metrics

    if len(devices) > 1 and slice_file_pairs:
        base = {
            "mode": "slice",
            "model_path": str(model_path),
            "thresholds": list(thresholds),
            "eval_batch_size": eval_batch_size,
            "resample": resample,
        }
        shards = _shard(slice_file_pairs, len(devices))
        results = _run_eval_workers(base, shards, devices[: len(shards)])
        rows = [r for res in results for r in res.get("ap", [])]
        if not rows:
            return {}
        ap = np.asarray(rows)
    else:
        if not test_data:
            return {}
        preds = model.eval(test_data, channel_axis=None, batch_size=eval_batch_size, resample=resample)[0]
        ap = np.asarray(metrics.average_precision(test_labels, preds, threshold=list(thresholds))[0])
    means = ap.mean(axis=0) if ap.ndim == 2 else ap
    return {str(t): float(m) for t, m in zip(thresholds, np.atleast_1d(means), strict=False)}


def _staged_slice_pairs(test_dir: Path, mask_filter: str) -> list[tuple[str, str]]:
    """List staged (image, mask) slice file pairs in ``test_dir`` (cellpose mask suffix)."""
    cp_filter = cellpose_mask_filter(mask_filter)
    pairs = []
    for img in sorted(test_dir.glob("*.tif")):
        if img.name.endswith(cp_filter + ".tif"):
            continue
        mask = img.with_name(f"{img.stem}{cp_filter}.tif")
        if mask.exists():
            pairs.append((str(img), str(mask)))
    return pairs


def _discover_voxel_z_um(dataset_dirs) -> float:
    """Read ``voxel_z_um`` (um/slice) from the project's ``processing_parameters.csv``.

    Read-only metadata lookup used ONLY to label the accuracy-vs-depth axis in microns;
    it never overwrites the CSV and is NOT used to derive the do_3D eval anisotropy (the
    eval always uses the anisotropy passed to training — see :func:`_volumetric_eval`).
    Walks up from each dataset dir to ``configs/processing_parameters.csv`` and returns
    the first positive ``voxel_z_um`` (or alias); 0.0 if not found (best-effort).
    """
    import csv as _csv

    keys = {"voxel_z_um", "voxel_size_z_um", "voxel_size_z", "pixel_size_z"}
    checked: set = set()
    for d in dataset_dirs or []:
        base = Path(d)
        candidates = []
        for parent in (base, *base.parents):
            # Projects store this in either place: CAAX_FineTuning keeps it at the
            # root, the laser-power projects under configs/. Checking only one
            # silently yields 0.0, which downstream turns into a z axis in SLICES
            # still labelled um.
            candidates.append(parent / "configs" / "processing_parameters.csv")
            candidates.append(parent / "processing_parameters.csv")
        for cfg in candidates:
            if cfg in checked:
                continue
            checked.add(cfg)
            if not cfg.exists():
                continue
            try:
                with open(cfg, newline="") as fh:
                    for row in _csv.reader(fh):
                        if len(row) >= 2 and row[0].strip() in keys:
                            try:
                                val = float(row[1].strip())
                            except ValueError:
                                continue
                            if val > 0:
                                logger.info("Auto-detected voxel_z_um=%.4f um from %s (depth axis only).", val, cfg)
                                return val
            except Exception as e:  # pragma: no cover - best-effort metadata read
                logger.debug("Could not read %s: %s", cfg, e)
    return 0.0


def finetune(
    request, staging: StagingInfo, output_root: Path
) -> TrainOutcome:  # pragma: no cover - requires cellpose + GPU
    """Run cellpose fine-tuning on staged slices and evaluate the test set."""
    import contextlib

    import torch
    from cellpose import io, models, train
    from cellpose.models import MODEL_NAMES

    base_model = resolve_base_model(request.base_model, MODEL_NAMES)
    device = request.gpu_device if request.use_gpu else None

    # Bind the GPU with PyTorch ONLY (no CuPy). On Windows + Blackwell GPUs, importing
    # CuPy into the training process makes PyTorch's batched cublasSgemm (Cellpose
    # 4.2.x's torchvision augmentation bmm) fail with CUBLAS_STATUS_NOT_INITIALIZED
    # after the cpsam model loads. ``bfs2.utils.gpu_scheduler`` imports CuPy at module
    # load, so we deliberately do NOT use bind_gpu_device/make_torch_device here and
    # keep the whole fine-tuning process CuPy-free. (Harmless on Linux.)
    use_cuda = bool(request.use_gpu) and device is not None and torch.cuda.is_available()
    cp_device = torch.device(f"cuda:{int(device)}") if use_cuda else None
    dev_ctx = torch.cuda.device(int(device)) if use_cuda else contextlib.nullcontext()

    with dev_ctx:
        # Force cuBLAS handle creation (plain + batched) on the target device before the
        # first Cellpose matmul. Handles are created lazily, so a headless CLI run would
        # otherwise raise CUBLAS_STATUS_NOT_INITIALIZED at the first training matmul.
        warmup_cublas_before_cupy(device, use_gpu=use_cuda)
        model = models.CellposeModel(
            gpu=request.use_gpu,
            pretrained_model=base_model,
            device=cp_device,
        )

        cp_mask_filter = cellpose_mask_filter(staging.mask_filter)
        train_out = io.load_train_test_data(str(staging.train_dir), mask_filter=cp_mask_filter)
        train_data, train_labels = train_out[0], train_out[1]

        # Load the held-out split once: it feeds both the loss curve and AP evaluation.
        # Cap it to eval_max_slices up front so train_seg doesn't recompute flows for the
        # entire held-out set every run (the dominant per-run/per-model cost); the slice
        # AP below reuses this same capped, seeded subset.
        test_data: list = []
        test_labels: list = []
        if staging.n_test_slices > 0:
            test_out = io.load_train_test_data(str(staging.test_dir), mask_filter=cp_mask_filter)
            test_data, test_labels = test_out[0], test_out[1]
            max_slices = getattr(request, "eval_max_slices", 0)
            if max_slices and len(test_data) > max_slices:
                sub = sorted(random.Random(request.seed).sample(range(len(test_data)), max_slices))
                test_data = [test_data[i] for i in sub]
                test_labels = [test_labels[i] for i in sub]
                logger.info(
                    "Held-out test set capped to %d of %d slices for loss + slice AP.", max_slices, len(test_out[0])
                )

        models_dir = output_root / "models"
        models_dir.mkdir(parents=True, exist_ok=True)

        # Precompute the flow targets so train_seg skips its own, whose gradients leak across
        # touching nuclei (see bfs2/training/flows.py). The label lists stay masks for the AP eval.
        train_flows = labels_to_training_flows(train_labels, device=cp_device)
        test_flows = labels_to_training_flows(test_labels, device=cp_device) if test_labels else None

        # Reclaim GPU memory used by flow generation before the first training matmul.
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

        try:
            model_path, train_losses, test_losses = train.train_seg(
                model.net,
                train_data=train_data,
                train_labels=train_flows,
                test_data=test_data or None,
                test_labels=test_flows,
                channel_axis=None,
                batch_size=request.batch_size,
                n_epochs=request.n_epochs,
                learning_rate=request.learning_rate,
                weight_decay=request.weight_decay,
                nimg_per_epoch=max(2, len(train_data)),
                # Cellpose otherwise drops every slice with fewer than 5 masks, silently overriding
                # the staging filter: 66% of the slices of a sparse 3-D crop set never trained.
                min_train_masks=request.min_objects_per_slice,
                save_path=str(models_dir),
                model_name=request.model_name,
                save_every=max(1, int(getattr(request, "save_every", 0) or request.n_epochs)),
                # Without save_each, cellpose overwrites one file at every checkpoint,
                # so the periodic saves could never be used to pick an earlier epoch.
                save_each=int(getattr(request, "save_every", 0) or 0) > 0,
            )
        except RuntimeError as e:
            msg = str(e)
            if "CUBLAS_STATUS_NOT_INITIALIZED" in msg:
                raise RuntimeError(
                    "Cellpose GPU training failed (" + msg.splitlines()[0] + "). This is the "
                    "PyTorch/CuPy cuBLAS conflict seen on Windows + Blackwell GPUs: it should be "
                    "prevented by the cuBLAS pre-warm in run_training(). If you still hit it, make "
                    "sure PyTorch's cuBLAS is initialized before CuPy is imported in this process "
                    "(warmup_cublas_before_cupy must run first), or run the training on Linux/WSL "
                    "where the conflict does not occur. It is NOT out-of-memory."
                ) from e
            if "CUBLAS" in msg or "CUDA" in msg or "out of memory" in msg.lower():
                raise RuntimeError(
                    "Cellpose GPU training failed (" + msg.splitlines()[0] + "). Try: target a "
                    "specific GPU with --gpu-device N (or set CUDA_VISIBLE_DEVICES), confirm no "
                    "other process holds VRAM (nvidia-smi), shrink the eval set (--eval-mode slice "
                    "and/or --nimg-per-volume) if VRAM is tight, and verify torch sees CUDA: "
                    'python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())".'
                ) from e
            raise

        train_losses = [float(x) for x in np.atleast_1d(train_losses)]
        test_losses = [float(x) for x in np.atleast_1d(test_losses)] if test_losses is not None else []

        loss_curve_path = _plot_loss_curve(train_losses, test_losses, output_root / "loss_curve.png")

        thresholds = tuple(request.eval_iou_thresholds)
        eval_devices = _eval_devices(request)
        eval_metrics: dict[str, dict[str, float]] = {}
        eval_mode = getattr(request, "eval_mode", "slice")
        if eval_mode in ("slice", "both"):
            # Deterministically cap the slice-eval set (do NOT touch the lists fed to
            # train_seg) so AP stays tractable on huge held-out splits.
            max_slices = getattr(request, "eval_max_slices", 0)
            eval_data, eval_labels = test_data, test_labels
            if max_slices and len(test_data) > max_slices:
                idx = sorted(random.Random(request.seed).sample(range(len(test_data)), max_slices))
                eval_data = [test_data[i] for i in idx]
                eval_labels = [test_labels[i] for i in idx]
                logger.info("Slice eval subsampled to %d of %d held-out slices.", max_slices, len(test_data))
            # For multi-GPU, eval from staged files via per-device subprocesses (the
            # in-process list path is single-GPU, GIL-bound).
            slice_file_pairs = None
            if len(eval_devices) > 1:
                slice_file_pairs = _staged_slice_pairs(staging.test_dir, staging.mask_filter)
                if max_slices and len(slice_file_pairs) > max_slices:
                    fidx = sorted(random.Random(request.seed).sample(range(len(slice_file_pairs)), max_slices))
                    slice_file_pairs = [slice_file_pairs[i] for i in fidx]
                logger.info("Slice eval fanning out %d slice(s) across GPUs %s.", len(slice_file_pairs), eval_devices)
            slice_ap = _average_precision(
                model,
                model_path,
                eval_data,
                eval_labels,
                thresholds,
                request.eval_batch_size,
                request.eval_resample,
                eval_devices,
                slice_file_pairs,
            )
            if slice_ap:
                eval_metrics["slice"] = slice_ap

        volumetric_eval_csv: Path | None = None
        volumetric_plots: list[Path] = []
        if eval_mode in ("volume", "both") and staging.test_pairs:
            vol_ap, volumetric_eval_csv, volumetric_plots = _volumetric_eval(
                model, model_path, request, staging, output_root, eval_devices
            )
            if vol_ap:
                eval_metrics["volume"] = vol_ap

        return TrainOutcome(
            model_path=Path(model_path),
            train_losses=train_losses,
            test_losses=test_losses,
            loss_curve_path=loss_curve_path,
            eval_metrics=eval_metrics,
            volumetric_eval_csv=volumetric_eval_csv,
            volumetric_plots=volumetric_plots,
        )


def save_eval_volumes(
    stem: str,
    gt_mask: np.ndarray,
    pred_mask: np.ndarray,
    out_root: Path,
    *,
    mask_suffix: str = "_cp_masks.tif",
    per_object=None,
    save_iou: bool = False,
    save_cnr: bool = False,
) -> list[Path]:
    """Write the predicted 3D instance masks (and optional per-object IoU/CNR-encoded
    masks) for per-object evaluation in napari. Returns the written paths.

    The intensity image is NOT re-saved (only read for CNR) — BFS already has the source
    images, and the predicted masks use ``mask_suffix`` (e.g. ``_cp_masks.tif``) so BFS's
    napari viewer pairs them with the source ``<stem>.tif`` automatically. Layout:

    - ``<out_root>/eval_masks/<stem><mask_suffix>``  — predicted instance labels.
    - ``<out_root>/iou_masks/<stem>_iou.tif``        — each GT nucleus' voxels = its IoU.
    - ``<out_root>/cnr_masks/<stem>_cnr.tif``        — each GT nucleus' voxels = its CNR.

    The IoU/CNR-encoded volumes are float32 with NaN background, so the 4 fine-tuned
    models' per-object accuracy/contrast can be compared side by side in napari.
    """
    import tifffile

    from bfs2.training.volumetric_eval import encode_per_object_value

    written: list[Path] = []

    def _write(sub: str, fname: str, arr: np.ndarray) -> None:
        d = out_root / sub
        d.mkdir(parents=True, exist_ok=True)
        path = d / fname
        tifffile.imwrite(str(path), np.asarray(arr), photometric="minisblack", compression="zlib")
        written.append(path)

    _write("eval_masks", f"{stem}{mask_suffix}", np.asarray(pred_mask))
    if per_object is not None and not getattr(per_object, "empty", True):
        if save_iou:
            _write("iou_masks", f"{stem}_iou.tif", encode_per_object_value(gt_mask, per_object, "best_iou"))
        if save_cnr:
            _write("cnr_masks", f"{stem}_cnr.tif", encode_per_object_value(gt_mask, per_object, "cnr"))
    return written


def use_eval_workers(devices: list[int]) -> bool:
    """Whether volumetric eval should run in worker subprocesses.

    True whenever ANY GPU is requested -- one device as well as several. The
    in-process alternative runs inside an interpreter that has already imported
    CuPy (``bfs2.training`` pulls in the preprocessing chain), which poisons
    PyTorch's cuBLAS on Windows + Blackwell; the eval then falls off the GPU
    entirely. Measured on a 305x994x916 stack: 22 min at 0% GPU utilisation
    in-process, versus GPU-resident execution through a worker.
    ``eval_worker`` is CuPy-free and warms cuBLAS first, which is what makes it
    safe. Gating this on ``len(devices) > 1`` left every single-GPU workstation
    on the broken path.

    An empty list means CPU, which needs no worker.
    """
    return bool(devices)


def _drop_stale_intrinsic_cnr(output_root) -> None:
    """Delete intrinsic-CNR outputs when this run did not produce them.

    A skipped plot must not leave a PREVIOUS run's file looking current: a stale
    accuracy_vs_intrinsic_cnr.csv from before a settings change was read straight
    into a manuscript figure. Applies whenever the plot is skipped, including
    when there are no per-object rows at all.
    """
    for name in ("accuracy_vs_intrinsic_cnr.png", "accuracy_vs_intrinsic_cnr.csv"):
        stale = output_root / name
        if stale.exists():
            logger.warning("Removing stale %s (intrinsic CNR not computed this run).", name)
            try:
                stale.unlink()
            except OSError as exc:
                # Windows holds a lock while the PNG is open in a viewer. Failing
                # here would throw away a completed evaluation over a stale
                # figure, so surface it loudly and carry on.
                logger.warning("Could not remove stale %s (%s); it may be out of date.", stale, exc)


def reference_channel_suffix(request) -> str:
    """Filename suffix of the channel whose contrast the eval actually measures.

    Per-object CNR is computed on the channel being segmented -- for a ``cell``
    compartment the composite is ``stack([cyto, nuclei])`` so ``image[:, 0]`` is
    the CYTO/membrane channel, while for ``nuclei`` there is a single image.
    The intrinsic reference must be read from that SAME channel.

    Taking ``image_paths[0]`` instead measured nuclear contrast for a membrane
    model: collect_pairs orders the cell compartment's paths [nuclei, cell], so
    a CAAX evaluation plotted accuracy against H2B contrast. Keyed on the
    compartment so the same code is right for either fine-tuned model.
    """
    if getattr(request, "compartment", "nuclei") == "cell":
        return getattr(request, "cell_suffix", "_cell.tif")
    return getattr(request, "image_suffix", ".tif")


def _volumetric_eval(
    model, model_path, request, staging: StagingInfo, output_root: Path, devices: list[int]
) -> tuple[dict[str, float], Path | None, list[Path]]:  # pragma: no cover - requires cellpose + GPU
    """Run 3D inference on held-out whole volumes; record per-object depth/CNR accuracy.

    ``do_3D`` inference per stack is slow, so the held-out volumes are capped at
    ``request.eval_max_volumes`` (deterministic by seed) and, when more than one GPU is
    given, the volumes are processed round-robin across devices.
    """
    import pandas as pd
    from cellpose import metrics

    from bfs2.training.dataset import load_pair_volumes, load_reference_intensity
    from bfs2.training.volumetric_eval import (
        drop_small_objects,
        per_object_eval,
        plot_accuracy_vs,
        write_volumetric_object_eval_csv,
    )

    thresholds = list(request.eval_iou_thresholds)
    voxel_z_um = getattr(request, "voxel_z_um", 0.0) or _discover_voxel_z_um(request.dataset_dirs)
    reference_image_dir = getattr(request, "reference_image_dir", None)
    # Optional per-object class exclusion (e.g. drop apoptotic GT from accuracy/IoU/CNR).
    skip_classes = {c.lower() for c in getattr(request, "eval_skip_classes", []) or []}
    classification_csv = getattr(request, "classification_csv", "") if skip_classes else ""
    class_lut: ObjectClassLut | None = None
    if skip_classes:
        if classification_csv:
            from bfs2.training.class_filter import load_object_class_lut

            class_lut = load_object_class_lut(
                classification_csv, min_confidence=getattr(request, "class_min_confidence", 0.0)
            )
            logger.info(
                "Eval skip-class %s: %d object classes from %s.",
                sorted(skip_classes),
                len(class_lut),
                classification_csv,
            )
        else:
            logger.warning(
                "eval_skip_classes=%s set but classification_csv empty; no class filtering.", sorted(skip_classes)
            )
    save_eval_masks = getattr(request, "save_eval_masks", False)
    save_iou_masks = getattr(request, "save_iou_masks", False)
    save_cnr_masks = getattr(request, "save_cnr_masks", False)
    mask_suffix = getattr(request, "mask_suffix", "_cp_masks.tif")
    saved_volumes: list[Path] = []
    # do_3D uses the anisotropy PASSED to training (request.anisotropy), never the
    # metadata/CSV anisotropy: a high anisotropy makes Cellpose upsample synthetic z
    # planes, slowing 3D eval without improving segmentation quality.
    logger.info(
        "Volume eval do_3D anisotropy=%s (from --anisotropy; metadata anisotropy intentionally ignored).",
        request.anisotropy,
    )

    pairs = list(staging.test_pairs)
    max_vol = getattr(request, "eval_max_volumes", 0)
    if max_vol and len(pairs) > max_vol:
        idx = sorted(random.Random(request.seed).sample(range(len(pairs)), max_vol))
        pairs = [pairs[i] for i in idx]
        logger.info("Volume eval capped to %d of %d held-out volume(s).", max_vol, len(staging.test_pairs))

    ap_rows: list = []
    per_object_frames: list = []

    if use_eval_workers(devices):
        # True multi-GPU: one subprocess per device over a shard of volumes (do_3D is
        # GIL-bound, so threads can't parallelize it — see eval_worker).
        logger.info("Volume eval fanning out %d volume(s) across GPUs %s.", len(pairs), devices)
        base = {
            "mode": "volume",
            "model_path": str(model_path),
            "thresholds": thresholds,
            "eval_batch_size": request.eval_batch_size,
            "compartment": request.compartment,
            "anisotropy": request.anisotropy,
            "voxel_z_um": voxel_z_um,
            "min_pred_size": int(getattr(request, "eval_min_pred_size", 0) or 0),
            "save_eval_masks": save_eval_masks,
            "save_iou_masks": save_iou_masks,
            "save_cnr_masks": save_cnr_masks,
            "mask_suffix": mask_suffix,
            "out_root": str(output_root),
            # Reusing saved masks is only sound when the caller has established
            # that they came from THIS model on THESE images. Default off: the
            # directory no longer gets cleared on a fingerprint mismatch (that
            # destroyed hours of finished work three times), so presence on disk
            # is not evidence of provenance.
            "reuse_saved_masks": bool(getattr(request, "eval_reuse_saved_masks", False)),
            "reference_image_dir": str(reference_image_dir) if reference_image_dir else "",
            "reference_suffix": reference_channel_suffix(request),
            "classification_csv": classification_csv,
            "eval_skip_classes": sorted(skip_classes),
            "class_min_confidence": getattr(request, "class_min_confidence", 0.0),
        }

        def _vp(pair):
            return {
                "stem": pair.stem,
                "mask_path": str(pair.mask_path) if pair.mask_path else "",
                "image_paths": [str(p) for p in pair.image_paths],
                "dataset_dir": str(pair.dataset_dir) if pair.dataset_dir else "",
                "name": staging_name(pair),
            }

        shards = _shard([_vp(p) for p in pairs], len(devices))
        for res in _run_eval_workers(base, shards, devices[: len(shards)]):
            ap_rows.extend(res.get("ap_rows", []))
            per_object_frames.append(pd.DataFrame(res.get("records", [])))
            saved_volumes.extend(Path(p) for p in res.get("saved", []))
    else:
        import contextlib as _ctx

        import torch as _torch

        dev = devices[0] if devices else None
        use_dev = dev is not None and _torch.cuda.is_available()
        if model is None:
            # Callers that only have a checkpoint path (scripts/eval_models.py) pass
            # model=None and rely on model_path. The multi-GPU branch above already
            # does this -- its workers load per device -- so without the same
            # fallback here, a single-GPU eval died on `None.eval(...)`.
            from cellpose import models as _models

            from bfs2.segmentation.orchestrator import _assert_loaded_model_matches

            model = _models.CellposeModel(
                gpu=bool(use_dev),
                pretrained_model=str(model_path),
                device=_torch.device(f"cuda:{int(dev)}") if use_dev else None,
            )
            # Cellpose silently substitutes its default for a name it does not
            # recognise, which would evaluate the wrong weights under the right label.
            _assert_loaded_model_matches("eval", str(model_path), model)
        for pair in pairs:
            image, mask = load_pair_volumes(pair, request.compartment)
            channel_axis = 1 if image.ndim == 4 else None
            with _torch.cuda.device(int(dev)) if use_dev else _ctx.nullcontext():
                pred = model.eval(
                    image,
                    do_3D=True,
                    z_axis=0,
                    channel_axis=channel_axis,
                    anisotropy=request.anisotropy,
                    batch_size=request.eval_batch_size,
                )[0]
                pred = np.asarray(pred)
                if _torch.cuda.is_available():
                    _torch.cuda.empty_cache()
            intensity = image[:, 0] if image.ndim == 4 else image
            reference_intensity = (
                load_reference_intensity(
                    reference_image_dir, f"{pair.stem}{reference_channel_suffix(request)}", stem=pair.stem
                )
                if reference_image_dir and pair.image_paths
                else None
            )
            pred = np.asarray(pred)
            # Filter what is SCORED, never what is SAVED. Baking the size filter
            # into the cached masks makes them unusable for a re-score at a
            # different threshold -- the filter would be applied twice, to an
            # already-filtered prediction. The worker path does the same.
            scored = drop_small_objects(pred, int(getattr(request, "eval_min_pred_size", 0) or 0))
            name = staging_name(pair)
            row = np.asarray(metrics.average_precision([mask], [scored], threshold=thresholds)[0])
            ap_rows.append(np.atleast_2d(row)[0])
            frame = per_object_eval(
                mask,
                scored,
                intensity,
                reference_intensity=reference_intensity,
                class_lut=class_lut or None,
                skip_classes=skip_classes or None,
                iou_threshold=thresholds[0],
                volume=name,
                voxel_z_um=voxel_z_um,
            )
            per_object_frames.append(frame)
            if save_eval_masks:
                saved_volumes.extend(
                    save_eval_volumes(
                        pair.stem,
                        mask,
                        pred,
                        output_root,
                        mask_suffix=mask_suffix,
                        per_object=frame,
                        save_iou=save_iou_masks,
                        save_cnr=save_cnr_masks,
                    )
                )

    ap = np.asarray(ap_rows)
    means = ap.mean(axis=0) if ap.ndim == 2 else ap
    vol_ap = {str(t): float(m) for t, m in zip(thresholds, np.atleast_1d(means), strict=False)} if len(ap_rows) else {}

    frames = [f for f in per_object_frames if f is not None and not f.empty]
    obj_df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    csv_path = None
    plots: list[Path] = []
    if not obj_df.empty:
        csv_path = write_volumetric_object_eval_csv(obj_df, output_root / "volumetric_object_eval.csv")
        # Depth axis in microns when a z step is given (comparable across z sampling),
        # else in slices.
        if voxel_z_um and voxel_z_um > 0 and obj_df["z_centroid_um"].notna().any():
            z_col, z_label = "z_centroid_um", "z-centroid (um)"
        else:
            z_col, z_label = "z_centroid", "z-centroid (slice)"
        min_bin_n = getattr(request, "eval_min_bin_n", 0)
        cnr_bin_width = float(getattr(request, "eval_cnr_bin_width", 0.0) or 0.0)
        z_plot = plot_accuracy_vs(
            obj_df, z_col, output_root / "accuracy_vs_zcentroid.png", xlabel=z_label, min_n=min_bin_n
        )
        # CNR accuracy drops off a cliff around CNR 1-3, so start the axis at 0.1.
        cnr_plot = plot_accuracy_vs(
            obj_df, "cnr", output_root / "accuracy_vs_cnr.png", xlabel="CNR", x_min=0.1, min_n=min_bin_n
        )
        made = [z_plot, cnr_plot]
        # Intrinsic-CNR accuracy (CNR on the common reference image) — only when a reference
        # was given AND it actually differs from the evaluated image, so it is comparable
        # across conditions (raw vs preprocessed).
        if reference_image_dir and "intrinsic_cnr" in obj_df and not obj_df["intrinsic_cnr"].equals(obj_df["cnr"]):
            made.append(
                plot_accuracy_vs(
                    obj_df,
                    "intrinsic_cnr",
                    output_root / "accuracy_vs_intrinsic_cnr.png",
                    xlabel="intrinsic CNR (reference image)",
                    x_min=0.1,
                    min_n=min_bin_n,
                    bin_width=cnr_bin_width,
                )
            )
        else:
            _drop_stale_intrinsic_cnr(output_root)
        plots = [p for p in made if p]
        # Include the per-plot datapoint CSVs (written next to each PNG) as artifacts.
        plots += [p.with_suffix(".csv") for p in made if p and p.with_suffix(".csv").exists()]
    else:
        # No per-object rows at all is precisely a run that did not produce an
        # intrinsic-CNR plot, so a previous run's file must not be left looking
        # current -- it gets read straight into a manuscript figure.
        _drop_stale_intrinsic_cnr(output_root)

    if saved_volumes:
        logger.info(
            "Saved %d eval mask TIFF(s) for napari under %s (eval_masks/iou_masks/cnr_masks).",
            len(saved_volumes),
            output_root,
        )
        plots += saved_volumes

    return vol_ap, csv_path, plots
