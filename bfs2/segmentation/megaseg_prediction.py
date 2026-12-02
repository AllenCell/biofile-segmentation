"""
MegaSeg semantic structure segmentation for BFS2.
====================================================

Loads a CytoDL-trained MONAI ``DynUNet`` checkpoint and runs whole-volume
sliding-window inference to produce a **semantic structure segmentation mask**
(single foreground class). The model architecture and checkpoint format are
nearly identical to the label-free models, so this module deliberately reuses
the label-free inference helpers (``_CombinedModel``,
``_sliding_window_inference``, ``_gaussian_importance_map``) rather than
re-implementing them.

Key differences from label-free prediction
------------------------------------------
* **No external config required.** The MegaSeg checkpoint embeds its full
  ``hyper_parameters`` (``backbone`` Hydra config + ``inference_args``), so the
  backbone and inference window are reconstructed directly from the ``.ckpt``.
  Label-free needs a ``config.yaml`` because its training runs did not always
  embed a usable backbone config; MegaSeg does.
* **Post-processing is segmentation, not regression.** The model emits a single
  logit channel; we apply a sigmoid and threshold it into a binary structure
  mask (matching CytoDL's ``ActThreshLabel(activation=Sigmoid)`` post-process).
  ``cyto_dl`` is not a runtime dependency, so the sigmoid+threshold is applied
  here rather than by the (training-only) task head.

Checkpoint layout (from the MegaSeg training run)::

    hyper_parameters:
      backbone: {_target_: monai.networks.nets.DynUNet, in_channels: 1,
                 out_channels: 1, ...}
      task_heads: {seg: {_target_: cyto_dl.nn.BaseHead, ...}}
      x_key: raw
      inference_args: {roi_size: [32, 128, 128], sw_batch_size: 1}
    state_dict:
      backbone.*            # 148 tensors — the DynUNet weights
      (task_heads have no weights: BaseHead == nn.Identity at inference)
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

# Reuse the label-free inference building blocks verbatim — same DynUNet
# backbone, same sliding-window stitching, same Gaussian blending.
from bfs2.preprocessing.label_free_prediction import (
    _CombinedModel,
    _gaussian_importance_map,  # noqa: F401  (kept importable for parity/tests)
    _nullcontext,
    _sliding_window_inference,
)

# Pure / torch-free helpers (shared so torch-free callers can import them).
from bfs2.segmentation.structure_segmentation import _resolve_torch_device, drop_objects, structure_mask_filename
from bfs2.utils.tiff_writer import imwrite as tiff_imwrite

logger = logging.getLogger(__name__)

# Default decision threshold applied to the sigmoid probability. 0.5 matches the
# standard binary-segmentation cutoff used by CytoDL's ActThreshLabel default.
DEFAULT_MEGASEG_THRESHOLD = 0.5


@dataclass
class MegasegSettings:
    """Top-level MegaSeg settings exposed in the BFS UI / params."""

    enabled: bool = False
    model_path: Path = Path("models/megaseg")
    device: str = "cuda:0"
    use_amp: bool = True
    # Probability threshold for the binary structure mask (sigmoid > threshold).
    threshold: float = DEFAULT_MEGASEG_THRESHOLD
    # Sliding-window overlap ratio (0.0-0.5 typical).
    overlap: float = 0.25
    # Number of tiles batched together per forward pass.
    sw_batch_size: int = 1
    # Optional override of the ROI/patch size [Z, Y, X] (None -> checkpoint value).
    roi_size_override: list[int] | None = None


def _resolve_checkpoint(model_path: str | Path) -> Path:
    """Resolve a MegaSeg checkpoint path.

    ``model_path`` may be a direct ``.ckpt`` file or a directory. For a
    directory we prefer (in order): ``model.ckpt``, ``last.ckpt``, the
    newest ``epoch_*.ckpt``, then any ``*.ckpt`` (recursively).
    """
    p = Path(model_path)
    if p.is_file():
        return p
    if not p.exists():
        raise FileNotFoundError(
            f"MegaSeg model path not found: {p}. Point megaseg_model_path at the "
            f"checkpoint directory (containing last.ckpt) or a .ckpt file."
        )
    for name in ("model.ckpt", "last.ckpt"):
        if (p / name).exists():
            return p / name
    epoch_ckpts = sorted(p.glob("epoch_*.ckpt"))
    if epoch_ckpts:
        return epoch_ckpts[-1]
    any_ckpts = sorted(p.rglob("*.ckpt"))
    if any_ckpts:
        return any_ckpts[-1]
    raise FileNotFoundError(f"No .ckpt file found under MegaSeg model path: {p}")


class MegasegPredictor:
    """Loads a CytoDL MegaSeg checkpoint and runs structure segmentation."""

    def __init__(
        self,
        model_path: str | Path,
        device: torch.device | str = "cuda:0",
        *,
        threshold: float = DEFAULT_MEGASEG_THRESHOLD,
        roi_size_override: list[int] | None = None,
        overlap: float = 0.25,
        sw_batch_size: int = 1,
        use_amp: bool = True,
    ) -> None:
        self.device = torch.device(device)
        self.use_amp = use_amp
        self.threshold = float(threshold)
        self.model: _CombinedModel | None = None
        self.head_names: list[str] = []
        self.inference_args: dict[str, Any] = {}

        ckpt_path = _resolve_checkpoint(model_path)
        logger.info(f"Loading MegaSeg checkpoint: {ckpt_path}")
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)

        hparams = ckpt.get("hyper_parameters", {})
        if not hparams or "backbone" not in hparams:
            raise ValueError(
                f"MegaSeg checkpoint {ckpt_path} has no embedded 'hyper_parameters.backbone' "
                f"config; cannot reconstruct the model. Re-export the checkpoint from CytoDL."
            )

        from hydra.utils import instantiate
        from omegaconf import OmegaConf

        # Backbone is a Hydra config dict embedded in the checkpoint hparams.
        backbone_cfg = hparams["backbone"]
        if not OmegaConf.is_config(backbone_cfg):
            backbone_cfg = OmegaConf.create(backbone_cfg)
        backbone = instantiate(backbone_cfg)

        # Task heads: BaseHead is a pass-through (nn.Identity) at inference and
        # carries no checkpoint weights, so we map every head name to Identity.
        # The sigmoid + threshold post-process lives in ``predict`` instead.
        raw_heads = hparams.get("task_heads", {}) or {}
        head_names = list(raw_heads.keys()) if hasattr(raw_heads, "keys") else ["seg"]
        if not head_names:
            head_names = ["seg"]
        task_heads = {name: nn.Identity() for name in head_names}

        self.model = _CombinedModel(backbone, nn.ModuleDict(task_heads))
        self.head_names = head_names

        # ---- Load DynUNet backbone weights ----
        state_dict = ckpt["state_dict"]
        cleaned: dict[str, torch.Tensor] = {}
        for k, v in state_dict.items():
            if k.startswith("backbone.") or k.startswith("task_heads."):
                cleaned[k] = v
            elif k.startswith("model.backbone.") or k.startswith("model.task_heads."):
                cleaned[k.replace("model.", "", 1)] = v
        missing, unexpected = self.model.load_state_dict(cleaned, strict=False)
        # Identity heads legitimately have no params; only warn about backbone gaps.
        backbone_missing = [m for m in missing if m.startswith("backbone.")]
        if backbone_missing:
            logger.warning(f"MegaSeg: missing backbone keys in checkpoint: {backbone_missing[:10]}...")
        if unexpected:
            logger.warning(f"MegaSeg: unexpected keys in checkpoint: {unexpected[:10]}...")

        # ---- Inference window ----
        inf_args = dict(hparams.get("inference_args", {}) or {})
        if OmegaConf.is_config(inf_args):
            inf_args = OmegaConf.to_container(inf_args, resolve=True)  # type: ignore[assignment]
        if roi_size_override is not None:
            inf_args["roi_size"] = list(roi_size_override)
        inf_args.setdefault("roi_size", [32, 128, 128])
        inf_args["roi_size"] = [int(x) for x in inf_args["roi_size"]]
        inf_args["sw_batch_size"] = max(1, int(sw_batch_size))
        inf_args["overlap"] = float(overlap)
        inf_args.setdefault("mode", "gaussian")
        inf_args.setdefault("progress", False)
        self.inference_args = inf_args

        self.model.eval().to(self.device)
        logger.info(
            "MegaSeg model loaded: backbone=%s, heads=%s, roi_size=%s, sw_batch_size=%s, "
            "overlap=%s, threshold=%s, device=%s",
            type(backbone).__name__,
            self.head_names,
            inf_args.get("roi_size"),
            inf_args.get("sw_batch_size"),
            inf_args.get("overlap"),
            self.threshold,
            self.device,
        )

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def _forward_for_sliding_window(self, x: torch.Tensor, run_heads: list[str]):
        assert self.model is not None
        return self.model(x, run_heads)

    def _predict_logits(self, volume_zyx: np.ndarray) -> np.ndarray:
        """Run the network and return raw single-channel logits as (Z, Y, X) float32."""
        # Z-score normalize (matches CytoDL NormalizeIntensityd channel_wise=True),
        # the same input normalization used by the label-free DynUNet models.
        x = volume_zyx.astype(np.float32)
        mean = float(x.mean())
        std = float(x.std())
        if std < 1e-8:
            logger.warning("MegaSeg input has near-zero std; skipping normalization")
            std = 1.0
        x = (x - mean) / std

        # Pad spatial dims up to at least the ROI size. When an input dim is
        # smaller than the sliding-window ROI, the (truncated) patch would not be
        # divisible by the DynUNet downsampling factor and the skip-connection
        # concat fails. Padding guarantees every patch is a full, valid ROI.
        orig_shape = x.shape
        roi = list(self.inference_args.get("roi_size", [32, 128, 128]))
        while len(roi) < x.ndim:
            roi.append(roi[-1])
        pad_width = [(0, max(0, roi[i] - x.shape[i])) for i in range(x.ndim)]
        if any(p[1] > 0 for p in pad_width):
            # "edge" replicate padding is safe for any dim size >= 1.
            x = np.pad(x, pad_width, mode="edge")

        tensor = torch.from_numpy(x).unsqueeze(0).unsqueeze(0).to(self.device)  # (1,1,Z,Y,X)

        autocast_ctx = (
            torch.amp.autocast(device_type="cuda", dtype=torch.float16)
            if self.use_amp and self.device.type == "cuda"
            else _nullcontext()
        )
        with autocast_ctx:
            pred = _sliding_window_inference(
                inputs=tensor,
                predictor=self._forward_for_sliding_window,
                run_heads=self.head_names,
                **self.inference_args,
            )
        result = pred[0, 0].cpu().float().numpy()
        # Crop back to the original (unpadded) spatial extent.
        return result[tuple(slice(0, s) for s in orig_shape)]

    @torch.no_grad()
    def predict_prob(self, volume_zyx: np.ndarray) -> np.ndarray:
        """Return the sigmoid structure probability volume, (Z, Y, X) float32 in [0, 1]."""
        logits = self._predict_logits(volume_zyx)
        # exp overflows to inf for confident background (logit << 0); 1 / (1 + inf) = 0 is correct.
        with np.errstate(over="ignore"):
            return 1.0 / (1.0 + np.exp(-logits, dtype=np.float32))

    @torch.no_grad()
    def predict(
        self,
        volume_zyx: np.ndarray,
        *,
        threshold: float | None = None,
        return_prob: bool = False,
    ) -> np.ndarray:
        """Run structure segmentation on a single-channel intensity volume.

        Parameters
        ----------
        volume_zyx : np.ndarray
            Input intensity z-stack, shape (Z, Y, X). Normalization is handled
            internally.
        threshold : float, optional
            Probability cutoff for the binary mask. Defaults to the predictor's
            configured ``threshold``.
        return_prob : bool
            If True, return the float32 sigmoid probability instead of the mask.

        Returns
        -------
        np.ndarray
            (Z, Y, X). ``uint8`` binary structure mask (0/1) by default, or
            float32 probability in [0, 1] when ``return_prob=True``.
        """
        prob = self.predict_prob(volume_zyx)
        if return_prob:
            return prob
        thr = self.threshold if threshold is None else float(threshold)
        return (prob > thr).astype(np.uint8)

    def close(self) -> None:
        """Release CUDA-backed model state deterministically."""
        self.model = None
        self.head_names = []
        self.inference_args = {}
        try:
            if self.device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.set_device(self.device)
                torch.cuda.synchronize(self.device)
        except Exception:
            pass

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Device + BFS pipeline integration
# ---------------------------------------------------------------------------


def _truthy(value: object) -> bool:
    return str(value).strip().lower() in ("true", "1", "yes", "on")


def run_megaseg_segmentation(
    intensity_tiff_path: Path,
    output_dir: Path,
    model_path: str | Path,
    *,
    device: str = "auto",
    threshold: float = DEFAULT_MEGASEG_THRESHOLD,
    overlap: float = 0.25,
    sw_batch_size: int = 1,
    roi_size_override: list[int] | None = None,
    use_amp: bool | None = None,
    predictor: Any = None,
    min_volume_voxels: int = 0,
    inside: np.ndarray | None = None,
    kind: str = "megaseg",
) -> dict[str, Path]:
    """Run MegaSeg (or, with ``kind="subcellseg"`` and a SubCellSeg ``predictor``, SubCellSeg) on one TIFF.

    Produces a binary structure mask saved into ``output_dir`` as
    ``<input_stem>_<kind>_masks.tif`` (zstd) — the input stem already carries the
    real FL channel and timepoint. Connected objects (3-D face connectivity, as the
    features step labels them) smaller than ``min_volume_voxels``, or touching no
    voxel of ``inside`` (the debris filter's compartment foreground), are removed first.
    ``predictor`` is anything with ``predict(volume_zyx, threshold=)`` and ``close()``;
    without one a :class:`MegasegPredictor` is loaded from ``model_path``.

    Returns
    -------
    dict[str, Path]
        Keys ``"structure"`` and ``"selected"`` -> the saved mask path.
    """
    import tifffile

    from bfs2.utils.path_utils import win_safe_path

    intensity_tiff_path = Path(intensity_tiff_path)
    if not intensity_tiff_path.exists():
        raise FileNotFoundError(f"{kind} input TIFF not found: {intensity_tiff_path}")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    torch_device = _resolve_torch_device(device)
    amp = (torch_device != "cpu") if use_amp is None else bool(use_amp)

    owns_predictor = predictor is None
    if predictor is None:
        predictor = MegasegPredictor(
            model_path,
            device=torch_device,
            threshold=threshold,
            roi_size_override=roi_size_override,
            overlap=overlap,
            sw_batch_size=sw_batch_size,
            use_amp=amp,
        )

    try:
        volume = tifffile.imread(str(intensity_tiff_path))
        volume = np.asarray(volume)
        # Squeeze singleton leading axes (e.g. (1, Z, Y, X)).
        while volume.ndim > 3 and volume.shape[0] == 1:
            volume = volume[0]

        if volume.ndim == 4:
            # (T, Z, Y, X) — segment each timepoint and stack.
            masks = [predictor.predict(volume[t], threshold=threshold) for t in range(volume.shape[0])]
            mask = np.stack(masks, axis=0)
            axes = "TZYX"
        elif volume.ndim == 3:
            mask = predictor.predict(volume, threshold=threshold)
            axes = "ZYX"
        elif volume.ndim == 2:
            mask = predictor.predict(volume[np.newaxis, ...], threshold=threshold)[0]
            axes = "YX"
        else:
            raise ValueError(
                f"{kind} input {intensity_tiff_path} has unsupported shape {volume.shape}; expected 2D/3D/4D"
            )

        # A compartment mask that does not fit loses only the debris filter, never the volume floor.
        if inside is not None and (mask.ndim != 3 or inside.shape != mask.shape):
            logger.warning(
                "%s debris filter skipped for %s: mask %s vs compartment %s",
                kind,
                intensity_tiff_path.name,
                mask.shape,
                inside.shape,
            )
            inside = None
        if mask.ndim == 2 and (min_volume_voxels > 1 or inside is not None):
            logger.info(
                "%s volume floor and debris filter not applied to the 2-D image %s", kind, intensity_tiff_path.name
            )
        if min_volume_voxels > 1 or inside is not None:
            if mask.ndim == 3:
                mask = drop_objects(mask, min_volume_voxels, inside)
            elif mask.ndim == 4:
                mask = np.stack([drop_objects(m, min_volume_voxels) for m in mask])
        mask_path = output_dir / structure_mask_filename(intensity_tiff_path.stem, kind)
        tiff_imwrite(win_safe_path(mask_path), mask.astype(np.uint8), metadata={"axes": axes})
        logger.info(
            "%s structure mask saved: %s | shape=%s, foreground_voxels=%s",
            kind,
            mask_path,
            mask.shape,
            int((mask > 0).sum()),
        )
    finally:
        if owns_predictor:
            predictor.close()

    return {"structure": mask_path, "selected": mask_path}


# ---------------------------------------------------------------------------
# Multi-GPU predictor pool (mirrors label-free; gives round-robin scheduling)
# ---------------------------------------------------------------------------


class PredictorPool(dict):
    """``{device_key: queue.Queue[predictor]}`` that also records how many predictors each device loaded.

    ``capacity`` is fixed when the pool is built. A queue's ``qsize()`` is not a
    substitute: it drops while predictors are borrowed.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.capacity: dict[int, int] = {}


def preload_predictor_pool(
    build: Callable[[str], Any],
    devices: list[int] | None,
    slots_per_device: int = 1,
    *,
    label: str = "MegaSeg",
) -> PredictorPool:
    """Build ``slots_per_device`` predictors per device with ``build(device_str)``.

    Returns ``{device_key: queue.Queue[predictor]}`` where ``device_key`` is the CUDA
    device id, or ``-1`` for CPU, with ``.capacity`` giving each device's number of
    loaded predictors (fewer than ``slots_per_device`` when some builds failed). A
    device on which every build failed is left out, and an error is raised only when
    no device loaded. Shared by the MegaSeg and SubCellSeg engines; mirrors
    :func:`bfs2.preprocessing.label_free_prediction.preload_lf_models`.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from queue import Queue

    device_list: list[int | None] = list(devices) if devices else [None]
    pool = PredictorPool()
    for dev in device_list:
        key = -1 if dev is None else int(dev)
        pool[key] = Queue()

    def _build(dev: int | None) -> tuple[int, Any]:
        dev_str = "cpu" if dev is None else f"cuda:{dev}"
        logger.info("Pre-loading %s model on %s", label, dev_str)
        return (-1 if dev is None else int(dev)), build(dev_str)

    tasks = [dev for dev in device_list for _ in range(max(1, slots_per_device))]
    if len(tasks) == 1:
        key, predictor = _build(tasks[0])
        pool[key].put(predictor)
        pool.capacity = {key: 1}
        return pool

    with ThreadPoolExecutor(max_workers=max(1, len(device_list))) as ex:
        futures = [ex.submit(_build, dev) for dev in tasks]
        for fut in as_completed(futures):
            try:
                key, predictor = fut.result()
                pool[key].put(predictor)
            except Exception as e:
                logger.error("Failed to pre-load %s model: %s", label, e)

    total = sum(q.qsize() for q in pool.values())
    if total == 0:
        raise RuntimeError(f"{label} model pool is empty — every build failed. Check the model path.")
    # Drop a device whose every build failed: an empty queue would make work sent there wait
    # out borrow_megaseg_model's timeout. Callers schedule only the devices left in the pool.
    for key in [k for k, q in pool.items() if q.qsize() == 0]:
        logger.warning(
            "%s: no model loaded on %s; it is left out of the pool", label, "cpu" if key < 0 else f"cuda:{key}"
        )
        del pool[key]
    # Nothing is borrowed yet, so each queue's size is what the device loaded.
    pool.capacity = {key: q.qsize() for key, q in pool.items()}
    for key, n in pool.capacity.items():
        if n < max(1, slots_per_device):
            logger.warning(
                "%s: %s of %s model(s) loaded on %s; it runs %s at a time",
                label,
                n,
                max(1, slots_per_device),
                "cpu" if key < 0 else f"cuda:{key}",
                n,
            )
    logger.info("%s model pool ready (%s predictor(s) across %s device-slot(s))", label, total, len(tasks))
    return pool


def preload_megaseg_models(
    model_path: str | Path,
    devices: list[int] | None,
    slots_per_device: int = 1,
    *,
    threshold: float = DEFAULT_MEGASEG_THRESHOLD,
    overlap: float = 0.25,
    sw_batch_size: int = 1,
    roi_size_override: list[int] | None = None,
    use_amp: bool = True,
) -> dict[int, Any]:
    """Pre-load a pool of MegaSeg predictors for concurrent, multi-GPU inference (see :func:`preload_predictor_pool`)."""

    def _build(dev_str: str) -> MegasegPredictor:
        return MegasegPredictor(
            model_path,
            device=dev_str,
            threshold=threshold,
            overlap=overlap,
            sw_batch_size=sw_batch_size,
            roi_size_override=roi_size_override,
            use_amp=(use_amp and dev_str != "cpu"),
        )

    return preload_predictor_pool(_build, devices, slots_per_device, label="MegaSeg")


def borrow_megaseg_model(
    pool: dict[int, Any],
    device_id: int | None,
    timeout: float = 600,
) -> Any:
    """Borrow a MegaSeg/SubCellSeg predictor for ``device_id`` (or any device as fallback)."""
    key = -1 if device_id is None else int(device_id)
    queues = []
    if key in pool:
        queues.append(pool[key])
    # Fallback: any other device's queue.
    queues.extend(q for k, q in pool.items() if k != key)
    for q in queues:
        try:
            return q.get(timeout=timeout if q is queues[0] else 0.01)
        except Exception:
            continue
    return None


def return_megaseg_model(pool: dict[int, Any], predictor: Any) -> None:
    """Return a borrowed predictor to its device queue."""
    dev = predictor.device
    key = -1 if dev.type != "cuda" else (dev.index or 0)
    if key in pool:
        pool[key].put(predictor)
    elif pool:
        next(iter(pool.values())).put(predictor)


def close_megaseg_pool(pool: dict[int, Any] | None) -> None:
    """Drain and close all predictors in a MegaSeg pool."""
    if not pool:
        return
    from queue import Empty

    for q in pool.values():
        while True:
            try:
                predictor = q.get_nowait()
            except Empty:
                break
            try:
                predictor.close()
            except Exception as e:
                logger.warning("Failed to close MegaSeg predictor cleanly: %s", e)
    pool.clear()
