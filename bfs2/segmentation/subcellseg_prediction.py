"""
SubCellSeg semantic structure segmentation for BFS2.
=====================================================

`SubCellSeg <https://github.com/AllenCell/SubCellSeg>`_ is one 3-D DynUNet trained
jointly on 13 endogenously tagged structures from the WTC-11 hiPSC Single-Cell Image
Dataset (actin and actomyosin bundles, adherens/gap/tight junctions, desmosomes, ER,
Golgi, endosomes, mitochondria, nuclear pores, nuclear speckles). It is the successor
of MegaSeg: the input is a z-stack of the tagged channel, the output a binary mask.

Inference here reproduces ``subcellseg.SubCellSeg.predict_proba`` (the settings behind
the paper's results), so a BFS mask equals ``subcellseg predict`` on the same stack:

* z-score over the whole volume (population std), no other preprocessing;
* MONAI sliding-window inference, 32x128x128 patches, 30% overlap, **constant**
  (uniform) blending, fp16 autocast on CUDA. Volumes smaller than a patch are padded
  by MONAI (zeros after the z-score), not edge-replicated as the MegaSeg path does;
* foreground where ``sigmoid(logit) >= threshold`` (0.5).

Unlike a MegaSeg ``.ckpt`` the released weights carry no Hydra config: the
architecture is fixed (:data:`SUBCELLSEG_ARCHITECTURE`) and the file is loaded with
``weights_only=True``. Checkpoints written by ``subcellseg finetune`` (Lightning,
``backbone.``-prefixed) load the same way.

The batch, mask-writing and predictor-pool plumbing is shared with MegaSeg
(:mod:`bfs2.segmentation.megaseg_prediction`); masks are written as
``<input_stem>_subcellseg_masks.tif`` (0/1, uint8) to ``segmented/<input>_subcellseg/``.
Locating and downloading the weights lives in :mod:`bfs2.segmentation.subcellseg_weights`.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch

from bfs2.segmentation.subcellseg_weights import resolve_subcellseg_weights

logger = logging.getLogger(__name__)

# A residual 3-D DynUNet, one input and one output (logit) channel. Must match the
# released weights exactly: they are loaded with strict=True.
SUBCELLSEG_ARCHITECTURE: dict[str, Any] = {
    "spatial_dims": 3,
    "in_channels": 1,
    "out_channels": 1,
    "strides": [1, 2, 2, 2, 2],
    "kernel_size": [3, 3, 3, 3, 3],
    "upsample_kernel_size": [2, 2, 2, 2],
    "dropout": 0.0,
    "res_block": True,
}
# Training patch size (Z, Y, X); also the inference window.
SUBCELLSEG_PATCH_SIZE = (32, 128, 128)

# The paper's inference settings (subcellseg.inference defaults).
DEFAULT_SUBCELLSEG_THRESHOLD = 0.5
DEFAULT_SUBCELLSEG_OVERLAP = 0.3
DEFAULT_SUBCELLSEG_SW_BATCH_SIZE = 4

_BACKBONE_PREFIX = "backbone."


def load_subcellseg_network(weights_path: str | Path) -> torch.nn.Module:
    """Build the SubCellSeg DynUNet and load ``weights_path`` into it (strictly)."""
    import pickle

    from monai.networks.nets import DynUNet

    try:
        # weights_only=True: the file is read as data, never as pickled code.
        obj = torch.load(str(weights_path), map_location="cpu", weights_only=True)
    except pickle.UnpicklingError as err:
        raise ValueError(
            f"{weights_path} is not a SubCellSeg weights file (it holds more than tensors; a CytoDL MegaSeg "
            "checkpoint does). Choose the megaseg engine for MegaSeg checkpoints."
        ) from err
    if not isinstance(obj, dict):
        raise ValueError(f"{weights_path} is not a SubCellSeg weights file.")
    state = obj.get("state_dict", obj)
    if any(key.startswith(_BACKBONE_PREFIX) for key in state):
        state = {k[len(_BACKBONE_PREFIX) :]: v for k, v in state.items() if k.startswith(_BACKBONE_PREFIX)}
    network = DynUNet(**SUBCELLSEG_ARCHITECTURE)
    try:
        network.load_state_dict(state, strict=True)
    except RuntimeError as err:
        raise ValueError(
            f"{weights_path} does not match the SubCellSeg architecture (residual DynUNet, 1 -> 1 channel, "
            "strides 1,2,2,2,2). Only SubCellSeg weights or subcellseg finetune checkpoints load here."
        ) from err
    return network


class SubCellSegPredictor:
    """A loaded SubCellSeg network on one device; same interface as ``MegasegPredictor``."""

    def __init__(
        self,
        weights_path: str | Path,
        device: torch.device | str = "cuda:0",
        *,
        threshold: float = DEFAULT_SUBCELLSEG_THRESHOLD,
        overlap: float = DEFAULT_SUBCELLSEG_OVERLAP,
        sw_batch_size: int = DEFAULT_SUBCELLSEG_SW_BATCH_SIZE,
        use_amp: bool = True,
    ) -> None:
        self.device = torch.device(device)
        self.threshold = float(threshold)
        self.overlap = float(overlap)
        self.sw_batch_size = max(1, int(sw_batch_size))
        self.use_amp = bool(use_amp) and self.device.type == "cuda"
        self.network: torch.nn.Module | None = load_subcellseg_network(weights_path).to(self.device).eval()
        logger.info(
            "SubCellSeg model loaded: weights=%s, patch=%s, overlap=%s, sw_batch_size=%s, threshold=%s, device=%s",
            weights_path,
            SUBCELLSEG_PATCH_SIZE,
            self.overlap,
            self.sw_batch_size,
            self.threshold,
            self.device,
        )

    def _stitch_device(self, n_voxels: int) -> torch.device:
        """Assemble the output on the GPU when input, output and blend weights fit; on the CPU otherwise."""
        if self.device.type != "cuda":
            return self.device
        free, _ = torch.cuda.mem_get_info(self.device)
        return self.device if n_voxels * 4 * 4 < 0.5 * free else torch.device("cpu")

    @torch.inference_mode()
    def predict_prob(self, volume_zyx: np.ndarray) -> np.ndarray:
        """Foreground probability of a (Z, Y, X) volume, float32 in [0, 1]."""
        from monai.inferers import sliding_window_inference

        if self.network is None:
            raise RuntimeError("SubCellSeg predictor was closed")
        if volume_zyx.ndim != 3:
            raise ValueError(f"SubCellSeg expects a (Z, Y, X) volume, got shape {volume_zyx.shape}")
        x = torch.from_numpy(np.ascontiguousarray(volume_zyx, dtype=np.float32))
        std = x.std(unbiased=False)
        x = (x - x.mean()) / (std if std > 0 else 1.0)
        x = x[None, None].to(self._stitch_device(x.numel()))
        with torch.autocast(self.device.type, enabled=self.use_amp):
            logits = sliding_window_inference(
                inputs=x,
                roi_size=SUBCELLSEG_PATCH_SIZE,
                sw_batch_size=self.sw_batch_size,
                predictor=self.network,
                overlap=self.overlap,
                mode="constant",
                sw_device=self.device,
                device=x.device,
                progress=False,
            )
        # MONAI types the result as tensor | tuple | dict; a single-output network gives a tensor.
        assert isinstance(logits, torch.Tensor)
        return torch.sigmoid(logits[0, 0].float()).cpu().numpy()

    def predict(self, volume_zyx: np.ndarray, *, threshold: float | None = None) -> np.ndarray:
        """Binary structure mask of a (Z, Y, X) volume: uint8, 1 where probability >= threshold."""
        thr = self.threshold if threshold is None else float(threshold)
        return (self.predict_prob(volume_zyx) >= thr).astype(np.uint8)

    def close(self) -> None:
        """Release the network (and its CUDA memory) deterministically."""
        self.network = None
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self.device)


def preload_subcellseg_models(
    model_path: str | Path,
    devices: list[int] | None,
    slots_per_device: int = 1,
    *,
    threshold: float = DEFAULT_SUBCELLSEG_THRESHOLD,
    overlap: float = DEFAULT_SUBCELLSEG_OVERLAP,
    sw_batch_size: int = DEFAULT_SUBCELLSEG_SW_BATCH_SIZE,
    use_amp: bool = True,
) -> dict[int, Any]:
    """Pool of SubCellSeg predictors, ``{device_key: Queue}`` as :func:`preload_megaseg_models` returns.

    The weights are resolved (and downloaded) once, before any predictor is built, so
    parallel builds never race on the download.
    """
    from bfs2.segmentation.megaseg_prediction import preload_predictor_pool

    weights = resolve_subcellseg_weights(model_path)

    def _build(device: str) -> SubCellSegPredictor:
        return SubCellSegPredictor(
            weights,
            device=device,
            threshold=threshold,
            overlap=overlap,
            sw_batch_size=sw_batch_size,
            use_amp=use_amp,
        )

    return preload_predictor_pool(_build, devices, slots_per_device, label="SubCellSeg")
