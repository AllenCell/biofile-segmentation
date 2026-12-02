"""CellDINO-3D: per-object 3-D self-supervised embeddings through ``celldino3d.inference.api``.

A model directory whose ``config.yaml`` says ``backend: celldino3d`` (written by
``celldino3d.inference.api.write_bfs_model_dir``) is embedded here, per (scene,
timepoint) of the feature stage:

1. ``normalize_volume`` clips the segmentation channel to its percentiles over the
   segmented voxels and scales it to [0, 1];
2. ``prepare_object_volumes`` cuts each object's box (grown by ``bbox_margin``),
   resamples it from the project's ``voxel_z_um`` / ``voxel_xy_um`` onto
   ``target_spacing_um``, pads or crops it to ``canonical_size`` and zeroes it outside
   the object;
3. ``embed_volumes`` returns the L2-normalised CLS token of each.

All three come from the package itself, never a copy, so a BFS vector equals the one
``celldino3d extract`` writes for the same object. Object level only: field-of-view
embeddings of 3-D volumes are not part of this backend. ``celldino3d`` (and with it torch)
is imported when the backend is created, never at module import.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from ..embeddings import EmbeddingModelConfig

FOV_REFUSAL = (
    "The celldino3d backend embeds 3-D objects only: set emb_level=object. "
    "Field-of-view embeddings of 3-D volumes are not supported."
)


class CellDINO3DBackend:
    """A CellDINO-3D ViT backbone on one device."""

    def __init__(self, config: EmbeddingModelConfig, device: str, batch_size: int) -> None:
        try:
            from celldino3d.inference import api
        except ImportError as exc:
            raise ImportError(
                "The celldino3d embedding backend needs the celldino3d package: `pip install bfs2[celldino3d]`."
            ) from exc
        if config.canonical_size is None or config.target_spacing_um is None:
            raise ValueError(f"Model '{config.name}': a celldino3d config needs canonical_size and target_spacing_um.")
        self.config = config
        self.device = device
        self.batch_size = batch_size
        self._api = api
        checkpoint = str(config.weights_path) if config.weights_path is not None else None
        # The loader reads the architecture from the checkpoint and the BFS config.yaml itself.
        self._model = api.load_backbone(checkpoint, dict(config.options), seed=config.seed)

    def normalize(self, image: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
        if image.ndim != 4 or image.shape[0] != 1:
            raise ValueError(f"The celldino3d backend takes one 3-D channel, (1, Z, Y, X); got {image.shape}.")
        if mask is None:
            raise ValueError(FOV_REFUSAL)
        c = self.config
        return self._api.normalize_volume(image[0], mask, (c.low_percentile, c.high_percentile))[None]

    def fov_crops(self, image: np.ndarray) -> np.ndarray:
        raise ValueError(FOV_REFUSAL)

    def object_crops(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        labels: Sequence[int],
        crop_size: int,
        voxel_size_um: tuple[float, float, float] | None,
    ) -> np.ndarray:
        if voxel_size_um is None:
            raise ValueError("The celldino3d backend needs the voxel size (voxel_z_um, voxel_xy_um).")
        c = self.config
        volumes = np.asarray(
            self._api.prepare_object_volumes(
                image[0],
                mask,
                list(labels),
                voxel_size_um,
                c.canonical_size,
                c.target_spacing_um,
                c.bbox_margin,
                c.zero_outside_mask,
                mask_channel=c.mask_channel,
            ),
            dtype=np.float32,
        )
        # (N, Z, Y, X) for an intensity-only model; keep the protocol's (N, C, Z, Y, X).
        return volumes if c.mask_channel else volumes[:, None]

    def embed(self, crops: np.ndarray) -> np.ndarray:
        return self._api.embed_volumes(
            self._model, crops, self.batch_size, self.device, precision=self.config.precision
        )
