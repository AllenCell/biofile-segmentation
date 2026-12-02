"""Embedding feature family: self-supervised image embeddings as ``emb_<prefix>_<i>`` columns.

The fourth family of :func:`bfs2.features.batch_processor.run_feature_extraction_pipeline`,
after the GPU, structure and CellProfiler families. It runs once the per-scene tables exist
and merges its columns into them on ``(scene_id, timepoint[, object_id])``.

Two levels (``emb_level``):

* ``fov`` -- the paper protocol (Abdelmoula et al., Nature Methods 2026, via the
  ``deepcellmorpho`` package): each channel of the field of view is clipped at its
  0.01 / 99.9 percentiles and min-max scaled to [0, 1], cut into non-overlapping crops
  (the first ``max_crops_per_fov``, row-major), and each crop's CLS token is one vector.
  The FOV vector is the element-wise median of its crops. It is replicated onto every
  object of that FOV in the main table -- so a per-object classifier sees it like any
  other column -- and also written, one row per (scene, timepoint), to
  ``embeddings/<features stem>_<model>_fov_embeddings.parquet`` with the scene's
  ``Metadata_*`` plate columns. A ``..._crop_embeddings.parquet`` beside it keeps every
  crop vector, because the paper's well profile is the median over all crops of a well,
  which is not the median of the FOV medians.
* ``object`` -- one masked crop per object of the primary compartment, centred on its
  bounding box (pixels of other objects and background are zero), through the same
  backend. The DeepCellMorpho backend is 2-D; the ``celldino3d`` backend
  (:mod:`bfs2.features.embedding_backends.celldino3d`) embeds 3-D objects and supports
  this level only.

Models live in ``<emb_model_dir>/<name>/config.yaml`` plus the weights file that config
names (``bfs models fetch-embedding <name>`` installs a catalogued one). Any error is
fatal: the run never writes NaN embedding columns. torch and deepcellmorpho are imported
only when the family is enabled.
"""

from __future__ import annotations

import contextlib
import hashlib
import shutil
import sys
import threading
import time
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np
import pandas as pd

from ..types.requests import as_literal
from ..utils.path_utils import safe_path_exists, win_safe_path
from .batch_processor import (
    FeatureTaskFailure,
    _find_mask_for_timepoint,
    _find_raw_for_timepoint,
    _load_direct,
    _write_feature_csv,
)
from .embedding_backends.celldino3d import CellDINO3DBackend

EmbeddingLevel = Literal["fov", "object"]
EMBEDDING_LEVELS: tuple[EmbeddingLevel, ...] = ("fov", "object")
EMBEDDING_PREFIX = "emb_"
DEFAULT_EMBEDDING_MODEL_DIR = "models/embeddings"

WEIGHTS_LICENSE_NOTICE = (
    "The DeepCellMorpho model weights are licensed under CC BY-NC-SA 4.0 "
    "(https://creativecommons.org/licenses/by-nc-sa/4.0/): non-commercial use only, with "
    "attribution (Abdelmoula et al., Nature Methods 2026), and derivatives under the same "
    "licence. They are not part of BFS and are never bundled with it."
)


# --- Model configs and discovery ------------------------------------------------------------


@dataclass(frozen=True)
class EmbeddingModelConfig:
    """One model under ``<emb_model_dir>/<name>/``, read from its ``config.yaml``."""

    name: str
    backend: str
    architecture: str
    weights_path: Path | None  # None = a randomly initialised backbone (celldino3d only)
    column_prefix: str
    embedding_dim: int
    channels: tuple[str, ...]
    crop_size: int
    max_crops_per_fov: int | None = None
    normalization: str = "minmax"
    low_percentile: float = 0.01
    high_percentile: float = 99.9
    precision: str = "bf16"
    license: str = ""
    # 3-D object volumes (celldino3d backend); the DeepCellMorpho backend ignores them.
    canonical_size: tuple[int, int, int] | None = None  # Z, Y, X voxels at target_spacing_um
    target_spacing_um: tuple[float, float, float] | None = None  # Z, Y, X
    bbox_margin: float = 0.25
    zero_outside_mask: bool = True
    mask_channel: bool = False  # the object mask is a second model input channel
    seed: int = 0  # random initialisation seed when there are no weights
    # The whole config.yaml, for a backend whose loader reads the model's own settings.
    options: Mapping[str, Any] = field(default_factory=dict, compare=False)

    @property
    def volumetric(self) -> bool:
        """True when the model embeds 3-D volumes."""
        return self.backend in VOLUMETRIC_BACKENDS

    def columns(self) -> list[str]:
        """The ``emb_<prefix>_<i>`` column names this model writes."""
        return [f"{EMBEDDING_PREFIX}{self.column_prefix}_{i}" for i in range(self.embedding_dim)]


DEFAULT_BACKEND = "deepcellmorpho"
VOLUMETRIC_BACKENDS = frozenset({"celldino3d"})

# A config without ``backend`` is a DeepCellMorpho one. The CellDINO-3D model-directory
# contract leaves out what it implies: columns are emb_<name>_<i>, there is no 2-D crop
# size, and no ``weights`` means a randomly initialised backbone.
_REQUIRED_CONFIG_KEYS: dict[str, tuple[str, ...]] = {
    "deepcellmorpho": ("architecture", "weights", "column_prefix", "embedding_dim", "channels", "crop_size"),
    # `channels` too: the loader's own default (2 inputs) would disagree with BFS's crops.
    "celldino3d": ("embedding_dim", "canonical_size", "target_spacing_um", "channels"),
}
# Clip percentiles when a config names none: each package's own default.
_DEFAULT_PERCENTILES = {"deepcellmorpho": (0.01, 99.9), "celldino3d": (1.0, 99.8)}


def _zyx(raw: Mapping[str, Any], key: str, where: str) -> tuple[float, float, float] | None:
    """A (Z, Y, X) config entry, or None when absent; raise unless it is three positive numbers."""
    value = raw.get(key)
    if value is None:
        return None
    try:
        z, y, x = (float(v) for v in value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{where}: {key} must be three numbers (Z, Y, X), got {value!r}.") from exc
    if min(z, y, x) <= 0:
        raise ValueError(f"{where}: {key} must be positive, got {value!r}.")
    return (z, y, x)


def _zyx_voxels(raw: Mapping[str, Any], key: str, where: str) -> tuple[int, int, int] | None:
    """A (Z, Y, X) voxel count: three positive whole numbers (int() would turn 0.5 into 0)."""
    value = _zyx(raw, key, where)
    if value is None:
        return None
    if any(v != int(v) for v in value):
        raise ValueError(f"{where}: {key} must be whole voxel counts (Z, Y, X), got {raw[key]!r}.")
    return (int(value[0]), int(value[1]), int(value[2]))


def _config_bool(raw: Mapping[str, Any], key: str, default: bool, where: str) -> bool:
    """A config flag; raise on a value that is neither true nor false rather than reading it as false."""
    value = raw.get(key, default)
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in ("true", "1", "yes", "on"):
        return True
    if text in ("false", "0", "no", "off"):
        return False
    raise ValueError(f"{where}: {key} must be true or false, got {value!r}.")


def load_embedding_config(model_dir: Path) -> EmbeddingModelConfig:
    """Read ``model_dir/config.yaml``; raise naming the missing key or weights file."""
    import yaml

    config_path = model_dir / "config.yaml"
    with open(config_path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    backend = str(raw.get("backend") or DEFAULT_BACKEND)
    if backend not in _REQUIRED_CONFIG_KEYS:
        raise ValueError(
            f"Embedding model config {config_path}: unknown backend {backend!r} "
            f"(known: {sorted(_REQUIRED_CONFIG_KEYS)})."
        )
    if "embedding_dim" not in raw and "embed_dim" in raw:
        raw["embedding_dim"] = raw["embed_dim"]  # the CellDINO-3D contract's spelling
    missing = [k for k in _REQUIRED_CONFIG_KEYS[backend] if k not in raw]
    if missing:
        raise ValueError(f"Embedding model config {config_path} is missing {missing}.")
    name = str(raw.get("name") or model_dir.name)
    weights = model_dir / str(raw["weights"]) if raw.get("weights") else None
    if weights is None and "weights" in _REQUIRED_CONFIG_KEYS[backend]:
        raise ValueError(
            f"Embedding model config {config_path}: `weights` is empty, but backend {backend!r} needs a weights "
            f"file (only celldino3d may leave it out, for a random backbone). Run `bfs models fetch-embedding "
            f"{model_dir.name}` or name the weights file."
        )
    if weights is not None and not safe_path_exists(weights):
        hint = (
            f"Run `bfs models fetch-embedding {model_dir.name}`."
            if backend == DEFAULT_BACKEND
            else "Copy the checkpoint there, or remove `weights` for a randomly initialised backbone."
        )
        raise FileNotFoundError(
            f"Embedding model '{model_dir.name}': {config_path} names weights {raw['weights']!r}, "
            f"which is not in {model_dir}. {hint}"
        )
    norm = raw.get("normalization", "minmax")
    default_low, default_high = _DEFAULT_PERCENTILES[backend]
    low, high = raw.get("low_percentile", default_low), raw.get("high_percentile", default_high)
    if isinstance(norm, Mapping):  # the CellDINO-3D contract: {percentiles: [low, high]}
        low, high = norm.get("percentiles", (low, high))
        norm = norm.get("method", "minmax")
    if backend == "celldino3d":
        # The contract's `channels` counts MODEL inputs: 1 = intensity, 2 = intensity + object mask.
        # Either way one image channel is read: the one segmentation ran on.
        n_inputs = int(raw["channels"])
        if n_inputs not in (1, 2):
            raise ValueError(f"{config_path}: channels must be 1 (intensity) or 2 (intensity + mask), got {n_inputs}.")
        channels: tuple[str, ...] = ("intensity",)
        mask_channel = n_inputs == 2
    else:
        channels, mask_channel = tuple(str(c) for c in raw["channels"]), False
    where = f"Embedding model '{name}' ({config_path})"
    max_crops = raw.get("max_crops_per_fov")
    return EmbeddingModelConfig(
        name=name,
        backend=backend,
        architecture=str(raw.get("architecture", "")),
        weights_path=weights,
        column_prefix=str(raw.get("column_prefix") or name),
        embedding_dim=int(raw["embedding_dim"]),
        channels=channels,
        crop_size=int(raw.get("crop_size", 0)),
        max_crops_per_fov=int(max_crops) if max_crops is not None else None,
        normalization=str(norm),
        low_percentile=float(low),
        high_percentile=float(high),
        precision=str(raw.get("precision", "bf16")),
        license=str(raw.get("license", "")),
        canonical_size=_zyx_voxels(raw, "canonical_size", where),
        target_spacing_um=_zyx(raw, "target_spacing_um", where),
        bbox_margin=float(raw.get("bbox_margin", 0.25)),
        zero_outside_mask=_config_bool(raw, "zero_outside_mask", True, where),
        mask_channel=mask_channel,
        seed=int(raw.get("seed", 0)),
        # The CellDINO-3D loader reads `embed_dim`, whichever spelling the config used.
        options={**raw, "embed_dim": int(raw["embedding_dim"])},
    )


def discover_embedding_models(model_dir: Path) -> dict[str, Path]:
    """Model name -> folder, for every ``model_dir/<name>/config.yaml``.

    Mirrors :func:`bfs2.preprocessing.label_free_prediction.discover_models`'s flat
    layout. Only the config's presence is checked here; :func:`load_embedding_config`
    validates it, so a broken model fails by name when it is selected rather than
    hiding the others.
    """
    if not safe_path_exists(model_dir):
        return {}
    return {d.name: d for d in sorted(model_dir.iterdir()) if d.is_dir() and safe_path_exists(d / "config.yaml")}


def resolve_embedding_model_dir(configured: str, search_roots: Sequence[Path]) -> Path:
    """The model folder ``configured`` names: absolute as is, relative under the first root holding it."""
    path = Path(configured).expanduser()
    if path.is_absolute():
        return path
    candidates = [Path.cwd() / path, *(root / path for root in search_roots)]
    install_root = Path(__file__).resolve().parents[2]
    candidates.append(install_root / path)
    for candidate in candidates:
        if safe_path_exists(candidate):
            return candidate
    raise FileNotFoundError(
        f"emb_model_dir {configured!r} does not exist under any of: "
        f"{', '.join(str(c) for c in candidates)}. Run `bfs models fetch-embedding <name>` or set emb_model_dir."
    )


# --- Settings ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class EmbeddingSettings:
    """The ``emb_*`` params, parsed and checked before anything is measured."""

    level: EmbeddingLevel
    models: tuple[EmbeddingModelConfig, ...]
    batch_size: int
    crop_size: int  # 0 = each model's own crop_size
    # None = channels 0..n-1; for a 3-D model, the channel in the mask filename (_C<n>_).
    channel_order: tuple[int, ...] | None
    # (Z, Y, X) um per voxel from voxel_z_um / voxel_xy_um; set when the models are 3-D.
    voxel_size_um: tuple[float, float, float] | None = None

    @property
    def volumetric(self) -> bool:
        """True when the models embed 3-D volumes (every model agrees; parsing checks it)."""
        return self.models[0].volumetric


def _volumetric_voxel_size(
    params: dict, models: Sequence[EmbeddingModelConfig], level: EmbeddingLevel
) -> tuple[float, float, float]:
    """Check what 3-D models need; return the (Z, Y, X) voxel size they resample from."""
    names = [m.name for m in models]
    if not all(m.volumetric for m in models):
        raise ValueError(f"emb_models {names} mix 2-D and 3-D models; run them in separate feature runs.")
    if level == "fov":
        raise ValueError(
            f"Embedding model(s) {names} (backend {models[0].backend}) embed 3-D objects only: set "
            "emb_level=object. Field-of-view embeddings of 3-D volumes are not supported."
        )
    from ..config.voxel_sampling import resolve_voxel_sampling

    try:
        voxel_xy, voxel_z, _aniso = resolve_voxel_sampling(params)
    except ValueError as exc:
        raise ValueError(f"Embedding model(s) {names} resample each object to physical units. {exc}") from exc
    return (voxel_z, voxel_xy, voxel_xy)


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("true", "1", "yes", "on")


def _int_list(value: Any, key: str) -> tuple[int, ...] | None:
    text = str(value if value is not None else "").strip()
    if not text:
        return None
    try:
        return tuple(int(tok) for tok in text.split(",") if tok.strip())
    except ValueError as exc:
        raise ValueError(f"{key}={text!r} must be comma-separated channel indices, e.g. 0,1,2,3,4.") from exc


def parse_embedding_settings(params: dict, search_roots: Sequence[Path] = ()) -> EmbeddingSettings | None:
    """None unless ``emb_enabled``; otherwise the resolved models, or a ValueError saying what to fix."""
    if not _as_bool(params.get("emb_enabled", False)):
        return None
    level = as_literal(str(params.get("emb_level") or "fov").strip().lower(), EMBEDDING_LEVELS, field="emb_level")
    model_dir = resolve_embedding_model_dir(
        str(params.get("emb_model_dir") or DEFAULT_EMBEDDING_MODEL_DIR), search_roots
    )
    available = discover_embedding_models(model_dir)
    requested = [m.strip() for m in str(params.get("emb_models") or "").split(",") if m.strip()]
    if not requested:
        requested = list(available)
    unknown = [m for m in requested if m not in available]
    if not requested or unknown:
        raise ValueError(
            f"emb_enabled is on but emb_models {unknown or '(empty)'} names no model in {model_dir} "
            f"(found: {sorted(available) or 'none'}). Install one with `bfs models fetch-embedding <name>`."
        )
    models = tuple(load_embedding_config(available[m]) for m in requested)
    prefixes = [m.column_prefix for m in models]
    if len(set(prefixes)) != len(prefixes):
        raise ValueError(f"emb_models {requested} share a column_prefix ({prefixes}); their columns would collide.")
    channel_order = _int_list(params.get("emb_channel_order"), "emb_channel_order")
    voxel_size_um = None
    if any(m.volumetric for m in models):
        voxel_size_um = _volumetric_voxel_size(params, models, level)
    counts = sorted({len(m.channels) for m in models})
    if channel_order is None and len(counts) > 1:
        # One image is loaded per field of view and handed to every model.
        raise ValueError(
            f"emb_models {requested} take different channel counts ({counts}); "
            "set emb_channel_order or run them in separate runs."
        )
    for model in models:
        n_in = len(channel_order) if channel_order is not None else len(model.channels)
        if n_in != len(model.channels):
            raise ValueError(
                f"emb_channel_order lists {n_in} channels but model '{model.name}' takes "
                f"{len(model.channels)} ({', '.join(model.channels)})."
            )
    batch_size = int(float(params.get("emb_batch_size") or 64))
    crop_size = int(float(params.get("emb_crop_size") or 0))
    if batch_size < 1 or crop_size < 0:
        raise ValueError(f"emb_batch_size must be >= 1 and emb_crop_size >= 0 (got {batch_size}, {crop_size}).")
    return EmbeddingSettings(level, models, batch_size, crop_size, channel_order, voxel_size_um)


# --- Backends ---------------------------------------------------------------------------------


class EmbeddingBackend(Protocol):
    """A loaded model on one device. 2-D crops are (N, C, H, W); a 3-D backend takes (N, C, Z, H, W)."""

    def normalize(self, image: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
        """Raw (C, *spatial) field of view (and its label image at object level) -> model input scale."""
        ...

    def fov_crops(self, image: np.ndarray) -> np.ndarray:
        """Normalized field of view -> its (N, C, *crop) evaluation crops."""
        ...

    def object_crops(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        labels: Sequence[int],
        crop_size: int,
        voxel_size_um: tuple[float, float, float] | None,
    ) -> np.ndarray:
        """Normalized field of view + its label image -> one (C, *crop) crop per label."""
        ...

    def embed(self, crops: np.ndarray) -> np.ndarray:
        """(N, C, *crop) float32 -> (N, D) float32 embeddings."""
        ...


class DeepCellMorphoBackend:
    """DINOv2 ViT-B16 from Abdelmoula et al. through the ``deepcellmorpho`` package (2-D)."""

    _LOADERS = {"dinov2_vitb16": "load_dinov2_model"}

    def __init__(self, config: EmbeddingModelConfig, device: str, batch_size: int) -> None:
        try:
            from deepcellmorpho.inference import embed_crops, normalize_fov, tile_fov
            from deepcellmorpho.models import load_model
        except ImportError as exc:
            raise ImportError(
                "Embedding features need the deepcellmorpho package: "
                "`pip install bfs2[embeddings]` (GIT_LFS_SKIP_SMUDGE=1 avoids fetching the repo's weights)."
            ) from exc
        loader_name = self._LOADERS.get(config.architecture)
        if loader_name is None:
            raise ValueError(
                f"Model '{config.name}': architecture {config.architecture!r} is not supported by the "
                f"deepcellmorpho backend (supported: {sorted(self._LOADERS)})."
            )
        self.config = config
        self.device = device
        self.batch_size = batch_size
        self._normalize_fov = normalize_fov
        self._tile_fov = tile_fov
        self._embed_crops = embed_crops
        self._model = getattr(load_model, loader_name)(str(config.weights_path), device=device)

    def normalize(self, image: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
        if image.ndim != 3:
            raise ValueError(f"The deepcellmorpho backend is 2-D: expected (C, Y, X), got {image.shape}.")
        c = self.config
        return self._normalize_fov(image, c.low_percentile, c.high_percentile, c.normalization)

    def fov_crops(self, image: np.ndarray) -> np.ndarray:
        crops, _origins = self._tile_fov(image, self.config.crop_size, self.config.max_crops_per_fov)
        return crops

    def object_crops(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        labels: Sequence[int],
        crop_size: int,
        voxel_size_um: tuple[float, float, float] | None,
    ) -> np.ndarray:
        return object_crops(image, mask, labels, crop_size)

    def embed(self, crops: np.ndarray) -> np.ndarray:
        return self._embed_crops(self._model, crops, self.device, self.batch_size, self.config.precision)


BACKENDS: dict[str, Callable[[EmbeddingModelConfig, str, int], EmbeddingBackend]] = {
    "deepcellmorpho": DeepCellMorphoBackend,
    "celldino3d": CellDINO3DBackend,
}


def create_backend(config: EmbeddingModelConfig, device: str, batch_size: int) -> EmbeddingBackend:
    factory = BACKENDS.get(config.backend)
    if factory is None:
        raise ValueError(f"Model '{config.name}': unknown backend {config.backend!r} (known: {sorted(BACKENDS)}).")
    return factory(config, device, batch_size)


# --- Crops ------------------------------------------------------------------------------------


def fov_crop_origins(height: int, width: int, crop_size: int, max_crops: int | None) -> list[tuple[int, int]]:
    """(top, left) of each FOV crop, in the order :func:`deepcellmorpho.inference.tile_fov` cuts them."""
    origins = [
        (top, left)
        for top in range(0, height - crop_size + 1, crop_size)
        for left in range(0, width - crop_size + 1, crop_size)
    ]
    return origins[:max_crops] if max_crops is not None else origins


def object_crops(image: np.ndarray, mask: np.ndarray, labels: Sequence[int], crop_size: int) -> np.ndarray:
    """One (C, s, s) crop per label, centred on its bounding box, zero outside that object.

    ``image`` is the normalized (C, Y, X) field of view and ``mask`` its (Y, X) label image.
    Crops reaching past the image edge are zero-padded, so every object gets a full crop.
    """
    from scipy import ndimage

    half = crop_size // 2
    slices = ndimage.find_objects(mask)
    out = np.zeros((len(labels), image.shape[0], crop_size, crop_size), dtype=np.float32)
    padded_image = np.pad(image, ((0, 0), (half, half), (half, half)))
    padded_mask = np.pad(mask, half)
    for i, label in enumerate(labels):
        box = slices[label - 1] if label - 1 < len(slices) else None
        if box is None:
            raise ValueError(f"Object {label} is not in the mask.")
        # Window [centre - half, centre - half + s) in image coordinates = [centre, centre + s) padded.
        top = (box[0].start + box[0].stop) // 2
        left = (box[1].start + box[1].stop) // 2
        window = padded_mask[top : top + crop_size, left : left + crop_size] == label
        out[i] = padded_image[:, top : top + crop_size, left : left + crop_size] * window
    return out


# --- The phase --------------------------------------------------------------------------------


@dataclass(frozen=True)
class EmbeddingJob:
    scene_idx: int
    scene_id: str
    timepoint: int
    masks_dir: Path
    raw_dir: Path


@dataclass
class EmbeddingJobResult:
    """Per model: FOV level -> (fov vector (D,), crop vectors (N, D)); object level -> (labels, (N, D))."""

    job: EmbeddingJob
    fov_shape: tuple[int, int]
    vectors: dict[str, tuple[np.ndarray, np.ndarray]]


def load_fov_channels(
    raw_dir: Path, timepoint: int, channel_order: Sequence[int], volumetric: bool = False
) -> np.ndarray:
    """The field of view from one ``*_C<i>_T<t>*.tif`` per channel: (C, Y, X), or (C, Z, Y, X) when ``volumetric``."""
    planes = []
    for ch in channel_order:
        path, channel_specific = _find_raw_for_timepoint(raw_dir, ch, None, timepoint)
        if path is None or not channel_specific:
            raise FileNotFoundError(
                f"No image for channel {ch}, timepoint {timepoint} in {raw_dir}: embeddings read one "
                f"*_C{ch}_T{timepoint:04d}*.tif per channel."
            )
        volume = _load_direct(str(path))
        if volume.shape[0] != 1 and not volumetric:
            raise ValueError(
                f"{path.name} has {volume.shape[0]} z-slices; this embedding model is 2-D for now. "
                "Embed z-stacks with a 3-D model (backend celldino3d)."
            )
        planes.append(volume if volumetric else volume[0])
    return np.stack(planes)


def _job_channel_order(settings: EmbeddingSettings, mask_path: Path | None) -> tuple[int, ...]:
    """The channels to read: emb_channel_order, else 0..n-1 (2-D) or the mask's own channel (3-D)."""
    if settings.channel_order is not None:
        return settings.channel_order
    if not settings.volumetric:
        return tuple(range(len(settings.models[0].channels)))
    # A 3-D model embeds the channel segmentation ran on, which the mask filename records
    # (merged and label-free channels included); the feature request does not carry it.
    from ..utils.channel_naming import parse_channel_index

    channel = parse_channel_index(mask_path.name) if mask_path is not None else None
    if channel is None:
        raise ValueError(
            f"Mask {mask_path.name if mask_path else '(none)'} names no _C<n>_ channel, so the channel "
            "segmentation ran on is unknown. Name it in emb_channel_order."
        )
    return (channel,)


def _embed_in_slot(
    backend: EmbeddingBackend, crops: np.ndarray, gpu_slot: threading.BoundedSemaphore | None
) -> np.ndarray:
    """(N, D) float32 embeddings of ``crops``, holding the device's GPU slot only while embedding."""
    with gpu_slot if gpu_slot is not None else contextlib.nullcontext():
        return np.asarray(backend.embed(crops), dtype=np.float32)


def _embed_job(
    job: EmbeddingJob,
    settings: EmbeddingSettings,
    mask_pattern: str,
    get_backend: Callable[[EmbeddingModelConfig], EmbeddingBackend],
    gpu_slot: threading.BoundedSemaphore | None,
) -> EmbeddingJobResult:
    # I/O outside the GPU slot, like the CellProfiler phase.
    mask_path = None
    if settings.level == "object":
        mask_path = _find_mask_for_timepoint(job.masks_dir, mask_pattern, job.timepoint)
        if mask_path is None:
            raise FileNotFoundError(f"No mask for timepoint {job.timepoint} in {job.masks_dir}.")
    image = load_fov_channels(job.raw_dir, job.timepoint, _job_channel_order(settings, mask_path), settings.volumetric)
    mask = None
    if mask_path is not None:
        mask = _load_direct(str(mask_path))
        if not settings.volumetric:
            if mask.shape[0] != 1:
                raise ValueError(
                    f"{mask_path.name} has {mask.shape[0]} z-slices; this model's object embeddings are 2-D."
                )
            mask = mask[0]
        if mask.shape != image.shape[1:]:
            raise ValueError(f"Mask {mask_path.name} is {mask.shape} but the image is {image.shape[1:]}.")
    vectors: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for model in settings.models:
        backend = get_backend(model)
        normalized = backend.normalize(image, mask)
        if mask is None:
            crops = backend.fov_crops(normalized)
            if len(crops) == 0:
                raise ValueError(
                    f"The {image.shape[1]}x{image.shape[2]} image is smaller than model '{model.name}''s "
                    f"{model.crop_size} px crop, so it has no crops to embed."
                )
            expected = len(crops)
            embedded = _embed_in_slot(backend, crops, gpu_slot)
        else:
            labels = np.unique(mask)
            labels = labels[labels > 0].astype(np.int64)
            expected = len(labels)
            # One batch of crops at a time: a 3-D canonical crop per object for a whole scene
            # would hold hundreds of MB per worker, two workers per device.
            chunk = max(1, settings.batch_size)
            parts = []
            for start in range(0, len(labels), chunk):
                crops = backend.object_crops(
                    normalized,
                    mask,
                    labels[start : start + chunk].tolist(),
                    settings.crop_size or model.crop_size,
                    settings.voxel_size_um,
                )
                parts.append(_embed_in_slot(backend, crops, gpu_slot))
                del crops
            embedded = np.concatenate(parts) if parts else np.empty((0, model.embedding_dim), dtype=np.float32)
        if embedded.shape != (expected, model.embedding_dim):
            raise ValueError(
                f"Model '{model.name}' returned {embedded.shape} for {expected} crops; its config "
                f"says {model.embedding_dim} features."
            )
        if not np.isfinite(embedded).all():
            raise ValueError(f"Model '{model.name}' returned non-finite embeddings.")
        if mask is None:
            vectors[model.name] = (np.median(embedded, axis=0).astype(np.float32), embedded)
        else:
            vectors[model.name] = (labels, embedded)
    return EmbeddingJobResult(job, (int(image.shape[-2]), int(image.shape[-1])), vectors)


def _torch_devices(devices: Sequence[int], use_gpu: bool) -> list[str]:
    """``cuda:<i>`` per configured device when torch sees CUDA, else ``cpu``."""
    if not use_gpu:
        return ["cpu"]
    try:
        import torch
    except ImportError:
        return ["cpu"]
    if not torch.cuda.is_available():
        return ["cpu"]
    n = torch.cuda.device_count()
    picked = [d for d in devices if 0 <= d < n] or [0]
    return [f"cuda:{d}" for d in picked]


def _prepare_gpus(torch_devices: Sequence[str]) -> None:
    """Warm torch's cuBLAS before CuPy where possible, and give the CuPy pool's VRAM back."""
    cuda = [int(d.split(":")[1]) for d in torch_devices if d.startswith("cuda:")]
    if not cuda:
        return
    if "cupy" not in sys.modules:
        from ..training.trainer import warmup_cublas_before_cupy

        for dev in cuda:
            warmup_cublas_before_cupy(dev, use_gpu=True)
        return
    try:  # pragma: no cover - GPU only
        import cupy

        for dev in cuda:
            with cupy.cuda.Device(dev):
                cupy.get_default_memory_pool().free_all_blocks()
                cupy.get_default_pinned_memory_pool().free_all_blocks()
        sys.stderr.write(f"[info] Freed CuPy memory pools on {cuda} before the embedding phase\n")
    except Exception as exc:  # noqa: BLE001  # pragma: no cover - best effort, the phase still runs
        sys.stderr.write(f"[warn] Could not free CuPy pools before embeddings: {exc}\n")


def _abort_on_embedding_failures(failures: list[FeatureTaskFailure]) -> None:
    if not failures:
        return
    shown = "\n  ".join(f"scene {f.scene_id}, t={f.timepoint}: {f.error}" for f in failures[:10])
    more = "" if len(failures) <= 10 else f"\n  ... and {len(failures) - 10} more"
    raise RuntimeError(
        f"{len(failures)} embedding task(s) failed, so their emb_* columns would be missing. "
        f"Refusing to write a partial feature table.\n  {shown}{more}\n"
        "Fix the cause above (or set emb_enabled to FALSE) and re-run feature extraction."
    )


def run_embedding_jobs(
    jobs: Sequence[EmbeddingJob],
    settings: EmbeddingSettings,
    mask_pattern: str,
    devices: Sequence[int],
    use_gpu: bool,
) -> list[EmbeddingJobResult]:
    """Embed every job, one model instance and one GPU slot per device; raise if any job failed."""
    torch_devices = _torch_devices(devices, use_gpu)
    _prepare_gpus(torch_devices)
    slots = {d: threading.BoundedSemaphore(1) for d in torch_devices if d != "cpu"}
    backends: dict[tuple[str, str], EmbeddingBackend] = {}
    backend_lock = threading.Lock()

    def backend_for(device: str) -> Callable[[EmbeddingModelConfig], EmbeddingBackend]:
        def get(model: EmbeddingModelConfig) -> EmbeddingBackend:
            with backend_lock:
                key = (model.name, device)
                if key not in backends:
                    backends[key] = create_backend(model, device, settings.batch_size)
                return backends[key]

        return get

    results: list[EmbeddingJobResult] = []
    failures: list[FeatureTaskFailure] = []
    t0 = time.perf_counter()
    # Two workers per device: one loads the next FOV while the other holds the GPU slot.
    n_workers = max(1, min(len(jobs), 2 * len(torch_devices)))
    sys.stderr.write(
        f"[info] Embeddings ({settings.level}): {len(jobs)} job(s), models {[m.name for m in settings.models]}, "
        f"devices {torch_devices}, workers {n_workers}\n"
    )
    try:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            futures = {}
            for i, job in enumerate(jobs):
                device = torch_devices[i % len(torch_devices)]
                fut = pool.submit(_embed_job, job, settings, mask_pattern, backend_for(device), slots.get(device))
                futures[fut] = job
            for fut in as_completed(futures):
                job = futures[fut]
                try:
                    results.append(fut.result())
                except Exception as exc:  # noqa: BLE001 - recorded, then fatal once the queue drains
                    sys.stderr.write(f"[error] Embedding failed for scene {job.scene_id} T{job.timepoint}: {exc}\n")
                    failures.append(
                        FeatureTaskFailure(job.scene_idx, job.scene_id, "embeddings", job.timepoint, f"{exc}")
                    )
    finally:
        backends.clear()
        if any(d != "cpu" for d in torch_devices):
            try:  # pragma: no cover - GPU only
                import torch

                torch.cuda.empty_cache()
            except Exception:  # noqa: BLE001 - cache release is best effort
                pass
    _abort_on_embedding_failures(failures)
    sys.stderr.write(f"[timing] Embeddings total: {time.perf_counter() - t0:.2f}s\n")
    return results


def embedding_frames(
    results: Sequence[EmbeddingJobResult], settings: EmbeddingSettings
) -> tuple[dict[int, pd.DataFrame], dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """Per scene the columns to merge, and per model the FOV and crop sidecar tables (FOV level)."""
    per_scene: dict[int, list[pd.DataFrame]] = {}
    fov_rows: dict[str, list[pd.DataFrame]] = {m.name: [] for m in settings.models}
    crop_rows: dict[str, list[pd.DataFrame]] = {m.name: [] for m in settings.models}
    for result in sorted(results, key=lambda r: (r.job.scene_idx, r.job.timepoint)):
        job = result.job
        parts = []
        for model in settings.models:
            cols = model.columns()
            first, embedded = result.vectors[model.name]
            if settings.level == "fov":
                fov = pd.DataFrame([first], columns=cols)
                parts.append(fov)
                keys = {"scene_id": job.scene_id, "timepoint": job.timepoint}
                fov_rows[model.name].append(
                    pd.concat([pd.DataFrame([{**keys, "emb_n_crops": len(embedded)}]), fov], axis=1)
                )
                origins = fov_crop_origins(*result.fov_shape, model.crop_size, model.max_crops_per_fov)
                crops = pd.DataFrame(embedded, columns=cols)
                crops.insert(0, "crop_index", np.arange(len(embedded)))
                if len(origins) == len(embedded):
                    crops.insert(1, "crop_top", [o[0] for o in origins])
                    crops.insert(2, "crop_left", [o[1] for o in origins])
                crops.insert(0, "timepoint", job.timepoint)
                crops.insert(0, "scene_id", job.scene_id)
                crop_rows[model.name].append(crops)
            else:
                part = pd.DataFrame(embedded, columns=cols)
                part.insert(0, "object_id", first)
                parts.append(part.set_index("object_id"))
        if settings.level == "fov":
            frame = pd.concat(parts, axis=1)
            frame.insert(0, "timepoint", job.timepoint)
        else:
            frame = pd.concat(parts, axis=1).reset_index()
            frame.insert(0, "timepoint", job.timepoint)
        frame.insert(0, "scene_id", job.scene_id)
        per_scene.setdefault(job.scene_idx, []).append(frame)
    scenes = {si: pd.concat(frames, ignore_index=True) for si, frames in per_scene.items()}
    fov = {name: pd.concat(rows, ignore_index=True) for name, rows in fov_rows.items() if rows}
    crop = {name: pd.concat(rows, ignore_index=True) for name, rows in crop_rows.items() if rows}
    return scenes, fov, crop


def merge_embeddings_into_scene_csv(csv_path: Path, emb: pd.DataFrame, level: EmbeddingLevel) -> None:
    """Add ``emb`` to a per-scene feature CSV, refusing any object left without a vector."""
    full = pd.read_csv(win_safe_path(csv_path))
    emb_cols = [c for c in emb.columns if c.startswith(EMBEDDING_PREFIX)]
    full = full.drop(columns=[c for c in emb_cols if c in full.columns])
    keys = ["timepoint"] if level == "fov" else ["timepoint", "object_id"]
    if "scene_id" in full.columns:
        keys = ["scene_id", *keys]
    emb = emb[keys + emb_cols].copy()
    for key in keys:
        full[key] = full[key].astype(str)
        emb[key] = emb[key].astype(str)
    merged = full.merge(emb, on=keys, how="left", validate="many_to_one")
    unmatched = merged[emb_cols[0]].isna() if emb_cols else pd.Series(False, index=merged.index)
    if unmatched.any():
        example = merged.loc[unmatched, keys].head(3).to_dict("records")
        raise RuntimeError(
            f"{int(unmatched.sum())} object row(s) of {csv_path.name} got no embedding (e.g. {example}); "
            "the mask the embeddings read does not match the one the features measured."
        )
    for key in ("object_id", "timepoint"):
        if key in merged.columns:
            merged[key] = pd.to_numeric(merged[key], errors="coerce").astype("int64")
    _write_feature_csv(merged, win_safe_path(csv_path), index=False)


def write_embedding_sidecar(
    table: pd.DataFrame, path: Path, plate_metadata: pd.DataFrame | None, retain_existing: bool
) -> Path:
    """Write one sidecar table keyed (scene_id, timepoint), with the scene's ``Metadata_*`` columns."""
    if plate_metadata is not None:
        meta_cols = [c for c in plate_metadata.columns if c.startswith("Metadata_")]
        meta = plate_metadata[["scene_id", *meta_cols]].drop_duplicates("scene_id")
        table = table.merge(meta.astype({"scene_id": str}), on="scene_id", how="left")
        table = table[
            [
                "scene_id",
                "timepoint",
                *meta_cols,
                *[c for c in table.columns if c not in meta.columns and c != "timepoint"],
            ]
        ]
    if retain_existing and safe_path_exists(path):
        old = pd.read_parquet(path)
        fresh = set(zip(table["scene_id"].astype(str), table["timepoint"].astype(int), strict=True))
        keep = [
            (s, t) not in fresh for s, t in zip(old["scene_id"].astype(str), old["timepoint"].astype(int), strict=True)
        ]
        table = pd.concat([old[keep], table], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(path, index=False)
    return path


def run_embedding_phase(
    scene_csvs: Sequence[tuple[int, Path]],
    scene_info: Sequence[tuple[str, Path, Path]],
    settings: EmbeddingSettings,
    mask_pattern: str,
    devices: Sequence[int],
    use_gpu: bool,
    sidecar_dir: Path,
    sidecar_stem: str,
    plate_metadata: pd.DataFrame | None = None,
    retain_existing: bool = False,
) -> list[Path]:
    """Embed every (scene, timepoint) of the per-scene tables and merge the columns into them.

    Returns the sidecar files written (FOV level only). Raises on any failure, before any
    per-scene table is changed.
    """
    jobs = []
    for scene_idx, csv_path in scene_csvs:
        scene, masks_dir, raw_dir = scene_info[scene_idx]
        timepoints = pd.read_csv(win_safe_path(csv_path), usecols=["timepoint"])["timepoint"]
        for tp in sorted(pd.to_numeric(timepoints, errors="coerce").dropna().astype(int).unique()):
            jobs.append(EmbeddingJob(scene_idx, str(scene), int(tp), masks_dir, raw_dir))
    if not jobs:
        return []
    results = run_embedding_jobs(jobs, settings, mask_pattern, devices, use_gpu)
    per_scene, fov_tables, crop_tables = embedding_frames(results, settings)
    csv_by_scene = dict(scene_csvs)
    for scene_idx, frame in per_scene.items():
        merge_embeddings_into_scene_csv(csv_by_scene[scene_idx], frame, settings.level)
    written = []
    for name, table in fov_tables.items():
        path = sidecar_dir / f"{sidecar_stem}_{name}_fov_embeddings.parquet"
        written.append(write_embedding_sidecar(table, path, plate_metadata, retain_existing))
    for name, table in crop_tables.items():
        path = sidecar_dir / f"{sidecar_stem}_{name}_crop_embeddings.parquet"
        written.append(write_embedding_sidecar(table, path, plate_metadata, retain_existing))
    for path in written:
        sys.stderr.write(f"[info] Wrote embedding sidecar {path}\n")
    return written


# --- Catalogue and `bfs models fetch-embedding` -----------------------------------------------


@dataclass(frozen=True)
class CatalogEntry:
    """A model ``bfs models fetch-embedding`` can install: where its weights come from, and its config."""

    weights: str
    url: str
    sha256: str
    size: int
    config: dict[str, Any]


EMBEDDING_CATALOG: dict[str, CatalogEntry] = {
    "dinov2_vitb16_jump": CatalogEntry(
        weights="pre_trained_DINOv2_ViT_B16.pth",
        url=(
            "https://media.githubusercontent.com/media/johnsonandjohnson/DeepCellMorpho/main/"
            "models/weights/pre_trained_DINOv2_ViT_B16.pth"
        ),
        sha256="26179fb01234652f11c141e727acdb9876eb0beb0f693c6b2e875fdd23d9e162",
        size=439694726,
        config={
            "name": "dinov2_vitb16_jump",
            "backend": "deepcellmorpho",
            "architecture": "dinov2_vitb16",
            "weights": "pre_trained_DINOv2_ViT_B16.pth",
            "column_prefix": "dinov2",
            "embedding_dim": 768,
            # JUMP cpg0016 C01..C05 order; emb_channel_order maps other plates onto it.
            "channels": ["DNA", "ER", "RNA", "AGP", "Mito"],
            "crop_size": 480,
            # The authors' evaluation transform (GetAllCrops) keeps the first four crops.
            "max_crops_per_fov": 4,
            "normalization": "minmax",
            "low_percentile": 0.01,
            "high_percentile": 99.9,
            "precision": "bf16",
            "license": "CC BY-NC-SA 4.0",
            "citation": "Abdelmoula et al., Nature Methods 2026 (DeepCellMorpho)",
        },
    ),
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def _find_local_weights(source: Path, weights: str) -> Path:
    if source.is_file():
        return source
    for candidate in (source / weights, source / "models" / "weights" / weights):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"{weights} is not in {source} or {source / 'models' / 'weights'}.")


def fetch_embedding_model(name: str, model_dir: Path, source: str = "", force: bool = False) -> Path:
    """Install catalogue model ``name`` into ``model_dir/name``: weights (copied or downloaded), config.yaml.

    ``source`` is a local weights file, a folder holding it (a DeepCellMorpho checkout works),
    or a URL; empty downloads from the catalogue URL. The weights are checked against the
    catalogue's SHA-256 before anything is written to ``model_dir``.
    """
    import yaml

    entry = EMBEDDING_CATALOG.get(name)
    if entry is None:
        raise ValueError(f"Unknown embedding model {name!r}; known: {sorted(EMBEDDING_CATALOG)}.")
    dest = model_dir / name
    weights_path = dest / entry.weights
    if weights_path.is_file() and not force and _sha256(weights_path) == entry.sha256:
        sys.stdout.write(f"{name} is already installed in {dest}\n")
    else:
        dest.mkdir(parents=True, exist_ok=True)
        partial = weights_path.with_name(weights_path.name + ".part")
        if source and not source.startswith(("http://", "https://")):
            local = _find_local_weights(Path(source).expanduser(), entry.weights)
            sys.stdout.write(f"Copying {local} -> {weights_path}\n")
            shutil.copyfile(local, partial)
        else:
            url = source or entry.url
            sys.stdout.write(f"Downloading {url} ({entry.size / 1e6:.0f} MB) -> {weights_path}\n")
            # The timeout is per socket operation, so a stalled connection fails instead of hanging the fetch.
            with urllib.request.urlopen(url, timeout=60) as response, open(partial, "wb") as out:  # noqa: S310 - https catalogue URL
                shutil.copyfileobj(response, out, 1 << 22)
        size = partial.stat().st_size
        digest = _sha256(partial)
        if digest != entry.sha256:
            partial.unlink()
            hint = " It looks like a Git LFS pointer: fetch the LFS object first." if size < 1024 else ""
            raise ValueError(
                f"{entry.weights} from {source or entry.url} has SHA-256 {digest} ({size} bytes), "
                f"expected {entry.sha256} ({entry.size} bytes).{hint}"
            )
        partial.replace(weights_path)
    with open(dest / "config.yaml", "w", encoding="utf-8", newline="\n") as fh:
        yaml.safe_dump(entry.config, fh, sort_keys=False)
    (dest / "LICENSE_WEIGHTS.txt").write_text(WEIGHTS_LICENSE_NOTICE + "\n", encoding="utf-8", newline="\n")
    return dest
