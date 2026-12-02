"""
Released SubCellSeg weights: locate them, or download and verify them.
=======================================================================

Kept free of torch so the weights logic runs (and is covered) in the torch-free CI
job; :mod:`bfs2.segmentation.subcellseg_prediction` holds the network and inference.
"""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
import tempfile
import urllib.request
from pathlib import Path

logger = logging.getLogger(__name__)

# Released weights: an asset of the AllenCell/SubCellSeg "weights-v1" release.
SUBCELLSEG_WEIGHTS_FILENAME = "subcellseg_v1.pt"
SUBCELLSEG_WEIGHTS_URL = (
    "https://github.com/AllenCell/SubCellSeg/releases/download/weights-v1/" + SUBCELLSEG_WEIGHTS_FILENAME
)
SUBCELLSEG_WEIGHTS_SHA256 = "858689a3c2fcdf84422c5b375011ad2d822bd8fc556e2ebe48b49603fef89300"
# Checkpoint names looked for in a model folder, in order: the released weights, then
# what ``subcellseg finetune`` writes (``<output>/checkpoints/best.ckpt``).
_CHECKPOINT_NAMES = (
    SUBCELLSEG_WEIGHTS_FILENAME,
    "best.ckpt",
    "checkpoints/best.ckpt",
    "last.ckpt",
    "checkpoints/last.ckpt",
)
_WEIGHTS_SUFFIXES = (".pt", ".pth", ".ckpt")


def _models_path(model_path: str | Path) -> Path:
    """``model_path`` with a relative ``models/...`` rebased onto ``$BFS2_MODELS_DIR`` when it is set.

    The launchers pin ``BFS2_MODELS_DIR`` to the install's ``models/`` folder, so the
    default ``models/subcellseg`` lands there whatever the working directory is.
    """
    normalized = str(model_path).replace("\\", "/")
    env_root = os.environ.get("BFS2_MODELS_DIR", "").strip()
    if env_root and not Path(normalized).is_absolute() and normalized.lower().startswith("models/"):
        return Path(env_root) / normalized[len("models/") :]
    return Path(normalized)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def download_subcellseg_weights(dest_dir: Path) -> Path:
    """Download the released SubCellSeg weights into ``dest_dir`` and verify their SHA-256."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / SUBCELLSEG_WEIGHTS_FILENAME
    # A unique partial file per call: two runs starting at once (even in one process) must not
    # write the same file, or one could truncate the other's verified download before os.replace.
    fd, partial_name = tempfile.mkstemp(prefix=f"{dest.name}.", suffix=".part", dir=dest_dir)
    os.close(fd)
    partial = Path(partial_name)
    logger.info("Downloading SubCellSeg weights (~65 MB) from %s to %s", SUBCELLSEG_WEIGHTS_URL, dest)
    try:
        try:
            # The timeout is per socket operation, so a stalled connection fails instead of hanging.
            with urllib.request.urlopen(SUBCELLSEG_WEIGHTS_URL, timeout=60) as response, open(partial, "wb") as out:  # noqa: S310 - fixed https URL
                shutil.copyfileobj(response, out, 1 << 22)
        except OSError as err:
            raise RuntimeError(
                f"Could not download the SubCellSeg weights from {SUBCELLSEG_WEIGHTS_URL} ({err}). Download "
                f"that file in a browser and save it as {dest}, or set subcellseg_model_path to a weights file."
            ) from err
        digest = _sha256(partial)
        if digest != SUBCELLSEG_WEIGHTS_SHA256:
            raise RuntimeError(
                f"Downloaded SubCellSeg weights have SHA-256 {digest}, expected {SUBCELLSEG_WEIGHTS_SHA256}. "
                "Run again; if it persists, download the file manually and point subcellseg_model_path at it."
            )
        os.replace(partial, dest)
    finally:
        partial.unlink(missing_ok=True)
    logger.info("SubCellSeg weights saved to %s", dest)
    return dest


def resolve_subcellseg_weights(model_path: str | Path) -> Path:
    """Resolve ``model_path`` to a SubCellSeg weights file, downloading the released weights if needed.

    ``model_path`` is a weights file (``.pt``/``.pth``/``.ckpt``) or a folder. A folder is
    searched for the released ``subcellseg_v1.pt``, then a ``subcellseg finetune`` output's
    ``best.ckpt``/``last.ckpt`` (directly or under ``checkpoints/``), then for a single
    weights file under any other name. A folder holding several other weights files is an
    error (which one is meant is unknowable); a folder with no weights file at all (or one
    that does not exist yet) receives the released weights.
    """
    path = _models_path(model_path)
    if path.is_file():
        return path
    if path.suffix.lower() in _WEIGHTS_SUFFIXES:
        raise FileNotFoundError(
            f"SubCellSeg weights file not found: {path}. Point subcellseg_model_path at an existing weights "
            f"file, or at a folder (the released weights are downloaded into it)."
        )
    for name in _CHECKPOINT_NAMES:
        if (path / name).is_file():
            return path / name
    others = sorted(f for f in path.glob("*") if f.is_file() and f.suffix.lower() in _WEIGHTS_SUFFIXES)
    if len(others) == 1:
        return others[0]
    if others:
        raise ValueError(
            f"{path} holds several weights files ({', '.join(f.name for f in others)}); set "
            "subcellseg_model_path to the one to use."
        )
    return download_subcellseg_weights(path)
