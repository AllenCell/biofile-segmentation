"""One TensorRT engine cache for a whole deployment: ``$BFS2_TRT_CACHE_DIR``.

Unset (the desktop default), each engine kind keeps its own folder: built-in
segmentation models under ``<project>/.trt_cache``, custom weights and label-free
checkpoints next to the weights file, CP3 denoise in Cellpose's model dir. In a
container all of those are either thrown away with the container or sit on the
read-only models mount, so every run rebuilt every engine. The Docker image sets
this variable to a folder meant to be mounted as a volume.

Stdlib only: the CP3 denoise runner imports this from the Cellpose 3 venv, which
has none of bfs2's dependencies.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

TRT_CACHE_DIR_ENV = "BFS2_TRT_CACHE_DIR"


#: sha256 of each weights file already hashed in this process, keyed on what a
#: rewrite changes (resolved path, size, mtime_ns), so a file is read once per process.
_WEIGHTS_DIGESTS: dict[tuple[str, int, int], str] = {}


def _weights_digest(resolved: Path) -> str:
    stat = resolved.stat()
    memo_key = (str(resolved), stat.st_size, stat.st_mtime_ns)
    digest = _WEIGHTS_DIGESTS.get(memo_key)
    if digest is None:
        with resolved.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        _WEIGHTS_DIGESTS[memo_key] = digest
    return digest


def weights_cache_key(weights: str | Path) -> str:
    """Folder name for engines built from one weights file: ``<stem>-<12 hex>``.

    Engines from different weights must never share a folder in the shared
    cache, and the plan filenames alone do not separate them: label-free plans
    are named after the checkpoint's parent folder (``nucleus``, ``cell``) and
    custom segmentation plans after the file stem. The hash is of the file's
    contents, so replaced weights get a new folder even when the copy kept the
    old size and modification time, and identical weights share one. A file
    that cannot be read is keyed on its path.
    """
    resolved = Path(weights).expanduser().resolve()
    try:
        digest = _weights_digest(resolved)
    except OSError:
        digest = hashlib.sha256(f"{resolved}|unreadable".encode()).hexdigest()
    return f"{resolved.stem}-{digest[:12]}"


def shared_trt_cache_dir(kind: str, weights: str | Path | None = None) -> Path | None:
    """``$BFS2_TRT_CACHE_DIR/<kind>[/<weights key>]``, or None when the variable is unset.

    ``kind`` separates engine families (``segmentation``, ``denoise``,
    ``labelfree``). Pass ``weights`` for engines built from a weights file.
    Callers nest their GPU-name/compute-capability subfolder underneath, so one
    cache serves mixed GPUs.
    """
    root = os.environ.get(TRT_CACHE_DIR_ENV, "").strip()
    if not root:
        return None
    cache = Path(root).expanduser() / kind
    return cache / weights_cache_key(weights) if weights is not None else cache


def label_free_trt_cache_dir(ckpt_path: str | Path) -> Path:
    """The folder whose ``trt_engines_*`` subfolders hold a label-free model's engines.

    For a checkpoint file this is ``$BFS2_TRT_CACHE_DIR/labelfree/<key>`` when the
    variable is set, else the checkpoint's own folder. An engine-only model folder
    (no checkpoint, discovered from the engines inside it) is its own cache in both
    modes: the shared cache is keyed on weights, and there are none to key on.
    """
    path = Path(ckpt_path)
    if path.is_dir():
        return path
    return shared_trt_cache_dir("labelfree", path) or path.parent
