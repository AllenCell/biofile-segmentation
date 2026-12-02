#!/usr/bin/env python
"""Pre-download Cellpose's built-in models into the local cache.

Built-in cellpose models (``cpsam``, ``cpsam_v2``, ``cpdino``, ``cpdino-vitb``)
are fetched from HuggingFace on first use and stored in
``CELLPOSE_LOCAL_MODELS_PATH`` (else ``~/.cellpose/models``). Running this at
install/build time bakes the weights into the image/install so the app works
offline and avoids a slow first segmentation.

Usage:
    python scripts/cache_cellpose_models.py                         # all built-ins → default cache
    python scripts/cache_cellpose_models.py --cache-dir /app/cellpose_cache
    python scripts/cache_cellpose_models.py --models cpsam cpdino   # subset
"""

import argparse
import logging
import os
import sys
from pathlib import Path

# Add parent directory to path so ``bfs2`` imports resolve when run directly.
sys.path.insert(0, str(Path(__file__).parent.parent))

from bfs2.ui.streamlit_app.model_discovery import builtin_cellpose_model_names

logger = logging.getLogger(__name__)


def model_names_to_cache(requested: list[str] | None = None) -> list[str]:
    """Return the built-in model names to download.

    Defaults to every built-in (:func:`builtin_cellpose_model_names`). When a
    subset is requested, validates each name against the built-in set so a typo
    fails loudly instead of silently caching nothing.
    """
    available = builtin_cellpose_model_names()
    if not requested:
        return available
    unknown = [name for name in requested if name not in available]
    if unknown:
        raise ValueError(f"Unknown cellpose model(s): {unknown}. Available built-ins: {available}.")
    return list(requested)


def resolve_cache_dir(cli_dir: str | None) -> Path:
    """Resolve the cellpose cache directory.

    Precedence: ``--cache-dir`` > ``$CELLPOSE_LOCAL_MODELS_PATH`` >
    ``~/.cellpose/models`` (cellpose's own default).
    """
    if cli_dir:
        return Path(cli_dir).expanduser()
    env_dir = os.environ.get("CELLPOSE_LOCAL_MODELS_PATH", "").strip()
    if env_dir:
        return Path(env_dir).expanduser()
    return Path.home() / ".cellpose" / "models"


def missing_models(names: list[str], cache_dir: Path) -> list[str]:
    """Names whose weights file is absent or empty in ``cache_dir``."""
    return [name for name in names if not (cache_dir / name).is_file() or (cache_dir / name).stat().st_size == 0]


def cache_models(names: list[str], cache_dir: Path) -> list[Path]:
    """Download each named built-in model into ``cache_dir`` and verify it landed.

    Uses cellpose's own ``cache_model_path``, which writes ``MODEL_DIR/<name>``.
    ``MODEL_DIR`` is fixed when ``cellpose.models`` is first imported, so the
    caller must set ``CELLPOSE_LOCAL_MODELS_PATH`` before anything imports it;
    a mismatch raises instead of filling ``~/.cellpose/models``. (Instantiating
    ``CellposeModel(model_type=name)`` instead, as this script used to, loads
    cpsam_v2 for every name in Cellpose 4, and ``pretrained_model="cpdino"``
    silently does the same when ``dinov3`` is not installed.)
    """
    from cellpose import models

    model_dir = Path(models.MODEL_DIR)
    if model_dir.resolve() != cache_dir.resolve():
        raise RuntimeError(
            f"cellpose.models.MODEL_DIR is {model_dir}, not {cache_dir}: cellpose was imported "
            f"before CELLPOSE_LOCAL_MODELS_PATH was set, so the weights would not land in the cache."
        )
    for name in names:
        logger.info("Caching cellpose model '%s' into %s", name, cache_dir)
        models.cache_model_path(name)
    missing = missing_models(names, cache_dir)
    if missing:
        raise RuntimeError(f"Cellpose model file(s) missing or empty after download in {cache_dir}: {missing}")
    return [cache_dir / name for name in names]


def main() -> int:
    parser = argparse.ArgumentParser(description="Pre-download Cellpose built-in models into the local cache.")
    parser.add_argument(
        "--cache-dir",
        default=None,
        help="Target cache dir (default: $CELLPOSE_LOCAL_MODELS_PATH or ~/.cellpose/models).",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Subset of built-in model names to cache (default: all).",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")

    # Point cellpose at the cache BEFORE model_names_to_cache: it imports
    # cellpose.models, which reads CELLPOSE_LOCAL_MODELS_PATH once at import.
    cache_dir = resolve_cache_dir(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ["CELLPOSE_LOCAL_MODELS_PATH"] = str(cache_dir)
    names = model_names_to_cache(args.models)
    cache_models(names, cache_dir)
    logger.info("Cached %d model(s) into %s: %s", len(names), cache_dir, ", ".join(names))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
