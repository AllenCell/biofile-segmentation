#!/usr/bin/env python
"""Pre-download Cellpose's built-in models into the local cache.

Built-in cellpose models (``cpsam``, ``cpsam_v2``, ``cpdino``, ``cpdino-vitb``)
are fetched from HuggingFace on first use and stored in
``CELLPOSE_LOCAL_MODELS_PATH`` (else ``~/.cellpose/models``). Running this at
install/build time bakes the weights into the image/install so the app works
offline and avoids a slow first segmentation.

Usage:
    python scripts/cache_cellpose_models.py                         # all built-ins → default cache
    python scripts/cache_cellpose_models.py --cache-dir /app/models/cellpose_cache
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


def cache_models(names: list[str], cache_dir: Path, gpu: bool = False) -> list[Path]:  # pragma: no cover - network/GPU
    """Download each named built-in model into ``cache_dir``.

    Points cellpose at ``cache_dir`` via ``CELLPOSE_LOCAL_MODELS_PATH`` (it must
    be set before cellpose is imported), then instantiates each model so
    cellpose fetches the weights from HuggingFace into the cache.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ["CELLPOSE_LOCAL_MODELS_PATH"] = str(cache_dir)

    from cellpose import models

    cached: list[Path] = []
    for name in names:
        logger.info("Caching cellpose model '%s' into %s", name, cache_dir)
        models.CellposeModel(model_type=name, gpu=gpu)
        cached.append(cache_dir / name)
    return cached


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
    parser.add_argument(
        "--gpu",
        dest="gpu",
        action="store_true",
        help="Load models on GPU while caching (default: CPU, download only).",
    )
    parser.add_argument("--no-gpu", dest="gpu", action="store_false")
    parser.set_defaults(gpu=False)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")

    names = model_names_to_cache(args.models)
    cache_dir = resolve_cache_dir(args.cache_dir)
    cache_models(names, cache_dir, gpu=args.gpu)  # pragma: no cover - network/GPU
    logger.info("Cached %d model(s) into %s", len(names), cache_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
