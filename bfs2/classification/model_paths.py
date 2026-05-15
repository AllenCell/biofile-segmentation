"""Path resolution for bundled classification models.

Shared between the CLI/headless batch runner and the Streamlit UI so both
resolve classifier identifiers against ``classification_model_dir`` the same
way.
"""

from __future__ import annotations

import os
from pathlib import Path


def _resolve_root(classification_model_dir: str | Path) -> Path:
    """Resolve a configured model dir, honoring the ``BFS2_MODELS_DIR`` env.

    A relative path that starts with ``models/`` (the CSV default convention)
    is rebased onto ``$BFS2_MODELS_DIR`` when that env var is set — so a
    Docker/Beaker runtime mount overrides the repo-local default without the
    caller having to thread an absolute path through every config.
    """
    raw = str(classification_model_dir) if classification_model_dir else ""
    path = Path(raw) if raw else Path()

    env_root = os.environ.get("BFS2_MODELS_DIR", "").strip()
    normalized = raw.replace("\\", "/")
    if env_root and not path.is_absolute() and normalized.lower().startswith("models/"):
        remainder = normalized[len("models/") :]
        return Path(env_root) / remainder if remainder else Path(env_root)

    if not path.is_absolute():
        path = Path.cwd() / path
    return path


def resolve_classification_model(
    name_or_path: str,
    classification_model_dir: str | Path,
) -> Path:
    """Resolve a bare classifier name to an absolute path, or pass paths through.

    Lookup order when ``name_or_path`` has no path separator and isn't already
    ``.pkl``:

    1. ``<dir>/<name>.pkl``
    2. ``<dir>/<name>/classifier.pkl``

    Absolute paths, relative paths with separators, and ``.pkl`` files are
    returned verbatim so callers that already pass full paths keep working.
    """
    raw = name_or_path.strip()
    if not raw:
        raise FileNotFoundError("classification model name/path is empty")

    path = Path(raw)
    has_sep = any(sep in raw for sep in ("/", "\\"))
    if path.is_absolute() or has_sep or path.suffix.lower() == ".pkl":
        return path

    root = _resolve_root(classification_model_dir)
    candidates = [root / f"{raw}.pkl", root / raw / "classifier.pkl"]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    raise FileNotFoundError(
        f"classification model '{raw}' not found under {root}. Looked for: {', '.join(str(c) for c in candidates)}"
    )
