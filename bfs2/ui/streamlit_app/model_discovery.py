"""Discovery helpers for bundled Cellpose and classification models.

Mirrors the label-free convention (``models/labelfree/{variant}/{nuclei|cell}/``)
so multiple training runs can coexist in one bundle. Two Cellpose layouts are
supported and auto-detected:

* **Variant layout** (recommended for >1 training run):
  ``<cellpose_model_dir>/{variant}/{nuclei|cell}/{model_name}/...``
* **Flat layout** (what the first PR on this branch shipped):
  ``<cellpose_model_dir>/{nuclei|cell}/{model_name}/...``

Classification models live as ``.pkl`` files directly under
``<classification_model_dir>/``, or nested one level deep as
``<classification_model_dir>/{name}/classifier.pkl`` or
``<classification_model_dir>/{name}/*.pkl``.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Literal

import streamlit as st

from bfs2.classification.model_paths import resolve_classification_model as _resolve_classification_model
from bfs2.classification.model_paths import resolve_classification_root

# Canonical home is the headless training layer so CLI/sweep can list the built-in
# models without importing Streamlit; re-exported here for existing UI callers.
from bfs2.training.trainer import (  # noqa: F401  (_BUILTIN_MODEL_NAMES_FALLBACK is re-exported)
    _BUILTIN_MODEL_NAMES_FALLBACK,
    builtin_cellpose_model_names,
)

logger = logging.getLogger(__name__)

Role = Literal["nuclei", "cell"]

BUILTIN_DEFAULTS: dict[Role, str] = {
    "nuclei": "cpsam",
    "cell": "cpsam",
}


def add_builtin_model_options(
    options: list[tuple[str, str]],
) -> list[tuple[str, str]]:
    """Insert one selectbox option per built-in cellpose model.

    ``options`` is the output of :func:`list_cellpose_models` — its first entry
    is the ``("(built-in {role}: cpsam)", "")`` default sentinel, followed by
    any bundled custom models. The built-in name options are inserted right
    after the sentinel (so the empty-string default stays first and bundled
    models keep trailing). Each option's stored value is the bare model name so
    the orchestrator passes it through as ``model_type=`` (see
    ``_resolve_model_path``).
    """
    builtin_options = [(f"built-in: {name}", name) for name in builtin_cellpose_model_names()]
    return [options[0], *builtin_options, *options[1:]] if options else builtin_options


#: Sentinel option value shown when the user hasn't picked a variant (and used
#: by flat-layout fallback so the selectbox always has a consistent value).
FLAT_VARIANT = ""
FLAT_VARIANT_LABEL = "(flat / no variant)"


def _resolve_models_root(models_dir: str | Path) -> Path:
    """Resolve a configured model dir to an absolute path.

    Relative paths resolve from the current working directory, matching how
    ``label_free_model_dir`` is consumed in ``label_free_prediction.py``.
    When ``BFS2_MODELS_DIR`` is set (Docker/Beaker mount), a relative path
    starting with ``models/`` is rebased onto that root so the container
    picks up the mounted bundle without needing every config to be rewritten.
    """
    raw = str(models_dir) if models_dir else ""
    # CSV configs round-trip through Windows and can arrive as ``models\segmentation_models``.
    # Normalize to forward slashes so the ``models/`` rebase and Path resolution
    # behave consistently on Linux/macOS (Path already accepts either on Windows).
    normalized = raw.replace("\\", "/")
    path = Path(normalized) if normalized else Path()

    env_root = os.environ.get("BFS2_MODELS_DIR", "").strip()
    if env_root and not path.is_absolute() and normalized.lower().startswith("models/"):
        remainder = normalized[len("models/") :]
        resolved = Path(env_root) / remainder if remainder else Path(env_root)
    elif not path.is_absolute():
        resolved = Path.cwd() / path
    else:
        resolved = path
    return _apply_legacy_cellpose_alias(resolved)


#: The Cellpose tree was renamed ``cellpose`` -> ``segmentation_models`` (commit
#: 62d0ec30). Bundles built before that — and the installer/Docker bundles users
#: still carry — ship the tree under the old name.
_CANONICAL_CELLPOSE_DIRNAME = "segmentation_models"
_LEGACY_CELLPOSE_DIRNAME = "cellpose"


def _apply_legacy_cellpose_alias(resolved: Path) -> Path:
    """Fall back to a legacy ``cellpose/`` folder when ``segmentation_models/`` is absent.

    Only kicks in when the configured dir is the canonical
    ``segmentation_models`` name, that folder does not exist, and a sibling
    ``cellpose`` folder does. The fallback is logged at WARNING so it is never
    silent — a stale bundle surfaces loudly rather than corrupting discovery.
    """
    if resolved.name != _CANONICAL_CELLPOSE_DIRNAME or resolved.exists():
        return resolved
    legacy = resolved.with_name(_LEGACY_CELLPOSE_DIRNAME)
    if legacy.is_dir():
        logger.warning(
            "Cellpose models not found at %s, falling back to legacy folder %s. "
            "Rename it to '%s' (or set cellpose_model_dir) to silence this warning.",
            resolved,
            legacy,
            _CANONICAL_CELLPOSE_DIRNAME,
        )
        return legacy
    return resolved


def _looks_like_model_entry(entry: Path) -> bool:
    """Return True if ``entry`` resembles a Cellpose model folder or file."""
    if entry.name.startswith("."):
        return False
    if entry.is_file():
        return True
    # A model folder either contains a weights file directly or has one
    # nested — Cellpose stores models as a dir with a same-named inner file.
    if not entry.is_dir():
        return False
    try:
        for child in entry.iterdir():
            if child.is_file() and not child.name.startswith("."):
                return True
    except PermissionError:
        return False
    return False


_WEIGHTS_SUFFIXES: frozenset[str] = frozenset({".pt", ".pth", ".bin", ".safetensors", ".ckpt", ""})


def _resolve_model_weights_file(entry: Path) -> Path:
    """Return the weights-file path for a discovered model entry.

    Cellpose's custom-model layout nests the weights file inside a
    wrapping folder (``<role>/<model_name>/<weights_file>``). Recording
    the folder path in ``parameter.csv`` is ambiguous — a later folder
    edit can silently change which file Cellpose loads.

    Selection prefers, in order:

    1. A file whose stem equals ``entry.name`` (the canonical Cellpose
       layout — ``<folder>/<folder>``).
    2. A file with a known weights-file extension (``.pt``, ``.pth``,
       ``.bin``, ``.safetensors``, ``.ckpt``) or no extension at all
       (matching Cellpose's extensionless default).
    3. Fallback: the folder itself, so README/config sidecars never get
       persisted to ``parameter.csv`` as a model weights path.
    """
    if entry.is_file():
        return entry.resolve()
    try:
        children = [c for c in entry.iterdir() if c.is_file() and not c.name.startswith(".")]
    except PermissionError:
        return entry.resolve()
    if not children:
        return entry.resolve()
    stem_matches = [c for c in children if c.stem == entry.name]
    if stem_matches:
        stem_matches.sort(key=lambda p: p.name.lower())
        return stem_matches[0].resolve()
    candidates = [c for c in children if c.suffix.lower() in _WEIGHTS_SUFFIXES]
    if not candidates:
        return entry.resolve()
    candidates.sort(key=lambda p: p.name.lower())
    return candidates[0].resolve()


@st.cache_data(ttl=10, show_spinner=False)
def discover_cellpose_variants(cellpose_model_dir: str | Path) -> list[str]:
    """Return sorted variant names under ``cellpose_model_dir``.

    A variant is any subdirectory of ``cellpose_model_dir`` that itself contains
    a ``nuclei/`` or ``cell/`` child with at least one model-shaped entry. The
    top-level ``nuclei/`` and ``cell/`` directories are *not* variants — those
    indicate the flat layout.

    Cached for 10s so widget reruns don't re-walk the bundle every time the
    user toggles an unrelated control on the Segment page.
    """
    root = _resolve_models_root(cellpose_model_dir)
    if not root.is_dir():
        return []

    variants: list[str] = []
    for candidate in sorted(root.iterdir(), key=lambda p: p.name.lower()):
        if not candidate.is_dir() or candidate.name.startswith("."):
            continue
        if candidate.name.lower() in {"nuclei", "cell"}:
            continue
        for role in ("nuclei", "cell"):
            role_dir = candidate / role
            if not role_dir.is_dir():
                continue
            if any(_looks_like_model_entry(e) for e in role_dir.iterdir()):
                variants.append(candidate.name)
                break
    return variants


@st.cache_data(ttl=10, show_spinner=False)
def list_cellpose_models(
    role: Role,
    cellpose_model_dir: str | Path,
    variant: str = "",
) -> list[tuple[str, str]]:
    """Return ``(display_label, stored_value)`` pairs for selectbox options.

    The first entry is always the built-in default mapped to ``""`` so the
    orchestrator falls back to Cellpose's bundled model. Remaining entries
    enumerate each model folder or file under the resolved role directory,
    which depends on ``variant``:

    * Non-empty variant → ``<dir>/<variant>/<role>/``
    * Empty variant → ``<dir>/<role>/`` (flat layout)

    Hidden entries (``.ds_store`` etc.) are skipped.

    Cached for 10s so toggling unrelated Segment-page controls doesn't
    re-walk the bundle on every rerun (each call resolves weights for every
    model folder, which dominated page-toggle latency on large bundles).
    """
    builtin_label = f"(built-in {role}: {BUILTIN_DEFAULTS[role]})"
    options: list[tuple[str, str]] = [(builtin_label, "")]

    base = _resolve_models_root(cellpose_model_dir)
    role_dir = (base / variant / role) if variant else (base / role)
    if not role_dir.is_dir():
        # Cached + downgraded to info: the UI already surfaces this state as a
        # caption ("No bundled <role> models found under ..."), and a WARNING
        # repeating on every rerun was visible to users as console noise.
        logger.info(
            "No bundled %s models discovered: %s does not exist. "
            "Configure cellpose_model_dir in processing_parameters.csv or drop "
            "models under <cellpose_model_dir>/%s/.",
            role,
            role_dir,
            role,
        )
        return options

    for entry in sorted(role_dir.iterdir(), key=lambda p: p.name.lower()):
        if entry.name.startswith("."):
            continue
        weights = _resolve_model_weights_file(entry)
        options.append((f"{role}: {weights.name}", str(weights)))

    return options


@st.cache_data(ttl=10, show_spinner=False)
def list_cellpose_variant_options(cellpose_model_dir: str | Path) -> list[tuple[str, str]]:
    """Return variant-selector options including the flat-layout sentinel.

    Always prepends ``(FLAT_VARIANT_LABEL, "")`` so the UI has a consistent
    default when no variant folders exist.

    Cached for 10s; transitively benefits from
    :func:`discover_cellpose_variants`'s cache too.
    """
    options: list[tuple[str, str]] = [(FLAT_VARIANT_LABEL, FLAT_VARIANT)]
    for name in discover_cellpose_variants(cellpose_model_dir):
        options.append((name, name))
    return options


@st.cache_data(ttl=10, show_spinner=False)
def list_classification_models(
    classification_model_dir: str | Path,
) -> list[tuple[str, str]]:
    """Return ``(display_label, stored_value)`` pairs for classification models.

    Scans top-level ``*.pkl`` files and one-level-deep folders: ``<name>/classifier.pkl``
    is listed as ``<name>``, and every other ``*.pkl`` in a folder as
    ``<name>/<stem>`` (a project's ``models/`` copied in, holding the
    ``random_forest_classifier_<timestamp>.pkl`` files the Classification page saves).
    ``classifiers/`` is accepted in place of ``classification/``. Always
    includes a leading ``"(no bundled classifier)"`` mapped to ``""`` so the
    selector has a safe default; headless runs with no classifier selected
    fall through to whatever absolute path the caller specified.

    Cached for 10s so the Classification page's Trained Model selector
    doesn't re-iterate the bundle on every widget rerun.
    """
    options: list[tuple[str, str]] = [("(no bundled classifier)", "")]

    root = resolve_classification_root(classification_model_dir)
    if not root.is_dir():
        return options

    for entry in sorted(root.iterdir(), key=lambda p: p.name.lower()):
        if entry.name.startswith("."):
            continue
        if entry.is_file() and entry.suffix.lower() == ".pkl":
            options.append((entry.stem, str(entry.resolve())))
            continue
        if entry.is_dir():
            nested = entry / "classifier.pkl"
            if nested.is_file():
                options.append((entry.name, str(nested.resolve())))
            for pkl in sorted(entry.glob("*.pkl"), key=lambda p: p.name.lower()):
                if pkl.name != "classifier.pkl" and not pkl.name.startswith("."):
                    options.append((f"{entry.name}/{pkl.stem}", str(pkl.resolve())))
    return options


def resolve_classification_model(
    name_or_path: str,
    classification_model_dir: str | Path,
) -> Path:
    """Re-export for UI callers; single implementation lives in classification.model_paths."""
    return _resolve_classification_model(name_or_path, classification_model_dir)


def ensure_option_for_value(
    options: list[tuple[str, str]],
    current_value: str,
) -> list[tuple[str, str]]:
    """Append a ``(legacy custom, current_value)`` option if needed.

    Prevents selectbox crashes when the CSV still holds an old absolute path
    (e.g. from a pre-installer install) that is not under the bundled models
    folder. Matches the CLAUDE.md guidance on stale Streamlit widget state.
    """
    if not current_value:
        return options
    if any(value == current_value for _, value in options):
        return options
    return [*options, (f"custom: {current_value}", current_value)]


def build_classification_model_options(
    local_files: list[Path],
    bundled: list[tuple[str, str]],
    *,
    saved_value: str = "",
    session_value: str = "",
) -> list[tuple[str, str]]:
    """Build ``(display_label, stored_value)`` options for the Trained Model selector.

    ``local_files`` are project-local ``.pkl``/``.joblib`` models, ``bundled`` is the
    output of :func:`list_classification_models` (its empty-path sentinel is dropped).

    Both ``saved_value`` (the CSV's ``cls_model_file``) and ``session_value`` (a path
    the user just typed into the selector) are appended as custom entries when they
    aren't discovered on disk. Keeping the typed value in the list is what lets the
    selector accept a brand-new path: the page drops widget state that isn't a valid
    option, so an absent typed value would snap the widget back to the CSV path.

    Values are unique: pointing ``classification_model_dir`` at the project's own
    ``models/`` folder would otherwise list a model twice, and the page's
    value -> label mapping would keep only the last label.
    """
    options: list[tuple[str, str]] = [(f.name, str(f)) for f in local_files]
    seen = {value for _, value in options}
    for label, path in bundled:
        if path and path not in seen:
            options.append((f"[bundled] {label}", path))
            seen.add(path)
    options = ensure_option_for_value(options, saved_value)
    return ensure_option_for_value(options, session_value)


CLASSIFICATION_MODEL_SUFFIXES = frozenset({".pkl", ".joblib"})


def classification_model_error(model_path: Path | None) -> str | None:
    """Return an actionable error for an unusable Trained Model selection, else ``None``.

    The selector accepts free-text paths, so the value reaching prediction can be a
    folder, a missing file, or a file the classifier loader cannot read. Checking
    here turns those into a specific message instead of an unpickling traceback.
    """
    if model_path is None:
        return "No model selected. Pick a trained model or type the path to a .pkl file."
    if model_path.is_dir():
        return f"{model_path} is a folder, not a model file. Type the path to a .pkl file inside it."
    if not model_path.is_file():
        return f"Model file not found: {model_path}. Check the path, or pick a discovered model."
    if model_path.suffix.lower() not in CLASSIFICATION_MODEL_SUFFIXES:
        expected = ", ".join(sorted(CLASSIFICATION_MODEL_SUFFIXES))
        return f"Unsupported model file: {model_path}. Expected one of: {expected}."
    return None
