"""Resolve user-supplied scene selection (names + indices) to scene indices.

Used by ``bfs run`` to translate a comma-separated ``--selected`` argument into
the integer indices that downstream filelist generation needs.
"""

from __future__ import annotations

from collections.abc import Iterable


class SceneSelectionError(ValueError):
    """Raised when ``--selected`` references unknown scene names/indices."""


_ALL_TOKENS = frozenset(("", "all", "*"))


def _split_tokens(value: str) -> list[str]:
    return [tok.strip() for tok in value.split(",") if tok.strip()]


def _normalize_input(selected: str | Iterable[str | int] | None) -> list[str] | None:
    """Return a list of raw string tokens, or ``None`` for select-all."""
    if selected is None:
        return None
    if isinstance(selected, str):
        stripped = selected.strip()
        if stripped.lower() in _ALL_TOKENS:
            return None
        return _split_tokens(stripped)
    tokens: list[str] = []
    for item in selected:
        if isinstance(item, int):
            tokens.append(str(item))
        else:
            stripped = str(item).strip()
            if stripped:
                tokens.append(stripped)
    if not tokens:
        return None
    return tokens


def resolve_selected_scenes(
    selected: str | Iterable[str | int] | None,
    *,
    n_scenes: int,
    scene_names: list[str],
) -> list[int]:
    """Convert a user --selected spec into a sorted unique list of scene indices.

    Accepts: None, "", "all" (=> all scenes); "0,2,5"; "D9_1,E10_1"; mixed forms;
    Python list of strings/ints. Whitespace tolerated, duplicates collapsed.

    Raises
    ------
    SceneSelectionError
        Unknown name, out-of-range index, negative index, or empty resolved list.
    """
    if n_scenes <= 0:
        raise SceneSelectionError(f"n_scenes must be positive (got {n_scenes})")

    tokens = _normalize_input(selected)
    if tokens is None:
        return list(range(n_scenes))

    name_to_index = {name: idx for idx, name in enumerate(scene_names)}
    indices: set[int] = set()
    unresolved: list[str] = []

    for token in tokens:
        try:
            idx = int(token)
        except ValueError:
            if token in name_to_index:
                indices.add(name_to_index[token])
            else:
                unresolved.append(token)
            continue
        if idx < 0:
            raise SceneSelectionError(f"Scene index must be non-negative (got {idx}). Valid range: 0-{n_scenes - 1}")
        if idx >= n_scenes:
            raise SceneSelectionError(
                f"Scene index {idx} out of range. Valid range: 0-{n_scenes - 1} (file has {n_scenes} scenes)"
            )
        indices.add(idx)

    if unresolved:
        names_preview = ", ".join(scene_names[:10])
        suffix = "..." if len(scene_names) > 10 else ""
        raise SceneSelectionError(
            f"Unknown scene name(s): {unresolved}. "
            f"Valid scene names: [{names_preview}{suffix}]. "
            f"Or pass 0-based indices in 0-{n_scenes - 1}."
        )

    if not indices:
        raise SceneSelectionError("Resolved scene selection is empty. Pass scene names, indices, or 'all'.")

    return sorted(indices)
