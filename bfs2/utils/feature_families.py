"""The feature-family grammar: which columns ``gpu``, ``cp``, ``emb``, ``emb:<model>`` and unions name.

Pure string functions, kept here so ``bfs2.types`` can validate a request's families without importing
``bfs2.classification`` (``tach.toml`` lets both depend only on ``bfs2.utils``). The classifier's loaders,
the GUI picker, the ``bfs batch`` adapter and the classifier benchmark all read this one vocabulary.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

FEATURE_FAMILIES = ("gpu", "cp", "emb")
"""Column-name prefixes a classifier can be restricted to (``bfs2.features`` writes ``gpu_*``,
CellProfiler ``cp_*``, the embedding phase ``emb_<model>_<i>``)."""


def parse_feature_families(value: str | Sequence[str] | None) -> list[str]:
    """``"gpu, emb:celldino3d"`` (or a list, or a ``+``-joined union) -> family names; blank -> []."""
    if value is None:
        return []
    text = value if isinstance(value, str) else ",".join(str(v) for v in value)
    return [part.strip() for part in re.split(r"[,+]", text) if part.strip()]


def feature_family_columns(columns: Sequence[str], family: str) -> list[str]:
    """The columns of one family, in table order.

    ``gpu``/``cp``/``emb`` are the ``gpu_``/``cp_``/``emb_`` prefixes, ``emb:<model>`` one model's
    ``emb_<model>_<i>`` columns, ``all`` every column. Anything else is a ``ValueError``.
    """
    if family == "all":
        return list(columns)
    if family in FEATURE_FAMILIES:
        return [c for c in columns if c.startswith(f"{family}_")]
    if family.startswith("emb:") and family[4:].strip():
        pattern = re.compile(rf"^emb_{re.escape(family[4:].strip())}_\d+$")
        return [c for c in columns if pattern.match(c)]
    raise ValueError(
        f"Unknown feature family {family!r}. Use gpu, cp, emb, emb:<model> or all, joined with ',' or '+'."
    )


def validate_feature_families(value: str | Sequence[str] | None) -> list[str]:
    """The family names in ``value``, or a ``ValueError`` for a name the grammar does not know.

    For request construction, where no table is open yet: ``gpu``, ``cp``, ``emb``, ``all`` and
    ``emb:<model>`` are the whole vocabulary.
    """
    names = parse_feature_families(value)
    for name in names:
        feature_family_columns([], name)  # raises for an unknown name; an empty table matches nothing
    return names


def select_feature_families(columns: Sequence[str], families: str | Sequence[str] | None) -> list[str]:
    """Columns in the union of ``families``, in table order; an empty selection keeps every column.

    Raises ``ValueError`` when a named family matches nothing, listing the families the table holds,
    so a classifier asked for ``emb`` on a table without embeddings refuses instead of training on
    zero columns.
    """
    names = parse_feature_families(families)
    if not names:
        return list(columns)
    wanted: set[str] = set()
    for name in names:
        matched = feature_family_columns(columns, name)
        if not matched:
            present = sorted({c.split("_", 1)[0] for c in columns if "_" in c})
            models = embedding_model_families(columns)
            raise ValueError(
                f"Feature family {name!r} matches no feature column. Families present: {present or 'none'}"
                + (f"; embedding models: {', '.join(models)}." if models else ".")
            )
        wanted.update(matched)
    return [c for c in columns if c in wanted]


def embedding_model_families(columns: Sequence[str]) -> list[str]:
    """``emb:<model>`` for every embedding model with columns in ``columns``, in first-seen order."""
    seen: dict[str, None] = {}
    for column in columns:
        match = re.match(r"^emb_(.+)_\d+$", column)
        if match:
            seen.setdefault(f"emb:{match.group(1)}", None)
    return list(seen)
