"""Which key does what in the review window.

The class shortcuts come from the annotation template, which was written for the
napari annotator and knows nothing about this window's own keys. Two bindings on
one key is not a cosmetic clash: it silently assigns the wrong class, or flags an
object the reviewer meant to label. So the map is resolved once, up front,
class shortcuts win, and anything displaced is reported rather than dropped.

Pure: no Qt. The window turns the resolved map into key bindings.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from bfs2.visualization.sheet_review import (
    MASK_QC_BAD_MASK,
    MASK_QC_MISSING_NUCLEUS,
    MASK_QC_OK,
    MASK_QC_PARTIAL_NUCLEUS,
)

logger = logging.getLogger(__name__)

# Preferred QC keys, in the order they give way to a class shortcut. Chosen to
# avoid the template defaults (q w g h j k c n u) — but a custom template can
# use anything, so the collision handling below is the real guarantee.
PREFERRED_QC_KEYS: tuple[tuple[str, str], ...] = (
    ("v", MASK_QC_OK),
    ("m", MASK_QC_MISSING_NUCLEUS),
    ("b", MASK_QC_PARTIAL_NUCLEUS),
    ("x", MASK_QC_BAD_MASK),
)

# Fallbacks tried in order when a preferred key is taken. Digits, because a
# template's shortcuts are letters by convention and this window has no tools
# competing for the number row the way napari does.
FALLBACK_QC_KEYS: tuple[str, ...] = ("1", "2", "3", "4", "5", "6", "7", "8", "9")


@dataclass(frozen=True)
class ShortcutMap:
    """Resolved key bindings for one review session."""

    classes: dict[str, str] = field(default_factory=dict)  # key -> class name
    qc: dict[str, str] = field(default_factory=dict)  # key -> mask_qc value
    displaced: tuple[tuple[str, str], ...] = ()  # (wanted key, qc value) that moved
    unbound: tuple[str, ...] = ()  # qc values with no key left at all

    def describe(self) -> str:
        """A line for the status bar, naming anything that moved.

        Reported rather than logged-and-forgotten: a reviewer who expects `x` to
        mean bad_mask and gets nothing needs to be told where it went, or they
        will assume the key is broken.
        """
        parts = [f"{len(self.classes)} class key(s)", f"{len(self.qc)} QC key(s)"]
        if self.displaced:
            moved = ", ".join(f"{qc} moved off '{key}' (taken by a class)" for key, qc in self.displaced)
            parts.append(moved)
        if self.unbound:
            parts.append(f"no key available for: {', '.join(self.unbound)}")
        return "; ".join(parts)


def resolve_shortcuts(class_shortcuts: dict[str, str] | None) -> ShortcutMap:
    """Bind class and QC keys, giving class shortcuts priority.

    ``class_shortcuts`` is ``AnnotationTemplate.shortcuts``: ``{key: class_name}``.
    Classes win because they are what the reviewer presses hundreds of times and
    what already lives in muscle memory from the napari annotator; a QC flag that
    has to move is an inconvenience, a class that silently moves is a wrong label.
    """
    classes = {str(k).strip().lower(): v for k, v in (class_shortcuts or {}).items() if str(k).strip()}
    taken = set(classes)

    qc: dict[str, str] = {}
    displaced: list[tuple[str, str]] = []
    unbound: list[str] = []

    for key, value in PREFERRED_QC_KEYS:
        if key not in taken:
            qc[key] = value
            taken.add(key)
            continue
        replacement = next((k for k in FALLBACK_QC_KEYS if k not in taken), None)
        if replacement is None:
            unbound.append(value)
            logger.warning(f"No key left to bind mask QC value {value!r}")
            continue
        qc[replacement] = value
        taken.add(replacement)
        displaced.append((key, value))
        logger.info(f"Mask QC {value!r} moved from '{key}' to '{replacement}' (taken by a class)")

    return ShortcutMap(classes=classes, qc=qc, displaced=tuple(displaced), unbound=tuple(unbound))
