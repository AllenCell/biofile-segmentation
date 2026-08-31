"""
Filter training slices by BFS classification results.

Uses a project's per-object classification predictions
(``project/classification/predictions.csv``) to skip or preferentially sample 2D
slices based on the phenotype classes present. Rules are simple ``class OP threshold``
strings (e.g. ``"apoptosis>3"``) evaluated against per-slice class counts:

- **skip rules**: drop a slice if any rule is satisfied (too many of a class).
- **boost rules**: mark a slice as *priority* so it is sampled first when capping the
  number of slices per volume (used to over-represent rare phenotypes like mitosis).

This module is intentionally light (pandas + re only, no cellpose) so it can be unit
tested without a GPU.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from bfs2.utils.logging_setup import get_logger

logger = get_logger(__name__)

# Mirrors extract_timepoint_from_filename in bfs2/segmentation/orchestrator.py
# (kept local so this light module avoids importing the cellpose-heavy orchestrator).
_TIMEPOINT_RE = re.compile(r"(?<![A-Za-z])T(\d+)", re.IGNORECASE)

# Longest operators first so ">=" is matched before ">".
_OPS = ("<=", ">=", "==", "<", ">")
_OP_FUNCS = {
    ">": lambda a, b: a > b,
    ">=": lambda a, b: a >= b,
    "<": lambda a, b: a < b,
    "<=": lambda a, b: a <= b,
    "==": lambda a, b: a == b,
}


@dataclass(frozen=True)
class ClassRule:
    """A ``class OP threshold`` rule evaluated against per-slice class counts."""

    class_name: str
    op: str
    threshold: int

    def is_satisfied(self, counts: Counter) -> bool:
        """True if the count of ``class_name`` satisfies the rule."""
        return _OP_FUNCS[self.op](counts.get(self.class_name.lower(), 0), self.threshold)


def parse_class_rule(spec: str) -> ClassRule:
    """Parse a rule string like ``"apoptosis>3"`` or ``"metaphase >= 2"``.

    Raises:
        ValueError: If the spec is malformed or uses an unknown operator.
    """
    text = spec.strip()
    for op in _OPS:
        idx = text.find(op)
        if idx > 0:
            class_name = text[:idx].strip().lower()
            value = text[idx + len(op) :].strip()
            if not class_name:
                break
            try:
                threshold = int(value)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid class rule {spec!r}: threshold {value!r} is not an integer. Expected e.g. 'apoptosis>3'."
                ) from exc
            return ClassRule(class_name=class_name, op=op, threshold=threshold)
    raise ValueError(
        f"Invalid class rule {spec!r}. Expected '<class><op><int>' with op in "
        f"{', '.join(_OPS)}, e.g. 'apoptosis>3' or 'metaphase>=2'."
    )


def parse_class_rules(specs: Iterable[str]) -> list[ClassRule]:
    """Parse a list of rule strings, ignoring blank entries."""
    return [parse_class_rule(s) for s in specs if s and s.strip()]


def extract_timepoint(filename: str) -> int | None:
    """Extract the timepoint integer from a ``T####`` token in a filename."""
    match = _TIMEPOINT_RE.search(filename)
    return int(match.group(1)) if match else None


def discover_predictions_csv(mask_path: Path, max_levels: int = 5) -> Path | None:
    """Walk up from a mask file to find ``classification/predictions.csv``.

    Mirrors the config-discovery walk-up in ``bfs2.api._get_config_csv_path``.
    """
    d = Path(mask_path).parent
    for _ in range(max_levels):
        candidate = d / "classification" / "predictions.csv"
        if candidate.exists():
            return candidate
        parent = d.parent
        if parent == d:
            break
        d = parent
    return None


def load_label_class_map(
    predictions_csv: Path,
    timepoint: int | None = None,
    scene: str | None = None,
    min_confidence: float = 0.0,
) -> dict[int, str]:
    """Build ``{object_id: predicted_class}`` from a predictions CSV.

    Filters by ``timepoint`` and ``scene_id`` when those columns exist; rows below
    ``min_confidence`` (when a ``confidence`` column exists) are dropped. Class names
    are lower-cased for case-insensitive rule matching.
    """
    df = pd.read_csv(predictions_csv)
    if "object_id" not in df.columns or "predicted_class" not in df.columns:
        logger.warning("Predictions CSV %s lacks object_id/predicted_class columns; ignoring.", predictions_csv)
        return {}

    # Filter unconditionally when the key is provided and the column exists. Guarding on
    # nunique()>1 would silently apply a single-timepoint CSV to a mismatched volume.
    if timepoint is not None and "timepoint" in df.columns:
        df = df[df["timepoint"] == timepoint]
    if scene is not None and "scene_id" in df.columns:
        df = df[df["scene_id"].astype(str) == str(scene)]
    if min_confidence > 0.0 and "confidence" in df.columns:
        df = df[df["confidence"] >= min_confidence]

    if df.empty:
        logger.warning(
            "No predictions in %s match timepoint=%s scene=%s (min_confidence=%s); "
            "class filtering disabled for this volume.",
            predictions_csv,
            timepoint,
            scene,
            min_confidence,
        )
        return {}

    return {int(obj): str(cls).lower() for obj, cls in zip(df["object_id"], df["predicted_class"], strict=False)}


def count_classes(labels: Iterable[int], label_class_map: dict[int, str]) -> Counter:
    """Count phenotype classes among the given object labels."""
    counts: Counter = Counter()
    for label in labels:
        cls = label_class_map.get(int(label))
        if cls is not None:
            counts[cls] += 1
    return counts


def matches_any(counts: Counter, rules: list[ClassRule]) -> bool:
    """True if any rule is satisfied by the class counts."""
    return any(rule.is_satisfied(counts) for rule in rules)


_SCENE_NUM_RE = re.compile(r"(S\d+)")


def _scene_num(name: object) -> str:
    """Extract the scene number token (e.g. ``S0``) from a scene_id or volume name."""
    m = _SCENE_NUM_RE.search(str(name))
    return m.group(1) if m else str(name)


def _volume_scene_id(name: object) -> str:
    """Strip a per-object eval ``volume`` back to its predictions ``scene_id``.

    A ``volume`` is the scene folder name plus the timepoint (and sometimes channel) suffix
    the eval table carries and ``scene_id`` does not -- e.g.
    ``004_3500008811_20260623_B2_4_S0_T0001`` -> ``004_3500008811_20260623_B2_4_S0``.
    """
    return re.sub(r"(?:_C\d+)?(?:_T\d+)+$", "", str(name))


@dataclass(frozen=True, slots=True)
class ObjectClassLut:
    """``{(scene_key, object_id): predicted_class}`` plus the lookup order it was built for.

    The builder emits TWO kinds of scene key -- the full ``scene_id`` and, only for tokens
    owning exactly one scene, the bare ``S<n>`` token. Which order a caller tries them in is
    therefore not a free choice: token-first collapses every scene of a one-scene-per-file
    dataset onto ``S0`` and silently mislabels most of the table. That rule lived in the
    consumer, one module away from the builder that makes it true; :meth:`lookup` is the single
    place it is now expressed.

    Truthiness and ``len()`` behave like the mapping this replaced, so callers testing
    ``lut or None`` keep working.
    """

    entries: Mapping[tuple[str, int], str]

    def __len__(self) -> int:
        return len(self.entries)

    def __bool__(self) -> bool:
        return bool(self.entries)

    def lookup(self, volume: object, object_id: int) -> str:
        """Class for an object in ``volume``, or ``""`` when it is not in the table.

        Full scene id first (recovered from ``volume`` by stripping the trailing
        ``_C<n>``/``_T<n>``), then the scene-NUMBER token as a fallback for eval tables whose
        ``volume`` carries a dataset-dir prefix the predictions ``scene_id`` lacks.
        """
        oid = int(object_id)
        hit = self.entries.get((_volume_scene_id(volume), oid))
        if hit:
            return hit
        return self.entries.get((_scene_num(volume), oid), "")

    @classmethod
    def coerce(cls, value: ObjectClassLut | Mapping[tuple[str, int], str] | None) -> ObjectClassLut:
        """Accept an existing result or a raw mapping (callers and tests build literals)."""
        # isinstance against `cls` does not narrow the union for mypy; name the class.
        if isinstance(value, ObjectClassLut):
            return value
        return cls(entries=dict(value) if value else {})


def load_object_class_lut(predictions_csv, min_confidence: float = 0.0) -> ObjectClassLut:
    """Build ``{(scene_key, object_id): predicted_class}`` from a BFS predictions CSV.

    Keyed on the FULL ``scene_id`` plus object id. Object ids are scene-local, so the scene
    key carries the join; :func:`apply_object_classes` recovers it from a ``volume`` by
    stripping the trailing ``_C<n>``/``_T<n>`` suffix (:func:`_volume_scene_id`).

    A scene-NUMBER (``S<n>``) key is also emitted, but only for tokens that identify exactly
    one scene, as a fallback for eval tables whose ``volume`` carries a dataset-dir prefix
    that the predictions ``scene_id`` lacks. Keying on the token alone is NOT safe in general:
    one scene per file (each well its own file, every scene named ``S0``) makes every scene
    collide on ``S0``, and the surviving entry wins -- which silently mislabelled ~85% of the
    rows of an 18-scene, 8368-object table before this was keyed on the full scene_id.

    Rows below ``min_confidence`` are dropped when a ``confidence`` column exists. Classes
    are lower-cased.
    """
    import pandas as pd

    df = pd.read_csv(predictions_csv)
    if "object_id" not in df.columns or "predicted_class" not in df.columns or "scene_id" not in df.columns:
        logger.warning("Predictions CSV %s lacks scene_id/object_id/predicted_class; ignoring.", predictions_csv)
        return ObjectClassLut(entries={})
    if min_confidence > 0.0 and "confidence" in df.columns:
        df = df[df["confidence"] >= min_confidence]

    scenes = {str(s) for s in df["scene_id"]}
    # Only tokens owned by a single scene may serve as a fallback key.
    token_owners: dict[str, set[str]] = {}
    for s in scenes:
        token_owners.setdefault(_scene_num(s), set()).add(s)
    unique_tokens = {t for t, owners in token_owners.items() if len(owners) == 1}
    if len(scenes) > 1 and not unique_tokens:
        logger.debug(
            "Predictions %s: all %d scenes share one scene-number token; joining on full scene_id only.",
            predictions_csv,
            len(scenes),
        )

    lut: dict[tuple[str, int], str] = {}
    for s, o, c in zip(df["scene_id"], df["object_id"], df["predicted_class"], strict=False):
        cls = str(c).lower()
        lut[(str(s), int(o))] = cls
        tok = _scene_num(s)
        if tok in unique_tokens:
            lut[(tok, int(o))] = cls
    return ObjectClassLut(entries=lut)


def apply_object_classes(df, class_lut: ObjectClassLut | Mapping[tuple[str, int], str], skip_classes=None):
    """Add a ``gt_class`` column to a per-object table and optionally drop skipped classes.

    ``df`` must carry ``volume`` and ``gt_label``. The full scene id recovered from ``volume``
    (:func:`_volume_scene_id`) is tried first, then the scene-NUMBER token as a fallback for
    volumes carrying a dataset-dir prefix the predictions ``scene_id`` lacks. Trying the token
    first would collapse every scene of a one-scene-per-file dataset onto ``S0``. Missing
    lookups yield an empty string. When ``skip_classes`` is given, rows in those classes (e.g.
    ``{"apoptotic"}``) are removed so they are excluded from downstream accuracy / IoU / CNR
    aggregation. Pure DataFrame transform (no I/O).
    """
    if df is None or len(df) == 0:
        return df
    df = df.copy()
    lut = ObjectClassLut.coerce(class_lut)
    df["gt_class"] = [lut.lookup(v, g) for v, g in zip(df["volume"], df["gt_label"], strict=False)]
    if skip_classes:
        skip = {s.lower() for s in skip_classes}
        df = df[~df["gt_class"].isin(skip)].reset_index(drop=True)
    return df
