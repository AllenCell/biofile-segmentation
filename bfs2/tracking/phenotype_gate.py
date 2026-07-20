"""Phenotype-modulated mitosis gates (WS1 Tier 1).

PURE and CuPy-free (import-safe in the CuPy-sensitive training/tracking path). Uses
the mitotic-phenotype classifier as an ORTHOGONAL (volume-independent) signal to
soften or tighten the volume gates in :func:`bfs2.tracking.mitosis_detection.detect_mitosis_by_volume`:

- a parent whose pre-division frames read **mitotic** (prophase..anaphase) →
  ``support`` → *relax* the daughter min-volume + combined-volume band so a real but
  under-segmented daughter is recovered instead of gated out;
- a parent that reads confidently **interphase** → ``contradict`` → *tighten* the band
  to suppress volume-only false-positive "divisions";
- no confident prediction → ``unknown`` → the **exact current gates** (no behavior change).

Opt-in: the tracker only passes ``predictions_by_obj`` when
``mitosis_phenotype_validation`` is enabled, so with the flag off every code path
below is bypassed and behavior is byte-identical.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

MITOTIC_LABELS = frozenset({"prophase", "prometaphase", "metaphase", "anaphase"})
UNCERTAIN_LABELS = frozenset({"uncertain", "unknown", "", "none"})

# (combined_low, combined_high, min_daughter_factor) per phenotype state.
# "unknown" reproduces the hardcoded gates in detect_mitosis_by_volume EXACTLY
# (0.8/1.3 combined band, 0.15 min-daughter) so a missing/low-confidence prediction
# never changes a division call.
_GATE_BOUNDS: dict[str, tuple[float, float, float]] = {
    "support": (0.55, 1.45, 0.05),
    "unknown": (0.80, 1.30, 0.15),
    "contradict": (0.90, 1.15, 0.30),
}


def gate_bounds(state: str) -> tuple[float, float, float]:
    """Return ``(combined_low, combined_high, min_daughter_factor)`` for a verdict.

    For ``detect_mitosis_by_volume`` (normal-volume based).
    """
    return _GATE_BOUNDS.get(state, _GATE_BOUNDS["unknown"])


# The cost-based mitosis path (``swap_if_better``) uses a wider default combined-
# volume band (0.60–1.40 × the parent's pre-division volume). "unknown" reproduces
# that default EXACTLY so a missing/low-confidence prediction is a strict no-op.
_SWAP_COMBINED_BANDS: dict[str, tuple[float, float]] = {
    "support": (0.45, 1.55),
    "unknown": (0.60, 1.40),
    "contradict": (0.75, 1.25),
}


def swap_combined_band(state: str) -> tuple[float, float]:
    """Return ``(combined_low, combined_high)`` for the cost-based mitosis path."""
    return _SWAP_COMBINED_BANDS.get(state, _SWAP_COMBINED_BANDS["unknown"])


def parent_phenotype_state(
    parent_track: Sequence[Any],
    predictions_by_obj: dict[tuple[int, int], tuple[str, float]] | None,
    *,
    window: int = 3,
    min_confidence: float = 0.5,
    mitotic_labels: frozenset[str] = MITOTIC_LABELS,
    uncertain_labels: frozenset[str] = UNCERTAIN_LABELS,
) -> str:
    """Classify a candidate parent's phenotype over its last ``window`` frames.

    ``parent_track`` is the parent's list of ``Nucleus`` (each with ``.timepoint`` and
    ``.label_id``); ``predictions_by_obj`` maps ``(timepoint, label_id) -> (label,
    confidence)``. Labels below ``min_confidence`` or in ``uncertain_labels`` are
    ignored. Returns ``"support"`` / ``"contradict"`` / ``"unknown"`` (see module doc).
    Returns ``"unknown"`` whenever predictions are absent — a strict no-op signal.
    """
    if not predictions_by_obj:
        return "unknown"
    recent = sorted(parent_track, key=lambda n: n.timepoint)[-max(1, window) :]
    labels: list[str] = []
    for n in recent:
        pred = predictions_by_obj.get((int(n.timepoint), int(n.label_id)))
        if pred is None:
            continue
        name, conf = pred
        name = str(name).strip().lower()
        # ``not (conf >= min_confidence)`` (rather than ``conf < min_confidence``) so a
        # NaN confidence — a missing/undefined value from the source dataframe — is also
        # gated out, since every comparison against NaN is False.
        if name in uncertain_labels or (conf is not None and not (float(conf) >= min_confidence)):
            continue
        labels.append(name)
    if not labels:
        return "unknown"
    if any(name in mitotic_labels for name in labels):
        return "support"
    if all(name == "interphase" for name in labels):
        return "contradict"
    return "unknown"


def predictions_by_obj_from_dataframe(predictions_df: Any) -> dict[tuple[int, int], tuple[str, float]]:
    """Build the ``(timepoint, object_id) -> (predicted_class, confidence)`` lookup.

    ``predictions_df`` is the classifier predictions table (columns ``object_id``,
    ``timepoint``, ``predicted_class``, and ``confidence``/``class_probability``).
    ``object_id`` is the segmentation mask label id — the same space as ``Nucleus.label_id``.
    Returns ``{}`` when the required columns are absent.
    """
    if predictions_df is None:
        return {}
    cols = set(getattr(predictions_df, "columns", []))
    if not {"object_id", "timepoint", "predicted_class"} <= cols:
        return {}
    conf_col = "confidence" if "confidence" in cols else ("class_probability" if "class_probability" in cols else None)
    out: dict[tuple[int, int], tuple[str, float]] = {}
    for row in predictions_df.itertuples(index=False):
        try:
            key = (int(row.timepoint), int(row.object_id))
            label = str(row.predicted_class)
            conf = float(getattr(row, conf_col)) if conf_col is not None else 1.0
        except (TypeError, ValueError):
            # Skip a malformed row (non-numeric timepoint/object_id/confidence) rather
            # than aborting the whole lookup build.
            continue
        out[key] = (label, conf)
    return out
