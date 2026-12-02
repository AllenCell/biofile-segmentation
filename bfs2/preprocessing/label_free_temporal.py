"""Give a label-free model the brightfield frames around each timepoint.

A single brightfield frame cannot separate two daughter nuclei until cytokinesis completes; the
frames before and after carry the motion that does. ``lf_temporal_context`` = k feeds the model
the 2k+1 frames t-k..t+k of the same series as input channels, oldest first, each z-scored on its
own. At the first and last timepoint of a series the edge frame is repeated. A gap inside the
series is refused: the frame beyond the gap is not the neighbour the model was trained to see.

Measured on plate 3500008245 scene 2 (all 110 divisions), single-frame pad_mit50: daughters over
their first 3 frames reach median IoU 0.37 and one predicted nucleus covers both in 50% of cases.

Kept free of torch so the pairing and the parameter checks run in CI.
"""

from __future__ import annotations

import logging
import re
import struct
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import tifffile

#: The CSV parameter; the trainer's ``--temporal-context`` and the checkpoint's
#: ``hyper_parameters.temporal_context`` carry the same number.
LF_TEMPORAL_CONTEXT_PARAM = "lf_temporal_context"

_TIMEPOINT_RE = re.compile(r"_T(\d+)")

logger = logging.getLogger(__name__)


def n_input_frames(temporal_context: int) -> int:
    """Brightfield frames (input channels) a model with this temporal context takes."""
    return 2 * temporal_context + 1


def resolve_lf_temporal_context(params: Mapping[str, Any]) -> int:
    """``lf_temporal_context`` as an int; blank or missing is 0 (one frame, the default).

    Raises
    ------
    ValueError
        When the value is not a whole number >= 0. Running with a different number of frames
        than the checkpoint was trained on is refused later anyway; a typo should not get there.
    """
    raw = params.get(LF_TEMPORAL_CONTEXT_PARAM)
    text = "" if raw is None else str(raw).strip()
    if not text:
        return 0
    try:
        value = float(text)
    except ValueError:
        value = -1.0
    if not value.is_integer() or value < 0:
        raise ValueError(
            f"{LF_TEMPORAL_CONTEXT_PARAM}={raw!r} is not a whole number >= 0. Set it to the number of "
            f"brightfield frames the label-free model takes on each side of a timepoint (0 = the frame "
            f"alone, 1 = t-1, t, t+1), as the checkpoint was trained (bfs train_labelfree --temporal-context)."
        )
    return int(value)


class TemporalContextMismatchError(ValueError):
    """A label-free model was asked to run with a different temporal context than it was trained with."""


def check_temporal_context(trained: int, requested: int, model: str | Path) -> None:
    """Refuse a model run with a different temporal context than it was trained with.

    Raises
    ------
    TemporalContextMismatchError
        Naming both frame counts and how to make them agree.
    """
    if trained == requested:
        return
    raise TemporalContextMismatchError(
        f"Label-free model {model} was trained with temporal context {trained} "
        f"({n_input_frames(trained)} brightfield frame(s) per prediction), but this run asks for "
        f"{requested} ({n_input_frames(requested)}). Set {LF_TEMPORAL_CONTEXT_PARAM}={trained} to match "
        f"the checkpoint, or select a model trained with --temporal-context {requested}."
    )


def split_timepoint(name: str) -> tuple[str, int, str] | None:
    """``(prefix, timepoint, suffix)`` around the last ``_T<digits>`` of a file name, or ``None``."""
    matches = list(_TIMEPOINT_RE.finditer(name))
    if not matches:
        return None
    m = matches[-1]
    return name[: m.start(1)], int(m.group(1)), name[m.end(1) :]


def clamped_frame_indices(t: int, temporal_context: int, first: int, last: int) -> list[int]:
    """Frame indices t-k..t+k, the edge frame repeated beyond ``first``/``last``."""
    return [min(max(t + o, first), last) for o in range(-temporal_context, temporal_context + 1)]


def temporal_context_paths(
    centres: Iterable[Path],
    temporal_context: int,
    candidates: Iterable[Path] | None = None,
    *,
    window: tuple[int, int] | None = None,
    source_timepoints: Callable[[Path], int | None] | None = None,
    fix: str = f"or set {LF_TEMPORAL_CONTEXT_PARAM}=0",
) -> dict[Path, list[Path]]:
    """The frames t-k..t+k of each centre file, oldest first, from its own series.

    A series is the files in one folder whose names differ only in the number of their last
    ``_T<digits>`` token (``S2_C3_T0004.tif``, ``S2_C3_T0005.tif``, ...). ``candidates`` are the
    files to look in, the centres' folders when ``None``; they may hold timepoints that are not
    centres, which still serve as context. Beyond the series' first and last timepoint, and beyond
    ``window`` (a run's ``tp_range``, first and last timepoint) when given, the edge frame is
    repeated, so a prediction depends on the run's settings and not on which other frames happen
    to sit in the folder. ``fix`` ends the error message with what the caller's user can change.

    A series of one file is a scene of one timepoint, which has no neighbours and is refused,
    unless ``window`` is that file's own timepoint alone and ``source_timepoints`` (called with the
    series' folder) counts more than one timepoint in the source scene the folder was staged from:
    staging copies only the window, so a one-timepoint window of a longer scene repeats its frame
    like any edge. A wider window with one file staged is refused, since its other frames are missing.

    Raises
    ------
    ValueError
        Naming every centre whose name carries no timepoint, whose series is a scene of one
        timepoint, or whose series has a gap within t-k..t+k.
    """
    centres = list(centres)
    if candidates is None:
        candidates = [p for folder in sorted({c.parent for c in centres}) for p in folder.iterdir()]
    series: dict[tuple[Path, str, str], dict[int, Path]] = defaultdict(dict)
    for path in [*candidates, *centres]:
        parts = split_timepoint(path.name)
        if parts is not None:
            series[(path.parent, parts[0], parts[2])][parts[1]] = path

    out: dict[Path, list[Path]] = {}
    problems: list[str] = []
    for centre in centres:
        parts = split_timepoint(centre.name)
        if parts is None:
            problems.append(f"{centre} has no _T<timepoint> in its name")
            continue
        prefix, t, suffix = parts
        frames = series[(centre.parent, prefix, suffix)]
        if len(frames) == 1:
            # A scene of one timepoint has no neighbours at all; a one-timepoint window of a longer one does.
            n_source = source_timepoints(centre.parent) if window == (t, t) and source_timepoints else None
            if (n_source or 0) < 2:
                problems.append(f"{centre.name} is the only timepoint of its series in {centre.parent}")
                continue
        first, last = min(frames), max(frames)
        if window is not None:
            first, last = max(first, window[0]), min(last, window[1])
        wanted = clamped_frame_indices(t, temporal_context, first, last)
        missing = sorted({w for w in wanted if w not in frames})
        if missing:
            problems.append(f"{centre.name} needs {', '.join(f'T{w}' for w in missing)}, absent from {centre.parent}")
            continue
        out[centre] = [frames[w] for w in wanted]
    if problems:
        shown = "; ".join(problems[:5]) + (f"; and {len(problems) - 5} more" if len(problems) > 5 else "")
        raise ValueError(
            f"Label-free temporal context {temporal_context} needs the brightfield frames t-{temporal_context}"
            f"..t+{temporal_context} of each timepoint from the same series (folder, and file name apart from "
            f"its _T<timepoint>), with no gap: {shown}. Provide every timepoint of the scene, {fix}."
        )
    return out


def warn_window_edges(tp_range: object, temporal_context: int) -> None:
    """Warn that a ``tp_range`` window's edge timepoints repeat their own frame as context.

    Context stays within the window (``temporal_context_paths(window=...)``), so the window's first
    and last k timepoints repeat their edge frame in place of neighbours outside it.
    """
    if str(tp_range or "").strip():
        logger.warning(
            "%s=%d with tp_range=%s: context stays within the window, so its first and last %d timepoint(s) "
            "repeat the edge frame in place of neighbours outside the window; predictions there differ from a run "
            "over the whole series. Widen tp_range by %d frame(s) on each side if those timepoints matter.",
            LF_TEMPORAL_CONTEXT_PARAM,
            temporal_context,
            str(tp_range).strip(),
            temporal_context,
            temporal_context,
        )


def context_metadata(context: Sequence[Path]) -> dict[str, list[str]]:
    """TIFF metadata naming the frames a prediction came from, oldest first; empty without temporal context."""
    return {"lf_context": [p.name for p in context]} if context else {}


def _recorded_context(path: Path) -> list[str] | None:
    try:
        with tifffile.TiffFile(str(path)) as tf:
            meta = tf.shaped_metadata
    except (OSError, ValueError, struct.error):  # unreadable or truncated: predict again
        return None
    return list(meta[0].get("lf_context", [])) if meta else None


def outputs_are_current(outputs: Iterable[Path], context: Sequence[Path]) -> bool:
    """Whether existing outputs can be reused: they all exist and were predicted from exactly ``context``.

    Each output with temporal context records its frames (:func:`context_metadata`). Without
    context (``context`` empty) an existing output is reused unless it records frames (a
    temporal-context run's), as for a single-frame model. With context, each output must record the
    same frames: a timepoint predicted before its neighbour was staged names the repeated edge frame
    instead, an output of a single-frame run names none, and either is predicted again. File times
    cannot decide this, as staging keeps the source files' times.
    """
    outputs = list(outputs)
    if not all(p.exists() for p in outputs):
        return False
    if not context:
        return all(not _recorded_context(p) for p in outputs)
    want = [p.name for p in context]
    return all(_recorded_context(p) == want for p in outputs)


def stack_frames(frames: Sequence[np.ndarray], names: Sequence[str]) -> np.ndarray:
    """Stack the context frames on a new leading axis: ``(C, Z, Y, X)``.

    Raises
    ------
    ValueError
        When the frames do not share one shape (a stack cropped differently, or a truncated file).
    """
    first = frames[0].shape
    for frame, name in zip(frames, names, strict=True):
        if frame.shape != first:
            raise ValueError(
                f"Label-free temporal context frames differ in shape: {names[0]} is {first}, {name} is "
                f"{frame.shape}. Every timepoint of a scene must share one (Z, Y, X) crop."
            )
    return np.stack(frames)


def read_brightfield_input(
    centre: Path, context: Mapping[Path, Sequence[Path]], read: Callable[[str], np.ndarray]
) -> np.ndarray:
    """The model input for ``centre``: its frame alone, or its context frames stacked ``(C, Z, Y, X)``.

    ``context`` maps a centre to its frames (:func:`temporal_context_paths`); a centre without an
    entry is read alone, exactly as without temporal context. A frame repeated at a series edge
    is read once.
    """
    paths = context.get(centre)
    if not paths:
        return read(str(centre))
    loaded = {path: read(str(path)) for path in dict.fromkeys(paths)}
    return stack_frames([loaded[p] for p in paths], [p.name for p in paths])


def load_context_frames(
    load: Callable[[int], np.ndarray | None], t: int, temporal_context: int, first: int, last: int
) -> np.ndarray | None:
    """Frame ``t`` (temporal context 0) or frames t-k..t+k stacked ``(C, Z, Y, X)``, via ``load``.

    For readers addressed by timepoint index (the interactive previews). ``None`` when any frame
    fails to load.
    """
    if temporal_context == 0:
        return load(t)
    wanted = clamped_frame_indices(t, temporal_context, first, last)
    loaded: dict[int, np.ndarray] = {}
    for idx in dict.fromkeys(wanted):
        frame = load(idx)
        if frame is None:
            return None
        loaded[idx] = frame
    return stack_frames([loaded[i] for i in wanted], [f"T{i}" for i in wanted])
