"""Shared output-filename helpers for BFS2 plugins.

Plugins write derived TIFFs that postprocessing packages into OME-Zarr. The
converter routes channels by extracting ``_C(\\d+)_`` from each filename
(:data:`bfs2.postprocessing.omezarr_converter.convert_folder` defaults to that
regex), so outputs derived from label-free masks — which are written as
``*_cp_masks.tif`` with no channel marker — would all parse to channel 0 and be
dropped by the converter's channel filter. These helpers inject the appropriate
channel token so plugin outputs survive a channel-filtered conversion.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

from bfs2.utils.channel_naming import CHANNEL_TOKEN_RE as _CHANNEL_TOKEN_RE
from bfs2.utils.channel_naming import parse_channel_index

# Accepts ``_C4_``, ``C4``, or a bare ``4``; the digits are the channel index.
_CHANNEL_INDEX_RE = re.compile(r"(?:^|_)C?(\d+)(?=_|$)")
_TIMEPOINT_RE = re.compile(r"_T\d+")


def ensure_channel_token(stem: str, channel_filter: str | int | None) -> str:
    """Guarantee ``stem`` carries a ``_C<n>`` channel token for OME-Zarr routing.

    When ``stem`` already contains a channel token it is returned unchanged.
    Otherwise the channel index parsed from ``channel_filter`` (e.g. ``"_C4_"``)
    is injected **before the ``_T<timepoint>`` token** (e.g.
    ``exp_S0_T0001_cp_masks`` → ``exp_S0_C4_T0001_cp_masks``). Placing it there
    rather than appending guarantees the channel is followed by a separator, so
    the converter's ``_C(\\d+)_`` regex matches even when no suffix follows in
    the filename (as for the fluidization overlays). Falls back to appending
    when the stem has no timepoint token. Returns ``stem`` unchanged when
    ``channel_filter`` carries no channel index.
    """
    if _CHANNEL_TOKEN_RE.search(stem):
        return stem
    m = _CHANNEL_INDEX_RE.search(str(channel_filter or "").strip())
    if not m:
        return stem
    token = f"_C{m.group(1)}"
    tp = _TIMEPOINT_RE.search(stem)
    if tp:
        return stem[: tp.start()] + token + stem[tp.start() :]
    return stem + token


def _read_int_param(project_root: Path, name: str) -> int | None:
    """Read an integer-valued parameter from processing_parameters.csv, or None."""
    csv_path = Path(project_root) / "configs" / "processing_parameters.csv"
    if not csv_path.is_file():
        return None
    try:
        with open(csv_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if (row.get("Parameter") or "").strip() == name:
                    value = (row.get("Value") or "").strip()
                    if value:
                        return int(value)
    except (OSError, ValueError):
        return None
    return None


def resolve_nuclei_channel_filter(project_root: Path, nuclei_template: str | None = None) -> str:
    """Return the nuclei tracking channel as a ``"_C<n>_"`` filename substring.

    Plugins whose input is the tracked **nuclei** masks (e.g. spheroid
    fluidization) should tag their derived outputs with the nuclei channel so
    postprocessing's OME-Zarr channel filter keeps them. Resolution priority:

    1. A ``_C<n>_`` token already present in ``nuclei_template`` — the literal
       input nuclei mask filename pattern, authoritative for fluorescence runs.
    2. ``lf_nuclei_channel_index`` — the virtual nuclei channel of a label-free
       run (label-free masks carry no channel marker in their filenames).
    3. ``nuclei_channel_index`` / ``seg_nuclei_channel_index`` — the fluorescence
       nuclei channel from ``processing_parameters.csv``.

    Returns ``""`` when no nuclei channel can be determined.
    """
    if nuclei_template:
        idx = parse_channel_index(nuclei_template)
        if idx is not None:
            return f"_C{idx}_"
    for param in ("lf_nuclei_channel_index", "nuclei_channel_index", "seg_nuclei_channel_index"):
        idx = _read_int_param(Path(project_root), param)
        if idx is not None:
            return f"_C{idx}_"
    return ""
