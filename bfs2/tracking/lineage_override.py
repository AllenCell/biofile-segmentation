"""Replace a run's tracking with a hand-curated lineage, then rebuild every output from it.

A curated lineage is BFS's own ``object_id_to_track_id.csv`` (``scene_id, timepoint,
object_id, track_id, parent_id``; ``parent_id`` is per track, on every row of the track or at
least its first). After a position is tracked -- after the corrective passes -- the run's
(timepoint, object_id) -> track assignment and the track parents are replaced by the
curation's, and the tracked masks, ``tracking_data.json``, the LUT, the statistics and the GEFF
are written from it by the tracker's own writers, so a curated result is reproduced exactly.

Every refusal raises :class:`LineageOverrideRefused` with a reason a user can act on; the
caller logs it and keeps the run's own result. Nothing is skipped silently.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

#: Missing (timepoint, object_id) keys named in a refusal before the rest are only counted.
MAX_LISTED_KEYS = 10
#: More daughters than this is logged: allowed (a curator may know better), but unusual.
MAX_EXPECTED_DAUGHTERS = 2


class LineageOverrideRefused(ValueError):
    """The override cannot be applied to this run; the message says why."""


@dataclass
class LineageOverride:
    """A curated lineage for one scene: who each detection belongs to, and each track's parent."""

    assignment: dict[tuple[int, int], int]
    parents: dict[int, int | None]
    source: str = ""
    warnings: list[str] = field(default_factory=list)


def file_sha256(path: str | Path) -> str:
    """The file's sha256, for the run's provenance."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _int_or_none(value: Any) -> int | None:
    if value is None:
        return None
    text = str(value).strip()
    if text == "" or text.lower() in ("nan", "none", "null"):
        return None
    return int(float(text))


def read_lineage_override(path: str | Path, scene_id: str | None = None) -> LineageOverride:
    """Read a curated ``object_id_to_track_id.csv`` for one scene. Extra columns are ignored.

    With a ``scene_id`` column only the rows of ``scene_id`` are used; a file that has none for
    it is refused rather than applied to the wrong scene.
    """
    import pandas as pd

    source = str(path)
    if not Path(source).is_file():
        raise LineageOverrideRefused(f"{source} is not a readable file")
    try:
        df = pd.read_csv(source, dtype=str, keep_default_na=False)
    except (OSError, ValueError) as exc:  # EmptyDataError, ParserError and UnicodeDecodeError are ValueErrors
        raise LineageOverrideRefused(f"{source} cannot be read as a CSV ({exc})") from exc
    missing_columns = [c for c in ("timepoint", "object_id", "track_id") if c not in df.columns]
    if missing_columns:
        raise LineageOverrideRefused(
            f"{source} has no {', '.join(missing_columns)} column(s); expected BFS's object_id_to_track_id.csv "
            "columns scene_id, timepoint, object_id, track_id, parent_id"
        )
    # Segmentation labels restart at 1 in every position, so a file with no scene column would match
    # detections in EVERY position of a multi-position run and silently rewrite them all.
    if scene_id is not None and "scene_id" not in df.columns:
        raise LineageOverrideRefused(
            f"{source} has no scene_id column, so it cannot be matched to scene {scene_id!r}; "
            "add the scene_id column of BFS's object_id_to_track_id.csv"
        )
    if "scene_id" in df.columns and scene_id is not None:
        scenes = sorted(set(df["scene_id"]))
        df = df[df["scene_id"] == str(scene_id)]
        if df.empty:
            raise LineageOverrideRefused(f"{source} has no rows for scene {scene_id!r} (it holds {scenes[:10]})")
    assignment: dict[tuple[int, int], int] = {}
    track_parents: dict[int, set[int]] = {}
    # Each track's parent on its FIRST row (earliest timepoint): the documented place for it, and
    # the one the tracker's own LUT always fills. A later row may carry a stale parent the run left
    # on a detection it moved between tracks, which the run itself never treated as a lineage link.
    first_row: dict[int, tuple[int, int | None]] = {}
    try:
        rows = zip(
            df["timepoint"],
            df["object_id"],
            df["track_id"],
            df["parent_id"] if "parent_id" in df.columns else [""] * len(df),
            strict=True,
        )
        for t_raw, o_raw, k_raw, p_raw in rows:
            t, o, k, p = _int_or_none(t_raw), _int_or_none(o_raw), _int_or_none(k_raw), _int_or_none(p_raw)
            if t is None or o is None or k is None:
                raise LineageOverrideRefused(f"{source}: a row has a blank timepoint, object_id or track_id")
            key = (t, o)
            if key in assignment and assignment[key] != k:
                raise LineageOverrideRefused(
                    f"{source}: T{t} object {o} is assigned to two tracks ({assignment[key]} and {k})"
                )
            assignment[key] = k
            parents_of_k = track_parents.setdefault(k, set())
            if p is not None:
                parents_of_k.add(p)
            first_t, first_p = first_row.get(k, (t + 1, None))
            if t < first_t or (t == first_t and first_p is None):
                first_row[k] = (t, p)
    except ValueError as exc:
        if isinstance(exc, LineageOverrideRefused):
            raise
        raise LineageOverrideRefused(
            f"{source}: a timepoint, object_id, track_id or parent_id is not a number ({exc})"
        ) from exc
    if not assignment:
        raise LineageOverrideRefused(f"{source} holds no rows")
    parents: dict[int, int | None] = {}
    later_only: list[int] = []
    for k, ps in track_parents.items():
        if len(ps) > 1:
            raise LineageOverrideRefused(f"{source}: track {k} names more than one parent {sorted(ps)}")
        parent = first_row[k][1]
        if parent is None and ps:
            later_only.append(k)
        if parent is not None and parent not in track_parents:
            raise LineageOverrideRefused(f"{source}: track {k}'s parent_id {parent} names no track in the override")
        if parent == k:
            raise LineageOverrideRefused(f"{source}: track {k} names itself as its parent")
        parents[k] = parent
    override = LineageOverride(assignment=assignment, parents=parents, source=source)
    if later_only:
        override.warnings.append(
            f"{len(later_only)} track(s) name a parent only on a later row, not their first, so they keep no "
            f"parent: {sorted(later_only)[:MAX_LISTED_KEYS]}"
        )
    daughters: dict[int, int] = {}
    for parent in parents.values():
        if parent is not None:
            daughters[parent] = daughters.get(parent, 0) + 1
    for parent, count in sorted(daughters.items()):
        if count > MAX_EXPECTED_DAUGHTERS:
            override.warnings.append(f"track {parent} has {count} daughters")
    return override


def apply_lineage_override(
    tracks: Mapping[int, list[Any]], override: LineageOverride
) -> tuple[dict[int, list[Any]], dict[int, dict[int, int]], dict[str, Any]]:
    """The run's tracks re-assigned to the override: ``(tracks, per-frame mask remaps, report)``.

    ``tracks`` is the tracker's ``{track id: [Nucleus]}``; the nuclei are re-used (their
    ``track_id``, parent and children fields rewritten only where the lineage changed, so an
    override equal to the run reproduces it exactly). The remaps are ``{timepoint: {run track
    id: override track id}}``, the relabel the written tracked masks need; two run tracks may map
    to one override track in a frame (a merged nucleus written as one label).

    Run detections the override does not cover keep their run identity, renumbered to
    ``max(override track id) + run track id`` so the two id spaces never collide.
    """
    index: dict[tuple[int, int], int] = {}
    for run_tid, nuclei in tracks.items():
        for n in nuclei:
            index.setdefault((int(n.timepoint), int(n.label_id)), int(run_tid))
    missing = sorted(k for k in override.assignment if k not in index)
    if missing:
        listed = ", ".join(f"T{t} object {o}" for t, o in missing[:MAX_LISTED_KEYS])
        raise LineageOverrideRefused(
            f"{len(missing)} of {len(override.assignment)} override row(s) name a detection this run does not "
            f"have ({listed}{', ...' if len(missing) > MAX_LISTED_KEYS else ''}): the run's segmentation or "
            "corrections differ from the ones the curation was made on"
        )
    offset = max(override.parents)
    members: dict[int, list[tuple[tuple[int, int, int], Any]]] = {}
    remaps: dict[int, dict[int, int]] = {}
    renumbered: set[int] = set()
    uncovered = 0
    for run_tid, nuclei in tracks.items():
        for i, n in enumerate(nuclei):
            t = int(n.timepoint)
            new = override.assignment.get((t, int(n.label_id)))
            if new is None:
                new = offset + int(run_tid)
                uncovered += 1
                renumbered.add(int(run_tid))
            frame = remaps.setdefault(t, {})
            if frame.get(int(run_tid), new) != new:
                raise LineageOverrideRefused(
                    f"T{t}: run track {run_tid} holds two detections there that the override sends to different "
                    f"tracks ({frame[int(run_tid)]} and {new}); the written mask carries one label for both, so "
                    "it cannot be split by relabelling"
                )
            frame[int(run_tid)] = new
            members.setdefault(new, []).append(((t, int(run_tid), i), n))
    new_tracks = {tid: [n for _, n in sorted(rows, key=lambda r: r[0])] for tid, rows in sorted(members.items())}

    def run_parent(run_tid: int) -> int | None:
        first = tracks[run_tid][0]
        return None if first.parent_id is None else int(first.parent_id)

    parents: dict[int, int | None] = dict(override.parents)
    for run_tid in sorted(renumbered):
        nuclei = tracks[run_tid]
        first = nuclei[0]
        p_run = run_parent(run_tid)
        keeps_start = (int(first.timepoint), int(first.label_id)) not in override.assignment
        if keeps_start and p_run is not None and p_run in tracks:
            # The run's parent, wherever its last detection went.
            tail = tracks[p_run][-1]
            parents[offset + run_tid] = remaps[int(tail.timepoint)][p_run]
        else:
            parents[offset + run_tid] = None
    children: dict[int, list[int]] = {}
    for tid, parent in parents.items():
        if parent is not None:
            children.setdefault(parent, []).append(tid)

    rewritten = 0
    for tid, nuclei in new_tracks.items():
        run = tracks.get(tid)
        same_members = (
            run is not None and len(run) == len(nuclei) and all(a is b for a, b in zip(run, nuclei, strict=True))
        )
        same_parent = same_members and run_parent(tid) == parents.get(tid)
        if not same_parent:
            rewritten += 1
            # The tracker's convention: every detection points at the one before it in its track
            # (parent_object_number / parent_image_number, which the frame statistics count new and
            # lost objects by), and a daughter's first detection at its parent's last.
            previous, current = None, None  # the last detection of the frame before / of this frame
            for n in nuclei:
                if current is not None and current.timepoint < n.timepoint:
                    previous = current
                n.track_id = tid
                n.parent_id = None
                n.parent_object_number = previous.label_id if previous is not None else None
                n.parent_image_number = previous.timepoint if previous is not None else None
                current = n
            parent = parents.get(tid)
            if parent is not None:
                first = nuclei[0]
                before = [p for p in new_tracks[parent] if p.timepoint < first.timepoint]
                tail = before[-1] if before else new_tracks[parent][-1]
                first.parent_id = parent
                first.parent_object_number = tail.label_id
                first.parent_image_number = tail.timepoint
        wanted = sorted(children.get(tid, []))
        run_children = sorted({int(c) for n in (run or []) for c in (n.children_ids or [])})
        if not (same_members and wanted == run_children):
            for n in nuclei:
                n.children_ids = []
            nuclei[-1].children_ids = list(wanted)
    remaps = {t: {old: new for old, new in frame.items() if old != new} for t, frame in remaps.items()}
    remaps = {t: frame for t, frame in remaps.items() if frame}
    report: dict[str, Any] = {
        "override_rows": len(override.assignment),
        "override_tracks": len(override.parents),
        "uncovered_detections": uncovered,
        "renumbered_tracks": len(renumbered),
        "tracks_rewritten": rewritten,
        "frames_relabelled": len(remaps),
        "warnings": list(override.warnings),
    }
    return new_tracks, remaps, report
