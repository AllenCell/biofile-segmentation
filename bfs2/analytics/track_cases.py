"""Case sheet for ``bfs review-tracks``, built from one run's ``tracking_data.json``.

Every lineage event a person has to confirm becomes one row, so a reviewed sheet can
back a score:

- ``division_candidate``: a track with two or more children.
- ``continuation_relabel``: a track with exactly one child, usually one cell split across ids.
- ``new_id_without_parent``: a track that starts after the first frame with no parent.
- ``track_end``: a track that ends before the last frame with no children.

Flags add evidence and raise the priority; they never drop a case.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

from .lineage_qc import DEFAULT_CONS_HIGH, DEFAULT_CONS_LOW, find_continuation_links

QUESTIONS = {
    "division_candidate": (
        "Is this one mother dividing into these daughters, or a segmentation split or merge? "
        "Check the mother frame and the daughter birth frame; record the correct identities."
    ),
    "continuation_relabel": (
        "Is the child the same nucleus as the parent under a new id, or a real event the tracker "
        "linked to only one daughter? Check both frames."
    ),
    "new_id_without_parent": (
        "Is this an unlinked daughter, relabeled nucleus, dropout recovery, genuinely new nucleus, "
        "fragment, or bead/debris? Check earlier frames; identify its parent or preceding identity when visible."
    ),
    "track_end": (
        "Does this nucleus die, leave the field of view, merge into a neighbor, or continue under "
        "another id? Check the next frames."
    ),
}
# A rare event outranks a routine one when neither carries a flag.
_BASE_PRIORITY = {"division_candidate": 2, "continuation_relabel": 2, "new_id_without_parent": 2, "track_end": 3}
NEAR_DIAMETERS = 1.5  # "nearby" is within this many nucleus diameters
SHORT_TRACK_FRAMES = 3
GAP_WINDOW_FRAMES = 3
LONE_DAUGHTER_RATIO = 0.7  # a relabel keeps the volume; a lone daughter holds about half
COLUMNS = (
    "case_id",
    "tracker",
    "case_type",
    "priority",
    "flags",
    "timepoint",
    "z",
    "y",
    "x",
    "track_ids",
    "seg_label",
    "volume_um3",
    "birth_timepoint",
    "daughters_volume_um3",
    "daughter_to_parent_volume_ratio",
    "gap_frames",
    "nearest_track_id",
    "nearest_distance_um",
    "compare_with",
    "status",
    "question",
    "evidence",
)


@dataclass(frozen=True)
class _Point:
    t: int
    zyx: tuple[float, float, float]  # voxels
    volume: float | None
    label: int | None


def _point(record: Mapping) -> _Point:
    volume = record.get("volume_um3")
    label = record.get("label_id")
    return _Point(
        int(record["timepoint"]),
        tuple(float(c) for c in record["centroid"]),  # type: ignore[arg-type]
        float(volume) if volume is not None else None,
        int(label) if label is not None else None,
    )


def _diameter(volume: float | None) -> float | None:
    return (6.0 * volume / math.pi) ** (1.0 / 3.0) if volume else None


def _fmt(value: float | None, digits: int = 2) -> str:
    return "" if value is None else f"{value:.{digits}f}"


def build_cases(
    tracks: Mapping[str, list[Mapping]],
    voxel_um: tuple[float, float, float],
    tracker: str,
    mask_names: Mapping[int, str] | None = None,
    cons_low: float = DEFAULT_CONS_LOW,
    cons_high: float = DEFAULT_CONS_HIGH,
) -> list[dict[str, str]]:
    """One row per lineage event in ``tracks`` (``tracking_data.json['tracks']``), most suspect first.

    ``voxel_um`` is the (z, y, x) voxel size used for distances. ``mask_names`` maps each
    timepoint of the run's masks to its file name. When given, its first and last
    timepoints are the run's first and last frame (otherwise the tracks' own), and
    ``compare_with`` names the frame Alt+O should show: the daughters' or the child's
    first frame, or the frame after an end.
    """
    points = {
        int(tid): [_point(r) for r in sorted(recs, key=lambda r: int(r["timepoint"]))]
        for tid, recs in tracks.items()
        if recs
    }
    if not points:
        return []
    children: dict[int, list[int]] = {}
    for key, recs in tracks.items():
        for record in recs:
            for child in record.get("children_ids") or []:
                if int(child) in points and int(child) not in children.setdefault(int(key), []):
                    children[int(key)].append(int(child))
    parents: dict[int, list[int]] = {}  # a merge gives a child more than one parent
    for mom, kids in children.items():
        for kid in kids:
            parents.setdefault(kid, []).append(mom)
    mask_names = mask_names or {}
    first_t = min(mask_names) if mask_names else min(p[0].t for p in points.values())
    last_t = max(mask_names) if mask_names else max(p[-1].t for p in points.values())
    at_time: dict[int, list[tuple[int, _Point]]] = {}
    for tid, ps in points.items():
        for p in ps:
            at_time.setdefault(p.t, []).append((tid, p))

    def microns(a: _Point, b: _Point) -> float:
        return math.dist(
            [x * s for x, s in zip(a.zyx, voxel_um, strict=True)], [x * s for x, s in zip(b.zyx, voxel_um, strict=True)]
        )

    def near(point: _Point, candidates: list[tuple[int, _Point]]) -> tuple[int, _Point, float] | None:
        found = [(tid, p, microns(point, p)) for tid, p in candidates]
        return min(found, key=lambda f: f[2]) if found else None

    def is_near(point: _Point, distance: float) -> bool:
        diameter = _diameter(point.volume)
        return diameter is not None and distance <= NEAR_DIAMETERS * diameter

    def timing(first_child: int, parent_end: int, who: str) -> str | None:
        gap = first_child - parent_end
        if gap > 1:
            return f"{gap - 1} frame gap before the {who}"
        if gap < 1:
            return f"the {who} appear(s) at T{first_child}, before the parent's last frame T{parent_end}"
        return None

    rows: list[dict[str, str]] = []

    def add(
        case_type: str,
        case_id: str,
        at: _Point,
        track_ids: list[int],
        flags: list[str],
        evidence: str,
        context_t: int | None = None,
        **extra: object,
    ) -> None:
        row: dict[str, str] = dict.fromkeys(COLUMNS, "")
        row.update({k: "" if v is None else str(v) for k, v in extra.items()})
        row.update(
            case_id=case_id,
            tracker=tracker,
            case_type=case_type,
            priority=str(1 if flags else _BASE_PRIORITY[case_type]),
            flags="; ".join(flags),
            timepoint=str(at.t),
            z=_fmt(at.zyx[0]),
            y=_fmt(at.zyx[1]),
            x=_fmt(at.zyx[2]),
            track_ids=" ".join(str(t) for t in track_ids),
            seg_label="" if at.label is None else str(at.label),
            volume_um3=_fmt(at.volume, 1),
            compare_with=mask_names.get(context_t, "") if context_t is not None else "",
            status="unreviewed",
            question=QUESTIONS[case_type],
            evidence=evidence,
        )
        rows.append(row)

    def merged(kid: int) -> list[str]:
        others = parents.get(kid, [])
        return [f"{kid} also has parent(s) {', '.join(map(str, others))} (merge)"] if len(others) > 1 else []

    for mother, kids in sorted(children.items()):
        if len(kids) < 2:
            continue
        kids = sorted(kids)
        end = points[mother][-1]
        firsts = [points[k][0] for k in kids]
        birth = min(p.t for p in firsts)
        volumes = [p.volume for p in firsts]
        total = sum(v for v in volumes if v is not None) if all(v is not None for v in volumes) else None
        ratio = total / end.volume if total is not None and end.volume else None
        flags = []
        if ratio is not None and not cons_low <= ratio <= cons_high:
            flags.append(f"daughters hold {ratio:.2f}x the mother's volume (expected {cons_low}-{cons_high})")
        if len(kids) > 2:
            flags.append(f"{len(kids)} daughters")
        if off := [(k, p.t) for k, p in zip(kids, firsts, strict=True) if p.t != end.t + 1]:
            seen = ", ".join(f"{k} first seen T{t}" for k, t in off)
            flags.append(f"daughter {seen}, not T{end.t + 1} (the frame after the mother's last)")
        short = [k for k in kids if len(points[k]) < SHORT_TRACK_FRAMES]
        if short:
            flags.append(f"daughter {', '.join(map(str, short))} lasts under {SHORT_TRACK_FRAMES} frames")
        for kid in kids:
            flags.extend(merged(kid))
        add(
            "division_candidate",
            f"T{birth}:parent{mother}:children{','.join(map(str, kids))}",
            end,
            [mother, *kids],
            flags,
            f"Mother {mother} last seen T{end.t} ({_fmt(end.volume, 1)} µm³); daughters "
            + ", ".join(f"{k} first seen T{p.t} ({_fmt(p.volume, 1)} µm³)" for k, p in zip(kids, firsts, strict=True))
            + f"; volume ratio {_fmt(ratio)}.",
            birth_timepoint=birth,
            daughters_volume_um3=_fmt(total, 1),
            daughter_to_parent_volume_ratio=_fmt(ratio),
            context_t=birth,
        )

    spans = {tid: (p[0].t, p[-1].t) for tid, p in points.items()}
    for link in find_continuation_links(
        parents,
        spans,
        {tid: p[0].volume for tid, p in points.items() if p[0].volume is not None},
        {tid: p[-1].volume for tid, p in points.items() if p[-1].volume is not None},
    ):
        end, start = points[link.parent_track_id][-1], points[link.child_track_id][0]
        flags = []
        if late := timing(start.t, end.t, "child"):
            flags.append(late)
        if link.volume_ratio is not None and link.volume_ratio < LONE_DAUGHTER_RATIO:
            flags.append(f"child holds {link.volume_ratio:.2f}x the parent's volume (a division that lost a daughter?)")
        flags.extend(merged(link.child_track_id))
        add(
            "continuation_relabel",
            f"T{start.t}:parent{link.parent_track_id}:children{link.child_track_id}",
            end,
            [link.parent_track_id, link.child_track_id],
            flags,
            f"Track {link.parent_track_id} ends T{end.t}; its only child {link.child_track_id} starts T{start.t} "
            f"{microns(end, start):.1f} µm away (child/parent volume {_fmt(link.volume_ratio)}).",
            birth_timepoint=start.t,
            gap_frames=link.gap_frames,
            context_t=start.t,
        )

    ended = [(tid, p[-1]) for tid, p in points.items() if tid not in children and p[-1].t < last_t]
    started = [(tid, p[0]) for tid, p in points.items() if tid not in parents and p[0].t > first_t]

    for tid, start in sorted(started, key=lambda s: (s[1].t, s[0])):
        before = near(start, [(o, p) for o, p in ended if start.t - GAP_WINDOW_FRAMES <= p.t < start.t])
        flags = []
        if before and is_near(start, before[2]):
            flags.append(f"track {before[0]} ended T{before[1].t}, {before[2]:.1f} µm away (dropout or relabel?)")
        if len(points[tid]) < SHORT_TRACK_FRAMES:
            flags.append(f"lasts {len(points[tid])} frame(s)")
        neighbor = near(start, [(o, p) for o, p in at_time.get(start.t - 1, []) if o != tid])
        add(
            "new_id_without_parent",
            f"T{start.t}:unlinked{tid}",
            start,
            [tid],
            flags,
            f"Track {tid} starts T{start.t} with no parent and lasts {len(points[tid])} frames; "
            + (
                f"nearest track in T{start.t - 1} is {neighbor[0]} at {neighbor[2]:.1f} µm."
                if neighbor
                else "no track in the frame before."
            ),
            nearest_track_id=neighbor[0] if neighbor else None,
            nearest_distance_um=_fmt(neighbor[2], 1) if neighbor else None,
        )

    for tid, end in sorted(ended, key=lambda e: (e[1].t, e[0])):
        after = near(end, [(o, p) for o, p in started if end.t < p.t <= end.t + GAP_WINDOW_FRAMES])
        flags = []
        if after and is_near(end, after[2]):
            flags.append(f"track {after[0]} starts T{after[1].t}, {after[2]:.1f} µm away (dropout or relabel?)")
        if len(points[tid]) < SHORT_TRACK_FRAMES and points[tid][0].t > first_t:
            flags.append(f"lasts {len(points[tid])} frame(s)")
        moms = parents.get(tid, [])
        add(
            "track_end",
            f"T{end.t}:terminal{tid}",
            end,
            [tid],
            flags,
            f"Track {tid} ends T{end.t} with no children after {len(points[tid])} frames"
            + (f"; parent {', '.join(map(str, moms))}." if moms else "."),
            nearest_track_id=after[0] if after else None,
            nearest_distance_um=_fmt(after[2], 1) if after else None,
            context_t=end.t + 1,
        )

    rows.sort(key=lambda r: (int(r["priority"]), int(r["timepoint"]), r["case_id"]))
    return rows
