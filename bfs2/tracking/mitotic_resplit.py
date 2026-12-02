"""Give a mitotic nucleus back the chromatin the segmentation handed to its neighbour.

A nucleus entering mitosis condenses its chromatin and, by anaphase, splits it into two
masses. On the mouse intestinal organoid H2B light-sheet series (W1-P11, ~10 min cadence,
2 um z steps) Cellpose then hands the condensed chromatin -- or one anaphase mass -- to a
touching interphase neighbour, and may outline the haze of the rounded cell as a phantom.
The tracks show it: the mitotic track B shrinks while a neighbour A swells by about as
much (volume is conserved), for the few frames of the mitosis, and B is bright.

The planner (:func:`plan_mitotic_resplits`) finds those events in a first tracking pass.
The applier (:func:`resplit_mitosis`, frame by frame through :class:`MitoticResplitter`)
re-divides the union of the involved masks with a seeded watershed on the nuclear image:

- only real nuclear signal is kept, which drops the haze a phantom covered;
- each partner is seeded by its OWN footprint in the frame before the event (t0): an
  interphase nucleus barely moves in one frame;
- the mitotic chromatin is the bright signal inside the mitotic track's t0 footprint, or
  inside its current mask, outside every partner's t0 footprint;
- a second, separate chromatin mass is a NEW object (a daughter the tracker can then link
  by division), and every object keeps one connected piece.

Morphology is IN-PLANE only: z voxels are 2 um against 0.26 um in xy, so a 3D erosion
would strip whole planes off a nucleus.

Plans are keyed on segmentation ``label_id`` per timepoint, never on track ids: the
second pass re-reads the raw masks, where track ids do not exist. Validated on founder
mitoses by eye, and against a hand-verified T7-400 lineage of that series: right founder
and generation 9.2% without it, 60.2% with it in the same pass as the other gates.

Dropping the fragment-correction, rejoin and split-rejoin targets on re-divided labels as
well (merge-split targets are dropped) was measured and scored lower (58.7%), so those
gates keep their plans.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage as ndi

from .ooc_frames import LazyLabels
from .sparse_labels import copy_labels, widened_for

logger = logging.getLogger(__name__)

# --- Planner -------------------------------------------------------------------------
#: An event starts when the mitotic track plus its daughters falls to at most this
#: fraction of its own baseline volume...
MITOTIC_DEFICIT = 0.75
#: ...while a neighbour within MITOTIC_NEAR_UM swells to at least this many times its own
#: baseline (it is holding the mitotic chromatin)...
MITOTIC_SWELL = 1.2
#: ...(once an event has started, a neighbour this swollen keeps it going)...
MITOTIC_SUSTAIN_SWELL = 1.15
#: ...with (mitotic group + partners now) / (their baselines) in this range: the volume
#: moved, it did not appear or vanish...
MITOTIC_CONSERVE = (0.75, 1.3)
#: ...and the mitotic GROUP is bright: some member's max p95 signal over frames t-2..t at
#: least this many times its own median p95 (condensed chromatin is brighter than
#: interphase). The group, not the track alone: pass 1 on raw masks often ends the mitotic
#: track as its chromatin condenses and hands it to a "daughter" or an unlinked orphan, so
#: the track itself is absent from the very frames that are bright (W1-P11 founder 2, T28).
MITOTIC_BRIGHT = 1.2
#: A group member with fewer p95 frames than this is judged against the mitotic track's own
#: median instead of its own: a track shorter than two mitoses is mostly mitotic, so its own
#: median is already bright (2 x MITOTIC_MAX_FRAMES).
MITOTIC_OWN_MEDIAN_MIN_FRAMES = 12
#: Partners, and orphans counted as daughters, lie within this distance of the mitotic
#: nucleus (centroids, in micrometres).
MITOTIC_NEAR_UM = 15.0
#: A baseline is the median of a track's last this-many clean frames before the event...
MITOTIC_BASELINE_FRAMES = 5
#: ...looked for over the 3 x MITOTIC_BASELINE_FRAMES frames before it, judged against the
#: track's median over this many frames (a frame where the track was itself swollen
#: against that, holding another nucleus, is not its size).
MITOTIC_RECENT_FRAMES = 10
#: An event lasts at most this many frames: about the length of a mitosis at ~10 min.
MITOTIC_MAX_FRAMES = 6
#: A neighbour whose own daughter is born within this many frames is swollen by its OWN
#: anaphase, not by the mitotic track's chromatin.
MITOTIC_PARTNER_DIVIDES_WITHIN = 2

# --- Applier -------------------------------------------------------------------------
#: Below this fraction of an interphase nucleus's interior signal is haze, not nucleus.
MITOTIC_HAZE = 0.6
#: Chromatin is at least this fraction of an interphase nucleus's interior signal.
MITOTIC_CORE = 0.9
#: A chromatin mass smaller than this is noise, not a daughter.
MITOTIC_MIN_CORE_UM3 = 30.0
#: A partner whose seed is smaller than this has nothing left to anchor its watershed.
MITOTIC_MIN_SEED_UM3 = 50.0
#: A partner footprint at t0 must exceed this to measure its interior signal (200 voxels
#: of 2 x 0.26 x 0.26 um).
MITOTIC_MIN_FOOTPRINT_UM3 = 27.04
#: Smoothing of the image before the watershed, in voxels (z, y, x): ~1 um in z, 0.26 um
#: in xy.
MITOTIC_SMOOTH_SIGMA = (0.5, 1.0, 1.0)
#: Margin around the involved masks, in voxels (z, y, x): one plane, ~2 um in xy.
MITOTIC_BOX_MARGIN = (1, 8, 8)
#: In-plane erosion of a t0 footprint before it seeds a partner (or measures its
#: interior), and dilation of it before it bounds what the partner keeps, in voxels
#: (~0.5 um).
MITOTIC_FOOTPRINT_ITERATIONS = 2
#: In-plane dilation of the mitotic group's t0 footprint, in voxels (~0.8 um): where its
#: chromatin may lie.
MITOTIC_GROUP_DILATION = 3

#: In-plane 4-connectivity: no morphology ever reaches across z planes.
_XY = np.zeros((3, 3, 3), bool)
_XY[1] = ndi.generate_binary_structure(2, 1)


@dataclass(frozen=True)
class MitoticEvent:
    """One frame of a mitosis to correct. Label ids are the segmentation's, at that frame.

    ``mitotic_label`` is None when the mitotic track has no detection at ``timepoint`` (all
    of its chromatin went to a partner); the applier then gives it a new id. The ``t0_*``
    labels are the same objects in the frame BEFORE the event started, where the footprints
    come from; a partner absent there has no footprint (``None``).
    """

    timepoint: int
    start: int
    t0: int
    mitotic_label: int | None
    daughter_labels: tuple[int, ...]
    partner_labels: tuple[int, ...]
    t0_partner_labels: tuple[int | None, ...]
    t0_group_labels: tuple[int, ...]
    # Pass-1 track ids, for the log only: they mean nothing in the masks.
    mitotic_track: int = 0
    daughter_tracks: tuple[int, ...] = ()
    partner_tracks: tuple[int, ...] = ()
    reason: str = ""

    def labels(self) -> set[int]:
        """Every label at ``timepoint`` this event rewrites."""
        out = {*self.daughter_labels, *self.partner_labels}
        if self.mitotic_label is not None:
            out.add(self.mitotic_label)
        return out


def plan_mitotic_resplits(
    tracks: Mapping[Any, list[dict]],
    label_p95: Mapping[int, Mapping[int, float]],
    *,
    scale_um: tuple[float, float, float],
) -> dict[int, list[MitoticEvent]]:
    """Plan the mitoses to correct from a first tracking pass.

    ``tracks``: ``tracking_data.json``'s ``tracks`` (``label_id``, ``volume_um3``,
    ``centroid`` in (z, y, x) voxels, ``parent_id``). ``label_p95``: per timepoint, each
    label's p95 image signal above the frame's background, from the image the masks were
    segmented from. ``scale_um``: (z, y, x) voxel size. Returns ``{timepoint: [event]}``.
    """
    sc = np.asarray(scale_um, dtype=float)
    vol: dict[tuple[int, int], float] = {}
    cen: dict[tuple[int, int], np.ndarray] = {}
    lab: dict[tuple[int, int], int] = {}
    par: dict[int, int] = {}
    for key, dets in tracks.items():
        if not dets:
            continue
        tid = int(key)
        for d in dets:
            t = int(d["timepoint"])
            vol[(t, tid)] = float(d.get("volume_um3") or 0.0)
            cen[(t, tid)] = np.asarray(d["centroid"], dtype=float)
            lab[(t, tid)] = int(d["label_id"])
        p = min(dets, key=lambda d: int(d["timepoint"])).get("parent_id")
        if p is not None:
            par[tid] = int(p)
    p95: dict[tuple[int, int], float] = {}
    for (t, tid), label in lab.items():
        value = label_p95.get(t, {}).get(label)
        if value is not None:
            p95[(t, tid)] = float(value)
    kids: dict[int, list[int]] = {}
    for c, p in par.items():
        kids.setdefault(p, []).append(c)
    birth: dict[int, int] = {}
    for t, tid in vol:
        birth[tid] = min(birth.get(tid, t), t)
    by_t: dict[int, list[int]] = {}
    for t, tid in vol:
        by_t.setdefault(t, []).append(tid)
    own_values: dict[int, list[float]] = {}
    for (_t, tid), v in p95.items():
        own_values.setdefault(tid, []).append(v)
    own_p95 = {tid: float(np.median(v)) for tid, v in own_values.items()}
    dirty: set[tuple[int, int]] = set()  # (t, track) frames inside an event: not a baseline

    def recent(tid: int, s: int) -> float | None:
        v = [vol[(r, tid)] for r in range(s - MITOTIC_RECENT_FRAMES, s) if (r, tid) in vol]
        return float(np.median(v)) if v else None

    def baseline(tid: int, before: int) -> float | None:
        # Frames inside an event, or where the track was itself swollen against its recent
        # size (holding another nucleus), are not its size.
        v = []
        for s in range(before - 3 * MITOTIC_BASELINE_FRAMES, before):
            if (s, tid) not in vol or (s, tid) in dirty:
                continue
            r = recent(tid, s)
            if r is None or vol[(s, tid)] < MITOTIC_SWELL * r:
                v.append(vol[(s, tid)])
        v = v[-MITOTIC_BASELINE_FRAMES:]
        return float(np.median(v)) if len(v) >= 3 else None

    def where(b: int, t: int, ds: list[int]) -> np.ndarray | None:
        for k in [b, *ds]:
            if (t, k) in cen:
                return cen[(t, k)] * sc
        for s in range(t - 1, t - 4, -1):
            if (s, b) in cen:
                return cen[(s, b)] * sc
        return None

    def group(b: int, t: int, start: int | None = None) -> tuple[float, list[int]]:
        """The mitotic track plus its daughters present at t. From the frame an event starts
        (``start``; a candidate start passes ``start=t``), an orphan born next to it since
        ``start - 1`` counts as a daughter too: pass 1 often failed to link it."""
        ds = [k for k in kids.get(b, []) if birth[k] <= t and (t, k) in vol]
        if start is not None:
            p = where(b, start, [])
            for k in by_t.get(t, []):
                if k != b and k not in ds and k not in par and start - 1 <= birth[k] <= t and p is not None:
                    if np.linalg.norm(cen[(birth[k], k)] * sc - p) <= MITOTIC_NEAR_UM:
                        ds.append(k)
        return vol.get((t, b), 0.0) + sum(vol[(t, k)] for k in ds), ds

    def divides_soon(a: int, t: int) -> bool:
        # A neighbour about to divide is swollen by its OWN anaphase, not by the mitotic
        # track's chromatin.
        return any(t + 1 <= birth[k] <= t + MITOTIC_PARTNER_DIVIDES_WITHIN for k in kids.get(a, []))

    def bright(b: int, t: int, ds: list[int]) -> bool:
        if b not in own_p95:
            return False
        for k in [b, *ds]:
            ref = own_p95[b] if k != b and len(own_values.get(k, [])) < MITOTIC_OWN_MEDIAN_MIN_FRAMES else own_p95[k]
            v = [p95[(s, k)] for s in range(t - 2, t + 1) if (s, k) in p95]
            if v and max(v) >= MITOTIC_BRIGHT * ref:
                return True
        return False

    def t0_group(b: int, ds: list[int], t0: int, start: int) -> tuple[int, ...]:
        # Where the chromatin lay at t0: every group member present there -- the mitotic track,
        # and the daughters or orphans holding part of it when the track itself is absent.
        _, ds0 = group(b, t0, start)
        members = dict.fromkeys([b, *ds, *ds0])
        return tuple(lab[(t0, k)] for k in members if (t0, k) in lab)

    def near(a: int, t: int, p: np.ndarray) -> bool:
        return bool(np.linalg.norm(cen[(t, a)] * sc - p) <= MITOTIC_NEAR_UM)

    def event(t: int, b: int, ds: list[int], ps: list[int], t0: int, start: int, reason: str) -> MitoticEvent:
        return MitoticEvent(
            timepoint=t,
            start=start,
            t0=t0,
            mitotic_label=lab.get((t, b)),
            daughter_labels=tuple(lab[(t, k)] for k in ds),
            partner_labels=tuple(lab[(t, a)] for a in ps),
            t0_partner_labels=tuple(lab.get((t0, a)) for a in ps),
            t0_group_labels=t0_group(b, ds, t0, start),
            mitotic_track=b,
            daughter_tracks=tuple(ds),
            partner_tracks=tuple(ps),
            reason=reason,
        )

    events: dict[int, list[MitoticEvent]] = {}
    active: dict[int, dict[str, Any]] = {}  # mitotic track -> {"start", "t0", "base"}
    for t in sorted(by_t):
        # Carry on the active events.
        for b, st in list(active.items()):
            g, ds = group(b, t, st["start"])
            p = where(b, t, ds)
            ps: list[int] = []
            if p is not None and t - st["start"] < MITOTIC_MAX_FRAMES:
                for a in by_t.get(t, []):
                    if a == b or a in ds:
                        continue
                    ba = st["base"].get(a) or baseline(a, st["start"])
                    if ba and vol[(t, a)] >= MITOTIC_SUSTAIN_SWELL * ba and near(a, t, p) and not divides_soon(a, t):
                        ps.append(a)
                        st["base"].setdefault(a, ba)
            if not ps:
                del active[b]
                continue
            events.setdefault(t, []).append(
                event(t, b, ds, ps, st["t0"], st["start"], f"sustained, group {g / st['base'][b]:.2f}")
            )
            dirty.update((t, k) for k in [b, *ds, *ps])
        # New events.
        for b in sorted(set(by_t.get(t - 1, [])) | set(by_t.get(t, []))):
            if b in active or any(e.mitotic_track == b for e in events.get(t, [])):
                continue
            base_b = baseline(b, t)
            if not base_b:
                continue
            # Orphans born next to it count from the start, the same rule as the sustained frames:
            # an anaphase mass pass 1 left unlinked is part of the mitotic volume, and leaving it
            # out made a conserved hand-over read as volume lost (W1-P11 founder 2, T28: 0.71).
            g, ds = group(b, t, t)
            if g > MITOTIC_DEFICIT * base_b or not bright(b, t, ds):
                continue
            p = where(b, t, ds)
            if p is None:
                continue
            partners: list[int] = []
            bases: list[float] = []
            for a in by_t.get(t, []):
                if a == b or a in ds:
                    continue
                ba = baseline(a, t)
                if ba and vol[(t, a)] >= MITOTIC_SWELL * ba and near(a, t, p) and not divides_soon(a, t):
                    partners.append(a)
                    bases.append(ba)
            if not partners:
                continue
            ratio = (g + sum(vol[(t, a)] for a in partners)) / (base_b + sum(bases))
            if not MITOTIC_CONSERVE[0] <= ratio <= MITOTIC_CONSERVE[1]:
                continue
            active[b] = {"start": t, "t0": t - 1, "base": {b: base_b, **dict(zip(partners, bases, strict=True))}}
            events.setdefault(t, []).append(
                event(t, b, ds, partners, t - 1, t, f"deficit {g / base_b:.2f}, conserve {ratio:.2f}")
            )
            dirty.update((t, k) for k in [b, *ds, *partners])
    return events


def drop_targets_touched_by_mitoses(
    targets: Mapping[int, Any], plan: Mapping[int, list[MitoticEvent]]
) -> tuple[dict[int, Any], int]:
    """``targets`` without the labels a mitotic event rewrites at the same timepoint, and how many went.

    ``targets`` is another gate's plan, ``{timepoint: {label: ...}}`` or ``{timepoint: {labels}}``.
    Those plans were made from pass 1's labels; once the mitotic resplit has re-divided a label,
    applying another gate's correction to it would act on an object that no longer exists.
    """
    touched = {int(t): set().union(*(e.labels() for e in evs)) for t, evs in plan.items() if evs}
    out: dict[int, Any] = {}
    dropped = 0
    for t, wanted in targets.items():
        hit = touched.get(int(t), set())
        if isinstance(wanted, Mapping):
            kept: Any = {k: v for k, v in wanted.items() if int(k) not in hit}
        else:
            kept = {k for k in wanted if int(k) not in hit}
        dropped += len(wanted) - len(kept)
        if kept:
            out[int(t)] = kept
    return out, dropped


def frame_label_p95(mask: np.ndarray, image: np.ndarray) -> dict[int, float]:
    """Each label's p95 image signal above the frame's background (the median off the mask).

    The planner's brightness measure, for a frame pass 1 did not measure while tracking.
    """
    from .bead_filter import foreground_percentiles

    mask = np.asarray(mask)
    image = np.asarray(image)
    if mask.shape != image.shape:
        raise ValueError(f"mask shape {mask.shape} != image shape {image.shape}")
    fg = mask > 0
    if fg.all() or not fg.any():
        return {}
    background = float(np.median(image[~fg]))
    return {k: v - background for k, v in foreground_percentiles(mask[fg].astype(np.int64), image[fg], 95.0).items()}


def resplit_mitosis(
    mask: np.ndarray,
    mask_t0: np.ndarray,
    image: np.ndarray,
    ev: MitoticEvent,
    *,
    background: float,
    next_id: int,
    voxel_um3: float,
) -> tuple[np.ndarray, str, list[int]]:
    """Re-divide one event's masks; return ``(mask, report, new ids)``.

    The mask is returned unchanged (the same object) on a refusal, and the report then
    starts with ``refused:``. Footprint rule: the mitotic track's chromatin stays where its
    nucleus was at t0, so voxels of a neighbour's current mask inside the mitotic track's
    t0 footprint (and outside the neighbour's own) are the mitotic track's. A seeded
    watershed on the image settles the rest, on real signal only.
    """
    from skimage.segmentation import watershed

    if mask.shape != mask_t0.shape or mask.shape != image.shape:
        return (
            mask,
            f"refused: shapes differ (mask {mask.shape}, T{ev.t0} mask {mask_t0.shape}, image {image.shape})",
            [],
        )
    group_now = [x for x in (ev.mitotic_label, *ev.daughter_labels) if x is not None]
    partners = list(zip(ev.partner_labels, ev.t0_partner_labels, strict=True))
    involved = [*group_now, *ev.partner_labels]
    union = np.isin(mask, involved)
    if not union.any():
        return mask, "refused: no involved label here", []
    bb = ndi.find_objects(union.astype(np.uint8))[0]
    box = tuple(slice(max(0, s.start - pad), s.stop + pad) for s, pad in zip(bb, MITOTIC_BOX_MARGIN, strict=True))
    m, m0, u = mask[box], mask_t0[box], union[box]
    s = ndi.gaussian_filter(image[box].astype(np.float32), MITOTIC_SMOOTH_SIGMA) - background
    erode, grow = MITOTIC_FOOTPRINT_ITERATIONS, MITOTIC_GROUP_DILATION
    footprint = {a: (m0 == a0) if a0 is not None else np.zeros(m.shape, bool) for a, a0 in partners}
    inner = [
        float(np.median(s[ndi.binary_erosion(footprint[a], _XY, iterations=erode)]))
        for a, _ in partners
        if footprint[a].sum() * voxel_um3 > MITOTIC_MIN_FOOTPRINT_UM3
    ]
    if not inner:
        return mask, f"refused: no partner footprint at T{ev.t0}", []
    ref = float(np.median(inner))  # an interphase nucleus's interior signal
    fg = u & (s >= MITOTIC_HAZE * ref)
    own0 = {a: ndi.binary_dilation(footprint[a], _XY, iterations=erode) for a, _ in partners}
    b0 = ndi.binary_dilation(np.isin(m0, list(ev.t0_group_labels)), _XY, iterations=grow)
    markers = np.zeros(m.shape, np.int32)
    for i, (a, _) in enumerate(partners, start=1):
        seed = (m == a) & ndi.binary_erosion(footprint[a], _XY, iterations=erode) & fg & ~b0
        if seed.sum() * voxel_um3 < MITOTIC_MIN_SEED_UM3:
            return mask, f"refused: partner {a} keeps no seed", []
        markers[seed] = i
    k_b = len(partners) + 1
    taken = np.zeros(m.shape, bool)
    for a, _ in partners:
        taken |= own0[a]
    core = fg & (s >= MITOTIC_CORE * ref)
    bseed = core & (b0 | np.isin(m, group_now)) & ~taken & (markers == 0)
    if bseed.sum() * voxel_um3 < MITOTIC_MIN_CORE_UM3:
        return mask, "refused: no chromatin found for the mitotic nucleus", []
    markers[bseed] = k_b
    flooded = watershed(-s, markers, mask=fg)

    new_ids: list[int] = []
    notes: list[str] = []

    def allocate() -> int:
        x = int(next_id) + len(new_ids)
        new_ids.append(x)
        return x

    out = m.astype(np.int64)
    out[u] = 0
    for i, (a, _) in enumerate(partners, start=1):
        out[flooded == i] = a
        # An interphase nucleus keeps its dim rim, but only where its own nucleus was at t0.
        out[(m == a) & ~fg & (out == 0) & own0[a]] = a
    region = flooded == k_b
    mitotic_id = ev.mitotic_label
    # The mitotic region may hold two separate chromatin masses (anaphase): split them,
    # the larger to the track.
    lab, n = ndi.label(region & (s >= MITOTIC_CORE * ref))
    sizes = ndi.sum(np.ones_like(lab), lab, range(1, n + 1)) * voxel_um3 if n else np.array([])
    masses = [j + 1 for j in np.argsort(sizes)[::-1] if sizes[j] >= MITOTIC_MIN_CORE_UM3]
    if len(masses) >= 2:
        mk = np.zeros(m.shape, np.int32)
        for r, j in enumerate(masses, start=1):
            mk[lab == j] = r
        parts = watershed(-s, mk, mask=region)
        used: set[int] = set()
        for r in range(1, len(masses) + 1):  # largest mass first
            piece = parts == r
            ov = sorted(((int(((m == x) & piece).sum()), x) for x in group_now if x not in used), reverse=True)
            if ov and ov[0][0] > 0:
                x = ov[0][1]
            elif mitotic_id is None or mitotic_id not in used:
                if mitotic_id is None:
                    mitotic_id = allocate()
                    notes.append(f"mitotic nucleus as new {mitotic_id}")
                x = mitotic_id
            else:
                x = allocate()
                notes.append(f"new {x} ({piece.sum() * voxel_um3:.0f} um3 mass)")
            used.add(x)
            out[piece] = x
    else:
        if mitotic_id is None:
            mitotic_id = allocate()
            notes.append(f"mitotic nucleus as new {mitotic_id}")
        out[region] = mitotic_id
    # One connected piece per object: detached slivers of a re-split object are dropped.
    for x in sorted(set(np.unique(out[u]).tolist()) - {0}):
        lab_x, nx = ndi.label(out == x)
        if nx > 1:
            keep = 1 + int(np.argmax(ndi.sum(np.ones_like(lab_x), lab_x, range(1, nx + 1))))
            out[(lab_x > 0) & (lab_x != keep)] = 0
    # The new ids may not fit the mask's dtype: widen before writing, never wrap.
    res = widened_for(copy_labels(mask), max(int(out.max()), 0))
    res[box] = out
    before = {x: round(float((m == x).sum()) * voxel_um3) for x in involved}
    after = {x: round(float((out == x).sum()) * voxel_um3) for x in sorted(set(np.unique(out[u]).tolist()) - {0})}
    return res, f"before {before} after {after}" + (f"; {'; '.join(notes)}" if notes else ""), new_ids


class MitoticResplitter:
    """Applies a :func:`plan_mitotic_resplits` plan frame by frame.

    The orchestrator hands each frame to :meth:`apply` in time order, right after the bead
    erase and before every other corrective pass, so it sees the same raw labels the plan was
    keyed on. It keeps the frames the plan names as an event's t0 -- as they came in, before
    any correction -- until the last event that needs them, and reads the image of each event
    frame from ``images`` (timepoint -> intensity volume).
    """

    def __init__(
        self,
        plan: Mapping[int, list[MitoticEvent]],
        *,
        images: Mapping[int, str | Path],
        voxel_volume_um3: float,
    ) -> None:
        self.plan = {int(t): list(evs) for t, evs in plan.items() if evs}
        self.images = {int(t): Path(p) for t, p in images.items()}
        self.voxel_volume_um3 = float(voxel_volume_um3)
        # Each t0 frame -> the last timepoint whose events need it.
        self._t0_last_use: dict[int, int] = {}
        for t, evs in self.plan.items():
            for ev in evs:
                self._t0_last_use[ev.t0] = max(self._t0_last_use.get(ev.t0, t), t)
        self._t0_masks: dict[int, np.ndarray] = {}
        self.applied = 0
        self.refused = 0
        self.new_objects = 0

    def _refuse(self, timepoint: int, ev: MitoticEvent, why: str) -> None:
        self.refused += 1
        logger.info(
            "[mitotic-resplit] T%d track %d (label %s) partners %s: refused: %s",
            timepoint,
            ev.mitotic_track,
            ev.mitotic_label,
            list(ev.partner_labels),
            why,
        )

    def apply(self, mask: np.ndarray, timepoint: int) -> np.ndarray:
        """Return ``mask`` with this timepoint's planned mitoses re-divided."""
        t = int(timepoint)
        events = self.plan.get(t, [])
        incoming = mask
        if events and isinstance(mask, LazyLabels):
            for ev in events:
                self._refuse(t, ev, "out-of-core frames are not supported")
            events = []
        if events:
            image = self._read_image(t)
            if image is None or image.shape != mask.shape:
                why = (
                    f"no intensity volume for this timepoint ({self.images.get(t)})"
                    if image is None
                    else f"image shape {image.shape} != mask shape {mask.shape}"
                )
                for ev in events:
                    self._refuse(t, ev, why)
            else:
                background = float(np.median(image[mask == 0]))
                for ev in events:
                    mask_t0 = self._t0_masks.get(ev.t0)
                    if mask_t0 is None:
                        self._refuse(t, ev, f"no mask was kept for T{ev.t0} (that frame failed to load)")
                        continue
                    mask, report, new_ids = resplit_mitosis(
                        mask,
                        mask_t0,
                        image,
                        ev,
                        background=background,
                        next_id=int(mask.max()) + 1,
                        voxel_um3=self.voxel_volume_um3,
                    )
                    if report.startswith("refused:"):
                        self._refuse(t, ev, report[len("refused: ") :])
                        continue
                    self.applied += 1
                    self.new_objects += len(new_ids)
                    logger.info(
                        "[mitotic-resplit] T%d track %d (label %s) partners %s daughters %s (%s): %s",
                        t,
                        ev.mitotic_track,
                        ev.mitotic_label,
                        list(ev.partner_labels),
                        list(ev.daughter_labels),
                        ev.reason,
                        report,
                    )
        # Footprints come from the frame AS IT CAME IN: the frame before an event is
        # uncorrected by definition, and a frame both an event and a t0 must not hand its
        # own correction to the next event.
        if t in self._t0_last_use and not isinstance(incoming, LazyLabels):
            self._t0_masks[t] = incoming
        for t0 in [k for k in self._t0_masks if self._t0_last_use[k] <= t]:
            del self._t0_masks[t0]
        return mask

    def _read_image(self, timepoint: int) -> np.ndarray | None:
        path = self.images.get(timepoint)
        if path is None:
            return None
        try:
            import tifffile

            return np.asarray(tifffile.imread(path))
        except Exception as exc:  # noqa: BLE001 -- one unreadable volume refuses its events, not the run
            logger.warning("[mitotic-resplit] T%d: cannot read %s: %s", timepoint, path, exc)
            return None

    def summary(self) -> dict[str, Any]:
        return {
            "planned_timepoints": len(self.plan),
            "events_planned": sum(len(v) for v in self.plan.values()),
            "applied": self.applied,
            "refused": self.refused,
            "new_objects": self.new_objects,
        }
