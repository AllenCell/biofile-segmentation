"""Compare tracking results in napari: several trackers on the same movie, with an optional reference.

    python scripts/compare_tracking_napari.py \\
        --run "BFS denoised=<BFS tracked folder>" --run "HOCT denoised=<CTC RES folder>" \\
        [--reference "gold=<label mask folder>" [--reference-lineage <track,parent CSV or CTC track txt>]] \\
        [--image <folder of per-frame TIFFs>] [--frames A-B] [--scale 2,0.26,0.26]

Each folder is read by what it holds:
- a BFS tracked folder (tracking_data.json beside *_T####_tracked.tif): tracks, centroids and parents from the JSON;
- a Cell Tracking Challenge folder (res_track.txt or man_track.txt beside mask###.tif / man_seg###.tif): parents from
  the track file, centroids from the masks. frame_map.txt (lines "t000 T0001") maps CTC indices to frames, otherwise
  frame = index + --ctc-first-frame;
- any folder of per-frame label TIFFs named ..._T####...: one track per label, parents only from --reference-lineage.
Mask centroids are computed once and cached under ~/.cache/bfs2/compare_tracking.

Layers: the image; each folder's masks (contours, read one frame at a time), tracks with their division links, and
divisions; and every run's differences from the first run:
- "link differs": a nucleus both runs detect (centroids within --match-um in that frame) whose successors in the next
  frame, also detected by both, are different nuclei (a track switch or a different continuation);
- "division only in <run>": a division the other run does not make (no division with its mother within
  --division-um and its birth within --division-frames).
Shift-J / Shift-K step through every difference, in frame order. The script writes nothing but the centroid cache.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

FRAME_RE = re.compile(r"_T(\d{3,5})(?=[._])")
CTC_RE = re.compile(r"^(?:mask|man_seg)(\d+)\.tiff?$")
CACHE = Path.home() / ".cache/bfs2/compare_tracking"
COLS = ["track", "t", "z", "y", "x"]  # z, y, x in voxels


@dataclass
class Run:
    name: str
    kind: str  # "bfs", "ctc" or "masks"
    masks: dict[int, Path]  # frame -> label TIFF
    table: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=COLS))
    parents: dict[int, int] = field(default_factory=dict)


def frame_of(path: Path) -> int | None:
    m = FRAME_RE.search(path.name)
    return int(m.group(1)) if m else None


def read_frame_map(path: Path) -> dict[int, int]:
    """frame_map.txt: "t000 T0001" per line -> {0: 1}."""
    out = {}
    for line in path.read_text().splitlines():
        if line.strip():
            a, b = line.split()
            out[int(a[1:])] = int(b[1:])
    return out


def read_ctc_lineage(path: Path) -> dict[int, int]:
    """A CTC track file (id begin end parent per line) -> {track: parent}; 0 = no parent."""
    rows = np.loadtxt(path, dtype=int, ndmin=2)
    return {int(k): int(p) for k, _, _, p in rows}


def read_lineage(path: Path) -> dict[int, int]:
    """A track,parent CSV or a CTC track file -> {track: parent}."""
    if path.suffix == ".txt":
        return read_ctc_lineage(path)
    d = pd.read_csv(path)
    return {int(k): int(p) for k, p in zip(d.track, d.parent.fillna(0), strict=True)}


def bfs_table(path: Path) -> tuple[pd.DataFrame, dict[int, int]]:
    """tracking_data.json -> per-frame centroids (voxels) and {track: parent}."""
    tracks = json.loads(path.read_text())["tracks"]
    rows, parents = [], {}
    for k, objs in tracks.items():
        for o in objs:
            rows.append((int(k), int(o["timepoint"]), *map(float, o["centroid"])))
            if o.get("parent_id"):
                parents[int(k)] = int(o["parent_id"])
    return pd.DataFrame(rows, columns=COLS), parents


def label_centroids(m: np.ndarray, t: int) -> list[tuple]:
    zz, yy, xx = np.nonzero(m)
    if not len(zz):
        return []
    ids, inv, n = np.unique(m[zz, yy, xx], return_inverse=True, return_counts=True)
    cen = [np.bincount(inv, weights=v) / n for v in (zz, yy, xx)]
    return [(int(k), t, cen[0][i], cen[1][i], cen[2][i]) for i, k in enumerate(ids)]


def mask_table(masks: dict[int, Path]) -> pd.DataFrame:
    """Centroids of every label in every frame, read once and cached by the files' paths, sizes and times."""
    key = hashlib.sha256(
        "\n".join(
            f"{t}:{p.resolve()}:{p.stat().st_size}:{p.stat().st_mtime_ns}" for t, p in sorted(masks.items())
        ).encode()
    ).hexdigest()[:24]
    cache = CACHE / f"{key}.csv"
    if cache.exists():
        return pd.read_csv(cache)
    with ThreadPoolExecutor(8) as ex:
        rows = [
            r
            for part in ex.map(lambda tp: label_centroids(tifffile.imread(tp[1]), tp[0]), sorted(masks.items()))
            for r in part
        ]
    table = pd.DataFrame(rows, columns=COLS)
    CACHE.mkdir(parents=True, exist_ok=True)
    table.to_csv(cache, index=False)
    return table


def read_run(spec: str, ctc_first_frame: int = 1, lineage: Path | None = None) -> Run:
    """ "name=folder" -> a Run, detecting a BFS tracked folder, a CTC folder or a plain label-mask folder."""
    name, folder = spec.split("=", 1)
    folder = Path(folder)
    if (folder / "tracking_data.json").exists():
        masks = {frame_of(p): p for p in folder.glob("*_tracked.tif*") if frame_of(p) is not None}
        table, parents = bfs_table(folder / "tracking_data.json")
        return Run(name, "bfs", masks, table, parents)
    track_file = next((folder / n for n in ("res_track.txt", "man_track.txt") if (folder / n).exists()), None)
    if track_file is not None:
        fmap_path = next((p for p in (folder / "frame_map.txt", folder.parent / "frame_map.txt") if p.exists()), None)
        fmap = read_frame_map(fmap_path) if fmap_path else {}
        masks = {}
        for p in folder.iterdir():
            m = CTC_RE.match(p.name)
            if m:
                i = int(m.group(1))
                masks[fmap.get(i, i + ctc_first_frame)] = p
        return Run(name, "ctc", masks, mask_table(masks), read_ctc_lineage(track_file))
    masks = {frame_of(p): p for p in folder.glob("*.tif*") if frame_of(p) is not None}
    if not masks:
        raise SystemExit(f"{folder}: no tracking_data.json, no CTC track file and no ..._T####... TIFFs")
    return Run(name, "masks", masks, mask_table(masks), read_lineage(lineage) if lineage else {})


def divisions(table: pd.DataFrame, parents: dict[int, int]) -> pd.DataFrame:
    """One row per mother with two or more daughters: the mother's last position before the first daughter."""
    first = table.groupby("track").t.min()
    kids: dict[int, list[int]] = {}
    for k, p in parents.items():
        if p and k in first.index:
            kids.setdefault(p, []).append(k)
    rows = []
    for m, ks in kids.items():
        if len(ks) < 2:
            continue
        birth = int(min(first[k] for k in ks))
        before = table[(table.track == m) & (table.t < birth)]
        if len(before):
            r = before.loc[before.t.idxmax()]
            rows.append({"mother": m, "birth": birth, "t": int(r.t), "z": r.z, "y": r.y, "x": r.x})
    return pd.DataFrame(rows, columns=["mother", "birth", "t", "z", "y", "x"])


def match_frame(a: pd.DataFrame, b: pd.DataFrame, scale: np.ndarray, max_um: float) -> dict[int, int]:
    """One-to-one centroid matching within max_um: {a track: b track}."""
    if a.empty or b.empty:
        return {}
    d = cdist(a[["z", "y", "x"]].to_numpy() * scale, b[["z", "y", "x"]].to_numpy() * scale)
    r, c = linear_sum_assignment(np.where(d <= max_um, d, 1e9))
    return {int(a.track.iloc[i]): int(b.track.iloc[j]) for i, j in zip(r, c, strict=True) if d[i, j] <= max_um}


def successors(table: pd.DataFrame, parents: dict[int, int], t: int) -> dict[int, set[int]]:
    """{track at t: tracks at t+1 that continue it (itself, or its daughters born at t+1)}."""
    now, nxt = set(table.track[table.t == t]), table[table.t == t + 1]
    out = {k: set() for k in now}
    for k in nxt.track:
        k = int(k)
        if k in now:
            out[k].add(k)
        elif parents.get(k) in now:
            out[parents[k]].add(k)
    return out


def link_differences(a: Run, b: Run, scale: np.ndarray, match_um: float, frames: range) -> pd.DataFrame:
    """Frames where a nucleus both runs detect continues into different nuclei (both successors detected by both)."""
    rows = []
    by_a, by_b = dict(tuple(a.table.groupby("t"))), dict(tuple(b.table.groupby("t")))
    empty = pd.DataFrame(columns=COLS)
    for t in frames:
        at, bt = by_a.get(t, empty), by_b.get(t, empty)
        now = match_frame(at, bt, scale, match_um)
        nxt = match_frame(by_a.get(t + 1, empty), by_b.get(t + 1, empty), scale, match_um)
        sa, sb = successors(a.table, a.parents, t), successors(b.table, b.parents, t)
        for ka, kb in now.items():
            mapped = {nxt.get(x) for x in sa.get(ka, set())}
            if not sa.get(ka) or None in mapped or len(sa[ka]) != len(sb.get(kb, set())):
                continue  # a successor one run misses, or a division in one run: a detection or division difference
            if mapped != sb.get(kb, set()):
                r = at[at.track == ka].iloc[0]
                what = f"T{t}->T{t + 1}: {a.name} #{ka} and {b.name} #{kb} link differently"
                rows.append({"t": t, "z": r.z, "y": r.y, "x": r.x, "a_track": ka, "b_track": kb, "what": what})
    return pd.DataFrame(rows, columns=["t", "z", "y", "x", "a_track", "b_track", "what"])


def division_differences(da: pd.DataFrame, db: pd.DataFrame, scale: np.ndarray, um: float, dt: int) -> pd.DataFrame:
    """Divisions of da with no division of db whose mother is within um and birth within dt frames."""
    keep = []
    for r in da.itertuples():
        near = db[(db.birth - r.birth).abs() <= dt]
        d = np.linalg.norm((near[["z", "y", "x"]].to_numpy() - [r.z, r.y, r.x]) * scale, axis=1) if len(near) else []
        keep.append(not len(near) or float(np.min(d)) > um)
    return da[np.array(keep, bool)] if len(da) else da


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--run",
        action="append",
        required=True,
        help='"name=folder"; the first run is the one the others are compared with',
    )
    ap.add_argument("--reference", default="", help='"name=folder" of reference label masks (e.g. gold masks)')
    ap.add_argument(
        "--reference-lineage", type=Path, help="track,parent CSV or CTC track file for the reference labels"
    )
    ap.add_argument("--image", type=Path, help="folder of per-frame image TIFFs (..._T####...)")
    ap.add_argument("--frames", default="", help="A-B; default every frame the first run has")
    ap.add_argument("--scale", default="2,0.26,0.26", help="z,y,x voxel size in µm")
    ap.add_argument("--ctc-first-frame", type=int, default=1, help="frame of CTC index 000 when no frame_map.txt")
    ap.add_argument("--match-um", type=float, default=4.0)
    ap.add_argument("--division-um", type=float, default=6.0)
    ap.add_argument("--division-frames", type=int, default=2)
    return ap.parse_args(argv)


def lazy(paths: list[Path | None]):
    import dask.array as da
    from dask.delayed import delayed

    first = tifffile.imread(next(p for p in paths if p is not None))
    blank = da.zeros(first.shape, dtype=first.dtype)
    return da.stack(
        [blank if p is None else da.from_delayed(delayed(tifffile.imread)(p), first.shape, first.dtype) for p in paths]
    )


def build(a, viewer=None):
    """Every layer and the Shift-J/K stepper; returns (viewer, differences) so a test can drive it."""
    import napari

    scale = np.array([float(v) for v in a.scale.split(",")])
    runs = [read_run(s, a.ctc_first_frame) for s in a.run]
    ref = read_run(a.reference, a.ctc_first_frame, a.reference_lineage) if a.reference else None
    lo, hi = (int(v) for v in a.frames.split("-")) if a.frames else (min(runs[0].masks), max(runs[0].masks))
    frames = list(range(lo, hi + 1))
    viewer = viewer or napari.Viewer(title=f"Tracking comparison T{lo}-T{hi}")
    common = {"scale": scale, "translate": (lo, 0, 0, 0)}
    if a.image:
        imgs = {frame_of(p): p for p in a.image.glob("*.tif*") if frame_of(p) is not None}
        viewer.add_image(lazy([imgs.get(t) for t in frames]), name="image", colormap="gray", cache=True, **common)
    for i, r in enumerate([*runs, *([ref] if ref else [])]):
        is_ref = r is ref
        labels = viewer.add_labels(
            lazy([r.masks.get(t) for t in frames]),
            name=f"{r.name} masks",
            cache=True,
            opacity=0.35 if is_ref else 0.7,
            visible=is_ref or i < 2,
            **common,
        )
        if not is_ref:
            labels.contour = 1
        q = r.table[r.table.t.between(lo, hi)].sort_values(["track", "t"])
        present = set(q.track.astype(int))
        graph = {k: [p] for k, p in r.parents.items() if p and k in present and p in present}
        viewer.add_tracks(
            q[COLS].to_numpy(float),
            graph=graph,
            name=f"{r.name} tracks",
            scale=(1, *scale),
            tail_length=12,
            colormap="viridis" if is_ref else "hsv",
            visible=i < 2 or is_ref,
        )
        dv = divisions(r.table, r.parents)
        dv = dv[dv.t.between(lo, hi)]
        viewer.add_points(
            dv[["t", "z", "y", "x"]].to_numpy(float),
            name=f"{r.name} divisions",
            scale=(1, *scale),
            size=6,
            face_color="gold" if is_ref else "black",
            out_of_slice_display=True,
            visible=i < 2 or is_ref,
        )
    diffs = []
    base = runs[0]
    for r in runs[1:]:
        ld = link_differences(base, r, scale, a.match_um, range(lo, hi))
        da_, db_ = divisions(base.table, base.parents), divisions(r.table, r.parents)
        only = [
            (x, division_differences(x_div, y_div, scale, a.division_um, a.division_frames))
            for x, x_div, y_div in ((base, da_, db_), (r, db_, da_))
        ]
        for name, d, color in [(f"links differ: {base.name} vs {r.name}", ld, "#00e5ff")] + [
            (f"division only in {x.name} (vs {(r if x is base else base).name})", d[d.t.between(lo, hi)], "#d62728")
            for x, d in only
        ]:
            viewer.add_points(
                d[["t", "z", "y", "x"]].to_numpy(float).reshape(-1, 4),
                name=name,
                scale=(1, *scale),
                size=8,
                face_color="transparent",
                border_color=color,
                border_width=0.2,
                out_of_slice_display=True,
            )
            diffs += [
                (int(row.t), np.array([row.t, row.z, row.y, row.x], float), getattr(row, "what", name))
                for row in d.itertuples()
            ]
    diffs.sort(key=lambda x: x[0])
    state = {"i": -1}

    def go(step: int) -> None:
        if not diffs:
            viewer.text_overlay.text = "no differences"
            return
        state["i"] = (state["i"] + step) % len(diffs)
        _, at, text = diffs[state["i"]]
        viewer.dims.set_point(0, float(at[0]))
        viewer.dims.set_point(1, float(at[1] * scale[0]))
        viewer.camera.center = (float(at[2] * scale[1]), float(at[3] * scale[2]))
        viewer.text_overlay.text = f"{state['i'] + 1}/{len(diffs)}  {text}"

    viewer.bind_key("Shift-J", lambda v: go(1), overwrite=True)
    viewer.bind_key("Shift-K", lambda v: go(-1), overwrite=True)
    viewer.text_overlay.visible = True
    viewer.text_overlay.text = f"Shift-J / Shift-K: {len(diffs)} differences, in frame order"
    return viewer, go, diffs


def main() -> None:
    import napari

    build(parse())
    napari.run()


if __name__ == "__main__":
    main()
