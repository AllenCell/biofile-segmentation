"""Browser review page for a ``bfs review-tracks`` case sheet (no Qt, no napari).

One card per case: an image of the frames around the case, and the same verdict fields
the napari reviewer edits. Answers are kept in the browser as they are entered, and
**Export CSV** downloads the whole sheet with them filled in, which ``bfs review-tracks``
opens like any other case sheet.
"""

from __future__ import annotations

import colorsys
import hashlib
import html
import json
import math
import os
import re
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import tifffile
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
from skimage.segmentation import find_boundaries

from bfs2.utils.xp import get_array_module
from bfs2.visualization.track_review_data import (
    EDITABLE,
    TiffSeries,
    TrackReviewData,
    case_tracker,
    first_int,
    timepoint,
)

xp = get_array_module("numpy")

FRAME_OFFSETS = (-2, -1, 0, 1, 2, 3)  # frames drawn around the case frame (see case_frames)
PANEL = 160  # pixels per view
MAX_Z_PLANES = 33  # planes read per frame for the XZ/YZ views; a thicker window skips planes
MIP_HALF_UM = 3.0
MIN_HALF_UM = 10.0  # half-width of a view when the nucleus is small or its volume is unknown
VIEWS = ("XY at the case z", "XZ (z down)", "YZ (z down)", f"XY max over +-{MIP_HALF_UM:g} um")
CHUNK = 16  # cases drawn together, so that each frame's file is opened once for all of them
_FONTS = ("DejaVuSans.ttf", "arial.ttf", "Arial.ttf")
_GAP, _BLOCK_GAP, _HEAD, _TOP = 4, 18, 22, 20
_BLOCK_W = len(VIEWS) * PANEL + (len(VIEWS) - 1) * _GAP
_RED = (255, 40, 40)
_Read = Callable[[range, slice, slice], Any]
_Frame = tuple[int, list[tuple[Any, Any]] | None, dict[int, int]]  # timepoint, views, mask label -> track id


@dataclass(frozen=True)
class ReviewPageResult:
    page: Path
    images: Path
    cases: int


def page_paths(sheet: Path) -> tuple[Path, Path]:
    """The page and image folder of a case sheet: ``cases.csv`` -> ``cases.html`` and ``cases_img/``."""
    return sheet.with_suffix(".html"), sheet.with_name(f"{sheet.stem}_img")


def _font(size: int) -> Any:
    for name in _FONTS:  # a system font where there is one: the built-in font is hard to read at this size
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _colour(label: int) -> tuple[int, int, int]:
    """One colour per label, the same in every frame, kept clear of the red centre cross."""
    hue = (int(label) * 0.6180339887) % 1.0
    if hue < 0.06 or hue > 0.94:
        hue = (hue + 0.12) % 1.0
    r, g, b = colorsys.hsv_to_rgb(hue, 0.85, 1.0)
    return int(r * 255), int(g * 255), int(b * 255)


def _half_um(volume: Any) -> float:
    """Half-width of the views in microns: 1.5 nucleus diameters, from the case's ``volume_um3``."""
    try:
        value = float(volume)
    except (TypeError, ValueError):
        return MIN_HALF_UM
    if not 0 < value < math.inf:  # also a NaN
        return MIN_HALF_UM
    return max(MIN_HALF_UM, 1.5 * (6.0 * value / math.pi) ** (1.0 / 3.0))


# A TIFF that is not one page per plane is decoded whole for every read, so the threads that
# read windows take turns: one volume in memory, not one per thread.
_WHOLE_VOLUME = threading.Lock()


def _plane_rows(page: Any, ys: slice, xs: slice) -> Any:
    """Rows ``ys`` and columns ``xs`` of one plane, decoding only the strips that hold those rows."""
    rows = page.rowsperstrip
    plain = not page.is_tiled and page.samplesperpixel == 1 and page.ndim == 2 and rows
    if not plain or len(page.dataoffsets) != math.ceil(page.shape[0] / rows):
        return page.asarray()[ys, xs]
    first = ys.start // rows
    file = page.parent.filehandle
    strips = []
    for index in range(first, (ys.stop - 1) // rows + 1):
        offset, count = page.dataoffsets[index], page.databytecounts[index]
        encoded = None  # a strip that was never written has no bytes: it decodes to None
        if offset and count:
            file.seek(offset)
            encoded = file.read(count)
        strip, _, shape = page.decode(encoded, index, jpegtables=page.jpegtables)
        # tifffile reads a missing strip as the page's nodata value (0 unless the file sets one).
        strips.append(xp.full(shape[1:3], page.nodata, page.dtype) if strip is None else strip.reshape(shape[1:3]))
    return xp.concatenate(strips)[ys.start - first * rows : ys.stop - first * rows, xs]


@contextmanager
def plane_reader(layer: Any, frame: int) -> Iterator[_Read]:
    """A reader of z planes of one timepoint of ``layer`` that opens its file once."""

    def block(zs: range, ys: slice, xs: slice) -> Any:
        return xp.asarray(layer[frame : frame + 1, zs.start : zs.stop : zs.step, ys, xs])[0]

    def one_volume_at_a_time(zs: range, ys: slice, xs: slice) -> Any:
        with _WHOLE_VOLUME:
            return block(zs, ys, xs)

    if isinstance(layer, TiffSeries):
        with tifffile.TiffFile(layer.files[frame]) as image:
            if len(image.pages) == layer.shape[1]:  # one page per plane: no scan of the file on every read
                yield lambda zs, ys, xs: xp.stack([_plane_rows(image.pages[z], ys, xs) for z in zs])
                return
        yield one_volume_at_a_time
    else:
        yield block


@dataclass(frozen=True)
class CaseWindow:
    """The block read around one case: every ``step``-th plane, and a square in y and x."""

    centre: tuple[int, int, int]  # z, y, x in voxels
    planes: int  # planes on each side of the centre plane
    step: int
    half: int  # voxels on each side in y and x
    mip: int  # planes on each side in the max projection

    @classmethod
    def around(cls, centre: Any, half_um: float, voxel_z_um: float, voxel_xy_um: float) -> CaseWindow:
        half_z = half_um / voxel_z_um
        step = max(1, math.ceil(2 * half_z / (MAX_Z_PLANES - 1)))
        return cls(
            (int(round(centre[0])), int(round(centre[1])), int(round(centre[2]))),
            int(half_z // step),
            step,
            max(1, int(round(half_um / voxel_xy_um))),
            int(round(MIP_HALF_UM / (step * voxel_z_um))),
        )

    def read(self, read: _Read, shape: tuple[int, ...], dtype: Any) -> Any:
        """(2 * planes + 1, 2 * half, 2 * half) block, zero outside the volume."""
        zc, yc, xc = self.centre
        out = xp.zeros((2 * self.planes + 1, 2 * self.half, 2 * self.half), dtype=dtype)
        inside = [j for j in range(-self.planes, self.planes + 1) if 0 <= zc + j * self.step < shape[0]]
        y0, x0 = yc - self.half, xc - self.half
        ys, ye = max(y0, 0), min(yc + self.half, shape[1])
        xs, xe = max(x0, 0), min(xc + self.half, shape[2])
        if inside and ye > ys and xe > xs:
            zs = range(zc + inside[0] * self.step, zc + inside[-1] * self.step + 1, self.step)
            out[inside[0] + self.planes : inside[-1] + self.planes + 1, ys - y0 : ye - y0, xs - x0 : xe - x0] = read(
                zs, slice(ys, ye), slice(xs, xe)
            )
        return out


@dataclass(frozen=True)
class CaseView:
    index: int
    tracker: str
    t: int
    context_t: int | None
    ids: tuple[int, ...]
    label: int | None  # the row's mask_label: the first track's mask label at the case frame
    half_um: float
    window: CaseWindow


def case_view(data: TrackReviewData, index: int) -> CaseView:
    row = data.table.frame.iloc[index]
    t, centre = data.table.position(index)
    # z = 2.75 of 3 planes is inside the volume and rounds to plane 3: keep the centre on a voxel.
    centre = [min(max(round(c), 0), size - 1) for c, size in zip(centre.tolist(), data.shape, strict=True)]
    half_um = _half_um(row.get("volume_um3", ""))
    context = str(row.get("compare_with", "")).strip()
    tokens = re.split(r"[,\s]+", str(row.get("track_ids", "")))
    return CaseView(
        index,
        case_tracker(row, data.masks),
        t,
        timepoint(context, data.manifest.ctc_origin) if context else None,
        tuple(tid for token in tokens if (tid := first_int(token)) is not None),
        first_int(row.get("mask_label", "")),
        half_um,
        CaseWindow.around(centre, half_um, data.manifest.voxel_z_um, data.manifest.voxel_xy_um),
    )


def case_frames(t: int, context_t: int | None, times: list[int]) -> list[int]:
    """The frames drawn for a case at ``t``: ``FRAME_OFFSETS`` around it.

    At either end of the run they shift to lie inside it. A context frame further away
    takes the place of the outermost frame on its side, so that it is always drawn.
    """
    last_start = max(times[0], times[-1] - len(FRAME_OFFSETS) + 1)
    start = min(max(t + FRAME_OFFSETS[0], times[0]), last_start)
    frames = list(range(start, start + len(FRAME_OFFSETS)))
    if context_t in times and context_t not in frames:
        frames[0 if context_t < start else -1] = context_t
    return frames


def _outline(labels: Any) -> Any:
    """Label ids on the inner boundary of each object in a 2-D label image, 0 elsewhere."""
    edge = find_boundaries(labels, mode="inner") & (labels > 0)
    return xp.where(edge, labels, 0)


def _views(image: Any, labels: Any, window: CaseWindow) -> list[tuple[Any, Any]]:
    """(image, outline ids) for the four views of one frame, each ``PANEL`` pixels square."""
    centre, half = window.planes, window.half
    rows = (xp.arange(PANEL) * image.shape[0] // PANEL).astype(int)  # stretch the z planes down the view
    cols = (xp.arange(PANEL) * image.shape[1] // PANEL).astype(int)
    low, high = max(0, centre - window.mip), centre + window.mip + 1
    projected = xp.zeros(labels.shape[1:], dtype=labels.dtype)
    for label in xp.unique(labels[low:high]):
        if label:
            footprint = (labels[low:high] == label).any(axis=0)
            projected[find_boundaries(footprint, mode="inner") & footprint] = label
    square = xp.ix_(cols, cols)
    side = xp.ix_(rows, cols)
    return [
        (image[centre][square], _outline(labels[centre][square])),
        (image[:, half, :][side], _outline(labels[:, half, :][side])),
        (image[:, :, half][side], _outline(labels[:, :, half][side])),
        (image[low:high].max(axis=0)[square], projected[square]),
    ]


def _read_chunk(data: TrackReviewData, cases: list[CaseView]) -> dict[int, list[_Frame]]:
    """The views of every frame of every case in ``cases``, reading each frame's files once."""
    wanted: dict[int, list[tuple[CaseView, int]]] = {}
    frames: dict[int, list[_Frame]] = {}
    for case in cases:
        shown = case_frames(case.t, case.context_t, data.times)
        frames[case.index] = [(frame, None, {}) for frame in shown]
        for k, frame in enumerate(shown):
            if frame in data.times:
                wanted.setdefault(frame, []).append((case, k))
    for frame, users in sorted(wanted.items()):
        i = data.times.index(frame)
        with ExitStack() as stack:
            image = stack.enter_context(plane_reader(data.image, i))
            masks = {
                name: stack.enter_context(plane_reader(data.masks[name], i)) for name in {c.tracker for c, _ in users}
            }
            for case, k in users:
                labels = case.window.read(masks[case.tracker], data.shape, data.masks[case.tracker].dtype)
                records = data.tracks[case.tracker][2]
                own = {int(rec.get("mask_label", tid)): tid for tid in case.ids if (rec := records.get((frame, tid)))}
                if frame == case.t and case.label and case.ids:  # the viewer's rule (display_label)
                    own = {label: tid for label, tid in own.items() if tid != case.ids[0]} | {case.label: case.ids[0]}
                pixels = case.window.read(image, data.shape, data.image.dtype)
                frames[case.index][k] = (frame, _views(pixels, labels, case.window), own)
    return frames


def _draw(case: CaseView, frames: list[_Frame], times: list[int], target: Path) -> None:
    """One case: the four views of each frame around it, with every object outlined in its own colour."""
    values = xp.concatenate([view[0].ravel() for _, views, _ in frames if views for view in views])
    low, high = (float(v) for v in xp.percentile(values, (1, 99.8)))
    high = max(high, low + 1)
    head, small = _font(15), _font(11)
    width = 2 * _BLOCK_W + _BLOCK_GAP
    height = _TOP + math.ceil(len(frames) / 2) * (_HEAD + PANEL + _BLOCK_GAP)
    canvas = Image.new("RGB", (width, height), (12, 12, 12))
    draw = ImageDraw.Draw(canvas)
    for column in range(2):
        for j, name in enumerate(VIEWS):
            x = column * (_BLOCK_W + _BLOCK_GAP) + j * (PANEL + _GAP) + 2
            draw.text((x, 2), name, fill=(170, 170, 170), font=small)
    middle = PANEL // 2
    for k, (frame, views, own) in enumerate(frames):
        block_row, block_column = divmod(k, 2)
        x0, y0 = block_column * (_BLOCK_W + _BLOCK_GAP), _TOP + block_row * (_HEAD + PANEL + _BLOCK_GAP)
        role = ""
        if frame == case.t:
            role = "  (case frame)"
        elif frame == case.context_t:
            role = "  (context frame)"
        present = f"   tracks {', '.join(str(tid) for tid in own.values())}" if own else ""
        colour = (255, 214, 10) if frame == case.t else (230, 230, 230)
        draw.text((x0, y0), f"T{frame}{role}{present}", fill=colour, font=head)
        y = y0 + _HEAD
        if views is None:
            draw.rectangle([x0, y, x0 + _BLOCK_W, y + PANEL], fill=(30, 30, 30))
            draw.text((x0 + 8, y + middle - 8), f"outside T{times[0]}-T{times[-1]}", fill=(120, 120, 120), font=small)
            continue
        for j, (image, outline) in enumerate(views):
            grey = (xp.clip((image.astype(float) - low) / (high - low), 0, 1) * 255).astype(xp.uint8)
            rgb = xp.stack([grey] * 3, axis=-1)
            for label in xp.unique(outline):
                if label:
                    edge = outline == label
                    # The case's own tracks get a thicker line than their neighbours.
                    rgb[ndimage.binary_dilation(edge) if int(label) in own else edge] = _colour(int(label))
            rgb[middle, middle - 6 : middle - 2] = rgb[middle, middle + 3 : middle + 7] = _RED
            rgb[middle - 6 : middle - 2, middle] = rgb[middle + 3 : middle + 7, middle] = _RED
            x = x0 + j * (PANEL + _GAP)
            canvas.paste(Image.fromarray(rgb), (x, y))
            if j == len(views) - 1:  # name the case's own tracks where the projection shows all of each
                for label, tid in own.items():
                    where = xp.argwhere(outline == label)
                    if len(where):
                        cy, cx = where.mean(axis=0)
                        at = (x + min(int(cx), PANEL - 24), y + min(int(cy), PANEL - 14))
                        draw.text(at, str(tid), fill=_colour(label), font=small, stroke_width=2, stroke_fill=(0, 0, 0))
            if k == 0 and j == 0:
                bar = int(round(5.0 * PANEL / (2 * case.half_um)))
                draw.rectangle([x + 6, y + PANEL - 10, x + 6 + bar, y + PANEL - 7], fill=(255, 255, 255))
                draw.text((x + 6, y + PANEL - 24), "5 um", fill=(255, 255, 255), font=small)
    canvas.save(target, quality=88)


def _case_key(frame: Any) -> list[str]:
    """What the browser stores each case's answers under: tracker and case id when they name one row.

    Otherwise the case's own position and tracks (numbered when two rows share them), never the row
    number, so that answers stay with their case when the sheet's rows are reordered.
    """
    if "case_id" in frame and frame["case_id"].str.strip().ne("").all():
        keys = (frame["tracker"] if "tracker" in frame else "") + "|" + frame["case_id"]
        if keys.is_unique:
            return keys.tolist()
    columns = [c for c in ("tracker", "timepoint", "z", "y", "x", "z_um", "y_um", "x_um", "track_ids") if c in frame]
    keys = frame[columns].astype(str).agg("|".join, axis=1)
    return (keys + "#" + keys.groupby(keys).cumcount().add(1).astype(str)).tolist()


def write_review_page(data: TrackReviewData) -> ReviewPageResult:
    """Draw every case of ``data``'s sheet and write the review page beside the sheet.

    The page and its images hold no verdicts, so an earlier build is replaced. Answers
    already in the sheet are shown as the starting values.
    """
    sheet = data.table.path
    page, images = page_paths(sheet)
    frame = data.table.frame
    # Pictures are named by row. The old page goes first, so that a build that fails leaves no
    # page, not one that shows another row's picture.
    page.unlink(missing_ok=True)
    images.mkdir(parents=True, exist_ok=True)
    names = [f"{index + 1:04d}.jpg" for index in range(len(frame))]
    # Cases close in time share frames, so they are read together.
    ordered = sorted((case_view(data, index) for index in range(len(frame))), key=lambda case: (case.t, case.index))
    chunks = [ordered[i : i + CHUNK] for i in range(0, len(ordered), CHUNK)]

    def draw_chunk(cases: list[CaseView]) -> int:
        frames = _read_chunk(data, cases)
        for case in cases:
            _draw(case, frames.pop(case.index), data.times, images / names[case.index])
        return len(cases)

    done = 0
    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as pool:
        for count in pool.map(draw_chunk, chunks):
            done += count
            print(f"Drew {done} of {len(frame)} cases", flush=True)

    columns = [*frame.columns, *(c for c in EDITABLE if c not in frame.columns)]
    keys = _case_key(frame)
    cases = [
        {"key": key, "image": f"{images.name}/{name}", "row": [str(row.get(c, "")) for c in columns]}
        for key, name, (_, row) in zip(keys, names, frame.iterrows(), strict=True)
    ]

    def script(value: Any) -> str:
        return json.dumps(value).replace("</", "<\\/")  # a "</script>" inside a note must not end the script

    answers = [
        [key, name, row[name]]
        for key, (_, row) in zip(keys, frame.iterrows(), strict=True)
        for name in EDITABLE
        if row[name]
    ]
    values = {
        "TITLE": html.escape(f"Tracking review: {sheet.name}"),
        # Changes when an answer in the sheet changes (a review saved in napari), not when rows are added.
        "REVISION": hashlib.sha256(json.dumps(answers).encode()).hexdigest()[:16],
        "CASES": script(cases),
        "COLUMNS": script(columns),
        "EDITABLE": script(list(EDITABLE)),
        "CLASSES": script(list(data.manifest.classes)),
        "STORE": "bfs_track_review_" + hashlib.sha256(str(sheet.resolve()).encode()).hexdigest()[:16],
        "EXPORT": script(f"{sheet.stem}_reviewed.csv"),
    }
    # One pass, so that a slot name inside a note is left as the reviewer typed it.
    text = re.sub(r"__([A-Z]+)__", lambda slot: values[slot.group(1)], _TEMPLATE)
    page.write_text(text, encoding="utf-8", newline="\n")
    return ReviewPageResult(page, images, len(frame))


_TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
:root { --bg:#f6f6f4; --card:#fff; --fg:#1d1d1f; --muted:#6e6e73; --line:#d9d9de; --sel:#0a84ff; --focus:#ffd60a; }
@media (prefers-color-scheme: dark) { :root { --bg:#151517; --card:#1f1f22; --fg:#f2f2f7; --muted:#a1a1a6; --line:#3a3a3e; } }
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--fg); font:14px/1.4 system-ui, -apple-system, Segoe UI, sans-serif; }
header { position:sticky; top:0; z-index:5; background:var(--bg); border-bottom:1px solid var(--line); padding:10px 16px; display:flex; gap:12px; flex-wrap:wrap; align-items:center; }
header h1 { font-size:16px; margin:0 8px 0 0; }
.progress, .keys, .small { color:var(--muted); }
.notice { flex-basis:100%; padding:6px 10px; border:1px solid var(--focus); border-radius:6px; }
.keys, .small { font-size:12px; }
button, select, input { font:inherit; padding:4px 10px; border:1px solid var(--line); background:var(--card); color:var(--fg); border-radius:6px; }
button { cursor:pointer; }
.primary { background:var(--sel); color:#fff; border-color:var(--sel); }
main { max-width:1360px; margin:0 auto; padding:12px 16px 80px; }
.card { background:var(--card); border:1px solid var(--line); border-radius:10px; margin:12px 0; padding:10px; }
.card.focus { border-color:var(--focus); box-shadow:0 0 0 2px var(--focus); }
.card img { width:100%; height:auto; display:block; border-radius:6px; background:#000; }
.what { margin:8px 0 2px; }
.info { color:var(--muted); font-size:12px; margin:2px 0; word-break:break-word; }
.chip { display:inline-block; min-width:44px; padding:1px 6px; border-radius:4px; color:#000; background:#ffd60a; font-weight:700; text-align:center; }
.answer { display:flex; flex-wrap:wrap; gap:6px 12px; align-items:center; margin-top:8px; padding-top:8px; border-top:1px solid var(--line); }
.answer button { padding:2px 9px; }
.answer button.chosen { background:var(--sel); color:#fff; border-color:var(--sel); }
.answer input, .answer select { padding:2px 6px; font-size:12px; }
</style></head><body>
<header>
  <h1>__TITLE__</h1>
  <span class="progress" id="progress"></span>
  <select id="group"><option value="">All case types</option></select>
  <label class="small"><input type="checkbox" id="unset"> only cases without a verdict</label>
  <button class="primary" id="export">Export CSV</button>
  <span class="notice" id="earlier" hidden>The answers in the sheet changed after this browser's answers were entered. It still holds its own for <b id="earlier-count"></b> cases.
    <button id="earlier-use">Use this browser's answers</button> <button id="earlier-drop">Keep the sheet's answers</button></span>
  <span class="keys">Click a case or move with N / P (or the arrow keys, J / K). G good, X bad, U unsure, C clear; a verdict moves to the next case. Tab reaches the class, the ID boxes and the notes; Esc leaves a box. Every case shows six frames, t-2 to t+3 (shifted at either end of the run; a context frame further away replaces the outermost one), each as four views centred on the case position (red cross): XY at the case z, XZ, YZ, and an XY maximum over a few planes. Each object keeps one colour across frames; the case's own track IDs are written on the last view. Answers are saved in this browser as you go: use Export CSV to get the sheet.</span>
</header>
<main id="cases"></main>
<script>
const CASES = __CASES__, COLUMNS = __COLUMNS__, EDITABLE = __EDITABLE__, CLASSES = __CLASSES__;
const STORE = "__STORE__", REVISION = "__REVISION__", EXPORT = __EXPORT__;
const at = name => COLUMNS.indexOf(name);
const cell = (c, name) => at(name) < 0 ? "" : c.row[at(name)];
// Answers entered here belong to one state of the sheet's own answers (REVISION). When the sheet
// was reviewed elsewhere since, those that differ from it are kept aside as `earlier` until the
// reviewer decides (none differ when the sheet was replaced by this browser's own export).
let saved = {}, earlier = null;
try {
  const kept = JSON.parse(localStorage.getItem(STORE) || "{}");
  if (kept.revision === REVISION) { saved = kept.answers || {}; earlier = kept.earlier || null; }
  else {
    const aside = {};
    for (const c of CASES) {
      const mine = Object.assign({}, (kept.earlier || {})[c.key], (kept.answers || {})[c.key]);
      if (Object.keys(mine).some(name => mine[name] !== cell(c, name))) aside[c.key] = mine;
    }
    if (Object.keys(aside).length) earlier = aside;
  }
} catch (e) {}
const store = () => { try { localStorage.setItem(STORE, JSON.stringify({revision: REVISION, answers: saved, earlier})); } catch (e) {} };
const esc = s => String(s ?? "").replace(/&/g, "&amp;").replace(/"/g, "&quot;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
// An answer entered here wins over the one the sheet held when the page was built.
const answer = (c, name) => (saved[c.key] || {})[name] ?? cell(c, name);
function setAnswer(c, name, value) { (saved[c.key] = saved[c.key] || {})[name] = value; store(); }
const VERDICTS = [["g", "good"], ["x", "bad"], ["u", "unsure"]];
const TEXT = [["confirmed_parent_track_id", "parent ID", 6], ["confirmed_daughter_track_ids", "daughter IDs", 10],
  ["previous_identity_track_id", "previous ID", 6], ["actual_division_timepoint", "division frame", 5], ["notes", "notes", 40]];
const groups = [...new Set(CASES.map(c => cell(c, "case_type")).filter(Boolean))];
const sel = document.getElementById("group");
groups.forEach(g => { const o = document.createElement("option"); o.value = g; o.textContent = g; sel.appendChild(o); });
let cards = [], focus = 0;

function render() {
  const main = document.getElementById("cases"); main.innerHTML = ""; cards = [];
  const g = sel.value, onlyUnset = document.getElementById("unset").checked;
  CASES.forEach((c, index) => {
    if (g && cell(c, "case_type") !== g) return;
    if (onlyUnset && answer(c, "verdict")) return;
    const card = document.createElement("section"); card.className = "card"; card.case = c;
    const head = [cell(c, "tracker"), cell(c, "case_type"), "T" + cell(c, "timepoint"),
      cell(c, "track_ids") && "tracks " + cell(c, "track_ids"), cell(c, "priority") && "priority " + cell(c, "priority"),
      cell(c, "case_id")].filter(Boolean).map(esc).join(" &middot; ");
    const lines = [["", "question"], ["Flags: ", "flags"], ["Evidence: ", "evidence"], ["Earlier notes: ", "prior_notes"]]
      .filter(([, name]) => cell(c, name))
      .map(([label, name]) => `<div class="${name === "question" ? "what" : "info"}">${label}${esc(cell(c, name))}</div>`).join("");
    const verdict = answer(c, "verdict");
    const buttons = VERDICTS.map(([key, name]) =>
      `<button data-verdict="${name}" class="${verdict === name ? "chosen" : ""}" title="${name} (${key.toUpperCase()})">${name}</button>`).join("")
      + `<button data-verdict="" title="clear (C)">&times;</button>`;
    const chosen = answer(c, "annotation_class");
    const options = [...new Set(CLASSES.concat([chosen]))].map(name =>
      `<option value="${esc(name)}" ${name === chosen ? "selected" : ""}>${esc(name) || "(no class)"}</option>`).join("");
    const boxes = TEXT.map(([name, label, size]) =>
      `<label class="small">${label} <input data-field="${name}" size="${size}" value="${esc(answer(c, name))}"></label>`).join("");
    card.innerHTML = `<img loading="lazy" src="${esc(c.image.split("/").map(encodeURIComponent).join("/"))}" alt="case ${index + 1}">
      <div class="info"><span class="chip">${index + 1}</span> ${head}</div>${lines}
      <div class="answer">${buttons}<label class="small">class <select data-field="annotation_class">${options}</select></label>${boxes}</div>`;
    card.addEventListener("click", ev => {
      setFocus(cards.indexOf(card), false);
      const b = ev.target.closest("button[data-verdict]"); if (b) setVerdict(card, b.dataset.verdict);
    });
    card.querySelectorAll("[data-field]").forEach(box =>
      box.addEventListener(box.tagName === "SELECT" ? "change" : "input", () => setAnswer(c, box.dataset.field, box.value)));
    main.appendChild(card); cards.push(card);
  });
  progress();
  if (cards.length) setFocus(Math.min(focus, cards.length - 1), false);
}
function progress() {
  const n = CASES.filter(c => answer(c, "verdict")).length;
  document.getElementById("progress").textContent = `${n} of ${CASES.length} cases have a verdict`;
}
function setFocus(i, scroll = true) {
  cards.forEach(card => card.classList.remove("focus")); focus = i;
  if (cards[i]) { cards[i].classList.add("focus"); if (scroll) cards[i].scrollIntoView({block: "start", behavior: "smooth"}); }
}
// True when the card left the list: with "only cases without a verdict" on, an answered case goes.
function setVerdict(card, verdict) {
  setAnswer(card.case, "verdict", verdict);
  card.querySelectorAll("button[data-verdict]").forEach(b => b.classList.toggle("chosen", !!verdict && b.dataset.verdict === verdict));
  progress();
  if (!verdict || !document.getElementById("unset").checked) return false;
  const i = cards.indexOf(card);
  card.remove(); cards.splice(i, 1);
  if (cards.length) setFocus(Math.min(i, cards.length - 1));  // the next case took its place
  return true;
}
function showEarlier() {
  document.getElementById("earlier").hidden = !earlier;
  if (earlier) document.getElementById("earlier-count").textContent = Object.keys(earlier).length;
}
document.getElementById("earlier-use").addEventListener("click", () => {
  for (const key in earlier) saved[key] = Object.assign({}, earlier[key], saved[key]);
  earlier = null; store(); showEarlier(); render();
});
document.getElementById("earlier-drop").addEventListener("click", () => { earlier = null; store(); showEarlier(); });
document.addEventListener("keydown", ev => {
  // The header's checkbox takes no text, so the keys keep working after it is clicked.
  const typing = ["INPUT", "SELECT", "TEXTAREA"].includes(ev.target.tagName) && ev.target.type !== "checkbox";
  if (typing) { if (ev.key === "Escape") ev.target.blur(); return; }
  if (ev.ctrlKey || ev.metaKey || ev.altKey) return;
  const k = ev.key.toLowerCase();
  if (k === "arrowdown" || k === "j" || k === "n") { setFocus(Math.min(focus + 1, cards.length - 1)); ev.preventDefault(); return; }
  if (k === "arrowup" || k === "k" || k === "p") { setFocus(Math.max(focus - 1, 0)); ev.preventDefault(); return; }
  const card = cards[focus]; if (!card) return;
  const hit = VERDICTS.find(([key]) => key === k);
  if (!hit && k !== "c") return;
  const left = setVerdict(card, hit ? hit[1] : "");
  if (hit && !left) setFocus(Math.min(focus + 1, cards.length - 1));
  ev.preventDefault();
});
sel.addEventListener("change", () => { sel.blur(); render(); });
document.getElementById("unset").addEventListener("change", render);
document.getElementById("export").addEventListener("click", () => {
  const q = v => { const s = String(v ?? ""); return /[",\r\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s; };
  const lines = [COLUMNS.map(q).join(",")].concat(CASES.map(c =>
    COLUMNS.map(name => q(EDITABLE.includes(name) ? answer(c, name) : cell(c, name))).join(",")));
  const blob = new Blob([lines.join("\n") + "\n"], {type: "text/csv"});
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = EXPORT; a.click();
});
showEarlier();
render();
</script></body></html>
"""
