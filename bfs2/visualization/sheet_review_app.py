"""The contact-sheet review window.

Deliberately thin: every decision lives in :mod:`sheet_review`,
:mod:`sheet_geometry` and :mod:`sheet_review_keys`, which are pure and tested on
CI where no Qt binding is installed. What is left here is widget construction,
event routing and painting.

Qt is reached through ``qtpy`` only, never PySide6 directly, and every enum is
scoped (``Qt.Key.Key_Right``, not ``Qt.Key_Right``) — PySide6 resolves scoped
enums on the class but not on an instance, and the unscoped spelling raises.
"""

from __future__ import annotations

import html
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from qtpy.QtCore import QPoint, QRect, Qt
from qtpy.QtGui import QColor, QImage, QKeyEvent, QPainter, QPen, QPixmap
from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDockWidget,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from bfs2.visualization.contact_sheet import DISAGREEMENT_RGB, UNCERTAIN_RGB
from bfs2.visualization.sheet_geometry import SheetGeometry, load_sheet_geometry
from bfs2.visualization.sheet_review import (
    ReviewSession,
    append_corrections_to_annotations,
    describe_session,
    save_review_sidecar,
    suggest_mask_qc,
)
from bfs2.visualization.sheet_review_keys import ShortcutMap, resolve_shortcuts

logger = logging.getLogger(__name__)

SELECTION_RGB = (255, 144, 0)
SELECTION_WIDTH = 4
SUGGESTION_RGB = (0, 176, 255)
# Outline widths, outermost to innermost.
OVERSIZED_WIDTH = 2
CLASS_WIDTH = 2
QC_WIDTH = 2


def numpy_to_pixmap(image: np.ndarray) -> QPixmap:
    """RGB uint8 array -> QPixmap.

    ``.copy()`` is load-bearing: QImage wraps the buffer without owning it, so
    without it the pixmap outlives the array and paints freed memory.
    """
    array = np.ascontiguousarray(np.asarray(image, dtype=np.uint8))
    if array.ndim == 2:
        array = np.stack([array] * 3, axis=-1)
    height, width = array.shape[:2]
    # PySide6's stubs list no memoryview overload, but the buffer form is the one that
    # avoids a copy and the docstring above depends on it: the array must outlive the
    # QImage. bytes(array.data) would type-check and silently copy every frame instead.
    qimage = QImage(array.data, width, height, 3 * width, QImage.Format.Format_RGB888)  # type: ignore[call-overload]
    return QPixmap.fromImage(qimage.copy())


# Zoom limits. The lower bound exists so a whole 10x10 sheet fits on screen —
# that is the point of zooming out, since clicking a distant tile directly beats
# arrowing to it. The upper bound is where a 144px thumbnail stops gaining detail.
MIN_SCALE = 0.1
MAX_SCALE = 4.0
ZOOM_STEP = 1.15

# How far the mouse may move between press and release and still count as a click
# rather than a pan. Below this, a hand tremor on a click would start a drag and
# swallow the selection.
DRAG_THRESHOLD_PX = 4


# The outline colours the view draws for its own meanings. A class colour that
# collides with one of these makes "annotated as X" indistinguishable from
# "selected" or "we suggest a flag", so class colours are pushed away from them.
RESERVED_RGB: tuple[tuple[int, int, int], ...] = (
    SELECTION_RGB,
    SUGGESTION_RGB,
    DISAGREEMENT_RGB,
    UNCERTAIN_RGB,
)
# How far apart, as a sum of per-channel differences, a class colour must be
# from every reserved colour. Roughly "not obviously the same colour".
MIN_RGB_SEPARATION = 120

# One colour per QC flag, drawn dashed so the style already says "QC" and the
# colour only has to say which. Picked to sit clear of RESERVED_RGB and of each
# other; a flag with no entry falls back to grey rather than going undrawn,
# because an undrawn flag reads as an unflagged tile.
QC_RGB: dict[str, tuple[int, int, int]] = {
    "ok": (60, 200, 120),
    "missing_nucleus": (200, 60, 200),
    "partial_nucleus": (150, 100, 255),
    "bad_mask": (255, 90, 140),
    "resegmented": (0, 200, 200),
}
QC_FALLBACK_RGB = (170, 170, 170)

# A nucleus this much larger than the typical one in its stack is usually two
# nuclei in one mask. Outlined in its own colour so the eye lands on it without
# reading the caption: at a 144px tile the V/V number is four characters.
OVERSIZED_VV = 1.5
OVERSIZED_RGB = (255, 120, 0)


def qc_rgb(flag: str) -> tuple[int, int, int]:
    """The outline colour for a QC flag; grey for anything unmapped."""
    return QC_RGB.get(str(flag), QC_FALLBACK_RGB)


def rgb_from_hex(value: str, fallback: tuple[int, int, int] = (200, 200, 200)) -> tuple[int, int, int]:
    """``#rrggbb`` -> ``(r, g, b)``. Falls back rather than raising on junk."""
    text = str(value or "").strip().lstrip("#")
    if len(text) == 3:
        text = "".join(c * 2 for c in text)
    if len(text) != 6:
        return fallback
    try:
        return (int(text[0:2], 16), int(text[2:4], 16), int(text[4:6], 16))
    except ValueError:
        return fallback


def distinct_from_reserved(
    rgb: tuple[int, int, int],
    reserved: tuple[tuple[int, int, int], ...] = RESERVED_RGB,
    minimum: int = MIN_RGB_SEPARATION,
) -> tuple[int, int, int]:
    """Nudge ``rgb`` away from the view's own outline colours.

    A template is free to colour a class the same orange the selection uses,
    and then an annotated tile and the current tile draw the same box. Rotating
    the channels moves the colour off the reserved one while keeping it a
    recognisable variant of what the template asked for; if a rotation still
    collides the colour is darkened, which always separates it from the bright
    reserved set.
    """

    def far_enough(candidate: tuple[int, int, int]) -> bool:
        return all(sum(abs(a - b) for a, b in zip(candidate, other, strict=True)) >= minimum for other in reserved)

    if far_enough(rgb):
        return rgb
    r, g, b = rgb
    for candidate in ((b, r, g), (g, b, r)):
        if far_enough(candidate):
            return candidate
    darkened = (r // 3, g // 3, b // 3)
    return darkened if far_enough(darkened) else (60, 60, 60)


# Gap between pages in the filmstrip, in image pixels, and the divider drawn in
# it. Wide enough that a page boundary is never mistaken for a tile boundary.
PAGE_GAP = 48
PAGE_DIVIDER_RGB = (110, 110, 110)


@dataclass
class PagePlacement:
    """One sheet page and where it sits in the filmstrip's image coordinates."""

    sheet_file: str
    pixmap: Any
    geometry: SheetGeometry | None
    x: int

    def contains(self, image_x: float) -> bool:
        return self.x <= image_x < self.x + self.pixmap.width()


def lay_out_pages(pages: list[tuple[str, Any, SheetGeometry | None]], gap: int = PAGE_GAP) -> list[PagePlacement]:
    """Place every page in one row, first on the left, in export order.

    Pure so the arithmetic can be checked without a window: a wrong offset
    puts clicks on the neighbouring page, which looks like tiles selecting the
    wrong object rather than like a layout bug.
    """
    placements: list[PagePlacement] = []
    x = 0
    for sheet_file, pixmap, geometry in pages:
        if pixmap is None:
            continue
        placements.append(PagePlacement(sheet_file, pixmap, geometry, x))
        x += pixmap.width() + gap
    return placements


class SheetPageView(QWidget):
    """One sheet PNG: zoomable, pannable, with the current tile outlined.

    The pixmap is drawn scaled rather than kept in a QGraphicsView, because
    everything else here works in tile coordinates and a scene transform would
    mean converting in both directions on every hit test and every box.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._pages: list[PagePlacement] = []
        self._content = (1, 1)
        self._selected: tuple[str, int, int] | None = None
        self._suggested: set[tuple[str, int, int]] = set()
        # (row, col) -> outline colour. Class boxes say "already annotated, as
        # this"; QC boxes say "flagged, as this". Kept apart so a tile can carry
        # both at once, which is common: a corrected class on a partial nucleus.
        self._class_boxes: dict[tuple[str, int, int], tuple[int, int, int]] = {}
        self._qc_boxes: dict[tuple[str, int, int], tuple[int, int, int]] = {}
        self._oversized: set[tuple[str, int, int]] = set()
        self._scale = 1.0
        self._press_pos: QPoint | None = None
        self._panning = False
        self.on_tile_clicked: Callable[[str, int, int], None] | None = None  # set by the window
        self.on_scale_changed: Callable[[float], None] | None = None
        # The scroll area this sits in, so a drag can move its bars. Set by the
        # window right after construction.
        self.scroll_area: Any = None
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # the window owns the keyboard
        self.setCursor(Qt.CursorShape.OpenHandCursor)

    # -- content ---------------------------------------------------------- #
    def set_pages(self, placements: list[PagePlacement]) -> None:
        """Show every page at once, laid out left to right.

        Paging with PgUp/PgDn made finding a tile a hunt through pages you
        could not see. With the whole export on one canvas, zooming out and
        clicking is one action, and panning replaces paging entirely.
        """
        self._pages = list(placements)
        if self._pages:
            width = max(p.x + p.pixmap.width() for p in self._pages)
            height = max(p.pixmap.height() for p in self._pages)
            self._content = (width, height)
        else:
            self._content = (1, 1)
        self._apply_size()
        self.update()

    def page_at(self, image_x: float) -> PagePlacement | None:
        for placement in self._pages:
            if placement.contains(image_x):
                return placement
        return None

    def set_selection(self, row_col: tuple[str, int, int] | None) -> None:
        self._selected = row_col
        self.update()

    def set_class_boxes(self, boxes: dict[tuple[str, int, int], tuple[int, int, int]]) -> None:
        self._class_boxes = dict(boxes)
        self.update()

    def set_qc_boxes(self, boxes: dict[tuple[str, int, int], tuple[int, int, int]]) -> None:
        self._qc_boxes = dict(boxes)
        self.update()

    def set_oversized(self, cells: set[tuple[str, int, int]]) -> None:
        self._oversized = set(cells)
        self.update()

    def set_suggestions(self, cells: set[tuple[str, int, int]]) -> None:
        self._suggested = set(cells)
        self.update()

    # -- zoom ------------------------------------------------------------- #
    @property
    def scale(self) -> float:
        return self._scale

    def _apply_size(self) -> None:
        width, height = self._content
        self.setFixedSize(max(1, int(width * self._scale)), max(1, int(height * self._scale)))

    def set_scale(self, scale: float, anchor: QPoint | None = None) -> None:
        """Zoom, keeping ``anchor`` (a point on this widget) under the cursor.

        Without the anchor the view drifts away from whatever the reviewer was
        looking at on every wheel notch, which is worse than not zooming.
        """
        new_scale = max(MIN_SCALE, min(MAX_SCALE, float(scale)))
        if abs(new_scale - self._scale) < 1e-9 or not self._pages:
            return
        old_scale = self._scale
        self._scale = new_scale
        self._apply_size()

        if anchor is not None and self.scroll_area is not None:
            # The image point under the cursor must land under it again.
            image_x = anchor.x() / old_scale
            image_y = anchor.y() / old_scale
            bars = (self.scroll_area.horizontalScrollBar(), self.scroll_area.verticalScrollBar())
            bars[0].setValue(int(bars[0].value() + image_x * new_scale - anchor.x()))
            bars[1].setValue(int(bars[1].value() + image_y * new_scale - anchor.y()))
        self.update()
        if self.on_scale_changed is not None:
            self.on_scale_changed(self._scale)

    def fit_to(self, width: int, height: int) -> None:
        """Scale so the whole filmstrip fits — how a reviewer finds a distant tile."""
        content_w, content_h = self._content
        if not self._pages or content_w <= 0 or content_h <= 0:
            return
        self.set_scale(min(width / content_w, height / content_h))

    def fit_page_to(self, width: int, height: int, sheet_file: str) -> None:
        """Scale so one page fills the viewport, for working within it."""
        page = next((p for p in self._pages if p.sheet_file == sheet_file), None)
        if page is None or page.pixmap.width() == 0 or page.pixmap.height() == 0:
            return
        self.set_scale(min(width / page.pixmap.width(), height / page.pixmap.height()))

    def wheelEvent(self, event) -> None:  # noqa: N802 - Qt's name
        """Wheel zooms. Ctrl/Shift are left to the scroll area for plain scrolling."""
        if event.modifiers() != Qt.KeyboardModifier.NoModifier:
            event.ignore()
            return
        delta = event.angleDelta().y()
        if not delta:
            event.ignore()
            return
        position = event.position().toPoint() if hasattr(event, "position") else event.pos()
        self.set_scale(self._scale * (ZOOM_STEP if delta > 0 else 1 / ZOOM_STEP), anchor=position)
        event.accept()

    # -- click vs drag ------------------------------------------------------ #
    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt's name
        if event.button() != Qt.MouseButton.LeftButton:
            return
        self._press_pos = event.position().toPoint() if hasattr(event, "position") else event.pos()
        self._panning = False

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 - Qt's name
        if self._press_pos is None or self.scroll_area is None:
            return
        position = event.position().toPoint() if hasattr(event, "position") else event.pos()
        delta = position - self._press_pos
        if not self._panning and max(abs(delta.x()), abs(delta.y())) < DRAG_THRESHOLD_PX:
            return  # still within the wobble a click allows
        self._panning = True
        self.setCursor(Qt.CursorShape.ClosedHandCursor)
        # The widget moves under the viewport, so the press point stays put in
        # widget coordinates — scroll by the delta rather than tracking it.
        bars = (self.scroll_area.horizontalScrollBar(), self.scroll_area.verticalScrollBar())
        bars[0].setValue(bars[0].value() - delta.x())
        bars[1].setValue(bars[1].value() - delta.y())

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 - Qt's name
        was_panning, press = self._panning, self._press_pos
        self._panning = False
        self._press_pos = None
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        if was_panning or press is None:
            return  # a pan is not a selection
        if self.on_tile_clicked is None:
            return
        position = event.position() if hasattr(event, "position") else event.pos()
        image_x, image_y = position.x() / self._scale, position.y() / self._scale
        page = self.page_at(image_x)
        if page is None or page.geometry is None:
            return
        # Hit-tested in the page's OWN coordinates: the filmstrip offset has to
        # come off first, or every click past the first page lands on a tile of
        # the wrong one and reads as tiles selecting the wrong object.
        hit = page.geometry.hit_test(image_x - page.x, image_y)
        if hit is not None:
            self.on_tile_clicked(page.sheet_file, *hit)

    # -- painting ----------------------------------------------------------- #
    def paintEvent(self, event) -> None:  # noqa: N802 - Qt's name
        painter = QPainter(self)
        try:
            if not self._pages:
                return
            # Without this the scaled draw is nearest-neighbour, and a sheet
            # zoomed out to fit aliases into noise — which is exactly the
            # view a reviewer uses to spot the tile they want.
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
            for page in self._pages:
                target = QRect(
                    int(page.x * self._scale),
                    0,
                    max(1, int(page.pixmap.width() * self._scale)),
                    max(1, int(page.pixmap.height() * self._scale)),
                )
                painter.drawPixmap(target, page.pixmap)
                if page.x:
                    # A divider in the gap, so a page boundary is never read as
                    # a tile boundary when zoomed out.
                    pen = QPen(QColor(*PAGE_DIVIDER_RGB))
                    pen.setWidth(1)
                    painter.setPen(pen)
                    divider = int((page.x - PAGE_GAP // 2) * self._scale)
                    painter.drawLine(divider, 0, divider, int(self._content[1] * self._scale))
            # Outermost first, so each stays visible when a tile carries
            # several: class at the tile edge, QC dashed just inside it,
            # suggestion inside that, selection innermost and thickest.
            for cell in sorted(self._oversized):
                self._draw_box(painter, *cell, OVERSIZED_RGB, OVERSIZED_WIDTH)
            for cell, rgb in sorted(self._class_boxes.items()):
                self._draw_box(painter, *cell, rgb, CLASS_WIDTH, inset=OVERSIZED_WIDTH)
            for cell, rgb in sorted(self._qc_boxes.items()):
                self._draw_box(painter, *cell, rgb, QC_WIDTH, inset=OVERSIZED_WIDTH + CLASS_WIDTH + 1, dashed=True)
            for cell in sorted(self._suggested):
                self._draw_box(painter, *cell, SUGGESTION_RGB, 2, inset=OVERSIZED_WIDTH + CLASS_WIDTH + QC_WIDTH + 2)
            if self._selected is not None:
                self._draw_box(
                    painter,
                    *self._selected,
                    SELECTION_RGB,
                    SELECTION_WIDTH,
                    inset=OVERSIZED_WIDTH + CLASS_WIDTH + QC_WIDTH + 4,
                )
        finally:
            painter.end()

    def _draw_box(
        self,
        painter: QPainter,
        sheet_file: str,
        row: int,
        col: int,
        rgb: tuple[int, int, int],
        width: int,
        inset: int = 0,
        dashed: bool = False,
    ) -> None:
        page = next((p for p in self._pages if p.sheet_file == sheet_file), None)
        if page is None or page.geometry is None:
            return
        x, y, w, h = page.geometry.tile_rect(row, col)
        x += page.x
        # Scaled with the image, but the pen is not: a 4px outline stays 4px on
        # screen, so the selection is still findable when zoomed out to fit.
        left, top = int(x * self._scale), int(y * self._scale)
        # The LAST pixel of the tile, not the exclusive edge: x + w is the first
        # pixel of the gutter, so drawing to it puts the stroke outside the tile.
        right = int((x + w) * self._scale) - 1
        bottom = int((y + h) * self._scale) - 1
        pen = QPen(QColor(*rgb))
        pen.setWidth(width)
        if dashed:
            # Dashed, not merely another colour: the QC vocabulary is longer
            # than the number of colours that stay tellable apart at this size,
            # so the style says "this is a QC flag" and the colour says which.
            pen.setStyle(Qt.PenStyle.DashLine)
        painter.setPen(pen)
        # A pen straddles the path it is given, half its width each side, so a
        # rect on the tile boundary paints into the gutter -- which at a 4px
        # gutter means over the neighbouring tile. Inset by half the pen (rounded
        # up) so the whole stroke lands inside the tile, and clamp so a thick
        # pen on a small tile still cannot invert the rect.
        # A pen of width n straddles its path by floor(n/2) on each side, so
        # that is what has to be left between the path and the tile edge.
        half = width // 2
        pad = inset + half
        x0, y0 = left + pad, top + pad
        x1, y1 = right - pad, bottom - pad
        if x1 <= x0 or y1 <= y0:
            # Too small to inset: draw the tile's own bounds rather than nothing,
            # so a selection never silently disappears when zoomed far out.
            x0, y0, x1, y1 = left, top, max(left, right - 1), max(top, bottom - 1)
        painter.drawRect(QRect(QPoint(x0, y0), QPoint(x1, y1)))

    def selection_rect_on_widget(self) -> QRect | None:
        """Where the selection is in widget coordinates, for scrolling to it."""
        if self._selected is None:
            return None
        sheet_file, row, col = self._selected
        page = next((p for p in self._pages if p.sheet_file == sheet_file), None)
        if page is None or page.geometry is None:
            return None
        x, y, w, h = page.geometry.tile_rect(row, col)
        x += page.x
        return QRect(int(x * self._scale), int(y * self._scale), int(w * self._scale), int(h * self._scale))


def _esc(value: str) -> str:
    """Escape a template-supplied string for the rich-text legend.

    Class names, QC values and colours all come from an annotations JSON on
    disk, so a name containing ``<`` or a colour containing ``"`` would break
    out of the markup and silently mangle the legend. ``quote=True`` matters:
    the colour is interpolated into a ``style="..."`` attribute.
    """
    return html.escape(str(value), quote=True)


def _swatch(rgb: tuple[int, int, int], label: str) -> str:
    """One colour key as HTML, so the legend shows the actual colour drawn."""
    return (
        f'<span style="background:rgb{rgb};color:rgb{rgb};border:1px solid #888;">&nbsp;&nbsp;&nbsp;</span>'
        f"&nbsp;{label}"
    )


def build_legend_html(shortcuts: ShortcutMap, class_colors: dict[str, str] | None = None) -> str:
    """The keyboard map and what each outline colour means.

    Written from the resolved ShortcutMap rather than from the template, so a QC
    key that moved because a class claimed it is shown where it actually ended
    up — a legend that disagrees with the keyboard is worse than none.
    """
    colors = {k.lower(): v for k, v in (class_colors or {}).items()}

    def class_row(key: str, name: str) -> str:
        hex_color = colors.get(name.lower())
        dot = f'<span style="color:{_esc(hex_color)};">&#9632;</span> ' if hex_color else ""
        return f"<b>{_esc(key.upper())}</b>&nbsp;{dot}{_esc(name)}"

    class_keys = "&nbsp;&nbsp;|&nbsp;&nbsp;".join(
        class_row(key, name) for key, name in sorted(shortcuts.classes.items(), key=lambda kv: kv[1])
    )
    qc_keys = "&nbsp;&nbsp;|&nbsp;&nbsp;".join(
        f"<b>{_esc(key.upper())}</b>&nbsp;{_esc(value.replace('_', ' '))}"
        for key, value in sorted(shortcuts.qc.items(), key=lambda kv: kv[1])
    )
    outlines = "&nbsp;&nbsp;&nbsp;".join(
        [
            _swatch(SELECTION_RGB, "current tile"),
            _swatch(SUGGESTION_RGB, "suggested QC flag"),
            _swatch(DISAGREEMENT_RGB, "you and the model disagree"),
            _swatch(UNCERTAIN_RGB, "model was uncertain"),
            _swatch(OVERSIZED_RGB, f"V/V &ge; {OVERSIZED_VV} (often two nuclei in one mask)"),
        ]
    )
    # The class swatches use the same nudged colours the view draws, so the key
    # cannot show one colour while the tile is outlined in another.
    annotated = "&nbsp;&nbsp;&nbsp;".join(
        _swatch(distinct_from_reserved(rgb_from_hex(colors[name.lower()])), _esc(name))
        for name in sorted(shortcuts.classes.values())
        if name.lower() in colors
    )
    flagged = "&nbsp;&nbsp;&nbsp;".join(
        _swatch(qc_rgb(value), _esc(value.replace("_", " "))) for value in sorted(set(shortcuts.qc.values()))
    )
    displaced = ""
    if shortcuts.displaced:
        moved = ", ".join(f"{_esc(qc.replace('_', ' '))} is not on '{_esc(key)}'" for key, qc in shortcuts.displaced)
        displaced = f"<br><i>Moved to avoid a class key: {moved}</i>"

    return (
        "<div style='line-height:1.5'>"
        f"<b>Assign a class</b><br>{class_keys or '<i>no template shortcuts available</i>'}<br>"
        f"<b>Flag the mask</b><br>{qc_keys}{displaced}<br>"
        "<b>Move</b><br>"
        "<b>&larr; &rarr;</b>&nbsp;previous / next tile"
        "&nbsp;&nbsp;|&nbsp;&nbsp;<b>&uarr; &darr;</b>&nbsp;previous / next row"
        "&nbsp;&nbsp;|&nbsp;&nbsp;<b>PgUp / PgDn</b>&nbsp;<b>previous / next sheet page</b>"
        "&nbsp;&nbsp;|&nbsp;&nbsp;<b>Backspace</b>&nbsp;undo tile"
        "&nbsp;&nbsp;|&nbsp;&nbsp;<b>Esc</b>&nbsp;clear flag<br>"
        "<b>Canvas</b><br>"
        "<b>wheel</b>&nbsp;zoom&nbsp;&nbsp;|&nbsp;&nbsp;<b>drag</b>&nbsp;pan"
        "&nbsp;&nbsp;|&nbsp;&nbsp;<b>click</b>&nbsp;select"
        "&nbsp;&nbsp;|&nbsp;&nbsp;<b>+ / -</b>&nbsp;zoom&nbsp;&nbsp;|&nbsp;&nbsp;<b>0</b>&nbsp;fit page"
        "&nbsp;&nbsp;|&nbsp;&nbsp;<b>9</b>&nbsp;fit all pages<br>"
        "<i>Every sheet is laid out left to right; zoom out and click any tile on any page.</i><br>"
        f"<b>Outlines</b><br>{outlines}<br>"
        + (f"<b>Annotated as</b> (solid outline)<br>{annotated}<br>" if annotated else "")
        + (f"<b>QC flag</b> (dashed outline)<br>{flagged}" if flagged else "")
        + "</div>"
    )


class SheetReviewWindow(QMainWindow):
    """Step through an exported contact sheet and correct it."""

    def __init__(
        self,
        session: ReviewSession,
        annotations_path: str | Path,
        class_shortcuts: dict[str, str] | None = None,
        reviewer: str = "",
        inspector: Any = None,
        reseg: Any = None,
        class_colors: dict[str, str] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.class_colors = class_colors or {}
        self.session = session
        self.annotations_path = Path(annotations_path)
        self.reviewer = reviewer
        # None when no raw/mask directory was given: reviewing works without one,
        # and the button says so rather than failing at click time.
        self.inspector = inspector
        # Likewise for re-segmentation, which additionally needs CuPy + cellpose.
        self.reseg = reseg
        self._proposal: Any = None
        # View-only: filtering narrows which pages are drawn, never which items
        # the session holds, so a correction made under one filter is still
        # saved under another.
        self._class_filter = ""
        self._sheet_sets: list[Any] = []
        self._proposals: dict[str, Any] = {}
        self._reseg_thread: Any = None
        self._reseg_worker: Any = None
        self.shortcuts: ShortcutMap = resolve_shortcuts(class_shortcuts)
        self._geometry: SheetGeometry | None = None
        self._page_file: str | None = None
        self._pixmap_cache: dict[str, QPixmap] = {}

        self.setWindowTitle(f"Contact sheet review — {session.version_dir.name}")
        self._build()
        # The same class keys work in the napari window, so an object that can
        # only be called in 3D is called there rather than after a round trip
        # back to this window.
        if self.inspector is not None and self.shortcuts.classes:
            self.inspector.set_class_shortcuts(self.shortcuts.classes, self._assign_class_from_viewer)
        self._refresh(reload_page=True)

    # -- construction ----------------------------------------------------- #
    def _build(self) -> None:
        self.view = SheetPageView()
        self.view.on_tile_clicked = self._on_tile_clicked

        self.scroll = QScrollArea()
        self.scroll.setWidget(self.view)
        self.scroll.setWidgetResizable(False)
        # The view pans by moving these bars, and zooms about the cursor by
        # adjusting them — so it needs the area, not just to live inside it.
        self.view.scroll_area = self.scroll
        self.view.on_scale_changed = self._on_scale_changed
        scroll = self.scroll

        self.info = QLabel("")
        self.info.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.info.setWordWrap(True)

        # The full key map and colour key, rather than a count of bindings —
        # nothing else on screen says what 'h' does or why a tile is outlined red.
        self.keys_label = QLabel(build_legend_html(self.shortcuts, self.class_colors))
        self.keys_label.setWordWrap(True)
        self.keys_label.setTextFormat(Qt.TextFormat.RichText)

        # Which export is on screen, and which class folders of it. The reviewer
        # would otherwise have to relaunch the window against another index CSV
        # to see the predictions or the disagreements at all.
        self.set_selector = QComboBox()
        self.set_selector.setToolTip("Which exported set of contact sheets to review")
        self.class_selector = QComboBox()
        self.class_selector.setToolTip(
            "Show only these class folders. Filtering hides pages; it never drops corrections."
        )
        for widget in (self.set_selector, self.class_selector):
            widget.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # the window owns the keyboard
        self._populate_set_selector()
        self.set_selector.currentIndexChanged.connect(self._on_set_changed)
        self.class_selector.currentIndexChanged.connect(self._on_class_changed)

        picker_row = QHBoxLayout()
        picker_row.addWidget(QLabel("Sheets"))
        picker_row.addWidget(self.set_selector, stretch=1)
        picker_row.addWidget(QLabel("Class"))
        picker_row.addWidget(self.class_selector, stretch=1)

        self.zoom_label = QLabel("100%")
        zoom_out = QPushButton("-")
        zoom_in = QPushButton("+")
        zoom_fit = QPushButton("Fit page")
        zoom_all = QPushButton("Fit all pages")
        zoom_all.setToolTip("Zoom out to every sheet at once, then click the tile you want")
        zoom_out.clicked.connect(lambda: self.view.set_scale(self.view.scale / ZOOM_STEP))
        zoom_in.clicked.connect(lambda: self.view.set_scale(self.view.scale * ZOOM_STEP))
        zoom_fit.clicked.connect(self._fit_page)
        zoom_all.clicked.connect(self._fit_all)
        for button in (zoom_out, zoom_in, zoom_fit, zoom_all):
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # keep the keyboard on the window
        zoom_row = QHBoxLayout()
        zoom_row.addWidget(QLabel("Zoom"))
        zoom_row.addWidget(zoom_out)
        zoom_row.addWidget(zoom_in)
        zoom_row.addWidget(zoom_fit)
        zoom_row.addWidget(zoom_all)
        zoom_row.addWidget(self.zoom_label)
        zoom_row.addStretch(1)

        # Named for what UNCHECKING does, because that is the destructive half:
        # "include ... in the training set" read as if it only controlled what
        # was added, when clearing it removes existing annotations.
        self.include_flagged = QCheckBox("Keep QC-flagged objects in the training set (else they are removed)")
        self.include_flagged.setToolTip(
            "Off by default: a partially-segmented nucleus trains the classifier on the "
            "wrong shape features. Off, a flagged object is REMOVED from the appended "
            "set, not merely left unchanged -- leaving it would keep training on the "
            "example you flagged. The original file is never modified, and the flags "
            "stay recorded either way."
        )

        self.reseg_panel = None
        self.reseg_dock = None
        if self.reseg is not None:
            from bfs2.visualization.reseg_panel import ResegSettingsPanel

            self.reseg_panel = ResegSettingsPanel(self.reseg.settings, getattr(self.reseg, "cellpose_model_dir", ""))
            self.reseg_panel.run_button.clicked.connect(self._on_reseg_run)
            self.reseg_panel.approve_button.clicked.connect(self._on_reseg_approve)
            self.reseg_panel.discard_button.clicked.connect(self._on_reseg_discard)
            if not self.reseg.available:
                # Disables the actions only -- see ResegSettingsPanel.set_unavailable
                # for why greying out the whole box hid the explanation.
                self.reseg_panel.set_unavailable(self.reseg.reason)

            # In a dock rather than the central column, and hidden on load. It
            # is a tall form of a dozen fields that most tiles never need, and
            # in the central layout it took that height away from the sheet --
            # which is the thing being reviewed. Docked it can be floated onto
            # a second monitor, re-docked, or closed, and the sheet gets the
            # space back whenever it is shut.
            self.reseg_dock = QDockWidget("Re-segmentation", self)
            self.reseg_dock.setObjectName("reseg_dock")
            self.reseg_dock.setWidget(self.reseg_panel)
            self.reseg_dock.setAllowedAreas(
                Qt.DockWidgetArea.LeftDockWidgetArea | Qt.DockWidgetArea.RightDockWidgetArea
            )
            self.reseg_dock.setFeatures(
                QDockWidget.DockWidgetFeature.DockWidgetMovable
                | QDockWidget.DockWidgetFeature.DockWidgetFloatable
                | QDockWidget.DockWidgetFeature.DockWidgetClosable
            )
            self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.reseg_dock)
            self.reseg_dock.hide()

        # -- actions ------------------------------------------------------ #
        buttons = QHBoxLayout()
        self.napari_button = QPushButton("Open in napari (3D)")
        self.napari_button.clicked.connect(self._on_open_in_napari)
        available = self.inspector is not None and self.inspector.available
        self.napari_button.setEnabled(available)
        self.napari_button.setToolTip(
            "Show this object as a volume with every other mask hidden"
            if available
            else (
                self.inspector.unavailable_reason()
                if self.inspector is not None
                else "Pass --raw_dir / --mask_dir to enable opening a tile in napari"
            )
        )
        buttons.addWidget(self.napari_button)

        self.crop_layers = QCheckBox("Add a bounding-box crop")
        self.crop_layers.setChecked(True)
        self.crop_layers.setToolTip(
            "Also add this object's 3D bounding box as its own image and mask layers, at the "
            "same world position as the full volume. In the whole stack the nuclei above and "
            "below sit in front of the one under review and no rotation gets them out of the "
            "way; the crop can be toggled against the full volume without either moving."
        )
        self.crop_layers.setEnabled(available)
        buttons.addWidget(self.crop_layers)

        if self.reseg_dock is not None:
            # toggleViewAction keeps the button's checked state and the dock's
            # visibility in step in both directions, so closing the dock by its
            # own X leaves the button showing it can be reopened.
            self.reseg_toggle = QToolButton()
            self.reseg_toggle.setDefaultAction(self.reseg_dock.toggleViewAction())
            self.reseg_toggle.setText("Re-segmentation settings")
            self.reseg_toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
            self.reseg_toggle.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # keep the keyboard on the window
            self.reseg_toggle.setToolTip("Show or hide the re-segmentation settings; the panel can also be floated")
            buttons.addWidget(self.reseg_toggle)

        self.save_csv_button = QPushButton("Save corrections CSV")
        self.save_csv_button.setToolTip("Write a CSV to append later from the napari annotator")
        self.save_csv_button.clicked.connect(self._on_save_csv)
        self.append_button = QPushButton("Append to training set")
        self.append_button.setToolTip("Write a new datetime-stamped annotation file")
        self.append_button.clicked.connect(self._on_append)
        for button in (self.save_csv_button, self.append_button):
            buttons.addWidget(button)
        buttons.addStretch(1)

        layout = QVBoxLayout()
        layout.addLayout(picker_row)
        layout.addWidget(scroll, stretch=1)
        layout.addLayout(zoom_row)
        layout.addWidget(self.info)
        layout.addWidget(self.keys_label)
        layout.addWidget(self.include_flagged)
        layout.addLayout(buttons)

        container = QWidget()
        container.setLayout(layout)
        self.setCentralWidget(container)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._build_filmstrip()
        self.statusBar().showMessage(describe_session(self.session))

    # -- page loading ----------------------------------------------------- #
    def _load_pixmap(self, sheet_file: str) -> QPixmap | None:
        if sheet_file in self._pixmap_cache:
            return self._pixmap_cache[sheet_file]
        path = self.session.version_dir / sheet_file
        pixmap = QPixmap(str(path))
        if pixmap.isNull():
            logger.warning(f"Could not load contact sheet page {path}")
            return None
        self._pixmap_cache[sheet_file] = pixmap
        return pixmap

    # -- choosing what to review ------------------------------------------ #
    def _populate_set_selector(self) -> None:
        """List every export beside this one, so switching needs no relaunch."""
        from bfs2.visualization.sheet_review_launch import discover_sheet_sets

        # The export root, not this export: sibling exports are what the picker
        # is for. version_dir is <root>/<version>, so its parent is the root.
        root = self.session.version_dir.parent
        try:
            self._sheet_sets = discover_sheet_sets(root)
        except Exception as exc:  # noqa: BLE001 - a failed scan must not stop the review
            logger.warning(f"Could not scan {root} for other sheet exports: {exc}")
            self._sheet_sets = []
        self.set_selector.blockSignals(True)
        self.set_selector.clear()
        current = self.session.version_dir / "contact_sheet_index.csv"
        for index, sheets in enumerate(self._sheet_sets):
            self.set_selector.addItem(sheets.label, str(sheets.path))
            if sheets.path == current:
                self.set_selector.setCurrentIndex(index)
        if not self._sheet_sets:
            self.set_selector.addItem("(this export only)", str(current))
        self.set_selector.blockSignals(False)
        self._populate_class_selector()

    def _populate_class_selector(self) -> None:
        from bfs2.visualization.sheet_review_launch import class_options

        self.class_selector.blockSignals(True)
        self.class_selector.clear()
        for label, value in class_options(self.session, getattr(self, "_sheet_sets", [])):
            self.class_selector.addItem(label, value)
        self.class_selector.blockSignals(False)

    def _on_set_changed(self, _index: int) -> None:
        path = self.set_selector.currentData()
        if not path or Path(path) == self.session.version_dir / "contact_sheet_index.csv":
            return
        self._load_sheet_set(Path(path))

    def _on_class_changed(self, _index: int) -> None:
        from bfs2.visualization.sheet_review_launch import DISAGREEMENT_CLASS_VALUE

        value = self.class_selector.currentData()
        if value == DISAGREEMENT_CLASS_VALUE:
            # Not a folder of this export: the disagreements are their own
            # export, offered here because they ARE training-set objects.
            disagreements = next((s for s in self._sheet_sets if s.flavour == "disagreements"), None)
            if disagreements is not None:
                self._load_sheet_set(disagreements.path)
            return
        self._class_filter = str(value or "")
        self._build_filmstrip()
        self._refresh()

    def _load_sheet_set(self, index_path: Path) -> None:
        """Swap the session to another export, guarding unsaved corrections."""
        from bfs2.visualization.sheet_review import load_session

        # A property, not a method: calling it raised TypeError here, and the
        # exception aborted the switch -- leaving the session on the old set
        # while the picker showed the new one.
        unsaved = self.session.dirty_items
        if unsaved:
            answer = QMessageBox.question(
                self,
                "Unsaved corrections",
                f"{len(unsaved)} correction(s) have not been saved. Switching sheets discards them. Switch anyway?",
            )
            if answer != QMessageBox.StandardButton.Yes:
                # Put the picker back where it was rather than leaving it
                # showing a set that was not loaded.
                self._populate_set_selector()
                return
        try:
            # load_session returns (session, n_restored): the count is how many
            # saved flags came back, worth reporting rather than discarding.
            self.session, restored = load_session(index_path, self.annotations_path)
        except Exception as exc:  # noqa: BLE001 - a bad export must not close the window
            logger.exception(f"Could not load {index_path}")
            QMessageBox.warning(self, "Could not load those sheets", str(exc))
            self._populate_set_selector()
            return
        self._class_filter = ""
        self._pixmap_cache.clear()
        self._geometry = None
        self._populate_set_selector()
        self._build_filmstrip()
        self._refresh()
        logger.info(
            f"Now reviewing {index_path}: {len(self.session.items)} tile(s), {restored} saved review flag(s) restored"
        )

    def _build_filmstrip(self) -> None:
        """Load every page once and lay them out in a row.

        All pages are held at once rather than swapped in: that is what makes
        zoom-out-and-click work across the whole export. A page is a few
        megabytes as a QPixmap, so an export of a few dozen pages is tens of
        megabytes -- and the alternative is the paging the reviewer asked to be
        rid of.
        """
        pages = []
        for sheet_file in self._visible_pages():
            pixmap = self._load_pixmap(sheet_file)
            if pixmap is None:
                continue
            pages.append((sheet_file, pixmap, self._ensure_geometry(sheet_file)))
        self.view.set_pages(lay_out_pages(pages))
        self.view.set_selection(None)
        self.view.set_suggestions(
            {(i.sheet_file, i.tile_row, i.tile_col) for i in self.session.items if suggest_mask_qc(i)}
        )
        logger.info(f"Filmstrip: {len(pages)} page(s) laid out left to right")

    def _visible_pages(self) -> list[str]:
        """Pages passing the class filter, in export order."""
        if not self._class_filter:
            return self.session.page_files()
        wanted = {i.sheet_file for i in self.session.items if i.sheet_class == self._class_filter}
        return [f for f in self.session.page_files() if f in wanted]

    def _ensure_geometry(self, sheet_file: str) -> SheetGeometry | None:
        """Resolve the layout once per session, from the sidecar or the page file.

        The page is read with imageio rather than off the QPixmap: QImage's
        buffer accessor is sized on PySide6 and unsized on PyQt6, so a numpy view
        over it works on one binding and raises on the other.
        """
        if self._geometry is not None:
            return self._geometry
        self._geometry = load_sheet_geometry(self.session.version_dir, page_path=self.session.version_dir / sheet_file)
        if self._geometry is None:
            logger.warning(
                "No contact_sheet_layout.json and the page layout could not be measured; "
                "clicking a tile is disabled. Re-export the sheets to enable it."
            )
        return self._geometry

    # -- refresh ---------------------------------------------------------- #
    def _refresh(self, reload_page: bool = False) -> None:
        item = self.session.current
        if item is None:
            self.info.setText("This export has no reviewable tiles.")
            return
        if reload_page:
            self._build_filmstrip()
        self._page_file = item.sheet_file
        self._refresh_outlines()
        self.view.set_selection((item.sheet_file, item.tile_row, item.tile_col))
        self._scroll_to_selection()
        self.info.setText(self._describe_item())
        self.statusBar().showMessage(describe_session(self.session))

    def class_rgb(self, class_label: str) -> tuple[int, int, int]:
        """The outline colour for an assigned class, kept off the reserved set."""
        return distinct_from_reserved(rgb_from_hex(self.class_colors.get(class_label, "")))

    def _refresh_outlines(self) -> None:
        """Colour every tile in the export by what it carries.

        Across every page, not just the visible one: the whole filmstrip is on
        screen at once, so an annotated tile three pages away has to read as
        annotated without being navigated to.
        """
        class_boxes: dict[tuple[str, int, int], tuple[int, int, int]] = {}
        qc_boxes: dict[tuple[str, int, int], tuple[int, int, int]] = {}
        oversized: set[tuple[str, int, int]] = set()
        for item in self.session.items:
            cell = (item.sheet_file, item.tile_row, item.tile_col)
            if item.class_label:
                class_boxes[cell] = self.class_rgb(item.class_label)
            if item.mask_qc:
                qc_boxes[cell] = qc_rgb(item.mask_qc)
            if item.relative_nucleus_volume is not None and item.relative_nucleus_volume >= OVERSIZED_VV:
                oversized.add(cell)
        self.view.set_class_boxes(class_boxes)
        self.view.set_qc_boxes(qc_boxes)
        self.view.set_oversized(oversized)

    def _fit_page(self) -> None:
        """Scale the current page to the viewport — the working zoom."""
        viewport = self.scroll.viewport()
        if self._page_file:
            self.view.fit_page_to(max(1, viewport.width() - 4), max(1, viewport.height() - 4), self._page_file)
        else:
            self.view.fit_to(max(1, viewport.width() - 4), max(1, viewport.height() - 4))

    def _fit_all(self) -> None:
        """Scale the whole filmstrip to the viewport — the overview.

        Zoomed out to every page at once, reaching a tile is one click and one
        drag rather than a hunt through pages you cannot see.
        """
        viewport = self.scroll.viewport()
        self.view.fit_to(max(1, viewport.width() - 4), max(1, viewport.height() - 4))

    def _scroll_to_selection(self) -> None:
        """Bring the selected tile into view, with a tile's margin around it.

        Arrow-stepping moved the selection but not the viewport, so on a full
        sheet the current tile left the screen after a couple of presses and the
        reviewer had to chase it with the scrollbars.
        """
        rect = self.view.selection_rect_on_widget()
        if rect is None:
            return
        self.scroll.ensureVisible(rect.center().x(), rect.center().y(), rect.width() // 2 + 20, rect.height() // 2 + 20)

    def _on_scale_changed(self, scale: float) -> None:
        self.zoom_label.setText(f"{int(round(scale * 100))}%")
        self._scroll_to_selection()

    def _describe_item(self) -> str:
        item = self.session.current
        if item is None:
            return ""
        # Escaped: these are a QLabel's rich text, and the class names come
        # from an annotations file on disk. Same reason as the legend.
        bits = [
            f"<b>{_esc(item.scene_id)}</b> t{item.timepoint} object {item.object_id}",
            f"class: <b>{_esc(item.class_label) if item.class_label else '—'}</b>"
            + (f" (was {_esc(item.original_class)})" if item.class_changed else ""),
        ]
        if item.prediction_class:
            probability = f" {item.probability:.2f}" if item.probability is not None else ""
            bits.append(f"model: {_esc(item.prediction_class)}{probability}")
        if item.relative_nucleus_volume is not None:
            bits.append(f"V/V: {item.relative_nucleus_volume:.2f}")
        if item.mask_qc:
            bits.append(f"QC: <b>{_esc(item.mask_qc)}</b>")
        suggestion = suggest_mask_qc(item)
        if suggestion and not item.mask_qc:
            bits.append(f"<i>suggested: {_esc(suggestion)}</i>")
        return " &nbsp;|&nbsp; ".join(bits)

    # -- events ----------------------------------------------------------- #
    def _on_tile_clicked(self, sheet_file: str, row: int, col: int) -> None:
        # The page comes from the click, not from what was last selected: with
        # every page on screen a click can land on any of them.
        if self.session.select_tile(sheet_file, row, col):
            self._refresh()

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802 - Qt's name
        key = event.key()
        cols = self._geometry.cols if self._geometry else 1
        if key == Qt.Key.Key_Right:
            self.session.step(1)
        elif key == Qt.Key.Key_Left:
            self.session.step(-1)
        elif key == Qt.Key.Key_Down:
            self.session.step_row(1, cols)
        elif key == Qt.Key.Key_Up:
            self.session.step_row(-1, cols)
        elif key == Qt.Key.Key_PageDown:
            self.session.step_page(1)
        elif key == Qt.Key.Key_PageUp:
            self.session.step_page(-1)
        elif key in (Qt.Key.Key_Backspace, Qt.Key.Key_Delete):
            self.session.revert()
        elif key == Qt.Key.Key_Escape:
            self.session.clear_mask_qc()
        elif key in (Qt.Key.Key_Plus, Qt.Key.Key_Equal):
            self.view.set_scale(self.view.scale * ZOOM_STEP)
            return  # zoom is not an edit; no refresh needed
        elif key == Qt.Key.Key_Minus:
            self.view.set_scale(self.view.scale / ZOOM_STEP)
            return
        elif key == Qt.Key.Key_0:
            self._fit_page()
            return
        elif key == Qt.Key.Key_9:
            self._fit_all()
            return
        else:
            text = event.text().strip().lower()
            if text in self.shortcuts.classes:
                self.session.set_class(self.shortcuts.classes[text])
                self.session.step(1)  # labelling advances, so a sheet flows
            elif text in self.shortcuts.qc:
                self.session.set_mask_qc(self.shortcuts.qc[text])
            else:
                super().keyPressEvent(event)
                return
        self._refresh()

    def _assign_class_from_viewer(self, class_name: str) -> None:
        """A class pressed in the napari window, applied to the reviewed tile.

        Deliberately does NOT advance the way the same key does here: the next
        tile's volume is not loaded, so advancing would leave napari showing the
        previous object while this window reports the next one — the two windows
        disagreeing about what is under review.
        """
        item = self.session.current
        if item is None:
            return
        self.session.set_class(class_name)
        logger.info(f"{class_name} assigned from the napari window (object {item.object_id})")
        self._refresh()

    def _on_open_in_napari(self) -> None:
        item = self.session.current
        if item is None or self.inspector is None:
            return
        self.statusBar().showMessage(f"Loading {item.scene_id} t{item.timepoint} in napari…")
        try:
            self.inspector.show(item.scene_id, item.object_id, item.timepoint, crop=self.crop_layers.isChecked())
        except Exception as exc:  # noqa: BLE001 - a failed load must not end the review
            logger.exception("Opening the object in napari failed")
            QMessageBox.warning(self, "Could not open in napari", str(exc))
        finally:
            self.statusBar().showMessage(describe_session(self.session))

    # -- re-segmentation --------------------------------------------------- #
    def _on_reseg_run(self) -> None:
        item = self.session.current
        if item is None or self.reseg is None or self.reseg_panel is None:
            return
        settings = self.reseg_panel.current_settings(self.reseg.settings)
        targets = self.reseg.resolve_all(item.scene_id, item.timepoint, item.object_id, settings.roles)
        missing = [role for role in settings.roles if role not in targets]
        if not targets:
            QMessageBox.warning(
                self,
                "Nothing to re-segment",
                f"No mask or intensity volume found for {item.scene_id} t{item.timepoint} "
                f"({', '.join(settings.roles)}). Check --project_root and --segmented_variant; "
                "the paths looked for are in the log.",
            )
            return
        try:
            models = self.reseg.models_for(settings)
        except Exception as exc:  # noqa: BLE001 - loading a model is the likeliest failure
            QMessageBox.critical(self, "Could not load the segmentation model", str(exc))
            return
        missing += [role for role in targets if role not in models]
        if missing:
            # Named rather than silently dropped: a run that quietly did one
            # compartment reads as a run that did both.
            self.reseg_panel.status.setText(f"Not re-segmenting {', '.join(sorted(set(missing)))} — see the log")

        # Show the object first, exactly as "Open in napari (3D)" does -- crop
        # layers over the full volume, isolated. Re-segmenting something you
        # cannot see means the candidate arrives with nothing to compare it
        # against, which was reported as the panel doing nothing at all.
        if self.inspector is not None and self.inspector.available:
            try:
                self.inspector.show(item.scene_id, item.object_id, item.timepoint, crop=self.crop_layers.isChecked())
            except Exception as exc:  # noqa: BLE001 - the run stands without the preview
                logger.warning(f"Could not show {item.object_id} before re-segmenting: {exc}")

        from bfs2.visualization.reseg_panel import start_reseg_pair

        anisotropy = settings.resolve_anisotropy(self.reseg.anisotropy)
        self.reseg_panel.set_busy(True)
        self.reseg_panel.status.setText(
            f"Re-segmenting object {item.object_id} ({', '.join(sorted(targets))}), anisotropy {anisotropy:.3f}…"
        )
        self.statusBar().showMessage(f"Re-segmenting object {item.object_id}…")
        logger.info(
            f"Re-segmenting {item.scene_id} t{item.timepoint} object {item.object_id}: "
            f"roles={sorted(targets)}, anisotropy={anisotropy:.3f}, "
            f"models={ {r: (settings.role(r).model or '(project default)') for r in sorted(targets)} }"
        )
        # Held on self: a QThread collected while running takes the process with it.
        self._reseg_thread, self._reseg_worker = start_reseg_pair(
            self,
            targets,
            settings,
            models,
            anisotropy,
            self.reseg.gpu_device,
            self._on_reseg_finished,
            self._on_reseg_failed,
        )

    def _on_reseg_finished(self, proposals: Any) -> None:
        """``proposals`` is ``{role: ResegProposal}``.

        The nuclei proposal is the one shown and approved when both ran: the
        object under review is a nucleus, and the cell split rides along with
        it through the same approve.
        """
        from bfs2.segmentation.reseg_review import describe_merge_scores, describe_proposal

        if self.reseg_panel is None:
            return
        self._proposals = dict(proposals)
        proposal = proposals.get("nuclei") or next(iter(proposals.values()))
        self.reseg_panel.set_busy(False)
        # The merge scores go beside the outcome: they are what tells you
        # whether the detector's thresholds or the split settings need work.
        scores = describe_merge_scores(proposal)
        self.reseg_panel.status.setText(
            f"{describe_proposal(proposal)}\n{scores}" if scores else describe_proposal(proposal)
        )
        if not proposal.succeeded:
            # A no-op must never look like a clean result: nothing to approve.
            self._proposal = None
            self.reseg_panel.set_proposal_pending(False)
            return
        self._proposal = proposal
        self.reseg_panel.set_proposal_pending(True)
        if self.inspector is not None and self.inspector.available:
            try:
                # A bounding-box crop when the reviewer is working in crops, so
                # the split lands beside the original crop rather than back
                # behind the whole field; the full-field candidate otherwise.
                if self.crop_layers.isChecked():
                    self.inspector.show_resegmented_crop(proposal)
                else:
                    self.inspector.show_candidate(proposal)
            except Exception as exc:  # noqa: BLE001 - the proposal stands without the preview
                logger.debug(f"Could not preview the candidate in napari: {exc}")

    def _on_reseg_failed(self, message: str) -> None:
        if self.reseg_panel is not None:
            self.reseg_panel.set_busy(False)
            self.reseg_panel.set_proposal_pending(False)
            self.reseg_panel.status.setText(f"Failed: {message}")
        self._proposal = None
        QMessageBox.critical(self, "Re-segmentation failed", message)

    def _on_reseg_approve(self) -> None:
        from bfs2.segmentation.reseg_review import approve_resegmentation
        from bfs2.visualization.sheet_review import MASK_QC_RESEGMENTED

        if self._proposal is None:
            return
        # Every compartment that split, not only the one on screen: when both
        # ran they were harmonised against each other, so writing one without
        # the other leaves two masks whose ids no longer agree.
        pending = {role: p for role, p in getattr(self, "_proposals", {}).items() if p.succeeded}
        if not pending:
            pending = {self._proposal.target.role: self._proposal}
        written_paths = []
        try:
            for role, proposal in sorted(pending.items()):
                written_paths.append(f"{role}: {approve_resegmentation(proposal)}")
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(
                self,
                "Could not write the corrected mask",
                f"{exc}\n\nWritten before the failure: {written_paths or 'nothing'}",
            )
            return
        written = "\n".join(written_paths)
        # Flagged, not cleared: the mask changed but this object's FEATURES were
        # measured from the old one, so it must stay out of training until they
        # are re-extracted.
        self.session.set_mask_qc(MASK_QC_RESEGMENTED)
        self._on_reseg_discard()
        QMessageBox.information(
            self,
            "Corrected mask written",
            f"{written}\n\nThe original mask was not modified. This object is now flagged "
            f"'resegmented' and is held out of the training set until features are re-extracted.",
        )
        self._refresh()

    def _on_reseg_discard(self) -> None:
        self._proposal = None
        self._proposals = {}
        if self.reseg_panel is not None:
            self.reseg_panel.set_proposal_pending(False)

    # -- output ----------------------------------------------------------- #
    def render_reviewed_pages(self) -> list[Path]:
        """Write each sheet page with the review's outlines burned in.

        The corrections CSV records what changed but not what it looked like,
        and the exported sheet shows the state *before* the review. A picture
        beside the CSV is what makes the pair reviewable later -- and by
        somebody who was not the one clicking.

        Written next to the sheets as ``<page stem>_reviewed.png``, one per
        page, so the originals stay untouched.
        """
        written: list[Path] = []
        for sheet_file in self.session.page_files():
            pixmap = self._load_pixmap(sheet_file)
            geometry = load_sheet_geometry(self.session.version_dir, page_path=self.session.version_dir / sheet_file)
            if pixmap is None or geometry is None:
                logger.warning(f"Could not render {sheet_file}: no page image or geometry")
                continue
            # A detached view rather than the on-screen one: this renders at
            # scale 1 with no selection box, and mutating the live view would
            # leave the reviewer looking at a different zoom afterwards.
            view = SheetPageView()
            # One page at origin, not the filmstrip: each page is written as its
            # own image, so the offsets that place it in the strip must not be
            # baked into the file.
            view.set_pages(lay_out_pages([(sheet_file, pixmap, geometry)]))
            boxes = {}
            qc_boxes = {}
            for item in self.session.page_items(sheet_file):
                cell = (sheet_file, item.tile_row, item.tile_col)
                if item.class_label:
                    boxes[cell] = self.class_rgb(item.class_label)
                if item.mask_qc:
                    qc_boxes[cell] = qc_rgb(item.mask_qc)
            view.set_class_boxes(boxes)
            view.set_qc_boxes(qc_boxes)

            image = QPixmap(pixmap.size())
            view.render(image)
            out = self.session.version_dir / f"{Path(sheet_file).stem}_reviewed.png"
            if image.save(str(out)):
                written.append(out)
            else:
                logger.warning(f"Could not write {out}")
        return written

    def _on_save_csv(self) -> None:
        frame = self.session.to_corrections_frame(include_qc_flagged=self.include_flagged.isChecked())
        if frame.empty:
            QMessageBox.information(self, "Nothing to save", "No tiles have been corrected yet.")
            return
        path = self.session.version_dir / "corrections.csv"
        frame.to_csv(path, index=False)
        save_review_sidecar(self.session, self.annotations_path, reviewer=self.reviewer)
        try:
            pages = self.render_reviewed_pages()
        except Exception as exc:  # noqa: BLE001 - the CSV is saved; the picture is a companion
            logger.exception(f"Could not render the reviewed sheets: {exc}")
            pages = []
        rendered = f"\n\nReviewed sheets: {len(pages)} page(s) written beside them." if pages else ""
        QMessageBox.information(
            self,
            "Corrections saved",
            f"Wrote {len(frame)} row(s) to:\n{path}{rendered}"
            f"\n\nAppend it from the napari annotator with 'Append from CSV'.",
        )

    def _on_append(self) -> None:
        try:
            result = append_corrections_to_annotations(
                self.session,
                self.annotations_path,
                include_qc_flagged=self.include_flagged.isChecked(),
                reviewer=self.reviewer or "sheet-review",
            )
        except Exception as exc:  # noqa: BLE001 - a failed append must not lose the review
            logger.exception("Appending corrections failed")
            QMessageBox.critical(self, "Append failed", str(exc))
            return
        if result["rejected_labels"]:
            QMessageBox.warning(
                self,
                "Some labels were rejected",
                f"These are not in the template and were not added: "
                f"{', '.join(result['rejected_labels'])}\n\n"
                "Fix the spelling, or add them to the template in the annotator.",
            )
        QMessageBox.information(
            self,
            "Appended to the training set",
            f"{result['applied']} correction(s) written to:\n{result['json_path']}\n\n"
            f"{result['n_excluded_qc']} QC-flagged correction(s) held out, and "
            f"{result['n_removed_qc']} QC-flagged example(s) removed from the set.\n"
            f"The original annotation file was not modified.",
        )
        self._refresh()


def open_review_window(
    index_csv: str | Path,
    annotations_path: str | Path,
    class_shortcuts: dict[str, str] | None = None,
    reviewer: str = "",
    inspector: Any = None,
    reseg: Any = None,
    class_colors: dict[str, str] | None = None,
) -> SheetReviewWindow:
    """Build a window for one export, restoring any saved review state."""
    from bfs2.visualization.sheet_review import load_session

    session, restored = load_session(index_csv, annotations_path)
    if restored:
        logger.info(f"Restored review state for {restored} object(s)")
    window = SheetReviewWindow(
        session,
        annotations_path,
        class_shortcuts=class_shortcuts,
        reviewer=reviewer,
        inspector=inspector,
        reseg=reseg,
        class_colors=class_colors,
    )
    return window
