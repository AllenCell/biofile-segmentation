"""Where each tile sits on a contact-sheet page, and which tile a click landed on.

A reviewer stepping through an exported sheet needs the inverse of
``contact_sheet.assemble_grid``: given a pixel in a page PNG, which
``(tile_row, tile_col)`` is that, and therefore which row of
``contact_sheet_index.csv``.

The arithmetic is trivial but the *inputs* are not recorded anywhere in the CSV:
``thumb`` and ``grid`` are parameters of ``export_contact_sheets`` and the caption
strip is a parameter of ``draw_caption``, so a sheet exported at a non-default
tile size is silently un-clickable if the reader hardcodes 189x436. Exports
therefore write a small ``contact_sheet_layout.json`` beside the index CSV, and
:func:`load_sheet_geometry` prefers it, falling back to measuring the page image
for sheets exported before the sidecar existed.

Pure numpy/json: no Qt, no napari, no GPU.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

LAYOUT_FILENAME = "contact_sheet_layout.json"

# Bumped only if the field meaning changes; a reader that does not recognise the
# version measures the page instead of trusting a file it may misread.
LAYOUT_VERSION = 1


@dataclass(frozen=True)
class SheetGeometry:
    """Tile layout of one contact-sheet page, in pixels.

    Mirrors ``assemble_grid``: a tile at ``(row, col)`` starts at
    ``(gap + col * (tile_w + gap), gap + row * (tile_h + gap))``, so ``gap`` is
    both the outer margin and the inter-tile spacing.

    ``rows``/``cols`` are the *page capacity*, not how many tiles a given page
    actually holds — the last page of a class is usually partial, and the index
    CSV is the authority on which cells are filled.
    """

    rows: int
    cols: int
    gap: int
    tile_h: int
    tile_w: int
    # Informational: how the tile size was arrived at. Not needed for hit
    # testing, but it is what makes a sidecar readable by a human wondering why
    # the tiles are the size they are.
    thumb: int = 0
    panel_gap: int = 0
    caption_h: int = 0

    @property
    def page_h(self) -> int:
        return self.rows * self.tile_h + (self.rows + 1) * self.gap

    @property
    def page_w(self) -> int:
        return self.cols * self.tile_w + (self.cols + 1) * self.gap

    @property
    def tiles_per_page(self) -> int:
        return self.rows * self.cols

    @property
    def layout(self) -> tuple[int, int, int, int, int]:
        """``(rows, cols, gap, tile_h, tile_w)`` — everything hit testing needs.

        Separate from equality because ``thumb``/``panel_gap``/``caption_h`` are
        provenance, not layout: they are how the tile size was arrived at, and
        :func:`infer_geometry` cannot recover them from a page image. Comparing a
        recorded geometry with a measured one is only meaningful on these five.
        """
        return (self.rows, self.cols, self.gap, self.tile_h, self.tile_w)

    def tile_rect(self, row: int, col: int) -> tuple[int, int, int, int]:
        """``(x, y, w, h)`` of one tile. Same arithmetic as ``assemble_grid``."""
        return (
            self.gap + int(col) * (self.tile_w + self.gap),
            self.gap + int(row) * (self.tile_h + self.gap),
            self.tile_w,
            self.tile_h,
        )

    def hit_test(self, x: float, y: float) -> tuple[int, int] | None:
        """``(row, col)`` under a pixel, or None in a gutter or off the page.

        Returning None for the gutters matters: snapping a near-miss to the
        nearest tile would silently reclassify the wrong cell, and a click
        between two tiles is far more likely to be a mis-aim than an intent.
        """
        col, within_x = divmod(int(x) - self.gap, self.tile_w + self.gap)
        row, within_y = divmod(int(y) - self.gap, self.tile_h + self.gap)
        if within_x >= self.tile_w or within_y >= self.tile_h:
            return None  # in a gutter
        if not (0 <= col < self.cols and 0 <= row < self.rows):
            return None  # outside the grid (also catches x/y < gap, which floor to -1)
        return int(row), int(col)

    def to_dict(self) -> dict[str, Any]:
        return {"version": LAYOUT_VERSION, **asdict(self)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SheetGeometry | None:
        """Build from a sidecar dict, or None when it is unusable.

        None rather than an exception: an unreadable sidecar should fall back to
        measuring the page, not stop the reviewer opening the export.
        """
        if not isinstance(data, dict):
            return None
        try:
            # Inside the try: a non-numeric version is unusable sidecar data like
            # any other, and must fall back to measuring rather than propagate.
            if int(data.get("version", 0)) != LAYOUT_VERSION:
                return None
            geometry = cls(
                rows=int(data["rows"]),
                cols=int(data["cols"]),
                gap=int(data["gap"]),
                tile_h=int(data["tile_h"]),
                tile_w=int(data["tile_w"]),
                thumb=int(data.get("thumb", 0)),
                panel_gap=int(data.get("panel_gap", 0)),
                caption_h=int(data.get("caption_h", 0)),
            )
        except (KeyError, TypeError, ValueError) as exc:
            logger.debug(f"Unusable contact-sheet layout sidecar: {exc}")
            return None
        if min(geometry.rows, geometry.cols, geometry.tile_h, geometry.tile_w) <= 0 or geometry.gap < 0:
            return None
        return geometry


def write_layout_sidecar(version_dir: str | Path, geometry: SheetGeometry) -> Path:
    """Write ``contact_sheet_layout.json`` into an export directory."""
    path = Path(version_dir) / LAYOUT_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    # Explicit encoding: Path.write_text/read_text default to the platform
    # encoding, which is cp1252 on Windows and cannot round-trip non-ASCII.
    path.write_text(json.dumps(geometry.to_dict(), indent=2), encoding="utf-8")
    return path


def read_layout_sidecar(version_dir: str | Path) -> SheetGeometry | None:
    """The sidecar's geometry, or None when absent or unreadable."""
    path = Path(version_dir) / LAYOUT_FILENAME
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.debug(f"No usable contact-sheet layout at {path}: {exc}")
        return None
    return SheetGeometry.from_dict(data)


def _band_edges(is_background: np.ndarray) -> tuple[int, int] | None:
    """``(gap, tile_extent)`` from a 1-D "this line is all background" mask.

    ``assemble_grid`` paints the page background then blits tiles into it, so
    along either axis the pattern is ``gap`` background lines, ``tile`` content
    lines, ``gap`` background lines, and so on. The first background run gives
    the gap and the first content run gives the tile extent.
    """
    if is_background.size == 0 or not bool(is_background[0]):
        return None  # no leading margin: not a page laid out by assemble_grid
    content = np.flatnonzero(~is_background)
    if content.size == 0:
        return None  # a blank page tells us nothing
    gap = int(content[0])
    after = is_background[gap:]
    ends = np.flatnonzero(after)
    tile_extent = int(ends[0]) if ends.size else int(after.size)
    if gap <= 0 or tile_extent <= 0:
        return None
    return gap, tile_extent


def infer_geometry(page: np.ndarray, background: int = 16) -> SheetGeometry | None:
    """Measure a page image's layout, for exports written before the sidecar.

    Reads the background gutters rather than assuming the default 189x436 tile,
    because ``thumb`` and ``grid`` are export parameters and a sheet exported at
    another size would otherwise be silently mis-clicked — every tile off by a
    growing offset, which looks like the CSV being wrong.

    Returns None when the page does not look like an ``assemble_grid`` output;
    the caller should then say so rather than hit-test on a guess.
    """
    array = np.asarray(page)
    if array.ndim == 3:
        array = array[..., :3]
    elif array.ndim != 2:
        return None
    if array.size == 0:
        return None

    is_bg = array == background
    rows_bg = is_bg.all(axis=tuple(range(1, is_bg.ndim)))
    cols_bg = is_bg.all(axis=(0, *range(2, is_bg.ndim)))

    vertical = _band_edges(rows_bg)
    horizontal = _band_edges(cols_bg)
    if vertical is None or horizontal is None:
        return None
    gap_y, tile_h = vertical
    gap_x, tile_w = horizontal
    if gap_x != gap_y:
        # assemble_grid uses one gap for both axes; two different measurements
        # mean the bands were misread, not that the page has two gaps.
        logger.debug(f"Contact-sheet page gutters disagree ({gap_x} vs {gap_y}); not inferring geometry")
        return None

    page_h, page_w = array.shape[:2]
    rows = (page_h - gap_y) // (tile_h + gap_y)
    cols = (page_w - gap_x) // (tile_w + gap_x)
    if rows <= 0 or cols <= 0:
        return None
    geometry = SheetGeometry(rows=rows, cols=cols, gap=gap_x, tile_h=tile_h, tile_w=tile_w)
    if (geometry.page_h, geometry.page_w) != (page_h, page_w):
        # The measured tile size must reproduce the page exactly. Anything else
        # means a tile happened to start or end with an all-background line.
        logger.debug(
            f"Inferred contact-sheet geometry does not reproduce the page "
            f"({geometry.page_h}x{geometry.page_w} vs {page_h}x{page_w}); not inferring"
        )
        return None
    return geometry


def read_page_image(path: str | Path) -> np.ndarray | None:
    """Read a sheet PNG as an RGB array, or None.

    Goes through imageio/cv2 — the same libraries that wrote it — rather than a
    Qt pixmap: ``QImage.constBits()`` returns a sized buffer on PySide6 and an
    unsized ``voidptr`` on PyQt6, so a numpy view over it works on one binding
    and raises on the other.
    """
    path = Path(path)
    try:
        import imageio.v3 as iio

        return np.asarray(iio.imread(path))
    except Exception as exc:  # noqa: BLE001 - optional dep; cv2 is the fallback
        logger.debug(f"imageio could not read {path} ({exc}); trying cv2")
    try:  # pragma: no cover - depends on which optional dep is installed
        import cv2

        image = cv2.imread(str(path))
        return None if image is None else np.asarray(image)[:, :, ::-1]
    except Exception as exc:  # noqa: BLE001
        logger.debug(f"Could not read the contact sheet page {path}: {exc}")
        return None


def load_sheet_geometry(
    version_dir: str | Path,
    page: np.ndarray | None = None,
    page_path: str | Path | None = None,
) -> SheetGeometry | None:
    """The export's geometry: the sidecar if present, else measured from a page.

    ``page_path`` is read only when the sidecar is missing, so the common case
    never decodes a multi-megabyte PNG a second time just to learn a layout that
    is written down.
    """
    geometry = read_layout_sidecar(version_dir)
    if geometry is not None:
        return geometry
    if page is None and page_path is not None:
        page = read_page_image(page_path)
    if page is None:
        return None
    logger.info(f"No {LAYOUT_FILENAME} in {version_dir}; measuring the page layout instead")
    return infer_geometry(page)
