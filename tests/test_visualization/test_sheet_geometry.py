"""Mapping a pixel on a contact-sheet page back to a tile.

The arithmetic must be the exact inverse of ``assemble_grid``, so these build a
real page with it and assert every tile lands where the geometry says. Nothing
here may hardcode the default 189x436 tile: `thumb` and `grid` are export
parameters, and a reader that assumes them mis-maps every click on a sheet
exported at another size — by a growing offset, which reads as the CSV being wrong.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from bfs2.visualization import contact_sheet as cs
from bfs2.visualization.sheet_geometry import (
    LAYOUT_FILENAME,
    SheetGeometry,
    infer_geometry,
    load_sheet_geometry,
    read_layout_sidecar,
    write_layout_sidecar,
)


def _tiles(n, tile_h=189, tile_w=436):
    """Tiles that are never uniformly background, so the gutters stay findable."""
    return [np.full((tile_h, tile_w, 3), 40 + i % 200, dtype=np.uint8) for i in range(n)]


@pytest.mark.unit
class TestTileRect:
    def test_it_inverts_assemble_grid_exactly(self):
        """The whole contract: every tile is found where the page put it."""
        tile_h, tile_w, gap = 189, 436, cs.GRID_GAP
        tiles = _tiles(100, tile_h, tile_w)
        page = cs.assemble_grid(tiles, rows=10, cols=10, gap=gap)[0]
        geometry = SheetGeometry(rows=10, cols=10, gap=gap, tile_h=tile_h, tile_w=tile_w)

        assert (geometry.page_h, geometry.page_w) == page.shape[:2]
        for index, tile in enumerate(tiles):
            row, col = divmod(index, 10)
            x, y, w, h = geometry.tile_rect(row, col)
            assert np.array_equal(page[y : y + h, x : x + w], tile)

    def test_a_non_default_tile_size_still_inverts(self):
        tile_h, tile_w, gap = 40, 90, 3
        tiles = _tiles(6, tile_h, tile_w)
        page = cs.assemble_grid(tiles, rows=2, cols=3, gap=gap)[0]
        geometry = SheetGeometry(rows=2, cols=3, gap=gap, tile_h=tile_h, tile_w=tile_w)
        for index, tile in enumerate(tiles):
            row, col = divmod(index, 3)
            x, y, w, h = geometry.tile_rect(row, col)
            assert np.array_equal(page[y : y + h, x : x + w], tile)


@pytest.mark.unit
class TestHitTest:
    def _geometry(self):
        return SheetGeometry(rows=10, cols=10, gap=4, tile_h=189, tile_w=436)

    def test_every_tile_corner_maps_to_its_own_tile(self):
        geometry = self._geometry()
        for row in range(geometry.rows):
            for col in range(geometry.cols):
                x, y, w, h = geometry.tile_rect(row, col)
                for px, py in ((x, y), (x + w - 1, y), (x, y + h - 1), (x + w - 1, y + h - 1)):
                    assert geometry.hit_test(px, py) == (row, col)

    def test_a_gutter_is_not_a_near_miss(self):
        """Snapping to the nearest tile would silently reclassify the wrong cell."""
        geometry = self._geometry()
        x, y, w, h = geometry.tile_rect(0, 0)
        assert geometry.hit_test(x + w, y) is None  # the gutter to its right
        assert geometry.hit_test(x, y + h) is None  # the gutter below it

    def test_the_outer_margin_is_not_a_tile(self):
        geometry = self._geometry()
        assert geometry.hit_test(0, 0) is None
        assert geometry.hit_test(geometry.gap - 1, geometry.gap - 1) is None

    def test_past_the_last_column_is_none(self):
        geometry = self._geometry()
        assert geometry.hit_test(geometry.page_w + 5, 10) is None
        assert geometry.hit_test(10, geometry.page_h + 5) is None

    def test_a_negative_coordinate_is_none(self):
        assert self._geometry().hit_test(-3, -3) is None


@pytest.mark.unit
class TestSidecarRoundTrip:
    def test_write_then_read(self, tmp_path):
        geometry = SheetGeometry(rows=10, cols=10, gap=4, tile_h=189, tile_w=436, thumb=144, panel_gap=2, caption_h=45)
        path = write_layout_sidecar(tmp_path, geometry)
        assert path.name == LAYOUT_FILENAME
        assert read_layout_sidecar(tmp_path) == geometry

    def test_a_missing_sidecar_is_none(self, tmp_path):
        assert read_layout_sidecar(tmp_path) is None

    def test_malformed_json_is_none_not_an_exception(self, tmp_path):
        """An unreadable sidecar must fall back to measuring, not stop the reviewer."""
        (tmp_path / LAYOUT_FILENAME).write_text("{not json")
        assert read_layout_sidecar(tmp_path) is None

    def test_an_unknown_version_is_refused(self, tmp_path):
        (tmp_path / LAYOUT_FILENAME).write_text(json.dumps({"version": 99, "rows": 10, "cols": 10}))
        assert read_layout_sidecar(tmp_path) is None

    def test_a_missing_field_is_refused(self, tmp_path):
        (tmp_path / LAYOUT_FILENAME).write_text(json.dumps({"version": 1, "rows": 10}))
        assert read_layout_sidecar(tmp_path) is None

    def test_nonsense_dimensions_are_refused(self, tmp_path):
        (tmp_path / LAYOUT_FILENAME).write_text(
            json.dumps({"version": 1, "rows": 0, "cols": 10, "gap": 4, "tile_h": 10, "tile_w": 10})
        )
        assert read_layout_sidecar(tmp_path) is None


@pytest.mark.unit
class TestInferGeometry:
    def test_it_recovers_the_layout_of_a_real_page(self):
        """The fallback for exports written before the sidecar existed."""
        tiles = _tiles(100, 189, 436)
        page = cs.assemble_grid(tiles, rows=10, cols=10, gap=4)[0]
        assert infer_geometry(page) == SheetGeometry(rows=10, cols=10, gap=4, tile_h=189, tile_w=436)

    def test_it_recovers_a_non_default_layout(self):
        tiles = _tiles(6, 40, 90)
        page = cs.assemble_grid(tiles, rows=2, cols=3, gap=3)[0]
        assert infer_geometry(page) == SheetGeometry(rows=2, cols=3, gap=3, tile_h=40, tile_w=90)

    def test_a_partial_last_page_still_measures_the_full_capacity(self):
        """assemble_grid always allocates rows x cols, so the page pins them."""
        tiles = _tiles(3, 40, 90)
        page = cs.assemble_grid(tiles, rows=2, cols=3, gap=3)[0]
        geometry = infer_geometry(page)
        assert geometry is not None and (geometry.rows, geometry.cols) == (2, 3)

    def test_a_page_that_is_all_background_is_refused(self):
        assert infer_geometry(np.full((100, 100, 3), 16, dtype=np.uint8)) is None

    def test_an_image_with_no_margin_is_refused(self):
        """Not an assemble_grid page; guessing would mis-map every click."""
        assert infer_geometry(np.full((100, 100, 3), 200, dtype=np.uint8)) is None

    def test_an_empty_image_is_refused(self):
        assert infer_geometry(np.zeros((0, 0, 3), dtype=np.uint8)) is None

    def test_a_1d_array_is_refused(self):
        assert infer_geometry(np.zeros(10, dtype=np.uint8)) is None


@pytest.mark.unit
class TestLoadSheetGeometry:
    def test_the_sidecar_wins_over_measuring(self, tmp_path):
        """A recorded layout is authoritative; measuring is only the fallback."""
        recorded = SheetGeometry(rows=2, cols=3, gap=3, tile_h=40, tile_w=90)
        write_layout_sidecar(tmp_path, recorded)
        misleading = cs.assemble_grid(_tiles(100, 189, 436), rows=10, cols=10, gap=4)[0]
        assert load_sheet_geometry(tmp_path, misleading) == recorded

    def test_it_measures_when_there_is_no_sidecar(self, tmp_path):
        page = cs.assemble_grid(_tiles(6, 40, 90), rows=2, cols=3, gap=3)[0]
        assert load_sheet_geometry(tmp_path, page) == SheetGeometry(rows=2, cols=3, gap=3, tile_h=40, tile_w=90)

    def test_no_sidecar_and_no_page_is_none(self, tmp_path):
        assert load_sheet_geometry(tmp_path) is None


@pytest.mark.unit
class TestExportWritesTheSidecar:
    """The writer and the reader must agree; a sidecar nothing reads is worse than none."""

    def _export(self, tmp_path, **kwargs):
        mask = np.zeros((3, 12, 12), dtype=np.int32)
        mask[1, 2:5, 2:5] = 1
        mask[1, 7:10, 7:10] = 2
        intensity = np.zeros((3, 12, 12), dtype=np.float32)
        records = [
            cs.ObjectRecord(scene_id="P", object_id=i, timepoint=1, annotation_class="interphase") for i in (1, 2)
        ]
        return cs.export_contact_sheets(
            records,
            lambda s, t: (intensity, mask),
            output_dir=tmp_path,
            version_name="v",
            png_writer=lambda p, i: True,
            **kwargs,
        )

    def test_the_sidecar_describes_the_tiles_that_were_written(self, tmp_path):
        summary = self._export(tmp_path, thumb=32, grid=(4, 5))
        geometry = read_layout_sidecar(summary["version_dir"])
        assert geometry is not None
        assert (geometry.rows, geometry.cols) == (4, 5)
        assert geometry.gap == cs.GRID_GAP
        assert geometry.thumb == 32
        # 3 panels of `thumb` across, 2 inner gaps, plus the caption strip below.
        assert geometry.tile_w == 3 * 32 + 2 * cs.PANEL_GAP
        assert geometry.tile_h == 32 + cs.CAPTION_STRIP_H

    def test_without_captions_the_tile_loses_the_strip(self, tmp_path):
        summary = self._export(tmp_path, thumb=32, draw_text=False)
        geometry = read_layout_sidecar(summary["version_dir"])
        assert geometry is not None
        assert geometry.caption_h == 0
        assert geometry.tile_h == 32

    def test_the_recorded_geometry_matches_the_measured_page(self, tmp_path):
        """Round-trip through a real page, so a drifted constant is caught.

        Compared on `layout` only: thumb/panel_gap/caption_h are provenance and
        are not recoverable from pixels, so a whole-dataclass equality here would
        assert something infer_geometry never claims to do.
        """
        summary = self._export(tmp_path, thumb=32, grid=(4, 5))
        recorded = read_layout_sidecar(summary["version_dir"])
        assert recorded is not None
        page = cs.assemble_grid(_tiles(20, recorded.tile_h, recorded.tile_w), rows=4, cols=5, gap=recorded.gap)[0]
        measured = infer_geometry(page)
        assert measured is not None and measured.layout == recorded.layout

    def test_an_export_with_nothing_to_render_writes_no_sidecar(self, tmp_path):
        summary = cs.export_contact_sheets([], lambda s, t: (None, None), output_dir=tmp_path, version_name="v")
        assert read_layout_sidecar(summary["version_dir"]) is None


@pytest.mark.unit
class TestMalformedVersion:
    """A non-numeric version is unusable sidecar data, not an exception.

    Found by CodeRabbit: int(data["version"]) sat outside the try, so a version
    of "abc" raised ValueError out of a function whose whole contract is to
    return None and let the caller measure the page instead.
    """

    @pytest.mark.parametrize("version", ["abc", None, [1], {"a": 1}])
    def test_it_returns_none_rather_than_raising(self, tmp_path, version):
        (tmp_path / LAYOUT_FILENAME).write_text(
            json.dumps({"version": version, "rows": 2, "cols": 2, "gap": 4, "tile_h": 10, "tile_w": 10})
        )
        assert read_layout_sidecar(tmp_path) is None

    def test_a_numeric_string_version_is_still_accepted(self, tmp_path):
        """A JSON round-trip through a spreadsheet can stringify it."""
        (tmp_path / LAYOUT_FILENAME).write_text(
            json.dumps({"version": "1", "rows": 2, "cols": 3, "gap": 4, "tile_h": 10, "tile_w": 20})
        )
        geometry = read_layout_sidecar(tmp_path)
        assert geometry is not None and geometry.layout == (2, 3, 4, 10, 20)
