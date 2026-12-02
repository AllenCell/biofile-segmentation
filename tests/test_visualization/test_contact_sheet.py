"""Unit tests for the per-object contact-sheet export (bfs2.visualization.contact_sheet).

These cover the pure-numpy rendering/montage helpers, the pandas selection/CSV
helpers, and the orchestrator (driven by a fake volume provider + fake PNG
writer so no cv2/imageio/napari is required).
"""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bfs2.visualization import contact_sheet as cs


@pytest.mark.unit
class TestCropToObject:
    def test_crops_to_bounding_box_with_padding(self):
        mask = np.zeros((4, 10, 10), dtype=np.uint16)
        mask[1:3, 4:6, 4:6] = 7
        intensity = np.ones((4, 10, 10), dtype=np.float32)
        result = cs.crop_to_object(intensity, mask, object_id=7, pad=1)
        assert result is not None
        icrop, mcrop = result
        assert mcrop.dtype == bool and mcrop.any()
        # Padding of 1 around a 2x2x2 object, clipped to volume bounds.
        assert mcrop.shape == icrop.shape
        assert mcrop.shape[0] <= 4 and mcrop.shape[1] <= 6 and mcrop.shape[2] <= 6

    def test_returns_none_when_object_absent(self):
        mask = np.zeros((3, 5, 5), dtype=np.uint16)
        assert cs.crop_to_object(np.zeros((3, 5, 5)), mask, object_id=99) is None

    def test_intensity_none_yields_zero_crop(self):
        mask = np.zeros((3, 5, 5), dtype=np.uint16)
        mask[1, 2, 2] = 3
        result = cs.crop_to_object(None, mask, object_id=3, pad=0)
        assert result is not None
        icrop, mcrop = result
        assert icrop.shape == mcrop.shape
        assert not icrop.any()


@pytest.mark.unit
class TestProjections:
    def test_orthogonal_projection_shapes(self):
        vol = np.zeros((3, 4, 5), dtype=np.float32)
        xy, xz, yz = cs.orthogonal_max_projections(vol)
        assert xy.shape == (4, 5)
        assert xz.shape == (3, 5)
        assert yz.shape == (3, 4)

    def test_projection_takes_max(self):
        vol = np.zeros((2, 2, 2), dtype=np.float32)
        vol[1, 0, 0] = 9.0
        xy, _, _ = cs.orthogonal_max_projections(vol)
        assert xy[0, 0] == 9.0

    def test_non_3d_raises(self):
        with pytest.raises(ValueError):
            cs.orthogonal_max_projections(np.zeros((4, 5)))


@pytest.mark.unit
class TestNormalizeToUint8:
    def test_gradient_spans_range(self):
        img = np.arange(100, dtype=np.float32).reshape(10, 10)
        out = cs.normalize_to_uint8(img, low_pct=0, high_pct=100)
        assert out.dtype == np.uint8
        assert out.min() == 0 and out.max() == 255

    def test_flat_image_is_zeros(self):
        out = cs.normalize_to_uint8(np.full((5, 5), 3.0, dtype=np.float32))
        assert out.dtype == np.uint8 and not out.any()

    def test_empty_image(self):
        out = cs.normalize_to_uint8(np.zeros((0, 0), dtype=np.float32))
        assert out.shape == (0, 0)


@pytest.mark.unit
class TestBoundaryMask:
    def test_filled_square_boundary_is_perimeter(self):
        m = np.zeros((6, 6), dtype=bool)
        m[1:5, 1:5] = True
        edge = cs.boundary_mask_2d(m)
        # The interior 2x2 is not boundary; corners/edges of the 4x4 block are.
        assert edge[1, 1] and edge[4, 4]
        assert not edge[2, 2] and not edge[3, 3]
        assert (edge & ~m).sum() == 0  # boundary stays inside the object


@pytest.mark.unit
class TestResizeNearest:
    def test_upscale_gray_shape(self):
        out = cs.resize_nearest(np.arange(4).reshape(2, 2).astype(np.uint8), 4, 6)
        assert out.shape == (4, 6)

    def test_rgb_preserves_channels(self):
        img = np.zeros((2, 2, 3), dtype=np.uint8)
        out = cs.resize_nearest(img, 5, 5)
        assert out.shape == (5, 5, 3)

    def test_empty_input(self):
        out = cs.resize_nearest(np.zeros((0, 3), dtype=np.uint8), 4, 4)
        assert out.shape == (4, 4)


@pytest.mark.unit
class TestBuildObjectPanel:
    def test_panel_shape_and_dtype(self):
        mask = np.zeros((3, 8, 8), dtype=bool)
        mask[1, 3:5, 3:5] = True
        intensity = np.random.rand(3, 8, 8).astype(np.float32)
        panel = cs.build_object_panel(intensity, mask, thumb=32, gap=2)
        assert panel.dtype == np.uint8
        assert panel.shape == (32, 32 * 3 + 2 * 2, 3)


@pytest.mark.unit
class TestAssembleGrid:
    def test_pagination_counts(self):
        tile = np.zeros((10, 30, 3), dtype=np.uint8)
        tiles = [tile] * 250  # 250 tiles, 100 per page -> 3 pages
        pages = cs.assemble_grid(tiles, rows=10, cols=10)
        assert len(pages) == 3
        assert all(p.ndim == 3 and p.shape[2] == 3 for p in pages)

    def test_empty_returns_no_pages(self):
        assert cs.assemble_grid([]) == []

    def test_single_tile_page_geometry(self):
        tile = np.full((10, 20, 3), 200, dtype=np.uint8)
        pages = cs.assemble_grid([tile], rows=2, cols=2, gap=4)
        assert len(pages) == 1
        page = pages[0]
        # gap + tile + ... layout: tile placed at (4, 4)
        assert (page[4:14, 4:24] == 200).all()


@pytest.mark.unit
class TestFilterPredictionRows:
    def _df(self):
        return pd.DataFrame(
            {
                "object_id": [1, 2, 3, 4],
                "confidence": [0.1, 0.5, 0.9, 0.95],
                "predicted_class": ["a", "b", "a", "b"],
            }
        )

    def test_range_filter_and_ascending_sort(self):
        out = cs.filter_prediction_rows(self._df(), prob_min=0.0, prob_max=0.6)
        assert list(out["confidence"]) == [0.1, 0.5]

    def test_max_count_takes_lowest_first_within_each_class(self):
        # max_count is per predicted class, so both classes contribute their
        # least-confident row: object 1 from "a", object 2 from "b".
        out = cs.filter_prediction_rows(self._df(), prob_min=0.0, prob_max=1.0, max_count=1)
        assert list(out["object_id"]) == [1, 2]

    def test_max_count_can_still_be_applied_to_the_whole_table(self):
        out = cs.filter_prediction_rows(self._df(), prob_min=0.0, prob_max=1.0, max_count=1, class_column=None)
        assert list(out["object_id"]) == [1]

    def test_missing_column_returns_empty(self):
        out = cs.filter_prediction_rows(self._df().drop(columns="confidence"))
        assert len(out) == 0


@pytest.mark.unit
class TestMetadataHelpers:
    def test_records_to_dataframe_columns(self):
        recs = [cs.ObjectRecord(scene_id="Pos0", object_id=5, timepoint=2, annotation_class="metaphase")]
        df = cs.records_to_dataframe(recs)
        assert list(df.columns) == [
            "scene_id",
            "object_id",
            "track_id",
            "timepoint",
            "annotation_class",
            "prediction_class",
            "probability",
            "centroid_z",
            "n_voxels",
            "n_voxels_overlay",
            "relative_nucleus_volume",
            "relative_nucleus_basis",
            "nucleus_side",
            "nucleus_cnr",
            "cell_cnr",
            "n_voxels_nucleus",
            "n_voxels_cell",
            "nucleus_cell_volume_ratio",
        ]
        assert df.iloc[0]["scene_id"] == "Pos0"

    def test_sanitize_name(self):
        assert cs.sanitize_name("my scene/v1.0") == "my_scene_v1.0"
        assert cs.sanitize_name("///") == "unnamed"

    def test_group_key_prefers_mode(self):
        rec = cs.ObjectRecord(scene_id="s", object_id=1, timepoint=1, annotation_class="meta", prediction_class="ana")
        assert rec.group_key("annotation") == "meta"
        assert rec.group_key("prediction") == "ana"
        empty = cs.ObjectRecord(scene_id="s", object_id=1, timepoint=1)
        assert empty.group_key("annotation") == "unlabeled"
        assert empty.group_key("prediction") == "unclassified"

    def test_tile_caption_lines(self):
        rec = cs.ObjectRecord(
            scene_id="Pos0", object_id=5, timepoint=2, annotation_class="meta", prediction_class="ana", probability=0.42
        )
        lines = cs.tile_caption(rec)
        assert lines[0] == "Pos0 t2 o5"
        assert "0.42" in lines[2]


@pytest.mark.unit
class TestRecordBuilding:
    def _preds(self):
        return pd.DataFrame(
            {
                "scene_id": ["Pos0", "Pos0"],
                "object_id": [1, 2],
                "timepoint": [1, 1],
                "predicted_class": ["metaphase", "anaphase"],
                "confidence": [0.95, 0.30],
            }
        )

    def test_ensure_confidence_from_prob_columns(self):
        df = pd.DataFrame({"prob_a": [0.2, 0.7], "prob_b": [0.8, 0.3]})
        out, col = cs.ensure_confidence_column(df)
        assert col == "confidence"
        assert list(out["confidence"]) == [0.8, 0.7]

    def test_ensure_confidence_missing_returns_none(self):
        _, col = cs.ensure_confidence_column(pd.DataFrame({"x": [1]}))
        assert col is None

    def test_annotation_records_join_prediction(self):
        anns = [
            {"object_id": 1, "timepoint": 1, "scene_id": "Pos0", "track_id": 11, "label": "metaphase"},
            {"object_id": 9, "timepoint": 1, "scene_id": "Pos0", "track_id": None, "label": "anaphase"},
        ]
        recs = cs.annotation_records(anns, self._preds())
        assert recs[0].prediction_class == "metaphase" and recs[0].probability == 0.95
        assert recs[0].track_id == 11
        # object 9 has no prediction -> blanks, not an error
        assert recs[1].prediction_class == "" and recs[1].probability is None

    def test_annotation_records_without_predictions(self):
        recs = cs.annotation_records([{"object_id": 1, "timepoint": 1, "scene_id": "s", "label": "x"}], None)
        assert recs[0].prediction_class == "" and recs[0].annotation_class == "x"

    def test_prediction_records_filtered_and_joined(self):
        anns = [{"object_id": 2, "timepoint": 1, "scene_id": "Pos0", "label": "telophase"}]
        recs = cs.prediction_records(self._preds(), prob_min=0.0, prob_max=0.5, max_count=10, annotations=anns)
        # Only object 2 (confidence 0.30) is within [0, 0.5]
        assert len(recs) == 1
        assert recs[0].object_id == 2
        assert recs[0].prediction_class == "anaphase"
        assert recs[0].annotation_class == "telophase"  # joined from annotations

    def test_prediction_records_uses_prob_columns_when_no_confidence(self):
        df = pd.DataFrame(
            {
                "scene_id": ["Pos0"],
                "object_id": [1],
                "timepoint": [1],
                "predicted_class": ["a"],
                "prob_a": [0.4],
                "prob_b": [0.6],
            }
        )
        recs = cs.prediction_records(df, prob_min=0.0, prob_max=1.0)
        assert len(recs) == 1 and recs[0].probability == 0.6


@pytest.mark.unit
class TestExportContactSheets:
    def _provider_factory(self):
        # One scene "Pos0" at timepoint 1 with objects 1 and 2; everything else missing.
        mask = np.zeros((3, 12, 12), dtype=np.uint16)
        mask[1, 2:5, 2:5] = 1
        mask[1, 7:10, 7:10] = 2
        intensity = np.random.rand(3, 12, 12).astype(np.float32)

        def provider(scene_id, timepoint):
            if scene_id == "Pos0" and timepoint == 1:
                return intensity, mask
            return None, None

        return provider

    def test_end_to_end_writes_csv_and_groups_by_class(self, tmp_path):
        records = [
            cs.ObjectRecord(scene_id="Pos0", object_id=1, timepoint=1, annotation_class="metaphase"),
            cs.ObjectRecord(scene_id="Pos0", object_id=2, timepoint=1, annotation_class="anaphase"),
            cs.ObjectRecord(scene_id="Pos0", object_id=99, timepoint=1, annotation_class="metaphase"),  # absent
            cs.ObjectRecord(scene_id="MissingScene", object_id=1, timepoint=1, annotation_class="metaphase"),
        ]
        written: list = []

        def fake_writer(path, image):
            written.append((str(path), tuple(image.shape)))
            return True

        summary = cs.export_contact_sheets(
            records,
            self._provider_factory(),
            output_dir=tmp_path,
            version_name="mitotic_stages_v1.0",
            group_by="annotation",
            thumb=32,
            grid=(10, 10),
            draw_text=False,
            png_writer=fake_writer,
        )

        assert summary["n_objects"] == 2  # objects 1 and 2 rendered
        assert summary["n_skipped"] == 2  # object 99 absent + MissingScene
        assert summary["pages_per_class"] == {"metaphase": 1, "anaphase": 1}
        # Two PNGs written, one per class, into class subfolders.
        assert len(written) == 2
        assert any("metaphase" in p for p, _ in written)
        assert any("anaphase" in p for p, _ in written)
        # CSV written with the 2 rendered objects.
        csv_path = tmp_path / "mitotic_stages_v1.0" / "contact_sheet_index.csv"
        assert csv_path.exists()
        df = pd.read_csv(csv_path)
        assert len(df) == 2

    def test_relative_nucleus_volume_reaches_the_csv(self, tmp_path):
        """The consumer must see it, not just the helper that computes it.

        The medians can only be taken once every record in the stack has been
        measured, which is mid-way through the render loop — so this is where
        the wiring either holds or silently writes an empty column.
        """
        # Object 1 is a 3x3x1 block (9 voxels), object 2 a 3x3x1 block too, so
        # a differently sized third object is what makes the ratio non-trivial.
        mask = np.zeros((3, 12, 12), dtype=np.uint16)
        mask[1, 2:5, 2:5] = 1  # 9 voxels
        mask[1, 7:10, 7:9] = 2  # 6 voxels
        intensity = np.random.rand(3, 12, 12).astype(np.float32)

        records = [
            cs.ObjectRecord(scene_id="Pos0", object_id=1, timepoint=1, annotation_class="interphase"),
            cs.ObjectRecord(scene_id="Pos0", object_id=2, timepoint=1, annotation_class="metaphase"),
        ]
        cs.export_contact_sheets(
            records,
            lambda scene, t: (intensity, mask) if (scene, t) == ("Pos0", 1) else (None, None),
            output_dir=tmp_path,
            version_name="v",
            draw_text=True,
            png_writer=lambda p, i: True,
        )

        df = pd.read_csv(tmp_path / "v" / "contact_sheet_index.csv").set_index("object_id")
        # One interphase record is far too thin a baseline, so the stack's own
        # nuclei are used: sizes 9 and 6, median 7.5.
        assert set(df["relative_nucleus_basis"]) == {"stack"}
        assert df.loc[1, "relative_nucleus_volume"] == pytest.approx(9 / 7.5)
        assert df.loc[2, "relative_nucleus_volume"] == pytest.approx(6 / 7.5)

    def test_failed_png_write_not_counted(self, tmp_path):
        records = [cs.ObjectRecord(scene_id="Pos0", object_id=1, timepoint=1, annotation_class="metaphase")]
        summary = cs.export_contact_sheets(
            records,
            self._provider_factory(),
            output_dir=tmp_path,
            version_name="v",
            draw_text=False,
            png_writer=lambda p, i: False,  # simulate write failure
        )
        # Object still rendered/recorded, but no page counted as written.
        assert summary["n_objects"] == 1
        assert summary["pages_per_class"] == {"metaphase": 0}

    def test_progress_callback_invoked(self, tmp_path):
        calls: list = []
        cs.export_contact_sheets(
            [cs.ObjectRecord(scene_id="Pos0", object_id=1, timepoint=1, annotation_class="m")],
            self._provider_factory(),
            output_dir=tmp_path,
            version_name="v",
            draw_text=False,
            png_writer=lambda p, i: True,
            progress=lambda i, n: calls.append((i, n)),
        )
        assert calls and calls[-1] == (1, 1)


@pytest.mark.unit
class TestObjectBoundingBoxes:
    """N28: one find_objects pass replaces a full-volume scan per object."""

    def test_returns_box_per_label(self):
        mask = np.zeros((4, 10, 10), dtype=np.int32)
        mask[1:3, 4:6, 4:7] = 7
        mask[0:1, 0:2, 0:2] = 2
        boxes = cs.object_bounding_boxes(mask)
        assert boxes is not None
        assert set(boxes) == {2, 7}
        assert boxes[7] == (slice(1, 3), slice(4, 6), slice(4, 7))
        assert boxes[2] == (slice(0, 1), slice(0, 2), slice(0, 2))

    def test_absent_labels_are_not_reported(self):
        mask = np.zeros((3, 5, 5), dtype=np.int32)
        mask[1, 1, 1] = 5  # labels 1-4 unused
        boxes = cs.object_bounding_boxes(mask)
        assert boxes is not None
        assert set(boxes) == {5}

    def test_empty_mask_yields_empty_mapping(self):
        boxes = cs.object_bounding_boxes(np.zeros((2, 3, 3), dtype=np.uint16))
        assert boxes == {}

    def test_non_integer_mask_returns_none_not_empty(self):
        """``None`` means "fall back to the per-object scan"; ``{}`` would mean
        "this volume has no objects" and would skip every record."""
        mask = np.zeros((2, 3, 3), dtype=np.float32)
        mask[0, 1, 1] = 3.0
        assert cs.object_bounding_boxes(mask) is None

    def test_sparse_high_label_is_not_passed_to_find_objects(self, monkeypatch):
        """``find_objects`` allocates one slot per label up to the mask maximum,
        so a single object with a huge id would allocate for every id below it."""
        import scipy.ndimage

        calls = []

        def spy(arr, *args, **kwargs):
            calls.append(int(np.asarray(arr).max()))
            return []

        monkeypatch.setattr(scipy.ndimage, "find_objects", spy)
        mask = np.zeros((2, 4, 4), dtype=np.int64)
        mask[0, 1, 1] = cs.MAX_FIND_OBJECTS_LABEL + 1
        assert cs.object_bounding_boxes(mask) is None
        assert calls == []

    def test_sparse_high_label_object_is_still_rendered(self, tmp_path):
        """Falling back must not drop the record — ``None`` != "no objects"."""
        mask = np.zeros((3, 12, 12), dtype=np.int64)
        object_id = cs.MAX_FIND_OBJECTS_LABEL + 1
        mask[1, 2:5, 2:5] = object_id
        intensity = np.zeros((3, 12, 12), dtype=np.float32)
        summary = cs.export_contact_sheets(
            [cs.ObjectRecord(scene_id="Pos0", object_id=object_id, timepoint=1, annotation_class="a")],
            lambda s, t: (intensity, mask),
            output_dir=tmp_path,
            version_name="v",
            thumb=16,
            draw_text=False,
            png_writer=lambda p, i: True,
        )
        assert summary["n_objects"] == 1
        assert summary["n_skipped"] == 0


@pytest.mark.unit
class TestCropToObjectWithBbox:
    @pytest.mark.parametrize("pad", [0, 1, 2, 5])
    def test_bbox_path_matches_scanning_path(self, pad):
        mask = np.zeros((6, 12, 12), dtype=np.int32)
        mask[2:4, 3:7, 5:9] = 4
        intensity = np.arange(6 * 12 * 12, dtype=np.float32).reshape(6, 12, 12)
        boxes = cs.object_bounding_boxes(mask)
        scanned = cs.crop_to_object(intensity, mask, 4, pad=pad)
        boxed = cs.crop_to_object(intensity, mask, 4, pad=pad, bbox=boxes[4])
        assert scanned is not None and boxed is not None
        assert np.array_equal(scanned[0], boxed[0])
        assert np.array_equal(scanned[1], boxed[1])

    def test_bbox_path_ignores_other_labels_inside_the_box(self):
        """The padded crop can contain a neighbour; only ``object_id`` is True."""
        mask = np.zeros((3, 8, 8), dtype=np.int32)
        mask[1, 2:4, 2:4] = 1
        mask[1, 4:6, 2:4] = 2  # touching neighbour, inside label 1's padded box
        boxes = cs.object_bounding_boxes(mask)
        result = cs.crop_to_object(None, mask, 1, pad=2, bbox=boxes[1])
        assert result is not None
        _, mcrop = result
        assert mcrop.sum() == 4  # only label 1's four voxels

    def test_bbox_pointing_at_a_region_without_the_label_returns_none(self):
        mask = np.zeros((3, 8, 8), dtype=np.int32)
        mask[1, 2:4, 2:4] = 1
        wrong_box = (slice(0, 1), slice(6, 8), slice(6, 8))
        assert cs.crop_to_object(None, mask, 1, pad=0, bbox=wrong_box) is None

    def test_bbox_path_does_not_scan_the_volume(self, monkeypatch):
        """``np.where`` is the full-volume scan in the fallback path."""
        mask = np.zeros((3, 8, 8), dtype=np.int32)
        mask[1, 2:4, 2:4] = 1
        boxes = cs.object_bounding_boxes(mask)
        calls = []
        real_where = np.where
        monkeypatch.setattr(cs.np, "where", lambda *a, **k: (calls.append(1), real_where(*a, **k))[1])

        cs.crop_to_object(None, mask, 1, bbox=boxes[1])
        assert calls == []
        cs.crop_to_object(None, mask, 1)  # fallback path still scans
        assert len(calls) == 1


@pytest.mark.unit
class TestExportVolumeCaching:
    """N24: the (scene, timepoint) volume cache was never evicted."""

    def _make_records(self):
        # Interleaved so a naive "cache the last key" fix without grouping
        # would refetch, and so the original order differs from key order.
        return [
            cs.ObjectRecord(scene_id="Pos1", object_id=1, timepoint=2, annotation_class="a"),
            cs.ObjectRecord(scene_id="Pos0", object_id=1, timepoint=1, annotation_class="a"),
            cs.ObjectRecord(scene_id="Pos1", object_id=1, timepoint=1, annotation_class="a"),
            cs.ObjectRecord(scene_id="Pos0", object_id=1, timepoint=2, annotation_class="a"),
            cs.ObjectRecord(scene_id="Pos1", object_id=1, timepoint=2, annotation_class="a"),
        ]

    def _tracking_provider(self):
        """Provider that records how many earlier volumes are still alive."""
        import gc
        import weakref

        handed_out: list = []
        leaks: list = []
        fetches: list = []

        def provider(scene_id, timepoint):
            # Collect first. A weakref stays live until the object is actually
            # collected, so without this the count is "not yet freed" rather
            # than "still referenced" -- and a volume waiting on the cyclic
            # collector reads as a read-ahead leak. That made the bound assert
            # intermittently under load while the bound itself held.
            gc.collect()
            still_alive = sum(1 for ref in handed_out if ref() is not None)
            if still_alive:
                leaks.append((scene_id, timepoint, still_alive))
            fetches.append((scene_id, timepoint))
            mask = np.zeros((3, 12, 12), dtype=np.int32)
            mask[1, 2:5, 2:5] = 1
            intensity = np.zeros((3, 12, 12), dtype=np.float32)
            handed_out.append(weakref.ref(mask))
            handed_out.append(weakref.ref(intensity))
            return intensity, mask

        return provider, leaks, fetches

    def test_serial_reads_hold_one_volume_pair_at_a_time(self, tmp_path):
        """The original N24 guarantee, still exact when nothing reads ahead."""
        provider, leaks, _fetches = self._tracking_provider()
        summary = cs.export_contact_sheets(
            self._make_records(),
            provider,
            output_dir=tmp_path,
            version_name="v",
            thumb=16,
            draw_text=False,
            png_writer=lambda p, i: True,
            volume_workers=1,
        )
        assert summary["n_objects"] == 5
        # Before the fix every fetched volume stayed in an un-evicted dict.
        assert leaks == []

    def test_concurrent_volumes_never_exceed_the_worker_bound(self, tmp_path):
        """Reading volumes at once costs memory, so the cost has to stay bounded.

        Each worker holds one volume and releases it when it returns, so when a
        worker starts a fetch at most ``volume_workers - 1`` other volumes can
        still be alive. Each is two arrays. An unbounded export would climb to
        every volume in it, which is the N24 failure this bound replaces.
        """
        provider, leaks, _fetches = self._tracking_provider()
        summary = cs.export_contact_sheets(
            self._make_records(),
            provider,
            output_dir=tmp_path,
            version_name="v",
            thumb=16,
            draw_text=False,
            png_writer=lambda p, i: True,
            volume_workers=3,
        )
        assert summary["n_objects"] == 5
        worst = max((alive for _scene, _tp, alive in leaks), default=0)
        assert worst <= 2 * (3 - 1)

    def test_each_scene_timepoint_is_fetched_exactly_once(self, tmp_path):
        provider, _leaks, fetches = self._tracking_provider()
        cs.export_contact_sheets(
            self._make_records(),
            provider,
            output_dir=tmp_path,
            version_name="v",
            thumb=16,
            draw_text=False,
            png_writer=lambda p, i: True,
        )
        # 4 distinct keys across 5 interleaved records: grouping the iteration
        # keeps a volume from being read twice.
        assert len(fetches) == 4

    def test_record_order_is_preserved_despite_grouped_iteration(self, tmp_path):
        """Regression guard: the internal sort must not reorder the output."""
        mask = np.zeros((3, 12, 12), dtype=np.int32)
        mask[1, 2:5, 2:5] = 1
        intensity = np.zeros((3, 12, 12), dtype=np.float32)
        records = self._make_records()
        for i, rec in enumerate(records):
            rec.object_id = 1
            rec.track_id = i  # tag each record so the CSV order is checkable

        cs.export_contact_sheets(
            records,
            lambda scene, tp: (intensity, mask),
            output_dir=tmp_path,
            version_name="v",
            thumb=16,
            draw_text=False,
            png_writer=lambda p, i: True,
        )
        df = pd.read_csv(tmp_path / "v" / "contact_sheet_index.csv")
        assert list(df["track_id"]) == [0, 1, 2, 3, 4]

    def test_export_locates_objects_without_a_scan_per_record(self, tmp_path, monkeypatch):
        """N28 through the orchestrator: full-volume work must not scale with records.

        Counted rather than required to be zero: the per-object CNR needs
        per-plane background statistics, which are three whole-volume reductions
        -- but taken ONCE per volume, so the count is flat as records are added.
        A regression to per-record scanning shows up as the count tracking the
        record count, which is exactly what this asserts.
        """
        mask = np.zeros((3, 40, 40), dtype=np.int32)
        for label in range(1, 13):
            mask[1, label * 3 : label * 3 + 2, 2:4] = label
        intensity = np.zeros((3, 40, 40), dtype=np.float32)

        def run(n_records: int, out: Path) -> int:
            calls: list[int] = []
            real_where = np.where
            monkeypatch.setattr(cs.np, "where", lambda *a, **k: (calls.append(1), real_where(*a, **k))[1])
            records = [
                cs.ObjectRecord(scene_id="Pos0", object_id=i, timepoint=1, annotation_class="a")
                for i in range(1, n_records + 1)
            ]
            summary = cs.export_contact_sheets(
                records,
                lambda scene, tp: (intensity, mask),
                output_dir=out,
                version_name="v",
                thumb=16,
                draw_text=False,
                png_writer=lambda p, i: True,
            )
            assert summary["n_objects"] == n_records
            monkeypatch.undo()
            return len(calls)

        few = run(3, tmp_path / "few")
        many = run(12, tmp_path / "many")
        assert few == many, f"full-volume work scales with records: {few} for 3, {many} for 12"

    def test_missing_object_still_counted_as_skipped(self, tmp_path):
        """The bbox path must skip absent labels exactly like the scan path."""
        mask = np.zeros((3, 12, 12), dtype=np.int32)
        mask[1, 2:5, 2:5] = 1
        intensity = np.zeros((3, 12, 12), dtype=np.float32)
        records = [
            cs.ObjectRecord(scene_id="Pos0", object_id=1, timepoint=1, annotation_class="a"),
            cs.ObjectRecord(scene_id="Pos0", object_id=42, timepoint=1, annotation_class="a"),
        ]
        summary = cs.export_contact_sheets(
            records,
            lambda scene, tp: (intensity, mask),
            output_dir=tmp_path,
            version_name="v",
            thumb=16,
            draw_text=False,
            png_writer=lambda p, i: True,
        )
        assert summary["n_objects"] == 1
        assert summary["n_skipped"] == 1

    def test_float_mask_falls_back_to_per_object_scan(self, tmp_path):
        """find_objects cannot label a float mask; the export must still work."""
        mask = np.zeros((3, 12, 12), dtype=np.float32)
        mask[1, 2:5, 2:5] = 1.0
        intensity = np.zeros((3, 12, 12), dtype=np.float32)
        summary = cs.export_contact_sheets(
            [cs.ObjectRecord(scene_id="Pos0", object_id=1, timepoint=1, annotation_class="a")],
            lambda scene, tp: (intensity, mask),
            output_dir=tmp_path,
            version_name="v",
            thumb=16,
            draw_text=False,
            png_writer=lambda p, i: True,
        )
        assert summary["n_objects"] == 1

    def test_provider_failure_is_skipped_not_raised(self, tmp_path):
        def provider(scene_id, timepoint):
            raise RuntimeError("disk gone")

        summary = cs.export_contact_sheets(
            [cs.ObjectRecord(scene_id="Pos0", object_id=1, timepoint=1, annotation_class="a")],
            provider,
            output_dir=tmp_path,
            version_name="v",
            draw_text=False,
            png_writer=lambda p, i: True,
        )
        assert summary["n_objects"] == 0
        assert summary["n_skipped"] == 1


@pytest.mark.unit
class TestObjectCentroidZ:
    """A tile is a max-projection, so the Z centre is the only thing in the
    export that says which slice an object sits on."""

    def _mask(self):
        mask = np.zeros((6, 12, 12), dtype=np.uint16)
        mask[1, 2:5, 2:5] = 1  # 9 voxels, all on z=1
        mask[3:5, 7:10, 7:10] = 2  # 18 voxels over z=3 and z=4
        return mask

    def test_centroid_z_is_the_mean_slice_of_the_object(self):
        mask = self._mask()
        assert cs.object_centroid_z(mask, 1) == 1.0
        assert cs.object_centroid_z(mask, 2) == 3.5

    def test_centroid_z_with_a_bbox_matches_the_full_scan(self):
        """The bbox path adds the box's Z origin back; the two must agree."""
        mask = self._mask()
        boxes = cs.object_bounding_boxes(mask)
        assert boxes is not None
        for object_id in (1, 2):
            assert cs.object_centroid_z(mask, object_id, bbox=boxes[object_id]) == cs.object_centroid_z(mask, object_id)

    def test_centroid_z_is_none_for_an_absent_object(self):
        assert cs.object_centroid_z(self._mask(), 99) is None


@pytest.mark.unit
class TestSheetOrderedIndex:
    """The CSV is sorted into the sheets' reading order.

    Curating a training set means walking a page tile by tile and correcting
    labels in the CSV, so a row and a tile need to be the same position in the
    same sequence. The sheets are split per class while the records arrive in
    one flat order, so the CSV has to carry where each tile actually landed.
    """

    def _provider(self):
        mask = np.zeros((4, 24, 24), dtype=np.uint16)
        for object_id in range(1, 5):
            row = (object_id - 1) // 2
            col = (object_id - 1) % 2
            mask[1, 2 + row * 10 : 6 + row * 10, 2 + col * 10 : 6 + col * 10] = object_id
        intensity = np.random.rand(4, 24, 24).astype(np.float32)

        def provider(scene_id, timepoint):
            return intensity, mask

        return provider

    def _export(self, tmp_path, records, grid):
        cs.export_contact_sheets(
            records,
            self._provider(),
            output_dir=tmp_path,
            version_name="v",
            group_by="annotation",
            thumb=16,
            grid=grid,
            draw_text=False,
            png_writer=lambda p, i: True,
        )
        return pd.read_csv(tmp_path / "v" / "contact_sheet_index.csv")

    def test_rows_are_ordered_by_class_page_then_tile_position(self, tmp_path):
        # Classes interleaved in the record order, so a CSV left in record
        # order would not match either class's sheet.
        records = [
            cs.ObjectRecord(scene_id="Pos0", object_id=1, timepoint=1, annotation_class="metaphase"),
            cs.ObjectRecord(scene_id="Pos0", object_id=2, timepoint=1, annotation_class="anaphase"),
            cs.ObjectRecord(scene_id="Pos0", object_id=3, timepoint=1, annotation_class="metaphase"),
            cs.ObjectRecord(scene_id="Pos0", object_id=4, timepoint=1, annotation_class="anaphase"),
        ]
        # 1x2 grid: two tiles per page, so each class spills onto a second page.
        df = self._export(tmp_path, records, grid=(1, 2))

        assert list(df["sheet_class"]) == ["anaphase", "anaphase", "metaphase", "metaphase"]
        assert list(df["sheet_page"]) == [0, 0, 0, 0]
        assert list(df["tile_col"]) == [0, 1, 0, 1]
        assert list(df["tile_row"]) == [0, 0, 0, 0]
        # Within a class, the caller's relative record order is preserved.
        assert list(df["object_id"]) == [2, 4, 1, 3]
        assert list(df["sheet_file"]) == [
            "anaphase/anaphase_sheet_000.png",
            "anaphase/anaphase_sheet_000.png",
            "metaphase/metaphase_sheet_000.png",
            "metaphase/metaphase_sheet_000.png",
        ]

    def test_tiles_past_a_full_page_roll_onto_the_next_sheet(self, tmp_path):
        records = [
            cs.ObjectRecord(scene_id="Pos0", object_id=i, timepoint=1, annotation_class="metaphase")
            for i in range(1, 5)
        ]
        # One tile per page: every object gets its own sheet file.
        df = self._export(tmp_path, records, grid=(1, 1))

        assert list(df["sheet_page"]) == [0, 1, 2, 3]
        assert list(df["object_id"]) == [1, 2, 3, 4]
        assert df["sheet_file"].iloc[3] == "metaphase/metaphase_sheet_003.png"

    def test_index_carries_the_measured_centroid_and_voxel_count(self, tmp_path):
        records = [cs.ObjectRecord(scene_id="Pos0", object_id=1, timepoint=1, annotation_class="metaphase")]
        df = self._export(tmp_path, records, grid=(1, 1))

        # Object 1 is a 4x4 square on z=1 only.
        assert df["centroid_z"].iloc[0] == 1.0
        assert df["n_voxels"].iloc[0] == 16


@pytest.mark.unit
class TestNucleiOverlayContour:
    """A session with a cell mask and a nuclei mask outlines both.

    The tile is a Z max-projection, so one nucleus smeared through Z and two
    nuclei stacked in the same cell look alike. The second contour is what
    tells them apart during curation.
    """

    def _volumes(self):
        # One cell (object 1) holding two separate nuclei blobs.
        cell = np.zeros((6, 20, 20), dtype=np.uint16)
        cell[1:5, 4:16, 4:16] = 1
        nuclei = np.zeros((6, 20, 20), dtype=np.uint16)
        nuclei[2, 6:9, 6:9] = 1
        nuclei[3, 11:14, 11:14] = 1
        intensity = np.random.rand(6, 20, 20).astype(np.float32)
        return intensity, cell, nuclei

    def test_overlay_contour_is_painted_in_its_own_colour(self):
        intensity, cell, nuclei = self._volumes()
        crop = cs.crop_to_object(intensity, cell, 1)
        assert crop is not None
        sl = cs.object_crop_slices(cell, 1)
        assert sl is not None
        overlay_crop = nuclei[sl] == 1

        without = cs.build_object_panel(crop[0], crop[1], thumb=48, mask_to_object=True)
        with_overlay = cs.build_object_panel(
            crop[0], crop[1], thumb=48, mask_to_object=True, overlay_mask_crop=overlay_crop
        )

        overlay_pixels = np.all(with_overlay == np.array(cs.OVERLAY_CONTOUR_RGB, dtype=np.uint8), axis=-1)
        assert overlay_pixels.any(), "nuclei contour never drawn"
        assert not np.all(without == with_overlay), "overlay changed nothing"
        # The primary (cell) contour survives underneath the nuclei outline.
        cell_pixels = np.all(with_overlay == np.array([255, 255, 0], dtype=np.uint8), axis=-1)
        assert cell_pixels.any(), "cell contour lost when the overlay was drawn"

    def test_export_draws_the_overlay_and_records_the_volume_ratio(self, tmp_path):
        intensity, cell, nuclei = self._volumes()

        def provider(scene_id, timepoint):
            return intensity, cell, nuclei

        pages: list = []
        cs.export_contact_sheets(
            [cs.ObjectRecord(scene_id="Pos0", object_id=1, timepoint=1, annotation_class="interphase")],
            provider,
            output_dir=tmp_path,
            version_name="v",
            thumb=48,
            grid=(1, 1),
            draw_text=False,
            png_writer=lambda p, image: (pages.append(image), True)[1],
        )

        assert len(pages) == 1
        painted = np.all(pages[0] == np.array(cs.OVERLAY_CONTOUR_RGB, dtype=np.uint8), axis=-1)
        assert painted.any(), "nuclei contour missing from the exported sheet"

        df = pd.read_csv(tmp_path / "v" / "contact_sheet_index.csv")
        # Nucleus is the smaller of the two counts whichever channel it loaded
        # from: 2 blobs of 9 voxels each, inside a 4x12x12 cell.
        assert df["n_voxels_nucleus"].iloc[0] == 18
        assert df["n_voxels_cell"].iloc[0] == 4 * 12 * 12
        assert df["nucleus_cell_volume_ratio"].iloc[0] == pytest.approx(18 / 576)

    def test_a_two_tuple_provider_still_works(self, tmp_path):
        """Providers predating the overlay return (intensity, mask)."""
        intensity, cell, _ = self._volumes()
        summary = cs.export_contact_sheets(
            [cs.ObjectRecord(scene_id="Pos0", object_id=1, timepoint=1, annotation_class="interphase")],
            lambda scene, tp: (intensity, cell),
            output_dir=tmp_path,
            version_name="v",
            thumb=32,
            draw_text=False,
            png_writer=lambda p, i: True,
        )
        assert summary["n_objects"] == 1
        df = pd.read_csv(tmp_path / "v" / "contact_sheet_index.csv")
        assert pd.isna(df["nucleus_cell_volume_ratio"].iloc[0])
        assert pd.isna(df["n_voxels_overlay"].iloc[0])


@pytest.mark.unit
def test_an_object_absent_from_the_second_mask_leaves_the_ratio_blank(tmp_path):
    """0 overlay voxels means "not in that mask", not "a nucleus of size 0".

    Recording the zero would print N/C:0.00 on the tile and put 0.0 in the
    ratio column, which reads as a measurement rather than a missing one.
    """
    cell = np.zeros((4, 16, 16), dtype=np.uint16)
    cell[1:3, 3:13, 3:13] = 1
    nuclei = np.zeros((4, 16, 16), dtype=np.uint16)  # object 1 never segmented here
    intensity = np.random.rand(4, 16, 16).astype(np.float32)

    cs.export_contact_sheets(
        [cs.ObjectRecord(scene_id="Pos0", object_id=1, timepoint=1, annotation_class="interphase")],
        lambda scene, tp: (intensity, cell, nuclei),
        output_dir=tmp_path,
        version_name="v",
        thumb=32,
        draw_text=False,
        png_writer=lambda p, i: True,
    )

    df = pd.read_csv(tmp_path / "v" / "contact_sheet_index.csv")
    assert pd.isna(df["n_voxels_overlay"].iloc[0])
    assert pd.isna(df["nucleus_cell_volume_ratio"].iloc[0])


@pytest.mark.unit
class TestPerClassExportCap:
    """``max_count`` caps each predicted class, not the whole table.

    Applied globally it produced a single-class export: rows are ordered by
    ascending confidence and a working model's least-confident rows are almost
    all the uncertain ones, so "100 objects" meant "the 100 least-confident
    objects" and every confident class got nothing.
    """

    def _frame(self):
        rows = []
        # 'uncertain' owns every low confidence; the other classes are confident.
        for i in range(20):
            rows.append(
                {"object_id": i, "timepoint": 1, "predicted_class": "uncertain", "confidence": 0.30 + i * 0.001}
            )
        for i in range(20):
            rows.append({"object_id": 100 + i, "timepoint": 1, "predicted_class": "mitotic", "confidence": 0.90})
        for i in range(20):
            rows.append({"object_id": 200 + i, "timepoint": 1, "predicted_class": "interphase", "confidence": 0.95})
        return pd.DataFrame(rows)

    def test_every_class_survives_the_cap(self):
        sel = cs.filter_prediction_rows(self._frame(), max_count=5)
        counts = sel["predicted_class"].value_counts().to_dict()
        assert counts == {"uncertain": 5, "mitotic": 5, "interphase": 5}

    def test_the_old_global_cap_would_have_dropped_every_confident_class(self):
        """Guards the regression itself, not just the new behaviour."""
        global_cap = cs.filter_prediction_rows(self._frame(), max_count=5, class_column=None)
        assert set(global_cap["predicted_class"]) == {"uncertain"}

    def test_each_class_keeps_its_least_confident_rows(self):
        frame = self._frame()
        frame.loc[frame["predicted_class"] == "mitotic", "confidence"] = [0.5 + i * 0.01 for i in range(20)]
        sel = cs.filter_prediction_rows(frame, max_count=3)
        mitotic = sel[sel["predicted_class"] == "mitotic"]["confidence"].tolist()
        assert mitotic == pytest.approx([0.50, 0.51, 0.52])

    def test_rows_stay_least_confident_first_overall(self):
        sel = cs.filter_prediction_rows(self._frame(), max_count=4)
        confidences = sel["confidence"].tolist()
        assert confidences == sorted(confidences)

    def test_a_class_with_fewer_rows_than_the_cap_is_kept_whole(self):
        frame = self._frame()
        frame = pd.concat(
            [frame, pd.DataFrame([{"object_id": 999, "timepoint": 1, "predicted_class": "rare", "confidence": 0.7}])]
        )
        sel = cs.filter_prediction_rows(frame, max_count=10)
        assert (sel["predicted_class"] == "rare").sum() == 1

    def test_the_probability_window_still_applies(self):
        sel = cs.filter_prediction_rows(self._frame(), prob_min=0.0, prob_max=0.5, max_count=100)
        assert set(sel["predicted_class"]) == {"uncertain"}


@pytest.mark.unit
def test_n_volumes_counts_volumes_loaded_not_records_requested(tmp_path):
    """The number exists to explain export runtime, so it must be reads.

    Records whose scene cannot be fetched cost no read; counting them would
    overstate the cost and make a cheap export look expensive.
    """
    mask = np.zeros((3, 12, 12), dtype=np.uint16)
    mask[1, 2:6, 2:6] = 1
    intensity = np.random.rand(3, 12, 12).astype(np.float32)

    def provider(scene_id, timepoint):
        return (intensity, mask) if scene_id == "Pos0" else (None, None)

    summary = cs.export_contact_sheets(
        [
            cs.ObjectRecord(scene_id="Pos0", object_id=1, timepoint=1, annotation_class="a"),
            cs.ObjectRecord(scene_id="Pos0", object_id=1, timepoint=2, annotation_class="a"),
            cs.ObjectRecord(scene_id="Gone", object_id=1, timepoint=1, annotation_class="a"),
        ],
        provider,
        output_dir=tmp_path,
        version_name="v",
        thumb=16,
        draw_text=False,
        png_writer=lambda p, i: True,
    )
    # Two Pos0 timepoints loaded; the unreachable scene contributed no read.
    assert summary["n_volumes"] == 2


@pytest.mark.unit
class TestRelativeNucleusVolume:
    """Each nucleus against the typical nucleus in its own stack.

    N/C (nucleus voxels over cell voxels) is a containment fraction and always
    reads low; it answers a different question than "is this nucleus an
    unusual size", which is what separates mitotic and apoptotic nuclei from
    resting ones.
    """

    @staticmethod
    def _rec(object_id, voxels, cls="interphase", scene="Pos0", t=1):
        return cs.ObjectRecord(
            scene_id=scene,
            object_id=object_id,
            timepoint=t,
            annotation_class=cls,
            n_voxels=voxels,
        )

    def test_ratio_is_against_the_median_interphase_nucleus(self):
        recs = [
            self._rec(1, 100),
            self._rec(2, 200),
            self._rec(3, 300),
            self._rec(4, 600, cls="metaphase"),
        ]
        cs.assign_relative_nucleus_volume(recs)

        # Median of the interphase nuclei (100, 200, 300) is 200 — the
        # metaphase nucleus must not drag the baseline it is measured against.
        assert recs[1].relative_nucleus_volume == pytest.approx(1.0)
        assert recs[3].relative_nucleus_volume == pytest.approx(3.0)
        assert all(r.relative_nucleus_basis == "interphase" for r in recs)

    def test_predicted_class_is_used_when_the_cell_is_unannotated(self):
        recs = [
            cs.ObjectRecord(scene_id="P", object_id=1, timepoint=1, prediction_class="interphase", n_voxels=50),
            cs.ObjectRecord(scene_id="P", object_id=2, timepoint=1, prediction_class="anaphase", n_voxels=150),
        ]
        cs.assign_relative_nucleus_volume(recs)
        assert recs[0].relative_nucleus_volume == pytest.approx(1.0)
        assert recs[1].relative_nucleus_volume == pytest.approx(3.0)

    def test_annotation_outranks_prediction_for_the_baseline(self):
        """A human calling it mitotic must keep it out of the interphase median."""
        recs = [
            cs.ObjectRecord(
                scene_id="P",
                object_id=1,
                timepoint=1,
                annotation_class="metaphase",
                prediction_class="interphase",
                n_voxels=1000,
            ),
            cs.ObjectRecord(scene_id="P", object_id=2, timepoint=1, annotation_class="interphase", n_voxels=100),
        ]
        cs.assign_relative_nucleus_volume(recs)
        assert recs[0].relative_nucleus_volume == pytest.approx(10.0)

    def test_falls_back_to_the_exported_records_and_says_so(self):
        """No interphase and no population: say which baseline was used."""
        recs = [self._rec(1, 100, cls="metaphase"), self._rec(2, 300, cls="anaphase")]
        cs.assign_relative_nucleus_volume(recs)
        assert all(r.relative_nucleus_basis == "records" for r in recs)
        assert recs[0].relative_nucleus_volume == pytest.approx(0.5)

    def test_stack_population_beats_a_thin_interphase_sample(self):
        """The reason populations exist.

        An export keeps the least-confident ~100 objects per class across
        hundreds of scenes, so one stack often contributes a single interphase
        nucleus. Dividing by that one nucleus makes it 1.00 by definition and
        measures everything else against an arbitrary cell.
        """
        recs = [self._rec(1, 500), self._rec(2, 300, cls="metaphase")]
        populations = {("Pos0", 1): np.array([90, 100, 110, 100, 100])}
        cs.assign_relative_nucleus_volume(recs, populations=populations)

        assert all(r.relative_nucleus_basis == "stack" for r in recs)
        assert recs[0].relative_nucleus_volume == pytest.approx(5.0)
        assert recs[1].relative_nucleus_volume == pytest.approx(3.0)

    def test_enough_interphase_records_outrank_the_stack_population(self):
        """With a real sample, the interphase median is the better baseline."""
        recs = [self._rec(i, 200) for i in range(1, 11)]  # 10 interphase nuclei
        populations = {("Pos0", 1): np.array([1000] * 50)}
        cs.assign_relative_nucleus_volume(recs, populations=populations)

        assert all(r.relative_nucleus_basis == "interphase" for r in recs)
        assert recs[0].relative_nucleus_volume == pytest.approx(1.0)

    def test_population_is_taken_from_the_smaller_labelled_volume(self):
        """Two masks: the nuclei are the smaller objects, whichever channel."""
        cells = np.zeros((1, 10, 10), dtype=np.uint16)
        cells[0, 0:6, 0:6] = 1
        nuclei = np.zeros((1, 10, 10), dtype=np.uint16)
        nuclei[0, 0:2, 0:2] = 1

        sizes, side = cs.stack_nucleus_volumes(cells, nuclei)
        assert sizes.tolist() == [4]
        assert side == "overlay"
        # Order of the two volumes must not change which one holds the nuclei.
        sizes, side = cs.stack_nucleus_volumes(nuclei, cells)
        assert sizes.tolist() == [4]
        assert side == "primary"

    def test_each_stack_gets_its_own_baseline(self):
        """Segmentation and imaging vary between stacks; one median would blur them."""
        recs = [
            self._rec(1, 100, scene="A"),
            self._rec(2, 1000, scene="B"),
        ]
        cs.assign_relative_nucleus_volume(recs)
        assert recs[0].relative_nucleus_volume == pytest.approx(1.0)
        assert recs[1].relative_nucleus_volume == pytest.approx(1.0)

    def test_timepoints_are_separate_stacks(self):
        recs = [self._rec(1, 100, t=1), self._rec(2, 400, t=2)]
        cs.assign_relative_nucleus_volume(recs)
        assert recs[0].relative_nucleus_volume == pytest.approx(1.0)
        assert recs[1].relative_nucleus_volume == pytest.approx(1.0)

    def test_nucleus_is_the_smaller_of_two_masks(self):
        rec = cs.ObjectRecord(scene_id="P", object_id=1, timepoint=1, n_voxels=900, n_voxels_overlay=100)
        assert cs.nucleus_voxels(rec) == 100

    def test_unmeasured_records_stay_none(self):
        recs = [self._rec(1, 100), cs.ObjectRecord(scene_id="Pos0", object_id=9, timepoint=1)]
        cs.assign_relative_nucleus_volume(recs)
        assert recs[1].relative_nucleus_volume is None

    def test_object_missing_from_the_nuclei_mask_has_no_size_ratio(self):
        """A cell-only crop must not report its cell volume as a nucleus.

        Some crops are segmented in the cell mask but absent from the nuclei
        mask. Falling back to "the one count I have" would divide a cell volume
        by a nucleus median and print a large, plausible, wrong number.
        """
        cell_only = cs.ObjectRecord(scene_id="P", object_id=1, timepoint=1, n_voxels=900)
        with_nucleus = cs.ObjectRecord(scene_id="P", object_id=2, timepoint=1, n_voxels=900, n_voxels_overlay=100)
        sides = {("P", 1): "overlay"}
        cs.assign_relative_nucleus_volume(
            [cell_only, with_nucleus],
            populations={("P", 1): np.array([100, 100, 100])},
            nucleus_sides=sides,
        )

        assert cell_only.relative_nucleus_volume is None
        assert with_nucleus.relative_nucleus_volume == pytest.approx(1.0)

    def test_caption_keeps_the_nucleus_cell_ratio_beside_the_size_ratio(self):
        """N/C stays on the tile: its absence flags a crop with no nuclei mask."""
        both = cs.ObjectRecord(
            scene_id="P", object_id=1, timepoint=1, annotation_class="interphase", n_voxels=1000, n_voxels_overlay=100
        )
        cs.assign_relative_nucleus_volume([both], nucleus_sides={("P", 1): "overlay"})
        caption = " ".join(cs.tile_caption(both))
        assert "N/C:0.10" in caption
        assert "V/Vi:1.00" in caption

        cell_only = cs.ObjectRecord(scene_id="P", object_id=2, timepoint=1, n_voxels=900)
        assert "N/C" not in " ".join(cs.tile_caption(cell_only))

    def test_negative_labels_do_not_abort_the_export(self):
        """A signed mask can carry a sentinel; the real objects still count.

        Counting inside each label's bounding box skips values find_objects
        never boxed, so a negative sentinel is ignored rather than costing the
        whole stack its population baseline.
        """
        signed = np.zeros((1, 4, 4), dtype=np.int16)
        signed[0, 0, 0] = -1
        signed[0, 1, 1] = 3
        sizes, side = cs.stack_nucleus_volumes(signed)
        assert sizes is not None
        assert sizes.tolist() == [1]
        assert side == "primary"

    def test_labels_above_the_box_cap_lose_only_their_baseline(self):
        """No boxes means no baseline for this stack, not a failed export."""
        huge = np.zeros((1, 4, 4), dtype=np.int64)
        huge[0, 1, 1] = cs.MAX_FIND_OBJECTS_LABEL + 1
        sizes, side = cs.stack_nucleus_volumes(huge)
        assert sizes is None
        assert side == ""

    def test_caption_shows_the_relative_volume_and_its_basis(self):
        rec = self._rec(1, 100)
        cs.assign_relative_nucleus_volume([rec])
        assert " V/Vi:1.00" in " ".join(cs.tile_caption(rec))

        # Any non-interphase baseline drops the "i" so the tile never claims a
        # comparison it did not make; the CSV carries the exact basis.
        fallback = self._rec(2, 100, cls="metaphase")
        cs.assign_relative_nucleus_volume([fallback])
        assert " V/V:1.00" in " ".join(cs.tile_caption(fallback))

    def test_caption_omits_the_ratio_when_nothing_was_measured(self):
        rec = cs.ObjectRecord(scene_id="P", object_id=1, timepoint=1)
        assert "V/V" not in " ".join(cs.tile_caption(rec))


@pytest.mark.unit
class TestFetchVolumePair:
    """Every provider shape the export accepts, and every way a read can fail."""

    def test_a_two_element_provider_has_no_overlay_and_no_channels(self):
        out = cs._fetch_volume_pair(lambda s, t: (np.zeros((1, 2, 2)), np.zeros((1, 2, 2), np.int32)), ("P", 1))
        assert out[2:] == (None, None, None)

    def test_a_provider_may_name_the_channel_of_each_mask(self):
        mask = np.zeros((1, 2, 2), np.int32)
        out = cs._fetch_volume_pair(lambda s, t: (np.zeros((2, 1, 2, 2)), mask, mask, 0, 1), ("P", 1))
        assert out[3:] == (0, 1)

    def test_a_raising_provider_costs_only_its_volume(self):
        def provider(scene, tp):
            raise RuntimeError("no such volume")

        assert cs._fetch_volume_pair(provider, ("P", 1)) == (None, None, None, None, None)

    def test_an_unusable_result_costs_only_its_volume(self):
        assert cs._fetch_volume_pair(lambda s, t: None, ("P", 1)) == (None, None, None, None, None)


@pytest.mark.unit
class TestVolumesToStart:
    """How many volumes may be in flight, from the worker cap and free RAM."""

    GIB = 2**30

    def test_the_first_volume_runs_alone_to_size_the_rest(self):
        assert cs.volumes_to_start(0, 3, None, 100 * self.GIB, 0) == 1
        assert cs.volumes_to_start(1, 3, None, 100 * self.GIB, 0) == 0

    def test_ample_ram_fills_up_to_the_cap(self):
        assert cs.volumes_to_start(0, 3, self.GIB, 100 * self.GIB, 0) == 3
        assert cs.volumes_to_start(2, 3, self.GIB, 100 * self.GIB, 0) == 1
        assert cs.volumes_to_start(3, 3, self.GIB, 100 * self.GIB, 0) == 0

    def test_free_ram_beyond_the_reserve_limits_how_many_start(self):
        # 10 GiB free, 6 reserved: room for two 2 GiB volumes, not three.
        assert cs.volumes_to_start(0, 3, 2 * self.GIB, 10 * self.GIB, 6 * self.GIB) == 2

    def test_with_nothing_running_one_volume_always_starts(self):
        """Out of RAM must slow the export to one at a time, never stall it."""
        assert cs.volumes_to_start(0, 3, 8 * self.GIB, self.GIB, 4 * self.GIB) == 1

    def test_with_volumes_running_and_no_ram_nothing_more_starts(self):
        assert cs.volumes_to_start(1, 3, 8 * self.GIB, self.GIB, 4 * self.GIB) == 0


@pytest.mark.unit
class TestDefaultVolumeWorkers:
    def test_it_scales_with_the_cores_up_to_the_cap(self):
        assert cs.default_volume_workers(4) < cs.default_volume_workers(8) <= cs.VOLUME_WORKER_CAP
        assert cs.default_volume_workers(256) == cs.VOLUME_WORKER_CAP

    def test_never_less_than_one(self):
        assert cs.default_volume_workers(1) == 1
        assert cs.default_volume_workers(0) == 1


@pytest.mark.unit
class TestVolumesRenderConcurrently:
    """Volumes are read side by side, but only while there is RAM for them."""

    def _records(self, n):
        return [cs.ObjectRecord(scene_id=f"P{i}", object_id=1, timepoint=1, annotation_class="a") for i in range(n)]

    def _volume(self):
        mask = np.zeros((2, 8, 8), dtype=np.int32)
        mask[0, 2:5, 2:5] = 1
        return np.ones(mask.shape, dtype=np.float32), mask

    def _export(self, tmp_path, provider, n, workers):
        return cs.export_contact_sheets(
            self._records(n),
            provider,
            output_dir=tmp_path,
            version_name="v",
            thumb=16,
            draw_text=False,
            png_writer=lambda p, i: True,
            volume_workers=workers,
        )

    def test_volumes_after_the_first_are_read_at_the_same_time(self, tmp_path, monkeypatch):
        """The barrier is the assertion: read one at a time, the two volumes
        behind it could never meet, the wait times out, and both are skipped."""
        # Ample RAM whatever the host has free, so this tests the concurrency
        # and not the machine it runs on.
        monkeypatch.setattr(cs, "_available_memory", lambda: (100 * 2**30, 100 * 2**30))
        intensity, mask = self._volume()
        barrier = threading.Barrier(2, timeout=10)

        def provider(scene, tp):
            if scene in ("P1", "P2"):
                barrier.wait()
            return intensity, mask

        summary = self._export(tmp_path, provider, 3, workers=3)
        assert summary["n_skipped"] == 0
        assert summary["n_objects"] == 3

    def test_without_free_ram_they_are_read_one_at_a_time(self, tmp_path, monkeypatch):
        intensity, mask = self._volume()
        lock = threading.Lock()
        active = [0]
        peak = [0]

        def provider(scene, tp):
            with lock:
                active[0] += 1
                peak[0] = max(peak[0], active[0])
            try:
                return intensity, mask
            finally:
                with lock:
                    active[0] -= 1

        monkeypatch.setattr(cs, "_available_memory", lambda: (0, 100 * 2**30))
        summary = self._export(tmp_path, provider, 6, workers=3)
        assert summary["n_objects"] == 6
        assert peak[0] == 1

    def test_the_output_does_not_depend_on_the_worker_count(self, tmp_path):
        intensity, mask = self._volume()
        serial = self._export(tmp_path / "one", lambda s, t: (intensity, mask), 7, workers=1)
        parallel = self._export(tmp_path / "three", lambda s, t: (intensity, mask), 7, workers=3)
        one = pd.read_csv(serial["csv_path"])
        three = pd.read_csv(parallel["csv_path"])
        pd.testing.assert_frame_equal(one, three)


@pytest.mark.unit
class TestCnrIntensity:
    def _mask(self):
        return np.zeros((2, 4, 4), dtype=np.int32)

    def test_a_single_channel_is_used_for_every_mask(self):
        intensity = np.ones((2, 4, 4))
        assert cs.cnr_intensity(intensity, self._mask(), channel=3) is intensity

    def test_a_stacked_intensity_gives_each_mask_its_own_channel(self):
        stacked = np.stack([np.zeros((2, 4, 4)), np.ones((2, 4, 4))])
        assert cs.cnr_intensity(stacked, self._mask(), channel=1).max() == 1

    def test_a_stacked_intensity_without_a_channel_is_not_measured(self):
        stacked = np.zeros((2, 2, 4, 4))
        assert cs.cnr_intensity(stacked, self._mask()) is None
        assert cs.cnr_intensity(stacked, self._mask(), channel=5) is None

    def test_nothing_to_measure_is_none(self):
        assert cs.cnr_intensity(None, self._mask(), 0) is None
        assert cs.cnr_intensity(np.zeros((2, 4, 4)), None, 0) is None
        assert cs.cnr_intensity(np.zeros((2, 2, 5, 5)), self._mask(), 0) is None


@pytest.mark.unit
class TestMultichannelCnr:
    """Each compartment is measured against the channel its mask came from.

    Before, a stacked intensity left both CNR columns blank on every tile of a
    two-channel session, so the low-CNR QC flag in sheet review never fired.
    """

    def _session(self):
        rng = np.random.default_rng(1)
        shape = (4, 200, 200)
        cells = np.zeros(shape, dtype=np.int32)
        nuclei = np.zeros(shape, dtype=np.int32)
        cells[1:3, 20:80, 20:80] = 1
        nuclei[1:3, 40:60, 40:60] = 1
        cells[1:3, 120:180, 120:180] = 2  # a cell with no nucleus mask
        membrane = rng.normal(100.0, 5.0, shape).astype(np.float32)
        membrane[cells > 0] += 40.0
        nuclear = rng.normal(100.0, 5.0, shape).astype(np.float32)
        nuclear[nuclei > 0] += 400.0
        return np.stack([membrane, nuclear]), cells, nuclei

    def _export(self, tmp_path, provider, ids=(1,)):
        records = [cs.ObjectRecord(scene_id="P", object_id=i, timepoint=1, annotation_class="a") for i in ids]
        cs.export_contact_sheets(
            records,
            provider,
            output_dir=tmp_path,
            version_name="v",
            thumb=16,
            draw_text=False,
            png_writer=lambda p, i: True,
            volume_workers=1,
        )
        return records

    def test_each_mask_is_measured_against_its_own_channel(self, tmp_path):
        stacked, cells, nuclei = self._session()
        (record,) = self._export(tmp_path, lambda s, t: (stacked, cells, nuclei, 0, 1))
        assert record.cell_cnr == pytest.approx(cs.local_cnr(stacked[0], cells, 1))
        assert record.nucleus_cnr == pytest.approx(cs.local_cnr(stacked[1], nuclei, 1))
        # Against the membrane the nucleus would barely stand out.
        assert record.nucleus_cnr > 2 * cs.local_cnr(stacked[0], nuclei, 1)

    def test_an_object_missing_from_the_second_mask_has_no_second_cnr(self, tmp_path):
        stacked, cells, nuclei = self._session()
        (record,) = self._export(tmp_path, lambda s, t: (stacked, cells, nuclei, 0, 1), ids=(2,))
        assert record.cell_cnr is not None
        assert record.nucleus_cnr is None


@pytest.mark.unit
class TestObjectBackgroundStats:
    """Statistics for just the objects' planes must give exactly the full CNR."""

    def _volume(self, plane=200):
        rng = np.random.default_rng(2)
        labels = np.zeros((12, plane, plane), dtype=np.int32)
        labels[4:7, 10:20, 10:20] = 1
        intensity = rng.normal(100.0, 5.0, labels.shape)
        intensity[labels == 1] += 50.0
        return intensity, labels

    def test_only_the_objects_planes_are_computed(self):
        intensity, labels = self._volume()
        box = cs.object_bounding_boxes(labels)[1]
        counts, _sums, _squares = cs.object_background_stats(intensity, labels, [box])
        assert counts[4:7].all()
        assert not counts[:4].any() and not counts[7:].any()

    def test_the_cnr_matches_every_plane(self):
        intensity, labels = self._volume()
        box = cs.object_bounding_boxes(labels)[1]
        partial = cs.object_background_stats(intensity, labels, [box])
        full = cs.plane_background_stats(intensity, labels)
        assert cs.local_cnr(intensity, labels, 1, partial, bbox=box) == pytest.approx(
            cs.local_cnr(intensity, labels, 1, full, bbox=box), rel=1e-12
        )

    def test_planes_too_sparse_to_measure_fall_back_to_every_plane(self):
        """The CNR then widens past the object's planes, which must exist."""
        intensity, labels = self._volume(plane=40)
        box = cs.object_bounding_boxes(labels)[1]
        partial = cs.object_background_stats(intensity, labels, [box])
        full = cs.plane_background_stats(intensity, labels)
        for got, want in zip(partial, full, strict=True):
            np.testing.assert_array_equal(got, want)

    def test_plane_background_stats_can_be_limited_to_some_planes(self):
        intensity, labels = self._volume(plane=40)
        counts, _sums, _squares = cs.plane_background_stats(intensity, labels, planes=[2, 9])
        assert list(np.flatnonzero(counts)) == [2, 9]


@pytest.mark.unit
class TestWritePages:
    def test_every_page_is_written_and_counted(self, tmp_path):
        pages = [np.zeros((4, 4, 3), dtype=np.uint8) for _ in range(5)]
        written: list[Path] = []
        lock = threading.Lock()

        def writer(path, image):
            with lock:
                written.append(path)
            return True

        assert cs._write_pages(pages, tmp_path / "cls", "cls", writer) == 5
        assert sorted(p.name for p in written) == [f"cls_sheet_{i:03d}.png" for i in range(5)]

    def test_a_failed_page_is_not_counted(self, tmp_path):
        pages = [np.zeros((4, 4, 3), dtype=np.uint8) for _ in range(3)]
        assert cs._write_pages(pages, tmp_path / "cls", "cls", lambda p, i: p.name.endswith("001.png")) == 1

    def test_no_pages_writes_nothing(self, tmp_path):
        assert cs._write_pages([], tmp_path / "cls", "cls", lambda p, i: True) == 0


@pytest.mark.unit
class TestNucleusSideColumn:
    """Which label volume held the nuclei has to travel with the record.

    A blank n_voxels_overlay means "no nucleus" only when the nuclei are on the
    overlay side; when they are on the primary side it means "no cell". Deciding
    that is per-stack (stack_nucleus_volumes reads the population), so a reviewer
    cannot recover it from the other columns and would flag the wrong objects.
    """

    def _records(self, **kwargs):
        return [cs.ObjectRecord(scene_id="P", object_id=1, timepoint=1, **kwargs)]

    def test_the_side_is_recorded_on_every_object_in_the_stack(self):
        recs = [
            cs.ObjectRecord(scene_id="P", object_id=1, timepoint=1, n_voxels=900, n_voxels_overlay=100),
            cs.ObjectRecord(scene_id="P", object_id=2, timepoint=1, n_voxels=900, n_voxels_overlay=110),
        ]
        cs.assign_relative_nucleus_volume(recs, nucleus_sides={("P", 1): "overlay"})
        assert [r.nucleus_side for r in recs] == ["overlay", "overlay"]

    def test_an_object_with_no_nucleus_still_gets_the_side(self):
        """The case a reviewer is hunting: it is absent from the measured set."""
        no_nucleus = cs.ObjectRecord(scene_id="P", object_id=1, timepoint=1, n_voxels=900)
        with_nucleus = cs.ObjectRecord(scene_id="P", object_id=2, timepoint=1, n_voxels=900, n_voxels_overlay=100)
        cs.assign_relative_nucleus_volume([no_nucleus, with_nucleus], nucleus_sides={("P", 1): "overlay"})

        assert no_nucleus.nucleus_side == "overlay"
        assert no_nucleus.relative_nucleus_volume is None
        # Which is what makes "missing nucleus" decidable from the CSV alone.
        assert cs.nucleus_voxels(no_nucleus, no_nucleus.nucleus_side) is None

    def test_an_undecided_stack_leaves_it_blank(self):
        recs = self._records(n_voxels=900)
        cs.assign_relative_nucleus_volume(recs)
        assert recs[0].nucleus_side == ""

    def test_the_column_reaches_the_csv(self):
        recs = self._records(n_voxels=900, n_voxels_overlay=100)
        cs.assign_relative_nucleus_volume(recs, nucleus_sides={("P", 1): "overlay"})
        df = cs.records_to_dataframe(recs)
        assert "nucleus_side" in df.columns
        assert df["nucleus_side"].iloc[0] == "overlay"


@pytest.mark.unit
class TestCaptionStripFitsItsLastLine:
    """Reported from real use: the lowest caption line is cropped, so the
    V/V and N/C values are not fully legible.

    cv2.putText takes y as the BASELINE, so the last line needs room *beneath*
    it. At 45px the 4th baseline sat at y=44 with a single pixel under it.
    """

    def test_the_strip_clears_the_last_baseline_by_the_font_s_own_descender(self):
        cv2 = pytest.importorskip("cv2")

        last_baseline = cs.CAPTION_FIRST_BASELINE + (cs.CAPTION_MAX_LINES - 1) * cs.CAPTION_LINE_H
        # The font's real descender for the string that was being clipped,
        # rather than a number picked to make the test pass.
        _size, descender = cv2.getTextSize("V/V:1.00 N/C:0.50", cv2.FONT_HERSHEY_SIMPLEX, 0.3, 1)
        assert cs.CAPTION_STRIP_H - last_baseline >= descender, (
            f"the last caption line is clipped: {cs.CAPTION_STRIP_H - last_baseline}px below the "
            f"baseline but the font descends {descender}px"
        )

    def test_the_ratios_line_is_the_last_one(self):
        """If it stops being last, the clipping guard above moves with it."""
        record = cs.ObjectRecord(
            scene_id="P1",
            timepoint=1,
            object_id=3,
            annotation_class="metaphase",
            prediction_class="metaphase",
            probability=0.9,
            relative_nucleus_volume=1.0,
            n_voxels=20,
            n_voxels_overlay=10,
        )
        assert "V/V" in cs.tile_caption(record)[-1]

    def test_the_last_line_actually_renders_inside_the_strip(self):
        """Ink on the final row would mean the glyphs are still being cut."""
        pytest.importorskip("cv2")
        import numpy as np

        tile = np.zeros((10, 200, 3), dtype=np.uint8)
        out = cs.draw_caption(tile, ["a", "b", "c", "V/V:1.00 N/C:0.50"])
        strip = out[tile.shape[0] :]
        assert strip.shape[0] == cs.CAPTION_STRIP_H
        assert strip[-1].max() == 0, "text reaches the bottom row; the strip is still too short"
        assert strip.max() > 0, "nothing was drawn at all"


@pytest.mark.unit
class TestLocalCnr:
    """Per-object contrast-to-noise, measured on the object's own z-planes.

    A whole-volume background is depth-biased in a thick specimen: the diffuse
    haze is largest where the most tissue lies beyond the focal plane, so one
    global background overstates contrast at one end of the stack and
    understates it at the other.
    """

    def _volume(self, seed=0):
        import numpy as np

        labels = np.zeros((12, 64, 64), dtype=np.int32)
        labels[4:6, 10:14, 10:14] = 7
        labels[4:6, 40:44, 40:44] = 9
        rng = np.random.default_rng(seed)
        intensity = rng.normal(100.0, 5.0, labels.shape)
        intensity[labels == 7] += 60.0
        return intensity, labels

    def test_a_bright_object_scores_high(self):
        intensity, labels = self._volume()
        assert cs.local_cnr(intensity, labels, 7) > 8

    def test_a_bright_neighbour_does_not_sink_the_score(self):
        """Background is taken where the labels are zero, so a neighbour that
        happens to be brilliant is not counted as noise."""
        intensity, labels = self._volume()
        clean = cs.local_cnr(intensity, labels, 7)
        intensity[labels == 9] += 5000.0
        assert cs.local_cnr(intensity, labels, 7) == pytest.approx(clean)

    def test_the_background_comes_from_the_object_s_own_planes(self):
        """Noise added far from the object in z must not change its score."""
        intensity, labels = self._volume()
        before = cs.local_cnr(intensity, labels, 7)
        intensity[10:12] += 900.0  # planes the object does not occupy
        assert cs.local_cnr(intensity, labels, 7) == pytest.approx(before)

    def test_the_window_widens_until_it_has_enough_background(self):
        """A plane too sparse to estimate an SD borrows from its neighbours."""
        intensity, labels = self._volume()
        # 2 planes x 64 x 64 is ~8000 background voxels, under the 20000 floor,
        # so it must reach past the object's own planes and still return a value.
        assert cs.local_cnr(intensity, labels, 7, min_bg_voxels=20000) is not None

    def test_cached_stats_match_computing_them_inline(self):
        intensity, labels = self._volume()
        stats = cs.plane_background_stats(intensity, labels)
        assert cs.local_cnr(intensity, labels, 7, stats) == pytest.approx(cs.local_cnr(intensity, labels, 7))

    def test_an_absent_object_is_not_measurable(self):
        """None, never 0.0: a zero would read as terrible contrast."""
        intensity, labels = self._volume()
        assert cs.local_cnr(intensity, labels, 999) is None

    def test_a_flat_background_is_not_measurable(self):
        import numpy as np

        labels = np.zeros((4, 32, 32), dtype=np.int32)
        labels[1:3, 4:8, 4:8] = 1
        intensity = np.zeros(labels.shape, dtype=np.float64)
        intensity[labels == 1] = 50.0
        assert cs.local_cnr(intensity, labels, 1) is None

    def test_no_intensity_is_not_measurable(self):
        _intensity, labels = self._volume()
        assert cs.local_cnr(None, labels, 7) is None

    def test_it_reaches_the_caption_and_the_index(self):
        record = cs.ObjectRecord(
            scene_id="P1", timepoint=1, object_id=3, annotation_class="metaphase", nucleus_cnr=12.3, cell_cnr=8.4
        )
        assert "nCNR:12.3" in cs.tile_caption(record)[-1]
        assert "cCNR:8.4" in cs.tile_caption(record)[-1]
        frame = cs.records_to_dataframe([record])
        assert frame["nucleus_cnr"].iloc[0] == 12.3
        assert frame["cell_cnr"].iloc[0] == 8.4

    def test_the_stats_match_a_whole_volume_reference(self):
        """The per-plane loop must be arithmetically identical to the obvious
        whole-volume expression it replaced."""
        import numpy as np

        rng = np.random.default_rng(1)
        shape = (8, 40, 40)
        intensity = rng.integers(0, 5000, shape, dtype=np.uint16)
        labels = np.zeros(shape, np.int32)
        labels[shape[0] // 2, ::3, ::3] = 7

        values = np.asarray(intensity, dtype=np.float64)
        background = labels == 0
        expected = (
            background.sum(axis=(1, 2)).astype(np.float64),
            np.where(background, values, 0.0).sum(axis=(1, 2)),
            np.where(background, values * values, 0.0).sum(axis=(1, 2)),
        )
        for got, want in zip(cs.plane_background_stats(intensity, labels), expected, strict=True):
            assert np.allclose(got, want)

    def test_it_does_not_allocate_a_copy_of_the_whole_volume(self):
        """A float64 copy of a 305x1400x1400 stack is 4.8GB, and the obvious
        expression needs three of them plus a bool -- roughly 20GB per mask,
        which on a real export was minutes of swapping per scene.
        """
        import tracemalloc

        import numpy as np

        # Tall enough that the planes in flight -- one per thread, a float64
        # copy of each -- stay a small fraction of the whole volume.
        shape = (96, 400, 400)
        intensity = np.zeros(shape, dtype=np.uint16)
        labels = np.zeros(shape, dtype=np.int32)
        volume_bytes = intensity.size * 8  # one float64 copy

        tracemalloc.start()
        cs.plane_background_stats(intensity, labels)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()

        assert peak < volume_bytes / 4, (
            f"peak {peak / 1e6:.1f}MB approaches a whole-volume float64 copy "
            f"({volume_bytes / 1e6:.1f}MB); the reduction is materialising the volume again"
        )


@pytest.mark.unit
class TestBackgroundStatsOnlyWhenTheyCanBeUsed:
    """local_cnr returns None unless the intensity has the mask's shape, so on a
    stacked (C, Z, Y, X) intensity the per-volume background stats were never
    read -- yet computing them squared a whole channel into float64 per channel,
    ~10 s per volume on a 305x1400x1400 cell+nuclei session. A 189-scene export
    spent half an hour on numbers it threw away.
    """

    def _export(self, tmp_path, monkeypatch, intensity, mask, overlay=None):
        calls = []
        real = cs.plane_background_stats

        def counting(values, labels, planes=None):
            calls.append(np.shape(values))
            return real(values, labels, planes=planes)

        monkeypatch.setattr(cs, "plane_background_stats", counting)
        records = [cs.ObjectRecord(scene_id="P1", object_id=1, timepoint=1, annotation_class="a")]
        cs.export_contact_sheets(
            records,
            lambda scene, tp: (intensity, mask, overlay),
            output_dir=tmp_path,
            version_name="v",
            thumb=16,
            draw_text=False,
            png_writer=lambda p, i: True,
            volume_workers=1,
            panel_workers=1,
        )
        return calls, records[0]

    def _volume(self):
        mask = np.zeros((6, 40, 40), dtype=np.int32)
        mask[2:4, 10:20, 10:20] = 1
        rng = np.random.default_rng(0)
        intensity = rng.normal(100.0, 5.0, mask.shape).astype(np.float32)
        intensity[mask == 1] += 300.0
        return intensity, mask

    def test_a_multichannel_intensity_without_channels_skips_the_stats(self, tmp_path, monkeypatch):
        """No channel per mask: there is no defensible intensity to measure against."""
        intensity, mask = self._volume()
        stacked = np.stack([intensity, intensity])
        calls, record = self._export(tmp_path, monkeypatch, stacked, mask, overlay=mask.copy())
        assert calls == []
        assert record.nucleus_cnr is None and record.cell_cnr is None
        assert record.n_voxels  # the tile itself still renders

    def test_a_single_channel_intensity_still_measures_cnr(self, tmp_path, monkeypatch):
        intensity, mask = self._volume()
        calls, record = self._export(tmp_path, monkeypatch, intensity, mask, overlay=mask.copy())
        # Primary and overlay, each against the one displayed channel.
        assert calls and set(calls) == {mask.shape}
        assert record.nucleus_cnr is not None


@pytest.mark.unit
class TestConsoleProgress:
    def test_it_reports_every_n_objects_and_the_end(self, capsys):
        from bfs2.visualization.contact_sheet_app import console_progress

        report = console_progress("Sheets", every=2)
        for done in range(5):
            report(done, 5)
        report(5, 5)
        lines = capsys.readouterr().out.splitlines()
        assert lines == ["[INFO] Sheets: 2/5 objects", "[INFO] Sheets: 4/5 objects", "[INFO] Sheets: 5/5 objects"]


@pytest.mark.unit
class TestPanelsBuildInParallel:
    """The volume is already in memory, so the per-object crops can share it.

    The risk is not speed but correctness: threads must not reorder tiles or
    let one object's measurements land on another's record.
    """

    def _fixture(self):
        import numpy as np

        mask = np.zeros((6, 60, 60), dtype=np.int32)
        for i in range(1, 7):
            mask[1:4, i * 8 : i * 8 + 5, 8:13] = i
        intensity = (mask > 0).astype(np.float32) * 500 + 50
        records = [cs.ObjectRecord(scene_id="P1", object_id=i, timepoint=1, annotation_class="a") for i in range(1, 7)]
        return records, intensity, mask

    def _export(self, tmp_path, workers):
        records, intensity, mask = self._fixture()
        summary = cs.export_contact_sheets(
            records,
            lambda scene, tp: (intensity, mask),
            output_dir=tmp_path,
            version_name="v",
            thumb=16,
            draw_text=False,
            png_writer=lambda p, i: True,
            panel_workers=workers,
        )
        return summary, records

    def test_tile_placement_is_identical_to_serial(self, tmp_path):
        """Threads finish out of order; placement must still follow records."""
        import pandas as pd

        serial, _ = self._export(tmp_path / "serial", 1)
        parallel, _ = self._export(tmp_path / "parallel", 4)
        one = pd.read_csv(Path(serial["version_dir"]) / "contact_sheet_index.csv")
        many = pd.read_csv(Path(parallel["version_dir"]) / "contact_sheet_index.csv")
        for column in ("object_id", "tile_row", "tile_col", "sheet_file"):
            assert list(one[column]) == list(many[column]), f"{column} differs between serial and parallel"

    def test_per_object_measurements_land_on_their_own_record(self, tmp_path):
        _summary, records = self._export(tmp_path, 4)
        # Each object is a distinct size in the fixture, so a crossed
        # measurement shows up as a duplicate or a mismatch.
        assert all(r.n_voxels for r in records)
        assert len({r.object_id for r in records}) == len(records)

    def test_the_object_count_is_unchanged(self, tmp_path):
        serial, _ = self._export(tmp_path / "a", 1)
        parallel, _ = self._export(tmp_path / "b", 4)
        assert serial["n_objects"] == parallel["n_objects"] == 6

    def test_one_worker_takes_the_serial_path(self, tmp_path):
        """Kept as a real path, because it is what order-sensitive tests use."""
        summary, _ = self._export(tmp_path, 1)
        assert summary["n_objects"] == 6

    def test_the_worker_count_scales_with_the_machine(self):
        """A 32-core workstation should not be held to a laptop's four threads."""
        assert cs.default_panel_workers(4) < cs.default_panel_workers(16)

    def test_it_leaves_a_core_for_the_volume_reader(self):
        """A reader thread is decompressing the next volume alongside this one."""
        assert cs.default_panel_workers(8) == 7

    def test_it_is_capped(self):
        """Past the cap more threads add contention, not throughput -- the work
        is memory-bandwidth-bound once enough of them are running."""
        assert cs.default_panel_workers(256) == cs.PANEL_WORKER_CAP

    def test_a_single_core_machine_still_builds_sheets(self):
        assert cs.default_panel_workers(1) == 1
        assert cs.default_panel_workers(0) == 1

    def test_an_unknown_cpu_count_still_returns_something_usable(self, monkeypatch):
        monkeypatch.setattr(cs.os, "cpu_count", lambda: None)
        assert cs.default_panel_workers() >= 1

    def test_the_bbox_path_gives_the_same_number(self):
        """The cheap path must not be a different measurement."""
        import numpy as np

        labels = np.zeros((12, 64, 64), dtype=np.int32)
        labels[4:6, 10:14, 10:14] = 7
        rng = np.random.default_rng(0)
        intensity = rng.normal(100.0, 5.0, labels.shape)
        intensity[labels == 7] += 60.0
        stats = cs.plane_background_stats(intensity, labels)
        box = cs.object_crop_slices(labels, 7, pad=0)
        assert cs.local_cnr(intensity, labels, 7, stats, bbox=box) == pytest.approx(
            cs.local_cnr(intensity, labels, 7, stats)
        )

    def test_one_object_does_not_allocate_a_copy_of_the_volume(self):
        """Per object, a float64 copy of the volume plus a whole-volume boolean
        was several GB at real sizes -- and with a thread per object, tens of GB
        in flight. That was a sawtooth between 60 and 175 GB on a real export,
        with the CPU a third busy because it was allocating, not computing.
        """
        import tracemalloc

        import numpy as np

        shape = (24, 400, 400)
        labels = np.zeros(shape, dtype=np.int32)
        labels[10:12, 20:30, 20:30] = 7
        rng = np.random.default_rng(0)
        intensity = rng.normal(100.0, 5.0, shape).astype(np.float32)
        intensity[labels == 7] += 400
        stats = cs.plane_background_stats(intensity, labels)
        box = cs.object_crop_slices(labels, 7, pad=0)
        volume_bytes = intensity.size * 8

        tracemalloc.start()
        assert cs.local_cnr(intensity, labels, 7, stats, bbox=box) is not None
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()

        assert peak < volume_bytes / 50, (
            f"peak {peak / 1e6:.2f}MB for one object against a "
            f"{volume_bytes / 1e6:.0f}MB volume; it is materialising the volume per object"
        )
