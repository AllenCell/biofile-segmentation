"""Unit tests for the per-object contact-sheet export (bfs2.visualization.contact_sheet).

These cover the pure-numpy rendering/montage helpers, the pandas selection/CSV
helpers, and the orchestrator (driven by a fake volume provider + fake PNG
writer so no cv2/imageio/napari is required).
"""

from __future__ import annotations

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

    def test_max_count_takes_lowest_first(self):
        out = cs.filter_prediction_rows(self._df(), prob_min=0.0, prob_max=1.0, max_count=1)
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
