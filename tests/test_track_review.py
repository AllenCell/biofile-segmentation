"""Tracking-case review: manifest, CSV, lazy volumes, validation, Fire route and the real napari dock."""

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import pytest
import tifffile

from bfs2.utils.xp import get_array_module
from bfs2.visualization import track_review_page
from bfs2.visualization.track_review_cases import ReviewCasesRequest, make_review_cases
from bfs2.visualization.track_review_data import (
    EDITABLE,
    AnnotationTable,
    TiffSeries,
    case_tracker,
    display_label,
    first_int,
    image_shape,
    lineage,
    load_manifest,
    load_review,
    series,
    timepoint,
    tracked_series,
    working_csv,
)
from bfs2.visualization.track_review_launch import TrackReviewRequest, build_case_sheet, validate_review
from bfs2.visualization.track_review_page import write_review_page

xp = get_array_module("numpy")
SHAPE = (3, 5, 5)
TIMES = (100, 101, 102)


def _write_series(folder: Path, name: str, volumes: dict[int, object]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for t, volume in volumes.items():
        tifffile.imwrite(folder / name.format(t=t), xp.asarray(volume, dtype=xp.uint16), photometric="minisblack")


def _masks(label_at: dict[int, int]) -> dict[int, object]:
    out = {}
    for t in TIMES:
        volume = xp.zeros(SHAPE, dtype=xp.uint16)
        volume[1, 2, 2] = label_at.get(t, 0)
        out[t] = volume
    return out


def _track_json(path: Path, tracks: dict[int, list[tuple[int, list[int]]]]) -> None:
    payload = {
        "tracks": {
            str(tid): [
                {"timepoint": t, "centroid": [1.0, 2.0, 2.0], "children_ids": children} for t, children in points
            ]
            for tid, points in tracks.items()
        }
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


@pytest.fixture
def package(tmp_path):
    """Three frames, BFS and HOCT trackers, segmentation, and a two-row case sheet."""
    root = tmp_path / "review"
    _write_series(root / "images", "img_C1_T{t:04d}.tif", {t: xp.full(SHAPE, t, dtype=xp.uint16) for t in TIMES})
    _write_series(root / "bfs/S0", "img_C1_T{t:04d}_tracked.tif", _masks({100: 3, 101: 4, 102: 4}))
    _write_series(root / "hoct/S0", "img_C1_T{t:04d}_tracked.tif", _masks({100: 30, 101: 40, 102: 40}))
    _write_series(root / "seg", "img_C1_T{t:04d}_cp_masks.tif", _masks({100: 13, 101: 14, 102: 14}))
    _track_json(root / "bfs/S0/tracking_data.json", {9: [(100, [10]), (101, [])], 10: [(102, [])]})
    _track_json(root / "hoct/S0/tracking_data.json", {9: [(100, []), (101, [])]})
    pd.DataFrame(
        [
            {
                "tracker": "BFS",
                "timepoint": 100,
                "z": 1,
                "y": 2,
                "x": 2,
                "track_ids": "9",
                "mask_label": 3,
                "question": "division?",
            },
            {
                "tracker": "HOCT",
                "timepoint": 101,
                "z": 1,
                "y": 2,
                "x": 2,
                "track_ids": "9",
                "mask_label": 40,
                "compare_with": "mask000.tif",
            },
        ]
    ).to_csv(root / "cases.csv", index=False)
    manifest = {
        "cases": "cases.csv",
        "voxel_z_um": 0.5,
        "voxel_xy_um": 0.25,
        "image": {"path": "images", "pattern": "*_C1_T*.tif", "name": "H2B"},
        "trackers": {
            "BFS": {"masks": "bfs/S0"},
            "HOCT": {"masks": "hoct/S0", "tracking_json": "hoct/S0/tracking_data.json"},
        },
        "segmentation": {"path": "seg"},
        "ctc_origin": 100,
    }
    (root / "review.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


def _edit_manifest(package: Path, **changes) -> Path:
    path = package / "review.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data.update(changes)
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


@pytest.mark.unit
def test_load_manifest_resolves_paths_and_defaults_tracking_json(package):
    m = load_manifest(package / "review.json")
    assert m.cases == package / "cases.csv" and m.image == package / "images"
    assert m.trackers["BFS"].tracking_json == package / "bfs/S0/tracking_data.json"
    assert m.scale == (1.0, 0.5, 0.25, 0.25) and m.ctc_origin == 100
    assert m.classes[0] == "" and "real_division" in m.classes


@pytest.mark.unit
def test_load_manifest_custom_classes_keep_a_blank_choice(package):
    m = load_manifest(_edit_manifest(package, classes=["mitosis", "", "debris"]))
    assert m.classes == ("", "mitosis", "debris")


@pytest.mark.unit
@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"trackers": {}}, "no trackers"),
        ({"trackers": {"BFS": {"tracking_json": "t.json"}}}, "no 'masks'"),
        ({"voxel_z_um": 0}, "positive"),
        ({"cases": None}, None),
    ],
)
def test_load_manifest_rejects_bad_manifests(package, changes, message):
    path = package / "review.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    for key, value in changes.items():
        if value is None:
            del data[key]
        else:
            data[key] = value
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match=message or "lacks"):
        load_manifest(path)


@pytest.mark.unit
def test_timepoint_reads_t_index_ctc_origin_and_windows_paths():
    assert timepoint("a/img_C1_T0123_tracked.tif") == 123
    assert timepoint("mask007.tif", ctc_origin=100) == 107
    assert timepoint(r"D:\runs\RES\mask001.tif", ctc_origin=100) == 101
    with pytest.raises(ValueError, match="no _T"):
        timepoint("frame.tif")


@pytest.mark.unit
def test_series_skips_roi_viz_and_rejects_two_positions(tmp_path):
    _write_series(tmp_path / "p", "a_T{t:04d}.tif", {1: xp.zeros(SHAPE)})
    _write_series(tmp_path / "p/roi_viz", "a_T{t:04d}.tif", {1: xp.zeros(SHAPE)})
    assert list(series(tmp_path / "p", "*_T*.tif")) == [1]
    _write_series(tmp_path / "p/S1", "b_T{t:04d}.tif", {1: xp.zeros(SHAPE)})
    with pytest.raises(ValueError, match="one position folder"):
        series(tmp_path / "p", "*_T*.tif")
    with pytest.raises(FileNotFoundError):
        series(tmp_path / "p", "*.nothing")


@pytest.mark.unit
def test_tracked_series_falls_back_to_ctc_res_masks(tmp_path):
    _write_series(tmp_path / "run/RES", "mask{t:03d}.tif", {0: xp.zeros(SHAPE), 1: xp.zeros(SHAPE)})
    assert sorted(tracked_series(tmp_path / "run", ctc_origin=100)) == [100, 101]


@pytest.mark.unit
def test_annotation_table_converts_microns_per_axis(tmp_path):
    path = tmp_path / "c.csv"
    pd.DataFrame([{"timepoint": 5, "z_um": 1.0, "y_um": 1.0, "x_um": 0.5}]).to_csv(path, index=False)
    table = AnnotationTable(path, voxel_z_um=0.5, voxel_xy_um=0.25)
    t, coords = table.position(0)
    assert t == 5 and coords.tolist() == [2.0, 4.0, 2.0]
    assert set(table.frame.columns) >= {"verdict", "notes", "annotation_class"}


@pytest.mark.unit
def test_annotation_table_rejects_missing_columns_empty_sheets_and_bad_values(tmp_path):
    path = tmp_path / "c.csv"
    pd.DataFrame([{"timepoint": 5, "z": 1, "y": 1}]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="lacks columns"):
        AnnotationTable(path, 1, 1)
    path.write_text("timepoint,z,y,x\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no case rows"):
        AnnotationTable(path, 1, 1)
    path.write_text("timepoint,z,y,x\n5.5,1,1,1\n,1,1,1\n,,,\n", encoding="utf-8")
    table = AnnotationTable(path, 1, 1)
    with pytest.raises(ValueError, match="invalid timepoint"):
        table.position(0)
    with pytest.raises(ValueError, match=r"case 2 \(line 3\) has a non-numeric"):
        table.position(1)
    with pytest.raises(ValueError, match="empty row; delete it"):
        table.position(2)


@pytest.mark.unit
def test_annotation_table_save_backs_up_once_and_autosaves_when_locked(tmp_path, monkeypatch):
    path = tmp_path / "c.csv"
    pd.DataFrame([{"timepoint": 5, "z": 1, "y": 1, "x": 1}]).to_csv(path, index=False)
    original = path.read_bytes()
    table = AnnotationTable(path, 1, 1)
    table.frame.at[0, "verdict"] = "good"
    assert table.save() == path
    backup = tmp_path / "c.csv.before-review.bak"
    assert backup.read_bytes() == original
    assert pd.read_csv(path, keep_default_na=False).loc[0, "verdict"] == "good"
    real_replace = Path.replace

    def locked(self, target):
        if Path(target) == path:
            raise PermissionError("open in Excel")
        return real_replace(self, target)

    monkeypatch.setattr(Path, "replace", locked)
    table.frame.at[0, "verdict"] = "bad"
    saved = table.save()
    assert saved == tmp_path / "c_autosave.csv" and table.path == saved
    assert pd.read_csv(saved, keep_default_na=False).loc[0, "verdict"] == "bad"
    assert backup.read_bytes() == original and not list(tmp_path.glob("*.tmp"))


@pytest.mark.unit
def test_annotation_table_save_keeps_one_autosave_file_when_that_is_locked_too(tmp_path, monkeypatch):
    """A locked autosave file must not send the save to a file that a restart does not reopen."""
    path, autosave = tmp_path / "c.csv", tmp_path / "c_autosave.csv"
    pd.DataFrame([{"timepoint": 5, "z": 1, "y": 1, "x": 1}]).to_csv(path, index=False)
    table = AnnotationTable(path, 1, 1)
    locked = {path}
    real_replace = Path.replace

    def replace(self, target):
        if Path(target) in locked:
            raise PermissionError("open in Excel")
        return real_replace(self, target)

    monkeypatch.setattr(Path, "replace", replace)
    table.frame.at[0, "verdict"] = "good"
    assert table.save() == autosave
    locked.add(autosave)
    table.frame.at[0, "verdict"] = "bad"
    with pytest.raises(PermissionError, match="c_autosave.csv is locked"):
        table.save()
    assert table.path == autosave
    assert sorted(f.name for f in tmp_path.iterdir()) == ["c.csv", "c.csv.before-review.bak", "c_autosave.csv"]
    locked.discard(autosave)
    assert table.save() == autosave  # the next save retries the same file
    reopened = working_csv(path, None)
    assert reopened == autosave and pd.read_csv(reopened, keep_default_na=False).loc[0, "verdict"] == "bad"
    locked.add(autosave)
    restarted = AnnotationTable(reopened, 1, 1)  # a later session starts on the autosave file
    restarted.frame.at[0, "verdict"] = "unsure"
    with pytest.raises(PermissionError, match="c_autosave.csv is locked"):
        restarted.save()
    assert not (tmp_path / "c_autosave_autosave.csv").exists() and not list(tmp_path.glob("*.tmp"))


@pytest.mark.unit
def test_working_csv_seeds_once_and_prefers_autosave(tmp_path):
    cases = tmp_path / "cases.csv"
    cases.write_text("timepoint,z,y,x\n1,0,0,0\n", encoding="utf-8")
    mine = tmp_path / "out/mine.csv"
    assert working_csv(cases, mine) == mine and mine.read_text(encoding="utf-8") == cases.read_text(encoding="utf-8")
    mine.write_text("timepoint,z,y,x,verdict\n1,0,0,0,good\n", encoding="utf-8")
    cases.unlink()  # reopening an existing sheet does not need the template
    assert working_csv(cases, mine) == mine and "good" in mine.read_text(encoding="utf-8")
    (tmp_path / "out/mine_autosave.csv").write_text("x", encoding="utf-8")
    assert working_csv(cases, mine) == tmp_path / "out/mine_autosave.csv"
    with pytest.raises(FileNotFoundError, match="No case sheet"):
        working_csv(cases, None)


@pytest.mark.unit
def test_first_int_and_display_label_choose_the_case_mask():
    assert first_int("x, 7 8") == 7 and first_int("nan") is None and first_int("") is None
    row = {"timepoint": "100", "mask_label": "3", "track_ids": "9 10"}
    records = {(101, 10): {"mask_label": 44}, (102, 9): {}}
    assert display_label(row, records) == 3
    assert display_label(row, records, 101) == 44
    assert display_label(row, records, 102) == 9  # BFS masks: the label is the track ID
    assert display_label({"timepoint": "100", "track_ids": "12"}, {}, 105) == 12


@pytest.mark.unit
def test_case_tracker_defaults_only_for_single_tracker_sheets():
    assert case_tracker({"tracker": ""}, {"BFS": 1}) == "BFS"
    assert case_tracker({"tracker": "HOCT"}, {"BFS": 1, "HOCT": 2}) == "HOCT"
    with pytest.raises(ValueError, match="'tracker' column"):
        case_tracker({}, {"BFS": 1, "HOCT": 2})


@pytest.mark.unit
def test_lineage_builds_tracks_rows_parent_graph_and_records(package):
    rows, graph, records = lineage(package / "bfs/S0/tracking_data.json", origin=100)
    assert rows.shape == (3, 5) and sorted(rows[:, 1].tolist()) == [0.0, 1.0, 2.0]
    assert graph == {10: [9]} and records[102, 10]["timepoint"] == 102
    (package / "empty.json").write_text('{"tracks": {}}', encoding="utf-8")
    with pytest.raises(ValueError, match="no track points"):
        lineage(package / "empty.json", 0)


@pytest.mark.unit
def test_tiff_series_decodes_only_the_requested_z_pages(package, monkeypatch):
    files = sorted((package / "images").glob("*.tif"))
    stack = TiffSeries(files)
    assert stack.shape == (3, *SHAPE) and stack.ndim == 4
    decoded = []
    real = tifffile.TiffPage.asarray

    def counting(self, *args, **kwargs):
        decoded.append(self.index)
        return real(self, *args, **kwargs)

    monkeypatch.setattr(tifffile.TiffPage, "asarray", counting)
    block = stack[1:2, 2:3, :, 1:3]
    assert block.shape == (1, 1, 5, 2) and (block == 101).all() and decoded == [2]
    assert stack.lazy()[2, 0].compute().max() == 102
    with pytest.raises(ValueError, match="four slice"):
        stack[0]


@pytest.mark.unit
def test_image_shape_reads_the_first_page_and_walks_the_pages_only_without_a_declared_shape(tmp_path, monkeypatch):
    """Every frame's header is read, so a BFS stack must not cost a walk over all of its planes."""
    volume = xp.zeros(SHAPE, dtype=xp.uint16)
    tifffile.imwrite(tmp_path / "bfs.tif", volume, photometric="minisblack")
    tifffile.imwrite(tmp_path / "imagej.tif", volume, imagej=True)
    tifffile.imwrite(tmp_path / "bare.tif", volume, photometric="minisblack", metadata=None)
    tifffile.imwrite(
        tmp_path / "wrong.tif", volume, photometric="minisblack", metadata=None, description='{"shape": [9, 5, 6]}'
    )
    for name in ("imagej.tif", "bare.tif", "wrong.tif"):  # no usable declared shape: tifffile's own series decides
        assert image_shape(tmp_path / name) == (SHAPE, xp.dtype("uint16")), name
    monkeypatch.setattr(tifffile.TiffFile, "series", property(lambda self: pytest.fail("walked every page")))
    assert image_shape(tmp_path / "bfs.tif") == (SHAPE, xp.dtype("uint16"))


@pytest.mark.unit
def test_tiff_series_promotes_the_dtype_over_every_frame(tmp_path):
    """Tracked masks are uint16 until an id passes 65535 and uint32 after; file 0 does not speak for the rest."""
    small = xp.zeros(SHAPE, dtype=xp.uint16)
    wide = xp.zeros(SHAPE, dtype=xp.uint32)
    small[1, 2, 2], wide[1, 2, 2] = 7, 70000
    tifffile.imwrite(tmp_path / "m_T0100_tracked.tif", small, photometric="minisblack")
    tifffile.imwrite(tmp_path / "m_T0101_tracked.tif", wide, photometric="minisblack")
    stack = TiffSeries(sorted(tmp_path.glob("*.tif")))
    assert stack.dtype == xp.uint32
    block = stack[0:2, 1:2, 2:3, 2:3]
    assert block.dtype == xp.uint32 and block.ravel().tolist() == [7, 70000]
    assert stack.lazy()[1].max().compute() == 70000
    assert TiffSeries([tmp_path / "m_T0100_tracked.tif"]).dtype == xp.uint16  # a uniform series keeps its dtype
    # int64 with uint64 promotes to float64, which cannot hold every label: refused, not rounded.
    tifffile.imwrite(tmp_path / "m_T0102_tracked.tif", xp.zeros(SHAPE, dtype=xp.int64), photometric="minisblack")
    tifffile.imwrite(tmp_path / "m_T0103_tracked.tif", xp.zeros(SHAPE, dtype=xp.uint64), photometric="minisblack")
    with pytest.raises(ValueError, match="no integer type holds"):
        TiffSeries([tmp_path / "m_T0102_tracked.tif", tmp_path / "m_T0103_tracked.tif"])


@pytest.mark.unit
def test_load_review_accepts_a_consistent_package(package):
    data = load_review(load_manifest(package / "review.json"))
    assert data.times == list(TIMES) and data.shape == SHAPE and list(data.masks) == ["BFS", "HOCT"]
    assert data.image.shape == (3, *SHAPE) and len(data.segmentation.files) == 3 and data.compare is None
    assert data.table.path == package / "cases.csv" and data.warnings == []


@pytest.mark.unit
def test_load_review_warns_when_open_mask_names_another_run(package):
    cases = pd.read_csv(package / "cases.csv", dtype=str, keep_default_na=False)
    cases["open_mask"] = [
        r"D:\runs\CORRECT_FULL\S0\img_C1_T0100_tracked.tif",
        str(package / "hoct/S0/img_C1_T0101_tracked.tif"),
    ]
    cases.to_csv(package / "cases.csv", index=False)
    data = load_review(load_manifest(package / "review.json"))
    assert len(data.warnings) == 1 and data.warnings[0].startswith("BFS:") and "CORRECT_FULL/S0" in data.warnings[0]
    assert load_review(load_manifest(package / "review.json")).masks  # a warning, not a refusal


@pytest.mark.unit
def test_load_review_warns_about_another_run_named_beside_the_right_one(package):
    """Rows of the manifest's run do not vouch for a row that names a different run."""
    cases = pd.read_csv(package / "cases.csv", dtype=str, keep_default_na=False)
    cases.loc[2] = cases.loc[0]
    cases["open_mask"] = [
        str(package / "bfs/S0/img_C1_T0100_tracked.tif"),
        str(package / "hoct/S0/img_C1_T0101_tracked.tif"),
        r"D:\runs\OTHER_RUN\S0\img_C1_T0100_tracked.tif",
    ]
    cases.to_csv(package / "cases.csv", index=False)
    warnings = load_review(load_manifest(package / "review.json")).warnings
    assert len(warnings) == 1 and warnings[0].startswith(
        "BFS: the sheet's open_mask paths name OTHER_RUN/S0, not bfs/S0"
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    "odd_file",
    [
        "images/img_C1_T0101.tif",
        "bfs/S0/img_C1_T0101_tracked.tif",
        "hoct/S0/img_C1_T0102_tracked.tif",
        "seg/img_C1_T0101_cp_masks.tif",
    ],
)
def test_load_review_rejects_a_later_frame_of_another_shape(package, odd_file):
    """Every frame's header is checked, not only the first file of each layer."""
    tifffile.imwrite(package / odd_file, xp.zeros((3, 5, 6), dtype=xp.uint16), photometric="minisblack")
    with pytest.raises(ValueError, match=re.escape(Path(odd_file).name) + r" is \(3, 5, 6\)"):
        load_review(load_manifest(package / "review.json"))


@pytest.mark.unit
def test_load_review_rejects_gaps_bounds_trackers_shapes_and_missing_json(package):
    manifest = package / "review.json"
    cases = pd.read_csv(package / "cases.csv", dtype=str, keep_default_na=False)
    cases.loc[1, "x"] = "9"
    cases.to_csv(package / "cases.csv", index=False)
    with pytest.raises(ValueError, match="outside"):
        load_review(load_manifest(manifest))
    cases.loc[1, ["x", "tracker"]] = ["2", "TRACKMATE"]
    cases.to_csv(package / "cases.csv", index=False)
    with pytest.raises(ValueError, match="not in the manifest"):
        load_review(load_manifest(manifest))
    (package / "hoct/S0/tracking_data.json").unlink()
    with pytest.raises(FileNotFoundError, match="No tracking JSON for HOCT"):
        load_review(load_manifest(manifest))
    tifffile.imwrite(
        package / "seg/img_C1_T0100_cp_masks.tif", xp.zeros((3, 5, 6), dtype=xp.uint16), photometric="minisblack"
    )
    with pytest.raises(ValueError, match="segmentation are"):
        load_review(load_manifest(manifest))
    (package / "hoct/S0/img_C1_T0102_tracked.tif").unlink()
    with pytest.raises(ValueError, match="Trackers must share frames"):
        load_review(load_manifest(manifest))
    (package / "bfs/S0/img_C1_T0101_tracked.tif").unlink()
    with pytest.raises(ValueError, match="skip timepoints"):
        load_review(load_manifest(manifest))


@pytest.mark.unit
def test_load_review_reads_an_ome_zarr_image_from_its_first_timepoint(package):
    zarr = pytest.importorskip("zarr")
    store = package / "image.ome.zarr"
    root = zarr.open_group(str(store), mode="w")
    array = root.create_array("0", shape=(4, 1, *SHAPE), dtype="uint16")
    array[:] = xp.arange(99, 103, dtype=xp.uint16).reshape(4, 1, 1, 1, 1)
    manifest = _edit_manifest(package, image={"path": "image.ome.zarr", "first_timepoint": 99})
    data = load_review(load_manifest(manifest))
    assert data.image.shape == (3, *SHAPE) and int(data.image[0].max().compute()) == 100
    with pytest.raises(ValueError, match="first_timepoint"):
        load_review(load_manifest(_edit_manifest(package, image={"path": "image.ome.zarr", "first_timepoint": 101})))


@pytest.mark.unit
def test_validate_review_creates_the_working_csv(package):
    out = package / "verdicts/mine.csv"
    result = validate_review(TrackReviewRequest(package / "review.json", out))
    assert (result.annotations_file, result.cases, result.frames) == (out, 2, 3) and out.exists()


@pytest.mark.unit
def test_build_case_sheet_writes_every_trackers_events_and_validates_them(package):
    _track_json(package / "hoct/S0/tracking_data.json", {9: [(100, []), (101, [])], 11: [(t, []) for t in TIMES]})
    manifest = _edit_manifest(package, cases="built/cases.csv")
    result = build_case_sheet(TrackReviewRequest(manifest))
    sheet = pd.read_csv(package / "built/cases.csv", dtype=str, keep_default_na=False)
    assert (result.annotations_file, result.cases, result.frames) == (package / "built/cases.csv", 2, 3)
    assert sorted(zip(sheet.tracker, sheet.case_type, sheet.case_id, strict=True)) == [
        ("BFS", "continuation_relabel", "T102:parent9:children10"),
        ("HOCT", "track_end", "T101:terminal9"),
    ]
    assert set(sheet.compare_with) == {"img_C1_T0102_tracked.tif"}


@pytest.mark.unit
def test_build_case_sheet_never_overwrites_a_sheet_and_needs_the_tracking_json(package):
    with pytest.raises(FileExistsError, match="may hold verdicts"):
        build_case_sheet(TrackReviewRequest(package / "review.json"))
    manifest = _edit_manifest(package, cases="new.csv")
    (package / "hoct/S0/tracking_data.json").unlink()
    with pytest.raises(FileNotFoundError, match="No tracking JSON for HOCT"):
        build_case_sheet(TrackReviewRequest(manifest))
    assert not (package / "new.csv").exists()


@pytest.mark.unit
@pytest.mark.parametrize("existing", ["new_autosave.csv", "mine.csv", "mine_autosave.csv"])
def test_build_case_sheet_refuses_a_sheet_the_review_would_open_instead(package, existing):
    (package / existing).write_text("verdicts", encoding="utf-8")
    manifest = _edit_manifest(package, cases="new.csv")
    with pytest.raises(FileExistsError, match=existing):
        build_case_sheet(TrackReviewRequest(manifest, package / "mine.csv"))
    assert not (package / "new.csv").exists()


@pytest.mark.unit
def test_build_case_sheet_does_not_replace_a_sheet_published_during_the_build(package, monkeypatch):
    import bfs2.visualization.track_review_launch as launch

    manifest = _edit_manifest(package, cases="new.csv")
    real = launch.load_review

    def publish_meanwhile(*args, **kwargs):
        data = real(*args, **kwargs)
        (package / "new.csv").write_text("verdicts", encoding="utf-8")  # another build won the race
        return data

    monkeypatch.setattr(launch, "load_review", publish_meanwhile)
    with pytest.raises(FileExistsError):
        build_case_sheet(TrackReviewRequest(manifest))
    assert (package / "new.csv").read_text(encoding="utf-8") == "verdicts"
    assert sorted(p.name for p in package.glob("new*")) == ["new.csv"]


@pytest.mark.unit
def test_build_case_sheet_refuses_an_autosave_that_appears_during_the_build(package, monkeypatch):
    import bfs2.visualization.track_review_launch as launch

    manifest = _edit_manifest(package, cases="new.csv")
    real = launch.load_review

    def autosave_meanwhile(*args, **kwargs):
        data = real(*args, **kwargs)
        (package / "mine_autosave.csv").write_text("verdicts", encoding="utf-8")
        return data

    monkeypatch.setattr(launch, "load_review", autosave_meanwhile)
    with pytest.raises(FileExistsError, match="mine_autosave.csv appeared during the build"):
        build_case_sheet(TrackReviewRequest(manifest, package / "mine.csv"))
    assert (package / "mine_autosave.csv").read_text(encoding="utf-8") == "verdicts"
    assert not (package / "new.csv").exists() and not (package / "mine.csv").exists()  # rolled back


@pytest.mark.unit
def test_build_case_sheet_rollback_keeps_a_published_sheet_saved_since(package, monkeypatch):
    import bfs2.visualization.track_review_launch as launch

    manifest = _edit_manifest(package, cases="new.csv")
    real = launch._publish

    def reviewer_saves_the_first_sheet(built, target):
        real(built, target)
        if target.name == "new.csv":  # a reviewer opens the published sheet and saves a verdict
            target.write_text("verdicts", encoding="utf-8")
        else:
            raise OSError("disk full")

    monkeypatch.setattr(launch, "_publish", reviewer_saves_the_first_sheet)
    with pytest.raises(OSError, match="disk full"):
        build_case_sheet(TrackReviewRequest(manifest, package / "mine.csv"))
    assert (package / "new.csv").read_text(encoding="utf-8") == "verdicts"


@pytest.mark.unit
def test_build_case_sheet_removes_a_sheet_whose_copy_failed(package, monkeypatch):
    import bfs2.visualization.track_review_launch as launch

    def disk_full(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(launch.shutil, "copyfileobj", disk_full)
    with pytest.raises(OSError, match="disk full"):
        build_case_sheet(TrackReviewRequest(_edit_manifest(package, cases="new.csv")))
    assert sorted(p.name for p in package.glob("new*")) == []


@pytest.mark.unit
def test_build_case_sheet_annotations_file_may_be_the_case_sheet(package):
    manifest = _edit_manifest(package, cases="new.csv")
    result = build_case_sheet(TrackReviewRequest(manifest, package / "new.csv"))
    assert result.annotations_file == package / "new.csv" and result.cases == 2


@pytest.mark.unit
def test_build_case_sheet_rolls_back_when_the_annotations_copy_fails(package):
    (package / "out").write_text("a file where a folder should be", encoding="utf-8")
    manifest = _edit_manifest(package, cases="new.csv")
    with pytest.raises(OSError):
        build_case_sheet(TrackReviewRequest(manifest, package / "out/mine.csv"))
    assert not (package / "new.csv").exists()


@pytest.mark.unit
def test_build_case_sheet_validates_before_writing(package):
    manifest = _edit_manifest(package, cases="new.csv", image={"path": "nowhere", "pattern": "*_C1_T*.tif"})
    with pytest.raises(FileNotFoundError):
        build_case_sheet(TrackReviewRequest(manifest))
    assert sorted(p.name for p in package.glob("new*")) == []


@pytest.mark.unit
def test_build_case_sheet_seeds_the_annotations_file(package):
    manifest = _edit_manifest(package, cases="new.csv")
    result = build_case_sheet(TrackReviewRequest(manifest, package / "out/mine.csv"))
    assert result.annotations_file == package / "out/mine.csv" and result.annotations_file.exists()


@pytest.mark.unit
def test_build_case_sheet_rejects_a_run_without_lineage_events(package):
    _track_json(package / "bfs/S0/tracking_data.json", {9: [(t, []) for t in TIMES]})
    _track_json(package / "hoct/S0/tracking_data.json", {9: [(t, []) for t in TIMES]})
    with pytest.raises(ValueError, match="No lineage events"):
        build_case_sheet(TrackReviewRequest(_edit_manifest(package, cases="new.csv")))


@pytest.mark.unit
def test_fire_routes_review_tracks_build_cases(package):
    fire = pytest.importorskip("fire")
    from bfs2.cli_entry import BFS2Console

    manifest = _edit_manifest(package, cases="built.csv")
    assert fire.Fire(BFS2Console(), command=["review-tracks", str(manifest), "--build-cases"]) == 0
    assert (package / "built.csv").exists()


@pytest.mark.unit
def test_fire_routes_review_tracks_validate(package):
    fire = pytest.importorskip("fire")
    from bfs2.cli_entry import BFS2Console

    assert fire.Fire(BFS2Console(), command=["review-tracks", str(package / "review.json"), "--validate"]) == 0


def _run_json(path: Path, tracks: dict[int, list[tuple]]) -> None:
    """tracking_data.json as BFS writes it: (timepoint, parent_id, children_ids, volume_um3) per record."""
    payload = {
        "tracks": {
            str(tid): [
                {
                    "timepoint": t,
                    "centroid": [1.0, 2.0, 2.0],
                    "parent_id": parent,
                    "children_ids": children,
                    "volume_um3": volume,
                }
                for t, parent, children, volume in points
            ]
            for tid, points in tracks.items()
        }
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


@pytest.fixture
def tracking_run(tmp_path):
    """A three-frame BFS project: track 1 divides into 2 and 3; track 4 starts at T101 without a parent."""
    root = tmp_path / "project"
    _write_series(
        root / "preprocessed/S0", "img_C1_T{t:04d}.tif", {t: xp.full(SHAPE, t, dtype=xp.uint16) for t in TIMES}
    )
    _write_series(root / "tracked/S0", "img_C1_T{t:04d}_tracked.tif", _masks({100: 1, 101: 1, 102: 2}))
    _run_json(
        root / "tracked/S0/tracking_data.json",
        {
            1: [(100, None, [], 800.0), (101, None, [2, 3], 820.0)],
            2: [(102, 1, [], 400.0)],
            3: [(102, 1, [], 410.0)],
            4: [(101, None, [], 55.5), (102, None, [], 60.0)],
        },
    )
    return root


def _cases_request(root: Path, **changes) -> ReviewCasesRequest:
    values = {
        "masks": root / "tracked/S0",
        "image": root / "preprocessed/S0",
        "output_dir": root / "review",
        "voxel_z_um": 0.5,
        "voxel_xy_um": 0.25,
        "image_pattern": "*_C1_T*.tif",
    }
    return ReviewCasesRequest(**{**values, **changes})


@pytest.mark.unit
def test_make_review_cases_writes_a_sheet_manifest_and_page_that_validate(tracking_run):
    _write_series(tracking_run / "segmented/S0", "img_C1_T{t:04d}_cp_masks.tif", _masks({100: 7, 101: 7, 102: 8}))

    result = make_review_cases(_cases_request(tracking_run, segmentation=tracking_run / "segmented/S0"))

    review = (tracking_run / "review").resolve()
    assert (result.manifest, result.cases_file, result.page) == (
        review / "review.json",
        review / "cases.csv",
        review / "cases.html",
    )
    assert (result.cases, result.case_types) == (2, {"division_candidate": 1, "new_id_without_parent": 1})
    manifest = json.loads(result.manifest.read_text(encoding="utf-8"))
    assert manifest == {
        "cases": "cases.csv",
        "voxel_z_um": 0.5,
        "voxel_xy_um": 0.25,
        "image": {"path": (tracking_run / "preprocessed/S0").resolve().as_posix(), "pattern": "*_C1_T*.tif"},
        "trackers": {"BFS": {"masks": (tracking_run / "tracked/S0").resolve().as_posix()}},
        "segmentation": {"path": (tracking_run / "segmented/S0").resolve().as_posix()},
    }
    sheet = pd.read_csv(result.cases_file, dtype=str, keep_default_na=False)
    assert sorted(sheet["case_id"]) == ["T101:unlinked4", "T102:parent1:children2,3"]
    assert sorted(path.name for path in (review / "cases_img").iterdir()) == ["0001.jpg", "0002.jpg"]
    checked = validate_review(TrackReviewRequest(result.manifest))
    assert (checked.cases, checked.frames) == (2, 3)


@pytest.mark.unit
def test_make_review_cases_html_false_writes_no_page(tracking_run):
    result = make_review_cases(_cases_request(tracking_run, html=False))

    assert result.page is None
    assert sorted(path.name for path in (tracking_run / "review").iterdir()) == ["cases.csv", "review.json"]
    assert "segmentation" not in json.loads(result.manifest.read_text(encoding="utf-8"))


@pytest.mark.unit
@pytest.mark.parametrize("name", ["cases.csv", "cases_autosave.csv", "review.json"])
def test_make_review_cases_never_overwrites_a_sheet_or_manifest(tracking_run, name):
    review = tracking_run / "review"
    review.mkdir()
    (review / name).write_text("verdicts", encoding="utf-8")

    with pytest.raises(FileExistsError, match="may hold review verdicts"):
        make_review_cases(_cases_request(tracking_run))

    assert {path.name: path.read_text(encoding="utf-8") for path in review.iterdir()} == {name: "verdicts"}


@pytest.mark.unit
def test_make_review_cases_keeps_a_manifest_that_appears_while_it_runs(tracking_run, monkeypatch):
    """A second run that passed the first check must still not replace or remove the first run's manifest."""
    review = tracking_run / "review"
    created = Path.mkdir

    def mkdir_after_the_other_run_wrote(self, *args, **kwargs):
        created(self, *args, **kwargs)
        if self.name == "review":
            (self / "review.json").write_text("verdicts", encoding="utf-8")

    monkeypatch.setattr(Path, "mkdir", mkdir_after_the_other_run_wrote)

    with pytest.raises(FileExistsError, match="may hold review verdicts"):
        make_review_cases(_cases_request(tracking_run))

    assert {path.name: path.read_text(encoding="utf-8") for path in review.iterdir()} == {"review.json": "verdicts"}


@pytest.mark.unit
def test_make_review_cases_keeps_a_sheet_that_appears_while_it_runs(tracking_run, monkeypatch):
    """A sheet another run wrote during the build is kept, and this run's manifest is removed."""
    from bfs2.visualization import track_review_launch

    review = tracking_run / "review"
    build = track_review_launch.build_cases

    def rows_after_the_other_run_wrote(*args, **kwargs):
        (review / "cases.csv").write_text("verdicts", encoding="utf-8")
        return build(*args, **kwargs)

    monkeypatch.setattr(track_review_launch, "build_cases", rows_after_the_other_run_wrote)

    with pytest.raises(FileExistsError):
        make_review_cases(_cases_request(tracking_run))

    assert {path.name: path.read_text(encoding="utf-8") for path in review.iterdir()} == {"cases.csv": "verdicts"}


@pytest.mark.unit
def test_make_review_cases_names_a_folder_without_tracking_json_and_a_run_without_cases(tracking_run):
    with pytest.raises(FileNotFoundError, match="No tracking_data.json"):
        make_review_cases(_cases_request(tracking_run, masks=tracking_run / "preprocessed/S0"))
    assert not (tracking_run / "review").exists()
    _run_json(tracking_run / "tracked/S0/tracking_data.json", {1: [(t, None, [], 800.0) for t in TIMES]})
    with pytest.raises(ValueError, match="No lineage events"):
        make_review_cases(_cases_request(tracking_run))
    assert not list((tracking_run / "review").iterdir())


@pytest.mark.unit
def test_make_review_cases_leaves_no_files_when_the_review_does_not_validate(tracking_run):
    other = tracking_run / "preprocessed/other_crop"
    _write_series(other, "img_C1_T{t:04d}.tif", {t: xp.zeros((3, 4, 4), dtype=xp.uint16) for t in TIMES})

    with pytest.raises(ValueError, match="image is"):
        make_review_cases(_cases_request(tracking_run, image=other))

    assert not list((tracking_run / "review").iterdir())


@pytest.mark.unit
def test_fire_routes_make_review_cases(tracking_run, capsys):
    fire = pytest.importorskip("fire")
    from bfs2.cli_entry import BFS2Console

    command = [
        "make-review-cases",
        str(tracking_run / "tracked/S0"),
        str(tracking_run / "preprocessed/S0"),
        str(tracking_run / "my review"),
        "--voxel-z-um=0.5",
        "--voxel-xy-um=0.25",
        "--image-pattern=*_C1_T*.tif",
    ]
    assert fire.Fire(BFS2Console(), command=command) == 0
    printed = capsys.readouterr().out
    assert "2 review cases (1 division_candidate, 1 new_id_without_parent)" in printed
    review = (tracking_run / "my review").resolve()
    assert f'bfs review-tracks "{review / "review.json"}"' in printed  # quoted: the folder name has a space
    assert f'open "{review / "cases.html"}"' in printed and (review / "cases.html").exists()

    for folder, flag in (
        ("no page", ["--html", "false"]),
        ("no page 2", ["--html=False"]),
        ("no page 3", ["--nohtml"]),
    ):
        assert fire.Fire(BFS2Console(), command=[*command[:3], str(tracking_run / folder), *command[4:], *flag]) == 0
        assert "Or in a browser" not in capsys.readouterr().out
        assert not (tracking_run / folder / "cases.html").exists()


@pytest.mark.unit
def test_fire_routes_review_tracks_html(package, capsys):
    fire = pytest.importorskip("fire")
    from bfs2.cli_entry import BFS2Console

    mine = package / "mine.csv"
    command = ["review-tracks", str(package / "review.json"), f"--annotations-file={mine}", "--html"]
    assert fire.Fire(BFS2Console(), command=command) == 0

    assert f'2 review cases: open "{package / "mine.html"}" in a browser' in capsys.readouterr().out
    assert sorted(path.name for path in (package / "mine_img").iterdir()) == ["0001.jpg", "0002.jpg"]


@pytest.mark.unit
def test_fire_routes_review_tracks_html_false_to_the_reviewer(package, capsys):
    fire = pytest.importorskip("fire")
    from bfs2.cli_entry import BFS2Console

    command = ["review-tracks", str(package / "review.json"), "--validate", "--html", "false"]
    assert fire.Fire(BFS2Console(), command=command) == 0

    assert "2 review cases over 3 frames" in capsys.readouterr().out and not (package / "cases.html").exists()


def _page_constant(page: Path, name: str):
    """One of the JSON constants embedded in the review page's script."""
    text = page.read_text(encoding="utf-8")
    start = text.index(f"{name} = ") + len(name) + 3
    return json.JSONDecoder().raw_decode(text, start)[0]


@pytest.mark.unit
def test_write_review_page_draws_every_case_and_embeds_the_sheet(package):
    from PIL import Image

    sheet = pd.read_csv(package / "cases.csv", dtype=str, keep_default_na=False)
    sheet["verdict"] = ["good", ""]
    sheet["notes"] = ["</script><b>x", "__COLUMNS__ __STORE__"]
    sheet.to_csv(package / "cases.csv", index=False)

    result = write_review_page(load_review(load_manifest(package / "review.json")))

    assert (result.page, result.images, result.cases) == (package / "cases.html", package / "cases_img", 2)
    with Image.open(result.images / "0001.jpg") as image:
        assert image.size == (2 * (4 * 160 + 3 * 4) + 18, 20 + 3 * (22 + 160 + 18))
    text = result.page.read_text(encoding="utf-8")
    assert not re.search(r"__[A-Z]+__", text.replace("__COLUMNS__ __STORE__", ""))  # every slot is filled
    assert text.count("</script>") == 1  # the note cannot end the script
    columns = _page_constant(result.page, "COLUMNS")
    cases = _page_constant(result.page, "CASES")
    assert [c for c in EDITABLE if c in columns] == list(EDITABLE)
    assert [case["image"] for case in cases] == ["cases_img/0001.jpg", "cases_img/0002.jpg"]
    assert [case["row"][columns.index("verdict")] for case in cases] == ["good", ""]
    assert [case["row"][columns.index("notes")] for case in cases] == ["</script><b>x", "__COLUMNS__ __STORE__"]
    assert [case["key"] for case in cases] == ["BFS|100|1|2|2|9#1", "HOCT|101|1|2|2|9#1"]  # the sheet has no case_id
    assert _page_constant(result.page, "CLASSES")[0] == "" and _page_constant(result.page, "EDITABLE") == list(EDITABLE)
    assert 'EXPORT = "cases_reviewed.csv"' in text


@pytest.mark.unit
def test_write_review_page_escapes_the_sheet_name_in_the_title(package):
    mine = package / "a&b #1 50%.csv"  # legal on Windows too

    result = write_review_page(load_review(load_manifest(package / "review.json"), mine))

    text = result.page.read_text(encoding="utf-8")
    assert result.page == package / "a&b #1 50%.html" and (package / "a&b #1 50%_img/0002.jpg").exists()
    assert "<title>Tracking review: a&amp;b #1 50%.csv</title>" in text
    assert "<h1>Tracking review: a&amp;b #1 50%.csv</h1>" in text
    assert 'EXPORT = "a&b #1 50%_reviewed.csv"' in text and '"image": "a&b #1 50%_img/0001.jpg"' in text
    assert 'c.image.split("/").map(encodeURIComponent)' in text  # "#" and "%" must not cut the picture's address


@pytest.mark.unit
def test_review_page_frames_shift_to_stay_inside_the_run(package):
    data = load_review(load_manifest(package / "review.json"))
    first, second = (track_review_page.case_view(data, index) for index in range(2))

    frames = track_review_page._read_chunk(data, [first, second])

    # Both cases (T100 and T101) show the run's three frames, then frames that do not exist.
    for case in (first, second):
        assert [t for t, _, _ in frames[case.index]] == [100, 101, 102, 103, 104, 105]
        assert [views is not None for _, views, _ in frames[case.index]] == [True, True, True, False, False, False]
    # Mask label -> track ID: the row's mask_label (3) at the case frame, the track's own label elsewhere.
    assert [own for _, _, own in frames[first.index]][:3] == [{3: 9}, {9: 9}, {}]
    assert [own for _, _, own in frames[second.index]][:3] == [{9: 9}, {40: 9}, {}]
    assert second.context_t == 100 and second.tracker == "HOCT"


@pytest.mark.unit
def test_review_page_case_centre_stays_on_a_voxel_of_the_volume(package):
    sheet = pd.read_csv(package / "cases.csv", dtype=str, keep_default_na=False)
    sheet.loc[0, ["z", "y"]] = ["2.75", "4.6"]  # inside the 3 x 5 x 5 volume, but they round to plane 3 and row 5
    sheet.to_csv(package / "cases.csv", index=False)

    case = track_review_page.case_view(load_review(load_manifest(package / "review.json")), 0)

    assert case.window.centre == (2, 4, 2)


@pytest.mark.unit
def test_write_review_page_reads_an_ome_zarr_image(package):
    zarr = pytest.importorskip("zarr")
    root = zarr.open_group(str(package / "image.ome.zarr"), mode="w")
    array = root.create_array("0", shape=(3, 1, *SHAPE), dtype="uint16")
    array[:] = xp.arange(100, 103, dtype=xp.uint16).reshape(3, 1, 1, 1, 1)
    manifest = _edit_manifest(package, image={"path": "image.ome.zarr"})

    result = write_review_page(load_review(load_manifest(manifest)))

    assert sorted(path.name for path in result.images.iterdir()) == ["0001.jpg", "0002.jpg"]


@pytest.mark.unit
def test_review_page_case_keys_use_the_case_id_only_when_it_names_one_row():
    frame = pd.DataFrame({"tracker": ["BFS", "HOCT", "BFS"], "case_id": ["a", "a", "b"]})
    assert track_review_page._case_key(frame) == ["BFS|a", "HOCT|a", "BFS|b"]
    position = pd.DataFrame({"timepoint": ["5", "5", "6"], "z": "1", "y": "2", "x": "3", "track_ids": ["7", "7", "7"]})
    by_position = ["5|1|2|3|7#1", "5|1|2|3|7#2", "6|1|2|3|7#1"]
    assert track_review_page._case_key(position.assign(case_id=["a", "a", "b"])) == by_position  # "a" twice
    assert track_review_page._case_key(position.assign(case_id=["a", "", "b"])) == by_position
    # Reordering the rows moves the keys with their cases.
    assert track_review_page._case_key(position.iloc[[2, 0, 1]]) == [by_position[2], *by_position[:2]]
    assert track_review_page._case_key(frame.drop(columns="tracker").assign(case_id=["a", "c", "b"])) == [
        "|a",
        "|c",
        "|b",
    ]


@pytest.mark.unit
def test_review_page_window_pads_outside_the_volume_and_skips_planes_of_a_thick_window():
    volume = xp.arange(4 * 6 * 6, dtype=xp.uint16).reshape(4, 6, 6) + 1

    def read(zs, ys, xs):
        return volume[zs.start : zs.stop : zs.step, ys, xs]

    window = track_review_page.CaseWindow.around((0.2, 0.6, 5.0), 1.0, 0.5, 0.5)
    assert (window.centre, window.planes, window.step, window.half, window.mip) == ((0, 1, 5), 2, 1, 2, 6)
    block = window.read(read, volume.shape, volume.dtype)
    assert block.shape == (5, 4, 4)
    assert not block[:2].any() and not block[:, 0].any() and not block[:, :, 3].any()  # z < 0, y < 0, x >= 6
    assert (block[2:, 1:, :3] == volume[0:3, 0:3, 3:6]).all()
    outside = track_review_page.CaseWindow.around((0, 50, 50), 1.0, 0.5, 0.5).read(read, volume.shape, volume.dtype)
    assert outside.shape == (5, 4, 4) and not outside.any()

    thick = track_review_page.CaseWindow.around((100, 0, 0), 30.0, 0.1, 0.5)
    assert thick.step == 19 and 2 * thick.planes + 1 <= track_review_page.MAX_Z_PLANES


@pytest.mark.unit
def test_review_page_view_size_and_colours():
    assert track_review_page._half_um("") == track_review_page._half_um(None) == track_review_page.MIN_HALF_UM
    assert track_review_page._half_um("0") == track_review_page._half_um("100") == track_review_page.MIN_HALF_UM
    assert [track_review_page._half_um(bad) for bad in ("-5", "inf", "nan")] == [track_review_page.MIN_HALF_UM] * 3
    assert track_review_page._half_um("4188.79") == pytest.approx(30.0, abs=0.01)  # a 20 um sphere
    colours = [track_review_page._colour(label) for label in range(1, 400)]
    assert all(max(c) == 255 for c in colours) and len(set(colours)) > 300
    assert not any(r == 255 and g < 80 and b < 80 for r, g, b in colours)  # none reads as the red centre cross


def _viewer_and_keys():
    napari = pytest.importorskip("napari")
    from qtpy.QtCore import Qt
    from qtpy.QtTest import QTest

    viewer = napari.Viewer(show=False)
    canvas = viewer.window._qt_viewer.canvas.native
    return viewer, canvas, QTest, Qt


@pytest.mark.gui
def test_reviewer_single_tracker_navigation_ids_and_saving(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    viewer, canvas, QTest, Qt = _viewer_and_keys()
    from qtpy.QtWidgets import QApplication

    from bfs2.visualization.track_review import TrackReviewer

    path = tmp_path / "cases.csv"
    pd.DataFrame(
        [
            {
                "timepoint": 100,
                "z": 1,
                "y": 2,
                "x": 2,
                "track_ids": "200 201",
                "mask_label": 3,
                "question": "review",
                "compare_with": "mask001.tif",
            },
            {"timepoint": 101, "z": 1, "y": 2, "x": 2, "track_ids": "201", "mask_label": 4, "question": "review"},
        ]
    ).to_csv(path, index=False)
    untouched = path.read_bytes()
    scale = (1, 0.5, 0.25, 0.25)
    masks = xp.zeros((2, 3, 5, 5), dtype=xp.uint16)
    masks[0, 1, 2, 2], masks[1, 1, 2, 2] = 3, 4
    tracked = viewer.add_labels(masks, scale=scale, name="tracked")
    segmentation = viewer.add_labels(xp.where(masks > 0, masks + 10, 0), scale=scale, visible=False)
    try:
        c = TrackReviewer(
            viewer,
            AnnotationTable(path, 0.5, 0.25),
            [100, 101],
            {"BFS": tracked},
            {"BFS": {(101, 201): {"mask_label": 4}}},
            scale=scale,
            segmentation=segmentation,
            ctc_origin=100,
        )
        assert c.index == 0 and tracked.selected_label == 3 and segmentation.selected_label == 13
        assert viewer.scene.camera.center[-2:] == pytest.approx((0.5, 0.5))  # y, x voxels * 0.25 um
        QTest.keyClick(canvas, Qt.Key.Key_N)
        assert c.index == 1 and viewer.dims.current_step[:2] == (1, 1)
        assert tracked.selected_label == 4 and segmentation.selected_label == 14
        QTest.keyClick(canvas, Qt.Key.Key_Left, Qt.KeyboardModifier.AltModifier)
        assert c.index == 0
        QTest.keyClick(canvas, Qt.Key.Key_O, Qt.KeyboardModifier.AltModifier)  # compare_with mask001 = T101
        assert viewer.dims.current_step[0] == 1 and tracked.selected_label == 4
        QTest.keyClick(canvas, Qt.Key.Key_O, Qt.KeyboardModifier.AltModifier)
        assert viewer.dims.current_step[0] == 0 and tracked.selected_label == 3
        # Looking at cases writes nothing: the inferred seg_label is saved with the next edit.
        assert path.read_bytes() == untouched and not (path.parent / "cases.csv.before-review.bak").exists()
        QTest.keyClick(canvas, Qt.Key.Key_S, Qt.KeyboardModifier.ShiftModifier)
        assert tracked.show_selected_label
        QTest.keyClicks(c.fields["notes"], "ngxc")  # typed letters stay text
        assert c.index == 0 and c.fields["notes"].toPlainText() == "ngxc"
        QTest.keyClick(c.fields["notes"], "S", Qt.KeyboardModifier.ShiftModifier)  # a capital S is text too
        assert c.fields["notes"].toPlainText() == "ngxcS" and tracked.show_selected_label
        QTest.keyClick(c.fields["notes"], Qt.Key.Key_S, Qt.KeyboardModifier.ControlModifier)  # Ctrl+S still saves
        assert pd.read_csv(path, keep_default_na=False).loc[0, "notes"] == "ngxcS"
        c.fields["notes"].setPlainText("N G X remain typed notes")
        c.fields["annotation_class"].setCurrentText("real_division")
        QTest.keyClick(canvas, Qt.Key.Key_G)
        saved = pd.read_csv(path, keep_default_na=False)
        assert saved.loc[0, ["verdict", "notes", "annotation_class"]].tolist() == [
            "good",
            "N G X remain typed notes",
            "real_division",
        ]
        assert saved.loc[0, "seg_label"] == 13
        QTest.keyClick(canvas, Qt.Key.Key_X)
        assert pd.read_csv(path, keep_default_na=False).loc[0, "verdict"] == "bad"
        assert (path.parent / "cases.csv.before-review.bak").exists()
        assert xp.array_equal(masks, tracked.data)
    finally:
        viewer.close()
        QApplication.processEvents()


@pytest.mark.gui
def test_reviewer_reports_a_failed_save_keeps_the_edit_and_stays_on_the_case(tmp_path, monkeypatch):
    """With the sheet and its autosave copy both locked, a save must not raise through Qt or write elsewhere."""
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    viewer, canvas, QTest, Qt = _viewer_and_keys()
    from qtpy.QtWidgets import QApplication

    from bfs2.visualization.track_review import TrackReviewer

    path, autosave = tmp_path / "cases.csv", tmp_path / "cases_autosave.csv"
    pd.DataFrame(
        [{"timepoint": 100 + i, "z": 1, "y": 2, "x": 2, "track_ids": str(3 + i), "mask_label": 3 + i} for i in (0, 1)]
    ).to_csv(path, index=False)
    locked = {path}
    real_replace = Path.replace

    def replace(self, target):
        if Path(target) in locked:
            raise PermissionError("open in Excel")
        return real_replace(self, target)

    monkeypatch.setattr(Path, "replace", replace)
    scale = (1, 0.5, 0.25, 0.25)
    tracked = viewer.add_labels(xp.zeros((2, 3, 5, 5), dtype=xp.uint16), scale=scale)
    try:
        c = TrackReviewer(
            viewer, AnnotationTable(path, 0.5, 0.25), [100, 101], {"BFS": tracked}, {"BFS": {}}, scale=scale
        )
        QTest.keyClick(canvas, Qt.Key.Key_G)  # the sheet is locked: the save goes to the autosave copy
        assert c.table.path == autosave and not c.dirty
        locked.add(autosave)
        QTest.keyClick(canvas, Qt.Key.Key_X)  # both locked
        assert c.dirty and "cases_autosave.csv is locked" in viewer.status and "could not be saved" in c.overlay.text
        assert sorted(f.name for f in tmp_path.iterdir()) == [
            "cases.csv",
            "cases.csv.before-review.bak",
            "cases_autosave.csv",
        ]
        QTest.keyClick(canvas, Qt.Key.Key_N)
        c.row_selector.setValue(2)
        assert c.index == 0 and c.row_selector.value() == 1  # the unsaved case stays on screen
        assert not viewer.window._qt_window.close()  # and the window stays open
        locked.discard(autosave)
        QTest.keyClick(canvas, Qt.Key.Key_N)  # the next save writes what was pending
        assert c.index == 1 and not c.dirty
        assert pd.read_csv(autosave, keep_default_na=False).loc[0, "verdict"] == "bad"
    finally:
        viewer.close()
        QApplication.processEvents()


@pytest.mark.gui
def test_reviewer_mixed_trackers_keep_ids_in_their_own_namespace(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    viewer, canvas, QTest, Qt = _viewer_and_keys()
    from qtpy.QtWidgets import QApplication

    from bfs2.visualization.track_review import TrackReviewer

    path = tmp_path / "mixed.csv"
    pd.DataFrame(
        [
            {
                "tracker": "BFS",
                "timepoint": 100,
                "z": 1,
                "y": 2,
                "x": 2,
                "track_ids": "9",
                "mask_label": 3,
                "compare_with": "mask001.tif",
            },
            {
                "tracker": "HOCT",
                "timepoint": 101,
                "z": 1,
                "y": 2,
                "x": 2,
                "track_ids": "9",
                "mask_label": 40,
                "compare_with": "mask000.tif",
            },
        ]
    ).to_csv(path, index=False)
    scale = (1, 0.5, 0.25, 0.25)
    bfs = xp.zeros((2, 3, 5, 5), dtype=xp.uint16)
    hoct = bfs.copy()
    bfs[0, 1, 2, 2], bfs[1, 1, 2, 2] = 3, 4
    hoct[0, 1, 2, 2], hoct[1, 1, 2, 2] = 30, 40
    masks = {"BFS": bfs, "HOCT": hoct}
    layers = {tag: viewer.add_labels(data, name=tag, scale=scale) for tag, data in masks.items()}
    seg = viewer.add_labels(xp.where(bfs > 0, bfs + 10, 0), scale=scale, visible=False)
    lineages = {
        tag: viewer.add_tracks(
            xp.array([[9, 0, 1, 2, 2], [9, 1, 1, 2, 2]]), name=f"{tag} lineage", scale=scale, visible=False
        )
        for tag in layers
    }
    try:
        c = TrackReviewer(
            viewer,
            AnnotationTable(path, 0.5, 0.25),
            [100, 101],
            layers,
            {
                "BFS": {(101, 9): {"mask_label": 4}},
                "HOCT": {(100, 9): {"mask_label": 30}, (101, 9): {"mask_label": 40}},
            },
            scale=scale,
            classes=("", "apoptosis", "real_division"),
            segmentation=seg,
            lineage_layers=lineages,
            ctc_origin=100,
        )
        assert layers["BFS"].visible and not layers["HOCT"].visible
        assert layers["BFS"].selected_label == 3 and seg.selected_label == 13
        QTest.keyClick(canvas, Qt.Key.Key_S, Qt.KeyboardModifier.ShiftModifier)
        c.fields["annotation_class"].setCurrentText("apoptosis")
        c.fields["notes"].setPlainText("Distinct dying cell, not multiple debris pieces")
        QTest.keyClick(canvas, Qt.Key.Key_G)
        lineages["BFS"].visible = True
        QTest.keyClick(canvas, Qt.Key.Key_N)
        assert c.index == 1 and layers["HOCT"].visible and not layers["BFS"].visible
        assert not lineages["BFS"].visible and viewer.layers.selection.active is layers["HOCT"]
        assert layers["HOCT"].selected_label == 40 and seg.selected_label == 14
        assert layers["HOCT"].show_selected_label  # selected-only follows the tracker switch
        QTest.keyClick(canvas, Qt.Key.Key_O, Qt.KeyboardModifier.AltModifier)
        assert viewer.dims.current_step[0] == 0 and layers["HOCT"].selected_label == 30
        c.fields["notes"].setPlainText("Review the full mother/daughters relationship")
        QTest.keyClick(canvas, Qt.Key.Key_X)
        QTest.keyClick(canvas, Qt.Key.Key_Left, Qt.KeyboardModifier.AltModifier)
        assert layers["BFS"].selected_label == 3 and viewer.layers.selection.active is layers["BFS"]
        QTest.keyClick(canvas, Qt.Key.Key_O, Qt.KeyboardModifier.AltModifier)
        assert layers["BFS"].selected_label == 4 and seg.selected_label == 14
        saved = pd.read_csv(path, keep_default_na=False)
        assert saved.tracker.tolist() == ["BFS", "HOCT"] and saved.verdict.tolist() == ["good", "bad"]
        assert saved.loc[0, "annotation_class"] == "apoptosis"
        assert saved.loc[1, "notes"] == "Review the full mother/daughters relationship"
        assert all(xp.array_equal(masks[tag], layers[tag].data) for tag in layers)
    finally:
        viewer.close()
        QApplication.processEvents()


@pytest.mark.gui
def test_launch_review_opens_every_layer_lazily(package, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    napari = pytest.importorskip("napari")
    from qtpy.QtWidgets import QApplication

    from bfs2.visualization import track_review_launch

    opened = {}
    hidden = napari.Viewer
    monkeypatch.setattr(napari, "Viewer", lambda **kwargs: hidden(show=False, **kwargs))  # no GL context offscreen

    def fake_run():
        viewer = napari.current_viewer()
        opened.update({layer.name: layer for layer in viewer.layers})
        viewer.close()
        QApplication.processEvents()

    monkeypatch.setattr(napari, "run", fake_run)
    result = track_review_launch.launch_review(TrackReviewRequest(package / "review.json", row=1))
    assert result.cases == 2 and result.frames == 3
    assert {
        "H2B",
        "BFS tracked masks",
        "HOCT tracked masks",
        "Input segmentation labels",
        "BFS lineage",
        "HOCT lineage",
        "Review cases",
    } <= set(opened)
    assert opened["H2B"].scale.tolist() == [1.0, 0.5, 0.25, 0.25]
    assert not opened["BFS tracked masks"].editable and not opened["Input segmentation labels"].visible
    assert opened["HOCT tracked masks"].visible and opened["HOCT tracked masks"].selected_label == 40


@pytest.mark.gui
def test_launch_review_shows_a_case_whose_z_rounds_past_the_last_plane(package, monkeypatch):
    """z = 2.75 lies inside a 3-plane volume and rounds to plane 3, which does not exist."""
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    napari = pytest.importorskip("napari")
    from qtpy.QtWidgets import QApplication

    from bfs2.visualization import track_review_launch

    cases = pd.read_csv(package / "cases.csv", dtype=str, keep_default_na=False)
    cases.loc[1, "z"] = "2.75"
    cases.to_csv(package / "cases.csv", index=False)
    seen = {}
    hidden = napari.Viewer
    monkeypatch.setattr(napari, "Viewer", lambda **kwargs: hidden(show=False, **kwargs))  # no GL context offscreen

    def fake_run():
        viewer = napari.current_viewer()
        seen["step"] = tuple(viewer.dims.current_step)
        seen["center_z_um"] = viewer.scene.camera.center[0]
        viewer.close()
        QApplication.processEvents()

    monkeypatch.setattr(napari, "run", fake_run)
    track_review_launch.launch_review(TrackReviewRequest(package / "review.json", row=1))
    assert seen["step"][:2] == (1, 2)  # T101, the last plane
    assert seen["center_z_um"] == pytest.approx(2.75 * 0.5)  # the camera keeps the case's own position


@pytest.mark.unit
def test_case_frames_shift_inside_the_run_and_always_hold_the_context_frame():
    times = list(range(100, 120))
    assert track_review_page.case_frames(110, None, times) == [108, 109, 110, 111, 112, 113]
    assert track_review_page.case_frames(110, 111, times) == [108, 109, 110, 111, 112, 113]
    assert track_review_page.case_frames(100, 101, times) == [100, 101, 102, 103, 104, 105]
    assert track_review_page.case_frames(119, 118, times) == [114, 115, 116, 117, 118, 119]
    assert track_review_page.case_frames(101, None, [100, 101, 102]) == [100, 101, 102, 103, 104, 105]
    # A child that appears five frames later, or a context frame far before, replaces the outermost frame.
    assert track_review_page.case_frames(110, 115, times) == [108, 109, 110, 111, 112, 115]
    assert track_review_page.case_frames(110, 104, times) == [104, 109, 110, 111, 112, 113]
    assert track_review_page.case_frames(100, 119, times) == [100, 101, 102, 103, 104, 119]
    assert track_review_page.case_frames(110, 300, times) == [108, 109, 110, 111, 112, 113]  # not in the run


@pytest.mark.unit
def test_write_review_page_revision_follows_the_sheets_answers_not_its_rows(package):
    def revision() -> str:
        page = write_review_page(load_review(load_manifest(package / "review.json"))).page
        return re.search(r'REVISION = "([0-9a-f]{16})"', page.read_text(encoding="utf-8")).group(1)

    first = revision()
    sheet = pd.read_csv(package / "cases.csv", dtype=str, keep_default_na=False)
    pd.concat([sheet, sheet.iloc[[0]]]).to_csv(package / "cases.csv", index=False)  # a row added by hand
    assert revision() == first
    sheet.loc[1, "verdict"] = "bad"  # reviewed in napari since
    sheet.to_csv(package / "cases.csv", index=False)
    assert revision() != first


@pytest.mark.unit
def test_write_review_page_that_fails_leaves_no_page_beside_new_pictures(package, monkeypatch):
    data = load_review(load_manifest(package / "review.json"))
    page = write_review_page(data).page
    assert page.exists()

    def fail(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(track_review_page, "_draw", fail)
    with pytest.raises(OSError, match="disk full"):
        write_review_page(data)
    assert not page.exists()


@pytest.mark.gui
def test_reviewer_keys_layout_has_no_dock_and_writes_the_question_on_the_canvas(package, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    viewer, canvas, QTest, Qt = _viewer_and_keys()
    from qtpy.QtWidgets import QApplication

    from bfs2.visualization.track_review import KEYS_SHORTCUTS, TrackReviewer

    data = load_review(load_manifest(package / "review.json"))
    scale = data.manifest.scale
    layers = {name: viewer.add_labels(files.lazy(), scale=scale, name=name) for name, files in data.masks.items()}
    lineages = {
        name: viewer.add_tracks(tracks, graph=graph, scale=scale, name=f"{name} lineage", visible=False)
        for name, (tracks, graph, _) in data.tracks.items()
    }
    docks = len(viewer.window._dock_widgets)
    try:
        c = TrackReviewer(
            viewer,
            data.table,
            data.times,
            layers,
            {name: records for name, (_, _, records) in data.tracks.items()},
            scale=scale,
            lineage_layers=lineages,
            ctc_origin=100,
            keys_only=True,
        )
        assert len(viewer.window._dock_widgets) == docks  # no review dock
        assert c.overlay.text.splitlines()[1:] == ["  division?", f"verdict: -      ({KEYS_SHORTCUTS})"]
        assert lineages["BFS"].visible and not lineages["HOCT"].visible
        assert c.points.text.string.format == "{track_ids}"
        QTest.keyClick(canvas, Qt.Key.Key_G)
        lines = c.overlay.text.splitlines()
        assert c.index == 0 and "verdict: good" in lines[2]  # a verdict stays on the case
        assert "verdict" not in lines[0] and len(lines) == 3  # and is written once
        QTest.keyClick(canvas, Qt.Key.Key_N)
        assert c.index == 1 and lineages["HOCT"].visible and not lineages["BFS"].visible
        QTest.keyClick(canvas, Qt.Key.Key_X)
        QTest.keyClick(canvas, Qt.Key.Key_B)
        assert c.index == 0
        saved = pd.read_csv(package / "cases.csv", keep_default_na=False)
        assert saved["verdict"].tolist() == ["good", "bad"]
    finally:
        viewer.close()
        QApplication.processEvents()


@pytest.mark.gui
def test_dock_layout_ignores_the_keys_layout_back_key(package, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    viewer, canvas, QTest, Qt = _viewer_and_keys()
    from qtpy.QtWidgets import QApplication

    from bfs2.visualization.track_review import TrackReviewer

    data = load_review(load_manifest(package / "review.json"))
    layers = {name: viewer.add_labels(files.lazy(), scale=data.manifest.scale) for name, files in data.masks.items()}
    try:
        records = {name: records for name, (_, _, records) in data.tracks.items()}
        c = TrackReviewer(viewer, data.table, data.times, layers, records, scale=data.manifest.scale, ctc_origin=100)
        QTest.keyClick(canvas, Qt.Key.Key_N)
        QTest.keyClick(canvas, Qt.Key.Key_B)
        assert c.index == 1 and len(c.overlay.text.splitlines()) == 1
    finally:
        viewer.close()
        QApplication.processEvents()


@pytest.mark.gui
def test_crop_reviewer_shows_each_case_as_a_box_and_a_verdict_opens_the_next(package, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    viewer, canvas, QTest, Qt = _viewer_and_keys()
    from qtpy.QtWidgets import QApplication

    from bfs2.visualization.track_review_crops import CropReviewer

    data = load_review(load_manifest(package / "review.json"))
    try:
        c = CropReviewer(viewer, data)
        assert c.index == 0 and c.frames == [100, 101, 102]
        assert [layer.name for layer in viewer.layers] == ["H2B", "BFS tracked masks", "Case position"]
        image, masks, ring = viewer.layers
        # MIN_HALF_UM 10 um: 20 planes and 40 pixels on each side of the case, zero outside the 3 x 5 x 5 volume.
        assert image.data.shape == masks.data.shape == (3, 41, 80, 80)
        assert int(masks.data[0, 20, 40, 40]) == 3 and masks.selected_label == 3 and not masks.editable
        assert int(image.data[1].max()) == 101 and int(xp.count_nonzero(image.data[1])) == 3 * 5 * 5
        assert image.contrast_limits == [0, 100]  # the box is nearly all padding: the range of the case frame
        assert ring.data.tolist() == [[0.0, 20.0, 40.0, 40.0]] and viewer.dims.current_step[:2] == (0, 20)
        assert "Case 1/2 (0 with a verdict) | BFS  | T100 (case frame)" in c.overlay.text
        viewer.dims.set_current_step(0, 1)
        assert "| T101\n" in c.overlay.text
        QTest.keyClicks(c.notes, "gxn")  # typed letters stay text
        assert c.index == 0 and c.notes.text() == "gxn"
        QTest.keyClick(canvas, Qt.Key.Key_Y, Qt.KeyboardModifier.ShiftModifier)  # good: saves, opens case 2
        assert c.index == 1 and viewer.layers[1].name == "HOCT tracked masks" and viewer.layers[1].selected_label == 40
        assert "T101 (case frame)" in c.overlay.text and viewer.dims.current_step[0] == 1
        viewer.dims.set_current_step(0, 0)
        assert "T100 (context frame)" in c.overlay.text  # compare_with mask000 = T100
        saved = pd.read_csv(package / "cases.csv", keep_default_na=False)
        assert saved.loc[0, ["verdict", "notes"]].tolist() == ["good", "gxn"] and saved.loc[1, "verdict"] == ""
        QTest.keyClick(canvas, Qt.Key.Key_U)  # unsure on the last case wraps to the first
        assert c.index == 0 and c.notes.text() == "gxn"
        QTest.keyClick(canvas, Qt.Key.Key_C)  # clear stays on the case
        QTest.keyClick(canvas, Qt.Key.Key_K, Qt.KeyboardModifier.ShiftModifier)
        assert c.index == 1
        saved = pd.read_csv(package / "cases.csv", keep_default_na=False)
        assert saved["verdict"].tolist() == ["", "unsure"] and "(1 with a verdict)" in c.overlay.text
    finally:
        viewer.close()
        QApplication.processEvents()


@pytest.mark.gui
def test_crop_reviewer_stays_on_its_case_when_the_next_one_cannot_be_read(package, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    viewer, canvas, QTest, Qt = _viewer_and_keys()
    from qtpy.QtWidgets import QApplication

    from bfs2.visualization.track_review_crops import CropReviewer

    data = load_review(load_manifest(package / "review.json"))
    try:
        c = CropReviewer(viewer, data)
        c.notes.setText("first case")
        read_box = c._box
        c._box = lambda *args: (_ for _ in ()).throw(OSError("frame is gone"))
        QTest.keyClick(canvas, Qt.Key.Key_N)  # reported, not raised out of the key handler
        assert c.overlay.text == "Case 2 could not be read: frame is gone"
        assert c.index == 0 and c.case_time == 100  # still the case on screen
        c._box = read_box
        c.show(1)  # saves the note to the case it was typed for
        assert pd.read_csv(package / "cases.csv", keep_default_na=False)["notes"].tolist() == ["first case", ""]
    finally:
        viewer.close()
        QApplication.processEvents()


@pytest.mark.gui
def test_crop_reviewer_resumes_at_the_first_case_without_a_verdict_and_keeps_a_failed_save(package, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    viewer, canvas, QTest, Qt = _viewer_and_keys()
    from qtpy.QtWidgets import QApplication

    from bfs2.visualization.track_review_crops import CropReviewer

    sheet = pd.read_csv(package / "cases.csv", dtype=str, keep_default_na=False)
    sheet["verdict"] = ["good", ""]
    sheet.to_csv(package / "cases.csv", index=False)
    data = load_review(load_manifest(package / "review.json"))
    try:
        c = CropReviewer(viewer, data)
        assert c.index == 1

        def locked():
            raise PermissionError("locked")

        monkeypatch.setattr(data.table, "save", locked)
        QTest.keyClick(canvas, Qt.Key.Key_X)
        assert c.index == 1 and c.dirty and "could not be saved: locked" in c.overlay.text
        monkeypatch.undo()
        monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
        QTest.keyClick(canvas, Qt.Key.Key_N)
        assert c.index == 0 and pd.read_csv(package / "cases.csv", keep_default_na=False).loc[1, "verdict"] == "bad"
    finally:
        viewer.close()
        QApplication.processEvents()


@pytest.mark.gui
@pytest.mark.parametrize("layout", ["keys", "crops"])
def test_launch_review_opens_the_chosen_layout(package, monkeypatch, layout):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    napari = pytest.importorskip("napari")
    from qtpy.QtWidgets import QApplication

    from bfs2.visualization import track_review_launch

    opened = {}
    hidden = napari.Viewer
    monkeypatch.setattr(napari, "Viewer", lambda **kwargs: hidden(show=False, **kwargs))  # no GL context offscreen

    def fake_run():
        viewer = napari.current_viewer()
        opened.update({layer.name: layer for layer in viewer.layers})
        opened["docks"] = list(viewer.window._dock_widgets)
        viewer.close()
        QApplication.processEvents()

    monkeypatch.setattr(napari, "run", fake_run)
    result = track_review_launch.launch_review(TrackReviewRequest(package / "review.json", layout=layout))
    assert result.cases == 2
    if layout == "crops":
        assert set(opened) == {"H2B", "BFS tracked masks", "Case position", "docks"}
        assert opened["docks"] == ["Track review (crops)"] and opened["H2B"].data.shape == (3, 41, 80, 80)
    else:
        assert opened["BFS lineage"].visible and "Track review" not in opened["docks"]


@pytest.mark.unit
def test_launch_review_rejects_an_unknown_layout_before_loading_anything(tmp_path):
    from bfs2.visualization.track_review_launch import launch_review

    with pytest.raises(ValueError, match="Unknown layout 'grid'. Choose one of: dock, keys, crops"):
        launch_review(TrackReviewRequest(tmp_path / "missing.json", layout="grid"))


@pytest.mark.unit
def test_fire_routes_review_tracks_layout(package):
    fire = pytest.importorskip("fire")
    from bfs2.cli_entry import BFS2Console

    with pytest.raises(ValueError, match="Unknown layout 'grid'"):
        fire.Fire(BFS2Console(), command=["review-tracks", str(package / "review.json"), "--layout=grid"])


@pytest.mark.unit
@pytest.mark.parametrize(
    "options", [{"rowsperstrip": 3}, {"rowsperstrip": 3, "compression": "zstd"}, {"tile": (16, 16)}, {}]
)
def test_plane_reader_reads_a_window_from_strips_tiles_and_whole_pages(tmp_path, options):
    volume = xp.arange(4 * 20 * 17, dtype=xp.uint16).reshape(4, 20, 17)
    tifffile.imwrite(tmp_path / "img_T0005.tif", volume, **options)
    layer = TiffSeries([tmp_path / "img_T0005.tif"])

    with track_review_page.plane_reader(layer, 0) as read:
        for ys in (slice(0, 20), slice(2, 3), slice(5, 13), slice(17, 20)):
            block = read(range(1, 4, 2), ys, slice(4, 9))
            assert block.dtype == volume.dtype and xp.array_equal(block, volume[1:4:2, ys, 4:9])


@pytest.mark.unit
@pytest.mark.parametrize(("tags", "fill"), [([], 0), ([(42113, "s", 0, "7", False)], 7)])  # GDAL_NODATA = 7
def test_plane_reader_reads_a_strip_that_was_never_written_as_the_nodata_value(tmp_path, tags, fill):
    volume = xp.arange(1, 1 + 20 * 6, dtype=xp.uint16).reshape(1, 20, 6)
    tifffile.imwrite(tmp_path / "img_T0005.tif", volume, rowsperstrip=4, extratags=tags)
    with tifffile.TiffFile(tmp_path / "img_T0005.tif", mode="r+") as image:
        for name in ("StripOffsets", "StripByteCounts"):  # strip 2 (rows 8-11) gets offset 0 and 0 bytes
            tag = image.pages[0].tags[name]
            tag.overwrite((*tag.value[:2], 0, *tag.value[3:]))
    expected = volume.copy()
    expected[:, 8:12] = fill
    with tifffile.TiffFile(tmp_path / "img_T0005.tif") as image:
        assert xp.array_equal(image.pages[0].asarray(), expected[0])  # what a whole-page read gives

    with track_review_page.plane_reader(TiffSeries([tmp_path / "img_T0005.tif"]), 0) as read:
        assert xp.array_equal(read(range(0, 1), slice(6, 14), slice(0, 6)), expected[:, 6:14])


@pytest.mark.unit
def test_plane_reader_reads_one_volume_at_a_time_from_a_tiff_that_is_not_one_page_per_plane(tmp_path, monkeypatch):
    volume = xp.arange(4 * 16 * 16, dtype=xp.uint16).reshape(4, 16, 16)
    tifffile.imwrite(tmp_path / "img_T0005.tif", volume, volumetric=True, photometric="minisblack")
    layer = TiffSeries([tmp_path / "img_T0005.tif"])
    busy, most = [], []
    decode = TiffSeries.__getitem__

    def counted(series, key):
        busy.append(1)
        most.append(len(busy))
        time.sleep(0.05)
        try:
            return decode(series, key)
        finally:
            busy.pop()

    monkeypatch.setattr(TiffSeries, "__getitem__", counted)

    def window(_):
        with track_review_page.plane_reader(layer, 0) as read:
            return read(range(1, 3), slice(2, 9), slice(0, 5))

    with ThreadPoolExecutor(max_workers=4) as pool:
        blocks = list(pool.map(window, range(4)))

    assert all(xp.array_equal(block, volume[1:3, 2:9, 0:5]) for block in blocks) and max(most) == 1


@pytest.mark.unit
def test_plane_reader_decodes_only_the_strips_of_the_window(tmp_path, monkeypatch):
    volume = xp.arange(2 * 20 * 6, dtype=xp.uint16).reshape(2, 20, 6)
    tifffile.imwrite(tmp_path / "img_T0005.tif", volume, rowsperstrip=4)
    layer = TiffSeries([tmp_path / "img_T0005.tif"])
    monkeypatch.setattr(tifffile.TiffPage, "asarray", lambda *args, **kwargs: pytest.fail("decoded a whole plane"))

    with track_review_page.plane_reader(layer, 0) as read:
        assert xp.array_equal(read(range(0, 2), slice(9, 14), slice(0, 6)), volume[:, 9:14])
