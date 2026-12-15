"""Tracking-case review: manifest, CSV, lazy volumes, validation, Fire route and the real napari dock."""

import json
import re
from pathlib import Path

import pandas as pd
import pytest
import tifffile

from bfs2.utils.xp import get_array_module
from bfs2.visualization.track_review_cases import ReviewCasesRequest, make_review_cases, review_cases
from bfs2.visualization.track_review_data import (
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
def test_review_cases_lists_divisions_and_late_parentless_tracks(tmp_path):
    path = tmp_path / "tracking_data.json"
    _run_json(
        path,
        {
            1: [(100, None, [], 800.0), (101, None, [2, 3], 820.0)],  # divides; starts in the first frame
            2: [(102, 1, [], 400.0)],
            3: [(102, 1, [], 410.0)],
            4: [(101, None, [], 55.5), (102, None, [], 60.0)],  # starts late without a parent
            5: [(100, None, [6, 50], None), (101, None, [], None), (102, None, [], None)],  # runs on past its split
            6: [(101, 5, [], None)],
            7: [(102, 99, [], 70.0)],  # its parent is not in the run
            8: [],
        },
    )
    mask_at = {t: tmp_path / f"run/S0/img_T{t:04d}_tracked.tif" for t in TIMES}

    rows = review_cases(path, mask_at, "BFS")

    assert [row["case_id"] for row in rows] == [
        "T101:parent5:children6",
        "T102:parent1:children2,3",
        "T101:unlinked4",
        "T102:unlinked7",
    ]
    one_daughter, division, late, orphan = rows
    assert (division["case_type"], division["timepoint"], division["track_ids"]) == ("division_candidate", 101, "1 2 3")
    assert (division["z"], division["y"], division["x"], division["tracker"]) == (1.0, 2.0, 2.0, "BFS")
    assert division["open_mask"] == str(mask_at[101]) and division["compare_with"] == mask_at[102].name
    assert division["evidence"] == "mother 820.0 um3 at T101; daughters 400.0 um3, 410.0 um3 at T102"
    # Track 5 is shown where it divides (T100), not in its last frame, and the missing child 50 is dropped.
    assert (one_daughter["timepoint"], one_daughter["track_ids"]) == (100, "5 6")
    assert "the only daughter recorded, unknown volume at T101" in one_daughter["evidence"]
    assert (late["case_type"], late["track_ids"], late["compare_with"]) == ("new_id_without_parent", "4", "")
    assert late["evidence"] == "55.5 um3 in its first frame; the track is 2 frames long"
    assert (orphan["timepoint"], orphan["track_ids"]) == (102, "7")


@pytest.mark.unit
def test_make_review_cases_writes_a_sheet_and_manifest_that_validate(tracking_run):
    result = make_review_cases(_cases_request(tracking_run))

    review = (tracking_run / "review").resolve()
    assert (result.manifest, result.cases_file) == (review / "review.json", review / "cases.csv")
    assert (result.cases, result.divisions, result.parentless) == (2, 1, 1)
    manifest = json.loads(result.manifest.read_text(encoding="utf-8"))
    assert manifest == {
        "cases": "cases.csv",
        "voxel_z_um": 0.5,
        "voxel_xy_um": 0.25,
        "image": {"path": (tracking_run / "preprocessed/S0").resolve().as_posix(), "pattern": "*_C1_T*.tif"},
        "trackers": {"BFS": {"masks": (tracking_run / "tracked/S0").resolve().as_posix()}},
    }
    sheet = pd.read_csv(result.cases_file, dtype=str, keep_default_na=False)
    assert list(sheet["case_id"]) == ["T102:parent1:children2,3", "T101:unlinked4"]
    assert list(sheet["compare_with"]) == ["img_C1_T0102_tracked.tif", ""]
    checked = validate_review(TrackReviewRequest(result.manifest))
    assert (checked.cases, checked.frames) == (2, 3)
    assert load_review(load_manifest(result.manifest)).warnings == []


@pytest.mark.unit
def test_make_review_cases_never_overwrites_a_sheet_or_manifest(tracking_run):
    review = tracking_run / "review"
    review.mkdir()
    for name in ("cases.csv", "review.json"):
        (review / name).write_text("verdicts", encoding="utf-8")
        with pytest.raises(FileExistsError, match="may hold review verdicts"):
            make_review_cases(_cases_request(tracking_run))
        assert (review / name).read_text(encoding="utf-8") == "verdicts"
        (review / name).unlink()
    assert not list(review.iterdir())


@pytest.mark.unit
@pytest.mark.parametrize("name", ["cases.csv", "review.json"])
def test_make_review_cases_keeps_a_file_that_appears_while_it_runs(tracking_run, monkeypatch, name):
    """A second run that passed every earlier check must still not replace or remove the first run's file."""
    from bfs2.visualization import track_review_cases

    review = tracking_run / "review"

    def rows_after_the_other_run_wrote(*args, **kwargs):
        review.mkdir()
        (review / name).write_text("verdicts", encoding="utf-8")
        return review_cases(*args, **kwargs)

    monkeypatch.setattr(track_review_cases, "review_cases", rows_after_the_other_run_wrote)

    with pytest.raises(FileExistsError, match="may hold review verdicts"):
        make_review_cases(_cases_request(tracking_run))

    assert {path.name: path.read_text(encoding="utf-8") for path in review.iterdir()} == {name: "verdicts"}


@pytest.mark.unit
def test_make_review_cases_names_a_folder_without_tracking_json_and_a_run_without_cases(tracking_run):
    with pytest.raises(FileNotFoundError, match="No tracking_data.json"):
        make_review_cases(_cases_request(tracking_run, masks=tracking_run / "preprocessed/S0"))
    _run_json(tracking_run / "tracked/S0/tracking_data.json", {1: [(100, None, [], 800.0), (101, None, [], 820.0)]})
    with pytest.raises(ValueError, match="nothing to review"):
        make_review_cases(_cases_request(tracking_run))
    assert not (tracking_run / "review").exists()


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
    assert "2 review cases (1 recorded divisions, 1 tracks that start without a parent)" in printed
    manifest = tracking_run / "my review/review.json"
    assert f'bfs review-tracks "{manifest.resolve()}"' in printed  # quoted: the folder name has a space
    assert fire.Fire(BFS2Console(), command=["review-tracks", str(manifest), "--validate"]) == 0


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
