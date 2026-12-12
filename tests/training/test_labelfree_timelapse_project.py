"""`bfs make_labelfree_project`: a label-free training project from a processed time-lapse position."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import fire
import numpy as np
import pytest
import tifffile

from bfs2.preprocessing.label_free_z_resample import resample_z
from bfs2.training import labelfree_timelapse_project as project_module
from bfs2.training.labelfree_noise_aug import Camera
from bfs2.training.labelfree_oversample import MITOTIC_CLASSES, resolve_predictions_csv
from bfs2.training.labelfree_project import discover_project_pairs
from bfs2.training.labelfree_seg_eval import resolve_gold_mask_path
from bfs2.training.labelfree_timelapse_project import (
    RECORD_NAME,
    division_objects,
    make_labelfree_project,
    parse_timepoints,
    resample_intensity,
    resample_labels,
)
from bfs2.training.labelfree_trainer import holdout_copy_sets

FL = "BROffsetCorrected_AttenuationCorrected_Denoised_Crop"
SCENE = "exp_S1"
CAM = Camera(offset=100.0, gain=4.0, read_noise=2.0)
SHAPE = (5, 12, 12)


def _params(root: Path, voxel_z_um: str = "1.0", extra: str = "") -> None:
    (root / "configs").mkdir(parents=True, exist_ok=True)
    (root / "configs" / "processing_parameters.csv").write_text(
        "Parameter,Value,Stage,Description\nnuclei_channel_index,1,io,N\ncyto_channel_index,0,io,C\n"
        f"bf_channel_index,3,io,BF\nchannel_count,4,io,Ch\nvoxel_z_um,{voxel_z_um},metadata,Z step\n"
        f"voxel_xy_um,0.2,metadata,XY\nanisotropy_ratio,5.0,metadata,Z/XY\n{extra}",
        encoding="utf-8",
    )


def _saved_params(project: Path) -> dict[str, str]:
    with (project / "configs" / "processing_parameters.csv").open(newline="", encoding="utf-8") as handle:
        return {r[0]: r[1] for r in csv.reader(handle)}


def _source(root: Path, timepoints=(1, 2, 3, 4), scenes=(SCENE,)) -> Path:
    """A preprocessed project: brightfield C3 in Raw_Crop, nuclear fluorescence C1 in the denoised folder."""
    _params(root)
    rng = np.random.default_rng(0)
    for scene in scenes:
        for folder, channel, level in (("Raw_Crop", 3, 9000), (FL, 1, 3000)):
            scene_dir = root / "preprocessed" / folder / scene
            scene_dir.mkdir(parents=True)
            for t in timepoints:
                stack = rng.normal(level + 100 * t, 200, SHAPE).clip(0, 65535).astype(np.uint16)
                tifffile.imwrite(str(scene_dir / f"{scene}_C{channel}_T{t:04d}.tif"), stack, photometric="minisblack")
    return root


def _entry(t: int, parent=None) -> dict:
    return {"timepoint": t, "parent_id": parent}


def _tracks(root: Path, timepoints=(1, 2, 3, 4), shape=SHAPE) -> Path:
    """A tracked position: nucleus 1 divides after T2 into 2 and 3; nucleus 4 never divides."""
    root.mkdir(parents=True)
    for t in timepoints:
        labels = np.zeros(shape, np.uint16)
        labels[1:3, 1:4, 1:4] = 1 if t <= 2 else 2
        if t > 2:
            labels[1:3, 6:9, 1:4] = 3
        labels[3:5, 8:11, 8:11] = 4
        tifffile.imwrite(str(root / f"{SCENE}_C1_T{t:04d}_tracked.tif"), labels, photometric="minisblack")
    tracks = {
        "1": [_entry(t) for t in (1, 2)],
        "2": [_entry(3, parent=1), _entry(4)],
        "3": [_entry(3, parent=1), _entry(4)],
        "4": [_entry(t) for t in timepoints],
    }
    (root / "tracking_data.json").write_text(json.dumps({"tracks": tracks}), encoding="utf-8")
    return root


def _read(path: Path) -> np.ndarray:
    return tifffile.imread(str(path))


@pytest.mark.unit
def test_parse_timepoints_reads_numbers_and_ranges():
    assert parse_timepoints("5,13-15,23") == [5, 13, 14, 15, 23]
    assert parse_timepoints("1-3") == [1, 2, 3] and parse_timepoints(" 7 ") == [7] and parse_timepoints("") == []
    for bad in ("a", "3-1", "1-x"):
        with pytest.raises(ValueError, match="timepoints"):
            parse_timepoints(bad)


@pytest.mark.unit
def test_resample_intensity_is_the_prediction_paths_resampling_in_the_stacks_dtype():
    stack = np.random.default_rng(1).integers(0, 65535, SHAPE).astype(np.uint16)
    assert resample_intensity(stack, None) is stack
    out = resample_intensity(stack, 2.0)
    assert out.dtype == np.uint16 and out.shape == (10, 12, 12)
    assert np.array_equal(out, np.clip(np.rint(resample_z(stack, 10)), 0, 65535).astype(np.uint16))
    assert resample_intensity(stack.astype(np.float32), 2.0).dtype == np.float32


@pytest.mark.unit
def test_resample_labels_invents_no_label():
    labels = np.zeros(SHAPE, np.uint16)
    labels[1:3, 2:5, 2:5], labels[3:5, 6:9, 6:9] = 7, 300
    out = resample_labels(labels, 2.0)
    assert out.shape == (10, 12, 12) and out.dtype == np.uint16
    assert set(np.unique(out)) == {0, 7, 300}  # linear resampling would write 3 or 150 between a label and 0
    assert resample_labels(labels, None) is labels


@pytest.mark.unit
def test_division_objects_are_the_mothers_last_frames_and_the_daughters_first():
    tracks = {
        "1": [_entry(t) for t in range(1, 8)],  # mother: 7 frames, divides after T7
        "2": [_entry(8, parent=1), _entry(9), _entry(10), _entry(11)],
        "3": [_entry(8, parent=1), _entry(9)],  # a daughter seen for two frames only
        "4": [_entry(1), _entry(2), _entry(4), _entry(5)],  # a gap: it continues, it does not divide
        "5": [_entry(6, parent=4)],  # one child is not a division
    }
    got = division_objects(tracks)
    assert [(i, t) for i, t, c in got if c == "metaphase"] == [(1, 4), (1, 5), (1, 6), (1, 7)]
    assert [(i, t) for i, t, c in got if c == "telophase"] == [(2, 8), (3, 8), (2, 9), (3, 9), (2, 10)]
    assert {c for _, _, c in got} <= MITOTIC_CLASSES  # the classes the trainer oversamples and centres on


@pytest.mark.unit
def test_a_child_born_in_its_parents_gap_makes_a_division_with_the_continuation():
    """The tracker closed a gap over the frame a daughter appeared in: the nucleus before the gap had two successors."""
    tracks = {"4": [_entry(1), _entry(2), _entry(4), _entry(5)], "5": [_entry(3, parent=4), _entry(4)]}
    assert division_objects(tracks) == [
        (4, 1, "metaphase"),
        (4, 2, "metaphase"),
        (5, 3, "telophase"),
        (4, 4, "telophase"),
        (5, 4, "telophase"),
        (4, 5, "telophase"),
    ]


@pytest.mark.unit
def test_division_objects_of_a_short_mother_stop_at_her_first_frame():
    tracks = {"1": [_entry(5), _entry(6)], "2": [_entry(7, parent=1)], "3": [_entry(7, parent=1)]}
    assert division_objects(tracks) == [
        (1, 5, "metaphase"),
        (1, 6, "metaphase"),
        (2, 7, "telophase"),
        (3, 7, "telophase"),
    ]


@pytest.mark.unit
def test_make_labelfree_project_writes_the_model_grid_masks_and_divisions(tmp_path):
    source, tracks = _source(tmp_path / "src"), _tracks(tmp_path / "tracked")
    out = tmp_path / "train"
    result = make_labelfree_project(
        source, out, timepoints=[2, 3], model_voxel_z_um=0.5, temporal_context=1, tracks_dir=tracks, fl_source=FL
    )
    assert (result.scene, result.timepoints, result.z_factor) == (SCENE, [2, 3], 2.0)
    assert (result.n_inputs, result.n_targets, result.n_masks, result.n_division_objects) == (4, 2, 2, 3)

    # Inputs: the targets' frames and one frame on each side; targets and masks: the asked frames only.
    bf = sorted(p.name for p in (out / "preprocessed" / "Raw_Crop" / SCENE).iterdir())
    assert bf == [f"{SCENE}_C3_T{t:04d}.tif" for t in (1, 2, 3, 4)]
    assert sorted(p.name for p in (out / "preprocessed" / FL / SCENE).iterdir()) == [
        f"{SCENE}_C1_T0002.tif",
        f"{SCENE}_C1_T0003.tif",
    ]
    for folder, channel in (("Raw_Crop", 3), (FL, 1)):
        name = f"{SCENE}_C{channel}_T0002.tif"
        native = _read(source / "preprocessed" / folder / SCENE / name)
        want = np.clip(np.rint(resample_z(native, 10)), 0, 65535).astype(np.uint16)
        assert np.array_equal(_read(out / "preprocessed" / folder / SCENE / name), want)

    # The written project is what the trainer discovers: pairs, gold masks, the division table, the new z spacing.
    pairs = discover_project_pairs(out, "nuclei", FL)
    assert [p.stem for p in pairs] == [f"{SCENE}_T0002", f"{SCENE}_T0003"]
    gold = resolve_gold_mask_path(pairs[1].target_path, out, "nuclei")
    assert gold == out / "segmented" / f"{FL}_3d_flows" / SCENE / f"{SCENE}_C1_T0003_cp_masks.tif"
    assert _read(gold).shape == (10, 12, 12) and set(np.unique(_read(gold))) == {0, 2, 3, 4}
    table = resolve_predictions_csv(out, None)
    assert table == out / "classifier_predictions" / "track_divisions" / "predictions.csv"
    with table.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [(r["object_id"], r["timepoint"], r["predicted_class"], r["scene_id"]) for r in rows] == [
        ("1", "2", "metaphase", SCENE),
        ("2", "3", "telophase", SCENE),
        ("3", "3", "telophase", SCENE),
    ]
    params = _saved_params(out)
    assert params["voxel_z_um"] == "0.5" and params["bf_channel_index"] == "3"
    assert float(params["anisotropy_ratio"]) == 2.5  # derived from the voxel size: 0.5 / 0.2 now, not the source's 5
    record = json.loads((out / RECORD_NAME).read_text(encoding="utf-8"))
    assert record["timepoints"] == [2, 3] and record["model_voxel_z_um"] == 0.5 and record["dim_factors"] == {}
    assert record["fl_folder"] == FL and b"\r" not in (out / RECORD_NAME).read_bytes()
    assert not list(out.rglob("*.partial"))


@pytest.mark.unit
def test_z_resampling_rewrites_every_z_spacing_row_and_clears_an_anisotropy_it_cannot_derive(tmp_path):
    source = _source(tmp_path / "src")
    _params(source, extra="voxel_size_z_um,1.0,metadata,legacy z\n")
    params = _saved_params(
        make_labelfree_project(source, tmp_path / "a", model_voxel_z_um=0.5, fl_source=FL).output_dir
    )
    assert (params["voxel_z_um"], params["voxel_size_z_um"]) == ("0.5", "0.5")
    source_csv = source / "configs" / "processing_parameters.csv"
    source_csv.write_text(
        source_csv.read_text(encoding="utf-8").replace("voxel_xy_um,0.2", "voxel_xy_um,"), encoding="utf-8"
    )
    params = _saved_params(
        make_labelfree_project(source, tmp_path / "b", model_voxel_z_um=0.5, fl_source=FL).output_dir
    )
    assert params["anisotropy_ratio"] == ""  # no XY size to derive it from: blank, never the source's stale 5.0


@pytest.mark.unit
def test_a_thin_stack_is_written_plane_by_plane_not_as_one_colour_page(tmp_path):
    """tifffile stores a stack of 4 or fewer planes as one RGB-style page unless told otherwise."""
    source = _source(tmp_path / "src")
    name = f"{SCENE}_C3_T0001.tif"
    thin = np.arange(2 * 12 * 12, dtype=np.uint16).reshape(2, 12, 12)
    for folder, channel in (("Raw_Crop", 3), (FL, 1)):
        path = source / "preprocessed" / folder / SCENE / f"{SCENE}_C{channel}_T0001.tif"
        tifffile.imwrite(str(path), thin, photometric="minisblack")
    make_labelfree_project(source, tmp_path / "train", timepoints=[1], model_voxel_z_um=0.5, fl_source=FL)
    with tifffile.TiffFile(str(tmp_path / "train" / "preprocessed" / "Raw_Crop" / SCENE / name)) as tif:
        assert len(tif.pages) == 4 and tif.pages[0].photometric.name == "MINISBLACK"


@pytest.mark.unit
def test_bead_alignment_markers_follow_the_target_folder(tmp_path):
    """`--use-aligned aligned` must read the written project as it reads the source."""
    from bfs2.preprocessing.channel_alignment import ALIGNED_MANIFEST, ALIGNED_SENTINEL, is_aligned_folder

    source = _source(tmp_path / "src")
    target = source / "preprocessed" / FL
    assert not is_aligned_folder(
        make_labelfree_project(source, tmp_path / "plain", fl_source=FL).output_dir / "preprocessed" / FL
    )
    (target / ALIGNED_MANIFEST).write_text(json.dumps({"aligned": True}), encoding="utf-8")
    out = make_labelfree_project(source, tmp_path / "manifest", model_voxel_z_um=0.5, fl_source=FL).output_dir
    assert is_aligned_folder(out / "preprocessed" / FL)
    assert [p.stem for p in discover_project_pairs(out, "nuclei", FL, "aligned")] == [
        f"{SCENE}_T{t:04d}" for t in (1, 2, 3, 4)
    ]
    (target / ALIGNED_MANIFEST).unlink()
    (target / SCENE / ALIGNED_SENTINEL).write_text(
        "", encoding="utf-8"
    )  # a project aligned before the manifest existed
    out = make_labelfree_project(source, tmp_path / "sentinel", fl_source=FL).output_dir
    assert is_aligned_folder(out / "preprocessed" / FL)


@pytest.mark.unit
def test_make_labelfree_project_on_the_source_grid_copies_the_stacks(tmp_path):
    source = _source(tmp_path / "src")
    result = make_labelfree_project(source, tmp_path / "train", fl_source=FL)
    assert result.z_factor is None and result.timepoints == [1, 2, 3, 4] and result.n_masks == 0
    for folder, channel in (("Raw_Crop", 3), (FL, 1)):
        rel = Path("preprocessed") / folder / SCENE / f"{SCENE}_C{channel}_T0003.tif"
        assert (tmp_path / "train" / rel).read_bytes() == (source / rel).read_bytes()
    assert (
        not (tmp_path / "train" / "segmented").exists() and not (tmp_path / "train" / "classifier_predictions").exists()
    )
    assert (tmp_path / "train" / "configs" / "processing_parameters.csv").read_text(encoding="utf-8") == (
        source / "configs" / "processing_parameters.csv"
    ).read_text(encoding="utf-8")


@pytest.mark.unit
def test_make_labelfree_project_reads_brightfield_from_the_raw_folder_after_label_free_has_run(tmp_path):
    source = _source(tmp_path / "src")
    predicted = source / "preprocessed" / "LabelFree_Crop" / SCENE
    predicted.mkdir(parents=True)
    tifffile.imwrite(str(predicted / f"{SCENE}_C4_T0001.tif"), np.ones(SHAPE, np.uint16), photometric="minisblack")
    result = make_labelfree_project(source, tmp_path / "train", timepoints=[1], fl_source=FL)
    assert result.n_inputs == 1 and (tmp_path / "train" / "preprocessed" / "Raw_Crop" / SCENE).is_dir()
    assert not (tmp_path / "train" / "preprocessed" / "LabelFree_Crop").exists()


@pytest.mark.unit
def test_a_dimmed_copy_holds_the_target_mean_and_is_fixed_by_its_seed(tmp_path):
    source = _source(tmp_path / "src")
    kw = {"timepoints": [2, 3], "model_voxel_z_um": 0.5, "fl_source": FL, "dim_to_mean": 1000.0, "camera": CAM}
    result = make_labelfree_project(source, tmp_path / "d1", dim_seed=[7, 1], **kw)
    make_labelfree_project(source, tmp_path / "d1_again", dim_seed=[7, 1], **kw)
    make_labelfree_project(source, tmp_path / "d2", dim_seed=[7, 2], **kw)
    plain = make_labelfree_project(source, tmp_path / "d0", timepoints=[2, 3], model_voxel_z_um=0.5, fl_source=FL)

    bf = Path("preprocessed") / "Raw_Crop" / SCENE / f"{SCENE}_C3_T0002.tif"
    dimmed = _read(tmp_path / "d1" / bf)
    native = _read(source / bf)
    assert dimmed.shape == (10, 12, 12) and plain.dim_factors == {}
    assert set(result.dim_factors) == {2, 3}
    assert result.dim_factors[2] == pytest.approx((1000.0 - 100.0) / (native[2].mean() - 100.0))
    assert abs(float(dimmed.mean()) - 1000.0) < 25  # shot noise of ~900 counts at 4 counts per electron: sd 60 a voxel
    assert np.array_equal(dimmed, _read(tmp_path / "d1_again" / bf))
    assert not np.array_equal(dimmed, _read(tmp_path / "d2" / bf))
    # Only the brightfield is dimmed: the copy's targets are the plain build's.
    fl = Path("preprocessed") / FL / SCENE / f"{SCENE}_C1_T0002.tif"
    assert np.array_equal(_read(tmp_path / "d1" / fl), _read(tmp_path / "d0" / fl))
    record = json.loads((tmp_path / "d1" / RECORD_NAME).read_text(encoding="utf-8"))
    assert record["camera"] == {"offset": 100.0, "gain": 4.0, "read_noise": 2.0} and record["dim_seed"] == [7, 1]

    # A dimmed copy is a held-out copy the trainer accepts for checkpoint selection.
    held_out = discover_project_pairs(tmp_path / "d0", "nuclei", FL)
    ((name, copy_pairs),) = holdout_copy_sets([tmp_path / "d1"], held_out, "nuclei", FL)
    assert name == "d1" and [p.stem for p in copy_pairs] == [p.stem for p in held_out]


@pytest.mark.unit
def test_make_labelfree_project_refuses_what_it_cannot_build(tmp_path):
    source = _source(tmp_path / "src")
    build = make_labelfree_project
    (tmp_path / "full").mkdir()
    (tmp_path / "full" / "x.txt").write_text("x", encoding="utf-8")
    with pytest.raises(FileExistsError, match="already holds files"):
        build(source, tmp_path / "full", fl_source=FL)
    with pytest.raises(ValueError, match="no brightfield and target pair at timepoint"):
        build(source, tmp_path / "a", timepoints=[3, 9], fl_source=FL)
    with pytest.raises(ValueError, match="has no frame with both channels"):
        build(source, tmp_path / "b", scene="exp_S9", fl_source=FL)
    with pytest.raises(ValueError, match="dim_to_mean needs the camera"):
        build(source, tmp_path / "c", dim_to_mean=1000.0, fl_source=FL)
    with pytest.raises(ValueError, match="dimming only removes light"):
        build(source, tmp_path / "d", dim_to_mean=50000.0, camera=CAM, fl_source=FL)
    with pytest.raises(ValueError, match="temporal_context"):
        build(source, tmp_path / "e", temporal_context=-1, fl_source=FL)
    with pytest.raises(ValueError, match="no tracking_data.json"):
        build(source, tmp_path / "f", tracks_dir=tmp_path / "nowhere", fl_source=FL)
    with pytest.raises(ValueError, match="no tracked mask for timepoint"):
        build(source, tmp_path / "g", tracks_dir=_tracks(tmp_path / "few", timepoints=(1, 2)), fl_source=FL)
    with pytest.raises(ValueError, match="not of this position's crop"):
        build(source, tmp_path / "h", tracks_dir=_tracks(tmp_path / "other", shape=(5, 10, 10)), fl_source=FL)
    strangers = _tracks(tmp_path / "strangers")
    (strangers / "tracking_data.json").write_text(
        json.dumps({"tracks": {"1": [_entry(0), _entry(1)]}}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="not of one tracking run"):  # the tracker records the mask files' _T numbers
        build(source, tmp_path / "j", tracks_dir=strangers, fl_source=FL)
    # Nothing above left a folder behind: each was refused before anything was written.
    assert sorted(p.name for p in tmp_path.iterdir() if p.is_dir() and len(p.name) == 1) == []
    with pytest.raises(ValueError, match="voxel_z_um"):  # a z spacing to resample from must be known
        _params(source, voxel_z_um="")
        build(source, tmp_path / "i", model_voxel_z_um=0.5, fl_source=FL)


@pytest.mark.unit
def test_make_labelfree_project_needs_the_position_named_when_there_are_several(tmp_path):
    source = _source(tmp_path / "src", scenes=("exp_S0", SCENE))
    with pytest.raises(ValueError, match="holds 2 positions"):
        make_labelfree_project(source, tmp_path / "a", fl_source=FL)
    assert make_labelfree_project(source, tmp_path / "b", scene=SCENE, fl_source=FL).scene == SCENE


@pytest.mark.unit
def test_a_first_frame_without_nuclei_is_simply_absent_from_the_record(tmp_path):
    source = _source(tmp_path / "src")
    tracks = _tracks(tmp_path / "tracked")
    record = json.loads((tracks / "tracking_data.json").read_text(encoding="utf-8"))
    record["tracks"] = {k: [e for e in v if e["timepoint"] > 1] for k, v in record["tracks"].items()}
    (tracks / "tracking_data.json").write_text(json.dumps(record), encoding="utf-8")
    result = make_labelfree_project(source, tmp_path / "train", tracks_dir=tracks, fl_source=FL)
    with resolve_predictions_csv(result.output_dir, None).open(newline="", encoding="utf-8") as handle:
        rows = [(r["object_id"], r["timepoint"]) for r in csv.DictReader(handle)]
    assert rows == [("1", "2"), ("2", "3"), ("3", "3"), ("2", "4"), ("3", "4")]


@pytest.mark.unit
def test_a_build_that_fails_part_way_leaves_nothing_behind(tmp_path, monkeypatch):
    """One frame too dim for the target stops the build after other frames were written: a rerun must not be refused
    for "already holds files", and a trainer must not find half a project."""
    source = _source(tmp_path / "src")
    dark = source / "preprocessed" / "Raw_Crop" / SCENE / f"{SCENE}_C3_T0003.tif"
    tifffile.imwrite(str(dark), np.full(SHAPE, 500, np.uint16), photometric="minisblack")
    out = tmp_path / "train"
    written = []
    real_write = project_module._write_stack
    monkeypatch.setattr(
        project_module, "_write_stack", lambda path, volume: (written.append(path.name), real_write(path, volume))
    )
    with pytest.raises(ValueError, match="dimming only removes light"):
        make_labelfree_project(
            source, out, model_voxel_z_um=0.5, fl_source=FL, dim_to_mean=1000.0, camera=CAM, workers=1
        )
    assert not out.exists()
    # Nothing queued behind the failed frame was written first and removed afterwards. One worker runs the frames in
    # order and the failing one stops the rest itself, so this does not depend on when the caller sees the failure.
    assert written == [f"{SCENE}_C3_T0001.tif", f"{SCENE}_C3_T0002.tif"]
    result = make_labelfree_project(source, out, timepoints=[1, 2], fl_source=FL, dim_to_mean=1000.0, camera=CAM)
    assert result.timepoints == [1, 2] and (out / RECORD_NAME).is_file()


@pytest.mark.unit
def test_a_record_that_cannot_be_written_leaves_nothing_behind(tmp_path, monkeypatch):
    """The record is the last file of a build. If it fails, the stacks before it are a part-built project too."""
    source = _source(tmp_path / "src")
    out = tmp_path / "train"
    real_write_text = Path.write_text

    def refuse_the_record(self, *args, **kwargs):
        if self.name == RECORD_NAME:
            raise OSError("no space left on device")
        return real_write_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", refuse_the_record)
    with pytest.raises(OSError, match="no space left"):
        make_labelfree_project(source, out, fl_source=FL)
    assert not out.exists()
    monkeypatch.undo()
    assert (make_labelfree_project(source, out, fl_source=FL).output_dir / RECORD_NAME).is_file()


@pytest.mark.unit
def test_make_labelfree_project_runs_through_the_bfs_console(tmp_path, capsys):
    """Fire routes only what the console class defines, and hands 2,3 over as a tuple and 2 as an int."""
    from bfs2.cli_entry import BFS2Console

    source, tracks = _source(tmp_path / "src"), _tracks(tmp_path / "tracked")
    argv = ["make_labelfree_project", str(source), str(tmp_path / "train"), f"--fl_source={FL}", "--timepoints=2,3"]
    argv += ["--model_voxel_z_um=0.5", f"--tracks_dir={tracks}"]
    assert fire.Fire(BFS2Console(), command=argv) == 0
    out = capsys.readouterr().out
    assert "2 frame(s) with a target, 2 brightfield frame(s), 2 gold mask(s), 3 division object(s)" in out
    assert "bfs train_labelfree --project-dirs" in out

    argv = ["make_labelfree_project", str(source), str(tmp_path / "dim"), f"--fl_source={FL}", "--timepoints=2"]
    argv += ["--dim_to_mean=1000", "--camera=100,4,2", "--dim_seed=20261130,1"]
    assert fire.Fire(BFS2Console(), command=argv) == 0
    record = json.loads((tmp_path / "dim" / RECORD_NAME).read_text(encoding="utf-8"))
    assert record["timepoints"] == [2] and record["dim_seed"] == [20261130, 1] and list(record["dim_factors"]) == ["2"]
