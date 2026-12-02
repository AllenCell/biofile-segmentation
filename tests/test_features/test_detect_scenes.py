"""`_detect_scenes` against a real segmented/preprocessed tree.

This is the test that would have caught the silent-empty-features bug: `_detect_scenes`
intersects SUBDIRECTORY names under masks_dir and raw_dir, so the per-scene masks dir
the segment stage produced (flat `*_cp_masks.tif`) against the variant-level raw dir
(nested `{stem}_S{n}/`) matched nothing and returned []. `run_feature_extraction_pipeline`
then reports `num_objects=0` and `bfs2/api.py` reports success, so nothing failed loudly.

Existing coverage mocked `run_features`, so it asserted which masks_dir was passed but
never that scenes could actually be found under it.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from bfs2.cli import _resolve_features_raw_dir, _segmentation_variant_dir
from bfs2.features.batch_processor import _detect_scenes

_SCENES = ("plate_S0", "plate_S1")


@pytest.fixture
def project(tmp_path: Path) -> Path:
    """A realistic tree: masks nested per scene under the seg variant, raw likewise."""
    root = tmp_path / "project"
    for scene in _SCENES:
        masks = root / "segmented" / "Raw_Denoised_3d_flows" / scene
        masks.mkdir(parents=True)
        (masks / f"{scene}_C0_T0000_cp_masks.tif").write_bytes(b"")
        raw = root / "preprocessed" / "Raw_Denoised" / scene
        raw.mkdir(parents=True)
        (raw / f"{scene}_C0_T0000.tif").write_bytes(b"")
    return root


@pytest.mark.unit
def test_variant_level_masks_dir_finds_every_scene(project):
    masks_dir = project / "segmented" / "Raw_Denoised_3d_flows"
    raw_dir = project / "preprocessed" / "Raw_Denoised"
    assert _detect_scenes(masks_dir, raw_dir) == list(_SCENES)


@pytest.mark.unit
def test_per_scene_masks_dir_against_nested_raw_finds_nothing(project):
    """Pins the failure mode: flat masks + nested raw share no subdirectory names, and
    neither fallback branch matches (no root .tif in raw, no scene subdirs in masks)."""
    scene_masks = project / "segmented" / "Raw_Denoised_3d_flows" / "plate_S0"
    raw_dir = project / "preprocessed" / "Raw_Denoised"
    assert _detect_scenes(scene_masks, raw_dir) == []


@pytest.mark.unit
def test_narrowing_the_scene_hint_restores_scene_detection(project):
    """The exact chain that was broken: segment's per-scene artifact -> variant dir ->
    raw dir -> scenes."""
    scene_masks = project / "segmented" / "Raw_Denoised_3d_flows" / "plate_S0"

    masks_dir = _segmentation_variant_dir(project, scene_masks)
    raw_dir = _resolve_features_raw_dir(project, "", masks_dir, crop_enabled=False)

    assert _detect_scenes(masks_dir, raw_dir) == list(_SCENES)


@pytest.mark.unit
def test_flat_masks_and_flat_raw_return_the_root_sentinel(tmp_path):
    """Single-scene layouts have no subdirectories on either side; "" means "no scene
    subdirectory", not "nothing found"."""
    masks = tmp_path / "masks"
    raw = tmp_path / "raw"
    masks.mkdir()
    raw.mkdir()
    (masks / "a_cp_masks.tif").write_bytes(b"")
    (raw / "a.tif").write_bytes(b"")
    assert _detect_scenes(masks, raw) == [""]


@pytest.mark.unit
def test_scene_filter_matching_nothing_raises_instead_of_reporting_zero_objects(project, tmp_path):
    """A filelist selection that matches no scene must fail loudly, like tracking does.

    Returning a 0-object success let the batch runner write a completion checkpoint, so
    the features stage was then skipped forever on every re-run.
    """
    from bfs2.features.batch_processor import run_feature_extraction_pipeline

    masks_dir = project / "segmented" / "Raw_Denoised_3d_flows"
    raw_dir = project / "preprocessed" / "Raw_Denoised"

    with pytest.raises(ValueError, match="selected"):
        run_feature_extraction_pipeline(
            masks_dir=masks_dir,
            raw_dir=raw_dir,
            output_dir=tmp_path / "out",
            channels=["0"],
            use_gpu=False,
            params={"selected_scene_keys": ["not_a_real_scene_S9"]},
        )


@pytest.mark.unit
def test_no_scenes_at_all_raises_instead_of_reporting_zero_objects(tmp_path):
    """An unsegmented project must fail, not checkpoint the features stage as done."""
    from bfs2.features.batch_processor import run_feature_extraction_pipeline

    empty = tmp_path / "segmented" / "Raw_Denoised_3d_flows"
    empty.mkdir(parents=True)
    raw = tmp_path / "preprocessed" / "Raw_Denoised"
    raw.mkdir(parents=True)

    with pytest.raises(ValueError, match="No scenes found"):
        run_feature_extraction_pipeline(
            masks_dir=empty, raw_dir=raw, output_dir=tmp_path / "out", channels=["0"], use_gpu=False
        )


@pytest.mark.unit
def test_no_mask_matching_the_pattern_raises_instead_of_reporting_zero_objects(project, tmp_path):
    """Masks that the pattern does not match must fail, not checkpoint the stage as done.

    In dual nuclei mode the pattern once named the merged channel (C4) while segmentation
    named the masks after the nuclei channel (C0). Features enumerated 0 tasks, reported
    success with 0 objects and wrote no table, and the batch runner checkpointed it.
    """
    from bfs2.features.batch_processor import run_feature_extraction_pipeline

    masks_dir = project / "segmented" / "Raw_Denoised_3d_flows"
    compartments = [{"dir": "segmented/Raw_Denoised_3d_flows", "pattern": "*_C4_*_cp_masks*.tif", "label": "nuclei"}]

    with pytest.raises(ValueError, match=r"No 'nuclei' masks to measure: no file matches '\*_C4_\*_cp_masks\*\.tif'"):
        run_feature_extraction_pipeline(
            masks_dir=masks_dir,
            raw_dir=project / "preprocessed" / "Raw_Denoised",
            output_dir=tmp_path / "out",
            channels=["0"],
            use_gpu=False,
            params={"compartments": compartments},
        )


@pytest.mark.unit
def test_a_selected_scene_that_was_not_segmented_raises_and_names_it(project, tmp_path):
    """Discovery drops a scene with images but no masks; a selected one must not vanish with it."""
    from bfs2.features.batch_processor import run_feature_extraction_pipeline

    masks_dir = project / "segmented" / "Raw_Denoised_3d_flows"
    (masks_dir / "plate_S1" / "plate_S1_C0_T0000_cp_masks.tif").unlink()

    with pytest.raises(ValueError, match=r"1 of 2 selected scene\(s\) have no masks with images .*: plate_S1\."):
        run_feature_extraction_pipeline(
            masks_dir=masks_dir,
            raw_dir=project / "preprocessed" / "Raw_Denoised",
            output_dir=tmp_path / "out",
            channels=["0"],
            use_gpu=False,
            params={"selected_scene_keys": list(_SCENES)},
        )


@pytest.mark.unit
def test_a_scene_without_primary_masks_raises_and_names_it(project, tmp_path):
    """A scene holding only other masks must not be left out of a run checkpointed for the whole project."""
    from bfs2.features.batch_processor import run_feature_extraction_pipeline

    masks_dir = project / "segmented" / "Raw_Denoised_3d_flows"
    scene_s1 = masks_dir / "plate_S1"
    (scene_s1 / "plate_S1_C0_T0000_cp_masks.tif").rename(scene_s1 / "plate_S1_C1_T0000_cp_masks.tif")
    compartments = [{"dir": "segmented/Raw_Denoised_3d_flows", "pattern": "*_C0_*_cp_masks*.tif", "label": "nuclei"}]

    with pytest.raises(ValueError, match=r"1 of 2 scene\(s\) have no 'nuclei' mask matching .*: plate_S1\."):
        run_feature_extraction_pipeline(
            masks_dir=masks_dir,
            raw_dir=project / "preprocessed" / "Raw_Denoised",
            output_dir=tmp_path / "out",
            channels=["0"],
            use_gpu=False,
            params={"compartments": compartments},
        )


@pytest.mark.integration
def test_empty_masks_do_not_report_an_earlier_runs_table(tmp_path):
    """A rerun that measures nothing must not hand back the table an earlier run left under the same name.

    Reported as this run's output, the old table passed the batch runner's completion check, so the
    stage was checkpointed and later reruns skipped it.
    """
    np = pytest.importorskip("numpy")
    tifffile = pytest.importorskip("tifffile")
    from bfs2.features.batch_processor import run_feature_extraction_pipeline

    masks_dir = tmp_path / "segmented" / "Raw_3d_flows"
    raw_dir = tmp_path / "preprocessed" / "Raw"
    (masks_dir / "exp_S00").mkdir(parents=True)
    (raw_dir / "exp_S00").mkdir(parents=True)
    labels = np.zeros((3, 12, 12), dtype=np.uint16)
    labels[0:2, 1:5, 1:5] = 1
    labels[1:3, 7:11, 6:10] = 2
    mask_path = masks_dir / "exp_S00" / "exp_S00_C0_T0000_cp_masks.tif"
    tifffile.imwrite(mask_path, labels)
    tifffile.imwrite(raw_dir / "exp_S00" / "exp_S00_C0_T0000.tif", np.full(labels.shape, 500, dtype=np.uint16))
    params = {"basic_metrics": "voxels,int_mean", "feat_io_workers": 1, "feat_compute_workers": 1}

    def run():
        return run_feature_extraction_pipeline(
            masks_dir, raw_dir, tmp_path / "features", channels=["C0"], use_gpu=False, params=params
        )

    first = run()
    assert first["num_objects"] == 2
    assert Path(first["output_path"]).is_file()

    tifffile.imwrite(mask_path, np.zeros_like(labels))
    second = run()

    assert second["num_objects"] == 0
    assert second["output_path"] is None
    assert Path(first["output_path"]).is_file()  # left in place, just not reported


@pytest.mark.unit
def test_plate_scene_check_sees_only_the_selected_scenes(project, tmp_path, monkeypatch):
    """The site table names a scene the filelist deselected; the one scene to measure is not in it.

    Checked before the selection filter, that read as a partial match (a warning) and the run
    measured the plate before the metadata join failed at the end.
    """
    import pandas as pd

    from bfs2.features import batch_processor

    sites = pd.DataFrame({"scene_id": [_SCENES[0]], "Metadata_Plate": ["p"], "Metadata_Well": ["A01"]})
    monkeypatch.setattr(batch_processor, "_load_plate_metadata_param", lambda params: sites)
    with pytest.raises(ValueError, match="None of the 1 scenes"):
        batch_processor.run_feature_extraction_pipeline(
            masks_dir=project / "segmented" / "Raw_Denoised_3d_flows",
            raw_dir=project / "preprocessed" / "Raw_Denoised",
            output_dir=tmp_path / "out",
            channels=["0"],
            use_gpu=False,
            params={"selected_scene_keys": [_SCENES[1]], "feat_plate_metadata_csv": "sites.csv"},
        )
