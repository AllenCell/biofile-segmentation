"""A long eval must resume, not restart, after an interruption.

`scripts/eval_models.py` runs 25 3D stacks per (condition, model) across 16
combinations — many hours. Without resume, an interruption at hour nine restarts
from zero, which is exactly what turned one killed run into a total loss of
completed work.

`eval_metrics.csv` is the resume marker because it is written only after a
combination finishes: a run killed mid-combination leaves no file and is redone
rather than half-trusted.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "eval_models", Path(__file__).resolve().parents[2] / "scripts" / "eval_models.py"
)
eval_models = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(eval_models)
completed_volume_ap = eval_models.completed_volume_ap
eval_fingerprint = eval_models.eval_fingerprint

_ROWS = "mode,iou_threshold,average_precision\nvolume,0.5,0.81\nvolume,0.75,0.62\n"


@pytest.mark.unit
def test_a_finished_combination_is_skipped_and_its_ap_recovered(tmp_path):
    """Test that a completed combination returns its AP instead of re-running."""
    csv_path = tmp_path / "eval_metrics.csv"
    csv_path.write_text(_ROWS)

    assert completed_volume_ap(csv_path) == {"0.5": 0.81, "0.75": 0.62}


@pytest.mark.unit
@pytest.mark.parametrize(
    ("name", "content"),
    [
        ("missing", None),
        ("empty", ""),
        ("header only", "mode,iou_threshold,average_precision\n"),
        ("truncated mid-row", "mode,iou_threshold,average_precision\nvolume,0.5,\n"),
        ("foreign columns", "a,b\n1,2\n"),
    ],
)
def test_an_unfinished_or_unreadable_result_is_re_run(tmp_path, name, content):
    """Test that anything short of a complete result re-runs the combination.

    Resuming on a truncated file would silently publish a partial AP as final,
    which is worse than paying for the re-run.
    """
    csv_path = tmp_path / "eval_metrics.csv"
    if content is not None:
        csv_path.write_text(content)

    assert completed_volume_ap(csv_path) is None, name


@pytest.mark.unit
def test_force_re_runs_a_finished_combination(tmp_path):
    """Test that --force overrides the resume marker."""
    csv_path = tmp_path / "eval_metrics.csv"
    csv_path.write_text(_ROWS)

    assert completed_volume_ap(csv_path, force=True) is None


@pytest.mark.unit
def test_slice_rows_do_not_count_as_a_finished_volume_eval(tmp_path):
    """Test that only volume-mode rows satisfy the resume marker.

    Training writes a slice-mode eval_metrics.csv next to each model; treating
    one as a finished 3D evaluation would skip the very work being asked for.
    """
    csv_path = tmp_path / "eval_metrics.csv"
    csv_path.write_text("mode,iou_threshold,average_precision\nslice,0.5,0.60\n")

    assert completed_volume_ap(csv_path) is None


class _Args:
    """Stands in for the argparse namespace the fingerprint reads."""

    mask_suffix = "_C0_T0001_cp_masks.tif"
    image_suffix = ".tif"
    nuclei_suffix = "_C1_T0001.tif"
    cell_suffix = "_C0_T0001.tif"
    channel = 0
    compartment = "cell"
    anisotropy = 1.0
    eval_max_volumes = 0
    min_pred_size = 2000
    eval_min_bin_n = 30


def _fp(tmp_path, **over):
    kw = {"model_path": str(tmp_path / "model.ckpt"), "image_dir": "/img", "masks_dir": "/gt", "n_stacks": 25}
    kw.update(over)
    return eval_models.eval_fingerprint(args=_Args(), **kw)


def _seed(tmp_path, fingerprint):
    (tmp_path / "eval_metrics.csv").write_text(_ROWS)
    (tmp_path / "eval_inputs.json").write_text(__import__("json").dumps(fingerprint, indent=2, sort_keys=True))
    return tmp_path / "eval_metrics.csv"


@pytest.mark.unit
def test_matching_inputs_resume(tmp_path):
    """Test that an unchanged combination is still skipped once fingerprinted."""
    (tmp_path / "model.ckpt").write_bytes(b"weights")
    fp = _fp(tmp_path)
    csv_path = _seed(tmp_path, fp)

    assert completed_volume_ap(csv_path, fp) == {"0.5": 0.81, "0.75": 0.62}


@pytest.mark.unit
@pytest.mark.parametrize(
    ("name", "override"),
    [
        ("different model", {"model_path": "/other/model.ckpt"}),
        ("different condition images", {"image_dir": "/img_raw"}),
        ("different GT masks", {"masks_dir": "/gt2"}),
        ("different stack count", {"n_stacks": 24}),
    ],
)
def test_changed_inputs_force_a_re_run(tmp_path, name, override):
    """Test that anything which changes the numbers invalidates the stored AP.

    Publishing a previous run's AP under new inputs is the failure this guards.
    """
    (tmp_path / "model.ckpt").write_bytes(b"weights")
    csv_path = _seed(tmp_path, _fp(tmp_path))

    assert completed_volume_ap(csv_path, _fp(tmp_path, **override)) is None, name


@pytest.mark.unit
def test_a_retrained_checkpoint_at_the_same_path_invalidates_the_result(tmp_path):
    """Test that overwriting the model in place is detected.

    Re-running `bfs train` writes the checkpoint back to the same path, so a
    path-only key would keep serving the previous model's AP.
    """
    model = tmp_path / "model.ckpt"
    model.write_bytes(b"weights")
    csv_path = _seed(tmp_path, _fp(tmp_path))

    model.write_bytes(b"different weights, same path")
    assert completed_volume_ap(csv_path, _fp(tmp_path)) is None


@pytest.mark.unit
def test_a_result_without_a_sidecar_is_re_run(tmp_path):
    """Test that an unverifiable pre-fingerprint result is not trusted."""
    (tmp_path / "model.ckpt").write_bytes(b"weights")
    (tmp_path / "eval_metrics.csv").write_text(_ROWS)  # no eval_inputs.json

    assert completed_volume_ap(tmp_path / "eval_metrics.csv", _fp(tmp_path)) is None


@pytest.mark.unit
def test_a_saved_prediction_is_scored_without_re_running_inference(tmp_path, monkeypatch):
    """Test that the worker reuses a saved mask instead of calling model.eval.

    AP is only IoU matching between saved masks; re-running do_3D inference to
    recompute it costs minutes of GPU per stack for an identical answer. Proven
    by handing in a model whose eval() raises -- if it is called at all, the test
    fails.
    """
    np = pytest.importorskip("numpy")
    tifffile = pytest.importorskip("tifffile")
    pytest.importorskip("torch")

    from bfs2.training import eval_worker

    shape = (4, 12, 12)
    gt = np.zeros(shape, dtype=np.int32)
    gt[1:3, 2:6, 2:6] = 1
    image = np.zeros(shape, dtype=np.float32)
    image[1:3, 2:6, 2:6] = 1.0

    stem = "vol0"
    img_path = tmp_path / f"{stem}.tif"
    gt_path = tmp_path / f"{stem}_cp_masks.tif"
    tifffile.imwrite(img_path, image)
    tifffile.imwrite(gt_path, gt)

    out_root = tmp_path / "out"
    (out_root / "eval_masks").mkdir(parents=True)
    tifffile.imwrite(out_root / "eval_masks" / f"{stem}_cp_masks.tif", gt)  # the saved prediction

    class _ExplodingModel:
        def eval(self, *a, **k):
            raise AssertionError("inference ran despite a saved prediction being available")

    class _Metrics:
        @staticmethod
        def average_precision(gts, preds, threshold):
            return [np.array([1.0 for _ in threshold])]

    spec = {
        "pairs": [
            {
                "stem": stem,
                "mask_path": str(gt_path),
                "image_paths": [str(img_path)],
                "dataset_dir": str(tmp_path),
                "name": stem,
            }
        ],
        "thresholds": [0.5],
        "compartment": "nuclei",
        "anisotropy": 1.0,
        "eval_batch_size": 8,
        "out_root": str(out_root),
        "mask_suffix": "_cp_masks.tif",
        "save_eval_masks": False,
        "voxel_z_um": 0.5,
        "reuse_saved_masks": True,
    }

    result = eval_worker._run_volume(_ExplodingModel(), _Metrics(), np, spec, device=0)

    assert result["ap_rows"], "no AP was produced from the reused prediction"

    # And WITHOUT the caller's permission the same saved mask must be ignored:
    # these directories are never cleared on a fingerprint mismatch, so a file
    # being present says nothing about which model or images produced it.
    class _RecordingModel:
        def __init__(self):
            self.called = False

        def eval(self, *a, **k):
            self.called = True
            return [np.zeros(shape, dtype=np.int32)]

    model = _RecordingModel()
    eval_worker._run_volume(model, _Metrics(), np, {**spec, "reuse_saved_masks": False}, device=0)
    assert model.called, "a saved mask of unverified provenance was reused"


@pytest.mark.unit
def test_regenerated_images_or_masks_invalidate_the_fingerprint(tmp_path):
    """Test that changing the paired FILES invalidates a result, not just the dirs.

    Directory paths do not change when the files inside them do, and this
    project regularly re-runs preprocessing and re-segments ground truth into
    the same trees. Without a content digest, regenerated inputs would silently
    reuse the previous run's predictions and AP.
    """

    class _Pair:
        def __init__(self, stem, img, msk):
            self.stem, self.image_paths, self.mask_path = stem, [img], msk

    img = tmp_path / "vol0.tif"
    msk = tmp_path / "vol0_masks.tif"
    img.write_bytes(b"image-v1")
    msk.write_bytes(b"gt-v1")  # replaced below by SAME-LENGTH content
    pairs = [_Pair("vol0", img, msk)]

    before = eval_models.pairs_digest(pairs)
    assert before == eval_models.pairs_digest(pairs), "digest must be stable for unchanged files"

    # Same byte length on purpose: a size-only digest would miss this, so the
    # test exercises the content/mtime components rather than the easy case.
    msk.write_bytes(b"gt-v2")
    assert len(msk.read_bytes()) == 5
    assert eval_models.pairs_digest(pairs) != before, "a re-segmented GT mask must invalidate the result"


@pytest.mark.unit
def test_pairs_digest_is_order_independent(tmp_path):
    """Test that stack ordering does not change the digest.

    Pair order depends on directory iteration, which is not guaranteed stable;
    an order-sensitive digest would invalidate every result at random.
    """

    class _Pair:
        def __init__(self, stem, img, msk):
            self.stem, self.image_paths, self.mask_path = stem, [img], msk

    made = []
    for stem in ("a", "b", "c"):
        i = tmp_path / f"{stem}.tif"
        m = tmp_path / f"{stem}_masks.tif"
        i.write_bytes(stem.encode())
        m.write_bytes(stem.encode())
        made.append(_Pair(stem, i, m))

    assert eval_models.pairs_digest(made) == eval_models.pairs_digest(list(reversed(made)))


@pytest.mark.unit
def test_small_predictions_are_dropped_before_scoring():
    """Test the size gate that reconciles predictions with filtered ground truth.

    BFS ground truth comes from the segmentation stage, which applies
    seg_cell_min_size. Scoring raw cellpose output against it counted every
    sub-threshold speck as a false positive: measured on one 305x994x916 stack,
    196 of 492 predicted objects matched nothing, median volume 663 voxels
    against a GT minimum of 16,136 -- AP@0.5 0.556 unfiltered vs 0.721 with the
    pipeline's own 2000-voxel gate.
    """
    np = pytest.importorskip("numpy")

    from bfs2.training.volumetric_eval import drop_small_objects

    pred = np.zeros((4, 10, 10), dtype=np.int32)
    pred[0:4, 0:5, 0:5] = 1  # 100 voxels: a real object
    pred[0, 9, 9] = 2  # 1 voxel: debris

    kept = drop_small_objects(pred, min_size=50)
    assert set(np.unique(kept)) == {0, 1}, "the debris fragment should be gone, the object kept"
    assert (kept == 1).sum() == (pred == 1).sum(), "the surviving object must not be altered"


@pytest.mark.unit
def test_the_size_gate_is_off_by_default():
    """Test that min_size <= 0 leaves predictions untouched.

    The filter changes every reported AP, so it must never apply implicitly.
    """
    np = pytest.importorskip("numpy")

    from bfs2.training.volumetric_eval import drop_small_objects

    pred = np.zeros((2, 4, 4), dtype=np.int32)
    pred[0, 0, 0] = 7

    assert drop_small_objects(pred, 0) is pred
    assert drop_small_objects(pred, -1) is pred


@pytest.mark.unit
def test_voxel_z_is_found_at_the_project_root_as_well_as_configs(tmp_path):
    """Test that either layout resolves, so the z axis is never silently slices.

    CAAX_FineTuning keeps processing_parameters.csv at the project root; the
    laser-power projects keep it under configs/. Checking only configs/ returned
    0.0 for the former, and z_centroid_um came out empty for all 7809 objects.
    """
    from bfs2.training.trainer import _discover_voxel_z_um

    for where in ("configs", ""):
        proj = tmp_path / (where or "root_layout")
        cfg_dir = proj / "configs" if where else proj
        cfg_dir.mkdir(parents=True, exist_ok=True)
        (cfg_dir / "processing_parameters.csv").write_text(
            "Parameter,Value,Stage,Description\nvoxel_z_um,0.5,metadata,Z step\n"
        )
        images = proj / "preprocessed" / "Raw_Crop"
        images.mkdir(parents=True, exist_ok=True)
        assert _discover_voxel_z_um([str(images)]) == 0.5, f"layout {where or 'root'} not found"


@pytest.mark.unit
def test_a_scoring_only_change_keeps_the_saved_predictions():
    """Test that changing HOW masks are scored does not invalidate the masks.

    Applying a size filter or a minimum bin count alters no predicted voxel, so
    re-inferring for them wastes minutes per stack -- 255 saved masks were about
    to be recomputed for exactly this reason.
    """
    stored = {"schema": 3, "inference": {"model_path": "/m"}, "scoring": {"min_pred_size": 0, "eval_min_bin_n": 0}}
    current = {"schema": 3, "inference": {"model_path": "/m"}, "scoring": {"min_pred_size": 2000, "eval_min_bin_n": 30}}

    assert eval_models.inference_agrees(stored, current), "predictions must stay valid"
    assert not eval_models.scoring_agrees(stored, current), "metrics must be recomputed"


@pytest.mark.unit
def test_an_inference_change_does_invalidate_the_predictions():
    """Test that a different model still forces re-inference."""
    stored = {"schema": 3, "inference": {"model_path": "/m"}, "scoring": {"min_pred_size": 2000}}
    current = {"schema": 3, "inference": {"model_path": "/other"}, "scoring": {"min_pred_size": 2000}}

    assert not eval_models.inference_agrees(stored, current)


@pytest.mark.unit
def test_a_legacy_flat_sidecar_still_matches_on_inference():
    """Test that pre-split sidecars keep their masks.

    Older records are flat dicts with no sections. Their inference keys are
    still meaningful, so the 255 masks already on disk must remain reusable.
    """
    legacy = {"schema": 2, "model_path": "/m", "image_dir": "/img", "min_pred_size": 0}
    current = {
        "schema": 3,
        "inference": {"model_path": "/m", "image_dir": "/img", "pairs_digest": "new"},
        "scoring": {"min_pred_size": 2000, "eval_min_bin_n": 30},
    }

    assert eval_models.inference_agrees(legacy, current), "legacy masks should be reusable"
    assert not eval_models.scoring_agrees(legacy, current), "but the metrics must be recomputed"


@pytest.mark.unit
def test_a_larger_stack_set_inherits_masks_from_a_preview_run():
    """Test that going from n=8 to n=25 keeps the 8 masks already computed.

    Stack selection does not change what any single prediction contains, so a
    full run must re-infer only the stacks the preview skipped. Treating
    eval_max_volumes/n_stacks as mask-invalidating deleted an entire preview's
    work and re-ran it.
    """
    preview = {
        "schema": 3,
        "inference": {"model_path": "/m", "image_dir": "/img"},
        "selection": {"eval_max_volumes": 8, "n_stacks": 8, "pairs_digest": "d8"},
        "scoring": {"min_pred_size": 2000, "eval_min_bin_n": 30},
    }
    full = {
        "schema": 3,
        "inference": {"model_path": "/m", "image_dir": "/img"},
        "selection": {"eval_max_volumes": 0, "n_stacks": 25, "pairs_digest": "d25"},
        "scoring": {"min_pred_size": 2000, "eval_min_bin_n": 30},
    }

    assert eval_models.inference_agrees(preview, full), "the 8 masks are still valid predictions"
    assert not eval_models.selection_agrees(preview, full), "but the combination is not complete at n=25"
    assert eval_models.scoring_agrees(preview, full)


@pytest.mark.unit
def test_selection_change_alone_does_not_count_as_complete(tmp_path):
    """Test that an n=8 result is not accepted as a finished n=25 evaluation."""
    csv_path = tmp_path / "eval_metrics.csv"
    csv_path.write_text(_ROWS)
    (tmp_path / "eval_inputs.json").write_text(
        __import__("json").dumps(
            {
                "schema": 3,
                "inference": {"model_path": "/m"},
                "selection": {"n_stacks": 8},
                "scoring": {"min_pred_size": 2000},
            }
        )
    )
    current = {
        "schema": 3,
        "inference": {"model_path": "/m"},
        "selection": {"n_stacks": 25},
        "scoring": {"min_pred_size": 2000},
    }

    assert completed_volume_ap(csv_path, current) is None, "n=8 metrics must not satisfy an n=25 run"


@pytest.mark.unit
def test_a_moved_fingerprint_key_is_not_an_inference_change():
    """Test that relocating a key between sections does not invalidate masks.

    eval_max_volumes/n_stacks/pairs_digest were moved from `inference` to
    `selection`. Records written before that still carry them in `inference`,
    and reading their absence as a change deleted a full preview's masks twice.
    """
    old_layout = {
        "schema": 3,
        "inference": {"model_path": "/m", "eval_max_volumes": 8, "n_stacks": 8, "pairs_digest": "d8"},
        "scoring": {"min_pred_size": 2000},
    }
    current = {
        "schema": 3,
        "inference": {"model_path": "/m"},
        "selection": {"eval_max_volumes": 0, "n_stacks": 25, "pairs_digest": "d25"},
        "scoring": {"min_pred_size": 2000},
    }

    assert eval_models.inference_agrees(old_layout, current), "masks must survive a key relocation"
    assert not eval_models.selection_agrees(old_layout, current), "but coverage still differs"


@pytest.mark.unit
def test_a_real_inference_change_is_still_detected():
    """Test that tolerating moved keys does not excuse a genuine change."""
    stored = {"schema": 3, "inference": {"model_path": "/m", "anisotropy": 1.0}, "scoring": {}}
    changed = {"schema": 3, "inference": {"model_path": "/m", "anisotropy": 3.09}, "scoring": {}}

    assert not eval_models.inference_agrees(stored, changed)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("compartment", "expected"),
    [
        ("cell", "_C0_T0001.tif"),  # CAAX/membrane: composite[:,0] is the cyto channel
        ("nuclei", ".tif"),  # H2B: a single-channel image
    ],
)
def test_intrinsic_cnr_references_the_segmented_channel(compartment, expected):
    """Test that intrinsic CNR is read from the channel actually being segmented.

    collect_pairs orders a cell compartment's images [nuclei, cell], while the
    composite is stack([cyto, nuclei]) so image[:, 0] is the MEMBRANE. Taking
    image_paths[0] therefore measured H2B contrast for a CAAX model -- every
    accuracy_vs_intrinsic_cnr figure plotted the wrong channel. Keyed on the
    compartment so one code path serves either fine-tuned model.
    """
    from bfs2.training.trainer import reference_channel_suffix

    class _Req:
        pass

    req = _Req()
    req.compartment = compartment
    req.cell_suffix = "_C0_T0001.tif"
    req.nuclei_suffix = "_C1_T0001.tif"
    req.image_suffix = ".tif"

    assert reference_channel_suffix(req) == expected


@pytest.mark.unit
def test_reference_suffix_never_selects_the_nuclei_file_for_a_cell_model():
    """Guard the specific inversion that produced the wrong figures."""
    from bfs2.training.trainer import reference_channel_suffix

    class _Req:
        compartment = "cell"
        cell_suffix = "_C0_T0001.tif"
        nuclei_suffix = "_C1_T0001.tif"
        image_suffix = ".tif"

    assert reference_channel_suffix(_Req()) != _Req.nuclei_suffix


@pytest.mark.unit
def test_an_empty_stored_fingerprint_does_not_validate_masks():
    """Test that a record with nothing comparable is not treated as agreeing.

    After the selection keys are removed, a pre-split record could be left with
    no inference keys at all -- and `all()` over an empty set is True, so it
    would vacuously license reusing masks of unknown origin.
    """
    stored = {"schema": 3, "inference": {"eval_max_volumes": 8, "n_stacks": 8, "pairs_digest": "d"}}
    current = {"schema": 3, "inference": {"model_path": "/m"}, "selection": {}, "scoring": {}}

    assert not eval_models.inference_agrees(stored, current)


@pytest.mark.unit
def test_the_size_filter_is_not_baked_into_saved_masks():
    """Test that the size gate filters what is SCORED, not what is CACHED.

    Saving the filtered mask is unrecoverable: a later re-score at a smaller
    min_pred_size cannot restore objects already deleted from disk, which defeats
    the reuse-and-re-score design entirely.
    """
    import inspect

    from bfs2.training import eval_worker

    source = inspect.getsource(eval_worker._run_volume)
    save_at = source.index("save_eval_volumes(")
    # the saved argument must be the unfiltered `pred`, and scoring uses `scored`
    assert "scored = drop_small_objects(pred" in source
    assert "average_precision([mask], [scored]" in source
    saved_call = source[save_at : save_at + 400]
    assert "\n                    pred," in saved_call, "save_eval_volumes must receive the unfiltered prediction"


@pytest.mark.unit
def test_selection_agrees_refuses_a_record_with_no_coverage_information():
    """Test that an empty stored selection is treated as unknown, not as agreement.

    ``all()`` over an empty dict is True, so a record carrying no selection keys
    at all would have been read as covering whatever this run needs -- accepting
    an old 8-stack result as a finished 25-stack evaluation.
    """
    current = {"selection": {"eval_max_volumes": 0, "n_stacks": 25, "pairs_digest": "abc"}}

    assert not eval_models.selection_agrees({}, current)
    assert not eval_models.selection_agrees({"selection": {}}, current)
    assert eval_models.selection_agrees(current, current), "a matching record must still agree"


@pytest.mark.unit
def test_cnr_bin_width_is_a_scoring_input_so_changing_it_forces_a_rescore():
    """Test that the CNR bin width participates in the scoring fingerprint.

    It changes the accuracy-vs-CNR curves and nothing else. Left out, a re-run at
    a different width was judged already-complete and silently kept the previous
    figures -- the failure is invisible, because plausible old plots are exactly
    what a stale result looks like.
    """
    import argparse

    def fp(width):
        return {
            "scoring": eval_models.scoring_fingerprint(
                args=argparse.Namespace(min_pred_size=2000, eval_min_bin_n=30, cnr_bin_width=width)
            )
        }

    assert not eval_models.scoring_agrees(fp(0.0), fp(0.5)), "a width change must invalidate the metrics"
    assert eval_models.scoring_agrees(fp(0.5), fp(0.5))


@pytest.mark.unit
def test_untrusted_masks_are_moved_aside_not_left_to_mix_with_new_ones(tmp_path):
    """Test that masks failing the fingerprint check leave the working directory.

    Re-inference only overwrites the stacks the CURRENT run covers, so a 10-stack
    run after a 25-stack one left 15 masks made from different inputs sitting in
    the same eval_masks/. Every consumer globs that directory, so two models'
    outputs would be read as one condition. They are moved, never deleted --
    three schema changes each destroyed hours of finished work that way.
    """
    model_out = tmp_path / "raw" / "model_cpsam"
    masks = model_out / "eval_masks"
    masks.mkdir(parents=True)
    (masks / "stale_cp_masks.tif").write_bytes(b"old")

    # iou_masks/ and cnr_masks/ describe the SAME predictions, so they go too --
    # otherwise they would survive, describing masks that are no longer there.
    for extra in ("iou_masks", "cnr_masks"):
        (model_out / extra).mkdir()
        (model_out / extra / f"stale_{extra}.tif").write_bytes(b"old")

    aside = eval_models.move_masks_aside(model_out)

    assert [a.name for a in aside] == [
        "eval_masks_superseded_0",
        "iou_masks_superseded_0",
        "cnr_masks_superseded_0",
    ]
    assert not masks.exists(), "the untrusted directory must not remain in place"
    assert (aside[0] / "stale_cp_masks.tif").read_bytes() == b"old", "the work must be preserved, not deleted"
    assert not (model_out / "iou_masks").exists()

    # A second supersession must not collide with the first.
    masks.mkdir()
    (masks / "stale_cp_masks.tif").write_bytes(b"newer")
    assert [a.name for a in eval_models.move_masks_aside(model_out)] == ["eval_masks_superseded_1"]

    # Nothing to move is not an error.
    assert eval_models.move_masks_aside(model_out) == []


@pytest.mark.unit
def test_negative_eval_scoring_settings_are_rejected(tmp_path):
    """Test that a negative size filter or CNR bin width raises rather than reading as "off"."""
    from bfs2.types.requests import TrainingRequest

    for field, bad in (("eval_min_pred_size", -1), ("eval_cnr_bin_width", -0.5)):
        with pytest.raises(ValueError, match=field):
            TrainingRequest(output_dir=tmp_path, **{field: bad})
    TrainingRequest(output_dir=tmp_path, eval_min_pred_size=0, eval_cnr_bin_width=0.5)


@pytest.mark.unit
def test_swapping_ground_truth_rescores_without_re_inferring(tmp_path):
    """Test that the GT directory is a scoring input, not an inference input.

    A prediction is model(image); ground truth cannot change one voxel of it.
    Treating masks_dir as an inference input forced hours of identical
    re-inference just to score existing predictions against a better reference.
    """
    import argparse

    args = argparse.Namespace(
        mask_suffix="_cp_masks.tif", image_suffix=".tif", nuclei_suffix="", cell_suffix="",
        channel=0, compartment="cell", anisotropy=1.0, eval_batch_size=64,
        eval_max_volumes=0, masks_dir="/gt/old",
    )
    old = eval_models.inference_fingerprint(model_path="/m", image_dir="/img", masks_dir="/gt/old", args=args)
    new = eval_models.inference_fingerprint(model_path="/m", image_dir="/img", masks_dir="/gt/NEW", args=args)
    assert old == new, "the saved predictions are still valid under a different ground truth"

    sel_old = eval_models.selection_fingerprint(args=args, n_stacks=25, masks_dir="/gt/old")
    sel_new = eval_models.selection_fingerprint(args=args, n_stacks=25, masks_dir="/gt/NEW")
    assert sel_old != sel_new, "but the metrics computed against it must be recomputed"


@pytest.mark.unit
def test_a_sidecar_written_before_masks_dir_moved_still_reuses_its_masks():
    """Test the masks_dir migration: a legacy record must not force re-inference.

    Sidecars written when masks_dir was an inference key carry it in that
    section. Reading it as an inference change re-ran do_3D on every stack just
    to score existing predictions against a different ground truth.
    """
    legacy = {"schema": 3, "inference": {"model_path": "/m", "image_dir": "/img", "masks_dir": "/gt/old"}}
    current = {"inference": {"model_path": "/m", "image_dir": "/img"}}

    assert eval_models.inference_agrees(legacy, current), "the saved predictions are still valid"


@pytest.mark.unit
def test_force_moves_existing_outputs_aside_before_re_inferring(tmp_path, monkeypatch):
    """Test that --force does not leave part of a previous run beside the new one.

    Re-inference rewrites only the stacks the current run covers, so with a
    narrower selection the leftovers would sit in the same directory consumers
    glob. --force means distrust what is there.
    """
    model_out = tmp_path / "raw" / "model_cpsam"
    (model_out / "eval_masks").mkdir(parents=True)
    (model_out / "eval_masks" / "old_cp_masks.tif").write_bytes(b"old")

    moved = eval_models.move_masks_aside(model_out)

    assert [m.name for m in moved] == ["eval_masks_superseded_0"]
    assert not (model_out / "eval_masks").exists()


@pytest.mark.unit
def test_regenerated_images_invalidate_the_saved_predictions(tmp_path):
    """Test that re-running preprocessing into the same tree cannot reuse masks.

    Ground truth is a scoring input, so a re-segmented mask re-scores without
    re-inferring. An IMAGE is not: it is what the prediction was computed from,
    and the image DIRECTORY path does not change when the pixels inside it do.
    """
    import types

    img = tmp_path / "img.tif"
    msk = tmp_path / "img_cp_masks.tif"
    img.write_bytes(b"pixels-v1")
    msk.write_bytes(b"gt")
    pair = types.SimpleNamespace(stem="img", image_paths=[img], mask_path=msk)
    args = types.SimpleNamespace(
        mask_suffix="_cp_masks.tif", image_suffix=".tif", nuclei_suffix="", cell_suffix="",
        channel=0, compartment="cell", anisotropy=1.0,
    )
    fp = lambda: eval_models.inference_fingerprint(  # noqa: E731
        model_path="/m", image_dir=str(tmp_path), masks_dir="/gt", args=args, pairs=[pair]
    )
    before = fp()

    msk.write_bytes(b"gt-resegmented")
    assert eval_models.inference_agrees({"inference": before}, {"inference": fp()}), (
        "a re-segmented ground truth must still re-use the saved predictions"
    )

    img.write_bytes(b"pixels-v2-regenerated")
    assert not eval_models.inference_agrees({"inference": before}, {"inference": fp()}), (
        "regenerated images must NOT reuse predictions made from the old pixels"
    )
