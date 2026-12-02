"""Locating what a re-segmentation reads, and writing what it produced.

All CPU: the path arithmetic and the write are the halves that can be tested
without cellpose or a GPU, and they are also where a mistake is permanent —
writing to the wrong place, or over the original.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from bfs2.segmentation.reseg_review import (
    ResegProposal,
    ResegTarget,
    approve_resegmentation,
    describe_proposal,
    resolve_reseg_target,
)
from bfs2.segmentation.reseg_settings import ResegSettings, RoleSettings

VARIANT = "FixedOffsetCorrected_Denoised_Crop_3d_flows"


def _project(tmp_path, scene="P1", timepoint=7, with_volume=True):
    mask_dir = tmp_path / "segmented" / VARIANT / scene
    mask_dir.mkdir(parents=True)
    (mask_dir / f"scene_T{timepoint:04d}_cp_masks.tif").write_bytes(b"")
    if with_volume:
        volume_dir = tmp_path / "preprocessed" / "FixedOffsetCorrected_Denoised_Crop" / scene
        volume_dir.mkdir(parents=True)
        (volume_dir / f"scene_T{timepoint:04d}.tif").write_bytes(b"")
    return tmp_path


def _proposal(tmp_path, n_split=1, new_ids=(11, 12)):
    original = np.zeros((2, 4, 4), dtype=np.uint16)
    original[0, 1:3, 1:3] = 5
    corrected = original.copy()
    corrected[0, 1, 1:3] = 11
    corrected[0, 2, 1:3] = 12
    target = ResegTarget(
        scene="P1",
        timepoint=7,
        label_id=5,
        mask_path=tmp_path / "in.tif",
        volume_path=tmp_path / "vol.tif",
        output_path=tmp_path / "out" / "scene_T0007_cp_masks.tif",
    )
    return ResegProposal(
        target=target,
        original=original,
        corrected=corrected,
        n_split=n_split,
        new_ids=list(new_ids),
        settings=ResegSettings(),
    )


@pytest.mark.unit
class TestResolveTarget:
    def test_it_finds_the_mask_and_its_matching_volume(self, tmp_path):
        target = resolve_reseg_target(_project(tmp_path), VARIANT, "P1", 7, object_id=5)
        assert target is not None
        assert target.mask_path.name == "scene_T0007_cp_masks.tif"
        assert target.volume_path.name == "scene_T0007.tif"

    def test_the_intensity_variant_drops_the_flow_suffix(self, tmp_path):
        """segmented/<v>_3d_flows pairs with preprocessed/<v>."""
        target = resolve_reseg_target(_project(tmp_path), VARIANT, "P1", 7, object_id=5)
        assert target.volume_path.parent.parent.name == "FixedOffsetCorrected_Denoised_Crop"

    def test_the_output_is_the_mergecorrected_sibling_keeping_the_name(self, tmp_path):
        """Same convention as the batch path, so both write one consistent tree."""
        target = resolve_reseg_target(_project(tmp_path), VARIANT, "P1", 7, object_id=5)
        assert target.output_path.parent.name == "P1"  # scene folder is kept
        assert target.output_path.parent.parent.name == f"{VARIANT}_mergecorrected"
        assert target.output_path.name == target.mask_path.name
        assert target.output_path != target.mask_path

    def test_a_missing_volume_returns_none_rather_than_guessing(self, tmp_path):
        """A nearby file would re-segment the wrong timepoint."""
        assert resolve_reseg_target(_project(tmp_path, with_volume=False), VARIANT, "P1", 7, object_id=5) is None

    def test_a_missing_timepoint_returns_none(self, tmp_path):
        assert resolve_reseg_target(_project(tmp_path), VARIANT, "P1", 99, object_id=5) is None

    def test_a_missing_scene_returns_none(self, tmp_path):
        assert resolve_reseg_target(_project(tmp_path), VARIANT, "P9", 7, object_id=5) is None

    def test_the_timepoint_is_matched_on_the_padded_token(self, tmp_path):
        """T0007 must not match T0070 or T0017."""
        root = _project(tmp_path)
        mask_dir = root / "segmented" / VARIANT / "P1"
        (mask_dir / "scene_T0070_cp_masks.tif").write_bytes(b"")
        target = resolve_reseg_target(root, VARIANT, "P1", 7, object_id=5)
        assert target.mask_path.name == "scene_T0007_cp_masks.tif"


@pytest.mark.unit
class TestApprove:
    def test_it_writes_the_corrected_mask(self, tmp_path):
        import tifffile

        proposal = _proposal(tmp_path)
        written = approve_resegmentation(proposal)

        assert written == proposal.target.output_path
        assert written.exists()
        stored = tifffile.imread(str(written))
        assert set(np.unique(stored)) == {0, 11, 12}

    def test_it_writes_uint16(self, tmp_path):
        import tifffile

        written = approve_resegmentation(_proposal(tmp_path))
        assert tifffile.imread(str(written)).dtype == np.uint16

    def test_it_creates_the_output_directory(self, tmp_path):
        proposal = _proposal(tmp_path)
        assert not proposal.target.output_path.parent.exists()
        approve_resegmentation(proposal)
        assert proposal.target.output_path.parent.is_dir()

    def test_it_never_touches_the_original(self, tmp_path):
        """The run's masks stay exactly as segmentation left them."""
        proposal = _proposal(tmp_path)
        proposal.target.mask_path.write_bytes(b"original")
        approve_resegmentation(proposal)
        assert proposal.target.mask_path.read_bytes() == b"original"

    def test_a_failed_proposal_is_refused_rather_than_written(self, tmp_path):
        """A zero-split result is a failure to report, not a mask to save."""
        proposal = _proposal(tmp_path, n_split=0, new_ids=())
        with pytest.raises(ValueError, match="no split"):
            approve_resegmentation(proposal)
        assert not proposal.target.output_path.exists()

    def test_a_split_count_without_ids_is_also_refused(self, tmp_path):
        proposal = _proposal(tmp_path, n_split=1, new_ids=())
        with pytest.raises(ValueError, match="no split"):
            approve_resegmentation(proposal)


@pytest.mark.unit
class TestDescribeProposal:
    def test_a_success_names_the_new_ids(self, tmp_path):
        assert "11, 12" in describe_proposal(_proposal(tmp_path))

    def test_a_failure_says_what_to_change(self, tmp_path):
        """A no-op must never read as a clean result."""
        text = describe_proposal(_proposal(tmp_path, n_split=0, new_ids=()))
        assert "did not split" in text
        assert "cellprob_threshold" in text


@pytest.mark.unit
class TestEvalKwargsPlumbing:
    """The settings panel is pointless if the values never reach cellpose."""

    def test_correct_merged_mask_forwards_eval_kwargs(self, monkeypatch):
        from bfs2.segmentation import cellpose_wrapper, merge_resegmentation, percentile_stretch
        from bfs2.segmentation.tracker_merge_correction import correct_merged_mask

        mask = np.zeros((2, 6, 6), dtype=np.int32)
        mask[0, 1:4, 1:4] = 5
        volume = np.zeros((2, 6, 6), dtype=np.float32)
        seen: dict = {}

        monkeypatch.setattr(
            merge_resegmentation,
            "create_merged_nucleus_crop_gpu",
            lambda *a, **k: (np.zeros((2, 3, 3), dtype=np.float32), None, (0, 1, 1, 2, 4, 4)),
        )
        monkeypatch.setattr(percentile_stretch, "preprocess_merged_nucleus_crop", lambda crop, **k: crop)

        def fake_eval(model, crop, **kwargs):
            seen.update(kwargs)
            return np.ones((2, 3, 3), dtype=np.int32), None, None

        monkeypatch.setattr(cellpose_wrapper, "eval_3d_flows_for_resegmentation", fake_eval)
        monkeypatch.setattr(
            merge_resegmentation,
            "integrate_resegmented_results_gpu",
            lambda m, *a, **k: (m, [11, 12]),
        )

        settings = ResegSettings(
            nuclei=RoleSettings(
                flow_threshold=0.4,
                cellprob_threshold=-2.0,
                min_size=250,
                flow3d_smooth_z=0.5,
                flow3d_smooth_xy=0.5,
            )
        )
        _corrected, n_split, new_ids = correct_merged_mask(
            mask,
            volume,
            [5],
            model=object(),
            anisotropy=3.0,
            eval_kwargs=settings.eval_kwargs(),
        )

        assert seen["flow_threshold"] == 0.4
        assert seen["cellprob_threshold"] == -2.0
        assert seen["min_size"] == 250
        assert seen["flow3D_smooth"] == 0.5
        assert n_split == 1 and new_ids == [11, 12]

    def test_a_label_absent_from_the_mask_is_skipped_not_crashed(self, monkeypatch):
        from bfs2.segmentation.tracker_merge_correction import correct_merged_mask

        mask = np.zeros((2, 4, 4), dtype=np.int32)
        _corrected, n_split, new_ids = correct_merged_mask(
            mask, np.zeros((2, 4, 4), dtype=np.float32), [42], model=object(), anisotropy=3.0
        )
        assert n_split == 0 and new_ids == []

    def test_a_mask_and_volume_of_different_shapes_raises(self):
        from bfs2.segmentation.tracker_merge_correction import correct_merged_mask

        with pytest.raises(ValueError, match="coordinate space"):
            correct_merged_mask(
                np.zeros((2, 4, 4), dtype=np.int32),
                np.zeros((2, 8, 8), dtype=np.float32),
                [1],
                model=object(),
                anisotropy=3.0,
            )


@pytest.mark.unit
class TestMergeScoresAroundASplit:
    """Merge-detection scores before and after, so the detector's thresholds
    can be tuned against false positives rather than guessed at."""

    def _settings(self):
        return ResegSettings()

    def _target(self):
        return ResegTarget("P1", 1, 7, Path("m.tif"), Path("v.tif"), Path("o.tif"))

    def test_the_thresholds_come_from_the_same_csv_keys_the_detector_uses(self):
        """A score shown here has to mean what it means in the segment step."""
        settings = ResegSettings.from_params(
            {
                "seg_merged_volume_threshold": "3.5",
                "seg_merged_z_peak_threshold": "4",
                "seg_merged_score_threshold": "0.75",
            }
        )
        assert settings.merged_volume_threshold == 3.5
        assert settings.merged_z_peak_threshold == 4
        assert settings.merged_score_threshold == 0.75

    def test_it_asks_the_detector_to_report_what_it_scored_not_only_what_it_flagged(self, monkeypatch):
        """A near-miss score is the one that tells you a threshold is too tight."""
        from bfs2.segmentation import merge_detection, reseg_review

        seen: dict = {}

        def fake_detect(volume, mask, **kwargs):
            seen.update(kwargs)
            return [{"obj_id": 7, "merge_score": 0.31, "normalized_volume": 1.9, "is_merged": False, "z_stats": {}}]

        monkeypatch.setattr(merge_detection, "detect_merged_nuclei_gpu", fake_detect)
        out = reseg_review.merge_scores(np.zeros((2, 2, 2)), np.zeros((2, 2, 2)), [7], self._settings())

        assert seen["report_all"] is True
        assert out[7]["merge_score"] == 0.31

    def test_a_missing_gpu_stack_costs_the_scores_not_the_split(self, monkeypatch):
        from bfs2.segmentation import merge_detection, reseg_review

        def boom(*_a, **_k):
            raise ImportError("No module named 'cupy'")

        monkeypatch.setattr(merge_detection, "detect_merged_nuclei_gpu", boom)
        assert reseg_review.merge_scores(np.zeros((2, 2, 2)), np.zeros((2, 2, 2)), [7], self._settings()) == {}

    def test_no_ids_asks_the_detector_nothing(self, monkeypatch):
        from bfs2.segmentation import merge_detection, reseg_review

        monkeypatch.setattr(
            merge_detection,
            "detect_merged_nuclei_gpu",
            lambda *_a, **_k: pytest.fail("detection should not run for an empty id list"),
        )
        assert reseg_review.merge_scores(np.zeros((2, 2, 2)), np.zeros((2, 2, 2)), [], self._settings()) == {}

    def test_the_summary_names_fragments_that_are_still_flagged(self):
        """A split whose fragments still score as merged means the RULE is wrong."""
        from bfs2.segmentation.reseg_review import describe_merge_scores

        proposal = ResegProposal(
            target=self._target(),
            original=np.zeros((2, 2, 2)),
            corrected=np.zeros((2, 2, 2)),
            n_split=1,
            new_ids=[7, 12],
            settings=self._settings(),
            score_before={
                "merge_score": 0.82,
                "normalized_volume": 2.4,
                "z_stats": {"peak_count": 3},
                "is_merged": True,
            },
            scores_after={
                7: {"merge_score": 0.2, "is_merged": False},
                12: {"merge_score": 0.71, "is_merged": True},
            },
        )
        text = describe_merge_scores(proposal)
        assert "0.82" in text
        assert "12:0.71*" in text, "a still-merged fragment must be marked"
        assert "7:0.20" in text

    def test_an_object_that_was_never_a_candidate_says_so(self):
        """Absent must not read as a score of zero."""
        from bfs2.segmentation.reseg_review import describe_merge_scores

        proposal = ResegProposal(
            target=self._target(),
            original=np.zeros((2, 2, 2)),
            corrected=np.zeros((2, 2, 2)),
            n_split=1,
            new_ids=[7],
            settings=self._settings(),
            score_before={},
            scores_after={7: {"merge_score": 0.1, "is_merged": False}},
        )
        assert "not a detection candidate" in describe_merge_scores(proposal)


@pytest.mark.unit
class TestRoleAwareResolution:
    """Nuclei and cell masks share a directory and a suffix.

    They differ only by the `_C<n>_` token, so a resolution that ignores it
    returns whichever sorts first -- the cell mask -- no matter which model is
    about to split it, and says nothing.
    """

    def _project(self, tmp_path):
        scene = "S0"
        masks = tmp_path / "segmented" / VARIANT / scene
        volumes = tmp_path / "preprocessed" / "FixedOffsetCorrected_Denoised_Crop" / scene
        masks.mkdir(parents=True)
        volumes.mkdir(parents=True)
        for channel in (0, 1):
            (masks / f"exp_S0_C{channel}_T0001_cp_masks.tif").write_bytes(b"")
            (volumes / f"exp_S0_C{channel}_T0001.tif").write_bytes(b"")
        configs = tmp_path / "configs"
        configs.mkdir()
        configs.joinpath("processing_parameters.csv").write_text(
            "Parameter,Value,Stage,Description\n"
            "seg_nuclei_channel_index,1,segmentation,x\n"
            "cyto_channel_index,0,segmentation,x\n",
            encoding="utf-8",
        )
        return tmp_path

    def test_the_nuclei_role_resolves_the_nuclei_channel(self, tmp_path):
        target = resolve_reseg_target(self._project(tmp_path), VARIANT, "S0", 1, 7, role="nuclei")
        assert target is not None
        assert "_C1_" in target.mask_path.name
        assert "_C1_" in target.volume_path.name

    def test_the_cell_role_resolves_the_other_channel(self, tmp_path):
        target = resolve_reseg_target(self._project(tmp_path), VARIANT, "S0", 1, 7, role="cell")
        assert target is not None
        assert "_C0_" in target.mask_path.name

    def test_the_role_is_recorded_on_the_target(self, tmp_path):
        target = resolve_reseg_target(self._project(tmp_path), VARIANT, "S0", 1, 7, role="cell")
        assert target.role == "cell"

    def test_the_output_keeps_the_resolved_file_s_own_name(self, tmp_path):
        """Writing the nuclei correction under the cell mask's name would
        overwrite the wrong compartment on the next approve."""
        target = resolve_reseg_target(self._project(tmp_path), VARIANT, "S0", 1, 7, role="nuclei")
        assert target.output_path.name == target.mask_path.name
        assert "_mergecorrected" in str(target.output_path)


@pytest.mark.unit
class TestTheSegmentStepUsesTheTunedSettings:
    """The seg_reseg_* keys existed and the pipeline ignored all but batch_size.

    A reviewer who found settings that split an object and wrote them to the
    CSV got the eval function's own defaults on the next run.
    """

    def test_the_orchestrator_passes_the_reseg_eval_settings(self):
        import inspect

        from bfs2.segmentation import orchestrator

        source = inspect.getsource(orchestrator._run_merge_detection_and_resegmentation)
        assert "**(reseg_eval_kwargs or {})" in source, (
            "the eval call must forward the seg_reseg_* settings, or tuning them does nothing"
        )

    def test_it_reads_them_through_the_same_settings_class_the_gui_uses(self):
        """Two readers of one CSV key is how they come to disagree."""
        import inspect

        from bfs2.segmentation import orchestrator

        source = inspect.getsource(orchestrator.run_segmentation)
        assert "ResegSettings.from_params(params).eval_kwargs()" in source

    def test_every_reseg_key_reaches_the_eval_call(self):
        kwargs = ResegSettings.from_params(
            {
                "seg_reseg_flow_threshold": "0.6",
                "seg_reseg_cellprob_threshold": "-2.5",
                "seg_reseg_min_size": "250",
                "seg_reseg_flow3d_smooth": "0.75",
            }
        ).eval_kwargs()
        assert kwargs == {
            "flow_threshold": 0.6,
            "cellprob_threshold": -2.5,
            "min_size": 250,
            "flow3D_smooth": 0.75,
            "niter": 0,
            "normalize": True,
        }

    def test_detected_but_never_split_is_reported_as_a_warning(self):
        """Every layer below returns empty from an except that also catches a
        missing CuPy, so this is indistinguishable from success unless said."""
        import inspect

        from bfs2.segmentation import orchestrator

        source = inspect.getsource(orchestrator._run_merge_detection_and_resegmentation)
        assert "none were split" in source
        assert "n_crop_failed" in source, "a silently skipped crop must still be counted"


@pytest.mark.unit
class TestCropPairHarmonisation:
    """Reconciling the split nuclei against the split cells.

    The danger here is not subtle: harmonize_nuclei_cell_masks_fast renumbers
    objects, and ensure_sequential=True renumbers EVERY object in the volume.
    The annotation set is keyed on object_id, so a whole-volume relabel would
    silently repoint every annotation at a different cell.
    """

    def _masks(self):
        nuclei = np.zeros((4, 12, 12), dtype=np.int32)
        cells = np.zeros((4, 12, 12), dtype=np.int32)
        nuclei[1:3, 2:5, 2:5] = 7
        cells[1:3, 2:6, 2:6] = 7
        # A neighbour well outside the box, whose ids must survive untouched.
        nuclei[1:3, 9:11, 9:11] = 41
        cells[1:3, 9:11, 9:11] = 41
        return nuclei, cells

    def test_it_never_asks_for_a_whole_volume_relabel(self, monkeypatch):
        from bfs2.segmentation import orchestrator, reseg_review

        seen: dict = {}

        def fake_harmonize(n, c, **kwargs):
            seen.update(kwargs)
            return n, c

        monkeypatch.setattr(orchestrator, "harmonize_nuclei_cell_masks_fast", fake_harmonize)
        nuclei, cells = self._masks()
        reseg_review.harmonize_crop_pair(nuclei, cells, (1, 2, 2, 3, 5, 5), ResegSettings())

        assert seen["ensure_sequential"] is False, (
            "ensure_sequential=True renumbers every object in the volume and would "
            "repoint every annotation in the timepoint"
        )

    def test_only_the_box_is_handed_to_the_harmoniser(self, monkeypatch):
        from bfs2.segmentation import orchestrator, reseg_review

        shapes: list = []

        def fake_harmonize(n, c, **_kwargs):
            shapes.append(n.shape)
            return n, c

        monkeypatch.setattr(orchestrator, "harmonize_nuclei_cell_masks_fast", fake_harmonize)
        nuclei, cells = self._masks()
        reseg_review.harmonize_crop_pair(nuclei, cells, (1, 2, 2, 3, 5, 5), ResegSettings())
        assert shapes == [(2, 3, 3)]

    def test_objects_outside_the_box_are_untouched(self, monkeypatch):
        """The neighbour is what a whole-volume relabel would have renumbered."""
        from bfs2.segmentation import orchestrator, reseg_review

        def fake_harmonize(n, c, **_kwargs):
            return np.full_like(n, 99), np.full_like(c, 99)

        monkeypatch.setattr(orchestrator, "harmonize_nuclei_cell_masks_fast", fake_harmonize)
        nuclei, cells = self._masks()
        out_n, out_c, changed = reseg_review.harmonize_crop_pair(nuclei, cells, (1, 2, 2, 3, 5, 5), ResegSettings())

        assert set(np.unique(out_n[1:3, 9:11, 9:11])) == {41}
        assert set(np.unique(out_c[1:3, 9:11, 9:11])) == {41}
        assert changed > 0

    def test_it_passes_the_configured_modes_through(self, monkeypatch):
        from bfs2.segmentation import orchestrator, reseg_review

        seen: dict = {}
        monkeypatch.setattr(
            orchestrator,
            "harmonize_nuclei_cell_masks_fast",
            lambda n, c, **kwargs: (seen.update(kwargs), (n, c))[1],
        )
        nuclei, cells = self._masks()
        settings = ResegSettings(relabel_mode="nuclei_by_cell", boundary_mode="dilate", keep_unmatched=True)
        reseg_review.harmonize_crop_pair(nuclei, cells, (1, 2, 2, 3, 5, 5), settings)

        assert seen["relabel_mode"] == "nuclei_by_cell"
        assert seen["boundary_mode"] == "dilate"
        assert seen["keep_unmatched"] is True

    def test_a_widened_crop_is_not_wrapped_into_the_callers_dtype(self):
        """keep_unmatched can allocate an id above what the caller's dtype holds.
        numpy slice assignment casts unsafely, so writing the widened crop back into
        a uint16 array silently deletes the cell that wrapped to 0 and collides the
        rest with ids 1..n. The output must be promoted instead.
        """
        from bfs2.segmentation import reseg_review

        nuclei = np.zeros((4, 12, 12), dtype=np.uint16)
        cells = np.zeros((4, 12, 12), dtype=np.uint16)
        nuclei[1:3, 2:5, 2:5] = 65535
        cells[1:3, 2:5, 2:5] = 7
        # An unmatched cell inside the box: it is allocated 65535 + 1.
        cells[1:3, 6:8, 6:8] = 8
        # A neighbour outside the box, whose ids must survive untouched.
        nuclei[1:3, 10:12, 10:12] = 41
        cells[1:3, 10:12, 10:12] = 41

        out_nuclei, out_cells, _changed = reseg_review.harmonize_crop_pair(
            nuclei,
            cells,
            (1, 0, 0, 3, 10, 10),
            ResegSettings(relabel_mode="cell_by_nuclei", boundary_mode="none", keep_unmatched=True),
        )

        assert int(out_cells[1, 7, 7]) == 65536, "the unmatched cell must keep its allocated id, not wrap to 0"
        assert int(np.count_nonzero(out_cells)) == int(np.count_nonzero(cells)), "no cell voxel may be lost"
        assert set(np.unique(out_cells[1:3, 10:12, 10:12]).tolist()) == {41}
        assert set(np.unique(out_nuclei[1:3, 10:12, 10:12]).tolist()) == {41}


@pytest.mark.unit
class TestBothRolesProposal:
    """Re-segmenting nuclei and cells together."""

    def _targets(self):
        return {
            "nuclei": ResegTarget("P1", 1, 7, Path("n.tif"), Path("nv.tif"), Path("no.tif"), role="nuclei"),
            "cell": ResegTarget("P1", 1, 7, Path("c.tif"), Path("cv.tif"), Path("co.tif"), role="cell"),
        }

    def _stub(self, monkeypatch, roles_seen):
        from bfs2.segmentation import reseg_review

        def fake_propose(target, settings, model, **_kw):
            roles_seen.append(target.role)
            return ResegProposal(
                target=target,
                original=np.zeros((2, 2, 2), dtype=np.int32),
                corrected=np.zeros((2, 2, 2), dtype=np.int32),
                n_split=1,
                new_ids=[12],
                settings=settings,
            )

        monkeypatch.setattr(reseg_review, "propose_resegmentation", fake_propose)

    def test_it_proposes_each_requested_role(self, monkeypatch):
        from bfs2.segmentation import reseg_review

        seen: list = []
        self._stub(monkeypatch, seen)
        settings = ResegSettings(roles=("nuclei", "cell"))
        out = reseg_review.propose_resegmentation_pair(
            self._targets(), settings, {"nuclei": object(), "cell": object()}, anisotropy=3.0
        )
        assert sorted(out) == ["cell", "nuclei"]
        assert sorted(seen) == ["cell", "nuclei"]

    def test_a_missing_model_skips_that_role_rather_than_substituting(self, monkeypatch):
        """Splitting a cell crop with the nuclei model would look like it worked."""
        from bfs2.segmentation import reseg_review

        seen: list = []
        self._stub(monkeypatch, seen)
        settings = ResegSettings(roles=("nuclei", "cell"))
        out = reseg_review.propose_resegmentation_pair(self._targets(), settings, {"nuclei": object()}, anisotropy=3.0)
        assert sorted(out) == ["nuclei"]

    def test_harmonisation_needs_both_roles(self, monkeypatch):
        from bfs2.segmentation import reseg_review

        seen: list = []
        self._stub(monkeypatch, seen)
        called: list = []
        monkeypatch.setattr(reseg_review, "harmonize_crop_pair", lambda *a, **k: called.append(1) or (a[0], a[1], 0))
        settings = ResegSettings(roles=("nuclei",), harmonize=True)
        reseg_review.propose_resegmentation_pair(self._targets(), settings, {"nuclei": object()}, anisotropy=3.0)
        assert called == [], "harmonising one compartment against nothing must not run"
