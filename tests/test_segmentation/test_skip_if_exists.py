"""Tests for _filter_skip_if_exists in bfs2.segmentation.orchestrator.

The helper implements seg_skip_if_exists pre-filtering. The critical
invariant is that it must NOT drop unmatched / duplicate cyto entries
(or unmatched nuclei entries), because doing so would silently mask
exactly the desync that the _index_by_timepoint pairing validator
further downstream is responsible for surfacing. CodeRabbit flagged
the pre-refactor version for discarding cyto-only timepoints whenever
seg_skip_if_exists was True.
"""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.mark.unit
class TestFilterSkipIfExists:
    @staticmethod
    def _touch(path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        return path

    def _mask(self, out_dir: Path, input_path: Path) -> Path:
        """Create a mask file in the scene-scoped subfolder of ``out_dir``.

        Mirrors the save-time layout used by ``save_segmentation_results``:
        masks for each scene go into ``<out_dir>/<_S<n>>/``. Using the bare
        ``out_dir`` would be out of sync with the new scene-scoped existence
        check and would let stems collide across scenes.
        """
        from bfs2.segmentation.orchestrator import _scene_from_path

        scene = _scene_from_path(input_path) or input_path.parent.name
        scene_dir = out_dir if out_dir.name == scene else out_dir / scene
        return self._touch(scene_dir / f"{input_path.stem}_cp_masks.tif")

    def test_both_masks_exist_drops_key(self, tmp_path):
        from bfs2.segmentation.orchestrator import _filter_skip_if_exists

        nuc = self._touch(tmp_path / "STEM_S0_C0_T0001.tif")
        cyto = self._touch(tmp_path / "STEM_S0_C1_T0001.tif")
        out = tmp_path / "out"
        self._mask(out, nuc)
        self._mask(out, cyto)

        nf, cf, skipped = _filter_skip_if_exists([nuc], [cyto], out, run_cyto=True)

        assert nf == []
        assert cf == []
        assert skipped == [("_S0", 1)]

    def test_missing_cyto_mask_keeps_pair(self, tmp_path):
        """Nuclei mask exists but cyto mask doesn't — keep BOTH files so the
        segmentation run regenerates the missing cyto side."""
        from bfs2.segmentation.orchestrator import _filter_skip_if_exists

        nuc = self._touch(tmp_path / "STEM_S0_C0_T0001.tif")
        cyto = self._touch(tmp_path / "STEM_S0_C1_T0001.tif")
        out = tmp_path / "out"
        self._mask(out, nuc)
        # cyto mask intentionally missing

        nf, cf, skipped = _filter_skip_if_exists([nuc], [cyto], out, run_cyto=True)

        assert nf == [nuc]
        assert cf == [cyto]
        assert skipped == []

    def test_cyto_only_timepoint_survives(self, tmp_path):
        """Regression: CodeRabbit #9. A cyto file whose nuclei partner is
        missing must NOT be dropped by the skip filter — it has to reach
        _index_by_timepoint so the pairing validator can raise with the
        specific missing nuclei timepoint."""
        from bfs2.segmentation.orchestrator import _filter_skip_if_exists

        nuc = self._touch(tmp_path / "STEM_S0_C0_T0001.tif")
        cyto_t1 = self._touch(tmp_path / "STEM_S0_C1_T0001.tif")
        cyto_t2 = self._touch(tmp_path / "STEM_S0_C1_T0002.tif")  # orphan cyto
        out = tmp_path / "out"

        nf, cf, skipped = _filter_skip_if_exists([nuc], [cyto_t1, cyto_t2], out, run_cyto=True)

        assert set(nf) == {nuc}
        assert set(cf) == {cyto_t1, cyto_t2}  # cyto_t2 must survive
        assert skipped == []

    def test_duplicate_cyto_entries_survive(self, tmp_path):
        """If the discovery layer handed us two cyto files for the same
        (scene, tp) key (e.g. a stale leftover), the skip filter must not
        silently collapse them. The pairing validator will raise a proper
        'duplicate' error downstream."""
        from bfs2.segmentation.orchestrator import _filter_skip_if_exists

        nuc = self._touch(tmp_path / "STEM_S0_C0_T0001.tif")
        cyto_a = self._touch(tmp_path / "a" / "STEM_S0_C1_T0001.tif")
        cyto_b = self._touch(tmp_path / "b" / "STEM_S0_C1_T0001.tif")
        out = tmp_path / "out"

        nf, cf, skipped = _filter_skip_if_exists([nuc], [cyto_a, cyto_b], out, run_cyto=True)

        assert set(nf) == {nuc}
        assert set(cf) == {cyto_a, cyto_b}
        assert skipped == []

    def test_nuclei_only_mode_ignores_cyto_state(self, tmp_path):
        """When run_cyto=False, cyto_files is expected to be empty and the
        filter only cares about nuclei mask presence."""
        from bfs2.segmentation.orchestrator import _filter_skip_if_exists

        nuc = self._touch(tmp_path / "STEM_S0_C0_T0001.tif")
        out = tmp_path / "out"
        self._mask(out, nuc)

        nf, cf, skipped = _filter_skip_if_exists([nuc], [], out, run_cyto=False)

        assert nf == []
        assert cf == []
        assert skipped == [("_S0", 1)]

    def test_untagged_files_pass_through(self, tmp_path):
        """Files without a _T<n> token must be carried through so the
        pairing validator (not this pre-filter) produces the real error."""
        from bfs2.segmentation.orchestrator import _filter_skip_if_exists

        nuc = self._touch(tmp_path / "STEM_S0_C0_no_tp.tif")
        out = tmp_path / "out"

        nf, cf, skipped = _filter_skip_if_exists([nuc], [], out, run_cyto=False)

        assert nf == [nuc]
        assert skipped == []

    def test_multi_scene_same_tp_filtered_independently(self, tmp_path):
        """Two scenes sharing a timepoint must be filtered per-(scene, tp),
        not by tp alone."""
        from bfs2.segmentation.orchestrator import _filter_skip_if_exists

        nuc_s0 = self._touch(tmp_path / "STEM_S0_C0_T0001.tif")
        cyto_s0 = self._touch(tmp_path / "STEM_S0_C1_T0001.tif")
        nuc_s1 = self._touch(tmp_path / "STEM_S1_C0_T0001.tif")
        cyto_s1 = self._touch(tmp_path / "STEM_S1_C1_T0001.tif")
        out = tmp_path / "out"

        # Only S0 has masks completed
        self._mask(out, nuc_s0)
        self._mask(out, cyto_s0)

        nf, cf, skipped = _filter_skip_if_exists(
            [nuc_s0, nuc_s1],
            [cyto_s0, cyto_s1],
            out,
            run_cyto=True,
        )

        assert set(nf) == {nuc_s1}
        assert set(cf) == {cyto_s1}
        assert skipped == [("_S0", 1)]

    def test_mask_in_wrong_scene_subfolder_does_not_shortcircuit_skip(self, tmp_path):
        """Regression: CodeRabbit #5 (🔴 critical). When input files from two
        scenes share a stem (same filename, different scene parent), a mask
        written for S0 must not falsely mark S1 as done. The existence check
        resolves under the scene-scoped subfolder, so a bare
        ``<out>/{stem}_cp_masks.tif`` dropped by some other run is ignored.
        """
        from bfs2.segmentation.orchestrator import _filter_skip_if_exists

        # Same basename, different scene directories — as produced by
        # per-scene discovery when filenames don't carry _S<n> themselves.
        nuc_s0 = self._touch(tmp_path / "experiment_S0" / "plane_C0_T0001.tif")
        nuc_s1 = self._touch(tmp_path / "experiment_S1" / "plane_C0_T0001.tif")
        out = tmp_path / "out"

        # Write a bare-root mask at the OLD (buggy) location; scene-scoped
        # _mask_exists must NOT pick this up for either scene.
        self._touch(out / f"{nuc_s0.stem}_cp_masks.tif")

        nf, cf, skipped = _filter_skip_if_exists([nuc_s0, nuc_s1], [], out, run_cyto=False)

        assert set(nf) == {nuc_s0, nuc_s1}
        assert skipped == []

        # With scene-scoped masks present for S0, only S1 survives.
        self._mask(out, nuc_s0)
        nf, cf, skipped = _filter_skip_if_exists([nuc_s0, nuc_s1], [], out, run_cyto=False)

        assert set(nf) == {nuc_s1}
        assert skipped == [("_S0", 1)]
