"""Tests for timepoint-keyed pairing of nuclei + cyto segmentation inputs.

These cover _index_by_timepoint in bfs2.segmentation.orchestrator, which
replaces the previous list-index pairing. The old pairing silently stitched
nuclei and cyto volumes from different timepoints into a single composite
when the two file lists desynced (skip-if-exists filtering, partial LF
prediction failures). The new helper raises a clear error instead.
"""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.mark.unit
class TestIndexByTimepoint:
    """Pure-function tests for _index_by_timepoint."""

    def test_aligned_list_builds_full_map(self, tmp_path):
        from bfs2.segmentation.orchestrator import _index_by_timepoint

        files = [tmp_path / f"STEM_S0_C0_T{tp:04d}.tif" for tp in (1, 2, 3, 4)]

        indexed = _index_by_timepoint(files, "nuclei")

        assert {tp for _, tp in indexed.keys()} == {1, 2, 3, 4}
        assert indexed[("_S0", 1)].name == "STEM_S0_C0_T0001.tif"
        assert indexed[("_S0", 4)].name == "STEM_S0_C0_T0004.tif"

    def test_missing_timepoint_token_raises(self, tmp_path):
        from bfs2.segmentation.orchestrator import _index_by_timepoint

        files = [
            tmp_path / "STEM_S0_C0_T0001.tif",
            tmp_path / "STEM_S0_C0_no_timepoint.tif",
        ]

        with pytest.raises(ValueError, match=r"no _T<n> timepoint token"):
            _index_by_timepoint(files, "nuclei")

    def test_duplicate_timepoint_raises(self, tmp_path):
        from bfs2.segmentation.orchestrator import _index_by_timepoint

        files = [
            tmp_path / "STEM_S0_C0_T0001.tif",
            tmp_path / "STEM_S0_C0_T0001.tif",
        ]

        with pytest.raises(ValueError, match=r"Duplicate nuclei files for timepoint T1"):
            _index_by_timepoint(files, "nuclei")

    def test_label_is_included_in_error(self, tmp_path):
        """Error messages must name which side (nuclei vs cyto) is broken."""
        from bfs2.segmentation.orchestrator import _index_by_timepoint

        files = [tmp_path / "STEM_S0_C1_no_tp.tif"]

        with pytest.raises(ValueError, match=r"^cyto file"):
            _index_by_timepoint(files, "cyto")

    def test_multi_scene_same_timepoint_no_collision(self, tmp_path):
        """Files from different scenes with the same timepoint must NOT collide.

        In flat-queue multi-scene batches (segment_batch_from_csv), files like
        STEM_S0_C3_T0001.tif and STEM_S1_C3_T0001.tif share timepoint 1 but
        belong to different scenes. They must index as separate entries.
        """
        from bfs2.segmentation.orchestrator import _index_by_timepoint

        files = [
            tmp_path / "STEM_S0_C0_T0001.tif",
            tmp_path / "STEM_S1_C0_T0001.tif",
        ]

        indexed = _index_by_timepoint(files, "nuclei")

        assert ("_S0", 1) in indexed
        assert ("_S1", 1) in indexed
        assert len(indexed) == 2

    def test_scene_from_parent_folder_when_basename_missing(self, tmp_path):
        """Per-scene subfolder layout: basenames can omit ``_S<n>`` because the
        parent directory already encodes the scene. _index_by_timepoint must
        key off the parent name in that case instead of collapsing every scene
        onto the same empty-string scene key and raising a false duplicate.
        """
        from bfs2.segmentation.orchestrator import _index_by_timepoint

        scene_s0 = tmp_path / "experiment_S0"
        scene_s1 = tmp_path / "experiment_S1"
        scene_s0.mkdir()
        scene_s1.mkdir()

        # No ``_S<n>`` in the basenames — the scene must be inferred from parent.
        f0 = scene_s0 / "plane_C0_T0001.tif"
        f1 = scene_s1 / "plane_C0_T0001.tif"
        f0.touch()
        f1.touch()

        indexed = _index_by_timepoint([f0, f1], "nuclei")

        assert ("_S0", 1) in indexed
        assert ("_S1", 1) in indexed
        assert indexed[("_S0", 1)] == f0
        assert indexed[("_S1", 1)] == f1


@pytest.mark.unit
class TestPairingAlignment:
    """Simulate realistic desync scenarios that used to corrupt composites."""

    @staticmethod
    def _make_files(tmp_path: Path, channel: int, tps: list[int]) -> list[Path]:
        files = [tmp_path / f"STEM_S0_C{channel}_T{tp:04d}.tif" for tp in tps]
        for f in files:
            f.touch()
        return files

    def test_fully_aligned_pairs_every_timepoint(self, tmp_path):
        from bfs2.segmentation.orchestrator import _index_by_timepoint

        nuc = self._make_files(tmp_path, 0, [1, 2, 3, 4, 5])
        cyto = self._make_files(tmp_path, 1, [1, 2, 3, 4, 5])

        n_by_tp = _index_by_timepoint(nuc, "nuclei")
        c_by_tp = _index_by_timepoint(cyto, "cyto")

        paired = sorted(set(n_by_tp) & set(c_by_tp))
        assert [tp for _, tp in paired] == [1, 2, 3, 4, 5]
        assert set(n_by_tp) == set(c_by_tp)

    def test_skip_if_exists_desync_is_detectable(self, tmp_path):
        """Simulate skip-if-exists dropping a nuclei file while cyto stayed intact.

        Pre-fix: index pairing would shift everything after the dropped TP.
        Post-fix: set difference exposes the specific missing TP.
        """
        from bfs2.segmentation.orchestrator import _index_by_timepoint

        nuc = self._make_files(tmp_path, 0, [1, 2, 4, 5])  # T3 skipped
        cyto = self._make_files(tmp_path, 1, [1, 2, 3, 4, 5])

        n_by_tp = _index_by_timepoint(nuc, "nuclei")
        c_by_tp = _index_by_timepoint(cyto, "cyto")

        missing_nuclei = sorted(set(c_by_tp) - set(n_by_tp))
        missing_cyto = sorted(set(n_by_tp) - set(c_by_tp))

        assert [tp for _, tp in missing_nuclei] == [3]
        assert missing_cyto == []

    def test_partial_lf_failure_detects_specific_missing_cyto_tps(self, tmp_path):
        """Simulate a partial LF failure: nuclei predicted for all TPs, cyto for some.

        Pre-fix: composites after the gap would stitch nuclei-T(i) with cyto-T(i-1).
        Post-fix: missing cyto TPs are listed explicitly.
        """
        from bfs2.segmentation.orchestrator import _index_by_timepoint

        nuc = self._make_files(tmp_path, 2, list(range(1, 11)))
        # Cyto predictions failed for every 3rd TP
        cyto_tps = [tp for tp in range(1, 11) if tp % 3 != 0]
        cyto = self._make_files(tmp_path, 3, cyto_tps)

        n_by_tp = _index_by_timepoint(nuc, "nuclei")
        c_by_tp = _index_by_timepoint(cyto, "cyto")

        missing_cyto = sorted(set(n_by_tp) - set(c_by_tp))
        assert [tp for _, tp in missing_cyto] == [3, 6, 9]

    def test_disjoint_lists_flag_both_sides(self, tmp_path):
        from bfs2.segmentation.orchestrator import _index_by_timepoint

        nuc = self._make_files(tmp_path, 0, [1, 2, 3])
        cyto = self._make_files(tmp_path, 1, [10, 11, 12])

        n_by_tp = _index_by_timepoint(nuc, "nuclei")
        c_by_tp = _index_by_timepoint(cyto, "cyto")

        assert [tp for _, tp in sorted(set(n_by_tp) - set(c_by_tp))] == [1, 2, 3]
        assert [tp for _, tp in sorted(set(c_by_tp) - set(n_by_tp))] == [10, 11, 12]

    def test_real_world_lf_filenames_with_parens_and_hyphens_pair(self, tmp_path):
        """Real-world LF output names must still parse — this is the exact
        pattern used by the label-free prediction writer:
        ``<stem>_S<n>_C<ch>_T<tp>.tif`` where <stem> may contain hyphens and
        parentheses. Regression guard for the filename the user reported."""
        from bfs2.segmentation.orchestrator import _index_by_timepoint

        stem = "3500008548_20260403_20X_Timelapse-01(15)_S0"
        nuc_path = tmp_path / f"{stem}_C3_T0001.tif"
        cell_path = tmp_path / f"{stem}_C4_T0001.tif"
        nuc_path.touch()
        cell_path.touch()

        n_by_tp = _index_by_timepoint([nuc_path], "nuclei")
        c_by_tp = _index_by_timepoint([cell_path], "cyto")

        assert n_by_tp == {("_S0", 1): nuc_path}
        assert c_by_tp == {("_S0", 1): cell_path}
        assert sorted(set(n_by_tp) & set(c_by_tp)) == [("_S0", 1)]


@pytest.mark.unit
class TestChannelTokenExtraction:
    """Regression guard for mask-stem channel-token extraction.

    The stem rebuild in run_segmentation and its sibling debug-crop paths
    uses ``re.search(r"(_C\\d+)(?:_T\\d+)?$", raw_stem)`` to find the
    trailing ``_C<n>`` channel token. It must NOT match earlier ``_C<n>``
    occurrences inside dataset-name metadata (e.g. ``_C3-1_`` as part of
    a clone or construct identifier), which was the pre-fix behaviour
    produced by the unanchored ``re.search(r"(_C\\d+)", raw_stem)``.
    """

    _CHANNEL_RE = r"(_C\d+)(?:_T\d+)?$"

    def _extract(self, raw_stem: str) -> str:
        import re

        m = re.search(self._CHANNEL_RE, raw_stem)
        return m.group(1) if m else ""

    def test_simple_filename_returns_real_channel(self):
        assert self._extract("STEM_S0_C3_T0001") == "_C3"

    def test_dataset_prefix_with_earlier_c_token_ignored(self):
        """Dataset metadata ``h2b_C3-1`` (clone/construct ID) must not fool
        the regex — real channel is the trailing ``_C1_T0001``.

        This is the exact failure mode documented in save_segmentation_results'
        docstring: pre-fix, the unanchored regex returned ``_C3`` (from the
        dataset prefix) and masks were written with the wrong channel token.
        """
        raw = "20250904_2d_1min_0.5zstep_caxx_h2b_C3-1_S0_C1_T0001"
        assert self._extract(raw) == "_C1"

    def test_user_reported_lf_pattern_with_dataset_c_prefix(self):
        """User's LF run: dataset name includes an earlier ``_C2-1_`` so a
        naive first-match regex returned ``_C2`` for *every* LF compartment
        regardless of whether the real file was ``_C3`` (nuclei) or
        ``_C4`` (cell)."""
        nuclei = "20260401_caxx_h2b_C2-1_S0_C3_T0001"
        cell = "20260401_caxx_h2b_C2-1_S0_C4_T0001"

        assert self._extract(nuclei) == "_C3"
        assert self._extract(cell) == "_C4"

    def test_no_timepoint_suffix_still_matches(self):
        """Some call sites pass stems without a ``_T<n>`` suffix (collapsed
        single-file mode). The optional ``_T\\d+`` group lets the match
        succeed on the bare channel token at end-of-string."""
        assert self._extract("STEM_S0_C7") == "_C7"

    def test_no_channel_token_returns_empty(self):
        """Filenames without a ``_C<n>`` suffix anywhere produce no match —
        callers already treat empty suffix as ``""`` (no channel to append)."""
        assert self._extract("STEM_S0_T0001") == ""
