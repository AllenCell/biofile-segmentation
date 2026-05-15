"""Tests for atomic commit of label-free prediction outputs.

_process_lf_file_batch writes each model's output to a ``.partial.tif`` file,
then atomically renames all of them only after every model in ``lf_models``
succeeds. On any failure, the partials are cleaned up — so the scene
directory never contains a half-written timepoint. Downstream cell
segmentation depends on this invariant to safely pair nuclei with cyto
files by timepoint.
"""

from __future__ import annotations

import pytest


@pytest.mark.unit
class TestCommitAtomicOutputs:
    """_commit_atomic_outputs renames every partial to its final path."""

    def test_commits_all_partials_to_final_paths(self, tmp_path):
        from bfs2.preprocessing.orchestrator import _commit_atomic_outputs

        partial_a = tmp_path / "out_C1_T0001.partial.tif"
        final_a = tmp_path / "out_C1_T0001.tif"
        partial_b = tmp_path / "out_C2_T0001.partial.tif"
        final_b = tmp_path / "out_C2_T0001.tif"

        partial_a.write_bytes(b"nuclei-data")
        partial_b.write_bytes(b"cell-data")

        _commit_atomic_outputs([(partial_a, final_a), (partial_b, final_b)])

        assert not partial_a.exists()
        assert not partial_b.exists()
        assert final_a.read_bytes() == b"nuclei-data"
        assert final_b.read_bytes() == b"cell-data"

    def test_commit_overwrites_existing_final(self, tmp_path):
        """A stale final from a prior failed run must be replaced, not appended."""
        from bfs2.preprocessing.orchestrator import _commit_atomic_outputs

        partial = tmp_path / "out_C1_T0001.partial.tif"
        final = tmp_path / "out_C1_T0001.tif"
        final.write_bytes(b"stale")
        partial.write_bytes(b"fresh")

        _commit_atomic_outputs([(partial, final)])

        assert not partial.exists()
        assert final.read_bytes() == b"fresh"

    def test_empty_partial_list_is_no_op(self):
        """Committing an empty batch (e.g. failure before any write) is safe."""
        from bfs2.preprocessing.orchestrator import _commit_atomic_outputs

        _commit_atomic_outputs([])  # must not raise

    def test_mid_batch_rename_failure_rolls_back_earlier_commits(self, tmp_path):
        """If rename N succeeds and rename N+1 fails, the already-renamed file
        must be removed so the scene directory stays all-or-nothing.

        Before the rollback was added, the first final would survive on disk
        while the caller only cleaned up the remaining partials — breaking
        the invariant downstream segmentation relies on.
        """
        from bfs2.preprocessing.orchestrator import _commit_atomic_outputs

        partial_a = tmp_path / "out_C1_T0001.partial.tif"
        final_a = tmp_path / "out_C1_T0001.tif"
        partial_a.write_bytes(b"nuclei-data")

        # Second pair's partial is missing, so Path.replace raises.
        partial_b = tmp_path / "out_C2_T0001.partial.tif"
        final_b = tmp_path / "out_C2_T0001.tif"

        with pytest.raises(FileNotFoundError):
            _commit_atomic_outputs([(partial_a, final_a), (partial_b, final_b)])

        # The successful rename for A must have been rolled back.
        assert not final_a.exists()
        assert not final_b.exists()


@pytest.mark.unit
class TestCleanupPartialOutputs:
    """_cleanup_partial_outputs deletes partials after a failed batch."""

    def test_removes_existing_partials_leaves_finals_untouched(self, tmp_path):
        from bfs2.preprocessing.orchestrator import _cleanup_partial_outputs

        partial_a = tmp_path / "out_C1_T0001.partial.tif"
        final_a = tmp_path / "out_C1_T0001.tif"
        partial_b = tmp_path / "out_C2_T0001.partial.tif"
        final_b = tmp_path / "out_C2_T0001.tif"

        partial_a.write_bytes(b"nuclei-data")
        partial_b.write_bytes(b"cell-data")
        # Pretend a previous successful run committed a different timepoint
        (tmp_path / "other_C1_T0002.tif").write_bytes(b"keep")

        _cleanup_partial_outputs([(partial_a, final_a), (partial_b, final_b)])

        assert not partial_a.exists()
        assert not partial_b.exists()
        # Final paths were never created — cleanup must not touch them
        assert not final_a.exists()
        assert not final_b.exists()
        # Unrelated files are untouched
        assert (tmp_path / "other_C1_T0002.tif").read_bytes() == b"keep"

    def test_missing_partials_do_not_raise(self, tmp_path):
        """Cleanup is best-effort; missing files must not error."""
        from bfs2.preprocessing.orchestrator import _cleanup_partial_outputs

        partial = tmp_path / "never_written.partial.tif"
        final = tmp_path / "never_written.tif"

        _cleanup_partial_outputs([(partial, final)])  # must not raise


@pytest.mark.unit
class TestAtomicFailureSemantics:
    """End-to-end scenario: partway-through failure leaves no orphans."""

    def test_cleanup_after_partial_success_leaves_nothing_on_disk(self, tmp_path):
        """Simulate the failure path: model A wrote, model B raised.

        Pre-fix: nuclei TIFF was on disk, cell TIFF never written; downstream
        segmentation would see asymmetric file counts.
        Post-fix: cleanup deletes the orphan so the scene directory is empty.
        """
        from bfs2.preprocessing.orchestrator import _cleanup_partial_outputs

        # Model A wrote its partial before model B raised
        nuclei_partial = tmp_path / "STEM_S0_C1_T0042.partial.tif"
        nuclei_final = tmp_path / "STEM_S0_C1_T0042.tif"
        nuclei_partial.write_bytes(b"nuclei-for-T42")

        # Model B never got to write its partial
        cell_partial = tmp_path / "STEM_S0_C2_T0042.partial.tif"
        cell_final = tmp_path / "STEM_S0_C2_T0042.tif"

        _cleanup_partial_outputs([(nuclei_partial, nuclei_final), (cell_partial, cell_final)])

        # Neither partial nor final for T42 should exist — true "all or nothing"
        assert list(tmp_path.iterdir()) == []
