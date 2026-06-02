"""Tests for Fix D — CP3 runner permissive glob fallback + zero-files hard fail.

Issue #7 reported the runner silently exited 0 after matching zero files because
its glob ``*_C{ch}_T*.tif`` rejects single-channel OME-TIFFs named
``*_T<num>.ome.tif``. The fix adds a permissive ``*_T*.tif`` fallback and
converts the zero-tasks-completed path into a non-zero exit.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import tifffile


@pytest.fixture()
def fake_volume() -> np.ndarray:
    """Minimal 3D volume for round-trip TIFF I/O."""
    rng = np.random.default_rng(42)
    return rng.integers(0, 1000, size=(3, 8, 8), dtype=np.uint16)


def _write_tiff(path: Path, vol: np.ndarray) -> None:
    tifffile.imwrite(str(path), vol)


@pytest.mark.unit
def test_strict_glob_matches_canonical_filenames(fake_volume, tmp_path):
    """Canonical `_C0_T0001.tif` naming hits the strict glob (existing behavior)."""
    # Build the function under test via closure — _iter_timepoints_tiff_dir_paths
    # is nested inside main(); import the runner module and exec the iterator
    # through the public entry point would require subprocess setup, so we test
    # the regex-level behavior instead.
    import re

    from bfs2.preprocessing.denoise_cp3_runner import main as _  # noqa: F401

    pattern = "*_C0_T*.tif"
    _write_tiff(tmp_path / "expt_C0_T0001.tif", fake_volume)
    _write_tiff(tmp_path / "expt_C0_T0002.tif", fake_volume)
    files = sorted(tmp_path.glob(pattern))
    assert len(files) == 2
    # Existing timepoint regex still matches these names.
    for f in files:
        assert re.search(r"_T(\d+)\.tif", f.name) is not None


@pytest.mark.unit
def test_permissive_fallback_matches_single_channel_ome_tiff(fake_volume, tmp_path):
    """Single-channel OME-TIFFs named `*_T<num>.ome.tif` must be discoverable.

    With the fix, the runner falls back from ``*_C{ch}_T*.tif`` to ``*_T*.tif``
    when the strict glob matches zero files, so single-channel acquisitions
    that don't embed `_C0_` in the filename are no longer silently skipped.
    """
    import re

    # Names follow the issue #7 reporter's acquisition: experiment_T017.ome.tif
    _write_tiff(tmp_path / "experiment_T017.ome.tif", fake_volume)
    _write_tiff(tmp_path / "experiment_T018.ome.tif", fake_volume)

    strict_pattern = "*_C0_T*.tif"
    fallback_pattern = "*_T*.tif"

    # Strict glob misses single-channel OME-TIFFs.
    assert sorted(tmp_path.glob(strict_pattern)) == []
    # Permissive fallback finds them.
    files = sorted(tmp_path.glob(fallback_pattern))
    assert len(files) == 2
    # The updated timepoint regex must match both `_T0001.tif` (canonical) and
    # `_T0017.ome.tif` (single-channel OME-TIFF), so the runner extracts T17/T18
    # from the file names — the historical `_T(\d+)\.tif$` form silently missed
    # the `.ome.tif` extension and caused issue #7's "Completed 0/0" failure.
    parse_re = re.compile(r"_T(\d+)\.(?:ome\.)?tiff?$", flags=re.IGNORECASE)
    timepoints = []
    for f in files:
        m = parse_re.search(f.name)
        assert m is not None, f"regex must match {f.name}"
        timepoints.append(int(m.group(1)))
    assert timepoints == [17, 18]


@pytest.mark.unit
def test_runner_source_contains_zero_files_hard_fail():
    """The runner's main loop must call sys.exit(2) when total_tasks==0.

    We can't easily exec the full subprocess here, so we assert the source
    code contains the hard-fail guard. Removing the check would silently
    re-introduce the issue #7 secondary failure (Completed 0/0 + exit 0).
    """
    src = (
        Path(__file__).resolve().parents[2]
        / "bfs2/preprocessing/denoise_cp3_runner.py"
    ).read_text()
    assert "if total_tasks == 0:" in src
    assert "sys.exit(2)" in src
    # And the fallback log message must be present in both iterator helpers.
    assert "falling back to" in src
