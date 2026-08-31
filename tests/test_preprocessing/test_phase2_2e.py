"""Phase 2 / 2E regression tests.

Covers the code-review findings remediated in workstream 2E:

* P17 — multi-channel extraction must apply a PER-CHANNEL black reference,
  not a single BR image across every channel.
* P31 — the ND2/CZI pixel-offset path must load the scene/channel/timepoint
  encoded in the filename, not always scene 0 / C0 / T0.
* U8 — an explicit empty "Channels to Process" selection must mean *none*,
  while a missing value still defaults to *all*.
"""

from __future__ import annotations

import sys
import types

import numpy as np
import pytest
import tifffile

from bfs2.preprocessing import raw_extraction
from bfs2.preprocessing.orchestrator import _cleanup_stale_channels, _parse_channel_filter
from bfs2.preprocessing.raw_extraction import (
    _extract_multi_channel_timepoint,
    _resolve_channel_br,
    _resolve_channels_to_process,
)

# --------------------------------------------------------------------------- #
# P17 — per-channel black reference
# --------------------------------------------------------------------------- #


@pytest.mark.unit
def test_resolve_channel_br_variants():
    """The resolver supports None, a shared ndarray, and a per-channel dict."""
    assert _resolve_channel_br(None, 0) is None

    shared = np.full((4, 4), 7, dtype=np.uint16)
    # Bare ndarray is the legacy single-channel behaviour: same for every ch.
    assert _resolve_channel_br(shared, 0) is shared
    assert _resolve_channel_br(shared, 3) is shared

    br0 = np.full((4, 4), 10, dtype=np.uint16)
    br1 = np.full((4, 4), 20, dtype=np.uint16)
    mapping = {0: br0, 1: br1}
    assert _resolve_channel_br(mapping, 0) is br0
    assert _resolve_channel_br(mapping, 1) is br1
    # A channel with no entry in the dict gets no BR (not a wrong one).
    assert _resolve_channel_br(mapping, 2) is None


class _FakeMultiReader:
    """Stand-in ND2/CZI reader returning a constant Z-stack per channel."""

    def __init__(self, path):
        self.path = path

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read_zstack_multichannel(self, t, channels, s, max_workers, crop):
        # Same raw intensity for every channel so the ONLY thing that can make
        # the outputs differ is per-channel BR subtraction.
        return {ch: np.full((2, 4, 4), 100, dtype=np.uint16) for ch in channels}


@pytest.mark.unit
def test_multi_channel_applies_per_channel_black_reference(tmp_path, monkeypatch):
    """Each channel must have its OWN BR subtracted (P17).

    Channel 0 raw(100) - BR(10) -> 90; channel 1 raw(100) - BR(20) -> 80.
    A single shared BR (the bug) would yield identical values for both.
    """
    monkeypatch.setattr(raw_extraction, "RemoteND2Reader", _FakeMultiReader)

    out_dir = tmp_path / "out"
    out_dir.mkdir()

    br_map = {
        0: np.full((4, 4), 10, dtype=np.uint16),
        1: np.full((4, 4), 20, dtype=np.uint16),
    }

    results = _extract_multi_channel_timepoint(
        raw_path_str=str(tmp_path / "sample.nd2"),
        raw_path_stem="sample",
        output_dir=out_dir,
        scene_idx=0,
        channels=[0, 1],
        tp=0,
        num_scenes=1,
        crop_enabled=False,
        crop_params={},
        apply_offset=None,
        br_image=br_map,
        skip_if_exists=False,
        write_queue=None,
    )

    assert len(results) == 2

    scene_folder = out_dir / "sample_S0"
    c0 = tifffile.imread(str(scene_folder / "sample_S0_C0_T0001.tif"))
    c1 = tifffile.imread(str(scene_folder / "sample_S0_C1_T0001.tif"))

    assert np.all(c0 == 90), "channel 0 should subtract its own BR (10)"
    assert np.all(c1 == 80), "channel 1 should subtract its own BR (20)"


# --------------------------------------------------------------------------- #
# P31 — offset path honors filename scene/channel/timepoint
# --------------------------------------------------------------------------- #


class _FakeND2Reader:
    """Records the (S, C, T) slab requested so we can assert on it.

    The offset stage reads ND2 through RemoteND2Reader, not BioImage: bioio
    routes ND2 through the `nd2` package, which raises NotImplementedError on a
    file whose experiment record never finalized. The slab-selection contract
    these tests pin (P31) is unchanged by that; only the reader is.
    """

    captured: dict = {}

    def __init__(self, path, *args, **kwargs):
        self.num_scenes = 3
        self.num_channels = 3
        self.num_timepoints = 5

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read_zstack(self, t=0, c=0, s=0, **kwargs):
        _FakeND2Reader.captured = {"C": c, "T": t, "scene": s}
        # Encode the requested slab into the pixel value so the written output
        # reflects which slab was actually loaded.
        return np.full((2, 4, 4), 1000 + 10 * c + t, dtype=np.uint16)


def _install_fake_nd2_reader(monkeypatch):
    from bfs2.io import remote_file_utils

    monkeypatch.setattr(remote_file_utils, "RemoteND2Reader", _FakeND2Reader)


@pytest.mark.unit
def test_offset_path_honors_filename_scene_channel_time(tmp_path, monkeypatch):
    """An ND2 file named _S2_C1_T0003 must load scene 2 / C1 / T-index 2 (P31)."""
    from bfs2.preprocessing.black_reference import process_single_file_offset

    _install_fake_nd2_reader(monkeypatch)
    _FakeND2Reader.captured = {}

    raw_file = tmp_path / "sample_S2_C1_T0003.nd2"
    raw_file.write_bytes(b"")  # presence only; loading is faked
    out_dir = tmp_path / "out"

    status, msg = process_single_file_offset(
        raw_file=raw_file,
        output_dir=out_dir,
        in_path=tmp_path,
        offset_value=12,
        compression="none",
    )

    assert status == "success", msg
    # T0003 is 1-based in the filename -> T index 2.
    assert _FakeND2Reader.captured["C"] == 1
    assert _FakeND2Reader.captured["T"] == 2
    assert _FakeND2Reader.captured["scene"] == 2

    # The written output reflects the correct slab: value 1000 + 10*1 + 2 = 1012
    # minus the offset 12 -> 1000.
    written = tifffile.imread(str(out_dir / "sample_S2" / "sample_S2_C1_T0003.nd2"))
    assert np.all(written == 1000)


@pytest.mark.unit
def test_offset_path_defaults_when_no_indices_in_filename(tmp_path, monkeypatch):
    """A plain ND2 filename (no S/C/T) falls back to scene 0 / C0 / T0 (P31)."""
    from bfs2.preprocessing.black_reference import process_single_file_offset

    _install_fake_nd2_reader(monkeypatch)
    _FakeND2Reader.captured = {}

    raw_file = tmp_path / "plain.nd2"
    raw_file.write_bytes(b"")
    out_dir = tmp_path / "out"

    status, msg = process_single_file_offset(
        raw_file=raw_file,
        output_dir=out_dir,
        in_path=tmp_path,
        offset_value=0,
        compression="none",
    )

    assert status == "success", msg
    assert _FakeND2Reader.captured["C"] == 0
    assert _FakeND2Reader.captured["T"] == 0
    assert _FakeND2Reader.captured["scene"] == 0


# --------------------------------------------------------------------------- #
# U8 — empty (none) vs missing (all) channel selection
# --------------------------------------------------------------------------- #


@pytest.mark.unit
def test_parse_channel_filter_empty_vs_missing():
    """orchestrator._parse_channel_filter disambiguates none/missing/all (U8)."""
    # Explicit empty selection -> empty set (process no channels).
    assert _parse_channel_filter({"channels_to_process": "none"}) == set()
    assert _parse_channel_filter({"channels_to_process": "NONE"}) == set()

    # Missing / empty-string / "all" -> None (no filter == all channels).
    assert _parse_channel_filter({}) is None
    assert _parse_channel_filter({"channels_to_process": ""}) is None
    assert _parse_channel_filter({"channels_to_process": "all"}) is None

    # Explicit subset still parses as before.
    assert _parse_channel_filter({"channels_to_process": "0,2"}) == {0, 2}


@pytest.mark.unit
def test_resolve_channels_to_process_empty_vs_missing():
    """raw_extraction._resolve_channels_to_process disambiguates none/all (U8)."""
    # Explicit none -> process no channels.
    assert _resolve_channels_to_process("none", num_channels=4) == []
    assert _resolve_channels_to_process("NONE", num_channels=4) == []

    # Missing / empty / all -> every channel.
    assert _resolve_channels_to_process("all", num_channels=4) == [0, 1, 2, 3]
    assert _resolve_channels_to_process("", num_channels=4) == [0, 1, 2, 3]

    # Subset parses + validates against the channel count.
    assert _resolve_channels_to_process("0,2", num_channels=4) == [0, 2]
    assert _resolve_channels_to_process("0,9", num_channels=4) == [0]


@pytest.mark.unit
def test_cleanup_stale_channels_none_removes_all(tmp_path):
    """An explicit 'none' selection treats every channel file as stale (U8)."""
    import logging

    raw_dir = tmp_path / "raw"
    scene = raw_dir / "stem_S0"
    scene.mkdir(parents=True)
    f0 = scene / "stem_S0_C0_T0001.tif"
    f1 = scene / "stem_S0_C1_T0001.tif"
    f0.touch()
    f1.touch()

    _cleanup_stale_channels(
        raw_dir, "stem", {"channels_to_process": "none"}, scenes="all", log=logging.getLogger("test")
    )
    assert not f0.exists()
    assert not f1.exists()


@pytest.mark.unit
def test_cleanup_stale_channels_missing_keeps_all(tmp_path):
    """A missing channel selection keeps every channel file (default == all)."""
    import logging

    raw_dir = tmp_path / "raw"
    scene = raw_dir / "stem_S0"
    scene.mkdir(parents=True)
    f0 = scene / "stem_S0_C0_T0001.tif"
    f1 = scene / "stem_S0_C1_T0001.tif"
    f0.touch()
    f1.touch()

    _cleanup_stale_channels(raw_dir, "stem", {}, scenes="all", log=logging.getLogger("test"))
    assert f0.exists()
    assert f1.exists()


@pytest.mark.unit
def test_cleanup_stale_channels_subset_removes_excluded(tmp_path):
    """A subset selection removes only the excluded channels."""
    import logging

    raw_dir = tmp_path / "raw"
    scene = raw_dir / "stem_S0"
    scene.mkdir(parents=True)
    f0 = scene / "stem_S0_C0_T0001.tif"
    f1 = scene / "stem_S0_C1_T0001.tif"
    f0.touch()
    f1.touch()

    _cleanup_stale_channels(raw_dir, "stem", {"channels_to_process": "0"}, scenes="all", log=logging.getLogger("test"))
    assert f0.exists()
    assert not f1.exists()
