"""N14 — every RemoteND2Reader entry point must resolve the same component.

Interleaved ND2 frames are ``(Y, X, component)``. ``_channel_to_component`` maps
the metadata channel order onto the component order; ``read_frame`` used to
ignore it, so the Streamlit preview (``load_data.py`` calls ``read_frame``) and
the pipeline (``read_zstack*``) disagreed about what channel ``c`` means.
"""

from __future__ import annotations

import numpy as np
import pytest

from bfs2.io.remote_file_utils import RemoteND2Reader

pytestmark = pytest.mark.unit

# component index -> constant pixel value written into that component
_COMPONENT_VALUES = (10, 20, 30, 40)


def _make_reader(mapping, *, interleaved=True, n_components=4):
    """A RemoteND2Reader wired to a synthetic interleaved frame, no file I/O."""
    reader = object.__new__(RemoteND2Reader)
    reader._channel_to_component = list(mapping)
    reader._channels_interleaved = interleaved
    reader._chunkmap = {b"ImageDataSeq|0!": (0, 128)}
    reader._file = None
    reader.sequence_count = 1
    reader.channels = [f"C{i}" for i in range(len(mapping))]

    frame = np.zeros((3, 4, n_components), dtype=np.uint16)
    for comp in range(n_components):
        frame[:, :, comp] = _COMPONENT_VALUES[comp]

    reader._ensure_file_open = lambda: None
    reader._get_frame_index = lambda t, c, z, s=0: 0
    reader._decode_frame = lambda raw: frame
    return reader


@pytest.fixture
def _patch_chunk_read(monkeypatch):
    import nd2._parse._chunk_decode as cd

    monkeypatch.setattr(cd, "read_nd2_chunk", lambda f, offset: b"", raising=True)


# --------------------------------------------------------------------------
# _component_for_channel
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("mapping", "channel", "expected"),
    [
        ([0, 1, 2, 3], 2, 2),  # identity mapping
        ([0, 1, 3, 2], 2, 3),  # swapped tail
        ([3, 2, 1, 0], 0, 3),  # fully reversed
        ([], 2, 2),  # no mapping parsed -> passthrough
        ([0, 1], 3, 3),  # channel beyond the mapping -> passthrough
    ],
)
def test_component_for_channel_resolves_mapping(mapping, channel, expected):
    """Test that the component lookup honours, or safely falls back from, the mapping."""
    reader = _make_reader(mapping or [0, 1, 2, 3])
    reader._channel_to_component = list(mapping)
    assert reader._component_for_channel(channel) == expected


# --------------------------------------------------------------------------
# read_frame
# --------------------------------------------------------------------------


@pytest.mark.parametrize("channel", [0, 1, 2, 3])
def test_read_frame_extracts_mapped_component(channel, _patch_chunk_read):
    """Test that read_frame returns the mapped component for every channel.

    With the reversed mapping, indexing the frame by the raw channel index
    returns another channel's pixels — the GUI-preview/pipeline mismatch.
    """
    mapping = [3, 2, 1, 0]
    reader = _make_reader(mapping)

    frame = reader.read_frame(t=0, c=channel, z=0, s=0)

    assert frame.shape == (3, 4)
    assert np.all(frame == _COMPONENT_VALUES[mapping[channel]])


def test_read_frame_identity_mapping_unchanged(_patch_chunk_read):
    """Test that the common identity mapping still returns the channel's own component."""
    reader = _make_reader([0, 1, 2, 3])
    for c in range(4):
        assert np.all(reader.read_frame(t=0, c=c) == _COMPONENT_VALUES[c])


def test_read_frame_without_mapping_falls_back_to_channel_index(_patch_chunk_read):
    """Test that an unparsed mapping leaves the previous channel-index behaviour."""
    reader = _make_reader([])
    for c in range(4):
        assert np.all(reader.read_frame(t=0, c=c) == _COMPONENT_VALUES[c])


def test_read_frame_non_interleaved_ignores_mapping(_patch_chunk_read):
    """Test that separate-frame files are not demultiplexed at all."""
    reader = _make_reader([3, 2, 1, 0], interleaved=False)
    reader._decode_frame = lambda raw: np.full((3, 4), 7, dtype=np.uint16)

    frame = reader.read_frame(t=0, c=2)
    assert frame.shape == (3, 4)
    assert np.all(frame == 7)


def test_read_frame_agrees_with_zstack_component_resolution(_patch_chunk_read):
    """Test that preview and pipeline resolve channel -> component identically.

    ``read_zstack``/``read_zstack_multichannel`` build their component index
    through ``_component_for_channel``; this pins ``read_frame`` to the same
    answer, which is the invariant N14 broke.
    """
    mapping = [1, 0, 3, 2]
    reader = _make_reader(mapping)
    for c in range(4):
        preview = reader.read_frame(t=0, c=c)
        pipeline_component = reader._component_for_channel(c)
        assert np.all(preview == _COMPONENT_VALUES[pipeline_component])
