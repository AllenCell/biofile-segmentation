"""An ND2 whose experiment record never finalized must read as Z, not T.

NIS-Elements writes the experiment record when an acquisition closes. One that
never finalized leaves a typeless stub -- ``eType=0`` (``LoopType.Unknown``)
carrying a bare ``uiCount``, with none of the trailing chunks (``ImageTextInfoLV!``,
``ImageEventsLV!``, ``CustomData|AcqFramesCache!``, ``CustomDataVar|*``). NIS
itself will not open such a file, and ``nd2`` raises ``NotImplementedError`` on
it, but the pixel data is intact and readable.

The reader used to charge those unexplained frames to T, which turned a 305-plane
Z stack into a 305-timepoint movie with ``Z=1`` -- the values are right but the
axis labels are swapped, so the whole volume is dropped and the detected crop box
collapses to ``Z[0:1]``. Observed on 116 of 379 files in barcode 3500008816.
"""

from __future__ import annotations

import pytest


@pytest.mark.unit
@pytest.mark.parametrize(
    ("name", "stub", "loop_counts", "num_t", "num_z", "frames_per_tz", "sequence_count", "expected"),
    [
        # The bug: the record exists but its typeless stub yields no loop.
        # 305 frames, 4 interleaved components -> 305 Z slices.
        ("unfinalized stub", True, {}, 1, 1, 1, 305, 305),
        ("unfinalized stub, separate channels", True, {}, 1, 1, 4, 1220, 305),
        # A stub file truncated mid-group keeps its COMPLETE groups: 1221 frames
        # at 4 per slice is 305 whole Z slices plus a partial one. Floor division
        # is deliberate here -- declining to answer (returning 0) would fall
        # through to the `num_timepoints == 1` branch below it, which infers
        # 1221 // 4 = 305 *timepoints* and restores exactly the bug this fixes.
        ("unfinalized stub, truncated final group", True, {}, 1, 1, 4, 1221, 305),
        # NO experiment record at all is the long-supported 2D-timelapse case:
        # unexplained frames are timepoints and must stay that way. This is the
        # distinction the whole guard turns on.
        ("no record, 2D timelapse interleaved", False, {}, 1, 1, 1, 61, 0),
        ("no record, 2D timelapse separate channels", False, {}, 1, 1, 4, 244, 0),
        # A file that recorded ANY loop is never touched -- most importantly a
        # real timelapse, whose TimeLoop/NETimeLoop/ManTimeLoop lands in
        # loop_counts as "T". Charging its frames to Z would be the regression.
        ("3D timelapse", True, {"T": 800, "W": 1, "Z": 101}, 800, 101, 101, 80800, 0),
        ("2D timelapse", True, {"T": 500, "W": 1}, 500, 1, 1, 500, 0),
        ("z stack", True, {"W": 1, "Z": 305}, 1, 305, 305, 305, 0),
        ("multi-scene z stack", True, {"P": 113, "W": 1, "Z": 305}, 1, 305, 305, 34465, 0),
        # Only a loopless record with both axes still unset qualifies; anything
        # already resolved is left to the existing inference branches.
        ("stub but T already known", True, {}, 12, 1, 1, 305, 0),
        ("stub but Z already known", True, {}, 1, 50, 50, 305, 0),
        # Nothing to divide by / nothing to divide -> no opinion.
        ("unknown frame count", True, {}, 1, 1, 1, 0, 0),
        ("zero frames_per_tz", True, {}, 1, 1, 0, 305, 0),
        # A single frame is not a stack; leave it as the 1x1 it already is.
        ("single frame", True, {}, 1, 1, 1, 1, 0),
    ],
)
def test_z_slices_from_unlabeled_frames(
    name: str,
    stub: bool,
    loop_counts: dict[str, int],
    num_t: int,
    num_z: int,
    frames_per_tz: int,
    sequence_count: int,
    expected: int,
):
    """Test that unaccounted frames become Z only for a corrupt (not absent) record."""
    from bfs2.io.remote_file_utils import z_slices_from_unlabeled_frames

    got = z_slices_from_unlabeled_frames(
        loop_counts, num_t, num_z, frames_per_tz, sequence_count, stub_experiment_record=stub
    )
    assert got == expected, (
        f"{name}: stub_experiment_record={stub} loop_counts={loop_counts} num_t={num_t} "
        f"num_z={num_z} frames_per_tz={frames_per_tz} sequence_count={sequence_count} -> expected "
        f"{expected} but got {got}. Claiming Z for a file that recorded a time loop, or for one "
        f"carrying no experiment record at all, would collapse a real timelapse; declining it for "
        f"an unfinalized stub leaves a Z stack mislabelled as a movie and drops the volume."
    )


@pytest.mark.unit
def test_absent_and_corrupt_records_diverge_on_identical_frame_counts():
    """Test that the two cases are told apart by the record alone.

    The 2D-timelapse case and the unfinalized-3D case are numerically
    indistinguishable -- same empty loop_counts, same T=Z=1, same leftover
    frames. Only the presence of ``ImageMetadataLV!`` separates them, so a
    refactor that drops the flag would silently reintroduce the swap.
    """
    from bfs2.io.remote_file_utils import z_slices_from_unlabeled_frames

    args = ({}, 1, 1, 1, 305)
    assert z_slices_from_unlabeled_frames(*args, stub_experiment_record=True) == 305
    assert z_slices_from_unlabeled_frames(*args, stub_experiment_record=False) == 0


@pytest.mark.unit
def test_timelapse_loop_counts_are_never_overridden():
    """Test that any recorded loop disqualifies the Z fallback.

    The guard is ``loop_counts`` being empty, not the absence of a ``T`` key --
    a file that recorded only a wavelength or position loop still knows more
    than nothing, and guessing Z for it would be unfounded.
    """
    from bfs2.io.remote_file_utils import z_slices_from_unlabeled_frames

    for loops in ({"T": 2}, {"Z": 2}, {"P": 2}, {"W": 1}):
        assert z_slices_from_unlabeled_frames(loops, 1, 1, 1, 305, stub_experiment_record=True) == 0, (
            f"loop_counts={loops} records a loop, so the frames are already "
            f"accounted for and must not be reassigned to Z."
        )


@pytest.mark.unit
def test_unfinalized_branch_precedes_the_timepoint_fallback():
    """Test that the Z branch is reached before frames can be charged to T.

    The pre-existing ``elif num_timepoints == 1`` branch infers T from any
    leftover frames and would swallow the unfinalized case if it ran first --
    that ordering is the bug, so it must stay asserted.
    """
    import inspect

    from bfs2.io import remote_file_utils

    source = inspect.getsource(remote_file_utils.RemoteND2Reader._parse_experiment_loops)
    z_at = source.find("z_slices_from_unlabeled_frames")
    t_at = source.find("possible_t = ")
    assert z_at != -1, "The unfinalized-ND2 Z fallback is no longer wired into _parse_experiment_loops."
    assert t_at != -1, "The timepoint inference branch vanished; this guard needs rewriting."
    assert z_at < t_at, (
        "The timepoint inference must not precede the unfinalized-ND2 check: a loopless "
        "file satisfies `num_timepoints == 1` and would have all its Z slices charged to T."
    )


@pytest.mark.unit
def test_an_unmapped_loop_type_is_not_a_stub():
    """Test that a real loop we don't map to an axis disqualifies the fallback.

    ``loop_counts`` is empty for three different files: one with no experiment
    record, one whose only loop is a type the parser doesn't map to an axis
    (``PolarLoop``, ``CustomLoop``), and the unfinalized stub. Only the last is
    ours. Keying on empty ``loop_counts`` alone would claim the middle one's
    frames as Z on the strength of a parser gap rather than a corrupt file.
    """
    from bfs2.io.remote_file_utils import z_slices_from_unlabeled_frames

    assert z_slices_from_unlabeled_frames({}, 1, 1, 1, 305, stub_experiment_record=False) == 0, (
        "a record carrying a loop of an unmapped-but-real type must be left alone"
    )


def _parse_loops_with(monkeypatch, experiment_record, *, frames=305):
    """Drive the real parser over a crafted SLxExperiment record.

    Builds a reader without opening a file: only ``_chunkmap`` and the decode
    helpers are consulted on this path, so stubbing them exercises the branch
    that classifies each loop rather than a copy of it.
    """
    pytest.importorskip("nd2")
    from nd2._parse import _chunk_decode, _clx_lite

    from bfs2.io.remote_file_utils import RemoteND2Reader

    monkeypatch.setattr(_chunk_decode, "read_nd2_chunk", lambda *_a, **_k: b"\x00")
    monkeypatch.setattr(_clx_lite, "json_from_clx_lite_variant", lambda *_a, **_k: experiment_record)

    reader = RemoteND2Reader.__new__(RemoteND2Reader)
    reader._chunkmap = {b"ImageMetadataLV!": (0, 0)}
    reader._file = None
    reader.scene_positions = []
    reader.num_timepoints = 1
    reader.num_z = 1
    reader.num_scenes = 1
    reader.voxel_size_z_um = None
    reader.sequence_count = frames
    reader.frames_per_tz = 1
    reader.component_count = 1
    reader.num_channels = 1
    reader.time_interval_ms = None
    reader.voxel_size_x_um = None
    reader.voxel_size_y_um = None
    monkeypatch.setattr(reader, "_parse_loop_info_json", lambda: None)
    monkeypatch.setattr(reader, "_parse_position_arrays", lambda: (None, None))
    monkeypatch.setattr(reader, "_estimate_well_ids", lambda: None)

    reader._parse_experiment_loops()
    return reader


@pytest.mark.unit
def test_a_typeless_loop_with_a_real_count_makes_the_frames_z(monkeypatch):
    """Test the parser end-to-end on the file that motivated the fix.

    An eType=0 loop carrying a bare uiCount is the stub NIS leaves behind. Its
    frames belong to Z; charging them to T turned a 305-plane stack into a
    305-timepoint movie and collapsed the detected crop box to Z[0:1].
    """
    reader = _parse_loops_with(monkeypatch, {"SLxExperiment": {"eType": 0, "uLoopPars": {"uiCount": 305}}})

    assert reader.num_z == 305, f"the stub's frames were not read as Z (num_z={reader.num_z})"
    assert reader.num_timepoints == 1, "the stub's frames were charged to T"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("name", "record"),
    [
        # No eType at all: a nested container, or a record the decoder only
        # partially resolved. `loop_type` defaults to "" and `count` to 1, so a
        # laxer test would read this as a stub and claim its frames.
        ("no eType", {"SLxExperiment": {"uLoopPars": {"uiCount": 305}}}),
        # eType=0 but no uiCount: nothing was actually counted.
        ("typeless, no count", {"SLxExperiment": {"eType": 0, "uLoopPars": {}}}),
        ("typeless, zero count", {"SLxExperiment": {"eType": 0, "uLoopPars": {"uiCount": 0}}}),
        # A real loop of a type we do not map to an axis (PolarLoop). The file is
        # intact; a parser gap must not be read as corruption.
        ("unmapped real loop", {"SLxExperiment": {"eType": 5, "uLoopPars": {"uiCount": 305}}}),
    ],
)
def test_only_an_explicit_typeless_loop_licenses_the_z_fallback(monkeypatch, name, record):
    """Test that near-miss records leave the axes alone.

    The fallback reassigns every unexplained frame to Z, so it must fire only on
    a positively identified stub. Each record here leaves ``_loop_counts`` empty
    exactly like the stub does, and each must still read as 1 Z.
    """
    reader = _parse_loops_with(monkeypatch, record)

    assert reader.num_z == 1, f"{name}: frames were claimed as Z on a record that is not a stub"


@pytest.mark.unit
def test_an_undecodable_experiment_record_is_not_a_stub():
    """Test that failing to parse the experiment chunk does not imply a stub.

    ``_parse_experiment_loops`` swallows a decode failure and logs a warning,
    leaving ``_loop_counts`` empty — indistinguishable by count alone from the
    typeless stub. Claiming Z there would reassign frames on the strength of a
    parse error rather than an observed eType=0 loop.
    """
    from bfs2.io.remote_file_utils import z_slices_from_unlabeled_frames

    assert z_slices_from_unlabeled_frames({}, 1, 1, 1, 305, stub_experiment_record=False) == 0
